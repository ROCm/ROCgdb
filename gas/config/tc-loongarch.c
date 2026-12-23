/* tc-loongarch.c -- Assemble for the LoongArch ISA

   Copyright (C) 2021-2026 Free Software Foundation, Inc.
   Contributed by Loongson Ltd.

   This file is part of GAS.

   GAS is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3 of the license, or
   (at your option) any later version.

   GAS is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with this program; see the file COPYING3.  If not,
   see <http://www.gnu.org/licenses/>.  */

#include "as.h"
#include "subsegs.h"
#include "dw2gencfi.h"
#include "loongarch-lex.h"
#include "elf/loongarch.h"
#include "opcode/loongarch.h"
#include "obj-elf.h"
#include "bfd/elfxx-loongarch.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>

/* All information about an instruction during assemble.  */
struct loongarch_cl_insn
{
  /* First split string.  */
  const char *name;
  const char *arg_strs[MAX_ARG_NUM_PLUS_2];
  size_t arg_num;

  /* Second analyze name_str and each actual args string to match the insn
     in 'loongarch-opc.c'. And actual args may need be relocated.
     We get length of insn.  If 'insn_length == 0 && insn_mo->macro != NULL',
     it's a macro insntruction and we call 'md_assemble' recursively
     after expanding it.  */
  int match_now;
  int all_match;

  const struct loongarch_opcode *insn;
  size_t insn_length;

  offsetT args[MAX_ARG_NUM_PLUS_2];
  struct reloc_info reloc_info[MAX_RELOC_NUMBER_A_INSN];
  size_t reloc_num;

  /* For relax reserved.  We not support relax now.
     'insn_length < relax_max_length' means need to relax.
     And 'insn_length == relax_max_length' means no need to relax.  */
  size_t relax_max_length;
  relax_substateT subtype;

  /* Then we get the binary representation of insn
     and write it in to section.  */
  insn_t insn_bin;

  /* The frag that contains the instruction.  */
  struct frag *frag;
  /* The offset into FRAG of the first instruction byte.  */
  long where;
  /* The relocs associated with the instruction, if any.  */
  fixS *fixp[MAX_RELOC_NUMBER_A_INSN];
  /* Represents macros or instructions expanded from macro.
     For la.local -> la.pcrel or la.pcrel -> pcalau12i + addi.d, la.pcrel,
     pcalau12i and addi.d are expanded from macro.
     The first bit represents expanded from one register macro (e.g.
     la.local $t0, symbol) and emit R_LARCH_RELAX relocations.
     The second bit represents expanded from two registers macro (e.g.
     la.local $t0, $t1, symbol) and not emit R_LARCH_RELAX relocations.

     The macros or instructions expanded from macros do not output register
     deprecated warning.  */
  unsigned int expand_from_macro;

  /* Whether the instruction is linker-relaxable.  */
  bool linker_relax;
};

#ifndef DEFAULT_ARCH
#define DEFAULT_ARCH "loongarch64"
#endif

/* This array holds the chars that always start a comment.  If the
   pre-processor is disabled, these aren't very useful.  */
const char comment_chars[] = "#";

/* This array holds the chars that only start a comment at the beginning of
   a line.  If the line seems to have the form '# 123 filename'
   .line and .file directives will appear in the pre-processed output.  */
/* Note that input_file.c hand checks for '#' at the beginning of the
   first line of the input file.  This is because the compiler outputs
   #NO_APP at the beginning of its output.  */
/* Also note that C style comments are always supported.  */
const char line_comment_chars[] = "#";

/* This array holds machine specific line separator characters.  */
const char line_separator_chars[] = ";";

/* Chars that can be used to separate mant from exp in floating point nums.  */
const char EXP_CHARS[] = "eE";

/* Chars that mean this number is a floating point constant.  */
/* As in 0f12.456.  */
/* or    0d1.2345e12.  */
const char FLT_CHARS[] = "rRsSfFdDxXpP";

const char md_shortopts[] = "O::g::G:";

static const char default_arch[] = DEFAULT_ARCH;

static bool call_reloc = 0;

/* Whether has .reloc *, R_LARCH_RELAX.  */
static bool has_relax_reloc = false;

/* The dwarf2 data alignment, adjusted for 32 or 64 bit.  */
int loongarch_cie_data_alignment;

/* The lowest 4-bit is the bytes of instructions.  */
#define RELAX_BRANCH_16 0xc0000014
#define RELAX_BRANCH_21 0xc0000024
#define RELAX_BRANCH_26 0xc0000048

#define RELAX_BRANCH(x) \
  (((x) & 0xf0000000) == 0xc0000000)
#define RELAX_BRANCH_ENCODE(x) \
  (BFD_RELOC_LARCH_B16 == (x) ? RELAX_BRANCH_16 : RELAX_BRANCH_21)

#define ALIGN_MAX_ADDEND(n, max) (((bfd_vma) (max) << 8) | ((n) & 0xff))
#define ALIGN_MAX_NOP_BYTES(addend) (((bfd_vma) 1 << ((addend) & 0xff)) - 4)

enum options
{
  OPTION_IGNORE = OPTION_MD_BASE,

  OPTION_ABI,
  OPTION_FLOAT_ABI,
  OPTION_FLOAT_ISA,

  OPTION_LA_LOCAL_WITH_ABS,
  OPTION_LA_GLOBAL_WITH_PCREL,
  OPTION_LA_GLOBAL_WITH_ABS,

  OPTION_RELAX,
  OPTION_NO_RELAX,

  OPTION_THIN_ADD_SUB,
  OPTION_IGNORE_START_ALIGN,

  OPTION_END_OF_ENUM,
};

const struct option md_longopts[] =
{
  { "mabi", required_argument, NULL, OPTION_ABI },

  { "mfpu", required_argument, NULL, OPTION_FLOAT_ISA },

  { "mla-local-with-abs", no_argument, NULL, OPTION_LA_LOCAL_WITH_ABS },
  { "mla-global-with-pcrel", no_argument, NULL, OPTION_LA_GLOBAL_WITH_PCREL },
  { "mla-global-with-abs", no_argument, NULL, OPTION_LA_GLOBAL_WITH_ABS },

  { "mrelax", no_argument, NULL, OPTION_RELAX },
  { "mno-relax", no_argument, NULL, OPTION_NO_RELAX },
  { "mthin-add-sub", no_argument, NULL, OPTION_THIN_ADD_SUB},
  { "mignore-start-align", no_argument, NULL, OPTION_IGNORE_START_ALIGN},

  { NULL, no_argument, NULL, 0 }
};

const size_t md_longopts_size = sizeof (md_longopts);

int
md_parse_option (int c, const char *arg)
{
  int ret = 1;
  char fabi[256] = "";
  fabi['s'] = fabi['S'] = EF_LOONGARCH_ABI_SOFT_FLOAT;
  fabi['f'] = fabi['F'] = EF_LOONGARCH_ABI_SINGLE_FLOAT;
  fabi['d'] = fabi['D'] = EF_LOONGARCH_ABI_DOUBLE_FLOAT;

  switch (c)
    {
    case OPTION_ABI:
      if (strncasecmp (arg, "lp64", 4) == 0 && fabi[arg[4] & 0xff] != 0)
	{
	  LARCH_opts.ase_ilp32 = 1;
	  LARCH_opts.ase_lp64 = 1;
	  LARCH_opts.ase_abi = fabi[arg[4] & 0xff];
	}
      else if (strncasecmp (arg, "ilp32", 5) == 0 && fabi[arg[5] & 0xff] != 0)
	{
	  LARCH_opts.ase_ilp32 = 1;
	  LARCH_opts.ase_abi = fabi[arg[5] & 0xff];
	}
      else
	ret = 0;
      break;

    case OPTION_FLOAT_ISA:
      if (strcasecmp (arg, "soft") == 0)
	LARCH_opts.ase_nf = 1;
      else if (strcasecmp (arg, "single") == 0)
	LARCH_opts.ase_sf = 1;
      else if (strcasecmp (arg, "double") == 0)
	{
	  LARCH_opts.ase_sf = 1;
	  LARCH_opts.ase_df = 1;
	}
      else
	ret = 0;
      break;

    case OPTION_LA_LOCAL_WITH_ABS:
      LARCH_opts.ase_labs = 1;
      break;

    case OPTION_LA_GLOBAL_WITH_PCREL:
      LARCH_opts.ase_gpcr = 1;
      break;

    case OPTION_LA_GLOBAL_WITH_ABS:
      LARCH_opts.ase_gabs = 1;
      break;

    case OPTION_RELAX:
      LARCH_opts.relax = 1;
      break;

    case OPTION_NO_RELAX:
      LARCH_opts.relax = 0;
      break;

    case OPTION_THIN_ADD_SUB:
      LARCH_opts.thin_add_sub = 1;
      break;

    case OPTION_IGNORE_START_ALIGN:
      as_warn (_("mignore-start-align is deprecated!"));
      break;

    case OPTION_IGNORE:
      break;

    default:
      ret = 0;
      break;
    }
  return ret;
}

static const char *const *r_abi_names = NULL;
static const char *const *f_abi_names = NULL;
static struct htab *r_htab = NULL;
static struct htab *r_deprecated_htab = NULL;
static struct htab *f_htab = NULL;
static struct htab *f_deprecated_htab = NULL;
static struct htab *fc_htab = NULL;
static struct htab *fcn_htab = NULL;
static struct htab *c_htab = NULL;
static struct htab *cr_htab = NULL;
static struct htab *v_htab = NULL;
static struct htab *x_htab = NULL;
static struct htab *cfi_r_htab = NULL;
static struct htab *cfi_f_htab = NULL;

void
loongarch_after_parse_args ()
{
  /* If no -mabi specified, set ABI by default_arch.  */
  if (!LARCH_opts.ase_ilp32)
    {
      if (strcmp (default_arch, "loongarch64") == 0)
	{
	  LARCH_opts.ase_ilp32 = 1;
	  LARCH_opts.ase_lp64 = 1;
	}
      else if (strcmp (default_arch, "loongarch32") == 0)
	  LARCH_opts.ase_ilp32 = 1;
      else
	as_bad ("unknown default architecture `%s'", default_arch);
    }

  /* Enable all instructions defaultly.
     Glibc checks LSX/LASX support when configure.
     Kernel has float instructions but with -msoft-float option.
     TODO: Enable la32 or la64 instructions by march option.
     TODO: Instruction enable and macro expansion may need to be controlled
     by different variables. ase_ilp32 and ase_lp64 only use for instruction
     enable and can both be 1. The variables used for macro expand can't both
     be 1.  */
  LARCH_opts.ase_sf = 1;
  LARCH_opts.ase_df = 1;
  LARCH_opts.ase_lsx = 1;
  LARCH_opts.ase_lasx = 1;
  LARCH_opts.ase_lvz = 1;
  LARCH_opts.ase_lbt = 1;

  /* If no -mabi specified, set e_flags base ABI by target os.  */
  if (!LARCH_opts.ase_abi)
    {
      if (strcmp (TARGET_OS, "linux-gnusf") == 0)
	LARCH_opts.ase_abi = EF_LOONGARCH_ABI_SOFT_FLOAT;
      else if (strcmp (TARGET_OS, "linux-gnuf32") == 0)
	LARCH_opts.ase_abi = EF_LOONGARCH_ABI_SINGLE_FLOAT;
      else if (strcmp (TARGET_OS, "linux-gnu") == 0)
	LARCH_opts.ase_abi = EF_LOONGARCH_ABI_DOUBLE_FLOAT;
      else
	/* To support lonngarch*-elf targets.  */
	LARCH_opts.ase_abi = EF_LOONGARCH_ABI_DOUBLE_FLOAT;
    }

  /* Set eflags ABI version to v1 (ELF object file ABI 2.0).  */
  LARCH_opts.ase_abi |= EF_LOONGARCH_OBJABI_V1;

  /* Init ilp32/lp64 registers names.  */
  size_t i;
  if (!r_htab)
    r_htab = str_htab_create ();
  if (!r_deprecated_htab)
    r_deprecated_htab = str_htab_create ();
  /* Init cfi registers alias.  */
  if (!cfi_r_htab)
    cfi_r_htab = str_htab_create ();

  r_abi_names = loongarch_r_normal_name;
  for (i = 0; i < ARRAY_SIZE (loongarch_r_normal_name); i++)
    {
      str_hash_insert_int (r_htab, loongarch_r_normal_name[i], i, 0);
      str_hash_insert_int (cfi_r_htab, loongarch_r_normal_name[i], i, 0);
    }
  /* Init ilp32/lp64 registers alias.  */
  r_abi_names = loongarch_r_alias;
  for (i = 0; i < ARRAY_SIZE (loongarch_r_alias); i++)
    {
      str_hash_insert_int (r_htab, loongarch_r_alias[i], i, 0);
      str_hash_insert_int (cfi_r_htab, loongarch_r_alias[i], i, 0);
    }

  for (i = 0; i < ARRAY_SIZE (loongarch_r_alias_1); i++)
    str_hash_insert_int (r_htab, loongarch_r_alias_1[i], i, 0);

  for (i = 0; i < ARRAY_SIZE (loongarch_r_alias_deprecated); i++)
    str_hash_insert_int (r_deprecated_htab, loongarch_r_alias_deprecated[i],
			 i, 0);

  /* The .cfi directive supports register aliases without the "$" prefix.  */
  for (i = 0; i < ARRAY_SIZE (loongarch_r_cfi_name); i++)
    {
      str_hash_insert_int (cfi_r_htab, loongarch_r_cfi_name[i], i, 0);
      str_hash_insert_int (cfi_r_htab, loongarch_r_cfi_name_alias[i], i, 0);
    }

  if (!cr_htab)
    cr_htab = str_htab_create ();

  for (i = 0; i < ARRAY_SIZE (loongarch_cr_normal_name); i++)
    str_hash_insert_int (cr_htab, loongarch_cr_normal_name[i], i, 0);

  /* Init single/double float registers names.  */
  if (LARCH_opts.ase_sf || LARCH_opts.ase_df)
    {
      if (!f_htab)
	f_htab = str_htab_create ();
      if (!f_deprecated_htab)
	f_deprecated_htab = str_htab_create ();
      if (!cfi_f_htab)
	cfi_f_htab = str_htab_create ();

      f_abi_names = loongarch_f_normal_name;
      for (i = 0; i < ARRAY_SIZE (loongarch_f_normal_name); i++)
	{
	  str_hash_insert_int (f_htab, loongarch_f_normal_name[i], i, 0);
	  str_hash_insert_int (cfi_f_htab, loongarch_f_normal_name[i], i, 0);
	}
      /* Init float-ilp32/lp64 registers alias.  */
      f_abi_names = loongarch_f_alias;
      for (i = 0; i < ARRAY_SIZE (loongarch_f_alias); i++)
	{
	  str_hash_insert_int (f_htab, loongarch_f_alias[i], i, 0);
	  str_hash_insert_int (cfi_f_htab, loongarch_f_alias[i], i, 0);
	}
      for (i = 0; i < ARRAY_SIZE (loongarch_f_alias_deprecated); i++)
	str_hash_insert_int (f_deprecated_htab, loongarch_f_alias_deprecated[i],
			     i, 0);

      /* The .cfi directive supports register aliases without the "$" prefix.  */
      for (i = 0; i < ARRAY_SIZE (loongarch_f_cfi_name); i++)
	{
	  str_hash_insert_int (cfi_f_htab, loongarch_f_cfi_name[i], i, 0);
	  str_hash_insert_int (cfi_f_htab, loongarch_f_cfi_name_alias[i], i, 0);
	}

      if (!fc_htab)
	fc_htab = str_htab_create ();

      for (i = 0; i < ARRAY_SIZE (loongarch_fc_normal_name); i++)
	str_hash_insert_int (fc_htab, loongarch_fc_normal_name[i], i, 0);

      if (!fcn_htab)
	fcn_htab = str_htab_create ();

      for (i = 0; i < ARRAY_SIZE (loongarch_fc_numeric_name); i++)
	str_hash_insert_int (fcn_htab, loongarch_fc_numeric_name[i], i, 0);

      if (!c_htab)
	c_htab = str_htab_create ();

      for (i = 0; i < ARRAY_SIZE (loongarch_c_normal_name); i++)
	str_hash_insert_int (c_htab, loongarch_c_normal_name[i], i, 0);

    }

  /* Init lsx registers names.  */
  if (LARCH_opts.ase_lsx)
    {
      if (!v_htab)
	v_htab = str_htab_create ();
      for (i = 0; i < ARRAY_SIZE (loongarch_v_normal_name); i++)
	str_hash_insert_int (v_htab, loongarch_v_normal_name[i], i, 0);
    }

  /* Init lasx registers names.  */
  if (LARCH_opts.ase_lasx)
    {
      if (!x_htab)
	x_htab = str_htab_create ();
      for (i = 0; i < ARRAY_SIZE (loongarch_x_normal_name); i++)
	str_hash_insert_int (x_htab, loongarch_x_normal_name[i], i, 0);
    }

}

const char *
loongarch_target_format ()
{
  return LARCH_opts.ase_lp64 ? "elf64-loongarch" : "elf32-loongarch";
}

typedef struct
{
  unsigned int sec_id;
  symbolS *s;
} align_sec_sym;

static htab_t align_hash;

static hashval_t
align_sec_sym_hash (const void *entry)
{
  const align_sec_sym *e = entry;
  return e->sec_id;
}

static int
align_sec_sym_eq (const void *entry1, const void *entry2)
{
  const align_sec_sym *e1 = entry1, *e2 = entry2;
  return e1->sec_id == e2->sec_id;
}

/* Make align symbol be in same section with alignment directive.
   If the symbol is only created at the first time to handle alignment
   directive.  This means that all other sections may use this symbol.
   If the section of this symbol is discarded, there may be problems.  */

static symbolS *get_align_symbol (segT sec)
{
  align_sec_sym search = { sec->id, NULL };
  align_sec_sym *pentry = htab_find (align_hash, &search);
  if (pentry)
    return pentry->s;

  /* If we not find the symbol in this section.  Create and insert it.  */
  symbolS *s = (symbolS *)local_symbol_make (".Lla-relax-align", sec,
					     &zero_address_frag, 0);
  align_sec_sym entry = { sec->id, s };
  align_sec_sym **slot = (align_sec_sym **) htab_find_slot (align_hash,
							    &entry, INSERT);
  if (slot == NULL)
    return NULL;
  *slot = xmalloc (sizeof (align_sec_sym));
  if (*slot == NULL)
    return NULL;
  **slot = entry;
  return entry.s;
}

void
md_begin ()
{
  const struct loongarch_opcode *it;
  struct loongarch_ase *ase;
  for (ase = loongarch_ASEs; ase->enabled; ase++)
    for (it = ase->opcodes; it->name; it++)
      {
	if (loongarch_check_format (it->format) != 0)
	  as_fatal (_("insn name: %s\tformat: %s\tsyntax error"),
		    it->name, it->format);
	if (it->mask == 0 && it->macro == 0)
	  as_fatal (_("insn name: %s\nformat: %s\nwe want macro but "
		      "macro is NULL"),
		    it->name, it->format);
	if (it->macro
	    && loongarch_check_macro (it->format, it->macro) != 0)
	  as_fatal (_("insn name: %s\nformat: %s\nmacro: %s\tsyntax error"),
		    it->name, it->format, it->macro);
      }

  align_hash = htab_create (10, align_sec_sym_hash, align_sec_sym_eq, free);

  /* FIXME: expressionS use 'offsetT' as constant,
   * we want this is 64-bit type.  */
  assert (8 <= sizeof (offsetT));

  loongarch_cie_data_alignment = LARCH_opts.ase_lp64 ? (-8) : (-4);
}

/* Called just before the assembler exits.  */

void
loongarch_md_end (void)
{
  if (ENABLE_LEAK_CHECK)
    htab_delete (align_hash);
}

unsigned long
loongarch_mach (void)
{
  return LARCH_opts.ase_lp64 ? bfd_mach_loongarch64 : bfd_mach_loongarch32;
}

static const expressionS const_0 = { .X_op = O_constant, .X_add_number = 0 };

/* Handle the .dtprelword and .dtpreldword pseudo-ops.  They generate
   a 32-bit or 64-bit DTP-relative relocation (BYTES says which) for
   use in DWARF debug information.  */

static void
s_dtprel (int bytes)
{
  expressionS ex;
  char *p;

  expression (&ex);

  if (ex.X_op != O_symbol)
    {
      as_bad (_("Unsupported use of %s"),
	      (bytes == 8 ? ".dtpreldword" : ".dtprelword"));
      ignore_rest_of_line ();
    }

  p = frag_more (bytes);
  md_number_to_chars (p, 0, bytes);
  fix_new_exp (frag_now, p - frag_now->fr_literal, bytes, &ex, false,
	       (bytes == 8
		? BFD_RELOC_LARCH_TLS_DTPREL64
		: BFD_RELOC_LARCH_TLS_DTPREL32));

  demand_empty_rest_of_line ();
}

struct LARCH_option_stack
{
  struct LARCH_option_stack *next;
  struct loongarch_ASEs_option options;
};

static struct LARCH_option_stack *LARCH_opts_stack = NULL;

/* Handle the .option pseudo-op.
   The alignment of .align is done by R_LARCH_ALIGN at link time.
   If the .align directive is within the range controlled by
   .option norelax, that is, relax is turned off, R_LARCH_ALIGN
   cannot be generated, which may cause ld to be unable to handle
   the alignment.  */
static void
s_loongarch_option (int x ATTRIBUTE_UNUSED)
{
  char *name = input_line_pointer, ch;
  while (!is_end_of_stmt (*input_line_pointer))
    ++input_line_pointer;
  ch = *input_line_pointer;
  *input_line_pointer = '\0';

  if (strcmp (name, "relax") == 0)
    LARCH_opts.relax = 1;
  else if (strcmp (name, "norelax") == 0)
    LARCH_opts.relax = 0;
  else if (strcmp (name, "push") == 0)
    {
      struct LARCH_option_stack *s;

      s = XNEW (struct LARCH_option_stack);
      s->next = LARCH_opts_stack;
      s->options = LARCH_opts;
      LARCH_opts_stack = s;
    }
  else if (strcmp (name, "pop") == 0)
    {
      struct LARCH_option_stack *s;

      s = LARCH_opts_stack;
      if (s == NULL)
	as_bad (_(".option pop with no .option push"));
      else
	{
	  LARCH_opts_stack = s->next;
	  LARCH_opts = s->options;
	  free (s);
	}
    }
  else
    {
      as_warn (_("unrecognized .option directive: %s"), name);
    }
  *input_line_pointer = ch;
  demand_empty_rest_of_line ();
}

static const pseudo_typeS loongarch_pseudo_table[] =
{
  { "dword", cons, 8 },
  { "word", cons, 4 },
  { "half", cons, 2 },
  { "dtprelword", s_dtprel, 4 },
  { "dtpreldword", s_dtprel, 8 },
  { "option", s_loongarch_option, 0},
  { NULL, NULL, 0 },
};

void
loongarch_pop_insert (void)
{
  pop_insert (loongarch_pseudo_table);
}

#define INTERNAL_LABEL_SPECIAL 10
static unsigned long internal_label_count[INTERNAL_LABEL_SPECIAL] = { 0 };

static const char *
loongarch_internal_label_name (unsigned long label, int augend)
{
  static char symbol_name_build[24];
  unsigned long want_label;
  char *p;

  want_label = internal_label_count[label] + augend;

  p = symbol_name_build;
#ifdef LOCAL_LABEL_PREFIX
  *p++ = LOCAL_LABEL_PREFIX;
#endif
  *p++ = 'L';
  for (; label; label /= 10)
    *p++ = label % 10 + '0';
  /* Make sure internal label never belong to normal label namespace.  */
  *p++ = ':';
  for (; want_label; want_label /= 10)
    *p++ = want_label % 10 + '0';
  *p++ = '\0';
  return symbol_name_build;
}

static void
setup_internal_label_here (unsigned long label)
{
  assert (label < INTERNAL_LABEL_SPECIAL);
  internal_label_count[label]++;
  colon (loongarch_internal_label_name (label, 0));
}

void
get_internal_label (expressionS *label_expr, unsigned long label,
		    int augend /* 0 for previous, 1 for next.  */)
{
  assert (label < INTERNAL_LABEL_SPECIAL);
    as_fatal (_("internal error: we have no internal label yet"));
  label_expr->X_op = O_symbol;
  label_expr->X_add_symbol =
    symbol_find_or_make (loongarch_internal_label_name (label, augend));
  label_expr->X_add_number = 0;
}

static int
is_internal_label (const char *c_str)
{
  do
    {
      if (*c_str != ':')
	break;
      c_str++;
      if (!('0' <= *c_str && *c_str <= '9'))
	break;
      while ('0' <= *c_str && *c_str <= '9')
	c_str++;
      if (*c_str != 'b' && *c_str != 'f')
	break;
      c_str++;
      return *c_str == '\0';
    }
  while (0);
  return 0;
}

static int
is_label (const char *c_str)
{
  if (is_internal_label (c_str))
    return 1;
  else if ('0' <= *c_str && *c_str <= '9')
    {
      /* [0-9]+[bf]  */
      while ('0' <= *c_str && *c_str <= '9')
	c_str++;
      return *c_str == 'b' || *c_str == 'f';
    }
  else if (is_name_beginner (*c_str))
    {
      /* [a-zA-Z\._\$][0-9a-zA-Z\._\$]*  */
      c_str++;
      while (is_part_of_name (*c_str))
	c_str++;
      return *c_str == '\0';
    }
  else
    return 0;
}

static int
is_label_with_addend (const char *c_str)
{
  if (is_internal_label (c_str))
    return 1;
  else if ('0' <= *c_str && *c_str <= '9')
    {
      /* [0-9]+[bf]  */
      while ('0' <= *c_str && *c_str <= '9')
	c_str++;
      if (*c_str == 'b' || *c_str == 'f')
	c_str++;
      else
	return 0;
      return *c_str == '\0'
		       || ((*c_str == '-' || *c_str == '+')
			   && is_unsigned (c_str + 1));
    }
  else if (is_name_beginner (*c_str))
    {
      /* [a-zA-Z\._\$][0-9a-zA-Z\._\$]*  */
      c_str++;
      while (is_part_of_name (*c_str))
	c_str++;
      return *c_str == '\0'
		       || ((*c_str == '-' || *c_str == '+')
			   && is_unsigned (c_str + 1));
    }
  else
    return 0;
}

static int32_t
loongarch_args_parser_can_match_arg_helper (char esc_ch1, char esc_ch2,
					    const char *bit_field,
					    const char *arg, void *context)
{
  struct loongarch_cl_insn *ip = context;
  offsetT imm, ret = 0;
  size_t reloc_num_we_have = MAX_RELOC_NUMBER_A_INSN - ip->reloc_num;
  size_t reloc_num = 0;

  if (!ip->match_now)
    return 0;

  switch (esc_ch1)
    {
    case 'l':
      switch (esc_ch2)
	{
	default:
	  ip->match_now = is_label (arg);
	  if (!ip->match_now && is_label_with_addend (arg))
	    as_fatal (_("This label shouldn't be with addend."));
	  break;
	case 'a':
	  ip->match_now = is_label_with_addend (arg);
	  break;
	}
      break;
    /* This is used for TLS, where the fourth operand is %le_add_r,
       to get a relocation applied to an add instruction, for relaxation to use.
       Two conditions, ip->match_now and reloc_num, are used to check tls insn
       to prevent cases like add.d $a0,$a0,$a0,8.  */
    case 't':
      ip->match_now = loongarch_parse_expr (arg, ip->reloc_info + ip->reloc_num,
				reloc_num_we_have, &reloc_num, &imm) == 0;

      if (!ip->match_now)
	break;

      bfd_reloc_code_real_type tls_reloc_type = BFD_RELOC_LARCH_TLS_LE_ADD_R;

      if (reloc_num
	  && (ip->reloc_info[ip->reloc_num].type == tls_reloc_type))
	{
	  ip->reloc_num += reloc_num;
	  if (LARCH_opts.relax)
	    {
	      ip->reloc_info[ip->reloc_num].type = BFD_RELOC_LARCH_RELAX;
	      ip->reloc_info[ip->reloc_num].value = const_0;
	      ip->reloc_num++;
	      ip->linker_relax = true;
	    }
	}
      else
	ip->match_now = 0;
      break;
    case 's':
    case 'u':
      ip->match_now =
	loongarch_parse_expr (arg, ip->reloc_info + ip->reloc_num,
			      reloc_num_we_have, &reloc_num, &imm) == 0;

      if (!ip->match_now)
	break;

      ret = imm;
      if (reloc_num)
	{
	  bfd_reloc_code_real_type reloc_type = BFD_RELOC_NONE;
	  reloc_num_we_have -= reloc_num;
	  if (reloc_num_we_have == 0)
	    as_fatal (_("expr too huge") /* Want one more reloc.  */);
	  if (esc_ch1 == 'u')
	    {
	      if (strncmp (bit_field, "10:12", strlen ("10:12")) == 0)
		reloc_type = BFD_RELOC_LARCH_SOP_POP_32_U_10_12;
	    }
	  else if (esc_ch1 == 's')
	    {
	      if (strncmp (bit_field, "10:16<<2", strlen ("10:16<<2")) == 0)
		reloc_type = BFD_RELOC_LARCH_SOP_POP_32_S_10_16_S2;
	      else if (strncmp (bit_field, "0:5|10:16<<2",
				strlen ("0:5|10:16<<2")) == 0)
		reloc_type = BFD_RELOC_LARCH_SOP_POP_32_S_0_5_10_16_S2;
	      else if (strncmp (bit_field, "0:10|10:16<<2",
				strlen ("0:10|10:16<<2")) == 0)
		reloc_type = BFD_RELOC_LARCH_SOP_POP_32_S_0_10_10_16_S2;
	      else if (strncmp (bit_field, "10:12", strlen ("10:12")) == 0)
		reloc_type = BFD_RELOC_LARCH_SOP_POP_32_S_10_12;
	      else if (strncmp (bit_field, "5:20", strlen ("5:20")) == 0)
		reloc_type = BFD_RELOC_LARCH_SOP_POP_32_S_5_20;
	      else if (strncmp (bit_field, "10:16", strlen ("10:16")) == 0)
		reloc_type = BFD_RELOC_LARCH_SOP_POP_32_S_10_16;
	      else if (strncmp (bit_field, "10:5", strlen ("10:5")) == 0)
		reloc_type = BFD_RELOC_LARCH_SOP_POP_32_S_10_5;
	    }
	  if (reloc_type == BFD_RELOC_NONE)
	    as_fatal (
		      _("not support reloc bit-field\nfmt: %c%c %s\nargs: %s"),
		      esc_ch1, esc_ch2, bit_field, arg);

	  if ((ip->reloc_info[0].type >= BFD_RELOC_LARCH_B16
	       && ip->reloc_info[0].type <= BFD_RELOC_LARCH_TLS_DESC_PCADD_LO12)
	      || ip->reloc_info[0].type == BFD_RELOC_32_PCREL
	      || ip->reloc_info[0].type == BFD_RELOC_64_PCREL)
	    {
	      /* As we compact stack-relocs, it is no need for pop operation.
		 But break out until here in order to check the imm field.
		 May be reloc_num > 1 if implement relax?  */
	      ip->reloc_num += reloc_num;
	      reloc_type = ip->reloc_info[0].type;

	      if (LARCH_opts.relax
		    && (BFD_RELOC_LARCH_TLS_LE_HI20_R == reloc_type
			|| BFD_RELOC_LARCH_TLS_LE_LO12_R == reloc_type
			|| BFD_RELOC_LARCH_TLS_LE_HI20 == reloc_type
			|| BFD_RELOC_LARCH_TLS_LE_LO12 == reloc_type
			|| BFD_RELOC_LARCH_TLS_LE64_LO20 == reloc_type
			|| BFD_RELOC_LARCH_TLS_LE64_HI12 == reloc_type
			|| BFD_RELOC_LARCH_CALL36 == reloc_type
			|| BFD_RELOC_LARCH_CALL30 == reloc_type))
		{
		  ip->reloc_info[ip->reloc_num].type = BFD_RELOC_LARCH_RELAX;
		  ip->reloc_info[ip->reloc_num].value = const_0;
		  ip->reloc_num++;
		  ip->linker_relax = true;
		}

	      /* Only one register macros (used in normal code model)
		 emit R_LARCH_RELAX.
		 LARCH_opts.ase_labs and LARCH_opts.ase_gabs are used
		 to generate the code model of absolute addresses, and
		 we do not relax this code model.  */
	      if (LARCH_opts.relax
		    && (BFD_RELOC_LARCH_PCALA_HI20 == reloc_type
			|| BFD_RELOC_LARCH_PCALA_LO12 == reloc_type
			|| BFD_RELOC_LARCH_GOT_PC_HI20 == reloc_type
			|| BFD_RELOC_LARCH_GOT_PC_LO12 == reloc_type
			|| BFD_RELOC_LARCH_TLS_LD_PC_HI20 == reloc_type
			|| BFD_RELOC_LARCH_TLS_GD_PC_HI20 == reloc_type
			|| BFD_RELOC_LARCH_TLS_DESC_PC_HI20 == reloc_type
			|| BFD_RELOC_LARCH_TLS_DESC_PC_LO12 == reloc_type
			|| BFD_RELOC_LARCH_TLS_DESC_LD == reloc_type
			|| BFD_RELOC_LARCH_TLS_DESC_CALL == reloc_type
			|| BFD_RELOC_LARCH_TLS_IE_PC_HI20 == reloc_type
			|| BFD_RELOC_LARCH_TLS_IE_PC_LO12 == reloc_type
			|| BFD_RELOC_LARCH_GOT_PCADD_HI20 == reloc_type
			|| BFD_RELOC_LARCH_GOT_PCADD_LO12 == reloc_type
			|| BFD_RELOC_LARCH_TLS_DESC_PCADD_HI20 == reloc_type
			|| BFD_RELOC_LARCH_TLS_DESC_PCADD_LO12 == reloc_type
			|| BFD_RELOC_LARCH_TLS_IE_PCADD_HI20 == reloc_type
			|| BFD_RELOC_LARCH_TLS_IE_PCADD_LO12 == reloc_type))
		{
		  /* R_LARCH_RELAX can be emitted by .reloc, so always set
		     link_relax for instructions.
		     For example:
		     .reloc  .,R_LARCH_RELAX
		     pcalau12i       $r12,%ie_pc_hi20(.LANCHOR0)  */
		  ip->linker_relax = true;
		  if ((ip->expand_from_macro & 1)
		      && !(LARCH_opts.ase_labs | LARCH_opts.ase_gabs))
		    {
		      ip->reloc_info[ip->reloc_num].type = BFD_RELOC_LARCH_RELAX;
		      ip->reloc_info[ip->reloc_num].value = const_0;
		      ip->reloc_num++;
		    }
		}
	      break;
	    }
	  reloc_num++;
	  ip->reloc_num += reloc_num;
	  ip->reloc_info[ip->reloc_num - 1].type = reloc_type;
	  ip->reloc_info[ip->reloc_num - 1].value = const_0;
	}
      break;
    case 'r':
      imm = str_hash_find_int (r_htab, arg);
      ip->match_now = 0 <= imm;
      ret = imm;
      if (ip->match_now)
	break;
      /* Handle potential usage of deprecated register aliases.  */
      imm = str_hash_find_int (r_deprecated_htab, arg);
      ip->match_now = 0 <= imm;
      ret = imm;
      /* !ip->expand_from_macro: avoiding duplicate output warnings,
	 only the first macro output warning.  */
      if (ip->match_now && !ip->expand_from_macro)
	as_warn (_("register alias %s is deprecated, use %s instead"),
		 arg, r_abi_names[ret]);
      break;
    case 'f':
      switch (esc_ch2)
	{
	case 'c':
	  imm = str_hash_find_int (fc_htab, arg);
	  if (0 > imm)
	    imm = str_hash_find_int (fcn_htab, arg);
	  break;
	default:
	  imm = str_hash_find_int (f_htab, arg);
	}
      ip->match_now = 0 <= imm;
      ret = imm;
      if (ip->match_now && !ip->expand_from_macro)
	break;
      /* Handle potential usage of deprecated register aliases.  */
      imm = str_hash_find_int (f_deprecated_htab, arg);
      ip->match_now = 0 <= imm;
      ret = imm;
      if (ip->match_now)
	as_warn (_("register alias %s is deprecated, use %s instead"),
		 arg, f_abi_names[ret]);
      break;
    case 'c':
      switch (esc_ch2)
	{
	case 'r':
	  imm = str_hash_find_int (cr_htab, arg);
	  break;
	default:
	  imm = str_hash_find_int (c_htab, arg);
	}
      ip->match_now = 0 <= imm;
      ret = imm;
      break;
    case 'v':
      imm = str_hash_find_int (v_htab, arg);
      ip->match_now = 0 <= imm;
      ret = imm;
      break;
    case 'x':
      imm = str_hash_find_int (x_htab, arg);
      ip->match_now = 0 <= imm;
      ret = imm;
      break;
    case '\0':
      ip->all_match = ip->match_now;
      ip->insn_length =
	ip->insn->mask ? loongarch_insn_length (ip->insn->match) : 0;
      /* FIXME: now we have no relax insn.  */
      ip->relax_max_length = ip->insn_length;
      break;
    default:
      as_fatal (_("unknown escape"));
    }

  do
    {
      /* Check imm overflow.  */
      int bit_width, bits_needed_s, bits_needed_u;
      char *t;

      if (!ip->match_now)
	break;

      if (0 < reloc_num)
	break;

      bit_width = loongarch_get_bit_field_width (bit_field, &t);

      if (bit_width == -1)
	/* No specify bit width.  */
	break;

      imm = ret;
      if (t[0] == '<' && t[1] == '<')
	{
	  int i = strtol (t += 2, &t, 10), j;
	  for (j = i; 0 < j; j--, imm >>= 1)
	    if (imm & 1)
	      as_fatal (_("require imm low %d bit is 0."), i);
	}

      if (*t == '+')
	imm -= strtol (t, &t, 10);

      bits_needed_s = loongarch_bits_imm_needed (imm, 1);
      bits_needed_u = loongarch_bits_imm_needed (imm, 0);

      if ((esc_ch1 == 's' && bit_width < bits_needed_s)
	  || (esc_ch1 != 's' && bit_width < bits_needed_u))
	/* How to do after we detect overflow.  */
	as_fatal (_("Immediate overflow.\n"
		    "format: %c%c%s\n"
		    "arg: %s"),
		  esc_ch1, esc_ch2, bit_field, arg);
    }
  while (0);

  if (esc_ch1 != '\0')
    {
      ip->args[ip->arg_num] = ret;
      ip->arg_num++;
    }
  return ret;
}

static void
get_loongarch_opcode (struct loongarch_cl_insn *insn)
{
  const struct loongarch_opcode *it;
  struct loongarch_ase *ase;
  for (ase = loongarch_ASEs; ase->enabled; ase++)
    {
      if (!*ase->enabled || (ase->include && !*ase->include)
	  || (ase->exclude && *ase->exclude))
	continue;

      if (!ase->name_hash_entry)
	{
	  ase->name_hash_entry = str_htab_create ();
	  for (it = ase->opcodes; it->name; it++)
	    {
	      if ((!it->include || (it->include && *it->include))
		  && (!it->exclude || (it->exclude && !(*it->exclude)))
		  && !(it->pinfo & INSN_DIS_ALIAS))
		str_hash_insert (ase->name_hash_entry, it->name, it, 0);
	    }
	}

      if ((it = str_hash_find (ase->name_hash_entry, insn->name)) == NULL)
	continue;

      do
	{
	  insn->insn = it;
	  insn->match_now = 1;
	  insn->all_match = 0;
	  insn->arg_num = 0;
	  insn->reloc_num = 0;
	  insn->insn_bin = (loongarch_foreach_args
			    (it->format, insn->arg_strs,
			     loongarch_args_parser_can_match_arg_helper,
			     insn));
	  if (insn->all_match && !(it->include && !*it->include)
	      && !(it->exclude && *it->exclude))
	    {
	      insn->insn_bin |= it->match;
	      return;
	    }
	  it++;
	}
      while (it->name && strcasecmp (it->name, insn->name) == 0);
    }
}

static int
check_this_insn_before_appending (struct loongarch_cl_insn *ip)
{
  int ret = 0;

  if (strncmp (ip->name, "la.abs", 6) == 0)
    {
      ip->reloc_info[ip->reloc_num].type = BFD_RELOC_LARCH_MARK_LA;
      ip->reloc_info[ip->reloc_num].value = const_0;
      ip->reloc_num++;
    }
  /* check all atomic memory insns except amswap.w.
     amswap.w $rd,$r1,$rj ($rd==$rj) is used for ud ui5.  */
  else if (ip->insn->mask == LARCH_MK_ATOMIC_MEM
	   && LARCH_INSN_ATOMIC_MEM (ip->insn_bin)
	   && !LARCH_INSN_AMSWAP_W (ip->insn_bin))
    {
      /* For AMO insn amswap.[wd], amadd.[wd], etc.  */
      if (ip->args[0] != 0
	  && (ip->args[0] == ip->args[1] || ip->args[0] == ip->args[2]))
	as_bad (_("atomic memory operations insns require rd != rj"
		  " && rd != rk when rd isn't r0"));
    }
  else if ((ip->insn->mask == LARCH_MK_BSTRINS_W
	    /* bstr(ins|pick).w  rd, rj, msbw, lsbw  */
	    && (LARCH_INSN_BSTRINS_W (ip->insn_bin)
		|| LARCH_INSN_BSTRPICK_W (ip->insn_bin)))
	   || (ip->insn->mask == LARCH_MK_BSTRINS_D
	       /* bstr(ins|pick).d  rd, rj, msbd, lsbd  */
	       && (LARCH_INSN_BSTRINS_D (ip->insn_bin)
		   || LARCH_INSN_BSTRPICK_D (ip->insn_bin))))
    {
      /* For bstr(ins|pick).[wd].  */
      if (ip->args[2] < ip->args[3])
	as_bad (_("bstr(ins|pick).[wd] require msbd >= lsbd"));
    }
  else if (ip->insn->mask != 0
	   && (LARCH_INSN_CSRXCHG (ip->insn_bin)
	       || LARCH_INSN_GCSRXCHG (ip->insn_bin))
	   && (LARCH_GET_RJ (ip->insn_bin) == 0
	       || LARCH_GET_RJ (ip->insn_bin) == 1)
	   /* csrxchg  rd, rj, csr_num  */
	   && (strcmp ("csrxchg", ip->name) == 0
	       || strcmp ("gcsrxchg", ip->name) == 0))
    as_bad (_("g?csrxchg require rj != r0 && rj != r1"));

  return ret;
}

static void
install_insn (const struct loongarch_cl_insn *insn)
{
  char *f = insn->frag->fr_literal + insn->where;
  if (0 < insn->insn_length)
    md_number_to_chars (f, insn->insn_bin, insn->insn_length);
}

static void
move_insn (struct loongarch_cl_insn *insn, fragS *frag, long where)
{
  size_t i;
  insn->frag = frag;
  insn->where = where;
  for (i = 0; i < insn->reloc_num; i++)
    {
      if (insn->fixp[i])
	{
	  insn->fixp[i]->fx_frag = frag;
	  insn->fixp[i]->fx_where = where;
	}
    }
  install_insn (insn);

  /* Mark the current section and frag as linker relaxable.  */
  if (insn->linker_relax)
    {
      now_seg->sec_flg1 = true;
      insn->frag->tc_frag_data.linker_relax = true;
    }
}

/* Add INSN to the end of the output.  */
static void
append_fixed_insn (struct loongarch_cl_insn *insn)
{
  /* Start a new frag only used for relaxable instrucntions.  */
  if (LARCH_opts.relax && insn->linker_relax)
    {
      frag_wane (frag_now);
      frag_new (0);
    }

  /* Ensure pcaddu18i/pcaddu12i + jirl in the same frag.  */
  if (insn->reloc_info[0].type == BFD_RELOC_LARCH_CALL36
      || insn->reloc_info[0].type == BFD_RELOC_LARCH_CALL30)
    frag_grow (8);

  char *f = frag_more (insn->insn_length);
  move_insn (insn, frag_now, f - frag_now->fr_literal);

  /* We need to start a new frag after any instruction that can be
     optimized away or compressed by the linker during relaxation, to prevent
     the assembler from computing static offsets across such an instruction.

     This is necessary to get correct .eh_frame FDE DW_CFA_advance_loc info.
     If one cfi_insn_data's two symbols are not in the same frag, it will
     generate ADD and SUB relocations pairs to calculate DW_CFA_advance_loc.
     (gas/dw2gencfi.c: output_cfi_insn:
     if (symbol_get_frag (to) == symbol_get_frag (from)))

     Since the relocations of the normal code model and the extreme code model
     of the old LE instruction sequence are the same, it is impossible to
     distinguish which code model it is based on relocation alone, so the
     extreme code model has to be relaxed.  */

  /* End the frag to ensure it only used for relaxable instructions.  */
  if (LARCH_opts.relax && insn->linker_relax
      && insn->reloc_info[0].type != BFD_RELOC_LARCH_CALL36
      && insn->reloc_info[0].type != BFD_RELOC_LARCH_CALL30)
    {
      frag_wane (frag_now);
      frag_new (0);
    }

  /* To ensure pcaddu18i/pcaddu12i + jirl in the same frag.
     End the frag after the jirl instruction.  */
  if (LARCH_opts.relax && call_reloc)
    {
      if (strcmp (insn->name, "jirl") == 0)
	{
	  frag_wane (frag_now);
	  frag_new (0);
	}
      call_reloc = 0;
    }

  if (LARCH_opts.relax
      && (insn->reloc_info[0].type == BFD_RELOC_LARCH_CALL36
	  || insn->reloc_info[0].type == BFD_RELOC_LARCH_CALL30))
    call_reloc = 1;
}

/* Add instructions based on the worst-case scenario firstly.  */
static void
append_relaxed_branch_insn (struct loongarch_cl_insn *insn, int max_chars,
	    int var, relax_substateT subtype, symbolS *symbol, offsetT offset)
{
  frag_grow (max_chars);
  move_insn (insn, frag_now, frag_more (0) - frag_now->fr_literal);
  frag_var (rs_machine_dependent, max_chars, var,
	    subtype, symbol, offset, NULL);
}

static void
append_fixp_and_insn (struct loongarch_cl_insn *ip)
{
  reloc_howto_type *howto;
  bfd_reloc_code_real_type r_type;
  struct reloc_info *reloc_info = ip->reloc_info;
  size_t i;

  dwarf2_emit_insn (0);

  for (i = 0; i < ip->reloc_num; i++)
    {
      r_type = reloc_info[i].type;

      if (r_type != BFD_RELOC_UNUSED)
	{

	  gas_assert (&(reloc_info[i].value));
	  if (BFD_RELOC_LARCH_B16 == r_type || BFD_RELOC_LARCH_B21 == r_type)
	    {
	      int min_bytes = 4; /* One branch instruction.  */
	      unsigned max_bytes = 8; /* Branch and jump instructions.  */

	      if (now_seg == absolute_section)
		{
		  as_bad (_("relaxable branches not supported in absolute section"));
		  return;
		}

	      append_relaxed_branch_insn (ip, max_bytes, min_bytes,
					  RELAX_BRANCH_ENCODE (r_type),
					  reloc_info[i].value.X_add_symbol,
					  reloc_info[i].value.X_add_number);
	      return;
	    }
	  else
	    {
	      howto = bfd_reloc_type_lookup (stdoutput, r_type);
	      if (howto == NULL)
		as_fatal (_("no HOWTO loong relocation number %d"), r_type);

	      ip->fixp[i] = fix_new_exp (ip->frag, ip->where,
					 bfd_get_reloc_size (howto),
					 &reloc_info[i].value, false, r_type);
	    }
	  /* Allow LoongArch 64 to use 64-bit addends.  */
	  if (LARCH_opts.ase_lp64)
	    ip->fixp[i]->fx_no_overflow = 1;
	}
    }

  if (ip->insn_length < ip->relax_max_length)
    as_fatal (_("Internal error: not support relax now"));
  else
    append_fixed_insn (ip);
}

/* Ask helper for returning a malloced c_str or NULL.  */
static char *
assember_macro_helper (const char *const args[], void *context_ptr)
{
  struct loongarch_cl_insn *insn = context_ptr;
  char *ret = NULL;
  if ( strcmp (insn->name, "li.w") == 0 || strcmp (insn->name, "li.d") == 0)
    {
      char args_buf[50], insns_buf[200];
      const char *arg_strs[6];
      uint32_t hi32, lo32;

      /* We pay attention to sign extend beacause it is chance of reduce insn.
	 The exception is 12-bit and hi-12-bit unsigned,
	 we need a 'ori' or a 'lu52i.d' accordingly.  */
      char all0_bit_vec, sign_bit_vec, allf_bit_vec, paritial_is_sext_of_prev;

      lo32 = insn->args[1] & 0xffffffff;
      hi32 = insn->args[1] >> 32;

      if (strcmp (insn->name, "li.w") == 0)
	{
	  if (hi32 != 0 && hi32 != 0xffffffff)
	    as_fatal (_("li overflow: hi32:0x%x lo32:0x%x"), hi32, lo32);
	  hi32 = lo32 & 0x80000000 ? 0xffffffff : 0;
	}

      if (strcmp (insn->name, "li.d") == 0 && !LARCH_opts.ase_lp64)
	as_fatal (_("we can't li.d on 32bit-arch"));

      snprintf (args_buf, sizeof (args_buf), "0x%x,0x%x,0x%x,0x%x,%s",
		(hi32 >> 20) & 0xfff, hi32 & 0xfffff, (lo32 >> 12) & 0xfffff,
		lo32 & 0xfff, args[0]);
      loongarch_split_args_by_comma (args_buf, arg_strs);

      all0_bit_vec =
	((((hi32 & 0xfff00000) == 0) << 3) | (((hi32 & 0x000fffff) == 0) << 2)
	 | (((lo32 & 0xfffff000) == 0) << 1) | ((lo32 & 0x00000fff) == 0));
      sign_bit_vec =
	((((hi32 & 0x80000000) != 0) << 3) | (((hi32 & 0x00080000) != 0) << 2)
	 | (((lo32 & 0x80000000) != 0) << 1) | ((lo32 & 0x00000800) != 0));
      allf_bit_vec =
	((((hi32 & 0xfff00000) == 0xfff00000) << 3)
	 | (((hi32 & 0x000fffff) == 0x000fffff) << 2)
	 | (((lo32 & 0xfffff000) == 0xfffff000) << 1)
	 | ((lo32 & 0x00000fff) == 0x00000fff));
      paritial_is_sext_of_prev =
	(all0_bit_vec ^ allf_bit_vec) & (all0_bit_vec ^ (sign_bit_vec << 1));

      static const char *const li_32bit[] =
	{
	  "lu12i.w %5,%3&0x80000?%3-0x100000:%3;ori %5,%5,%4;",
	  "lu12i.w %5,%3&0x80000?%3-0x100000:%3;",
	  "addi.w %5,$r0,%4&0x800?%4-0x1000:%4;",
	  "or %5,$r0,$r0;",
	};
      static const char *const li_hi_32bit[] =
	{
	  "lu32i.d %5,%2&0x80000?%2-0x100000:%2;"
	  "lu52i.d %5,%5,%1&0x800?%1-0x1000:%1;",
	  "lu52i.d %5,%5,%1&0x800?%1-0x1000:%1;",
	  "lu32i.d %5,%2&0x80000?%2-0x100000:%2;",
	  "",
	};
      do
	{
	  insns_buf[0] = '\0';
	  if (paritial_is_sext_of_prev == 0x7)
	    {
	      strcat (insns_buf, "lu52i.d %5,$r0,%1&0x800?%1-0x1000:%1;");
	      break;
	    }
	  if ((all0_bit_vec & 0x3) == 0x2)
	    strcat (insns_buf, "ori %5,$r0,%4;");
	  else
	    strcat (insns_buf, li_32bit[paritial_is_sext_of_prev & 0x3]);
	  strcat (insns_buf, li_hi_32bit[paritial_is_sext_of_prev >> 2]);
	}
      while (0);

      ret = loongarch_expand_macro (insns_buf, arg_strs, NULL, NULL,
				    sizeof (args_buf));
    }

  return ret;
}

static unsigned int pcadd_hi = 0;
#define PCADD_HI_LABEL_NAME ".Lpcadd_hi"

static char *
loongarch_pcadd_hi_label_name (unsigned int n)
{
  static char symbol_name_build[24];
  char *p = symbol_name_build;
  sprintf (p, "%s%u", PCADD_HI_LABEL_NAME, n);
  return symbol_name_build;
}

/* Accept instructions separated by ';'
 * assuming 'not starting with space and not ending with space' or pass in
 * empty c_str.  */
static void
loongarch_assemble_INSNs (char *str, unsigned int expand_from_macro)
{
  char *rest;
  size_t len_str = strlen(str);

  for (rest = str; *rest != ';' && *rest != '\0'; rest++);
  if (*rest == ';')
    *rest++ = '\0';

  if (*str == ':')
    {
      str++;
      setup_internal_label_here (strtol (str, &str, 10));
      str++;
    }

  do
    {
      if (*str == '\0')
	break;

      /* LoongArch instructions require 4-byte alignment.  When emitting
	 instructions into any section, record the appropriate section
	 alignment.  */
      record_alignment (now_seg, 2);

      struct loongarch_cl_insn the_one;
      memset (&the_one, 0, sizeof (the_one));
      the_one.name = str;
      the_one.expand_from_macro = expand_from_macro;

      for (; *str && !is_whitespace (*str); str++)
	;
      if (is_whitespace (*str))
	*str++ = '\0';

      loongarch_split_args_by_comma (str, the_one.arg_strs);
      get_loongarch_opcode (&the_one);

      /* Make a new label .Lpcadd_hi* for pcadd_lo12.  */
      if (expand_from_macro
	  && the_one.reloc_num > 0
	  && (the_one.reloc_info[0].type == BFD_RELOC_LARCH_PCADD_HI20
	      || the_one.reloc_info[0].type == BFD_RELOC_LARCH_GOT_PCADD_HI20
	      || the_one.reloc_info[0].type == BFD_RELOC_LARCH_TLS_IE_PCADD_HI20
	      || the_one.reloc_info[0].type == BFD_RELOC_LARCH_TLS_LD_PCADD_HI20
	      || the_one.reloc_info[0].type == BFD_RELOC_LARCH_TLS_GD_PCADD_HI20
	      || the_one.reloc_info[0].type == BFD_RELOC_LARCH_TLS_DESC_PCADD_HI20))
	{
	  char *name = loongarch_pcadd_hi_label_name (pcadd_hi);
	  local_symbol_make (name, now_seg, frag_now, frag_now_fix ());
	}

      /* Change symbol to .Lpcadd_hi*.  */
      if (expand_from_macro
	  && the_one.reloc_num > 0
	  && (the_one.reloc_info[0].type == BFD_RELOC_LARCH_PCADD_LO12
	      || the_one.reloc_info[0].type == BFD_RELOC_LARCH_GOT_PCADD_LO12
	      || the_one.reloc_info[0].type == BFD_RELOC_LARCH_TLS_IE_PCADD_LO12
	      || the_one.reloc_info[0].type == BFD_RELOC_LARCH_TLS_LD_PCADD_LO12
	      || the_one.reloc_info[0].type == BFD_RELOC_LARCH_TLS_GD_PCADD_LO12
	      || the_one.reloc_info[0].type == BFD_RELOC_LARCH_TLS_DESC_PCADD_LO12))
	{
	  char *name = loongarch_pcadd_hi_label_name (pcadd_hi);
	  symbolS *s = symbol_find (name);
	  if (s == NULL)
	    as_bad (_("no matched pcadd_hi label: %s"), name);
	  the_one.reloc_info[0].value.X_add_symbol = s;
	  pcadd_hi++;
	}

      if (!the_one.all_match)
	{
	  char *ss = loongarch_cat_splited_strs (the_one.arg_strs);
	  as_bad (_("no match insn: %s\t%s"), the_one.name, ss ? ss : "");
	  free(ss);
	  return;
	}

      if (check_this_insn_before_appending (&the_one) != 0)
	break;

      append_fixp_and_insn (&the_one);

      /* Expanding macro instructions.  */
      if (the_one.insn_length == 0 && the_one.insn->macro)
	{
	  unsigned int new_expand_from_macro = 0;
	  if (2 == the_one.arg_num)
	    new_expand_from_macro |= 1;
	  else if (3 == the_one.arg_num)
	    new_expand_from_macro |= 2;

	  char *c_str = loongarch_expand_macro (the_one.insn->macro,
						the_one.arg_strs,
						assember_macro_helper,
						&the_one, len_str);
	  /* The first instruction expanded from macro.  */
	  loongarch_assemble_INSNs (c_str, new_expand_from_macro);
	  free (c_str);
	}
    }
  while (0);

  /* The rest instructions expanded from macro, split by semicolon(;),
     assembly one by one.  */
  if (*rest != '\0')
    loongarch_assemble_INSNs (rest, expand_from_macro);
}

void
md_assemble (char *str)
{
  loongarch_assemble_INSNs (str, 0);
}

const char *
md_atof (int type, char *litP, int *sizeP)
{
  return ieee_md_atof (type, litP, sizeP, false);
}

void
md_number_to_chars (char *buf, valueT val, int n)
{
  number_to_chars_littleendian (buf, val, n);
}

/* On LoongArch, PC-relative offset are relative to the start of the
   current instruction.  */
long
md_pcrel_from (fixS *fixP ATTRIBUTE_UNUSED)
{
  return fixP->fx_frag->fr_address + fixP->fx_where;
}

/* Return 1 if the relocation must be forced, and 0 if the relocation
   should never be forced.  */
int
loongarch_force_relocation (struct fix *fixp)
{
  /* Ensure we emit a relocation for every reference to the global
     offset table.  */
  switch (fixp->fx_r_type)
    {
      case BFD_RELOC_LARCH_GOT_PC_HI20:
      case BFD_RELOC_LARCH_GOT_PC_LO12:
      case BFD_RELOC_LARCH_GOT64_PC_LO20:
      case BFD_RELOC_LARCH_GOT64_PC_HI12:
      case BFD_RELOC_LARCH_GOT_HI20:
      case BFD_RELOC_LARCH_GOT_LO12:
      case BFD_RELOC_LARCH_GOT64_LO20:
      case BFD_RELOC_LARCH_GOT64_HI12:
      case BFD_RELOC_LARCH_GOT_PCADD_HI20:
      case BFD_RELOC_LARCH_GOT_PCADD_LO12:
	return 1;
      default:
	break;
    }
  return generic_force_reloc (fixp);
}

/* Whether emit relocations for label subtraction in same section.  */
static bool
_loongarch_force_relocation_sub_same (segT sec,
				      fragS *addfrag,
				      fragS *subfrag)
{
  /* Not emit relocation if section has no relaxable frag.  */
  if (!sec->sec_flg1)
    return false;

  /* Not emit relocation if addsy and subsy are in the same frag.  */
  if (addfrag == subfrag)
    {
      if (addfrag->tc_frag_data.linker_relax)
	return true;
      else
	return false;
    }

  /* Emit relocation if find a frag is relaxable from addsy to subsy.  */
  fragS *s;
  for (s = subfrag; s != NULL && s != addfrag; s = s->fr_next)
    {
      if (s->tc_frag_data.linker_relax)
	return true;
    }
  if (s == addfrag)
    return false;

  for (s = addfrag; s != NULL && s != subfrag; s = s->fr_next)
    {
      if (s->tc_frag_data.linker_relax)
	return true;
    }
  if (s == subfrag)
    return false;

  return true;
}

/* Don't allow the generic code to convert fixups involving the
   subtraction of a label in the current section to pc-relative.  */
bool
loongarch_force_relocation_sub_local (fixS *fixp, segT sec ATTRIBUTE_UNUSED)
{
  if (! LARCH_opts.thin_add_sub)
    return true;

  /* LoongArch only has R_LARCH_32/64_PCREL.  BFD_RELOC_32/64 can change
     to R_LARCH_32/64_PCREL.  */
  if (fixp->fx_r_type != BFD_RELOC_32
      && fixp->fx_r_type != BFD_RELOC_64)
    return true;

  fragS *pcfrag = fixp->fx_frag;
  fragS *subfrag = symbol_get_frag (fixp->fx_subsy);
  segT subsec = S_GET_SEGMENT (fixp->fx_subsy);

  if (! _loongarch_force_relocation_sub_same (subsec, pcfrag, subfrag))
    return false;

  return true;
}

/* Use DW_LNS_fixed_advance_pc with relocations if there are linker-relaxable
   instructions between from and to symbols.  Otherwise, use special opcodes
   without relocations.  */
bool
loongarch_fixed_advance_pc (symbolS *from, symbolS *to)
{
  /* If any R_LARCH_RELAX is set by .reloc, conservatively use
     DW_LNS_fixed_advance_pc.  Because this function used before
     loongarch_frob_file_before_fix update frag and section flag.  */
  if (has_relax_reloc)
    return true;

  segT fromsec = S_GET_SEGMENT (from);
  segT tosec = S_GET_SEGMENT (to);
  if (fromsec != tosec)
    return false;
  fragS *fromfrag = symbol_get_frag (from);
  fragS *tofrag = symbol_get_frag (to);
  return _loongarch_force_relocation_sub_same (fromsec, fromfrag, tofrag);
}

/* Similar to loongarch_fixed_advance_pc, used for frag.  */
bool
loongarch_fixed_advance_pc_frag (fragS *frag)
{
  expressionS *exp = symbol_get_value_expression (frag->fr_symbol);

  if (exp->X_op != O_subtract)
    return false;
  return loongarch_fixed_advance_pc (exp->X_op_symbol, exp->X_add_symbol);
}

/* Postpone text-section label subtraction calculation until linking,
   since linker relaxations might change the deltas.  */
bool
loongarch_force_relocation_sub_same (fixS *fixp ATTRIBUTE_UNUSED, segT sec)
{
  fragS *addfrag = symbol_get_frag (fixp->fx_addsy);
  fragS *subfrag = symbol_get_frag (fixp->fx_subsy);
  return _loongarch_force_relocation_sub_same (sec, addfrag, subfrag);
}


static void fix_reloc_insn (fixS *fixP, bfd_vma reloc_val, char *buf)
{
  reloc_howto_type *howto;
  insn_t insn;
  howto = bfd_reloc_type_lookup (stdoutput, fixP->fx_r_type);

  insn = bfd_getl32 (buf);

  if (!bfd_elf_loongarch_adjust_reloc_bitsfield (NULL, howto, &reloc_val))
    as_bad_where (fixP->fx_file, fixP->fx_line, "Reloc overflow");

  insn = (insn & (insn_t)howto->src_mask)
    | ((insn & (~(insn_t)howto->dst_mask)) | reloc_val);

  bfd_putl32 (insn, buf);
}

void
md_apply_fix (fixS *fixP, valueT *valP, segT seg ATTRIBUTE_UNUSED)
{
  static int64_t stack_top;
  static int last_reloc_is_sop_push_pcrel_1 = 0;
  int last_reloc_is_sop_push_pcrel = last_reloc_is_sop_push_pcrel_1;
  segT sub_segment;
  last_reloc_is_sop_push_pcrel_1 = 0;

  char *buf = fixP->fx_frag->fr_literal + fixP->fx_where;
  switch (fixP->fx_r_type)
    {
    case BFD_RELOC_LARCH_SOP_PUSH_TLS_TPREL:
    case BFD_RELOC_LARCH_SOP_PUSH_TLS_GD:
    case BFD_RELOC_LARCH_SOP_PUSH_TLS_GOT:
    case BFD_RELOC_LARCH_TLS_LE_HI20:
    case BFD_RELOC_LARCH_TLS_LE_LO12:
    case BFD_RELOC_LARCH_TLS_LE64_LO20:
    case BFD_RELOC_LARCH_TLS_LE64_HI12:
    case BFD_RELOC_LARCH_TLS_IE_PC_HI20:
    case BFD_RELOC_LARCH_TLS_IE_PC_LO12:
    case BFD_RELOC_LARCH_TLS_IE64_PC_LO20:
    case BFD_RELOC_LARCH_TLS_IE64_PC_HI12:
    case BFD_RELOC_LARCH_TLS_IE_HI20:
    case BFD_RELOC_LARCH_TLS_IE_LO12:
    case BFD_RELOC_LARCH_TLS_IE64_LO20:
    case BFD_RELOC_LARCH_TLS_IE64_HI12:
    case BFD_RELOC_LARCH_TLS_LD_PC_HI20:
    case BFD_RELOC_LARCH_TLS_LD_HI20:
    case BFD_RELOC_LARCH_TLS_GD_PC_HI20:
    case BFD_RELOC_LARCH_TLS_GD_HI20:
    case BFD_RELOC_LARCH_TLS_DESC_PC_HI20:
    case BFD_RELOC_LARCH_TLS_DESC_PC_LO12:
    case BFD_RELOC_LARCH_TLS_DESC64_PC_LO20:
    case BFD_RELOC_LARCH_TLS_DESC64_PC_HI12:
    case BFD_RELOC_LARCH_TLS_DESC_HI20:
    case BFD_RELOC_LARCH_TLS_DESC_LO12:
    case BFD_RELOC_LARCH_TLS_DESC64_LO20:
    case BFD_RELOC_LARCH_TLS_DESC64_HI12:
    case BFD_RELOC_LARCH_TLS_LE_ADD_R:
    case BFD_RELOC_LARCH_TLS_LE_HI20_R:
    case BFD_RELOC_LARCH_TLS_LE_LO12_R:
    case BFD_RELOC_LARCH_TLS_IE_PCADD_HI20:
    case BFD_RELOC_LARCH_TLS_LD_PCADD_HI20:
    case BFD_RELOC_LARCH_TLS_GD_PCADD_HI20:
    case BFD_RELOC_LARCH_TLS_DESC_PCADD_HI20:
      /* Add tls lo (got_lo reloc type).  */
      if (fixP->fx_addsy == NULL)
	as_bad_where (fixP->fx_file, fixP->fx_line,
		      _("Relocation against a constant"));
      S_SET_THREAD_LOCAL (fixP->fx_addsy);
      break;

    case BFD_RELOC_LARCH_SOP_PUSH_PCREL:
      if (fixP->fx_addsy == NULL)
	as_bad_where (fixP->fx_file, fixP->fx_line,
		      _("Relocation against a constant"));

      last_reloc_is_sop_push_pcrel_1 = 1;
      if (S_GET_SEGMENT (fixP->fx_addsy) == seg)
	stack_top = (S_GET_VALUE (fixP->fx_addsy) + fixP->fx_offset
		     - (fixP->fx_where + fixP->fx_frag->fr_address));
      else
	stack_top = 0;
      break;

    case BFD_RELOC_LARCH_TLS_DESC_LD:
    case BFD_RELOC_LARCH_TLS_DESC_CALL:
      break;

    case BFD_RELOC_LARCH_SOP_POP_32_S_10_5:
    case BFD_RELOC_LARCH_SOP_POP_32_S_10_12:
    case BFD_RELOC_LARCH_SOP_POP_32_U_10_12:
    case BFD_RELOC_LARCH_SOP_POP_32_S_10_16:
    case BFD_RELOC_LARCH_SOP_POP_32_S_10_16_S2:
    case BFD_RELOC_LARCH_SOP_POP_32_S_5_20:
    case BFD_RELOC_LARCH_SOP_POP_32_U:
    case BFD_RELOC_LARCH_SOP_POP_32_S_0_5_10_16_S2:
    case BFD_RELOC_LARCH_SOP_POP_32_S_0_10_10_16_S2:
      if (!last_reloc_is_sop_push_pcrel)
	break;

      fix_reloc_insn (fixP, (bfd_vma)stack_top, buf);
      break;

    case BFD_RELOC_64:
    case BFD_RELOC_32:
      /* If symbol in .eh_frame the address may be adjusted, and contents of
	 .eh_frame will be adjusted, so use pc-relative relocation for FDE
	 initial location.
	 The Option of mthin-add-sub does not affect the generation of
	 R_LARCH_32_PCREL relocation in .eh_frame.  */
      if (fixP->fx_r_type == BFD_RELOC_32
	  && fixP->fx_addsy && fixP->fx_subsy
	  && (sub_segment = S_GET_SEGMENT (fixP->fx_subsy))
	  && strcmp (sub_segment->name, ".eh_frame") == 0
	  && S_GET_VALUE (fixP->fx_subsy)
	  == fixP->fx_frag->fr_address + fixP->fx_where)
	{
	  fixP->fx_r_type = BFD_RELOC_32_PCREL;
	  fixP->fx_subsy = NULL;
	  break;
	}
      else if (fixP->fx_pcrel && LARCH_opts.thin_add_sub)
	{
	  switch (fixP->fx_r_type)
	    {
	    case BFD_RELOC_64:
	      fixP->fx_r_type = BFD_RELOC_64_PCREL;
	      break;
	    case BFD_RELOC_32:
	      fixP->fx_r_type = BFD_RELOC_32_PCREL;
	      break;
	    default:
	      break;
	    }
	}
      else
	{
	  /* For .long 0x2eef - 1b, fx_addsy is set to NULL in fixup_segment.
	     If fx_addsy and fx_subsy both is NULL, no need to emit relocations.
	     If fx_sybsy is not NULL, fake up a local symbol in the absolute
	     section, just as fixup_segment dose for fx_pcrel relocations.  */
	  if (fixP->fx_addsy == NULL
	      && fixP->fx_subsy != NULL)
	    fixP->fx_addsy = abs_section_sym;

	  /* For .4byte/.8byte symbol, fx_addsy is not NULL, fx_subsy is NULL.
	     Not need to enter this if branch, just emit R_LARCH_32/64 directly.
	     BFD_RELOC_32/64 -> R_LARCH_32/64.  */
	  if (fixP->fx_addsy && fixP->fx_subsy)
	    {
	      fixP->fx_next = xmemdup (fixP, sizeof (*fixP), sizeof (*fixP));
	      fixP->fx_next->fx_addsy = fixP->fx_subsy;
	      fixP->fx_next->fx_subsy = NULL;
	      fixP->fx_next->fx_offset = 0;
	      fixP->fx_subsy = NULL;

	      switch (fixP->fx_r_type)
		{
		case BFD_RELOC_64:
		  fixP->fx_r_type = BFD_RELOC_LARCH_ADD64;
		  fixP->fx_next->fx_r_type = BFD_RELOC_LARCH_SUB64;
		  break;
		case BFD_RELOC_32:
		  fixP->fx_r_type = BFD_RELOC_LARCH_ADD32;
		  fixP->fx_next->fx_r_type = BFD_RELOC_LARCH_SUB32;
		  break;
		default:
		  break;
		}

	      /* Because we use ADD/SUB relocations, clear the position
		 to avoid the linker adding an extra value.  */
	      md_number_to_chars (buf, 0, fixP->fx_size);
	    }
	}

      /* If all symbols are resolved, write the value without emitting
	 relocatiosn.  */
      if (fixP->fx_addsy == NULL
	  && fixP->fx_subsy == NULL)
	{
	  fixP->fx_done = 1;
	  md_number_to_chars (buf, *valP, fixP->fx_size);
	}
      break;

    case BFD_RELOC_24:
    case BFD_RELOC_16:
    case BFD_RELOC_8:
      /* Similar with BFD_RELOC_64/32.  */
      if (fixP->fx_addsy == NULL
	  && fixP->fx_subsy != NULL)
	fixP->fx_addsy = abs_section_sym;

      /* For .byte/.2byte/.3byte(if supported) symbol, fx_addsy is not NULL,
	 fx_subsy is NULL.  There are no corresponding R_LARCH_8/16/24, need
	 to enter this if branch to emit R_LARCH_ADD8/16/24.
	 BFD_RELOC_8/16/24 -> BFD_RELOC_LARCH_ADD8/16/24 -> R_LARCH_ADD8/16/24.  */
      if (fixP->fx_addsy)
	{
	  switch (fixP->fx_r_type)
	    {
	    case BFD_RELOC_24:
	      fixP->fx_r_type = BFD_RELOC_LARCH_ADD24;
	      break;
	    case BFD_RELOC_16:
	      fixP->fx_r_type = BFD_RELOC_LARCH_ADD16;
	      break;
	    case BFD_RELOC_8:
	      fixP->fx_r_type = BFD_RELOC_LARCH_ADD8;
	      break;
	    default:
	      break;
	    }

	  if (fixP->fx_subsy != NULL)
	    {
	      fixP->fx_next = xmemdup (fixP, sizeof (*fixP), sizeof (*fixP));
	      fixP->fx_next->fx_addsy = fixP->fx_subsy;
	      fixP->fx_next->fx_subsy = NULL;
	      fixP->fx_next->fx_offset = 0;
	      fixP->fx_subsy = NULL;

	      switch (fixP->fx_r_type)
		{
		case BFD_RELOC_LARCH_ADD24:
		  fixP->fx_next->fx_r_type = BFD_RELOC_LARCH_SUB24;
		  break;
		case BFD_RELOC_LARCH_ADD16:
		  fixP->fx_next->fx_r_type = BFD_RELOC_LARCH_SUB16;
		  break;
		case BFD_RELOC_LARCH_ADD8:
		  fixP->fx_next->fx_r_type = BFD_RELOC_LARCH_SUB8;
		  break;
		default:
		  break;
		}
	    }

	  md_number_to_chars (buf, 0, fixP->fx_size);
	}

      if (fixP->fx_addsy == NULL
	  && fixP->fx_subsy == NULL)
	{
	  fixP->fx_done = 1;
	  md_number_to_chars (buf, *valP, fixP->fx_size);
	}
      break;

    case BFD_RELOC_LARCH_CFA:
      {
	unsigned int subtype;
	fragS *opfrag = (fragS *) fixP->fx_frag->fr_opcode;
	subtype = bfd_get_8 (NULL, opfrag->fr_literal + fixP->fx_where);

	/* Update to the real size after relax_segment.  */
	if (subtype == DW_CFA_advance_loc2)
	  fixP->fx_size = 2;
	if (subtype == DW_CFA_advance_loc4)
	  fixP->fx_size = 4;

	if (fixP->fx_addsy && fixP->fx_subsy)
	  {
	    fixP->fx_next = xmemdup (fixP, sizeof (*fixP), sizeof (*fixP));
	    fixP->fx_next->fx_addsy = fixP->fx_subsy;
	    fixP->fx_next->fx_subsy = NULL;
	    fixP->fx_next->fx_offset = 0;
	    fixP->fx_subsy = NULL;

	    offsetT loc;
	    loc = fixP->fx_frag->fr_fix - (subtype & 7);
	    switch (subtype)
	      {
	      case DW_CFA_advance_loc1:
		fixP->fx_where = loc + 1;
		fixP->fx_next->fx_where = loc + 1;
		fixP->fx_r_type = BFD_RELOC_LARCH_ADD8;
		fixP->fx_next->fx_r_type = BFD_RELOC_LARCH_SUB8;
		md_number_to_chars (buf+1, 0, fixP->fx_size);
		break;

	      case DW_CFA_advance_loc2:
		fixP->fx_where = loc + 1;
		fixP->fx_next->fx_where = loc + 1;
		fixP->fx_r_type = BFD_RELOC_LARCH_ADD16;
		fixP->fx_next->fx_r_type = BFD_RELOC_LARCH_SUB16;
		md_number_to_chars (buf+1, 0, fixP->fx_size);
		break;

	      case DW_CFA_advance_loc4:
		fixP->fx_where = loc;
		fixP->fx_next->fx_where = loc;
		fixP->fx_r_type = BFD_RELOC_LARCH_ADD32;
		fixP->fx_next->fx_r_type = BFD_RELOC_LARCH_SUB32;
		md_number_to_chars (buf+1, 0, fixP->fx_size);
		break;

	      default:
		if (subtype < 0x80 && (subtype & 0x40))
		  {
		    /* DW_CFA_advance_loc.  */
		    fixP->fx_frag = opfrag;
		    fixP->fx_next->fx_frag = fixP->fx_frag;
		    fixP->fx_r_type = BFD_RELOC_LARCH_ADD6;
		    fixP->fx_next->fx_r_type = BFD_RELOC_LARCH_SUB6;
		    md_number_to_chars (buf, 0x40, fixP->fx_size);
		  }
		else
		  as_fatal (_("internal: bad CFA value #%d"), subtype);
		break;
	      }
	  }

	if (fixP->fx_addsy == NULL)
	  fixP->fx_done = 1;
      }
      break;

    case BFD_RELOC_LARCH_B16:
    case BFD_RELOC_LARCH_B21:
    case BFD_RELOC_LARCH_B26:
      if (fixP->fx_addsy == NULL)
	{
	  as_bad_where (fixP->fx_file, fixP->fx_line,
			_ ("Relocation against a constant."));
	}
      if (S_GET_SEGMENT (fixP->fx_addsy) == seg
	  && !S_FORCE_RELOC (fixP->fx_addsy, 1))
	{
	  int64_t sym_addend = S_GET_VALUE (fixP->fx_addsy) + fixP->fx_offset;
	  int64_t pc = fixP->fx_where + fixP->fx_frag->fr_address;
	  fix_reloc_insn (fixP, sym_addend - pc, buf);

	  /* If relax, symbol value may change at link time, so reloc need to
	     be saved.  */
	  fragS *addfrag = symbol_get_frag (fixP->fx_addsy);
	  if (! _loongarch_force_relocation_sub_same (seg,
						      addfrag,
						      fixP->fx_frag))
	    fixP->fx_done = 1;
	}
      break;

    /* Because ADD_ULEB128/SUB_ULEB128 always occur in pairs.
       So just deal with one is ok.
    case BFD_RELOC_LARCH_ADD_ULEB128:  */
    case BFD_RELOC_LARCH_SUB_ULEB128:
      {
	/* Clean the uleb128 value to 0. Do not reduce the length.  */
	for (bfd_byte *ptr = (bfd_byte *)buf; *ptr &= 0x80; ++ptr)
	  /* Nothing.  */;
	break;
      }

    default:
      break;
    }
}

/* Estimate the size of a frag before relaxing.  */

int
md_estimate_size_before_relax (fragS *fragp, asection *sec ATTRIBUTE_UNUSED)
{
  /* align pseudo instunctions.  */
  if (rs_align_code == fragp->fr_subtype)
    {
      offsetT nop_bytes;
      if (NULL == fragp->fr_symbol)
	nop_bytes = fragp->fr_offset;
      else
	nop_bytes = ALIGN_MAX_NOP_BYTES (fragp->fr_offset);

      /* Normally, nop_bytes should be >= 4.  */
      gas_assert (nop_bytes >= 4);

      /* Reserve all nop bytes.  */
      return (fragp->fr_var = nop_bytes);
    }
  else if (RELAX_BRANCH (fragp->fr_subtype))
    /* Branch instructions have 4 bytes fr_var.  */
    return (fragp->fr_var = 4);

  return 0;
}

/* Translate internal representation of relocation info to BFD target
   format.  */
arelent *
tc_gen_reloc (asection *section ATTRIBUTE_UNUSED, fixS *fixp)
{
  arelent *reloc;

  reloc = notes_alloc (sizeof (arelent));
  reloc->sym_ptr_ptr = notes_alloc (sizeof (asymbol *));
  *reloc->sym_ptr_ptr = symbol_get_bfdsym (fixp->fx_addsy);
  reloc->address = fixp->fx_frag->fr_address + fixp->fx_where;
  reloc->addend = fixp->fx_offset;

  reloc->howto = bfd_reloc_type_lookup (stdoutput, fixp->fx_r_type);
  if (reloc->howto == NULL)
    {
      as_bad_where (fixp->fx_file, fixp->fx_line,
		    _("cannot represent %s relocation in object file"),
		    bfd_get_reloc_code_name (fixp->fx_r_type));
      return NULL;
    }

  return reloc;
}

/* Standard calling conventions leave the CFA at SP on entry.  */
void
loongarch_cfi_frame_initial_instructions (void)
{
  cfi_add_CFA_def_cfa_register (3 /* $sp */);
}

/* Convert REGNAME to a DWARF register number.  */
int
tc_loongarch_regname_to_dw2regnum (char *regname)
{
  int reg;

  /* Look up in the general purpose register table.  */
  if ((reg = str_hash_find_int (cfi_r_htab, regname)) >= 0)
    return reg;

  /* Look up in the floating point register table.  */
  if ((reg = str_hash_find_int (cfi_f_htab, regname)) >= 0)
    return reg + 32;

  as_bad (_("unknown register `%s`"), regname);
  return -1;
}

/* Derived from tc_parse_to_dw2regnum, but excluding the case where
   the prefix '%'.  */
void
tc_loongarch_parse_to_dw2regnum (expressionS *exp)
{
  SKIP_WHITESPACE ();
  if (is_name_beginner (*input_line_pointer))
    {
      char *name, c;

      c = get_symbol_name (& name);

      exp->X_op = O_constant;
      exp->X_add_number = tc_loongarch_regname_to_dw2regnum (name);

      restore_line_pointer (c);
    }
  else
    expression_and_evaluate (exp);
}

/* Convert an rs_machine_dependent alignment frag before the first
   linker-relaxable instruction into an ordinary rs_align_code frag.
   GAS will compute the exact NOP count from the final addresses, so no
   R_LARCH_ALIGN is emitted.  */
static void
loongarch_resolve_align_before_relax (fragS *frag)
{
  int n = 0; /* Alignment.  */
  int max = 0; /* Maximum number of bytes can be skipped.  */
  if (frag->fr_symbol == NULL) /* No third maximum expression.  */
    {
      offsetT align_bytes = frag->fr_offset + 4;
      while (align_bytes > 1)
	{
	  align_bytes >>= 1;
	  n++;
	}
    }
  else
    {
      n = frag->fr_offset & 0xff;
      max = frag->fr_offset >> 8;
    }

  frag->fr_type = rs_align_code;
  frag->fr_fix = 0;
  frag->fr_var = 1;
  frag->fr_offset = n;
  frag->fr_subtype = max;
  frag->fr_symbol = NULL;
  frag->tc_frag_data.linker_relax = false;
}

void
loongarch_pre_output_hook (void)
{
  segT sec;
  const frchainS *frch;

  if (!LARCH_opts.relax)
    return;

  /* Save the current segment info.  */
  segT seg = now_seg;
  subsegT subseg = now_subseg;

  for (sec = stdoutput->sections; sec; sec = sec->next)
    for (frch = seg_info (sec)->frchainP; frch; frch = frch->frch_next)
      {
	fragS *frag;
	bool seen_relax = false;

	for (frag = frch->frch_root; frag; frag = frag->fr_next)
	  {
	    if (frag->fr_type == rs_cfa)
	      {
		expressionS exp;
		expressionS *symval;

		symval = symbol_get_value_expression (frag->fr_symbol);
		exp.X_op = O_subtract;
		exp.X_add_symbol = symval->X_add_symbol;
		exp.X_add_number = 0;
		exp.X_op_symbol = symval->X_op_symbol;

		/* We must set the segment before creating a frag after all
		   frag chains have been chained together.  */
		subseg_set (sec, frch->frch_subseg);

		/* Set the size to 1 temporary.  The size may change in
		   relax_segment. Update to the real size in md_apply_fix.  */
		fix_new_exp (frag, (int) frag->fr_offset, 1, &exp, 0,
			     BFD_RELOC_LARCH_CFA);
	      }
	    else if (frag->fr_type == rs_machine_dependent
		     && frag->fr_subtype == rs_align_code
		     && ! has_relax_reloc
		     && ! seen_relax)
	      loongarch_resolve_align_before_relax (frag);

	    if (frag->tc_frag_data.linker_relax)
	      seen_relax = true;
	  }
      }

  /* Restore the original segment info.  */
  subseg_set (seg, subseg);
}

/* Called after size_seg and before fix_segment, when reloc addresses are final.
   Mark the frag and section targeted by each .reloc *, R_LARCH_RELAX as
   linker-relaxable, then update sec_flg1 from the remaining linker-relaxable
   frags.  */
void
loongarch_frob_file_before_fix (void)
{
  if (! LARCH_opts.relax)
    return;

  if (has_relax_reloc)
    for (struct reloc_list *r = reloc_list; r != NULL; r = r->next)
      {
	segT sec = r->u.b.sec;

	if (sec == NULL || (sec->flags & SEC_CODE) == 0)
	  continue;

	if (r->u.b.r.howto->type != R_LARCH_RELAX)
	  continue;

	segment_info_type *seginfo = seg_info (sec);
	if (seginfo == NULL)
	  continue;

	fragS *frag = get_frag_for_address (NULL, seginfo, r->u.b.r.address);
	if (frag == NULL)
	  continue;

	sec->sec_flg1 = true;
	frag->tc_frag_data.linker_relax = true;
      }

  /* Update sec_flg1 because converting an rs_machine_dependent align frag
     to rs_align_code may clear sec_flg1.  */
  for (segT sec = stdoutput->sections; sec != NULL; sec = sec->next)
    {
      segment_info_type *seginfo = seg_info (sec);

      if (seginfo == NULL || seginfo->frchainP == NULL)
	{
	  sec->sec_flg1 = false;
	  continue;
	}

      bool has_relax_frag = false;
      for (fragS *frag = seginfo->frchainP->frch_root;
	   frag != NULL; frag = frag->fr_next)
	if (frag->tc_frag_data.linker_relax)
	  {
	    has_relax_frag = true;
	    break;
	  }

      sec->sec_flg1 = has_relax_frag;
    }
}

void
md_show_usage (FILE *stream)
{
  fprintf (stream, _("LARCH options:\n"));
  /* FIXME */
  fprintf (stream, _("\
  -mthin-add-sub	  Convert a pair of R_LARCH_ADD32/64 and R_LARCH_SUB32/64 to\n\
			  R_LARCH_32/64_PCREL as much as possible\n\
			  The option does not affect the generation of R_LARCH_32_PCREL\n\
			  relocations in .eh_frame\n\
  -mignore-start-align	  Ignore .align if it is at the start of a section. This option\n\
			  can't be used when partial linking (ld -r).\n"));
}

static void
loongarch_make_nops (char *buf, bfd_vma bytes)
{
  bfd_vma i = 0;

  /* Fill with 4-byte NOPs.  */
  for ( ; i < bytes; i += 4)
    number_to_chars_littleendian (buf + i, LARCH_NOP, 4);
}

/* Called from md_do_align.  Used to create an alignment frag in a
   code section by emitting a worst-case NOP sequence that the linker
   will later relax to the correct number of NOPs.  We can't compute
   the correct alignment now because of other linker relaxations.  */

bool
loongarch_frag_align_code (int n, int max)
{
  char *nops;
  symbolS *s = NULL;

  /* When not relaxing, loongarch_handle_align handles code alignment.  */
  if (!LARCH_opts.relax)
    return false;

  bfd_vma align_bytes = (bfd_vma) 1 << n;
  bfd_vma worst_case_bytes = align_bytes - 4;
  bfd_vma addend = worst_case_bytes;
  bool align_max = max > 0 && (bfd_vma) max < worst_case_bytes;

  /* If we are moving to a smaller alignment than the instruction size, then no
     alignment is required.  */
  if (align_bytes <= 4)
    return true;

  /* If max <= 0, ignore max.
     If max >= worst_case_bytes, max has no effect.
     Similar to gas/write.c relax_segment function rs_align_code case:
     if (fragP->fr_subtype != 0 && offset > fragP->fr_subtype).  */
  if (align_max)
    {
      s = get_align_symbol (now_seg);
      if (!s)
	as_fatal (_("internal error: cannot get align symbol"));
      addend = ALIGN_MAX_ADDEND (n, max);
    }

  /* Start a new frag only used for alignment.  */
  frag_wane (frag_now);
  frag_new (0);

  frag_grow (worst_case_bytes);
  /* frag_new in frag_var start a new frag, save frag_now before frag_var.  */
  fragS *align_frag = frag_now;
  /* Use relaxable frag for .align.
     If .align before the first relax reloc, no need to align reloc.  */
  nops = frag_var (rs_machine_dependent, worst_case_bytes, worst_case_bytes,
		   rs_align_code, s, addend, NULL);
  /* TC_FRAG_INIT in frag_var resets this flag, so set it after frag_var.  */
  align_frag->tc_frag_data.linker_relax = true;
  /* This frag may be converted to rs_align_code, reset sec_flg1 in
     loongarch_frob_file_before_fix.  */
  now_seg->sec_flg1 = true;

  /* Default write NOP for aligned bytes.  */
  loongarch_make_nops (nops, worst_case_bytes);

  return true;
}

/* Fill in an rs_align_code fragment.  We want to fill 'andi $r0,$r0,0'.  */
void
loongarch_handle_align (fragS *fragp)
{
  /* char nop_opcode; */
  char *p;
  int bytes, size, excess;
  valueT opcode;

  if (fragp->fr_type != rs_align_code)
    return;

  struct loongarch_cl_insn nop =
    { .name = "andi", .arg_strs = { "$r0", "$r0", "0", NULL } };

  get_loongarch_opcode (&nop);
  gas_assert (nop.all_match);

  p = fragp->fr_literal + fragp->fr_fix;
  opcode = nop.insn_bin;
  size = 4;

  bytes = fragp->fr_next->fr_address - fragp->fr_address - fragp->fr_fix;
  excess = bytes % size;

  gas_assert (excess < 4);
  fragp->fr_fix += excess;

  while (excess-- != 0)
    *p++ = 0;

  md_number_to_chars (p, opcode, size);
  fragp->fr_var = size;
}


/* Whether force relocation for label subtraction calculation,
   sincc linker relaxation might change the deltas.  */

static bool
loongarch_force_reloc_sub (symbolS *addsy, symbolS *subsy)
{
  segT addsec = S_GET_SEGMENT (addsy);
  segT subsec = S_GET_SEGMENT (subsy);
  if (addsec != subsec)
    return true;

  fragS *addfrag = symbol_get_frag (addsy);
  fragS *subfrag = symbol_get_frag (subsy);
  return _loongarch_force_relocation_sub_same (addsec, addfrag, subfrag);
}


/* Scan uleb128 subtraction expressions and insert fixups for them.
   e.g., .uleb128 .L1 - .L0
   Because relaxation may change the value of the subtraction, we
   must resolve them at link-time.  */

static void
loongarch_insert_uleb128_fixes (bfd *abfd ATTRIBUTE_UNUSED,
		      asection *sec, void *xxx ATTRIBUTE_UNUSED)
{
  segment_info_type *seginfo = seg_info (sec);
  struct frag *fragP;

  subseg_set (sec, 0);

  for (fragP = seginfo->frchainP->frch_root;
       fragP; fragP = fragP->fr_next)
    {
      expressionS *exp, *exp_dup;

      if (fragP->fr_type != rs_leb128  || fragP->fr_symbol == NULL)
	continue;

      exp = symbol_get_value_expression (fragP->fr_symbol);

      if (exp->X_op != O_subtract)
	continue;

      /* FIXME: Skip for .sleb128.  */
      if (fragP->fr_subtype != 0)
	continue;

      if (! loongarch_force_reloc_sub (exp->X_add_symbol, exp->X_op_symbol))
	continue;

      exp_dup = xmemdup (exp, sizeof (*exp), sizeof (*exp));
      exp_dup->X_op = O_symbol;
      exp_dup->X_op_symbol = NULL;

      exp_dup->X_add_symbol = exp->X_add_symbol;
      fix_new_exp (fragP, fragP->fr_fix, 0,
		   exp_dup, 0, BFD_RELOC_LARCH_ADD_ULEB128);

      /* From binutils/testsuite/binutils-all/dw5.S
	 section .debug_rnglists
	 .uleb128 .Letext0-.Ltext0    Range length (*.LLRL2)
    Offset             Info             Type               Symbol's Value  Symbol's Name + Addend
0000000000000015  0000000200000079 R_LARCH_ADD_ULEB128    0000000000000000 .text + 2
0000000000000015  000000020000007a R_LARCH_SUB_ULEB128    0000000000000000 .text + 0.  */

      /* Only the ADD_ULEB128 has X_add_number (Addend)?  */
      exp_dup->X_add_number = 0;
      exp_dup->X_add_symbol = exp->X_op_symbol;
      fix_new_exp (fragP, fragP->fr_fix, 0,
		   exp_dup, 0, BFD_RELOC_LARCH_SUB_ULEB128);
    }
}

/* If any .reloc *, R_LARCH_RELAX is present.  */
static bool
loongarch_has_relax_reloc (void)
{
  for (struct reloc_list *r = reloc_list; r != NULL; r = r->next)
    if (r->u.a.howto->type == R_LARCH_RELAX)
      return true;

  return false;
}

void
loongarch_md_finish (void)
{
  if (LARCH_opts.relax)
    {
      has_relax_reloc = loongarch_has_relax_reloc ();
      /* Insert relocations for uleb128 directives, so the values can be
	 recomputed at link time.  */
      bfd_map_over_sections (stdoutput, loongarch_insert_uleb128_fixes, NULL);
    }
}

void
loongarch_elf_final_processing (void)
{
  elf_elfheader (stdoutput)->e_flags = LARCH_opts.ase_abi;
}

/* Compute the length of a branch sequence, and adjust the stored length
   accordingly.  If FRAGP is NULL, the worst-case length is returned.  */
static unsigned
loongarch_relaxed_branch_length (fragS *fragp, asection *sec, int update)
{
  int length = 4;

  if (!fragp)
    return 8;

  if (fragp->fr_symbol != NULL
      && S_IS_DEFINED (fragp->fr_symbol)
      && !S_IS_WEAK (fragp->fr_symbol)
      && sec == S_GET_SEGMENT (fragp->fr_symbol))
    {
      offsetT val = S_GET_VALUE (fragp->fr_symbol) + fragp->fr_offset;

      val -= fragp->fr_address + fragp->fr_fix;

      if (RELAX_BRANCH_16 == fragp->fr_subtype
	  && OUT_OF_RANGE (val, 16, 2))
	{
	  length = 8;
	  if (update)
	    fragp->fr_subtype = RELAX_BRANCH_26;
	}

      if (RELAX_BRANCH_21 == fragp->fr_subtype
	  && OUT_OF_RANGE (val, 21, 2))
	{
	  length = 8;
	  if (update)
	    fragp->fr_subtype = RELAX_BRANCH_26;
	}

      if (RELAX_BRANCH_26 == fragp->fr_subtype)
	length = 8;
    }

  return length;
}

int
loongarch_relax_frag (asection *sec, fragS *fragp,
		      long stretch ATTRIBUTE_UNUSED)
{
  if (RELAX_BRANCH (fragp->fr_subtype))
    {
      offsetT old_var = fragp->fr_var;
      fragp->fr_var = loongarch_relaxed_branch_length (fragp, sec, true);
      return fragp->fr_var - old_var;
    }
  else if (rs_align_code == fragp->fr_subtype)
    {
      offsetT nop_bytes;
      if (NULL == fragp->fr_symbol)
	nop_bytes = fragp->fr_offset;
      else
	nop_bytes = ALIGN_MAX_NOP_BYTES (fragp->fr_offset);

      /* Normally, nop_bytes should be >= 4.  */
      gas_assert (nop_bytes >= 4);

      /* Reserve all nops, no change.  */
      return 0;
    }
  return 0;
}

/* Expand far branches to multi-instruction sequences.
   Branch instructions:
   beq, bne, blt, bgt, bltz, bgtz, ble, bge, blez, bgez
   bltu, bgtu, bleu, bgeu
   beqz, bnez, bceqz, bcnez.  */

static void
loongarch_convert_frag_branch (fragS *fragp)
{
  char *buf;
  expressionS exp;
  fixS *fixp;
  insn_t insn;

  buf = fragp->fr_literal + fragp->fr_fix;

  exp.X_op = O_symbol;
  exp.X_add_symbol = fragp->fr_symbol;
  exp.X_add_number = fragp->fr_offset;

  gas_assert ((fragp->fr_subtype & 0xf) == fragp->fr_var);

  /* blt $t0, $t1, .L1
     nop
     change to:
     bge $t0, $t1, .L2
     b .L1
   .L2:
     nop  */
  switch (fragp->fr_subtype)
    {
    case RELAX_BRANCH_26:
      insn = bfd_getl32 (buf);
      /* Invert the branch condition.  */
      if (LARCH_INSN_FLOAT_BRANCH (insn))
	insn ^= LARCH_FLOAT_BRANCH_INVERT_BIT;
      else
	insn ^= LARCH_BRANCH_INVERT_BIT;
      insn |= ENCODE_BRANCH16_IMM (8);  /* Set target to PC + 8.  */
      bfd_putl32 (insn, buf);
      buf += 4;

      /* Add the B instruction and jump to the original target.  */
      bfd_putl32 (LARCH_B, buf);
      fixp = fix_new_exp (fragp, buf - fragp->fr_literal,
			  4, &exp, false, BFD_RELOC_LARCH_B26);
      buf += 4;
      break;
    case RELAX_BRANCH_21:
      fixp = fix_new_exp (fragp, buf - fragp->fr_literal,
			  4, &exp, false, BFD_RELOC_LARCH_B21);
      buf += 4;
      break;
    case RELAX_BRANCH_16:
      fixp = fix_new_exp (fragp, buf - fragp->fr_literal,
			  4, &exp, false, BFD_RELOC_LARCH_B16);
      buf += 4;
      break;

    default:
      abort();
    }

  fixp->fx_file = fragp->fr_file;
  fixp->fx_line = fragp->fr_line;

  gas_assert (buf == fragp->fr_literal + fragp->fr_fix + fragp->fr_var);

  fragp->fr_fix += fragp->fr_var;
}

/*  Relax .align frag.  */

static void
loongarch_convert_frag_align (fragS *fragp, asection *sec ATTRIBUTE_UNUSED)
{
  char *buf = fragp->fr_literal + fragp->fr_fix;

  offsetT nop_bytes;
  if (NULL == fragp->fr_symbol)
    nop_bytes = fragp->fr_offset;
  else
    nop_bytes = ALIGN_MAX_NOP_BYTES (fragp->fr_offset);

  /* Normally, nop_bytes should be >= 4.  */
  gas_assert (nop_bytes >= 4);

  expressionS exp;
  exp.X_op = O_symbol;
  exp.X_add_symbol = fragp->fr_symbol;
  exp.X_add_number = fragp->fr_offset;

  fixS *fixp = fix_new_exp (fragp, buf - fragp->fr_literal, nop_bytes,
			    &exp, false, BFD_RELOC_LARCH_ALIGN);
  fixp->fx_file = fragp->fr_file;
  fixp->fx_line = fragp->fr_line;

  buf += nop_bytes;
  gas_assert (buf == fragp->fr_literal + fragp->fr_fix + fragp->fr_var);

  fragp->fr_fix += fragp->fr_var;
}

/* Relax a machine dependent frag.  */

void
md_convert_frag (bfd *abfd ATTRIBUTE_UNUSED, segT asec, fragS *fragp)
{
  gas_assert (RELAX_BRANCH (fragp->fr_subtype)
	      || rs_align_code == fragp->fr_subtype);
  if (RELAX_BRANCH (fragp->fr_subtype))
    loongarch_convert_frag_branch (fragp);
  else if (rs_align_code == fragp->fr_subtype)
    loongarch_convert_frag_align (fragp, asec);
}
