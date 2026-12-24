/* RISC-V-specific support for NN-bit ELF.
   Copyright (C) 2011-2026 Free Software Foundation, Inc.

   Contributed by Andrew Waterman (andrew@sifive.com).
   Based on TILE-Gx and MIPS targets.

   This file is part of BFD, the Binary File Descriptor library.

   This program is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3 of the License, or
   (at your option) any later version.

   This program is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with this program; see the file COPYING3. If not,
   see <http://www.gnu.org/licenses/>.  */

/* This file handles RISC-V ELF targets.  */

#include "sysdep.h"
#include "bfd.h"
#include "libbfd.h"
#include "bfdlink.h"
#include "genlink.h"
#include "hashtab.h"
#include "elf-bfd.h"
#include "elfxx-riscv.h"
#include "elf/riscv.h"
#include "opcode/riscv.h"
#include "objalloc.h"

#include <limits.h>
#ifndef CHAR_BIT
#define CHAR_BIT 8
#endif

/* True if dynamic relocation is needed.  If we are creating a shared library,
   and this is a reloc against a global symbol, or a non PC relative reloc
   against a local symbol, then we need to copy the reloc into the shared
   library.  However, if we are linking with -Bsymbolic, we do not need to
   copy a reloc against a global symbol which is defined in an object we are
   including in the link (i.e., DEF_REGULAR is set).

   At this point we have not seen all the input files, so it is possible that
   DEF_REGULAR is not set now but will be set later (it is never cleared).
   In case of a weak definition, DEF_REGULAR may be cleared later by a strong
   definition in a shared library.  We account for that possibility below by
   storing information in the relocs_copied field of the hash table entry.
   A similar situation occurs when creating shared libraries and symbol
   visibility changes render the symbol local.

   If on the other hand, we are creating an executable, we may need to keep
   relocations for symbols satisfied by a dynamic library if we manage to
   avoid copy relocs for the symbol.

   Generate dynamic pointer relocation against STT_GNU_IFUNC symbol in the
   non-code section (R_RISCV_32/R_RISCV_64).  */
#define RISCV_NEED_DYNAMIC_RELOC(PCREL, INFO, H, SEC) \
  ((bfd_link_pic (INFO) \
    && ((SEC)->flags & SEC_ALLOC) != 0 \
    && (!(PCREL) \
	|| ((H) != NULL \
	    && (!(INFO)->symbolic \
		|| (H)->root.type == bfd_link_hash_defweak \
		|| !(H)->def_regular)))) \
   || (!bfd_link_pic (INFO) \
       && ((SEC)->flags & SEC_ALLOC) != 0 \
       && (H) != NULL \
       && ((H)->root.type == bfd_link_hash_defweak \
	   || !(H)->def_regular)) \
   || (!bfd_link_pic (INFO) \
       && (H) != NULL \
       && (H)->type == STT_GNU_IFUNC \
       && ((SEC)->flags & SEC_CODE) == 0))

/* True if dynamic relocation should be generated when generating a shared
   library or PIE.  */
#define RISCV_GENERATE_DYNAMIC_RELOC_FOR_PIC(PCREL, INFO, H, RESOLVED_TO_ZERO) \
  (bfd_link_pic (INFO) \
   && ((H) == NULL \
       || (ELF_ST_VISIBILITY ((H)->other) == STV_DEFAULT && !(RESOLVED_TO_ZERO)) \
       || (H)->root.type != bfd_link_hash_undefweak) \
   && (!(PCREL) \
       || !SYMBOL_CALLS_LOCAL ((INFO), (H))))

/* True if dynamic relocation should be generated when generating an
   executable.  We may need to keep relocations for symbols satisfied
   by a dynamic library if we manage to avoid.  */
#define RISCV_GENERATE_DYNAMIC_RELOC_FOR_EXE(INFO, H) \
  (!bfd_link_pic (INFO) \
   && (H) != NULL \
   && (H)->dynindx != -1 \
   && !(H)->non_got_ref \
   && (((H)->def_dynamic && !(H)->def_regular) \
	 || (H)->root.type == bfd_link_hash_undefweak \
	 || (H)->root.type == bfd_link_hash_undefined))

/* True if this input relocation should be copied to output.  H->dynindx
   may be -1 if this symbol was marked to become local.  */
#define RISCV_COPY_INPUT_RELOC(INFO, H) \
  ((H) != NULL \
   && (H)->dynindx != -1 \
   && (!bfd_link_pic (INFO) \
       || !(bfd_link_pie ((INFO)) || SYMBOLIC_BIND ((INFO), (H))) \
       || !(H)->def_regular))

/* True if this is actually a static link, or it is a -Bsymbolic link
   and the symbol is defined locally, or the symbol was forced to be
   local because of a version file.  */
#define RISCV_RESOLVED_LOCALLY(INFO, H) \
  (!WILL_CALL_FINISH_DYNAMIC_SYMBOL (elf_hash_table (INFO)->dynamic_sections_created, \
				     bfd_link_pic (INFO), (H)) \
   || (bfd_link_pic (INFO) \
       && SYMBOL_REFERENCES_LOCAL ((INFO), (H))))

/* Set NEED_RELOC to true if TLS GD/IE needs dynamic relocations, and INDX will
   be the dynamic index.  PR22263, use the same check in allocate_dynrelocs and
   riscv_elf_relocate_section for TLS GD/IE.  */
#define RISCV_TLS_GD_IE_NEED_DYN_RELOC(INFO, DYN, H, INDX, NEED_RELOC) \
  do \
    { \
      if ((H) != NULL \
	  && (H)->dynindx != -1 \
	  && WILL_CALL_FINISH_DYNAMIC_SYMBOL ((DYN), bfd_link_pic (INFO), (H)) \
	  && (bfd_link_dll (INFO) || !SYMBOL_REFERENCES_LOCAL ((INFO), (H)))) \
	(INDX) = (H)->dynindx; \
      if ((bfd_link_dll (INFO) || (INDX) != 0) \
	  && ((H) == NULL \
	      || ELF_ST_VISIBILITY ((H)->other) == STV_DEFAULT \
	      || (H)->root.type != bfd_link_hash_undefweak)) \
	(NEED_RELOC) = true; \
    } \
  while (0)

#define ARCH_SIZE NN

#define MINUS_ONE ((bfd_vma)0 - 1)

#define RISCV_ELF_LOG_WORD_BYTES (ARCH_SIZE == 32 ? 2 : 3)

#define RISCV_ELF_WORD_BYTES (1 << RISCV_ELF_LOG_WORD_BYTES)

/* The name of the dynamic interpreter.  This is put in the .interp
   section.  */

#define ELF64_DYNAMIC_INTERPRETER "/lib/ld.so.1"
#define ELF32_DYNAMIC_INTERPRETER "/lib32/ld.so.1"

#define ELF_ARCH			bfd_arch_riscv
#define ELF_TARGET_ID			RISCV_ELF_DATA
#define ELF_MACHINE_CODE		EM_RISCV
#define ELF_MAXPAGESIZE			0x1000
#define ELF_COMMONPAGESIZE		0x1000

#define RISCV_ATTRIBUTES_SECTION_NAME ".riscv.attributes"

/* RISC-V ELF linker hash entry.  */

struct riscv_elf_link_hash_entry
{
  struct elf_link_hash_entry elf;

#define GOT_UNKNOWN	0
#define GOT_NORMAL	1
#define GOT_TLS_GD	2
#define GOT_TLS_IE	4
#define GOT_TLS_LE	8
#define GOT_TLSDESC	16
  char tls_type;
};

#define riscv_elf_hash_entry(ent) \
  ((struct riscv_elf_link_hash_entry *) (ent))

struct _bfd_riscv_elf_obj_tdata
{
  struct elf_obj_tdata root;

  /* tls_type for each local got entry.  */
  char *local_got_tls_type;

  /* All GNU_PROPERTY_RISCV_FEATURE_1_AND properties. */
  uint32_t gnu_and_prop;

  /* GNU_PROPERTY_RISCV_FEATURE_1_AND bits cleared by -z zicfilp=never
     and -z zicfiss=never.  */
  uint32_t gnu_and_prop_never;

  /* How to report the inputs without the CFI properties.  */
  riscv_report_policy zicfilp_unlabeled_report;
  riscv_report_policy zicfiss_report;

  /* PLT type.  */
  riscv_plt_type plt_type;
};

#define _bfd_riscv_elf_tdata(abfd) \
  ((struct _bfd_riscv_elf_obj_tdata *) (abfd)->tdata.any)

#define _bfd_riscv_elf_local_got_tls_type(abfd) \
  (_bfd_riscv_elf_tdata (abfd)->local_got_tls_type)

#define _bfd_riscv_elf_tls_type(abfd, h, symndx)		\
  (*((h) != NULL ? &riscv_elf_hash_entry (h)->tls_type		\
     : &_bfd_riscv_elf_local_got_tls_type (abfd) [symndx]))

static bool
elfNN_riscv_mkobject (bfd *abfd)
{
  return bfd_elf_allocate_object (abfd,
				  sizeof (struct _bfd_riscv_elf_obj_tdata));
}

struct relr_entry
{
  asection *sec;
  bfd_vma off;
};

typedef struct _riscv_elf_section_data
{
  struct bfd_elf_section_data elf;

  /* Handle interactions between DT_RELR and relaxation.  */
  struct relr_entry *relr;
} _riscv_elf_section_data;

#define riscv_elf_section_data(sec) \
  ((_riscv_elf_section_data *) elf_section_data (sec))

/* Allocate target specific section data.  */

static bool
elfNN_riscv_new_section_hook (bfd *abfd, asection *sec)
{
  if (!sec->used_by_bfd)
    {
      struct _riscv_elf_section_data *sdata;
      sdata = bfd_zalloc (abfd, sizeof (*sdata));
      if (sdata == NULL)
	return false;
      sec->used_by_bfd = sdata;
    }
  return _bfd_elf_new_section_hook (abfd, sec);
}

#include "elf/common.h"
#include "elf/internal.h"

/* The max number of relax passes.  */
#define RISCV_MAX_RELAX_PASSES 8

struct riscv_relax_pass;

/* Key JVT candidates by relocation symbol, addend and PLT selection.
   Aliases at the same address remain distinct.  */
typedef struct
{
  bool is_local;
  bool use_plt;
  bfd *input_bfd;
  unsigned long symndx;
  struct elf_link_hash_entry *h;
  bfd_signed_vma addend;
} riscv_jvt_key_t;

/* Per-slot data for JVT entries.  */
typedef struct
{
  bfd_size_type benefit;
  bfd_size_type first_seen;
  riscv_jvt_key_t key;
  const char *name;
} riscv_jvt_slot_t;

/* Hash table for storing table jump candidate entries.  */
typedef struct
{
  /* Hash tables for cm.jt and cm.jalt.  They record all possible
     entries and will be ranked to put the most beneficial ones into JVT
     section.  */
  htab_t jt_htab;
  htab_t jalt_htab;

  /* Target-endian contents that will be put into JVT section.  */
  bfd_byte *jvt_addrs;

  asection *jvt_sec;
  bfd *jvt_sec_owner;

  /* Number of allocated JVT slots, or -1 if no profitable table exists.  */
  int end_idx;
  /* Selection runs once, after every input section has been recorded.  */
  bool selection_done;
  /* Instruction bytes that the deferred ordinary relaxations could remove.  */
  bfd_vma deferred_bytes;
  bfd_size_type total_benefits;
  bfd_size_type next_ordinal;

  /* Unified slot array for ranked JVT entries.  */
  riscv_jvt_slot_t *slots;
} riscv_jvt_htab_t;

typedef struct
{
  unsigned int index;

  riscv_jvt_key_t key;

  bfd_size_type benefit;
  bfd_size_type first_seen;
  const char *name;
} riscv_jvt_htab_entry;

struct riscv_elf_link_hash_table
{
  struct elf_link_hash_table elf;

  /* Various options and other info passed from the linker.  */
  struct riscv_elf_params *params;

  /* Short-cuts to get to dynamic linker sections.  */
  asection *sdyntdata;

  /* The max alignment of output sections.  */
  bfd_vma max_alignment;

  /* The max alignment of output sections in [gp-2K, gp+2K) range.  */
  bfd_vma max_alignment_for_gp;

  /* Used by local STT_GNU_IFUNC symbols.  */
  htab_t loc_hash_table;
  void * loc_hash_memory;

  /* The index of the last unused .rel.iplt slot.  */
  bfd_vma last_iplt_index;

  /* The data segment phase, don't relax the section
     when it is exp_seg_relro_adjust.  */
  int *data_segment_phase;

  /* The relax passes for this link, indexed by info->relax_pass.  Set by
     bfd_elfNN_riscv_init_relax_passes.  */
  const struct riscv_relax_pass *relax_passes[RISCV_MAX_RELAX_PASSES];
  unsigned int num_relax_passes;

  /* The pass that ran last, or -1.  */
  int cur_relax_pass;

  /* Relocations for variant CC symbols may be present.  */
  int variant_cc;

  /* The number of bytes in the PLT header and enties.  */
  bfd_size_type plt_header_size;
  bfd_size_type plt_entry_size;

  /* Functions to make PLT header and entries.  */
  bool (*make_plt_header) (bfd *output_bfd, struct riscv_elf_link_hash_table *htab);
  bool (*make_plt_entry) (bfd *output_bfd, asection *got, bfd_vma got_offset,
			  asection *plt, bfd_vma plt_offset);

  /* Array of RELATIVE relocs to be emitted in DT_RELR format.  */
  bfd_size_type relr_alloc;
  bfd_size_type relr_count;
  struct relr_entry *relr;
  /* Sorted output addresses of above RELATIVE relocs.  */
  bfd_vma *relr_sorted;
  /* Layout recomputation count.  */
  bfd_size_type relr_layout_iter;
  /* The section layouts are updating for relr.  */
  bool layout_mutating_for_relr;

  riscv_jvt_htab_t *jvt_htab;

  /* Cached result for riscv_use_jvt, scoped to one link.  */
  int use_jvt;
};

/* Instruction access functions. */
#define riscv_get_insn(bits, ptr)		\
  ((bits) == 16 ? bfd_getl16 (ptr)		\
   : (bits) == 32 ? bfd_getl32 (ptr)		\
   : (bits) == 64 ? bfd_getl64 (ptr)		\
   : (abort (), (bfd_vma) - 1))
#define riscv_put_insn(bits, val, ptr)		\
  ((bits) == 16 ? bfd_putl16 (val, ptr)		\
   : (bits) == 32 ? bfd_putl32 (val, ptr)	\
   : (bits) == 64 ? bfd_putl64 (val, ptr)	\
   : (abort (), (void) 0))

/* Get the RISC-V ELF linker hash table from a link_info structure.  */
#define riscv_elf_hash_table(p) \
  ((is_elf_hash_table ((p)->hash)					\
    && elf_hash_table_id (elf_hash_table (p)) == RISCV_ELF_DATA)	\
   ? (struct riscv_elf_link_hash_table *) (p)->hash : NULL)

/* Forward declaration PLT related functions.  */
static bool
riscv_make_plt_header (bfd *, struct riscv_elf_link_hash_table *);
static bool
riscv_make_plt_entry (bfd *, asection *, bfd_vma, asection *, bfd_vma);
static void
riscv_set_jvt_addr (struct bfd_link_info *, unsigned int, bfd_vma);

void
riscv_elfNN_set_options (struct bfd_link_info *link_info,
			 struct riscv_elf_params *params)
{
  struct _bfd_riscv_elf_obj_tdata *tdata
    = _bfd_riscv_elf_tdata (link_info->output_bfd);

  riscv_elf_hash_table (link_info)->params = params;

  if (params->zicfilp == RISCV_ZICFILP_UNLABELED)
    tdata->gnu_and_prop |= GNU_PROPERTY_RISCV_FEATURE_1_CFI_LP_UNLABELED;
  else if (params->zicfilp == RISCV_ZICFILP_NEVER)
    tdata->gnu_and_prop_never |= GNU_PROPERTY_RISCV_FEATURE_1_CFI_LP_UNLABELED;

  if (params->zicfiss == RISCV_ZICFISS_ALWAYS)
    tdata->gnu_and_prop |= GNU_PROPERTY_RISCV_FEATURE_1_CFI_SS;
  else if (params->zicfiss == RISCV_ZICFISS_NEVER)
    tdata->gnu_and_prop_never |= GNU_PROPERTY_RISCV_FEATURE_1_CFI_SS;

  tdata->zicfilp_unlabeled_report = params->zicfilp_unlabeled_report;
  tdata->zicfiss_report = params->zicfiss_report;
}

static bool
riscv_info_to_howto_rela (bfd *abfd,
			  arelent *cache_ptr,
			  Elf_Internal_Rela *dst)
{
  cache_ptr->howto = riscv_elf_rtype_to_howto (abfd, ELFNN_R_TYPE (dst->r_info));
  return cache_ptr->howto != NULL;
}

static void
riscv_elf_append_rela (bfd *abfd, asection *s, Elf_Internal_Rela *rel)
{
  elf_backend_data *bed;
  bfd_byte *loc;

  bed = get_elf_backend_data (abfd);
  loc = s->contents + (s->reloc_count++ * bed->s->sizeof_rela);
  bed->s->swap_reloca_out (abfd, rel, loc);
}

/* Return true if a relocation is modifying an instruction. */

static bool
riscv_is_insn_reloc (const reloc_howto_type *howto)
{
  /* Heuristic: A multibyte destination with a nontrivial mask
     is an instruction */
  return (howto->bitsize > 8
	  && howto->dst_mask != 0
	  && ~(howto->dst_mask | (howto->bitsize < sizeof(bfd_vma) * CHAR_BIT
	       ? (MINUS_ONE << howto->bitsize) : (bfd_vma)0)) != 0);
}

/* Return true if the given symbol index is a local symbol.  */
static inline bool
riscv_is_local_symbol (Elf_Internal_Shdr *symtab_hdr, unsigned long symndx)
{
  /* sh_info is the index of the first non-local symbol.  */
  return symndx < symtab_hdr->sh_info;
}

/* PLT/GOT stuff.  */
#define PLT_HEADER_INSNS 8
#define PLT_ENTRY_INSNS 4
#define PLT_HEADER_SIZE (PLT_HEADER_INSNS * 4)
#define PLT_ENTRY_SIZE (PLT_ENTRY_INSNS * 4)

#define PLT_ZICFILP_UNLABELED_HEADER_INSNS 8
#define PLT_ZICFILP_UNLABELED_ENTRY_INSNS 4
#define PLT_ZICFILP_UNLABELED_HEADER_SIZE (PLT_ZICFILP_UNLABELED_HEADER_INSNS * 4)
#define PLT_ZICFILP_UNLABELED_ENTRY_SIZE (PLT_ZICFILP_UNLABELED_ENTRY_INSNS * 4)

#define GOT_ENTRY_SIZE RISCV_ELF_WORD_BYTES
#define TLS_GD_GOT_ENTRY_SIZE (RISCV_ELF_WORD_BYTES * 2)
#define TLS_IE_GOT_ENTRY_SIZE RISCV_ELF_WORD_BYTES
#define TLSDESC_GOT_ENTRY_SIZE (RISCV_ELF_WORD_BYTES * 2)
/* Reserve two entries of GOTPLT for ld.so, one is used for PLT resolver,
   the other is used for link map.  Other targets also reserve one more
   entry used for runtime profile?  */
#define GOTPLT_HEADER_SIZE (2 * GOT_ENTRY_SIZE)

#define sec_addr(sec) ((sec)->output_section->vma + (sec)->output_offset)

#if ARCH_SIZE == 32
# define MATCH_LREG MATCH_LW
#else
# define MATCH_LREG MATCH_LD
#endif


/* Check whether the compact PLT is used in this object.  Tools need this
   to dump the correct PLT header contents.  */

static long
elfNN_riscv_get_synthetic_symtab (bfd *abfd,
				  long symcount,
				  asymbol **syms,
				  long dynsymcount,
				  asymbol **dynsyms,
				  asymbol **ret)
{
  /* Check Zicfilp PLT.  */
  elf_property *prop;
  prop = _bfd_elf_get_property (abfd, GNU_PROPERTY_RISCV_FEATURE_1_AND, 4);
  if (prop)
    {
      if (prop->u.number & GNU_PROPERTY_RISCV_FEATURE_1_CFI_LP_UNLABELED)
	 _bfd_riscv_elf_tdata (abfd)->plt_type |= PLT_ZICFILP_UNLABELED;
    }

  return _bfd_elf_get_synthetic_symtab (abfd, symcount, syms,
					dynsymcount, dynsyms, ret);
}

/* Generate a PLT header.  */

static bool
riscv_make_plt_header (bfd *output_bfd, struct riscv_elf_link_hash_table *htab)
{
  asection *splt = htab->elf.splt;
  bfd_vma addr = sec_addr (splt);

  asection *sgotplt = htab->elf.sgotplt;
  bfd_vma gotplt_addr = sec_addr (sgotplt);

  bfd_vma gotplt_offset_high = RISCV_PCREL_HIGH_PART (gotplt_addr, addr);
  bfd_vma gotplt_offset_low = RISCV_PCREL_LOW_PART (gotplt_addr, addr);

  /* RVE has no t3 register, so this won't work, and is not supported.  */
  if (elf_elfheader (output_bfd)->e_flags & EF_RISCV_RVE)
    {
      _bfd_error_handler (_("%pB: warning: RVE PLT generation not supported"),
			  output_bfd);
      return false;
    }

  /* auipc  t2, %hi(.got.plt)
     sub    t1, t1, t3		     # shifted .got.plt offset + hdr size + 12
     l[w|d] t3, %lo(.got.plt)(t2)    # _dl_runtime_resolve
     addi   t1, t1, -(hdr size + 12) # shifted .got.plt offset
     addi   t0, t2, %lo(.got.plt)    # &.got.plt
     srli   t1, t1, log2(16/PTRSIZE) # .got.plt offset
     l[w|d] t0, PTRSIZE(t0)	     # link map
     jr	    t3  */

  uint32_t entry[PLT_HEADER_INSNS];
  entry[0] = RISCV_UTYPE (AUIPC, X_T2, gotplt_offset_high);
  entry[1] = RISCV_RTYPE (SUB, X_T1, X_T1, X_T3);
  entry[2] = RISCV_ITYPE (LREG, X_T3, X_T2, gotplt_offset_low);
  entry[3] = RISCV_ITYPE (ADDI, X_T1, X_T1, (uint32_t) -(PLT_HEADER_SIZE + 12));
  entry[4] = RISCV_ITYPE (ADDI, X_T0, X_T2, gotplt_offset_low);
  entry[5] = RISCV_ITYPE (SRLI, X_T1, X_T1, 4 - RISCV_ELF_LOG_WORD_BYTES);
  entry[6] = RISCV_ITYPE (LREG, X_T0, X_T0, RISCV_ELF_WORD_BYTES);
  entry[7] = RISCV_ITYPE (JALR, 0, X_T3, 0);

  for (int i = 0; i < PLT_HEADER_INSNS; i++)
    bfd_putl32 (entry[i], splt->contents + 4 * i);

  return true;
}

static bool
riscv_make_plt_zicfilp_unlabeled_header (bfd *output_bfd,
					 struct riscv_elf_link_hash_table *htab)
{
  /* The PLT entries jump here through t2, which needs no landing pad.

    1:  auipc  t3, %pcrel_hi(.got.plt)
	sub    t1, t1, t2               # shifted .got.plt offset + hdr size + 16
	l[w|d] t2, %pcrel_lo(1b)(t3)    # _dl_runtime_resolve
	addi   t1, t1, -(hdr size + 16) # shifted .got.plt offset
	addi   t0, t3, %pcrel_lo(1b)    # &.got.plt
	srli   t1, t1, log2(16/PTRSIZE) # .got.plt offset
	l[w|d] t0, PTRSIZE(t0)          # link map
	jr     t2  */

  /* RVE has no t3 register, so this won't work, and is not supported.  */
  if (elf_elfheader (output_bfd)->e_flags & EF_RISCV_RVE)
    {
      _bfd_error_handler (_("%pB: warning: RVE PLT generation not supported"),
			  output_bfd);
      return false;
    }

  asection *gotplt = htab->elf.sgotplt;
  bfd_vma gotplt_addr = sec_addr (gotplt);

  asection *splt = htab->elf.splt;
  bfd_vma plt_header_addr = sec_addr (splt);

  bfd_vma gotplt_offset_high = RISCV_PCREL_HIGH_PART (gotplt_addr,
						     plt_header_addr);
  bfd_vma gotplt_offset_low = RISCV_PCREL_LOW_PART (gotplt_addr,
						   plt_header_addr);

  uint32_t header[PLT_ZICFILP_UNLABELED_HEADER_INSNS];
  header[0] = RISCV_UTYPE (AUIPC, X_T3, gotplt_offset_high);
  header[1] = RISCV_RTYPE (SUB, X_T1, X_T1, X_T2);
  header[2] = RISCV_ITYPE (LREG, X_T2, X_T3, gotplt_offset_low);
  header[3] = RISCV_ITYPE (ADDI, X_T1, X_T1,
			   (uint32_t) -(PLT_ZICFILP_UNLABELED_HEADER_SIZE + 16));
  header[4] = RISCV_ITYPE (ADDI, X_T0, X_T3, gotplt_offset_low);
  header[5] = RISCV_ITYPE (SRLI, X_T1, X_T1, 4 - RISCV_ELF_LOG_WORD_BYTES);
  header[6] = RISCV_ITYPE (LREG, X_T0, X_T0, RISCV_ELF_WORD_BYTES);
  header[7] = RISCV_ITYPE (JALR, 0, X_T2, 0);

  for (int i = 0; i < PLT_ZICFILP_UNLABELED_HEADER_INSNS; i++)
    bfd_putl32 (header[i], splt->contents + 4 * i);

  return true;
}

/* Generate a PLT entry.  */

static bool
riscv_make_plt_entry (bfd *output_bfd, asection *gotsec, bfd_vma got_offset,
		      asection *pltsec, bfd_vma plt_offset)
{
  bfd_vma got = sec_addr (gotsec) + got_offset;
  bfd_vma addr = sec_addr (pltsec) + plt_offset;
  /* RVE has no t3 register, so this won't work, and is not supported.  */
  if (elf_elfheader (output_bfd)->e_flags & EF_RISCV_RVE)
    {
      _bfd_error_handler (_("%pB: warning: RVE PLT generation not supported"),
			  output_bfd);
      return false;
    }

  /* auipc  t3, %hi(.got.plt entry)
     l[w|d] t3, %lo(.got.plt entry)(t3)
     jalr   t1, t3
     nop  */

  uint32_t entry[PLT_ENTRY_INSNS];
  entry[0] = RISCV_UTYPE (AUIPC, X_T3, RISCV_PCREL_HIGH_PART (got, addr));
  entry[1] = RISCV_ITYPE (LREG,  X_T3, X_T3, RISCV_PCREL_LOW_PART (got, addr));
  entry[2] = RISCV_ITYPE (JALR, X_T1, X_T3, 0);
  entry[3] = RISCV_NOP;

  bfd_byte *loc = pltsec->contents + plt_offset;
  for (int i = 0; i < PLT_ENTRY_INSNS; i++)
    bfd_putl32 (entry[i], loc + 4 * i);

  return true;
}

static bool
riscv_make_plt_zicfilp_unlabeled_entry (bfd *output_bfd, asection *got,
					bfd_vma got_offset, asection *plt,
					bfd_vma plt_offset)
{
  /*    lpad    0
    1:  auipc   t2, %pcrel_hi(function@.got.plt)
	l[w|d]  t2, %pcrel_lo(1b)(t2)
	jalr    t1, t2 */

  /* RVE PLT generation is not supported, see the PLT header.  */
  if (elf_elfheader (output_bfd)->e_flags & EF_RISCV_RVE)
    {
      _bfd_error_handler (_("%pB: warning: RVE PLT generation not supported"),
			  output_bfd);
      return false;
    }

  bfd_vma got_entry_addr = sec_addr(got) + got_offset;
  bfd_vma plt_entry_addr = sec_addr(plt) + plt_offset;
  bfd_vma auipc_addr = plt_entry_addr + 4;
  uint32_t entry[PLT_ZICFILP_UNLABELED_ENTRY_INSNS];
  entry[0] = RISCV_UTYPE (LPAD, X_ZERO, 0);
  entry[1] = RISCV_UTYPE (AUIPC, X_T2, RISCV_PCREL_HIGH_PART (got_entry_addr, auipc_addr));
  entry[2] = RISCV_ITYPE (LREG,  X_T2, X_T2, RISCV_PCREL_LOW_PART (got_entry_addr, auipc_addr));
  entry[3] = RISCV_ITYPE (JALR, X_T1, X_T2, 0);

  bfd_byte *loc = plt->contents + plt_offset;
  for (int i = 0; i < PLT_ZICFILP_UNLABELED_ENTRY_INSNS; i++)
    bfd_putl32 (entry[i], loc + 4 * i);

  return true;
}

static inline bool
riscv_is_special_symbol_name (bfd *abfd, const char *name)
{
  /* PR27584, local and empty symbols.  Since they are usually
     generated for pcrel relocations.  */
  return (!strcmp (name, "")
	  || _bfd_elf_is_local_label_name (abfd, name)
	  /* PR27916, mapping symbols.  */
	  || riscv_elf_is_mapping_symbols (name));
}

/* Create an entry in an RISC-V ELF linker hash table.  */

static struct bfd_hash_entry *
link_hash_newfunc (struct bfd_hash_entry *entry,
		   struct bfd_hash_table *table, const char *string)
{
  /* Allocate the structure if it has not already been allocated by a
     subclass.  */
  if (entry == NULL)
    {
      entry =
	bfd_hash_allocate (table,
			   sizeof (struct riscv_elf_link_hash_entry));
      if (entry == NULL)
	return entry;
    }

  /* Call the allocation method of the superclass.  */
  entry = _bfd_elf_link_hash_newfunc (entry, table, string);
  if (entry != NULL)
    {
      struct riscv_elf_link_hash_entry *eh;

      eh = (struct riscv_elf_link_hash_entry *) entry;
      eh->tls_type = GOT_UNKNOWN;
    }

  return entry;
}

static struct elf_link_hash_entry *
riscv_jvt_global_hash_entry (bfd *abfd, unsigned long symndx)
{
  Elf_Internal_Shdr *symtab_hdr = &elf_symtab_hdr (abfd);
  struct elf_link_hash_entry *h;

  if (symndx < symtab_hdr->sh_info)
    return NULL;

  h = elf_sym_hashes (abfd)[symndx - symtab_hdr->sh_info];
  if (h == NULL)
    return NULL;

  while (h->root.type == bfd_link_hash_indirect
	 || h->root.type == bfd_link_hash_warning)
    h = (struct elf_link_hash_entry *) h->root.u.i.link;

  return h;
}

static bool
riscv_jvt_init_key (struct bfd_link_info *info, bfd *abfd,
		    const Elf_Internal_Rela *rel, riscv_jvt_key_t *key,
		    const char **name)
{
  Elf_Internal_Shdr *symtab_hdr = &elf_symtab_hdr (abfd);
  unsigned long symndx = ELFNN_R_SYM (rel->r_info);

  memset (key, 0, sizeof (*key));
  key->input_bfd = abfd;
  key->symndx = symndx;
  key->addend = rel->r_addend;

  if (riscv_is_local_symbol (symtab_hdr, symndx))
    {
      Elf_Internal_Sym *sym;

      if (symtab_hdr->contents == NULL)
	return false;

      sym = (Elf_Internal_Sym *) symtab_hdr->contents + symndx;
      *name = bfd_elf_sym_name (abfd, symtab_hdr, sym, NULL);
      key->is_local = true;
    }
  else
    {
      struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
      struct elf_link_hash_entry *h = riscv_jvt_global_hash_entry (abfd,
								   symndx);

      if (h == NULL || h->type == STT_GNU_IFUNC)
	return false;

      key->h = h;
      key->use_plt = htab->elf.splt != NULL && h->plt.offset != MINUS_ONE;
      *name = h->root.root.string;
    }

  return *name != NULL && !riscv_is_special_symbol_name (abfd, *name);
}

static hashval_t
riscv_jvt_key_hash (const riscv_jvt_key_t *key)
{
  hashval_t h;
  bfd_vma addend = (bfd_vma) key->addend;

  if (key->is_local)
    {
      unsigned int id = key->input_bfd->id;
      unsigned int symndx = key->symndx;

      h = (id + symndx) * (id + symndx + 1) / 2 + id;
    }
  else
    h = htab_hash_pointer (key->h);

  h ^= (hashval_t) addend;
  h ^= (hashval_t) (addend >> 32);
  if (key->use_plt)
    h ^= 0x9e3779b9;
  return h;
}

static hashval_t
riscv_jvt_htab_hash (const void *entry)
{
  const riscv_jvt_htab_entry *e = entry;
  return riscv_jvt_key_hash (&e->key);
}

static bool
riscv_jvt_key_eq (const riscv_jvt_key_t *key1, const riscv_jvt_key_t *key2)
{
  if (key1->is_local != key2->is_local
      || key1->use_plt != key2->use_plt
      || key1->addend != key2->addend)
    return false;

  if (key1->is_local)
    return (key1->input_bfd->id == key2->input_bfd->id
	    && key1->symndx == key2->symndx);

  return key1->h == key2->h;
}

static int
riscv_jvt_htab_entry_eq (const void *entry1, const void *entry2)
{
  const riscv_jvt_htab_entry *e1 = entry1, *e2 = entry2;
  return riscv_jvt_key_eq (&e1->key, &e2->key);
}

static bool
riscv_init_jvt_htab (riscv_jvt_htab_t *htab)
{
  htab->slots = bfd_zmalloc (sizeof (riscv_jvt_slot_t) * ZCMT_TOTAL_ENTRIES);
  htab->jvt_addrs = bfd_zmalloc (RISCV_ELF_WORD_BYTES * ZCMT_TOTAL_ENTRIES);
  if (htab->slots == NULL || htab->jvt_addrs == NULL)
    return false;
  htab->end_idx = 0;
  htab->total_benefits = 0;
  htab->next_ordinal = 0;

  htab->jt_htab = htab_create (ZCMT_JT_NUM_ENTRIES, riscv_jvt_htab_hash,
			       riscv_jvt_htab_entry_eq, free);
  if (htab->jt_htab == NULL)
    return false;

  htab->jalt_htab = htab_create (ZCMT_JALT_NUM_ENTRIES, riscv_jvt_htab_hash,
				 riscv_jvt_htab_entry_eq, free);
  return htab->jalt_htab != NULL;
}

static void
riscv_free_jvt_htab (riscv_jvt_htab_t *htab)
{
  free (htab->slots);
  free (htab->jvt_addrs);
  if (htab->jt_htab)
    htab_delete (htab->jt_htab);
  if (htab->jalt_htab)
    htab_delete (htab->jalt_htab);
}

static bool
riscv_ensure_jvt_htab (struct riscv_elf_link_hash_table *htab)
{
  if (htab->jvt_htab != NULL)
    return true;

  htab->jvt_htab = (riscv_jvt_htab_t *) bfd_zmalloc (sizeof (*htab->jvt_htab));
  if (htab->jvt_htab == NULL)
    return false;

  if (!riscv_init_jvt_htab (htab->jvt_htab))
    {
      riscv_free_jvt_htab (htab->jvt_htab);
      free (htab->jvt_htab);
      htab->jvt_htab = NULL;
      return false;
    }

  return true;
}

/* Update table jump hash entry.  */

static bool
riscv_update_jvt_entry (riscv_jvt_htab_t *jvt_htab, htab_t htab,
			const riscv_jvt_key_t *key,
			bfd_size_type benefit, const char *name)
{
  riscv_jvt_htab_entry search = {.index = 0,
				 .key = *key,
				 .benefit = 0,
				 .first_seen = 0,
				 .name = NULL};

  riscv_jvt_htab_entry *entry = htab_find (htab, &search);

  if (entry == NULL)
    {
      riscv_jvt_htab_entry **slot
	= (riscv_jvt_htab_entry **) htab_find_slot (htab, &search, INSERT);

      BFD_ASSERT (*slot == NULL);

      *slot
	= (riscv_jvt_htab_entry *) bfd_zmalloc (sizeof (riscv_jvt_htab_entry));

      if (*slot == NULL)
	return false;

      (*slot)->key = *key;
      (*slot)->benefit = benefit;
      (*slot)->first_seen = jvt_htab->next_ordinal++;
      (*slot)->name = name;
    }
  else
    entry->benefit += benefit;

  return true;
}

/* Compute a hash of a local hash entry.  We use elf_link_hash_entry
   for local symbol so that we can handle local STT_GNU_IFUNC symbols
   as global symbol.  We reuse indx and dynstr_index for local symbol
   hash since they aren't used by global symbols in this backend.  */

static hashval_t
riscv_elf_local_htab_hash (const void *ptr)
{
  struct elf_link_hash_entry *h = (struct elf_link_hash_entry *) ptr;
  return ELF_LOCAL_SYMBOL_HASH (h->indx, h->dynstr_index);
}

/* Compare local hash entries.  */

static int
riscv_elf_local_htab_eq (const void *ptr1, const void *ptr2)
{
  struct elf_link_hash_entry *h1 = (struct elf_link_hash_entry *) ptr1;
  struct elf_link_hash_entry *h2 = (struct elf_link_hash_entry *) ptr2;

  return h1->indx == h2->indx && h1->dynstr_index == h2->dynstr_index;
}

/* Find and/or create a hash entry for local symbol.  */

static struct elf_link_hash_entry *
riscv_elf_get_local_sym_hash (struct riscv_elf_link_hash_table *htab,
			      bfd *abfd, const Elf_Internal_Rela *rel,
			      bool create)
{
  struct riscv_elf_link_hash_entry eh, *ret;
  asection *sec = abfd->sections;
  hashval_t h = ELF_LOCAL_SYMBOL_HASH (sec->id,
				       ELFNN_R_SYM (rel->r_info));
  void **slot;

  eh.elf.indx = sec->id;
  eh.elf.dynstr_index = ELFNN_R_SYM (rel->r_info);
  slot = htab_find_slot_with_hash (htab->loc_hash_table, &eh, h,
				   create ? INSERT : NO_INSERT);

  if (!slot)
    return NULL;

  if (*slot)
    {
      ret = (struct riscv_elf_link_hash_entry *) *slot;
      return &ret->elf;
    }

  ret = (struct riscv_elf_link_hash_entry *)
	objalloc_alloc ((struct objalloc *) htab->loc_hash_memory,
			sizeof (struct riscv_elf_link_hash_entry));
  if (ret)
    {
      memset (ret, 0, sizeof (*ret));
      ret->elf.indx = sec->id;
      ret->elf.dynstr_index = ELFNN_R_SYM (rel->r_info);
      ret->elf.dynindx = -1;
      *slot = ret;
    }
  return &ret->elf;
}

static void riscv_finish_relax_pass (struct riscv_elf_link_hash_table *);

/* Destroy a RISC-V elf linker hash table.  */

static void
riscv_elf_link_hash_table_free (bfd *obfd)
{
  struct riscv_elf_link_hash_table *ret
    = (struct riscv_elf_link_hash_table *) obfd->link.hash;

  /* The last pass never sees a pass after it.  */
  riscv_finish_relax_pass (ret);

  if (ret->loc_hash_table)
    htab_delete (ret->loc_hash_table);
  if (ret->loc_hash_memory)
    objalloc_free ((struct objalloc *) ret->loc_hash_memory);

  if (ret->jvt_htab)
    {
      riscv_free_jvt_htab (ret->jvt_htab);
      free (ret->jvt_htab);
    }

  _bfd_elf_link_hash_table_free (obfd);
}

/* Set up the PLT generation stubs in the hash table.  */

static void
setup_plt_values (struct bfd *output_bfd,
		  struct riscv_elf_link_hash_table *htab,
		  unsigned plt_type)
{
  switch (plt_type)
    {
    case PLT_NORMAL:
      htab->plt_header_size = PLT_HEADER_SIZE;
      htab->plt_entry_size = PLT_ENTRY_SIZE;
      htab->make_plt_header = riscv_make_plt_header;
      htab->make_plt_entry = riscv_make_plt_entry;
      break;

    case PLT_ZICFILP_UNLABELED:
      htab->plt_header_size = PLT_ZICFILP_UNLABELED_HEADER_SIZE;
      htab->plt_entry_size = PLT_ZICFILP_UNLABELED_ENTRY_SIZE;
      htab->make_plt_header = riscv_make_plt_zicfilp_unlabeled_header;
      htab->make_plt_entry = riscv_make_plt_zicfilp_unlabeled_entry;
      break;

    default:
      _bfd_error_handler (_("%pB: error: unsupported PLT type: %u"),
			  output_bfd,
			  plt_type);
      bfd_set_error (bfd_error_bad_value);
      break;
    }
}

/* Create a RISC-V ELF linker hash table.  */

static struct bfd_link_hash_table *
riscv_elf_link_hash_table_create (bfd *abfd)
{
  struct riscv_elf_link_hash_table *ret;
  size_t amt = sizeof (struct riscv_elf_link_hash_table);

  ret = (struct riscv_elf_link_hash_table *) bfd_zmalloc (amt);
  if (ret == NULL)
    return NULL;

  if (!_bfd_elf_link_hash_table_init (&ret->elf, abfd, link_hash_newfunc,
				      sizeof (struct riscv_elf_link_hash_entry)))
    {
      free (ret);
      return NULL;
    }

  ret->max_alignment = (bfd_vma) -1;
  ret->max_alignment_for_gp = (bfd_vma) -1;
  ret->cur_relax_pass = -1;
  ret->use_jvt = -1;

  setup_plt_values (abfd, ret, PLT_NORMAL);

  /* Create hash table for local ifunc.  */
  ret->loc_hash_table = htab_try_create (1024,
					 riscv_elf_local_htab_hash,
					 riscv_elf_local_htab_eq,
					 NULL);
  ret->loc_hash_memory = objalloc_create ();
  if (!ret->loc_hash_table || !ret->loc_hash_memory)
    {
      riscv_elf_link_hash_table_free (abfd);
      return NULL;
    }
  ret->elf.root.hash_table_free = riscv_elf_link_hash_table_free;

  return &ret->elf.root;
}

/* Create the .got section.  */

static bool
riscv_elf_create_got_section (bfd *abfd, struct bfd_link_info *info)
{
  flagword flags;
  asection *s, *s_got;
  struct elf_link_hash_entry *h;
  elf_backend_data *bed = get_elf_backend_data (abfd);
  struct elf_link_hash_table *htab = elf_hash_table (info);

  /* This function may be called more than once.  */
  if (htab->sgot != NULL)
    return true;

  flags = bed->dynamic_sec_flags;

  s = bfd_make_section_anyway_with_flags (abfd,
					  (bed->rela_plts_and_copies_p
					   ? ".rela.got" : ".rel.got"),
					  (bed->dynamic_sec_flags
					   | SEC_READONLY));
  if (s == NULL
      || !bfd_set_section_alignment (s, bed->s->log_file_align))
    return false;
  htab->srelgot = s;

  s = s_got = bfd_make_section_anyway_with_flags (abfd, ".got", flags);
  if (s == NULL
      || !bfd_set_section_alignment (s, bed->s->log_file_align))
    return false;
  htab->sgot = s;

  /* The first bit of the global offset table is the header.  */
  s->size += bed->got_header_size;

  if (bed->want_got_plt)
    {
      s = bfd_make_section_anyway_with_flags (abfd, ".got.plt", flags);
      if (s == NULL
	  || !bfd_set_section_alignment (s, bed->s->log_file_align))
	return false;
      htab->sgotplt = s;

      /* Reserve room for the header.  */
      s->size += GOTPLT_HEADER_SIZE;
    }

  if (bed->want_got_sym)
    {
      /* Define the symbol _GLOBAL_OFFSET_TABLE_ at the start of the .got
	 section.  We don't do this in the linker script because we don't want
	 to define the symbol if we are not creating a global offset
	 table.  */
      h = _bfd_elf_define_linkage_sym (abfd, info, s_got,
				       "_GLOBAL_OFFSET_TABLE_");
      elf_hash_table (info)->hgot = h;
      if (h == NULL)
	return false;
    }

  return true;
}

/* Create .plt, .rela.plt, .got, .got.plt, .rela.got, .dynbss, and
   .rela.bss sections in DYNOBJ, and set up shortcuts to them in our
   hash table.  */

static bool
riscv_elf_create_dynamic_sections (bfd *dynobj,
				   struct bfd_link_info *info)
{
  struct riscv_elf_link_hash_table *htab;

  htab = riscv_elf_hash_table (info);
  BFD_ASSERT (htab != NULL);

  if (!riscv_elf_create_got_section (dynobj, info))
    return false;

  if (!_bfd_elf_create_dynamic_sections (dynobj, info))
    return false;

  if (!bfd_link_pic (info))
    {
      /* Technically, this section doesn't have contents.  It is used as the
	 target of TLS copy relocs, to copy TLS data from shared libraries into
	 the executable.  However, if we don't mark it as loadable, then it
	 matches the IS_TBSS test in ldlang.c, and there is no run-time address
	 space allocated for it even though it has SEC_ALLOC.  That test is
	 correct for .tbss, but not correct for this section.  There is also
	 a second problem that having a section with no contents can only work
	 if it comes after all sections with contents in the same segment,
	 but the linker script does not guarantee that.  This is just mixed in
	 with other .tdata.* sections.  We can fix both problems by lying and
	 saying that there are contents.  This section is expected to be small
	 so this should not cause a significant extra program startup cost.  */
      htab->sdyntdata =
	bfd_make_section_anyway_with_flags (dynobj, ".tdata.dyn",
					    (SEC_ALLOC | SEC_THREAD_LOCAL
					     | SEC_LOAD | SEC_DATA
					     | SEC_HAS_CONTENTS
					     | SEC_LINKER_CREATED));
    }

  if (!htab->elf.splt || !htab->elf.srelplt || !htab->elf.sdynbss
      || (!bfd_link_pic (info) && (!htab->elf.srelbss || !htab->sdyntdata)))
    abort ();

  return true;
}

/* Copy the extra info we tack onto an elf_link_hash_entry.  */

static void
riscv_elf_copy_indirect_symbol (struct bfd_link_info *info,
				struct elf_link_hash_entry *dir,
				struct elf_link_hash_entry *ind)
{
  struct riscv_elf_link_hash_entry *edir, *eind;

  edir = (struct riscv_elf_link_hash_entry *) dir;
  eind = (struct riscv_elf_link_hash_entry *) ind;

  if (ind->root.type == bfd_link_hash_indirect
      && dir->got.refcount <= 0)
    {
      edir->tls_type = eind->tls_type;
      eind->tls_type = GOT_UNKNOWN;
    }
  _bfd_elf_link_hash_copy_indirect (info, dir, ind);
}

static char
riscv_elf_tls_type_from_hi_reloc (struct bfd_link_info *info,
				  unsigned int r_type,
				  struct elf_link_hash_entry *h)
{
  bool local_exec = SYMBOL_REFERENCES_LOCAL (info, h);
  switch (r_type)
    {
      case R_RISCV_TLS_GD_HI20:
	return GOT_TLS_GD;
      case R_RISCV_TLS_GOT_HI20:
	return GOT_TLS_IE;
      case R_RISCV_TLSDESC_HI20:
	/* In an executable the sequence always becomes IE or LE, either
	   by relaxation or by a rewrite in place.  */
	if (!bfd_link_executable (info))
	  return GOT_TLSDESC;
	else
	  return local_exec ? GOT_TLS_LE : GOT_TLS_IE;
      case R_RISCV_TPREL_HI20:
	return GOT_TLS_LE;
      default:
	abort ();
    }
}

static bool
riscv_elf_record_tls_type (bfd *abfd, struct bfd_link_info *info,
			   struct elf_link_hash_entry *h,
			   unsigned long symndx, char tls_type)
{
  char *new_tls_type = &_bfd_riscv_elf_tls_type (abfd, h, symndx);

  *new_tls_type |= tls_type;

  if ((*new_tls_type & GOT_NORMAL) && (*new_tls_type & ~GOT_NORMAL))
    {
      (*_bfd_error_handler)
	(_("%pB: `%s' accessed both as normal and thread local symbol"),
	 abfd, h ? h->root.root.string : "<local>");
      return false;
    }

  if ((*new_tls_type & GOT_TLS_IE) && bfd_link_dll (info))
    info->flags |= DF_STATIC_TLS;

  return true;
}

static bool
riscv_elf_record_got_reference (bfd *abfd, struct bfd_link_info *info,
				struct elf_link_hash_entry *h, long symndx)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  Elf_Internal_Shdr *symtab_hdr = &elf_symtab_hdr (abfd);

  if (htab->elf.sgot == NULL)
    {
      if (!riscv_elf_create_got_section (htab->elf.dynobj, info))
	return false;
    }

  if (h != NULL)
    {
      h->got.refcount += 1;
      return true;
    }

  /* This is a global offset table entry for a local symbol.  */
  if (elf_local_got_refcounts (abfd) == NULL)
    {
      bfd_size_type size = symtab_hdr->sh_info * (sizeof (bfd_vma) + 1);
      if (!(elf_local_got_refcounts (abfd) = bfd_zalloc (abfd, size)))
	return false;
      _bfd_riscv_elf_local_got_tls_type (abfd)
	= (char *) (elf_local_got_refcounts (abfd) + symtab_hdr->sh_info);
    }
  elf_local_got_refcounts (abfd) [symndx] += 1;

  return true;
}

static bool
bad_static_reloc (bfd *abfd, unsigned r_type, struct elf_link_hash_entry *h)
{
  reloc_howto_type * r = riscv_elf_rtype_to_howto (abfd, r_type);

  /* We propably can improve the information to tell users that they
     should be recompile the code with -fPIC or -fPIE, just like what
     x86 does.  */
  (*_bfd_error_handler)
    (_("%pB: relocation %s against `%s' can not be used when making a shared "
       "object; recompile with -fPIC"),
     abfd, r ? r->name : _("<unknown>"),
     h != NULL ? h->root.root.string : "a local symbol");
  bfd_set_error (bfd_error_bad_value);
  return false;
}

static bool
riscv_use_jvt (struct bfd_link_info *info)
{
  unsigned xlen = ARCH_SIZE;
  riscv_subset_list_t subsets;
  struct riscv_elf_link_hash_table *htab;

  htab = riscv_elf_hash_table (info);
  if (htab->use_jvt >= 0)
    return htab->use_jvt;

  /* Only generate table jumps for explicitly enabled non-PIC executables.  */
  if (htab->params == NULL || !htab->params->relax_zcmt
      || info->disable_target_specific_optimizations >= 1
      || bfd_link_pic (info)
      || !bfd_link_executable (info))
    {
      htab->use_jvt = 0;
      return htab->use_jvt;
    }

  bfd *obfd = info->output_bfd;
  obj_attribute *out_attr = elf_known_obj_attributes_proc (obfd);

  subsets.head = NULL;
  subsets.tail = NULL;
  subsets.arch_str = NULL;

  riscv_parse_subset_t riscv_rps_ld_out
    = {&subsets, _bfd_error_handler, &xlen, NULL, false};

  if (out_attr[Tag_RISCV_arch].s == NULL
      || !riscv_parse_subset (&riscv_rps_ld_out, out_attr[Tag_RISCV_arch].s))
    {
      htab->use_jvt = 0;
      riscv_release_subset_list (&subsets);
      return htab->use_jvt;
    }

  /* Mirror the ISA and psABI constraints: Zcmt depends on Zca and Zicsr,
     and its encodings overlap with Zcd compressed floating-point encodings.  */
  htab->use_jvt = (riscv_subset_supports (&riscv_rps_ld_out, "zcmt")
		   && riscv_subset_supports (&riscv_rps_ld_out, "zca")
		   && riscv_subset_supports (&riscv_rps_ld_out, "zicsr")
		   && !riscv_subset_supports (&riscv_rps_ld_out, "zcd"));
  riscv_release_subset_list (&subsets);

  return htab->use_jvt;
}

static bool
riscv_elf_create_jvt_section (bfd *abfd, struct bfd_link_info *info)
{
  asection *sec;
  struct riscv_elf_link_hash_table *htab;

  /* Skip if no Zcmt.  */
  if (!riscv_use_jvt (info))
    return true;

  htab = riscv_elf_hash_table (info);
  if (!riscv_ensure_jvt_htab (htab))
    return false;
  sec = bfd_get_linker_section (abfd, TABLE_JUMP_SEC_NAME);

  if (sec != NULL)
    return true;

  if (htab->jvt_htab->jvt_sec == NULL)
    {
      sec = bfd_make_section_anyway_with_flags (
	abfd, TABLE_JUMP_SEC_NAME,
	(SEC_ALLOC | SEC_LOAD | SEC_READONLY | SEC_HAS_CONTENTS | SEC_IN_MEMORY
	 | SEC_KEEP | SEC_CODE));

      /* Create only a zero-sized placeholder before relaxation.  The Zcmt
	 planning pass sets the final alignment and size if a profitable
	 table is chosen, so links that opt in but select no JVT do not reserve
	 a full table or perturb layout.  */
      if (sec == NULL || !bfd_set_section_alignment (sec, 0)
	  || !bfd_set_section_size (sec, 0))
	return false;

      htab->jvt_htab->jvt_sec = sec;
      htab->jvt_htab->jvt_sec_owner = abfd;
    }

  return true;
}

static bool
riscv_reject_local_jvt_base_symbol (bfd *abfd)
{
  Elf_Internal_Shdr *symtab_hdr = &elf_symtab_hdr (abfd);
  Elf_Internal_Sym *isymbuf;
  unsigned long symndx;

  if (symtab_hdr->sh_info == 0)
    return true;

  if (symtab_hdr->contents == NULL
      && !(symtab_hdr->contents = (unsigned char *) bfd_elf_get_elf_syms
	   (abfd, symtab_hdr, symtab_hdr->sh_info, 0, NULL, NULL, NULL)))
    return false;

  isymbuf = (Elf_Internal_Sym *) symtab_hdr->contents;
  for (symndx = 0; symndx < symtab_hdr->sh_info; symndx++)
    {
      const char *name = bfd_elf_sym_name (abfd, symtab_hdr,
					   isymbuf + symndx, NULL);

      if (name != NULL && strcmp (name, RISCV_TABLE_JUMP_BASE_SYMBOL) == 0)
	{
	  _bfd_error_handler
	    (_("%pB: %s is reserved for Zcmt table-jump relaxation"),
	     abfd, RISCV_TABLE_JUMP_BASE_SYMBOL);
	  bfd_set_error (bfd_error_bad_value);
	  return false;
	}
    }

  return true;
}

static bool
riscv_define_jvt_base_symbol (bfd *abfd, struct bfd_link_info *info)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  riscv_jvt_htab_t *jvt_htab = htab->jvt_htab;
  struct elf_link_hash_entry *h;
  struct bfd_link_hash_entry *bh = NULL;
  const struct elf_backend_data *bed = get_elf_backend_data (abfd);
  bfd *ibfd;

  if (jvt_htab == NULL || jvt_htab->jvt_sec == NULL
      || jvt_htab->jvt_sec->size == 0)
    return true;

  /* SUBALIGN can override the input's requested alignment.  Do not
     emit table jumps to a table the architectural base cannot name.  */
  if ((sec_addr (jvt_htab->jvt_sec) & 63) != 0)
    {
      _bfd_error_handler
	(_("%pB: Zcmt jump table is not 64-byte aligned"), abfd);
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  if (jvt_htab->jvt_sec->contents == NULL)
    {
      jvt_htab->jvt_sec->contents
	= (bfd_byte *) bfd_zalloc (jvt_htab->jvt_sec->owner,
				   jvt_htab->jvt_sec->size);
      jvt_htab->jvt_sec->alloced = 1;
      if (jvt_htab->jvt_sec->contents == NULL)
	return false;
    }

  h = elf_link_hash_lookup (elf_hash_table (info),
			    RISCV_TABLE_JUMP_BASE_SYMBOL,
			    false, false, true);
  /* Code may reference __jvt_base$ to initialize the JVT CSR before
     executing cm.jt/cm.jalt.  That is not a user definition; resolve
     undefined references by defining the linker-owned symbol below, but
     still reject any user-provided definition of the reserved name.  */
  if (h != NULL
      && h->root.type != bfd_link_hash_new
      && h->root.type != bfd_link_hash_undefined
      && h->root.type != bfd_link_hash_undefweak)
    {
      _bfd_error_handler
	(_("%pB: %s is reserved for Zcmt table-jump relaxation"),
	 abfd, RISCV_TABLE_JUMP_BASE_SYMBOL);
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  for (ibfd = info->input_bfds; ibfd != NULL; ibfd = ibfd->link.next)
    if (!riscv_reject_local_jvt_base_symbol (ibfd))
      return false;

  if (!_bfd_generic_link_add_one_symbol (info, abfd,
					 RISCV_TABLE_JUMP_BASE_SYMBOL,
					 BSF_GLOBAL, jvt_htab->jvt_sec,
					 0, NULL, true, bed->collect, &bh))
    return false;

  h = (struct elf_link_hash_entry *) bh;
  h->root.linker_def = 1;
  h->def_regular = 1;
  h->type = STT_NOTYPE;
  if (ELF_ST_VISIBILITY (h->other) != STV_INTERNAL)
    h->other = ((h->other & ~ELF_ST_VISIBILITY (-1)) | STV_HIDDEN);
  bed->elf_backend_hide_symbol (info, h, true);
  return true;
}

/* Look through the relocs for a section during the first phase, and
   allocate space in the global offset table or procedure linkage
   table.  */

static bool
riscv_elf_check_relocs (bfd *abfd, struct bfd_link_info *info,
			asection *sec, const Elf_Internal_Rela *relocs)
{
  struct riscv_elf_link_hash_table *htab;
  Elf_Internal_Shdr *symtab_hdr;
  struct elf_link_hash_entry **sym_hashes;
  const Elf_Internal_Rela *rel;
  asection *sreloc = NULL;

  if (bfd_link_relocatable (info))
    return true;

  htab = riscv_elf_hash_table (info);
  symtab_hdr = &elf_symtab_hdr (abfd);
  sym_hashes = elf_sym_hashes (abfd);

  if (htab->elf.dynobj == NULL
      && !_bfd_elf_link_dynobj (info))
    return false;

  for (rel = relocs; rel < relocs + sec->reloc_count; rel++)
    {
      unsigned int r_type;
      unsigned int r_symndx;
      struct elf_link_hash_entry *h;
      const Elf_Internal_Sym *isym = NULL;
      bool is_abs_symbol = false;

      r_symndx = ELFNN_R_SYM (rel->r_info);
      r_type = ELFNN_R_TYPE (rel->r_info);

      if (r_symndx < symtab_hdr->sh_info)
	{
	  /* A local symbol.  */
	  isym = bfd_sym_from_r_symndx (&htab->elf.sym_cache, abfd, r_symndx);
	  if (isym == NULL)
	    return false;

	  is_abs_symbol = isym->st_shndx == SHN_ABS;

	  /* Check relocation against local STT_GNU_IFUNC symbol.  */
	  if (ELF_ST_TYPE (isym->st_info) == STT_GNU_IFUNC)
	    {
	      h = riscv_elf_get_local_sym_hash (htab, abfd, rel, true);
	      if (h == NULL)
		return false;

	      /* Fake STT_GNU_IFUNC global symbol.  */
	      h->root.root.string = bfd_elf_sym_name (abfd, symtab_hdr,
						      isym, NULL);
	      h->type = STT_GNU_IFUNC;
	      h->def_regular = 1;
	      h->ref_regular = 1;
	      h->forced_local = 1;
	      h->root.type = bfd_link_hash_defined;
	    }
	  else
	    h = NULL;
	}
      else
	{
	  h = sym_hashes[r_symndx - symtab_hdr->sh_info];
	  while (h->root.type == bfd_link_hash_indirect
		 || h->root.type == bfd_link_hash_warning)
	    h = (struct elf_link_hash_entry *) h->root.u.i.link;

	  is_abs_symbol = bfd_is_abs_symbol (&h->root);
	}

      if (h != NULL)
	{
	  switch (r_type)
	    {
	    case R_RISCV_32:
	    case R_RISCV_64:
	    case R_RISCV_CALL:
	    case R_RISCV_CALL_PLT:
	    case R_RISCV_HI20:
	    case R_RISCV_GOT_HI20:
	    case R_RISCV_PCREL_HI20:
	      /* Create the ifunc sections, iplt and ipltgot, for static
		 executables.  */
	      if (h->type == STT_GNU_IFUNC
		  && !_bfd_elf_create_ifunc_sections (htab->elf.dynobj, info))
		return false;
	      break;

	    default:
	      break;
	    }

	  /* It is referenced by a non-shared object.  */
	  h->ref_regular = 1;
	}

      switch (r_type)
	{
	  case R_RISCV_TLS_GD_HI20:
	  case R_RISCV_TLS_GOT_HI20:
	  case R_RISCV_TLSDESC_HI20:
	  case R_RISCV_TPREL_HI20:
	    {
	      char tls_type = riscv_elf_tls_type_from_hi_reloc (info, r_type, h);

	      /* Local exec is only allowed for executables.  */
	      if (tls_type == GOT_TLS_LE && !bfd_link_executable (info))
		return bad_static_reloc (abfd, r_type, h);

	      if (tls_type != GOT_TLS_LE
		  && !riscv_elf_record_got_reference (abfd, info, h, r_symndx))
		return false;
	      if ((tls_type != GOT_TLS_LE || h != NULL)
		  && !riscv_elf_record_tls_type (abfd, info, h, r_symndx,
						 tls_type))
		return false;
	      break;
	    }

	case R_RISCV_GOT_HI20:
	  if (!riscv_elf_record_got_reference (abfd, info, h, r_symndx)
	      || !riscv_elf_record_tls_type (abfd, info, h, r_symndx,
					     GOT_NORMAL))
	    return false;
	  break;


	case R_RISCV_CALL:
	case R_RISCV_CALL_PLT:
	  /* These symbol requires a procedure linkage table entry.
	     We actually build the entry in adjust_dynamic_symbol,
	     because these might be a case of linking PIC code without
	     linking in any dynamic objects, in which case we don't
	     need to generate a procedure linkage table after all.  */

	  /* If it is a local symbol, then we resolve it directly
	     without creating a PLT entry.  */
	  if (h == NULL)
	    continue;

	  h->needs_plt = 1;
	  h->plt.refcount += 1;
	  break;

	case R_RISCV_PCREL_HI20:
	  if (h != NULL
	      && h->type == STT_GNU_IFUNC)
	    {
	      h->non_got_ref = 1;
	      h->pointer_equality_needed = 1;

	      /* We don't use the PCREL_HI20 in the data section,
		 so we always need the plt when it refers to
		 ifunc symbol.  */
	      h->plt.refcount += 1;
	    }

	  /* The non-preemptible absolute symbol shouldn't be referneced with
	     pc-relative relocation when generating shared object.  However,
	     PCREL_HI20/LO12 relocs are always bind locally when generating
	     shared object, so all absolute symbol referenced need to be
	     disallowed, except they are defined in linker script.

	     Maybe we should add this check for all pc-relative relocations,
	     please see pr28789 and pr25749 for details.  */
	  if (bfd_link_pic (info)
	      /* (h == NULL || SYMBOL_REFERENCES_LOCAL (info, h))  */
	      && is_abs_symbol)
	    {
	      if (h != NULL && (h)->root.ldscript_def)
		/* Disallow the absolute symbol defined in linker script here
		   will cause the glibc-linux toolchain build failed, so regard
		   them as pc-relative symbols, just like what x86 did.  */
		;
	      else
		{
		  const char *name;
		  if (h->root.root.string)
		    name = h->root.root.string;
		  else
		    {
		      Elf_Internal_Sym *sym;
		      sym = bfd_sym_from_r_symndx (&htab->elf.sym_cache, abfd,
						   r_symndx);
		      name = bfd_elf_sym_name (abfd, symtab_hdr, sym, NULL);
		    }

		  reloc_howto_type *r_t =
			riscv_elf_rtype_to_howto (abfd, r_type);
		  _bfd_error_handler
		    (_("%pB: relocation %s against absolute symbol `%s' can "
		       "not be used when making a shared object"),
		     abfd, r_t ? r_t->name : _("<unknown>"), name);
		  bfd_set_error (bfd_error_bad_value);
		  return false;
		}
	    }
	  /* Fall through.  */

	case R_RISCV_JAL:
	case R_RISCV_BRANCH:
	case R_RISCV_RVC_BRANCH:
	case R_RISCV_RVC_JUMP:
	  /* In shared libraries and pie, these relocs are known
	     to bind locally.  */
	  if (bfd_link_pic (info))
	    break;
	  goto static_reloc;

	case R_RISCV_HI20:
	  if (bfd_link_pic (info))
	    return bad_static_reloc (abfd, r_type, h);
	  goto static_reloc;

	case R_RISCV_32:
	  if (ARCH_SIZE > 32
	      && bfd_link_pic (info)
	      && (sec->flags & SEC_ALLOC) != 0)
	    {
	      if (is_abs_symbol)
		break;

	      reloc_howto_type *r_t = riscv_elf_rtype_to_howto (abfd, r_type);
	      _bfd_error_handler
		(_("%pB: relocation %s against non-absolute symbol `%s' can "
		   "not be used in RVNN when making a shared object"),
		 abfd, r_t ? r_t->name : _("<unknown>"),
		 h != NULL ? h->root.root.string : "a local symbol");
	      bfd_set_error (bfd_error_bad_value);
	      return false;
	    }
	  goto static_reloc;

	case R_RISCV_COPY:
	case R_RISCV_JUMP_SLOT:
	case R_RISCV_RELATIVE:
	case R_RISCV_64:
	  /* Fall through.  */

	static_reloc:

	  if (h != NULL
	      && (!bfd_link_pic (info)
		  || h->type == STT_GNU_IFUNC))
	    {
	      /* This reloc might not bind locally.  */
	      h->non_got_ref = 1;
	      h->pointer_equality_needed = 1;

	      if (!h->def_regular
		  || (sec->flags & (SEC_CODE | SEC_READONLY)) != 0)
		{
		  /* We may need a .plt entry if the symbol is a function
		     defined in a shared lib or is a function referenced
		     from the code or read-only section.  */
		  h->plt.refcount += 1;
		}
	    }

	  reloc_howto_type *r = riscv_elf_rtype_to_howto (abfd, r_type);
	  if (RISCV_NEED_DYNAMIC_RELOC (r->pc_relative, info, h, sec))
	    {
	      struct elf_dyn_relocs *p;
	      struct elf_dyn_relocs **head;

	      /* When creating a shared object, we must copy these
		 relocs into the output file.  We create a reloc
		 section in dynobj and make room for the reloc.  */
	      if (sreloc == NULL)
		{
		  sreloc = _bfd_elf_make_dynamic_reloc_section
		    (sec, htab->elf.dynobj, RISCV_ELF_LOG_WORD_BYTES,
		    abfd, /*rela?*/ true);

		  if (sreloc == NULL)
		    return false;
		}

	      /* If this is a global symbol, we count the number of
		 relocations we need for this symbol.  */
	      if (h != NULL)
		head = &h->dyn_relocs;
	      else
		{
		  /* Track dynamic relocs needed for local syms too.  */
		  asection *s;
		  void *vpp;

		  s = bfd_section_from_elf_index (abfd, isym->st_shndx);
		  if (s == NULL)
		    s = sec;

		  vpp = &elf_section_data (s)->local_dynrel;
		  head = (struct elf_dyn_relocs **) vpp;
		}

	      p = *head;
	      if (p == NULL || p->sec != sec)
		{
		  size_t amt = sizeof *p;
		  p = ((struct elf_dyn_relocs *)
		       bfd_alloc (htab->elf.dynobj, amt));
		  if (p == NULL)
		    return false;
		  p->next = *head;
		  *head = p;
		  p->sec = sec;
		  p->count = 0;
		  p->pc_count = 0;
		}

	      p->count += 1;
	      p->pc_count += r == NULL ? 0 : r->pc_relative;
	    }

	  break;

	default:
	  break;
	}
    }

  if (!riscv_elf_create_jvt_section (abfd, info))
    return false;

  return true;
}

/* Adjust a symbol defined by a dynamic object and referenced by a
   regular object.  The current definition is in some section of the
   dynamic object, but we're not including those sections.  We have to
   change the definition to something the rest of the link can
   understand.  */

static bool
riscv_elf_adjust_dynamic_symbol (struct bfd_link_info *info,
				 struct elf_link_hash_entry *h)
{
  struct riscv_elf_link_hash_table *htab;
  struct riscv_elf_link_hash_entry * eh;
  bfd *dynobj;
  asection *s, *srel;

  htab = riscv_elf_hash_table (info);
  BFD_ASSERT (htab != NULL);

  dynobj = htab->elf.dynobj;

  /* Make sure we know what is going on here.  */
  BFD_ASSERT (dynobj != NULL
	      && (h->needs_plt
		  || h->type == STT_GNU_IFUNC
		  || h->is_weakalias
		  || (h->def_dynamic
		      && h->ref_regular
		      && !h->def_regular)));

  /* If this is a function, put it in the procedure linkage table.  We
     will fill in the contents of the procedure linkage table later
     (although we could actually do it here).  */
  if (h->type == STT_FUNC || h->type == STT_GNU_IFUNC || h->needs_plt)
    {
      if (h->plt.refcount <= 0
	  || (h->type != STT_GNU_IFUNC
	      && (SYMBOL_CALLS_LOCAL (info, h)
		  || (ELF_ST_VISIBILITY (h->other) != STV_DEFAULT
		      && h->root.type == bfd_link_hash_undefweak))))
	{
	  /* This case can occur if we saw a R_RISCV_CALL_PLT reloc in an
	     input file, but the symbol was never referred to by a dynamic
	     object, or if all references were garbage collected.  In such
	     a case, we don't actually need to build a PLT entry.  */
	  h->plt.offset = (bfd_vma) -1;
	  h->needs_plt = 0;
	}

      return true;
    }
  else
    h->plt.offset = (bfd_vma) -1;

  /* If this is a weak symbol, and there is a real definition, the
     processor independent code will have arranged for us to see the
     real definition first, and we can just use the same value.  */
  if (h->is_weakalias)
    {
      struct elf_link_hash_entry *def = weakdef (h);
      BFD_ASSERT (def->root.type == bfd_link_hash_defined);
      h->root.u.def.section = def->root.u.def.section;
      h->root.u.def.value = def->root.u.def.value;
      return true;
    }

  /* This is a reference to a symbol defined by a dynamic object which
     is not a function.  */

  /* If we are creating a shared library, we must presume that the
     only references to the symbol are via the global offset table.
     For such cases we need not do anything here; the relocations will
     be handled correctly by relocate_section.  */
  if (bfd_link_pic (info))
    return true;

  /* If there are no references to this symbol that do not use the
     GOT, we don't need to generate a copy reloc.  */
  if (!h->non_got_ref)
    return true;

  /* If -z nocopyreloc was given, we won't generate them either.  */
  if (info->nocopyreloc)
    {
      h->non_got_ref = 0;
      return true;
    }

  /* If we don't find any dynamic relocs in read-only sections, then
     we'll be keeping the dynamic relocs and avoiding the copy reloc.  */
  if (!_bfd_elf_readonly_dynrelocs (h))
    {
      h->non_got_ref = 0;
      return true;
    }

  /* We must allocate the symbol in our .dynbss section, which will
     become part of the .bss section of the executable.  There will be
     an entry for this symbol in the .dynsym section.  The dynamic
     object will contain position independent code, so all references
     from the dynamic object to this symbol will go through the global
     offset table.  The dynamic linker will use the .dynsym entry to
     determine the address it must put in the global offset table, so
     both the dynamic object and the regular object will refer to the
     same memory location for the variable.  */

  /* We must generate a R_RISCV_COPY reloc to tell the dynamic linker
     to copy the initial value out of the dynamic object and into the
     runtime process image.  We need to remember the offset into the
     .rel.bss section we are going to use.  */
  eh = (struct riscv_elf_link_hash_entry *) h;
  if (eh->tls_type & ~GOT_NORMAL)
    {
      s = htab->sdyntdata;
      srel = htab->elf.srelbss;
    }
  else if ((h->root.u.def.section->flags & SEC_READONLY) != 0)
    {
      s = htab->elf.sdynrelro;
      srel = htab->elf.sreldynrelro;
    }
  else
    {
      s = htab->elf.sdynbss;
      srel = htab->elf.srelbss;
    }
  if ((h->root.u.def.section->flags & SEC_ALLOC) != 0 && h->size != 0)
    {
      srel->size += sizeof (ElfNN_External_Rela);
      h->needs_copy = 1;
    }

  return _bfd_elf_adjust_dynamic_copy (info, h, s);
}

/* Allocate space in .plt, .got and associated reloc sections for
   dynamic relocs.  */

static bool
allocate_dynrelocs (struct elf_link_hash_entry *h, void *inf)
{
  struct bfd_link_info *info;
  struct riscv_elf_link_hash_table *htab;
  struct elf_dyn_relocs *p;

  if (h->root.type == bfd_link_hash_indirect)
    return true;

  info = (struct bfd_link_info *) inf;
  htab = riscv_elf_hash_table (info);
  BFD_ASSERT (htab != NULL);

  /* When we are generating pde, make sure gp symbol is output as a
     dynamic symbol.  Then ld.so can set the gp register earlier, before
     resolving the ifunc.  */
  if (!bfd_link_pic (info)
      && htab->elf.dynamic_sections_created
      && strcmp (h->root.root.string, RISCV_GP_SYMBOL) == 0
      && !bfd_elf_link_record_dynamic_symbol (info, h))
    return false;

  /* Since STT_GNU_IFUNC symbols must go through PLT, we handle them
     in the allocate_ifunc_dynrelocs and allocate_local_ifunc_dynrelocs,
     if they are defined and referenced in a non-shared object.  */
  if (h->type == STT_GNU_IFUNC
      && h->def_regular)
    return true;
  else if (htab->elf.dynamic_sections_created
	   && h->plt.refcount > 0)
    {
      /* Make sure this symbol is output as a dynamic symbol.
	 Undefined weak syms won't yet be marked as dynamic.  */
      if (h->dynindx == -1
	  && !h->forced_local
	  && h->root.type == bfd_link_hash_undefweak
	  && !bfd_elf_link_record_dynamic_symbol (info, h))
	return false;

      if (WILL_CALL_FINISH_DYNAMIC_SYMBOL (1, bfd_link_pic (info), h))
	{
	  asection *s = htab->elf.splt;

	  if (s->size == 0)
	    s->size = htab->plt_header_size;

	  h->plt.offset = s->size;

	  /* Make room for this entry.  */
	  s->size += htab->plt_entry_size;

	  /* We also need to make an entry in the .got.plt section.  */
	  htab->elf.sgotplt->size += GOT_ENTRY_SIZE;

	  /* We also need to make an entry in the .rela.plt section.  */
	  htab->elf.srelplt->size += sizeof (ElfNN_External_Rela);

	  /* If this symbol is not defined in a regular file, and we are
	     not generating a shared library, then set the symbol to this
	     location in the .plt.  This is required to make function
	     pointers compare as equal between the normal executable and
	     the shared library.  */
	  if (! bfd_link_pic (info)
	      && !h->def_regular)
	    {
	      h->root.u.def.section = s;
	      h->root.u.def.value = h->plt.offset;
	    }

	  /* If the symbol has STO_RISCV_VARIANT_CC flag, then raise the
	     variant_cc flag of riscv_elf_link_hash_table.  */
	  if (h->other & STO_RISCV_VARIANT_CC)
	    htab->variant_cc = 1;
	}
      else
	{
	  h->plt.offset = (bfd_vma) -1;
	  h->needs_plt = 0;
	}
    }
  else
    {
      h->plt.offset = (bfd_vma) -1;
      h->needs_plt = 0;
    }

  if (h->got.refcount > 0)
    {
      asection *s;
      bool dyn = htab->elf.dynamic_sections_created;
      int tls_type = riscv_elf_hash_entry (h)->tls_type;

      /* Make sure this symbol is output as a dynamic symbol.
	 Undefined weak syms won't yet be marked as dynamic.  */
      if (dyn
	  && h->dynindx == -1
	  && !h->forced_local
	  && h->root.type == bfd_link_hash_undefweak
	  && !bfd_elf_link_record_dynamic_symbol (info, h))
	return false;

      s = htab->elf.sgot;
      h->got.offset = s->size;
      if (tls_type & (GOT_TLS_GD | GOT_TLS_IE | GOT_TLSDESC))
	{
	  int indx = 0;
	  bool need_reloc = false;
	  RISCV_TLS_GD_IE_NEED_DYN_RELOC(info, dyn, h, indx, need_reloc);

	  /* TLS_GD needs two dynamic relocs and two GOT slots.  */
	  if (tls_type & GOT_TLS_GD)
	    {
	      s->size += TLS_GD_GOT_ENTRY_SIZE;
	      if (need_reloc)
		htab->elf.srelgot->size += 2 * sizeof (ElfNN_External_Rela);
	    }

	  /* TLS_IE needs one dynamic reloc and one GOT slot.  */
	  if (tls_type & GOT_TLS_IE)
	    {
	      s->size += TLS_IE_GOT_ENTRY_SIZE;
	      if (need_reloc)
		htab->elf.srelgot->size += sizeof (ElfNN_External_Rela);
	    }

	  /* TLSDESC needs one dynamic reloc and two GOT slots.  */
	  if (tls_type & GOT_TLSDESC)
	    {
	      s->size += TLSDESC_GOT_ENTRY_SIZE;
	      /* TLSDESC always use dynamic relocs.  */
	      htab->elf.srelgot->size += sizeof (ElfNN_External_Rela);
	    }
	}
      else
	{
	  s->size += GOT_ENTRY_SIZE;
	  if ((ELF_ST_VISIBILITY (h->other) == STV_DEFAULT
	       || h->root.type != bfd_link_hash_undefweak)
	      && (bfd_link_pic (info)
		  || WILL_CALL_FINISH_DYNAMIC_SYMBOL (dyn, 0, h))
	      && ! UNDEFWEAK_NO_DYNAMIC_RELOC (info, h))
	    htab->elf.srelgot->size += sizeof (ElfNN_External_Rela);
	}
    }
  else
    h->got.offset = (bfd_vma) -1;

  if (h->dyn_relocs == NULL)
    return true;

  /* In the shared -Bsymbolic case, discard space allocated for
     dynamic pc-relative relocs against symbols which turn out to be
     defined in regular objects.  For the normal shared case, discard
     space for pc-relative relocs that have become local due to symbol
     visibility changes.  */

  if (bfd_link_pic (info))
    {
      if (SYMBOL_CALLS_LOCAL (info, h))
	{
	  struct elf_dyn_relocs **pp;

	  for (pp = &h->dyn_relocs; (p = *pp) != NULL; )
	    {
	      p->count -= p->pc_count;
	      p->pc_count = 0;
	      if (p->count == 0)
		*pp = p->next;
	      else
		pp = &p->next;
	    }
	}

      /* Also discard relocs on undefined weak syms with non-default
	 visibility.  */
      if (h->dyn_relocs != NULL
	  && h->root.type == bfd_link_hash_undefweak)
	{
	  if (ELF_ST_VISIBILITY (h->other) != STV_DEFAULT
	      || UNDEFWEAK_NO_DYNAMIC_RELOC (info, h))
	    h->dyn_relocs = NULL;

	  /* Make sure undefined weak symbols are output as a dynamic
	     symbol in PIEs.  */
	  else if (h->dynindx == -1
		   && !h->forced_local
		   && !bfd_elf_link_record_dynamic_symbol (info, h))
	    return false;
	}
    }
  else
    {
      /* For the non-shared case, discard space for relocs against
	 symbols which turn out to need copy relocs or are not
	 dynamic.  */

      if (!h->non_got_ref
	  && ((h->def_dynamic
	       && !h->def_regular)
	      || (htab->elf.dynamic_sections_created
		  && (h->root.type == bfd_link_hash_undefweak
		      || h->root.type == bfd_link_hash_undefined))))
	{
	  /* Make sure this symbol is output as a dynamic symbol.
	     Undefined weak syms won't yet be marked as dynamic.  */
	  if (h->dynindx == -1
	      && !h->forced_local
	      && h->root.type == bfd_link_hash_undefweak
	      && !bfd_elf_link_record_dynamic_symbol (info, h))
	    return false;

	  /* If that succeeded, we know we'll be keeping all the
	     relocs.  */
	  if (h->dynindx != -1)
	    goto keep;
	}

      h->dyn_relocs = NULL;

    keep: ;
    }

  /* Finally, allocate space.  */
  for (p = h->dyn_relocs; p != NULL; p = p->next)
    {
      if (discarded_section (p->sec))
	continue;
      asection *sreloc = elf_section_data (p->sec)->sreloc;
      sreloc->size += p->count * sizeof (ElfNN_External_Rela);
    }

  return true;
}

/* Allocate space in .plt, .got and associated reloc sections for
   ifunc dynamic relocs.  */

static bool
allocate_ifunc_dynrelocs (struct elf_link_hash_entry *h,
			  void *inf)
{
  struct bfd_link_info *info;
  struct riscv_elf_link_hash_table *htab;

  if (h->root.type == bfd_link_hash_indirect)
    return true;

  if (h->root.type == bfd_link_hash_warning)
    h = (struct elf_link_hash_entry *) h->root.u.i.link;

  info = (struct bfd_link_info *) inf;
  htab = riscv_elf_hash_table (info);

  /* Since STT_GNU_IFUNC symbol must go through PLT, we handle it
     here if it is defined and referenced in a non-shared object.  */
  if (h->type == STT_GNU_IFUNC
      && h->def_regular)
    return _bfd_elf_allocate_ifunc_dyn_relocs (info, h,
					       &h->dyn_relocs,
					       htab->plt_entry_size,
					       htab->plt_header_size,
					       GOT_ENTRY_SIZE,
					       true);
  return true;
}

/* Allocate space in .plt, .got and associated reloc sections for
   local ifunc dynamic relocs.  */

static int
allocate_local_ifunc_dynrelocs (void **slot, void *inf)
{
  struct elf_link_hash_entry *h
    = (struct elf_link_hash_entry *) *slot;

  if (h->type != STT_GNU_IFUNC
      || !h->def_regular
      || !h->ref_regular
      || !h->forced_local
      || h->root.type != bfd_link_hash_defined)
    abort ();

  return allocate_ifunc_dynrelocs (h, inf);
}

/* Record a relative relocation that will be emitted packed (DT_RELR).
   Called after relocation sections are sized, so undo the size accounting
   for this relocation.  */

static bool
record_relr (struct riscv_elf_link_hash_table *htab, asection *sec,
	     bfd_vma off, asection *sreloc)
{
  struct relr_entry **sec_relr = &riscv_elf_section_data (sec)->relr;

  /* Undo the relocation section size accounting.  */
  BFD_ASSERT (sreloc->size >= sizeof (ElfNN_External_Rela));
  sreloc->size -= sizeof (ElfNN_External_Rela);

  /* The packing format uses the last bit of the address so that
     must be aligned.  We don't pack relocations that may not be
     aligned even though the final output address could end up
     aligned, to avoid complex sizing logic for a rare case.  */
  BFD_ASSERT (off % 2 == 0 && sec->alignment_power > 0);
  if (htab->relr_count >= htab->relr_alloc)
    {
      if (htab->relr_alloc == 0)
	htab->relr_alloc = 4096;
      else
	htab->relr_alloc *= 2;
      htab->relr = bfd_realloc (htab->relr,
				htab->relr_alloc * sizeof (*htab->relr));
      if (htab->relr == NULL)
	return false;
    }

  htab->relr[htab->relr_count].sec = sec;
  htab->relr[htab->relr_count].off = off;
  if (*sec_relr == NULL)
    *sec_relr = &htab->relr[htab->relr_count];
  htab->relr_count++;
  return true;
}

/* Follow allocate_dynrelocs, but only record relative relocations against the
   GOT and undo their previous size accounting.  */

static bool
record_relr_dyn_got_relocs (struct elf_link_hash_entry *h, void *inf)
{
  if (h->root.type == bfd_link_hash_indirect)
    return true;
  if (h->type == STT_GNU_IFUNC && h->def_regular)
    return true;
  if (h->got.offset == (bfd_vma) -1)
    return true;
  if (riscv_elf_hash_entry (h)->tls_type
      & (GOT_TLS_GD | GOT_TLS_IE | GOT_TLSDESC))
    return true;

  struct bfd_link_info *info = (struct bfd_link_info *) inf;
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);

  /* Need to make sure gp is output as a dynamic symbol for pde?  */

  if (bfd_link_pic (info) && !UNDEFWEAK_NO_DYNAMIC_RELOC (info, h))
    {
      /* Check got relocs in riscv_elf_relocate_section.  */
      bool relative_reloc = SYMBOL_REFERENCES_LOCAL (info, h)
			    && !bfd_is_abs_symbol (&h->root);
      if (relative_reloc)
	if (!record_relr (htab, htab->elf.sgot, h->got.offset,
			  htab->elf.srelgot))
	  return false;
    }
  return true;
}

/* Record packed relative relocs against the GOT for local symbols.
   Undo the size accounting of riscv_elf_late_size_sections.  */

static bool
record_relr_local_got_relocs (bfd *input_bfd, struct bfd_link_info *info)
{
  bfd_signed_vma *local_got_refcounts = elf_local_got_refcounts (input_bfd);
  bfd_vma *local_got_offsets = elf_local_got_offsets (input_bfd);
  char *local_tls_type = _bfd_riscv_elf_local_got_tls_type (input_bfd);

  if (!bfd_link_pic (info)
      || !local_got_refcounts
      || !local_got_offsets
      || !local_tls_type)
    return true;

  Elf_Internal_Shdr *symtab_hdr = &elf_symtab_hdr (input_bfd);
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  for (unsigned int i = 0; i < symtab_hdr->sh_info; i++)
    {
      if (local_got_refcounts[i] <= 0)
	continue;
      if ((local_tls_type[i] & GOT_NORMAL) == 0)
	continue;

      bfd_vma off = local_got_offsets[i];

      /* FIXME: If the local symbol is in SHN_ABS then emitting
	 a relative relocation is not correct, but it seems to
	 be wrong in riscv_elf_relocate_section too.  */
      if (!record_relr (htab, htab->elf.sgot, off, htab->elf.srelgot))
	return false;
    }
  return true;
}

/* Follows the logic of riscv_elf_relocate_section to decide which
   relocations will become relative and possible to pack.  Ignore
   relocations against the GOT, those are handled separately per-symbol.
   Undo the size accounting of the packed relocations and record them
   so the relr section can be sized later.  */

static bool
record_relr_non_got_relocs (bfd *input_bfd, struct bfd_link_info *info,
			    asection *sec)
{
  if (sec->reloc_count == 0)
    return true;
  if ((sec->flags & (SEC_RELOC | SEC_ALLOC | SEC_DEBUGGING))
      != (SEC_RELOC | SEC_ALLOC))
    return true;
  if (sec->alignment_power == 0)
    return true;
  if (discarded_section (sec))
    return true;
  asection *sreloc = elf_section_data (sec)->sreloc;
  if (sreloc == NULL)
    return true;

  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  Elf_Internal_Shdr *symtab_hdr = &elf_symtab_hdr (input_bfd);
  struct elf_link_hash_entry **sym_hashes = elf_sym_hashes (input_bfd);
  const Elf_Internal_Rela *relocs
    = _bfd_elf_link_info_read_relocs (input_bfd, info, sec, NULL, NULL,
				      info->keep_memory);
  BFD_ASSERT (relocs != NULL);

  const Elf_Internal_Rela *rel = relocs;
  const Elf_Internal_Rela *rel_end = relocs + sec->reloc_count;
  for (; rel < rel_end; rel++)
    {
      unsigned int r_symndx = ELFNN_R_SYM (rel->r_info);
      unsigned int r_type = ELFNN_R_TYPE (rel->r_info);

      /* Handle relocs that can become R_RISCV_RELATIVE,
	 but not ones against the GOT as those are handled
	 separately per-symbol.  */
      if (r_type != R_RISCV_32 && r_type != R_RISCV_64)
	continue;
      /* Can only pack relocation against an aligned address.  */
      if (rel->r_offset % 2 != 0)
	continue;

      struct elf_link_hash_entry *h = NULL;
      asection *def_sec = NULL;
      bool resolved_to_zero = false;
      if (r_symndx < symtab_hdr->sh_info)
	{
	  /* A local symbol.  */
	  Elf_Internal_Sym *isym;
	  isym = bfd_sym_from_r_symndx (&htab->elf.sym_cache,
					input_bfd, r_symndx);
	  BFD_ASSERT (isym != NULL);

	  if (ELF_ST_TYPE (isym->st_info) == STT_GNU_IFUNC)
	    continue;

	  def_sec = bfd_section_from_elf_index (input_bfd, isym->st_shndx);
	}
      else
	{
	  h = sym_hashes[r_symndx - symtab_hdr->sh_info];
	  while (h->root.type == bfd_link_hash_indirect
		 || h->root.type == bfd_link_hash_warning)
	    h = (struct elf_link_hash_entry *) h->root.u.i.link;

	  /* Filter out symbols that cannot have a relative reloc.  */
	  if (h->dyn_relocs == NULL)
	    continue;
	  if (bfd_is_abs_symbol (&h->root))
	    continue;
	  if (h->type == STT_GNU_IFUNC)
	    continue;

	  if (h->root.type == bfd_link_hash_defined
	      || h->root.type == bfd_link_hash_defweak)
	    def_sec = h->root.u.def.section;

	  resolved_to_zero = UNDEFWEAK_NO_DYNAMIC_RELOC (info, h);
	}

      if (def_sec != NULL && discarded_section (def_sec))
	continue;

      /* Same logic as in riscv_elf_relocate_section, for R_RISCV_32/64.
	 Except conditionals trimmed that cannot result a reltive reloc.  */
      reloc_howto_type *howto = riscv_elf_rtype_to_howto (input_bfd, r_type);
      if (RISCV_GENERATE_DYNAMIC_RELOC_FOR_PIC (howto->pc_relative, info, h,
						resolved_to_zero))
	{
	  if (RISCV_COPY_INPUT_RELOC (info, h))
	    continue;

	  if (!record_relr (htab, sec, rel->r_offset, sreloc))
	    return false;
	}
    }
  return true;
}

static int
cmp_relr_addr (const void *p, const void *q)
{
  const bfd_vma *a = p;
  const bfd_vma *b = q;
  return *a < *b ? -1 : *a > *b ? 1 : 0;
}

/* Produce a malloc'd sorted array of reloc addresses in htab->relr_sorted.
   Returns false on allocation failure.  */

static bool
sort_relr (struct bfd_link_info *info,
	   struct riscv_elf_link_hash_table *htab)
{
  if (htab->relr_count == 0)
    return true;

  bfd_vma *addr = htab->relr_sorted;
  if (addr == NULL)
    {
      addr = bfd_malloc (htab->relr_count * sizeof (*addr));
      if (addr == NULL)
	return false;
      htab->relr_sorted = addr;
    }

  for (bfd_size_type i = 0; i < htab->relr_count; i++)
    {
      bfd_vma off = _bfd_elf_section_offset (info->output_bfd, info,
					     htab->relr[i].sec,
					     htab->relr[i].off);
      addr[i] = htab->relr[i].sec->output_section->vma
		+ htab->relr[i].sec->output_offset
		+ off;
    }
  qsort (addr, htab->relr_count, sizeof (*addr), cmp_relr_addr);
  return true;
}

/* Size of a relr entry and a relocated location.  */
#define RELR_SZ (ARCH_SIZE / 8)
/* Number of consecutive locations a relr bitmap entry references.  */
#define RELR_N (ARCH_SIZE - 1)

/* Size .relr.dyn whenever the layout changes, the number of packed
   relocs are unchanged but the packed representation can.  */

static bool
riscv_elf_size_relative_relocs (struct bfd_link_info *info,
				bool *need_layout)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  asection *srelrdyn = htab->elf.srelrdyn;
  *need_layout = false;

  if (!sort_relr (info, htab))
    return false;
  bfd_vma *addr = htab->relr_sorted;

  BFD_ASSERT (srelrdyn != NULL);
  bfd_size_type oldsize = srelrdyn->size;
  srelrdyn->size = 0;
  for (bfd_size_type i = 0; i < htab->relr_count; )
    {
      bfd_vma base = addr[i];
      i++;
      srelrdyn->size += RELR_SZ;
      base += RELR_SZ;
      for (;;)
	{
	  bfd_size_type start_i = i;
	  while (i < htab->relr_count
		 && addr[i] - base < RELR_N * RELR_SZ
		 && (addr[i] - base) % RELR_SZ == 0)
	    i++;
	  if (i == start_i)
	    break;
	  srelrdyn->size += RELR_SZ;
	  base += RELR_N * RELR_SZ;
	}
    }
  if (srelrdyn->size != oldsize)
    {
      *need_layout = true;
      /* Stop after a few iterations in case the layout does not converge,
	 we can do this when the size would shrink.  */
      if (htab->relr_layout_iter++ > 5 && srelrdyn->size < oldsize)
	{
	  srelrdyn->size = oldsize;
	  *need_layout = false;
	}
    }
  htab->layout_mutating_for_relr = *need_layout;
  return true;
}

/* Emit the .relr.dyn section after it is sized and the layout is fixed.  */

static bool
riscv_elf_finish_relative_relocs (struct bfd_link_info *info)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  asection *srelrdyn = htab->elf.srelrdyn;
  bfd *dynobj = htab->elf.dynobj;

  if (srelrdyn == NULL || srelrdyn->size == 0)
    return true;
  srelrdyn->contents = bfd_alloc (dynobj, srelrdyn->size);
  if (srelrdyn->contents == NULL)
    return false;
  srelrdyn->alloced = 1;
  bfd_vma *addr = htab->relr_sorted;
  bfd_byte *loc = srelrdyn->contents;
  for (bfd_size_type i = 0; i < htab->relr_count; )
    {
      bfd_vma base = addr[i];
      i++;
      bfd_put_NN (dynobj, base, loc);
      loc += RELR_SZ;
      base += RELR_SZ;
      for (;;)
	{
	  bfd_vma bits = 0;
	  while (i < htab->relr_count)
	    {
	      bfd_vma delta = addr[i] - base;
	      if (delta >= RELR_N * RELR_SZ || delta % RELR_SZ != 0)
		break;
	      bits |= (bfd_vma) 1 << (delta / RELR_SZ);
	      i++;
	    }
	  if (bits == 0)
	    break;
	  bfd_put_NN (dynobj, (bits << 1) | 1, loc);
	  loc += RELR_SZ;
	  base += RELR_N * RELR_SZ;
	}
    }
  free (addr);
  htab->relr_sorted = NULL;
  /* Pad any excess with 1's, a do-nothing encoding.  */
  while (loc < srelrdyn->contents + srelrdyn->size)
    {
      bfd_put_NN (dynobj, 1, loc);
      loc += RELR_SZ;
    }
  return true;
}

static bool
riscv_elf_late_size_sections (struct bfd_link_info *info)
{
  struct riscv_elf_link_hash_table *htab;
  bfd *dynobj;
  asection *s;
  bfd *ibfd;

  htab = riscv_elf_hash_table (info);
  BFD_ASSERT (htab != NULL);
  dynobj = htab->elf.dynobj;
  if (dynobj == NULL)
    return true;

  if (elf_hash_table (info)->dynamic_sections_created)
    {
      /* Set the contents of the .interp section to the interpreter.  */
      if (bfd_link_executable (info) && !info->nointerp)
	{
	  s = elf_hash_table (info)->interp;
	  BFD_ASSERT (s != NULL);
	  s->size = strlen (ELFNN_DYNAMIC_INTERPRETER) + 1;
	  s->contents = (unsigned char *) ELFNN_DYNAMIC_INTERPRETER;
	  s->alloced = 1;
	}
    }

  /* Set up .got offsets for local syms, and space for local dynamic
     relocs.  */
  for (ibfd = info->input_bfds; ibfd != NULL; ibfd = ibfd->link.next)
    {
      bfd_signed_vma *local_got;
      bfd_signed_vma *end_local_got;
      char *local_tls_type;
      bfd_size_type locsymcount;
      Elf_Internal_Shdr *symtab_hdr;
      asection *srel;

      if (! is_riscv_elf (ibfd))
	continue;

      for (s = ibfd->sections; s != NULL; s = s->next)
	{
	  struct elf_dyn_relocs *p;

	  for (p = elf_section_data (s)->local_dynrel; p != NULL; p = p->next)
	    {
	      if (!bfd_is_abs_section (p->sec)
		  && bfd_is_abs_section (p->sec->output_section))
		{
		  /* Input section has been discarded, either because
		     it is a copy of a linkonce section or due to
		     linker script /DISCARD/, so we'll be discarding
		     the relocs too.  */
		}
	      else if (p->count != 0)
		{
		  srel = elf_section_data (p->sec)->sreloc;
		  srel->size += p->count * sizeof (ElfNN_External_Rela);
		  if ((p->sec->output_section->flags & SEC_READONLY) != 0)
		    info->flags |= DF_TEXTREL;
		}
	    }
	}

      local_got = elf_local_got_refcounts (ibfd);
      if (!local_got)
	continue;

      symtab_hdr = &elf_symtab_hdr (ibfd);
      locsymcount = symtab_hdr->sh_info;
      end_local_got = local_got + locsymcount;
      local_tls_type = _bfd_riscv_elf_local_got_tls_type (ibfd);
      s = htab->elf.sgot;
      srel = htab->elf.srelgot;
      for (; local_got < end_local_got; ++local_got, ++local_tls_type)
	{
	  if (*local_got > 0)
	    {
	      *local_got = s->size;
	      if (*local_tls_type & (GOT_TLS_GD | GOT_TLS_IE | GOT_TLSDESC))
		{
		  if (*local_tls_type & GOT_TLS_GD)
		    {
		      s->size += TLS_GD_GOT_ENTRY_SIZE;
		      if (bfd_link_dll (info))
			srel->size += sizeof (ElfNN_External_Rela);
		    }
		  if (*local_tls_type & GOT_TLS_IE)
		    {
		      s->size += TLS_IE_GOT_ENTRY_SIZE;
		      if (bfd_link_dll (info))
			srel->size += sizeof (ElfNN_External_Rela);
		    }
		  if (*local_tls_type & GOT_TLSDESC)
		    {
		      s->size += TLSDESC_GOT_ENTRY_SIZE;
		      srel->size += sizeof (ElfNN_External_Rela);
		    }
		}
	      else
		{
		  s->size += GOT_ENTRY_SIZE;
		  if (bfd_link_pic (info))
		    srel->size += sizeof (ElfNN_External_Rela);
		}
	    }
	  else
	    *local_got = (bfd_vma) -1;
	}
    }

  /* Allocate .plt and .got entries and space dynamic relocs for
     global symbols.  */
  elf_link_hash_traverse (&htab->elf, allocate_dynrelocs, info);

  /* Allocate .plt and .got entries and space dynamic relocs for
     global ifunc symbols.  */
  elf_link_hash_traverse (&htab->elf, allocate_ifunc_dynrelocs, info);

  /* Allocate .plt and .got entries and space dynamic relocs for
     local ifunc symbols.  */
  htab_traverse (htab->loc_hash_table, allocate_local_ifunc_dynrelocs, info);

  /* Used to resolve the dynamic relocs overwite problems when
     generating static executable.  */
  if (htab->elf.irelplt)
    htab->last_iplt_index = htab->elf.irelplt->reloc_count - 1;

  if (htab->elf.sgotplt)
    {
      struct elf_link_hash_entry *got;
      got = elf_link_hash_lookup (elf_hash_table (info),
				  "_GLOBAL_OFFSET_TABLE_",
				  false, false, false);

      /* Don't allocate .got.plt section if there are no GOT nor PLT
	 entries and there is no refeence to _GLOBAL_OFFSET_TABLE_.  */
      if ((got == NULL
	   || !got->ref_regular_nonweak)
	  && (htab->elf.sgotplt->size == GOTPLT_HEADER_SIZE)
	  && (htab->elf.splt == NULL
	      || htab->elf.splt->size == 0)
	  && (htab->elf.sgot == NULL
	      || (htab->elf.sgot->size
		  == get_elf_backend_data (info->output_bfd)->got_header_size)))
	htab->elf.sgotplt->size = 0;
    }

  /* Record the relative relocations that will be packed and undo the
     size allocation for them in .rela.*. The size of .relr.dyn will be
     computed later iteratively since it depends on the final layout.  */
  if (info->enable_dt_relr && !bfd_link_relocatable (info))
    {
      elf_link_hash_traverse (&htab->elf, record_relr_dyn_got_relocs, info);

      for (ibfd = info->input_bfds; ibfd != NULL; ibfd = ibfd->link.next)
	{
	  if (!is_riscv_elf (ibfd))
	    continue;

	  for (s = ibfd->sections; s != NULL; s = s->next)
	    if (!record_relr_non_got_relocs (ibfd, info, s))
	      return false;

	  if (!record_relr_local_got_relocs (ibfd, info))
	    return false;
	}
    }

  /* The check_relocs and adjust_dynamic_symbol entry points have
     determined the sizes of the various dynamic sections.  Allocate
     memory for them.  */
  for (s = dynobj->sections; s != NULL; s = s->next)
    {
      if ((s->flags & SEC_LINKER_CREATED) == 0)
	continue;

      if (s == htab->elf.splt
	  || s == htab->elf.sgot
	  || s == htab->elf.sgotplt
	  || s == htab->elf.iplt
	  || s == htab->elf.igotplt
	  || s == htab->elf.sdynbss
	  || s == htab->elf.sdynrelro
	  || s == htab->sdyntdata)
	{
	  /* Strip this section if we don't need it; see the
	     comment below.  */
	}
      else if (startswith (s->name, ".rela"))
	{
	  if (s->size != 0)
	    {
	      /* We use the reloc_count field as a counter if we need
		 to copy relocs into the output file.  */
	      s->reloc_count = 0;
	    }
	}
      else if (s == htab->elf.srelrdyn)
	{
	  /* Remove .relr.dyn based on relr_count, not size, since
	     it is not sized yet.  */
	  if (htab->relr_count == 0)
	    s->flags |= SEC_EXCLUDE;
	  /* Allocate contents later.  */
	  continue;
	}
      else
	{
	  /* It's not one of our sections.  */
	  continue;
	}

      if (s->size == 0)
	{
	  /* If we don't need this section, strip it from the
	     output file.  This is mostly to handle .rela.bss and
	     .rela.plt.  We must create both sections in
	     create_dynamic_sections, because they must be created
	     before the linker maps input sections to output
	     sections.  The linker does that before
	     adjust_dynamic_symbol is called, and it is that
	     function which decides whether anything needs to go
	     into these sections.  */
	  s->flags |= SEC_EXCLUDE;
	  continue;
	}

      if ((s->flags & SEC_HAS_CONTENTS) == 0)
	continue;

      /* Allocate memory for the section contents.  Zero the memory
	 for the benefit of .rela.plt, which has 4 unused entries
	 at the beginning, and we don't want garbage.  */
      s->contents = (bfd_byte *) bfd_zalloc (dynobj, s->size);
      if (s->contents == NULL)
	return false;
      s->alloced = 1;
    }

  /* Add dynamic entries.  */
  if (elf_hash_table (info)->dynamic_sections_created)
    {
      if (!_bfd_elf_add_dynamic_tags (info, true))
	return false;

      if (htab->variant_cc
	  && !_bfd_elf_add_dynamic_entry (info, DT_RISCV_VARIANT_CC, 0))
       return false;
    }

  return true;
}

#define TP_OFFSET 0
#define DTP_OFFSET 0x800

/* Return the relocation value for a TLS dtp-relative reloc.  */

static bfd_vma
dtpoff (struct bfd_link_info *info, bfd_vma address)
{
  /* If tls_sec is NULL, we should have signalled an error already.  */
  if (elf_hash_table (info)->tls_sec == NULL)
    return 0;
  return address - elf_hash_table (info)->tls_sec->vma - DTP_OFFSET;
}

/* Return the relocation value for a static TLS tp-relative relocation.  */

static bfd_vma
tpoff (struct bfd_link_info *info, bfd_vma address)
{
  /* If tls_sec is NULL, we should have signalled an error already.  */
  if (elf_hash_table (info)->tls_sec == NULL)
    return 0;
  return address - elf_hash_table (info)->tls_sec->vma - TP_OFFSET;
}

/* Return the relocation value for a static TLSDESC relocation.  */

static bfd_vma
tlsdescoff (struct bfd_link_info *info, bfd_vma address)
{
  /* If tls_sec is NULL, we should have signalled an error already.  */
  if (elf_hash_table (info)->tls_sec == NULL)
    return 0;
  return address - elf_hash_table (info)->tls_sec->vma;
}

/* Return the global pointer's value, or 0 if it is not in use.  */

static bfd_vma
riscv_global_pointer_value (struct bfd_link_info *info)
{
  struct bfd_link_hash_entry *h;

  h = bfd_link_hash_lookup (info->hash, RISCV_GP_SYMBOL, false, false, true);
  if (h == NULL || h->type != bfd_link_hash_defined)
    return 0;

  return h->u.def.value + sec_addr (h->u.def.section);
}

/* Emplace a static relocation.  */

static bfd_reloc_status_type
perform_relocation (const reloc_howto_type *howto,
		    const Elf_Internal_Rela *rel,
		    bfd_vma value,
		    asection *input_section,
		    bfd *input_bfd,
		    bfd_byte *contents)
{
  if (howto->pc_relative)
    value -= sec_addr (input_section) + rel->r_offset;

  /* PR31179, ignore the non-zero addend of R_RISCV_SUB_ULEB128.  */
  if (ELFNN_R_TYPE (rel->r_info) != R_RISCV_SUB_ULEB128)
    value += rel->r_addend;

  switch (ELFNN_R_TYPE (rel->r_info))
    {
    case R_RISCV_HI20:
    case R_RISCV_TPREL_HI20:
    case R_RISCV_PCREL_HI20:
    case R_RISCV_GOT_HI20:
    case R_RISCV_TLS_GOT_HI20:
    case R_RISCV_TLS_GD_HI20:
    case R_RISCV_TLSDESC_HI20:
    case R_RISCV_TLSDESC_LE_HI:
    case R_RISCV_TLSDESC_IE_HI:
      if (ARCH_SIZE > 32 && !VALID_UTYPE_IMM (RISCV_CONST_HIGH_PART (value)))
	return bfd_reloc_overflow;
      value = ENCODE_UTYPE_IMM (RISCV_CONST_HIGH_PART (value));
      break;

    case R_RISCV_LO12_I:
    case R_RISCV_GPREL_I:
    case R_RISCV_TPREL_LO12_I:
    case R_RISCV_TPREL_I:
    case R_RISCV_PCREL_LO12_I:
    case R_RISCV_TLSDESC_LOAD_LO12:
    case R_RISCV_TLSDESC_ADD_LO12:
    case R_RISCV_TLSDESC_LE_LO:
    case R_RISCV_TLSDESC_IE_LO:
      value = ENCODE_ITYPE_IMM (value);
      break;

    case R_RISCV_LO12_S:
    case R_RISCV_GPREL_S:
    case R_RISCV_TPREL_LO12_S:
    case R_RISCV_TPREL_S:
    case R_RISCV_PCREL_LO12_S:
      value = ENCODE_STYPE_IMM (value);
      break;

    case R_RISCV_CALL:
    case R_RISCV_CALL_PLT:
      if (ARCH_SIZE > 32 && !VALID_UTYPE_IMM (RISCV_CONST_HIGH_PART (value)))
	return bfd_reloc_overflow;
      value = ENCODE_UTYPE_IMM (RISCV_CONST_HIGH_PART (value))
	      | (ENCODE_ITYPE_IMM (value) << 32);
      break;

    case R_RISCV_JAL:
      if (!VALID_JTYPE_IMM (value))
	return bfd_reloc_overflow;
      value = ENCODE_JTYPE_IMM (value);
      break;

    case R_RISCV_BRANCH:
      if (!VALID_BTYPE_IMM (value))
	return bfd_reloc_overflow;
      value = ENCODE_BTYPE_IMM (value);
      break;

    case R_RISCV_RVC_BRANCH:
      if (!VALID_CBTYPE_IMM (value))
	return bfd_reloc_overflow;
      value = ENCODE_CBTYPE_IMM (value);
      break;

    case R_RISCV_RVC_JUMP:
      if (!VALID_CJTYPE_IMM (value))
	return bfd_reloc_overflow;
      value = ENCODE_CJTYPE_IMM (value);
      break;

    case R_RISCV_RVC_LUI:
      if (RISCV_CONST_HIGH_PART (value) == 0)
	{
	  /* Linker relaxation can convert an address equal to or greater than
	     0x800 to slightly below 0x800.  C.LUI does not accept zero as a
	     valid immediate.  We can fix this by converting it to a C.LI.  */
	  bfd_vma insn = riscv_get_insn (howto->bitsize,
					 contents + rel->r_offset);
	  insn = (insn & ~MATCH_C_LUI) | MATCH_C_LI;
	  riscv_put_insn (howto->bitsize, insn, contents + rel->r_offset);
	  value = ENCODE_CITYPE_IMM (0);
	}
      else if (!VALID_CITYPE_LUI_IMM (RISCV_CONST_HIGH_PART (value)))
	return bfd_reloc_overflow;
      else
	value = ENCODE_CITYPE_LUI_IMM (RISCV_CONST_HIGH_PART (value));
      break;

    /* R_RISCV_SET_ULEB128 won't go into here.  */
    case R_RISCV_SUB_ULEB128:
      {
	bfd_byte *p = contents + rel->r_offset;
	bfd_byte *endp = contents + input_section->size;
	_bfd_safe_read_leb128 (input_bfd, &p, false, endp);

	/* Clean the contents value to zero (0x80), but keep the original
	   length.  */
	endp = p - 1;
	p = contents + rel->r_offset;
	size_t len = endp + 1 - p;
	memset (p, 0x80, len - 1);
	*endp = 0;

	/* Make sure the length of the new uleb128 value fits within the
	   original (available) length.  */
	size_t new_len = 0;
	bfd_vma val_t = value;
	do
	  {
	    new_len++;
	    val_t >>= 7;
	  }
	while (val_t);
	if (new_len > len)
	  {
	    _bfd_error_handler
	      (_("%pB(%pA+%#" PRIx64 "): error: final size of uleb128 value"
		 " exceeds available space"),
	       input_bfd, input_section, (uint64_t) rel->r_offset);
	    return bfd_reloc_dangerous;
	  }
	else
	  {
	    p = _bfd_write_unsigned_leb128 (p, endp, value);
	    BFD_ASSERT (p);

	    /* If the length of the value is reduced and shorter than the
	       original uleb128 length, then _bfd_write_unsigned_leb128 may
	       clear the 0x80 to 0x0 for the last byte that was written.
	       So reset it to keep the the original uleb128 length.  */
	    if (--p < endp)
	      *p |= 0x80;
	  }
	return bfd_reloc_ok;
      }

    case R_RISCV_32:
    case R_RISCV_64:
    case R_RISCV_ADD8:
    case R_RISCV_ADD16:
    case R_RISCV_ADD32:
    case R_RISCV_ADD64:
    case R_RISCV_SUB6:
    case R_RISCV_SUB8:
    case R_RISCV_SUB16:
    case R_RISCV_SUB32:
    case R_RISCV_SUB64:
    case R_RISCV_SET6:
    case R_RISCV_SET8:
    case R_RISCV_SET16:
    case R_RISCV_SET32:
    case R_RISCV_32_PCREL:
    case R_RISCV_TLS_DTPREL32:
    case R_RISCV_TLS_DTPREL64:
      break;

    case R_RISCV_DELETE:
    case R_RISCV_DELETE_AND_RELAX:
      return bfd_reloc_ok;

    default:
      return bfd_reloc_notsupported;
    }

  bfd_vma word;
  if (riscv_is_insn_reloc (howto))
    word = riscv_get_insn (howto->bitsize, contents + rel->r_offset);
  else
    word = bfd_get (howto->bitsize, input_bfd, contents + rel->r_offset);
  word = (word & ~howto->dst_mask) | (value & howto->dst_mask);
  if (riscv_is_insn_reloc (howto))
    riscv_put_insn (howto->bitsize, word, contents + rel->r_offset);
  else
    bfd_put (howto->bitsize, input_bfd, word, contents + rel->r_offset);

  return bfd_reloc_ok;
}

/* Remember all PC-relative high-part relocs we've encountered to help us
   later resolve the corresponding low-part relocs.  */

typedef struct
{
  /* PC value.  */
  bfd_vma address;
  /* Relocation value with addend.  */
  bfd_vma value;
  /* Original reloc type.  */
  int type;
  /* True if changed to R_RISCV_HI20.  */
  bool absolute;
  /* For a TLSDESC sequence rewritten to IE in place, the PC of the new
     auipc, or 0 if not known yet.  */
  bfd_vma tlsdesc_auipc;
} riscv_pcrel_hi_reloc;

typedef struct riscv_pcrel_lo_reloc
{
  /* PC value of auipc.  */
  bfd_vma address;
  /* Internal relocation.  */
  Elf_Internal_Rela *reloc;
  /* Record the following information helps to resolve the %pcrel
     which cross different input section.  For now we build a hash
     for pcrel at the start of riscv_elf_relocate_section, and then
     free the hash at the end.  But riscv_elf_relocate_section only
     handles an input section at a time, so that means we can only
     resolve the %pcrel_hi and %pcrel_lo which are in the same input
     section.  Otherwise, we will report dangerous relocation errors
     for those %pcrel which are not in the same input section.  */
  asection *input_section;
  struct bfd_link_info *info;
  reloc_howto_type *howto;
  bfd_byte *contents;
  /* The next riscv_pcrel_lo_reloc.  */
  struct riscv_pcrel_lo_reloc *next;
} riscv_pcrel_lo_reloc;

typedef struct
{
  /* Hash table for riscv_pcrel_hi_reloc.  */
  htab_t hi_relocs;
  /* Linked list for riscv_pcrel_lo_reloc.  */
  riscv_pcrel_lo_reloc *lo_relocs;
  /* Linked list of the lo relocs of TLSDESC sequences that are rewritten
     in place.  */
  riscv_pcrel_lo_reloc *tlsdesc_lo_relocs;
} riscv_pcrel_relocs;

static hashval_t
riscv_pcrel_reloc_hash (const void *entry)
{
  const riscv_pcrel_hi_reloc *e = entry;
  return (hashval_t)(e->address >> 2);
}

static int
riscv_pcrel_reloc_eq (const void *entry1, const void *entry2)
{
  const riscv_pcrel_hi_reloc *e1 = entry1, *e2 = entry2;
  return e1->address == e2->address;
}

static bool
riscv_init_pcrel_relocs (riscv_pcrel_relocs *p)
{
  p->lo_relocs = NULL;
  p->tlsdesc_lo_relocs = NULL;
  p->hi_relocs = htab_create (1024, riscv_pcrel_reloc_hash,
			      riscv_pcrel_reloc_eq, free);
  return p->hi_relocs != NULL;
}

static void
riscv_free_lo_relocs (riscv_pcrel_lo_reloc *cur)
{
  while (cur != NULL)
    {
      riscv_pcrel_lo_reloc *next = cur->next;
      free (cur);
      cur = next;
    }
}

static void
riscv_free_pcrel_relocs (riscv_pcrel_relocs *p)
{
  riscv_free_lo_relocs (p->lo_relocs);
  riscv_free_lo_relocs (p->tlsdesc_lo_relocs);

  htab_delete (p->hi_relocs);
}

static bool
riscv_zero_pcrel_hi_reloc (Elf_Internal_Rela *rel,
			   struct bfd_link_info *info,
			   bfd_vma pc,
			   bfd_vma *addr,
			   bfd_byte *contents,
			   const reloc_howto_type *howto)
{
  /* We may need to reference low addreses in PC-relative modes even when the
     PC is far away from these addresses.  For example, undefweak references
     need to produce the address 0 when linked.  As 0 is far from the arbitrary
     addresses that we can link PC-relative programs at, the linker can't
     actually relocate references to those symbols.  In order to allow these
     programs to work we simply convert the PC-relative auipc sequences to
     0-relative lui sequences.  */
  if (bfd_link_pic (info))
    return false;

  /* If it's possible to reference the symbol using auipc we do so, as that's
     more in the spirit of the PC-relative relocations we're processing.  */
  bfd_vma offset = *addr - pc;
  if (ARCH_SIZE == 32 || VALID_UTYPE_IMM (RISCV_CONST_HIGH_PART (offset)))
    return false;

  /* If it's impossible to reference this with a LUI-based offset then don't
     bother to convert it at all so users still see the PC-relative relocation
     in the truncation message.  */
  if (ARCH_SIZE > 32 && !VALID_UTYPE_IMM (RISCV_CONST_HIGH_PART (*addr)))
    return false;

  /* PR27180, encode target absolute address into r_addend rather than
     r_sym.  Clear the ADDR to avoid duplicate relocate in the
     perform_relocation.  */
  rel->r_info = ELFNN_R_INFO (0, R_RISCV_HI20);
  rel->r_addend += *addr;
  *addr = 0;

  bfd_vma insn = riscv_get_insn (howto->bitsize, contents + rel->r_offset);
  insn = (insn & ~MASK_AUIPC) | MATCH_LUI;
  riscv_put_insn (howto->bitsize, insn, contents + rel->r_offset);
  return true;
}

static bool
riscv_record_pcrel_hi_reloc (riscv_pcrel_relocs *p,
			     bfd_vma addr,
			     bfd_vma value,
			     int type,
			     bool absolute)
{
  bfd_vma offset = absolute ? value : value - addr;
  riscv_pcrel_hi_reloc entry = {addr, offset, type, absolute, 0};
  riscv_pcrel_hi_reloc **slot =
    (riscv_pcrel_hi_reloc **) htab_find_slot (p->hi_relocs, &entry, INSERT);

  BFD_ASSERT (*slot == NULL);
  *slot = (riscv_pcrel_hi_reloc *) bfd_malloc (sizeof (riscv_pcrel_hi_reloc));
  if (*slot == NULL)
    return false;
  **slot = entry;
  return true;
}

static bool
riscv_record_pcrel_lo_reloc (riscv_pcrel_relocs *p,
			     bfd_vma addr,
			     Elf_Internal_Rela *reloc,
			     asection *input_section,
			     struct bfd_link_info *info,
			     reloc_howto_type *howto,
			     bfd_byte *contents)
{
  riscv_pcrel_lo_reloc *entry;
  entry = (riscv_pcrel_lo_reloc *) bfd_malloc (sizeof (riscv_pcrel_lo_reloc));
  if (entry == NULL)
    return false;
  *entry = (riscv_pcrel_lo_reloc) {addr, reloc, input_section, info,
				   howto, contents, p->lo_relocs};
  p->lo_relocs = entry;
  return true;
}

/* Record a lo reloc of a TLSDESC sequence that is rewritten in place.
   ADDR is the PC of its %tlsdesc_hi.  */

static bool
riscv_record_tlsdesc_lo_reloc (riscv_pcrel_relocs *p,
			       bfd_vma addr,
			       Elf_Internal_Rela *reloc,
			       asection *input_section,
			       struct bfd_link_info *info,
			       bfd_byte *contents)
{
  riscv_pcrel_lo_reloc *entry;
  entry = (riscv_pcrel_lo_reloc *) bfd_malloc (sizeof (riscv_pcrel_lo_reloc));
  if (entry == NULL)
    return false;
  *entry = (riscv_pcrel_lo_reloc) {addr, reloc, input_section, info,
				   NULL, contents, p->tlsdesc_lo_relocs};
  p->tlsdesc_lo_relocs = entry;
  return true;
}

/* Rewrite the TLSDESC sequences that were not relaxed.  In an executable
   check_relocs always picks IE or LE for them, so turn

     auipc tX, %tlsdesc_hi(sym)		nop
     l[dw] tY, %tlsdesc_load_lo(.L)(tX)	nop
     addi  a0, tX, %tlsdesc_add_lo(.L)	auipc a0, <hi>    / lui  a0, <hi>
     jalr  t0, tY, %tlsdesc_call(.L)	l[dw] a0, <lo>(a0) / addi a0, a0, <lo>

   for IE / LE, without changing the code size.  The %tlsdesc_hi was
   recorded with the address of the IE GOT entry, or the TP offset.  The
   IE auipc is at the %tlsdesc_add_lo, so do those first: the
   %tlsdesc_call needs its PC.  */

static bool
riscv_resolve_tlsdesc_lo_relocs (riscv_pcrel_relocs *p)
{
  for (int pass = 0; pass < 2; pass++)
    for (riscv_pcrel_lo_reloc *r = p->tlsdesc_lo_relocs; r != NULL;
	 r = r->next)
      {
	bfd *input_bfd = r->input_section->owner;
	int type = ELFNN_R_TYPE (r->reloc->r_info);
	bfd_vma pc = sec_addr (r->input_section) + r->reloc->r_offset;
	const char *msg = NULL;
	bfd_vma insn = 0, value;
	bool le;

	if ((type == R_RISCV_TLSDESC_CALL) != (pass == 1))
	  continue;

	riscv_pcrel_hi_reloc search = {r->address, 0, 0, 0, 0};
	riscv_pcrel_hi_reloc *entry = htab_find (p->hi_relocs, &search);
	if (entry == NULL
	    || (entry->type != R_RISCV_TLSDESC_IE_HI
		&& entry->type != R_RISCV_TLSDESC_LE_HI))
	  msg = _("%tlsdesc_lo missing matching %tlsdesc_hi");
	else
	  {
	    le = entry->type == R_RISCV_TLSDESC_LE_HI;
	    switch (type)
	      {
	      case R_RISCV_TLSDESC_LOAD_LO12:
		insn = RISCV_NOP;
		break;

	      case R_RISCV_TLSDESC_ADD_LO12:
		value = entry->value;
		if (!le)
		  {
		    entry->tlsdesc_auipc = pc;
		    value -= pc;
		  }
		if (ARCH_SIZE > 32
		    && !VALID_UTYPE_IMM (RISCV_CONST_HIGH_PART (value)))
		  {
		    msg = _("%tlsdesc_hi overflow when rewritten in place");
		    break;
		  }
		insn = ((le ? MATCH_LUI : MATCH_AUIPC) | (X_A0 << OP_SH_RD)
			| ENCODE_UTYPE_IMM (RISCV_CONST_HIGH_PART (value)));
		break;

	      case R_RISCV_TLSDESC_CALL:
		value = entry->value;
		if (!le)
		  {
		    if (entry->tlsdesc_auipc == 0)
		      {
			msg = _("%tlsdesc_call missing matching "
				"%tlsdesc_add_lo");
			break;
		      }
		    value -= entry->tlsdesc_auipc;
		  }
		insn = ((le ? MATCH_ADDI : MATCH_LREG) | (X_A0 << OP_SH_RD)
			| (X_A0 << OP_SH_RS1) | ENCODE_ITYPE_IMM (value));
		break;

	      default:
		abort ();
	      }
	  }

	if (msg != NULL)
	  {
	    r->info->callbacks->reloc_dangerous
	      (r->info, msg, input_bfd, r->input_section, r->reloc->r_offset);
	    return true;
	  }

	bfd_putl32 (insn, r->contents + r->reloc->r_offset);
      }

  return true;
}

static bool
riscv_resolve_pcrel_lo_relocs (riscv_pcrel_relocs *p)
{
  riscv_pcrel_lo_reloc *r;

  for (r = p->lo_relocs; r != NULL; r = r->next)
    {
      bfd *input_bfd = r->input_section->owner;

      riscv_pcrel_hi_reloc search = {r->address, 0, 0, 0, 0};
      riscv_pcrel_hi_reloc *entry = htab_find (p->hi_relocs, &search);
      /* There may be a risk if the %pcrel_lo with addend refers to
	 an IFUNC symbol.  The %pcrel_hi has been relocated to plt,
	 so the corresponding %pcrel_lo with addend looks wrong.  */
      char *string = NULL;
      if (entry == NULL)
	string = _("%pcrel_lo missing matching %pcrel_hi");
      else if (entry->type == R_RISCV_GOT_HI20
	       && r->reloc->r_addend != 0)
	string = _("%pcrel_lo with addend isn't allowed for R_RISCV_GOT_HI20");
      else if (RISCV_CONST_HIGH_PART (entry->value)
	       != RISCV_CONST_HIGH_PART (entry->value + r->reloc->r_addend))
	{
	  /* Check the overflow when adding reloc addend.  */
	  string = bfd_asprintf (_("%%pcrel_lo overflow with an addend,"
				   " the value of %%pcrel_hi is 0x%" PRIx64
				   " without any addend, but may be 0x%" PRIx64
				   " after adding the %%pcrel_lo addend"),
				 (int64_t) RISCV_CONST_HIGH_PART (entry->value),
				 (int64_t) RISCV_CONST_HIGH_PART
				 (entry->value + r->reloc->r_addend));
	  if (string == NULL)
	    string = _("%pcrel_lo overflow with an addend");
	}

      if (string != NULL)
	{
	  (*r->info->callbacks->reloc_dangerous)
	    (r->info, string, input_bfd, r->input_section, r->reloc->r_offset);
	  return true;
	}

      perform_relocation (r->howto, r->reloc, entry->value, r->input_section,
			  input_bfd, r->contents);

      /* The corresponding R_RISCV_GOT_PCREL_HI20 and R_RISCV_PCREL_HI20 are
	 converted to R_RISCV_HI20, so try to convert R_RISCV_PCREL_LO12_I/S
	 to R_RISCV_LO12_I/S.  */
      if (entry->absolute)
	{
	  switch (ELFNN_R_TYPE (r->reloc->r_info))
	    {
	    case R_RISCV_PCREL_LO12_I:
	      r->reloc->r_info = ELFNN_R_INFO (0, R_RISCV_LO12_I);
	      r->reloc->r_addend += entry->value;
	      break;
	    case R_RISCV_PCREL_LO12_S:
	      r->reloc->r_info = ELFNN_R_INFO (0, R_RISCV_LO12_S);
	      r->reloc->r_addend += entry->value;
	      break;
	    default:
	      /* This shouldn't happen, so just skip it.  */
	      break;
	    }
	}
    }

  return true;
}

/* Relocate a RISC-V ELF section.

   The RELOCATE_SECTION function is called by the new ELF backend linker
   to handle the relocations for a section.

   The relocs are always passed as Rela structures.

   This function is responsible for adjusting the section contents as
   necessary, and (if generating a relocatable output file) adjusting
   the reloc addend as necessary.

   This function does not have to worry about setting the reloc
   address or the reloc symbol index.

   LOCAL_SYMS is a pointer to the swapped in local symbols.

   LOCAL_SECTIONS is an array giving the section in the input file
   corresponding to the st_shndx field of each local symbol.

   The global hash table entry for the global symbols can be found
   via elf_sym_hashes (input_bfd).

   When generating relocatable output, this function must handle
   STB_LOCAL/STT_SECTION symbols specially.  The output symbol is
   going to be the section symbol corresponding to the output
   section, which means that the addend must be adjusted
   accordingly.  */

static int
riscv_elf_relocate_section (struct bfd_link_info *info,
			    bfd *input_bfd,
			    asection *input_section,
			    bfd_byte *contents,
			    Elf_Internal_Rela *relocs,
			    Elf_Internal_Sym *local_syms,
			    asection **local_sections)
{
  Elf_Internal_Rela *rel;
  Elf_Internal_Rela *relend;
  riscv_pcrel_relocs pcrel_relocs;
  bool ret = false;
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  Elf_Internal_Shdr *symtab_hdr = &elf_symtab_hdr (input_bfd);
  struct elf_link_hash_entry **sym_hashes = elf_sym_hashes (input_bfd);
  bfd_vma *local_got_offsets = elf_local_got_offsets (input_bfd);
  bfd_vma uleb128_set_vma = 0;
  Elf_Internal_Rela *uleb128_set_rel = NULL;
  bool absolute;

  if (!riscv_init_pcrel_relocs (&pcrel_relocs))
    return false;

  relend = relocs + input_section->reloc_count;
  for (rel = relocs; rel < relend; rel++)
    {
      unsigned long r_symndx;
      struct elf_link_hash_entry *h;
      const Elf_Internal_Sym *sym;
      asection *sec;
      bfd_vma relocation;
      bfd_reloc_status_type r = bfd_reloc_ok;
      const char *name = NULL;
      bfd_vma off, ie_off, desc_off;
      bool unresolved_reloc, is_ie = false, is_desc = false;
      bfd_vma pc = sec_addr (input_section) + rel->r_offset;
      int r_type = ELFNN_R_TYPE (rel->r_info), tls_type;
      /* TABLE_JUMP is a linker marker, not an ELF relocation with a howto.
	 Use the zero-width NONE howto for discarded-section handling; the
	 dedicated case below fills the table and consumes the marker.  */
      reloc_howto_type *howto
	= riscv_elf_rtype_to_howto (input_bfd,
				  r_type == R_RISCV_TABLE_JUMP
				    ? R_RISCV_NONE : r_type);
      const char *msg = NULL;
      bool resolved_to_zero;
      bool via_plt = false;
      bool relative_got = false;

      if (howto == NULL)
	continue;

      /* This is a final link.  */
      r_symndx = ELFNN_R_SYM (rel->r_info);
      h = NULL;
      sym = NULL;
      sec = NULL;
      unresolved_reloc = false;
      if (r_symndx < symtab_hdr->sh_info)
	{
	  sym = local_syms + r_symndx;
	  sec = local_sections[r_symndx];
	  relocation = _bfd_elf_rela_local_sym (info->output_bfd,
						sym, &sec, rel);

	  /* Relocate against local STT_GNU_IFUNC symbol.  */
	  if (!bfd_link_relocatable (info)
	      && ELF_ST_TYPE (sym->st_info) == STT_GNU_IFUNC)
	    {
	      h = riscv_elf_get_local_sym_hash (htab, input_bfd, rel, false);
	      if (h == NULL)
		{
		  /* Only a non-alloc section, which the relocation scan
		     skips, refers to the symbol.  Relocate it as against
		     STT_FUNC.  */
		  if ((input_section->flags & SEC_ALLOC) != 0)
		    abort ();
		}
	      else
		{
		  /* Set STT_GNU_IFUNC symbol value.  */
		  h->root.u.def.value = sym->st_value;
		  h->root.u.def.section = sec;
		}
	    }
	}
      else
	{
	  bool warned, ignored;

	  RELOC_FOR_GLOBAL_SYMBOL (info, input_bfd, input_section, rel,
				   r_symndx, symtab_hdr, sym_hashes,
				   h, sec, relocation,
				   unresolved_reloc, warned, ignored);
	  if (warned)
	    {
	      /* To avoid generating warning messages about truncated
		 relocations, set the relocation's address to be the same as
		 the start of this section.  */
	      if (input_section->output_section != NULL)
		relocation = input_section->output_section->vma;
	      else
		relocation = 0;
	    }
	}

      if (sec != NULL && discarded_section (sec))
	RELOC_AGAINST_DISCARDED_SECTION (info, input_bfd, input_section,
					 rel, 1, relend, R_RISCV_NONE,
					 howto, 0, contents);

      if (bfd_link_relocatable (info))
	continue;

      /* Since STT_GNU_IFUNC symbol must go through PLT, we handle
	 it here if it is defined in a non-shared object.  */
      if (h != NULL
	  && h->type == STT_GNU_IFUNC
	  && h->def_regular)
	{
	  asection *plt, *base_got;

	  if ((input_section->flags & SEC_ALLOC) == 0)
	    {
	      /* A non-alloc section is not loaded, so relocate a
		 reference from it as against STT_FUNC.  */
	      goto skip_ifunc;
	    }
	  else if (h->plt.offset == (bfd_vma) -1
		   /* The following relocation may not need the .plt entries
		      when all references to a STT_GNU_IFUNC symbols are done
		      via GOT or static function pointers.  */
		   && r_type != R_RISCV_32
		   && r_type != R_RISCV_64
		   && r_type != R_RISCV_HI20
		   && r_type != R_RISCV_GOT_HI20
		   && r_type != R_RISCV_LO12_I
		   && r_type != R_RISCV_LO12_S)
	    goto bad_ifunc_reloc;

	  /* STT_GNU_IFUNC symbol must go through PLT.  */
	  plt = htab->elf.splt ? htab->elf.splt : htab->elf.iplt;
	  relocation = plt->output_section->vma
		       + plt->output_offset
		       + h->plt.offset;

	  switch (r_type)
	    {
	    case R_RISCV_32:
	    case R_RISCV_64:
	      if (rel->r_addend != 0)
		{
		  if (h->root.root.string)
		    name = h->root.root.string;
		  else
		    name = bfd_elf_sym_name (input_bfd, symtab_hdr, sym, NULL);

		  _bfd_error_handler
		    /* xgettext:c-format */
		    (_("%pB: relocation %s against STT_GNU_IFUNC "
		       "symbol `%s' has non-zero addend: %" PRId64),
		     input_bfd, howto->name, name, (int64_t) rel->r_addend);
		  bfd_set_error (bfd_error_bad_value);
		  return false;
		}

		/* Generate dynamic relocation only when there is a non-GOT
		   reference in a shared object or there is no PLT.  */
		if ((bfd_link_pic (info) && h->non_got_ref)
		    || h->plt.offset == (bfd_vma) -1)
		  {
		    Elf_Internal_Rela outrel;

		    /* Need a dynamic relocation to get the real function
		       address.  */
		    outrel.r_offset = _bfd_elf_section_offset (info->output_bfd,
							       info,
							       input_section,
							       rel->r_offset);
		    if (outrel.r_offset == (bfd_vma) -1
			|| outrel.r_offset == (bfd_vma) -2)
		      abort ();

		    outrel.r_offset += input_section->output_section->vma
				       + input_section->output_offset;

		    if (h->dynindx == -1
			|| h->forced_local
			|| bfd_link_executable (info))
		      {
			info->callbacks->minfo
			  (_("Local IFUNC function `%s' in %pB\n"),
			   h->root.root.string,
			   h->root.u.def.section->owner);

			/* This symbol is resolved locally.  */
			outrel.r_info = ELFNN_R_INFO (0, R_RISCV_IRELATIVE);
			outrel.r_addend = h->root.u.def.value
			  + h->root.u.def.section->output_section->vma
			  + h->root.u.def.section->output_offset;
		      }
		    else
		      {
			outrel.r_info = ELFNN_R_INFO (h->dynindx, r_type);
			outrel.r_addend = 0;
		      }

		    /* Dynamic relocations are stored in
		       1. .rela.ifunc section in PIC object.
		       2. .rela.got section in dynamic executable.
		       3. .rela.iplt section in static executable.  */
		    if (bfd_link_pic (info))
		      riscv_elf_append_rela (info->output_bfd,
					     htab->elf.irelifunc, &outrel);
		    else if (htab->elf.splt != NULL)
		      riscv_elf_append_rela (info->output_bfd,
					     htab->elf.srelgot, &outrel);
		    else
		      {
			/* Do not use riscv_elf_append_rela to add dynamic
			   relocs into .rela.iplt, since it may cause the
			   overwrite problems.  This is same as what we did
			   in the riscv_elf_finish_dynamic_symbol.  */
			elf_backend_data *bed
			  = get_elf_backend_data (info->output_bfd);
			bfd_vma iplt_idx = htab->last_iplt_index--;
			bfd_byte *loc = htab->elf.irelplt->contents
					+ iplt_idx * sizeof (ElfNN_External_Rela);
			bed->s->swap_reloca_out (info->output_bfd, &outrel, loc);
		      }

		    /* If this reloc is against an external symbol, we
		       do not want to fiddle with the addend.  Otherwise,
		       we need to include the symbol value so that it
		       becomes an addend for the dynamic reloc.  For an
		       internal symbol, we have updated addend.  */
		    continue;
		  }
		goto do_relocation;

	      case R_RISCV_GOT_HI20:
		base_got = htab->elf.sgot;
		off = h->got.offset;

		if (base_got == NULL)
		  abort ();

		if (off == (bfd_vma) -1)
		  {
		    bfd_vma plt_idx;

		    /* We can't use h->got.offset here to save state, or
		       even just remember the offset, as finish_dynamic_symbol
		       would use that as offset into .got.  */

		    if (htab->elf.splt != NULL)
		      {
			plt_idx = (h->plt.offset - htab->plt_header_size)
				  / htab->plt_entry_size;
			off = GOTPLT_HEADER_SIZE + (plt_idx * GOT_ENTRY_SIZE);
			base_got = htab->elf.sgotplt;
		      }
		    else
		      {
			plt_idx = h->plt.offset / htab->plt_entry_size;
			off = plt_idx * GOT_ENTRY_SIZE;
			base_got = htab->elf.igotplt;
		      }

		    if (h->dynindx == -1
			|| h->forced_local
			|| info->symbolic)
		      {
			/* This references the local definition.  We must
			   initialize this entry in the global offset table.
			   Since the offset must always be a multiple of 8,
			   we use the least significant bit to record
			   whether we have initialized it already.

			   When doing a dynamic link, we create a .rela.got
			   relocation entry to initialize the value.  This
			   is done in the finish_dynamic_symbol routine.   */
			if ((off & 1) != 0)
			  off &= ~1;
			else
			  {
			    bfd_put_NN (info->output_bfd, relocation,
					base_got->contents + off);
			    /* Note that this is harmless for the case,
			       as -1 | 1 still is -1.  */
			    h->got.offset |= 1;
			  }
		      }
		  }

		relocation = base_got->output_section->vma
			     + base_got->output_offset + off;

		if (!riscv_record_pcrel_hi_reloc (&pcrel_relocs, pc,
						  relocation, r_type,
						  false))
		  r = bfd_reloc_overflow;
		goto do_relocation;

	      case R_RISCV_CALL:
	      case R_RISCV_CALL_PLT:
	      case R_RISCV_HI20:
	      case R_RISCV_LO12_I:
	      case R_RISCV_LO12_S:
		goto do_relocation;

	      case R_RISCV_PCREL_HI20:
		if (!riscv_record_pcrel_hi_reloc (&pcrel_relocs, pc,
						  relocation, r_type,
						  false))
		  r = bfd_reloc_overflow;
		goto do_relocation;

	    default:
	    bad_ifunc_reloc:
	      if (h->root.root.string)
		name = h->root.root.string;
	      else
		/* The entry of local ifunc is fake in global hash table,
		   we should find the name by the original local symbol.  */
		name = bfd_elf_sym_name (input_bfd, symtab_hdr, sym, NULL);

	      _bfd_error_handler
	      /* xgettext:c-format */
	      (_("%pB: relocation %s against STT_GNU_IFUNC "
		 "symbol `%s' isn't supported"), input_bfd,
	       howto->name, name);
	      bfd_set_error (bfd_error_bad_value);
	      return false;
	    }
	}

    skip_ifunc:
      if (h != NULL)
	name = h->root.root.string;
      else
	{
	  name = (bfd_elf_string_from_elf_section
		  (input_bfd, symtab_hdr->sh_link, sym->st_name));
	  if (name == NULL || *name == '\0')
	    name = bfd_section_name (sec);
	}

      resolved_to_zero = (h != NULL
			  && UNDEFWEAK_NO_DYNAMIC_RELOC (info, h));

      /* Refer to the PLT entry.  This check has to match the check in
	 _bfd_riscv_relax_section.  */
      via_plt = (htab->elf.splt != NULL
		 && h != NULL
		 && h->plt.offset != MINUS_ONE);

      switch (r_type)
	{
	case R_RISCV_NONE:
	case R_RISCV_RELAX:
	case R_RISCV_TPREL_ADD:
	case R_RISCV_COPY:
	case R_RISCV_JUMP_SLOT:
	case R_RISCV_RELATIVE:
	  /* These require nothing of us at all.  */
	  continue;

	case R_RISCV_HI20:
	case R_RISCV_BRANCH:
	case R_RISCV_RVC_BRANCH:
	case R_RISCV_RVC_LUI:
	case R_RISCV_LO12_I:
	case R_RISCV_LO12_S:
	case R_RISCV_SET6:
	case R_RISCV_SET8:
	case R_RISCV_SET16:
	case R_RISCV_SET32:
	case R_RISCV_32_PCREL:
	case R_RISCV_DELETE:
	case R_RISCV_DELETE_AND_RELAX:
	  /* These require no special handling beyond perform_relocation.  */
	  break;

	case R_RISCV_SET_ULEB128:
	  if (uleb128_set_rel == NULL)
	    {
	      /* Saved for later usage.  */
	      uleb128_set_vma = relocation;
	      uleb128_set_rel = rel;
	      continue;
	    }
	  else
	    {
	      msg = ("Mismatched R_RISCV_SET_ULEB128, it must be paired with"
		     " and applied before R_RISCV_SUB_ULEB128");
	      r = bfd_reloc_dangerous;
	    }
	  break;

	case R_RISCV_SUB_ULEB128:
	  if (uleb128_set_rel != NULL
	      && uleb128_set_rel->r_offset == rel->r_offset)
	    {
	      relocation = uleb128_set_vma - relocation
			   + uleb128_set_rel->r_addend;
	      uleb128_set_vma = 0;
	      uleb128_set_rel = NULL;

	      /* PR31179, the addend of SUB_ULEB128 should be zero if using
		 .uleb128, but we make it non-zero by accident in assembler,
		 so just ignore it in perform_relocation, and make assembler
		 continue doing the right thing.  Don't reset the addend of
		 SUB_ULEB128 to zero here since it will break the --emit-reloc,
		 even though the non-zero addend is unexpected.

		 We encourage people to rebuild their stuff to get the
		 non-zero addend of SUB_ULEB128, but that might need some
		 times, so report warnings to inform people need to rebuild
		 if --check-uleb128 is enabled.  However, since the failed
		 .reloc cases for ADD/SET/SUB/ULEB128 are rarely to use, it
		 may acceptable that stop supproting them until people rebuld
		 their stuff, maybe half-year or one year later.  I believe
		 this might be the least harmful option that we should go.

		 Or maybe we should teach people that don't write the
		 .reloc R_RISCV_SUB* with non-zero constant, and report
		 warnings/errors in assembler.  */
	      if (htab->params->check_uleb128
		  && rel->r_addend != 0)
		_bfd_error_handler (_("%pB: warning: R_RISCV_SUB_ULEB128 with"
				      " non-zero addend, please rebuild by"
				      " binutils 2.42 or up"), input_bfd);
	    }
	  else
	    {
	      msg = ("Mismatched R_RISCV_SUB_ULEB128, it must be paired with"
		     " and applied after R_RISCV_SET_ULEB128");
	      r = bfd_reloc_dangerous;
	    }
	  break;

	case R_RISCV_GOT_HI20:
	  if (h != NULL)
	    {
	      off = h->got.offset;
	      BFD_ASSERT (off != (bfd_vma) -1);

	      if (RISCV_RESOLVED_LOCALLY (info, h))
		{
		  /* We must initialize this entry in the global offset table.
		     Since the offset must always be a multiple of the word
		     size, we use the least significant bit to record whether
		     we have initialized it already.

		     When doing a dynamic link, we create a .rela.got
		     relocation entry to initialize the value.  This
		     is done in the finish_dynamic_symbol routine.  */
		  if ((off & 1) != 0)
		    off &= ~1;
		  else
		    {
		      /* If a symbol is not dynamic and is not undefined weak,
			 bind it locally and generate a RELATIVE relocation
			 under PIC mode.  */
		      if (h->dynindx == -1
			  && !h->forced_local
			  && h->root.type != bfd_link_hash_undefweak
			  && bfd_link_pic (info)
			  && !bfd_is_abs_section(h->root.u.def.section))
			relative_got = true;

		      bfd_put_NN (info->output_bfd, relocation,
				  htab->elf.sgot->contents + off);
		      h->got.offset |= 1;
		    }
		}
	      else
		unresolved_reloc = false;
	    }
	  else
	    {
	      BFD_ASSERT (local_got_offsets != NULL
			  && local_got_offsets[r_symndx] != (bfd_vma) -1);

	      off = local_got_offsets[r_symndx];

	      /* The offset must always be a multiple of the word size.
		 So, we can use the least significant bit to record
		 whether we have already processed this entry.  */
	      if ((off & 1) != 0)
		off &= ~1;
	      else
		{
		  if (bfd_link_pic (info))
		    relative_got = true;

		  bfd_put_NN (info->output_bfd, relocation,
			      htab->elf.sgot->contents + off);
		  local_got_offsets[r_symndx] |= 1;
		}
	    }

	  /* We need to generate a R_RISCV_RELATIVE relocation later in the
	     riscv_elf_finish_dynamic_symbol if h->dynindx != -1;  Otherwise,
	     generate a R_RISCV_RELATIVE relocation here now.  */
	  if (relative_got && !info->enable_dt_relr)
	    {
	      asection *s = htab->elf.srelgot;
	      BFD_ASSERT (s != NULL);

	      Elf_Internal_Rela outrel;
	      outrel.r_offset = sec_addr (htab->elf.sgot) + off;
	      outrel.r_info = ELFNN_R_INFO (0, R_RISCV_RELATIVE);
	      outrel.r_addend = relocation;
	      riscv_elf_append_rela (info->output_bfd, s, &outrel);
	    }

	  if (rel->r_addend != 0)
	    {
	      msg = _("The addend isn't allowed for R_RISCV_GOT_HI20");
	      r = bfd_reloc_dangerous;
	    }
	  else
	    {
	      /* Address of got entry.  */
	      relocation = sec_addr (htab->elf.sgot) + off;
	      absolute = riscv_zero_pcrel_hi_reloc (rel, info, pc,
						    &relocation, contents,
						    howto);
	      /* Update howto if relocation is changed.  */
	      howto = riscv_elf_rtype_to_howto (input_bfd,
						ELFNN_R_TYPE (rel->r_info));
	      if (howto == NULL)
		r = bfd_reloc_notsupported;
	      else if (!riscv_record_pcrel_hi_reloc (&pcrel_relocs, pc,
						     relocation + rel->r_addend,
						     r_type, absolute))
		r = bfd_reloc_overflow;
	    }
	  break;

	case R_RISCV_ADD8:
	case R_RISCV_ADD16:
	case R_RISCV_ADD32:
	case R_RISCV_ADD64:
	  {
	    bfd_vma old_value = bfd_get (howto->bitsize, input_bfd,
					 contents + rel->r_offset);
	    relocation = old_value + relocation;
	  }
	  break;

	case R_RISCV_SUB6:
	  {
	    bfd_vma old_value = bfd_get (howto->bitsize, input_bfd,
					 contents + rel->r_offset);
	    relocation = (old_value & ~howto->dst_mask)
			 | (((old_value & howto->dst_mask) - relocation)
			    & howto->dst_mask);
	  }
	  break;

	case R_RISCV_SUB8:
	case R_RISCV_SUB16:
	case R_RISCV_SUB32:
	case R_RISCV_SUB64:
	  {
	    bfd_vma old_value = bfd_get (howto->bitsize, input_bfd,
					 contents + rel->r_offset);
	    relocation = old_value - relocation;
	  }
	  break;

	case R_RISCV_TABLE_JUMP:
	  {
	    bfd_vma insn = bfd_getl16 (contents + rel->r_offset);
	    unsigned int tbl_index = EXTRACT_ZCMT_INDEX (insn);

	    if (via_plt)
	      {
		relocation = sec_addr (htab->elf.splt) + h->plt.offset;
		unresolved_reloc = false;
	      }

	    if (!riscv_ensure_jvt_htab (htab))
	      return false;
	    riscv_set_jvt_addr (info, tbl_index, relocation + rel->r_addend);
	    rel->r_info = ELFNN_R_INFO (0, R_RISCV_NONE);
	    continue;
	  }

	case R_RISCV_CALL:
	case R_RISCV_CALL_PLT:
	  /* Handle a call to an undefined weak function.  This won't be
	     relaxed, so we have to handle it here.  */
	  if (h != NULL && h->root.type == bfd_link_hash_undefweak && !via_plt)
	    {
	      /* We can use x0 as the base register.  */
	      bfd_vma insn = bfd_getl32 (contents + rel->r_offset + 4);
	      insn &= ~(OP_MASK_RS1 << OP_SH_RS1);
	      bfd_putl32 (insn, contents + rel->r_offset + 4);
	      /* Set the relocation value so that we get 0 after the pc
		 relative adjustment.  */
	      relocation = sec_addr (input_section) + rel->r_offset;
	    }
	  /* Fall through.  */

	case R_RISCV_JAL:
	case R_RISCV_RVC_JUMP:
	  if (via_plt)
	    {
	      relocation = sec_addr (htab->elf.splt) + h->plt.offset;
	      unresolved_reloc = false;
	    }
	  else if (bfd_link_pic (info)
		   && h != NULL
		   && h->plt.offset == MINUS_ONE
		   && !SYMBOL_REFERENCES_LOCAL (info, h)
		   && (input_section->flags & SEC_ALLOC) != 0
		   && (input_section->flags & SEC_READONLY) != 0
		   && ELF_ST_VISIBILITY (h->other) == STV_DEFAULT)
	    {
	      /* PR 28509, when generating the shared object, these
		 referenced symbols may bind externally, which means
		 they will be exported to the dynamic symbol table,
		 and are preemptible by default.  These symbols cannot
		 be referenced by the non-pic relocations, like
		 R_RISCV_JAL and R_RISCV_RVC_JUMP relocations.

		 However, consider that linker may relax the R_RISCV_CALL
		 relocations to R_RISCV_JAL or R_RISCV_RVC_JUMP, if
		 these relocations are relocated to the plt entries,
		 then we won't report error for them.

		 Perhaps we also need the similar checks for the
		 R_RISCV_BRANCH and R_RISCV_RVC_BRANCH relocations.  */
	      msg = bfd_asprintf (_("%%X%%P: relocation %s against `%s'"
				    " which may bind externally"
				    " can not be used"
				    " when making a shared object;"
				    " recompile with -fPIC\n"),
				  howto->name, h->root.root.string);
	      r = bfd_reloc_notsupported;
	    }
	  break;

	case R_RISCV_TPREL_HI20:
	  relocation = tpoff (info, relocation);
	  break;

	case R_RISCV_TPREL_LO12_I:
	case R_RISCV_TPREL_LO12_S:
	  relocation = tpoff (info, relocation);
	  break;

	case R_RISCV_TPREL_I:
	case R_RISCV_TPREL_S:
	  relocation = tpoff (info, relocation);
	  if (VALID_ITYPE_IMM (relocation + rel->r_addend))
	    {
	      /* We can use tp as the base register.  */
	      bfd_vma insn = bfd_getl32 (contents + rel->r_offset);
	      insn &= ~(OP_MASK_RS1 << OP_SH_RS1);
	      insn |= X_TP << OP_SH_RS1;
	      bfd_putl32 (insn, contents + rel->r_offset);
	    }
	  else
	    r = bfd_reloc_overflow;
	  break;

	case R_RISCV_TLSDESC_IE_LO:
	  {
	    bfd_vma insn = MATCH_LREG | (X_A0 << OP_SH_RD) | (X_A0 << OP_SH_RS1);
	    bfd_putl32 (insn, contents + rel->r_offset);
	    if (riscv_record_pcrel_lo_reloc (&pcrel_relocs, relocation, rel,
					     input_section, info, howto,
					     contents))
	      continue;
	    r = bfd_reloc_overflow;
	    break;
	  }
	case R_RISCV_TLSDESC_LE_HI:
	  {
	    bfd_vma insn = MATCH_LUI | (X_A0 << OP_SH_RD);
	    relocation = tpoff (info, relocation);
	    bfd_putl32 (insn, contents + rel->r_offset);
	    break;
	  }
	case R_RISCV_TLSDESC_LE_LO:
	  {
	    bfd_vma insn = MATCH_ADDI | (X_A0 << OP_SH_RD) | (X_A0 << OP_SH_RS1);
	    relocation = tpoff (info, relocation);
	    bfd_putl32 (insn, contents + rel->r_offset);
	    break;
	  }

	case R_RISCV_GPREL_I:
	case R_RISCV_GPREL_S:
	  {
	    bfd_vma gp = riscv_global_pointer_value (info);
	    bool x0_base = VALID_ITYPE_IMM (relocation + rel->r_addend);
	    if (x0_base || VALID_ITYPE_IMM (relocation + rel->r_addend - gp))
	      {
		/* We can use x0 or gp as the base register.  */
		bfd_vma insn = bfd_getl32 (contents + rel->r_offset);
		insn &= ~(OP_MASK_RS1 << OP_SH_RS1);
		if (!x0_base)
		  {
		    rel->r_addend -= gp;
		    insn |= X_GP << OP_SH_RS1;
		  }
		bfd_putl32 (insn, contents + rel->r_offset);
	      }
	    else
	      r = bfd_reloc_overflow;
	    break;
	  }

	case R_RISCV_PCREL_HI20:
	  absolute = riscv_zero_pcrel_hi_reloc (rel, info, pc, &relocation,
						contents, howto);
	  /* Update howto if relocation is changed.  */
	  howto = riscv_elf_rtype_to_howto (input_bfd,
					    ELFNN_R_TYPE (rel->r_info));
	  if (howto == NULL)
	    r = bfd_reloc_notsupported;
	  else if (!riscv_record_pcrel_hi_reloc (&pcrel_relocs, pc,
						 relocation + rel->r_addend,
						 r_type, absolute))
	    r = bfd_reloc_overflow;
	  break;

	case R_RISCV_PCREL_LO12_I:
	case R_RISCV_PCREL_LO12_S:
	  /* We don't allow section symbols plus addends as the auipc address,
	     because then riscv_relax_delete_bytes would have to search through
	     all relocs to update these addends.  This is also ambiguous, as
	     we do allow offsets to be added to the target address, which are
	     not to be used to find the auipc address.  */
	  if (((sym != NULL && (ELF_ST_TYPE (sym->st_info) == STT_SECTION))
	       || (h != NULL && h->type == STT_SECTION))
	      && rel->r_addend)
	    {
	      msg = _("%pcrel_lo section symbol with an addend");
	      r = bfd_reloc_dangerous;
	      break;
	    }

	  if (riscv_record_pcrel_lo_reloc (&pcrel_relocs, relocation, rel,
					   input_section, info, howto,
					   contents))
	    continue;
	  r = bfd_reloc_overflow;
	  break;

	case R_RISCV_TLS_DTPREL32:
	case R_RISCV_TLS_DTPREL64:
	  relocation = dtpoff (info, relocation);
	  break;

	case R_RISCV_TLSDESC_LOAD_LO12:
	case R_RISCV_TLSDESC_ADD_LO12:
	case R_RISCV_TLSDESC_CALL:
	  if (rel->r_addend)
	    {
	      msg = _("%tlsdesc_lo with addend");
	      r = bfd_reloc_dangerous;
	      break;
	    }

	  if (bfd_link_executable (info))
	    {
	      if (riscv_record_tlsdesc_lo_reloc (&pcrel_relocs, relocation, rel,
						 input_section, info,
						 contents))
		continue;
	      r = bfd_reloc_overflow;
	      break;
	    }

	  if (r_type == R_RISCV_TLSDESC_CALL)
	    continue;

	  if (riscv_record_pcrel_lo_reloc (&pcrel_relocs, relocation, rel,
					   input_section, info, howto,
					   contents))
	      continue;
	  r = bfd_reloc_overflow;
	  break;

	case R_RISCV_32:
	  /* Non ABS symbol should be blocked in check_relocs.  */
	  if (ARCH_SIZE > 32)
	    break;
	  /* Fall through.  */

	case R_RISCV_64:
	  if ((input_section->flags & SEC_ALLOC) == 0)
	    break;

	  if (RISCV_GENERATE_DYNAMIC_RELOC_FOR_PIC (howto->pc_relative, info,
						    h, resolved_to_zero)
	      || RISCV_GENERATE_DYNAMIC_RELOC_FOR_EXE (info, h))
	    {
	      Elf_Internal_Rela outrel;
	      asection *sreloc;

	      /* When generating a shared object, these relocations
		 are copied into the output file to be resolved at run
		 time.  */

	      outrel.r_offset =
		_bfd_elf_section_offset (info->output_bfd, info,
					 input_section, rel->r_offset);
	      bool skip = false;
	      bool relocate = false;
	      if (outrel.r_offset == (bfd_vma) -1)
		skip = true;
	      else if (outrel.r_offset == (bfd_vma) -2)
		{
		  skip = true;
		  relocate = true;
		}
	      else if (h != NULL && bfd_is_abs_symbol (&h->root))
		{
		  /* Don't need dynamic reloc when the ABS symbol is
		     non-dynamic or forced to local.  Maybe just use
		     SYMBOL_REFERENCES_LOCAL to check?  */
		  skip = (h->forced_local || (h->dynindx == -1));
		  relocate = skip;
		}

	      outrel.r_offset += sec_addr (input_section);

	      if (skip)
		memset (&outrel, 0, sizeof outrel);	/* R_RISCV_NONE.  */
	      else if (RISCV_COPY_INPUT_RELOC (info, h))
		{
		  /* Maybe just use !SYMBOL_REFERENCES_LOCAL to check?  */
		  outrel.r_info = ELFNN_R_INFO (h->dynindx, r_type);
		  outrel.r_addend = rel->r_addend;
		}
	      else if (info->enable_dt_relr
		       && input_section->alignment_power != 0
		       && rel->r_offset % 2 == 0)
		{
		  /* Don't emit a relative relocation that is packed, only
		     apply the addend.  */
		  goto do_relocation;
		}
	      else
		{
		  /* This symbol is local, or marked to become local.  */
		  outrel.r_info = ELFNN_R_INFO (0, R_RISCV_RELATIVE);
		  outrel.r_addend = relocation + rel->r_addend;
		}

	      sreloc = elf_section_data (input_section)->sreloc;
	      riscv_elf_append_rela (info->output_bfd, sreloc, &outrel);
	      if (!relocate)
		continue;
	    }
	  break;

	case R_RISCV_TLSDESC_HI20:
	  if (!bfd_link_executable (info))
	    {
	      is_desc = true;
	      goto tls;
	    }
	  /* Not relaxed, so rewrite it in place to IE or LE, as
	     check_relocs picked.  See riscv_resolve_tlsdesc_lo_relocs.  */
	  bfd_putl32 (RISCV_NOP, contents + rel->r_offset);
	  if (!SYMBOL_REFERENCES_LOCAL (info, h))
	    {
	      is_ie = true;
	      goto tls;
	    }
	  if (!riscv_record_pcrel_hi_reloc (&pcrel_relocs, pc,
					    tpoff (info, relocation)
					    + rel->r_addend,
					    R_RISCV_TLSDESC_LE_HI, true))
	    {
	      r = bfd_reloc_overflow;
	      break;
	    }
	  continue;

	case R_RISCV_TLSDESC_IE_HI:
	  bfd_putl32 (MATCH_AUIPC | (X_A0 << OP_SH_RD), contents + rel->r_offset);
	  /* Fall through.  */

	case R_RISCV_TLS_GOT_HI20:
	  is_ie = true;
	  goto tls;

	case R_RISCV_TLS_GD_HI20:
	tls:
	  if (h != NULL)
	    {
	      off = h->got.offset;
	      h->got.offset |= 1;
	    }
	  else
	    {
	      off = local_got_offsets[r_symndx];
	      local_got_offsets[r_symndx] |= 1;
	    }

	  tls_type = _bfd_riscv_elf_tls_type (input_bfd, h, r_symndx);
	  BFD_ASSERT (tls_type & (GOT_TLS_IE | GOT_TLS_GD | GOT_TLSDESC));
	  /* When more than one TLS type is used, the GD slot comes first,
	     then IE, then finally TLSDESC.  */
	  ie_off = 0;
	  if (tls_type & GOT_TLS_GD)
	    ie_off += TLS_GD_GOT_ENTRY_SIZE;

	  desc_off = ie_off;
	  if (tls_type & GOT_TLS_IE)
	    desc_off += TLS_IE_GOT_ENTRY_SIZE;

	  if ((off & 1) != 0)
	    off &= ~1;
	  else
	    {
	      Elf_Internal_Rela outrel;
	      int indx = 0;
	      bool need_relocs = false;

	      if (htab->elf.srelgot == NULL)
		abort ();

	      bool dyn = elf_hash_table (info)->dynamic_sections_created;
	      RISCV_TLS_GD_IE_NEED_DYN_RELOC (info, dyn, h, indx, need_relocs);

	      /* The GOT entries have not been initialized yet.  Do it
		 now, and emit any relocations.  */
	      if (tls_type & GOT_TLS_GD)
		{
		  if (need_relocs)
		    {
		      outrel.r_offset = sec_addr (htab->elf.sgot) + off;
		      outrel.r_addend = 0;
		      outrel.r_info = ELFNN_R_INFO (indx, R_RISCV_TLS_DTPMODNN);
		      bfd_put_NN (info->output_bfd, 0,
				  htab->elf.sgot->contents + off);
		      riscv_elf_append_rela (info->output_bfd,
					     htab->elf.srelgot, &outrel);
		      if (indx == 0)
			{
			  BFD_ASSERT (! unresolved_reloc);
			  bfd_put_NN (info->output_bfd,
				      dtpoff (info, relocation),
				      (htab->elf.sgot->contents
				       + off + RISCV_ELF_WORD_BYTES));
			}
		      else
			{
			  bfd_put_NN (info->output_bfd, 0,
				      (htab->elf.sgot->contents
				       + off + RISCV_ELF_WORD_BYTES));
			  outrel.r_info = ELFNN_R_INFO (indx, R_RISCV_TLS_DTPRELNN);
			  outrel.r_offset += RISCV_ELF_WORD_BYTES;
			  riscv_elf_append_rela (info->output_bfd,
						 htab->elf.srelgot, &outrel);
			}
		    }
		  else
		    {
		      /* If we are not emitting relocations for a
			 general dynamic reference, then we must be in a
			 static link or an executable link with the
			 symbol binding locally.  Mark it as belonging
			 to module 1, the executable.  */
		      bfd_put_NN (info->output_bfd, 1,
				  htab->elf.sgot->contents + off);
		      bfd_put_NN (info->output_bfd,
				  dtpoff (info, relocation),
				  (htab->elf.sgot->contents
				   + off + RISCV_ELF_WORD_BYTES));
		   }
		}

	      if (tls_type & GOT_TLS_IE)
		{
		  if (need_relocs)
		    {
		      bfd_put_NN (info->output_bfd, 0,
				  htab->elf.sgot->contents + off + ie_off);
		      outrel.r_offset = sec_addr (htab->elf.sgot)
					+ off + ie_off;
		      outrel.r_addend = 0;
		      if (indx == 0)
			outrel.r_addend = tpoff (info, relocation);
		      outrel.r_info = ELFNN_R_INFO (indx, R_RISCV_TLS_TPRELNN);
		      riscv_elf_append_rela (info->output_bfd,
					     htab->elf.srelgot, &outrel);
		    }
		  else
		    {
		      bfd_put_NN (info->output_bfd, tpoff (info, relocation),
				  htab->elf.sgot->contents + off + ie_off);
		    }
		}

	      if (tls_type & GOT_TLSDESC)
		{
		  /* TLSDESC is always handled by the dynamic linker and always need
		   * a relocation.  */
		  bfd_put_NN (info->output_bfd, 0,
			      htab->elf.sgot->contents + off + desc_off);
		  outrel.r_offset = sec_addr (htab->elf.sgot)
				    + off + desc_off;
		  outrel.r_addend = 0;
		  if (indx == 0)
		    outrel.r_addend = tlsdescoff (info, relocation);
		  outrel.r_info = ELFNN_R_INFO (indx, R_RISCV_TLSDESC);
		  riscv_elf_append_rela (info->output_bfd,
					 htab->elf.srelgot, &outrel);
		}
	    }

	  BFD_ASSERT (off < (bfd_vma) -2);
	  relocation = sec_addr (htab->elf.sgot) + off;
	  if (is_ie)
	    relocation += ie_off;
	  else if (is_desc)
	    relocation += desc_off;
	  unresolved_reloc = false;
	  if (r_type == R_RISCV_TLSDESC_HI20 && is_ie)
	    {
	      /* Rewritten in place to IE; the auipc moves to the
		 %tlsdesc_add_lo, so record the GOT address itself.  */
	      if (riscv_record_pcrel_hi_reloc (&pcrel_relocs, pc, relocation,
					       R_RISCV_TLSDESC_IE_HI, true))
		continue;
	      r = bfd_reloc_overflow;
	      break;
	    }
	  if (!riscv_record_pcrel_hi_reloc (&pcrel_relocs, pc,
					    relocation, r_type,
					    false))
	    r = bfd_reloc_overflow;
	  break;

	default:
	  r = bfd_reloc_notsupported;
	}

      /* Dynamic relocs are not propagated for SEC_DEBUGGING sections
	 because such sections are not SEC_ALLOC and thus ld.so will
	 not process them.  */
      if (unresolved_reloc
	  && !((input_section->flags & SEC_DEBUGGING) != 0
	       && h->def_dynamic)
	  && _bfd_elf_section_offset (info->output_bfd, info, input_section,
				      rel->r_offset) != (bfd_vma) -1)
	{
	  msg = bfd_asprintf (_("%%X%%P: unresolvable %s relocation against "
				"symbol `%s'\n"),
			      howto->name,
			      h->root.root.string);
	  r = bfd_reloc_notsupported;
	}

 do_relocation:
      if (r == bfd_reloc_ok)
	r = perform_relocation (howto, rel, relocation, input_section,
				input_bfd, contents);

      /* We should have already detected the error and set message before.
	 If the error message isn't set since the linker runs out of memory
	 or we don't set it before, then we should set the default message
	 with the "internal error" string here.  */
      switch (r)
	{
	case bfd_reloc_ok:
	  continue;

	case bfd_reloc_overflow:
	  info->callbacks->reloc_overflow
	    (info, (h ? &h->root : NULL), name, howto->name,
	     (bfd_vma) 0, input_bfd, input_section, rel->r_offset);
	  break;

	case bfd_reloc_undefined:
	  info->callbacks->undefined_symbol
	    (info, name, input_bfd, input_section, rel->r_offset,
	     true);
	  break;

	case bfd_reloc_outofrange:
	  if (msg == NULL)
	    msg = _("%X%P: internal error: out of range error\n");
	  break;

	case bfd_reloc_notsupported:
	  if (msg == NULL)
	    msg = _("%X%P: internal error: unsupported relocation error\n");
	  break;

	case bfd_reloc_dangerous:
	  /* The error message should already be set.  */
	  if (msg == NULL)
	    msg = _("dangerous relocation error");
	  info->callbacks->reloc_dangerous
	    (info, msg, input_bfd, input_section, rel->r_offset);
	  break;

	default:
	  msg = _("%X%P: internal error: unknown error\n");
	  break;
	}

      /* Do not report error message for the dangerous relocation again.  */
      if (msg && r != bfd_reloc_dangerous)
	info->callbacks->einfo (msg);

      /* We already reported the error via a callback, so don't try to report
	 it again by returning false.  That leads to spurious errors.  */
      ret = true;
      goto out;
    }

  ret = (riscv_resolve_tlsdesc_lo_relocs (&pcrel_relocs)
	 && riscv_resolve_pcrel_lo_relocs (&pcrel_relocs));
 out:
  riscv_free_pcrel_relocs (&pcrel_relocs);
  return ret;
}

/* Finish up dynamic symbol handling.  We set the contents of various
   dynamic sections here.  */

static bool
riscv_elf_finish_dynamic_symbol (struct bfd_link_info *info,
				 struct elf_link_hash_entry *h,
				 Elf_Internal_Sym *sym)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  elf_backend_data *bed = get_elf_backend_data (info->output_bfd);

  if (h->plt.offset != (bfd_vma) -1)
    {
      /* We've decided to create a PLT entry for this symbol.  */
      bfd_byte *loc;
      bfd_vma plt_idx, got_offset, got_address;
      Elf_Internal_Rela rela;
      asection *plt, *gotplt, *relplt;

      /* When building a static executable, use .iplt, .igot.plt and
	 .rela.iplt sections for STT_GNU_IFUNC symbols.  */
      if (htab->elf.splt != NULL)
        {
          plt = htab->elf.splt;
          gotplt = htab->elf.sgotplt;
          relplt = htab->elf.srelplt;
        }
      else
        {
          plt = htab->elf.iplt;
          gotplt = htab->elf.igotplt;
          relplt = htab->elf.irelplt;
        }

      /* This symbol has an entry in the procedure linkage table.  Set
         it up.  */
      if ((h->dynindx == -1
	   && !((h->forced_local || bfd_link_executable (info))
		&& h->def_regular
		&& h->type == STT_GNU_IFUNC))
	  || plt == NULL
	  || gotplt == NULL
	  || relplt == NULL)
	abort ();

      /* Calculate the index of the entry and the offset of .got.plt entry.
	 For static executables, we don't reserve anything.  */
      if (plt == htab->elf.splt)
	{
	  plt_idx = (h->plt.offset - htab->plt_header_size)
		     / htab->plt_entry_size;
	  got_offset = GOTPLT_HEADER_SIZE + (plt_idx * GOT_ENTRY_SIZE);
	}
      else
	{
	  plt_idx = h->plt.offset / htab->plt_entry_size;
	  got_offset = plt_idx * GOT_ENTRY_SIZE;
	}

      /* Calculate the address of the .got.plt entry.  */
      got_address = sec_addr (gotplt) + got_offset;


      /* Fill in the PLT entry itself.  */
      if (! htab->make_plt_entry (info->output_bfd, gotplt, got_offset,
				  plt, h->plt.offset))
	return false;


      /* Fill in the initial value of the .got.plt entry.  */
      loc = gotplt->contents + (got_address - sec_addr (gotplt));
      bfd_put_NN (info->output_bfd, sec_addr (plt), loc);

      rela.r_offset = got_address;

      if (h->dynindx == -1
	  || ((bfd_link_executable (info)
	       || ELF_ST_VISIBILITY (h->other) != STV_DEFAULT)
	      && h->def_regular
	      && h->type == STT_GNU_IFUNC))
	{
	  info->callbacks->minfo (_("Local IFUNC function `%s' in %pB\n"),
				  h->root.root.string,
				  h->root.u.def.section->owner);

	  /* If an STT_GNU_IFUNC symbol is locally defined, generate
	     R_RISCV_IRELATIVE instead of R_RISCV_JUMP_SLOT.  */
	  asection *sec = h->root.u.def.section;
	  rela.r_info = ELFNN_R_INFO (0, R_RISCV_IRELATIVE);
	  rela.r_addend = h->root.u.def.value
			  + sec->output_section->vma
			  + sec->output_offset;
	}
      else
	{
	  /* Fill in the entry in the .rela.plt section.  */
	  rela.r_info = ELFNN_R_INFO (h->dynindx, R_RISCV_JUMP_SLOT);
	  rela.r_addend = 0;
	}

      loc = relplt->contents + plt_idx * sizeof (ElfNN_External_Rela);
      bed->s->swap_reloca_out (info->output_bfd, &rela, loc);

      if (!h->def_regular)
	{
	  /* Mark the symbol as undefined, rather than as defined in
	     the .plt section.  Leave the value alone.  */
	  sym->st_shndx = SHN_UNDEF;
	  /* If the symbol is weak, we do need to clear the value.
	     Otherwise, the PLT entry would provide a definition for
	     the symbol even if the symbol wasn't defined anywhere,
	     and so the symbol would never be NULL.  */
	  if (!h->ref_regular_nonweak || !h->pointer_equality_needed)
	    sym->st_value = 0;
	}
    }

  if (h->got.offset != (bfd_vma) -1
      && !(riscv_elf_hash_entry (h)->tls_type & (GOT_TLS_GD | GOT_TLS_IE | GOT_TLSDESC))
      && !UNDEFWEAK_NO_DYNAMIC_RELOC (info, h))
    {
      asection *sgot;
      asection *srela;
      Elf_Internal_Rela rela;
      bool use_elf_append_rela = true;

      /* This symbol has an entry in the GOT.  Set it up.  */

      sgot = htab->elf.sgot;
      srela = htab->elf.srelgot;
      BFD_ASSERT (sgot != NULL && srela != NULL);

      rela.r_offset = sec_addr (sgot) + (h->got.offset &~ (bfd_vma) 1);

      /* Handle the ifunc symbol in GOT entry.  */
      if (h->def_regular
	  && h->type == STT_GNU_IFUNC)
	{
	  if (h->plt.offset == (bfd_vma) -1)
	    {
	      /* STT_GNU_IFUNC is referenced without PLT.  */

	      if (htab->elf.splt == NULL)
		{
		  /* Use .rela.iplt section to store .got relocations
		     in static executable.  */
		  srela = htab->elf.irelplt;

		  /* Do not use riscv_elf_append_rela to add dynamic
		     relocs.  */
		  use_elf_append_rela = false;
		}

	      if (SYMBOL_REFERENCES_LOCAL (info, h))
		{
		  info->callbacks->minfo (_("Local IFUNC function `%s' in %pB\n"),
					  h->root.root.string,
					  h->root.u.def.section->owner);

		  rela.r_info = ELFNN_R_INFO (0, R_RISCV_IRELATIVE);
		  rela.r_addend = (h->root.u.def.value
				   + h->root.u.def.section->output_section->vma
				   + h->root.u.def.section->output_offset);
		}
	      else
		{
		  /* Generate R_RISCV_NN.  */
		  goto do_reloc_nn;
		}
	    }
	  else if (bfd_link_pic (info))
	    {
	      /* Generate R_RISCV_NN.  */
	      goto do_reloc_nn;
	    }
	  else
	    {
	      asection *plt;

	      if (!h->pointer_equality_needed)
		abort ();

	      /* For non-shared object, we can't use .got.plt, which
		 contains the real function address if we need pointer
		 equality.  We load the GOT entry with the PLT entry.  */
	      plt = htab->elf.splt ? htab->elf.splt : htab->elf.iplt;
	      bfd_put_NN (info->output_bfd, (plt->output_section->vma
					     + plt->output_offset
					     + h->plt.offset),
			  htab->elf.sgot->contents
			  + (h->got.offset & ~(bfd_vma) 1));
	      return true;
	    }
	}
      else if (bfd_link_pic (info)
	       && SYMBOL_REFERENCES_LOCAL (info, h))
	{
	  /* If this is a local symbol reference, we just want to emit
	     a RELATIVE reloc.  This can happen if it is a -Bsymbolic link,
	     or a pie link, or the symbol was forced to be local because
	     of a version file.  The entry in the global offset table will
	     already have been initialized in the relocate_section function.  */
	  BFD_ASSERT ((h->got.offset & 1) != 0);

	  /* Don't emit relative relocs if they are packed.  */
	  if (info->enable_dt_relr)
	    goto skip_got_reloc;

	  asection *sec = h->root.u.def.section;
	  rela.r_info = ELFNN_R_INFO (0, R_RISCV_RELATIVE);
	  rela.r_addend = (h->root.u.def.value
			   + sec->output_section->vma
			   + sec->output_offset);
	}
      else
	{
  do_reloc_nn:
	  BFD_ASSERT ((h->got.offset & 1) == 0);
	  BFD_ASSERT (h->dynindx != -1);
	  rela.r_info = ELFNN_R_INFO (h->dynindx, R_RISCV_NN);
	  rela.r_addend = 0;
	  bfd_put_NN (info->output_bfd, 0,
		      sgot->contents + (h->got.offset & ~(bfd_vma) 1));
	}

      if (use_elf_append_rela)
	riscv_elf_append_rela (info->output_bfd, srela, &rela);
      else
	{
	  /* Use riscv_elf_append_rela to add the dynamic relocs into
	     .rela.iplt may cause the overwrite problems.  Since we insert
	     the relocs for PLT didn't handle the reloc_index of .rela.iplt,
	     but the riscv_elf_append_rela adds the relocs to the place
	     that are calculated from the reloc_index (in seqential).

	     One solution is that add these dynamic relocs (GOT IFUNC)
	     from the last of .rela.iplt section.  */
	  bfd_vma iplt_idx = htab->last_iplt_index--;
	  bfd_byte *loc = srela->contents
			  + iplt_idx * sizeof (ElfNN_External_Rela);
	  bed->s->swap_reloca_out (info->output_bfd, &rela, loc);
	}
    }

 skip_got_reloc:

  if (h->needs_copy)
    {
      Elf_Internal_Rela rela;
      asection *s;

      /* This symbols needs a copy reloc.  Set it up.  */
      BFD_ASSERT (h->dynindx != -1);

      rela.r_offset = sec_addr (h->root.u.def.section) + h->root.u.def.value;
      rela.r_info = ELFNN_R_INFO (h->dynindx, R_RISCV_COPY);
      rela.r_addend = 0;
      if (h->root.u.def.section == htab->elf.sdynrelro)
	s = htab->elf.sreldynrelro;
      else
	s = htab->elf.srelbss;
      riscv_elf_append_rela (info->output_bfd, s, &rela);
    }

  /* Mark some specially defined symbols as absolute.  */
  if (h == htab->elf.hdynamic
      || (h == htab->elf.hgot || h == htab->elf.hplt))
    sym->st_shndx = SHN_ABS;

  return true;
}

/* Finish up local dynamic symbol handling.  We set the contents of
   various dynamic sections here.  */

static int
riscv_elf_finish_local_dynamic_symbol (void **slot, void *inf)
{
  struct elf_link_hash_entry *h = (struct elf_link_hash_entry *) *slot;
  struct bfd_link_info *info = (struct bfd_link_info *) inf;

  return riscv_elf_finish_dynamic_symbol (info, h, NULL);
}

/* Finish up the dynamic sections.  */

static bool
riscv_finish_dyn (struct bfd_link_info *info,
		  bfd *dynobj, asection *sdyn)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  elf_backend_data *bed = get_elf_backend_data (info->output_bfd);
  size_t dynsize = bed->s->sizeof_dyn;
  bfd_byte *dyncon, *dynconend;

  dynconend = sdyn->contents + sdyn->size;
  for (dyncon = sdyn->contents; dyncon < dynconend; dyncon += dynsize)
    {
      Elf_Internal_Dyn dyn;
      asection *s;

      bed->s->swap_dyn_in (dynobj, dyncon, &dyn);

      switch (dyn.d_tag)
	{
	case DT_PLTGOT:
	  s = htab->elf.sgotplt;
	  dyn.d_un.d_ptr = s->output_section->vma + s->output_offset;
	  break;
	case DT_JMPREL:
	  s = htab->elf.srelplt;
	  dyn.d_un.d_ptr = s->output_section->vma + s->output_offset;
	  break;
	case DT_PLTRELSZ:
	  s = htab->elf.srelplt;
	  dyn.d_un.d_val = s->size;
	  break;
	default:
	  continue;
	}

      bed->s->swap_dyn_out (info->output_bfd, &dyn, dyncon);
    }
  return true;
}

static bool
riscv_elf_finish_dynamic_sections (struct bfd_link_info *info,
				   bfd_byte *buf ATTRIBUTE_UNUSED)
{
  bfd *dynobj;
  asection *sdyn;
  struct riscv_elf_link_hash_table *htab;

  htab = riscv_elf_hash_table (info);
  BFD_ASSERT (htab != NULL);
  dynobj = htab->elf.dynobj;

  sdyn = bfd_get_linker_section (dynobj, ".dynamic");

  if (elf_hash_table (info)->dynamic_sections_created)
    {
      asection *splt;
      bool ret;

      splt = htab->elf.splt;
      BFD_ASSERT (splt != NULL && sdyn != NULL);

      ret = riscv_finish_dyn (info, dynobj, sdyn);

      if (!ret)
	return ret;

      /* Fill in the head and tail entries in the procedure linkage table.  */
      if (splt->size > 0)
	{
	  ret = htab->make_plt_header (info->output_bfd, htab);
	  if (!ret)
	    return ret;

	  elf_section_data (splt->output_section)->this_hdr.sh_entsize
	    = htab->plt_entry_size;
	}
    }

  if (htab->elf.sgotplt && htab->elf.sgotplt->size > 0)
    {
      asection *output_section = htab->elf.sgotplt->output_section;

      if (bfd_is_abs_section (output_section))
	{
	  (*_bfd_error_handler)
	    (_("discarded output section: `%pA'"), htab->elf.sgotplt);
	  return false;
	}

      /* Write the first two entries in .got.plt, needed for the dynamic
	 linker.  */
      bfd_put_NN (info->output_bfd, -1, htab->elf.sgotplt->contents);
      bfd_put_NN (info->output_bfd, 0,
		  htab->elf.sgotplt->contents + GOT_ENTRY_SIZE);

      elf_section_data (output_section)->this_hdr.sh_entsize = GOT_ENTRY_SIZE;
    }

  if (htab->elf.sgot && htab->elf.sgot->size > 0)
    {
      asection *output_section = htab->elf.sgot->output_section;

      if (!bfd_is_abs_section (output_section))
	{
	  /* Set the first entry in the global offset table to the address of
	     the dynamic section.  */
	  bfd_vma val = sdyn ? sec_addr (sdyn) : 0;
	  bfd_put_NN (info->output_bfd, val, htab->elf.sgot->contents);

	  elf_section_data (output_section)->this_hdr.sh_entsize = GOT_ENTRY_SIZE;
	}
    }

  /* Fill PLT and GOT entries for local STT_GNU_IFUNC symbols.  */
  htab_traverse (htab->loc_hash_table,
		 riscv_elf_finish_local_dynamic_symbol,
		 info);

  return true;
}

/* Return address for Ith PLT stub in section PLT, for relocation REL
   or (bfd_vma) -1 if it should not be included.  */

static bfd_vma
riscv_elf_plt_sym_val (bfd_vma i, const asection *plt,
		       const arelent *rel ATTRIBUTE_UNUSED)
{
  unsigned plt_type = _bfd_riscv_elf_tdata (plt->owner)->plt_type;
  switch (plt_type)
    {
    case PLT_NORMAL:
      return plt->vma + (PLT_HEADER_SIZE) + (i * PLT_ENTRY_SIZE);

    case PLT_ZICFILP_UNLABELED:
      return plt->vma + PLT_ZICFILP_UNLABELED_HEADER_SIZE + (i * PLT_ZICFILP_UNLABELED_ENTRY_SIZE);

    default:
      abort ();
    }
}

/* Used to decide how to sort relocs in an optimal manner for the
   dynamic linker, before writing them out.  */

static enum elf_reloc_type_class
riscv_reloc_type_class (const struct bfd_link_info *info,
			const asection *rel_sec ATTRIBUTE_UNUSED,
			const Elf_Internal_Rela *rela)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);

  if (htab->elf.dynsym != NULL
      && htab->elf.dynsym->contents != NULL)
    {
      /* Check relocation against STT_GNU_IFUNC symbol if there are
	 dynamic symbols.  */
      bfd *abfd = info->output_bfd;
      elf_backend_data *bed = get_elf_backend_data (abfd);
      unsigned long r_symndx = ELFNN_R_SYM (rela->r_info);
      if (r_symndx != STN_UNDEF)
	{
	  Elf_Internal_Sym sym;
	  if (!bed->s->swap_symbol_in (abfd,
				       (htab->elf.dynsym->contents
					+ r_symndx * bed->s->sizeof_sym),
				       0, &sym))
	    {
	      /* xgettext:c-format */
	      _bfd_error_handler (_("%pB symbol number %lu references"
				    " nonexistent SHT_SYMTAB_SHNDX section"),
				  abfd, r_symndx);
	      /* Ideally an error class should be returned here.  */
	    }
	  else if (ELF_ST_TYPE (sym.st_info) == STT_GNU_IFUNC)
	    return reloc_class_ifunc;
	}
    }

  switch (ELFNN_R_TYPE (rela->r_info))
    {
    case R_RISCV_IRELATIVE:
      return reloc_class_ifunc;
    case R_RISCV_RELATIVE:
      return reloc_class_relative;
    case R_RISCV_JUMP_SLOT:
      return reloc_class_plt;
    case R_RISCV_COPY:
      return reloc_class_copy;
    default:
      return reloc_class_normal;
    }
}

static bool
riscv_elf_merge_private_bfd_data (bfd *ibfd, struct bfd_link_info *info)
{
  return _bfd_riscv_elf_merge_private_bfd_data (ibfd, info, ARCH_SIZE);
}

/* Ignore and report warning for the unknwon elf attribute.  */

static bool
riscv_elf_obj_attrs_handle_unknown (bfd *abfd, int tag)
{
  _bfd_error_handler
    /* xgettext:c-format */
    (_("warning: %pB: unknown RISCV ABI object attribute %d"),
     abfd, tag);
  return true;
}

/* A second format for recording PC-relative hi relocations.  This stores the
   information required to relax them to GP-relative addresses.  */

typedef struct riscv_pcgp_hi_reloc riscv_pcgp_hi_reloc;
struct riscv_pcgp_hi_reloc
{
  bfd_vma hi_sec_off;
  bfd_vma hi_addend;
  bfd_vma hi_addr;
  unsigned hi_sym;
  asection *sym_sec;
  struct elf_link_hash_entry *h;
  bool undefined_weak;
  riscv_pcgp_hi_reloc *next;
};

typedef struct riscv_pcgp_lo_reloc riscv_pcgp_lo_reloc;
struct riscv_pcgp_lo_reloc
{
  bfd_vma hi_sec_off;
  riscv_pcgp_lo_reloc *next;
};

typedef struct
{
  riscv_pcgp_hi_reloc *hi;
  riscv_pcgp_lo_reloc *lo;
} riscv_pcgp_relocs;

/* Initialize the pcgp reloc info in P.  */

static bool
riscv_init_pcgp_relocs (riscv_pcgp_relocs *p)
{
  p->hi = NULL;
  p->lo = NULL;
  return true;
}

/* Free the pcgp reloc info in P.  */

static void
riscv_free_pcgp_relocs (riscv_pcgp_relocs *p,
			bfd *abfd ATTRIBUTE_UNUSED,
			asection *sec ATTRIBUTE_UNUSED)
{
  riscv_pcgp_hi_reloc *c;
  riscv_pcgp_lo_reloc *l;

  for (c = p->hi; c != NULL; )
    {
      riscv_pcgp_hi_reloc *next = c->next;
      free (c);
      c = next;
    }

  for (l = p->lo; l != NULL; )
    {
      riscv_pcgp_lo_reloc *next = l->next;
      free (l);
      l = next;
    }
}

/* Record pcgp hi part reloc info in P, using HI_SEC_OFF as the lookup index.
   The HI_ADDEND, HI_ADDR, HI_SYM, and SYM_SEC args contain info required to
   relax the corresponding lo part reloc.  */

static bool
riscv_record_pcgp_hi_reloc (riscv_pcgp_relocs *p, bfd_vma hi_sec_off,
			    bfd_vma hi_addend, bfd_vma hi_addr,
			    unsigned hi_sym, asection *sym_sec,
			    struct elf_link_hash_entry *h,
			    bool undefined_weak)
{
  riscv_pcgp_hi_reloc *new = bfd_malloc (sizeof (*new));
  if (!new)
    return false;
  new->hi_sec_off = hi_sec_off;
  new->hi_addend = hi_addend;
  new->hi_addr = hi_addr;
  new->hi_sym = hi_sym;
  new->sym_sec = sym_sec;
  new->h = h;
  new->undefined_weak = undefined_weak;
  new->next = p->hi;
  p->hi = new;
  return true;
}

/* Look up hi part pcgp reloc info in P, using HI_SEC_OFF as the lookup index.
   This is used by a lo part reloc to find the corresponding hi part reloc.  */

static riscv_pcgp_hi_reloc *
riscv_find_pcgp_hi_reloc (riscv_pcgp_relocs *p, bfd_vma hi_sec_off)
{
  riscv_pcgp_hi_reloc *c;

  for (c = p->hi; c != NULL; c = c->next)
    if (c->hi_sec_off == hi_sec_off)
      return c;
  return NULL;
}

/* Record pcgp lo part reloc info in P, using HI_SEC_OFF as the lookup info.
   This is used to record relocs that can't be relaxed.  */

static bool
riscv_record_pcgp_lo_reloc (riscv_pcgp_relocs *p, bfd_vma hi_sec_off)
{
  riscv_pcgp_lo_reloc *new = bfd_malloc (sizeof (*new));
  if (!new)
    return false;
  new->hi_sec_off = hi_sec_off;
  new->next = p->lo;
  p->lo = new;
  return true;
}

/* Look up lo part pcgp reloc info in P, using HI_SEC_OFF as the lookup index.
   This is used by a hi part reloc to find the corresponding lo part reloc.  */

static bool
riscv_find_pcgp_lo_reloc (riscv_pcgp_relocs *p, bfd_vma hi_sec_off)
{
  riscv_pcgp_lo_reloc *c;

  for (c = p->lo; c != NULL; c = c->next)
    if (c->hi_sec_off == hi_sec_off)
      return true;
  return false;
}

static void
riscv_update_pcgp_relocs (riscv_pcgp_relocs *p, asection *deleted_sec,
			  bfd_vma deleted_addr, size_t deleted_count)
{
  /* Bytes have already been deleted and toaddr should match the old section
     size for our checks, so adjust it here.  */
  bfd_vma toaddr = deleted_sec->size + deleted_count;
  riscv_pcgp_lo_reloc *l;
  riscv_pcgp_hi_reloc *h;

  /* Update section offsets of corresponding pcrel_hi relocs for the pcrel_lo
     entries where they occur after the deleted bytes.  */
  for (l = p->lo; l != NULL; l = l->next)
    if (l->hi_sec_off > deleted_addr
	&& l->hi_sec_off < toaddr)
      l->hi_sec_off -= deleted_count;

  /* Update both section offsets, and symbol values of pcrel_hi relocs where
     these values occur after the deleted bytes.  */
  for (h = p->hi; h != NULL; h = h->next)
    {
      if (h->hi_sec_off > deleted_addr
	  && h->hi_sec_off < toaddr)
	h->hi_sec_off -= deleted_count;
      if (h->sym_sec == deleted_sec
	  && h->hi_addr > deleted_addr
	  && h->hi_addr < toaddr)
      h->hi_addr -= deleted_count;
    }
}

/* Delete some bytes, adjust relcocations and symbol table from a section.  */

static bool
_riscv_relax_delete_bytes (bfd *abfd,
			   asection *sec,
			   bfd_vma addr,
			   size_t count,
			   struct bfd_link_info *link_info,
			   riscv_pcgp_relocs *p,
			   bfd_vma delete_total,
			   bfd_vma toaddr)
{
  unsigned int i, symcount;
  struct elf_link_hash_entry **sym_hashes = elf_sym_hashes (abfd);
  Elf_Internal_Shdr *symtab_hdr = &elf_symtab_hdr (abfd);
  unsigned int sec_shndx = _bfd_elf_section_from_bfd_section (abfd, sec);
  struct bfd_elf_section_data *data = elf_section_data (sec);
  bfd_byte *contents = data->this_hdr.contents;
  size_t bytes_to_move;

  if (! _bfd_elf_relax_delete_range_ok (abfd, sec, addr, count, toaddr))
    return false;

  bytes_to_move = toaddr - addr - count;

  /* Actually delete the bytes.  */
  sec->size -= count;
  memmove (contents + addr, contents + addr + count + delete_total, bytes_to_move);

  /* Still adjust relocations and symbols in non-linear times.  */
  toaddr = sec->size + count;

  /* Adjust the location of all of the relocs.  Note that we need not
     adjust the addends, since all PC-relative references must be against
     symbols, which we will adjust below.  */
  for (i = 0; i < sec->reloc_count; i++)
    if (data->relocs[i].r_offset > addr && data->relocs[i].r_offset < toaddr)
      data->relocs[i].r_offset -= count;

  /* Adjust the hi_sec_off, and the hi_addr of any entries in the pcgp relocs
     table for which these values occur after the deleted bytes.  */
  if (p)
    riscv_update_pcgp_relocs (p, sec, addr, count);

  /* Adjust the local symbols defined in this section.  */
  for (i = 0; i < symtab_hdr->sh_info; i++)
    {
      Elf_Internal_Sym *sym = (Elf_Internal_Sym *) symtab_hdr->contents + i;
      if (sym->st_shndx == sec_shndx)
	{
	  /* If the symbol is in the range of memory we just moved, we
	     have to adjust its value.  */
	  if (sym->st_value > addr && sym->st_value <= toaddr)
	    sym->st_value -= count;

	  /* If the symbol *spans* the bytes we just deleted (i.e. its
	     *end* is in the moved bytes but its *start* isn't), then we
	     must adjust its size.

	     This test needs to use the original value of st_value, otherwise
	     we might accidentally decrease size when deleting bytes right
	     before the symbol.  But since deleted relocs can't span across
	     symbols, we can't have both a st_value and a st_size decrease,
	     so it is simpler to just use an else.  */
	  else if (sym->st_value <= addr
		   && sym->st_value + sym->st_size > addr
		   && sym->st_value + sym->st_size <= toaddr)
	    sym->st_size -= count;
	}
    }

  /* Now adjust the global symbols defined in this section.  */
  symcount = ((symtab_hdr->sh_size / sizeof (ElfNN_External_Sym))
	      - symtab_hdr->sh_info);

  for (i = 0; i < symcount; i++)
    {
      struct elf_link_hash_entry *sym_hash = sym_hashes[i];

      /* The '--wrap SYMBOL' option is causing a pain when the object file,
	 containing the definition of __wrap_SYMBOL, includes a direct
	 call to SYMBOL as well. Since both __wrap_SYMBOL and SYMBOL reference
	 the same symbol (which is __wrap_SYMBOL), but still exist as two
	 different symbols in 'sym_hashes', we don't want to adjust
	 the global symbol __wrap_SYMBOL twice.

	 The same problem occurs with symbols that are versioned_hidden, as
	 foo becomes an alias for foo@BAR, and hence they need the same
	 treatment.  */
      if (link_info->wrap_hash != NULL
	  || sym_hash->versioned != unversioned)
	{
	  struct elf_link_hash_entry **cur_sym_hashes;

	  /* Loop only over the symbols which have already been checked.  */
	  for (cur_sym_hashes = sym_hashes; cur_sym_hashes < &sym_hashes[i];
	       cur_sym_hashes++)
	    {
	      /* If the current symbol is identical to 'sym_hash', that means
		 the symbol was already adjusted (or at least checked).  */
	      if (*cur_sym_hashes == sym_hash)
		break;
	    }
	  /* Don't adjust the symbol again.  */
	  if (cur_sym_hashes < &sym_hashes[i])
	    continue;
	}

      if ((sym_hash->root.type == bfd_link_hash_defined
	   || sym_hash->root.type == bfd_link_hash_defweak)
	  && sym_hash->root.u.def.section == sec)
	{
	  /* As above, adjust the value if needed.  */
	  if (sym_hash->root.u.def.value > addr
	      && sym_hash->root.u.def.value <= toaddr)
	    sym_hash->root.u.def.value -= count;

	  /* As above, adjust the size if needed.  */
	  else if (sym_hash->root.u.def.value <= addr
		   && sym_hash->root.u.def.value + sym_hash->size > addr
		   && sym_hash->root.u.def.value + sym_hash->size <= toaddr)
	    sym_hash->size -= count;
	}
    }

  /* Adjust the offsets for all record relr in this section.  */
  struct relr_entry *relr = riscv_elf_section_data (sec)->relr;
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (link_info);
  struct relr_entry *relr_end = NULL;
  if (htab->relr_count)
    relr_end = htab->relr + htab->relr_count;
  for (; relr && relr < relr_end && relr->sec == sec; relr++)
    if (relr->off > addr && relr->off < toaddr)
      relr->off -= count;

  return true;
}

typedef bool (*relax_delete_t) (bfd *, asection *,
				bfd_vma, size_t,
				struct bfd_link_info *,
				riscv_pcgp_relocs *,
				Elf_Internal_Rela *,
				bool preserve_relax);

static relax_delete_t riscv_relax_delete_bytes;

/* Do not delete some bytes from a section while relaxing.
   Just mark the deleted bytes as R_RISCV_DELETE.  If PRESERVE_RELAX is true,
   use R_RISCV_DELETE_AND_RELAX to preserve the ability to further relax.  */

static bool
_riscv_relax_delete_piecewise (bfd *abfd ATTRIBUTE_UNUSED,
			       asection *sec ATTRIBUTE_UNUSED,
			       bfd_vma addr,
			       size_t count,
			       struct bfd_link_info *link_info ATTRIBUTE_UNUSED,
			       riscv_pcgp_relocs *p ATTRIBUTE_UNUSED,
			       Elf_Internal_Rela *rel,
			       bool preserve_relax)
{
  if (rel == NULL)
    return false;
  rel->r_info = ELFNN_R_INFO (0, preserve_relax
			      ? R_RISCV_DELETE_AND_RELAX : R_RISCV_DELETE);
  rel->r_offset = addr;
  rel->r_addend = count;
  return true;
}

/* Delete some bytes from a section while relaxing.  */

static bool
_riscv_relax_delete_immediate (bfd *abfd,
			       asection *sec,
			       bfd_vma addr,
			       size_t count,
			       struct bfd_link_info *link_info,
			       riscv_pcgp_relocs *p,
			       Elf_Internal_Rela *rel,
			       bool preserve_relax ATTRIBUTE_UNUSED)
{
  if (rel != NULL)
    rel->r_info = ELFNN_R_INFO (0, R_RISCV_NONE);
  return _riscv_relax_delete_bytes (abfd, sec, addr, count,
				    link_info, p, 0, sec->size);
}

/* Return the cm.jt hash table for x0, or the cm.jalt hash table for ra.  */

static htab_t
riscv_get_jvt_htab (struct bfd_link_info *info, unsigned int link_reg)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);

  if (htab == NULL || !riscv_ensure_jvt_htab (htab))
    return NULL;

  if (link_reg == 0)
    return htab->jvt_htab->jt_htab;
  if (link_reg == X_RA)
    return htab->jvt_htab->jalt_htab;

  return NULL;
}

/* The zero-sized input is intentionally not a physical reservation:
   even transient padding can invalidate a fixed-size linker-script slot.  */

static bool
riscv_jvt_layout_pending (struct bfd_link_info *info)
{
  riscv_jvt_htab_t *jvt = riscv_elf_hash_table (info)->jvt_htab;

  return (jvt != NULL && !jvt->selection_done && jvt->jvt_sec != NULL
	  && jvt->jvt_sec->output_section != NULL
	  && !discarded_section (jvt->jvt_sec));
}

/* Give ordinary shortening the most favourable displacement within the
   deferred byte allowance.  This estimates instruction cost; script
   padding can still change, so do not use it to establish reach.  */

static bfd_vma
riscv_jvt_nearest (bfd_vma disp, bfd_vma allowance)
{
  if ((bfd_signed_vma) disp < 0)
    return allowance >= -disp ? 0 : disp + allowance;
  return allowance >= disp ? 0 : disp - allowance;
}

/* Record JAL, CALL, or CALL_PLT as a jump table candidate.  */

static bool
_bfd_riscv_jvt_record (bfd *abfd, asection *sec,
		       asection *sym_sec,
		       struct bfd_link_info *link_info,
		       struct elf_link_hash_entry *h ATTRIBUTE_UNUSED,
		       Elf_Internal_Rela *rel,
		       bfd_vma symval,
		       bfd_vma max_alignment ATTRIBUTE_UNUSED,
		       bfd_vma reserve_size ATTRIBUTE_UNUSED,
		       bool *again ATTRIBUTE_UNUSED,
		       riscv_pcgp_relocs *pcgp_relocs ATTRIBUTE_UNUSED,
		       bool undefined_weak ATTRIBUTE_UNUSED)
{
  bfd_byte *contents = elf_section_data (sec)->this_hdr.contents;
  int type = ELFNN_R_TYPE (rel->r_info);
  bfd_vma insn;
  bfd_size_type benefit;
  unsigned int rd;
  htab_t tbljal_htab;
  const char *name;
  riscv_jvt_key_t key;

  if (type == R_RISCV_CALL || type == R_RISCV_CALL_PLT)
    {
      insn = bfd_getl32 (contents + rel->r_offset + 4);
      benefit = (4 + 4) - 2; /* AUIPC + JALR -> cm.jt/cm.jalt.  */
    }
  else if (type == R_RISCV_JAL)
    {
      insn = bfd_getl32 (contents + rel->r_offset);
      benefit = 4 - 2; /* JAL -> cm.jt/cm.jalt.  */
    }
  else
    abort ();

  rd = (insn >> OP_SH_RD) & OP_MASK_RD;
  if (sec != sym_sec)
    {
      /* Shortening a transfer between inputs was deferred, so its current
	 length is not its ordinary cost.  Estimate that cost at the
	 pre-table addresses.  A reachable compressed jump pays nothing
	 towards the table, and a reachable JAL pays only two bytes.  */
      riscv_jvt_htab_t *jvt = riscv_elf_hash_table (link_info)->jvt_htab;
      bfd_vma allowance = jvt->deferred_bytes;
      bfd_vma disp = riscv_jvt_nearest
	(symval - (sec_addr (sec) + rel->r_offset), allowance);
      if ((elf_elfheader (abfd)->e_flags & EF_RISCV_RVC)
	  && (rd == 0 || (ARCH_SIZE == 32 && rd == X_RA))
	  && VALID_CJTYPE_IMM (disp))
	return true;
      if (VALID_JTYPE_IMM (disp)
	  || VALID_ITYPE_IMM (riscv_jvt_nearest (symval, allowance)))
	benefit = 2;
    }
  else if (VALID_ITYPE_IMM (symval))
    /* A long same-input CALL may still use a four-byte JALR via x0
       once the target's absolute address is settled.  */
    benefit = 2;
  tbljal_htab = riscv_get_jvt_htab (link_info, rd);

  if (tbljal_htab == NULL)
    return true;

  if (!riscv_jvt_init_key (link_info, abfd, rel, &key, &name))
    return true;

  return riscv_update_jvt_entry (riscv_elf_hash_table (link_info)->jvt_htab,
				 tbljal_htab, &key, benefit, name);
}

static void
riscv_set_jvt_addr (struct bfd_link_info *info, unsigned int index,
		    bfd_vma addr)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  bfd_byte *loc;

  BFD_ASSERT (index < ZCMT_TOTAL_ENTRIES);
  BFD_ASSERT (htab->jvt_htab != NULL);

  addr &= ~(bfd_vma) 1;
  loc = htab->jvt_htab->jvt_addrs + index * RISCV_ELF_WORD_BYTES;
  bfd_put_NN (info->output_bfd, addr, loc);
}

typedef struct
{
  riscv_jvt_htab_t *htab;
  unsigned int start;
  unsigned int end;
} riscv_jvt_args;

static int
riscv_compare_jvt_key (const riscv_jvt_key_t *key1, const char *name1,
		       const riscv_jvt_key_t *key2, const char *name2)
{
  int cmp;

  cmp = strcmp (name1 == NULL ? "" : name1, name2 == NULL ? "" : name2);
  if (cmp != 0)
    return cmp;

  cmp = strcmp (bfd_get_filename (key1->input_bfd),
		bfd_get_filename (key2->input_bfd));
  if (cmp != 0)
    return cmp;

  if (key1->symndx != key2->symndx)
    return key1->symndx < key2->symndx ? -1 : 1;
  if (key1->addend != key2->addend)
    return key1->addend < key2->addend ? -1 : 1;
  if (key1->use_plt != key2->use_plt)
    return key1->use_plt ? 1 : -1;
  return 0;
}

static bool
riscv_jvt_entry_better (const riscv_jvt_htab_entry *entry,
			const riscv_jvt_slot_t *slot)
{
  if (slot->benefit == 0)
    return true;
  if (entry->benefit != slot->benefit)
    return entry->benefit > slot->benefit;
  if (entry->first_seen != slot->first_seen)
    return entry->first_seen < slot->first_seen;
  return riscv_compare_jvt_key (&entry->key, entry->name, &slot->key,
				slot->name) < 0;
}

static int
riscv_ranking_jvt (void **entry_ptr, void *arg_)
{
  const riscv_jvt_htab_entry *entry = *entry_ptr;
  riscv_jvt_args *arg = arg_;
  riscv_jvt_slot_t *slots = arg->htab->slots;
  unsigned int left;

  for (left = arg->start; left <= arg->end; left++)
    if (riscv_jvt_entry_better (entry, &slots[left]))
      break;

  if (left > arg->end)
    return true;

  for (unsigned int idx = arg->end; idx > left; idx--)
    slots[idx] = slots[idx - 1];

  slots[left].benefit = entry->benefit;
  slots[left].first_seen = entry->first_seen;
  slots[left].name = entry->name;
  slots[left].key = entry->key;

  return true;
}

static bool
riscv_record_jvt_index (htab_t htab, riscv_jvt_args *args,
			unsigned int count)
{
  riscv_jvt_htab_t *jvt_htab = args->htab;
  riscv_jvt_slot_t *slots = jvt_htab->slots;
  riscv_jvt_htab_entry *entry = NULL;
  unsigned int idx, end;

  end = args->start + count;
  for (idx = args->start; idx < end; idx++)
    {
      riscv_jvt_htab_entry search =
	{
	  .index = 0,
	  .key = slots[idx].key,
	  .benefit = 0,
	  .first_seen = 0,
	  .name = NULL,
	};

      entry = htab_find (htab, &search);

      BFD_ASSERT (entry != NULL);
      entry->index = idx + 1;
      jvt_htab->total_benefits += slots[idx].benefit;
    }

  if (entry != NULL && entry->index != 0)
    jvt_htab->end_idx = entry->index;

  return true;
}

/* Undo the empty placeholder's contribution to the output flags.  Its
   SEC_CODE flag was needed for orphan placement, but must not turn
   script data into code.  Its zero entry size must not suppress the
   merge flags of the remaining inputs.  Script-provided program
   header flags are independent of these.  */

static void
riscv_jvt_restore_output_flags (asection *out, asection *jvt)
{
  bool has_input = false, has_code = false;
  flagword merge = SEC_MERGE | SEC_STRINGS;
  unsigned int entsize = 0;

  for (asection *s = out->map_head.s; s != NULL; s = s->map_head.s)
    if (s->output_section == out && !(s->flags & SEC_EXCLUDE))
      {
	/* ld normally copies private ELF flags from the first input.  */
	if (!has_input && out->map_head.s == jvt
	    && bfd_get_flavour (s->owner) == bfd_target_elf_flavour)
	  elf_section_flags (out)
	    |= elf_section_flags (s) & (SHF_MASKOS | SHF_MASKPROC);
	if (!has_input)
	  entsize = s->entsize;
	else if (entsize != s->entsize)
	  merge = 0;
	merge &= s->flags;
	if ((s->flags & SEC_CODE) != 0)
	  has_code = true;
	has_input = true;
      }

  if (!has_code)
    out->flags &= ~SEC_CODE;
  if (has_input && (merge & SEC_MERGE) != 0)
    {
      out->flags |= merge;
      out->entsize = entsize;
    }
  if (!has_input)
    {
      /* The first mapped input also replaced the default ELF attributes
	 for this output name.  In a script-only section restore them as
	 in _bfd_elf_new_section_hook (e.g. SHF_EXECINSTR for .text).  */
      const struct elf_backend_data *bed = get_elf_backend_data (out->owner);
      const struct bfd_elf_special_section *special
	= bed->get_sec_type_attr (out->owner, out);

      if (special != NULL)
	elf_section_flags (out) |= special->attr;
    }
}

static bool
riscv_jvt_profiling (riscv_jvt_htab_t *jvt_htab, riscv_jvt_args *args)
{
  bfd_size_type jt_prefix[ZCMT_JT_NUM_ENTRIES + 1];
  bfd_size_type jalt_prefix[ZCMT_JALT_NUM_ENTRIES + 1];
  unsigned int jt_count = 0;
  unsigned int jalt_count = 0;
  unsigned int best_jt = 0;
  unsigned int best_jalt = 0;
  unsigned int best_entries = 0;
  bfd_size_type best_benefit = 0;
  bfd_size_type best_net = 0;

  memset (jvt_htab->slots, 0,
	  sizeof (riscv_jvt_slot_t) * ZCMT_TOTAL_ENTRIES);
  jvt_htab->total_benefits = 0;
  jvt_htab->end_idx = 0;

  args->start = ZCMT_JT_BEGIN;
  args->end = ZCMT_JT_END;
  htab_traverse (jvt_htab->jt_htab, riscv_ranking_jvt, args);

  args->start = ZCMT_JALT_BEGIN;
  args->end = ZCMT_JALT_END;
  htab_traverse (jvt_htab->jalt_htab, riscv_ranking_jvt, args);

  jt_prefix[0] = 0;
  while (jt_count < ZCMT_JT_NUM_ENTRIES
	 && jvt_htab->slots[ZCMT_JT_BEGIN + jt_count].benefit != 0)
    {
      jt_prefix[jt_count + 1]
	= jt_prefix[jt_count]
	  + jvt_htab->slots[ZCMT_JT_BEGIN + jt_count].benefit;
      jt_count++;
    }

  jalt_prefix[0] = 0;
  while (jalt_count < ZCMT_JALT_NUM_ENTRIES
	 && jvt_htab->slots[ZCMT_JALT_BEGIN + jalt_count].benefit != 0)
    {
      jalt_prefix[jalt_count + 1]
	= jalt_prefix[jalt_count]
	  + jvt_htab->slots[ZCMT_JALT_BEGIN + jalt_count].benefit;
      jalt_count++;
    }

  for (unsigned int jt = 0; jt <= jt_count; jt++)
    for (unsigned int jalt = 0; jalt <= jalt_count; jalt++)
      {
	unsigned int entries;
	bfd_size_type benefit;
	bfd_size_type table_cost, net;

	if (jt == 0 && jalt == 0)
	  entries = 0;
	else if (jalt == 0)
	  entries = jt;
	else
	  entries = ZCMT_JALT_BEGIN + jalt;

	benefit = jt_prefix[jt] + jalt_prefix[jalt];
	table_cost = (bfd_size_type) entries * RISCV_ELF_WORD_BYTES;
	net = benefit > table_cost ? benefit - table_cost : 0;

	if (net > best_net
	    || (net == best_net
		&& (entries < best_entries
		    || (entries == best_entries
			&& benefit > best_benefit))))
	  {
	    best_net = net;
	    best_jt = jt;
	    best_jalt = jalt;
	    best_entries = entries;
	    best_benefit = benefit;
	  }
      }

  if (best_net == 0)
    {
      if (jvt_htab->jvt_sec != NULL)
	{
	  asection *sec = jvt_htab->jvt_sec;
	  asection *out_sec = sec->output_section;

	  /* Discard our input, not an output section owned by the script.
	     The previous sizing pass (rawsize) also counts script bytes
	     and padding, which do not appear in the list of inputs.  */
	  sec->flags &= ~SEC_KEEP;
	  sec->flags |= SEC_EXCLUDE;
	  sec->output_section = bfd_abs_section_ptr;

	  if (out_sec != NULL && out_sec != bfd_abs_section_ptr
	      && strcmp (out_sec->name, TABLE_JUMP_SEC_NAME) == 0
	      && out_sec->map_head.s == sec && out_sec->map_tail.s == sec
	      && out_sec->rawsize == 0 && out_sec->size == 0)
	    {
	      out_sec->flags &= ~SEC_KEEP;
	      out_sec->flags |= SEC_EXCLUDE;
	      if (!bfd_section_removed_from_list (out_sec->owner, out_sec))
		{
		  bfd_section_list_remove (out_sec->owner, out_sec);
		  out_sec->owner->section_count--;
		}
	    }
	  else if (out_sec != NULL && !bfd_is_abs_section (out_sec))
	    riscv_jvt_restore_output_flags (out_sec, sec);

	  if (sec != out_sec
	      && !bfd_section_removed_from_list (sec->owner, sec))
	    {
	      bfd_section_list_remove (sec->owner, sec);
	      sec->owner->section_count--;
	    }
	}
      jvt_htab->end_idx = -1;
      return true;
    }

  args->start = ZCMT_JT_BEGIN;
  args->end = ZCMT_JT_END;
  riscv_record_jvt_index (jvt_htab->jt_htab, args, best_jt);

  args->start = ZCMT_JALT_BEGIN;
  args->end = ZCMT_JALT_END;
  riscv_record_jvt_index (jvt_htab->jalt_htab, args, best_jalt);

  jvt_htab->end_idx = best_entries;
  jvt_htab->total_benefits = best_benefit;

  return true;
}

/* Return true if TYPE is a delete relocation.  */

static bool
riscv_is_delete_reloc (unsigned int type)
{
  return type == R_RISCV_DELETE || type == R_RISCV_DELETE_AND_RELAX;
}

/* Delete the bytes for R_RISCV_DELETE and R_RISCV_DELETE_AND_RELAX relocs.  */

static bool
riscv_relax_resolve_delete_relocs (bfd *abfd,
				   asection *sec,
				   struct bfd_link_info *link_info,
				   Elf_Internal_Rela *relocs)
{
  bfd_vma delete_total = 0;
  unsigned int i;

  for (i = 0; i < sec->reloc_count; i++)
    {
      Elf_Internal_Rela *rel = relocs + i;
      unsigned int type = ELFNN_R_TYPE (rel->r_info);
      if (!riscv_is_delete_reloc (type))
	continue;

      /* Find the next delete reloc if possible.  */
      Elf_Internal_Rela *rel_next = NULL;
      unsigned int start = rel - relocs;
      for (i = start; i < sec->reloc_count; i++)
	{
	  /* Since we only replace existing relocs and don't add new relocs, the
	     relocs are in sequential order. We can skip the relocs prior to this
	     one, making this search linear time.  */
	  rel_next = relocs + i;
	  if (riscv_is_delete_reloc (ELFNN_R_TYPE (rel_next->r_info))
	      && rel_next->r_offset > rel->r_offset)
	    {
	      BFD_ASSERT (rel_next - rel > 0);
	      break;
	    }
	  else
	    rel_next = NULL;
	}

      bfd_vma toaddr = rel_next == NULL ? sec->size : rel_next->r_offset;
      if (!_riscv_relax_delete_bytes (abfd, sec, rel->r_offset, rel->r_addend,
				      link_info, NULL, delete_total, toaddr))
	return false;

      delete_total += rel->r_addend;

      if (type == R_RISCV_DELETE_AND_RELAX)
	{
	  /* Convert to R_RISCV_RELAX at the instruction offset.
	     The deletion started after the instruction, so subtract
	     the number of deleted bytes to get back to the instruction.  */
	  rel->r_info = ELFNN_R_INFO (0, R_RISCV_RELAX);
	  rel->r_offset -= rel->r_addend;
	  rel->r_addend = 0;
	}
      else
	rel->r_info = ELFNN_R_INFO (0, R_RISCV_NONE);

      /* Skip ahead to the next delete reloc.  */
      i = rel_next != NULL ? (unsigned int) (rel_next - relocs - 1)
			   : sec->reloc_count;
    }

  return true;
}

typedef bool (*relax_func_t) (bfd *, asection *, asection *,
			      struct bfd_link_info *,
			      struct elf_link_hash_entry *,
			      Elf_Internal_Rela *,
			      bfd_vma, bfd_vma, bfd_vma, bool *,
			      riscv_pcgp_relocs *,
			      bool undefined_weak);

/* Mark JAL/CALL/CALL_PLT to use table jump instructions.  */

static bool
_bfd_riscv_jvt_mark (bfd *abfd, asection *sec,
		     asection *sym_sec ATTRIBUTE_UNUSED,
		     struct bfd_link_info *link_info,
		     struct elf_link_hash_entry *h ATTRIBUTE_UNUSED,
		     Elf_Internal_Rela *rel,
		     bfd_vma symval ATTRIBUTE_UNUSED,
		     bfd_vma max_alignment ATTRIBUTE_UNUSED,
		     bfd_vma reserve_size ATTRIBUTE_UNUSED,
		     bool *again,
		     riscv_pcgp_relocs *pcgp_relocs,
		     bool undefined_weak ATTRIBUTE_UNUSED)
{
  bfd_byte *contents = elf_section_data (sec)->this_hdr.contents;
  int type = ELFNN_R_TYPE (rel->r_info);
  bfd_byte *jump_inst_location = NULL;
  bfd_vma target, jump_inst;
  unsigned int rd;
  htab_t tbljal_htab;
  riscv_jvt_key_t key;
  const char *name;
  riscv_jvt_htab_entry search;
  riscv_jvt_htab_entry *entry;
  size_t delete_count = 0;

  if (type == R_RISCV_JAL)
    {
      jump_inst_location = contents + rel->r_offset;
      delete_count = 2;
    }
  else if (type == R_RISCV_CALL || type == R_RISCV_CALL_PLT)
    {
      jump_inst_location = contents + rel->r_offset + 4;
      delete_count = 6;
    }
  else
    {
      /* Dispatch should only pass JAL/CALL/CALL_PLT here.  Keep malformed
	 or unexpected input from turning an internal invariant into a crash.  */
      BFD_ASSERT (false);
      return true;
    }

  jump_inst = bfd_getl32 (jump_inst_location);
  rd = (jump_inst >> OP_SH_RD) & OP_MASK_RD;
  tbljal_htab = riscv_get_jvt_htab (link_info, rd);

  /* Check if it uses a valid link register.  */
  if (tbljal_htab == NULL)
    return true;

  if (!riscv_jvt_init_key (link_info, abfd, rel, &key, &name))
    return true;

  search.index = 0;
  search.key = key;
  search.benefit = 0;
  search.first_seen = 0;
  search.name = NULL;
  entry = htab_find (tbljal_htab, &search);

  /* entry->index == 0 when the entry is not used as a table jump entry.  */
  if (entry != NULL && entry->index > 0)
    {
      target = MATCH_CM_JT | ENCODE_ZCMT_INDEX (entry->index - 1);
      bfd_putl16 (target, contents + rel->r_offset);
      rel->r_info
	= ELFNN_R_INFO (ELFNN_R_SYM (rel->r_info), R_RISCV_TABLE_JUMP);
      *again = true;
      return riscv_relax_delete_bytes (abfd, sec, rel->r_offset + 2,
				       delete_count, link_info, pcgp_relocs,
				       rel + 1, false);
    }

  return true;
}

/* Set on an output section that the linker script places right after the
   output section before it, so that it moves when that one shrinks.  */
#define riscv_os_follows_prev(sec) ((sec)->sec_flg1)

/* Called by the linker before relaxing, for each output section SEC that
   follows the output section before it in the linker script.  */

void
bfd_elfNN_riscv_set_os_follows_prev (asection *sec)
{
  riscv_os_follows_prev (sec) = 1;
}

/* Return true if output section TO follows FROM with only alignment
   padding between them, so that TO moves when FROM shrinks.  Each output
   section after FROM must follow the one before it in the linker script,
   or two sections placed independently may happen to be adjacent.  Use
   the sizes from the last sizing pass, which match the current VMAs of
   the sections not yet sized in this pass.  */

static bool
riscv_relax_os_follows (asection *from, asection *to)
{
  bfd_vma end = from->vma + from->rawsize;
  asection *o;

  for (o = from->next; o != NULL; o = o->next)
    {
      if ((o->flags & SEC_ALLOC) == 0)
	continue;
      if (!riscv_os_follows_prev (o)
	  || o->vma != align_power (end, o->alignment_power))
	return false;
      if (o == to)
	return true;
      end = o->vma + o->rawsize;
    }
  return false;
}

/* Return how much the distance from PC in SEC to SYMVAL in SYM_SEC can
   still grow as later relaxations delete bytes.  This is zero within one
   output section, or when the later output section follows the earlier
   one.  Otherwise the later one may sit at a fixed address, so bytes
   deleted before PC in its output section move PC away from a later
   target, and bytes deleted before the symbol in its output section move
   the target away from an earlier PC.  SYMVAL includes ADDEND, which
   relaxation does not adjust, so only the symbol moves.  */

static bfd_vma
riscv_relax_xsec_growth (asection *sec, bfd_vma pc,
			 asection *sym_sec, bfd_vma symval, bfd_vma addend)
{
  asection *os = sec->output_section;
  asection *sym_os = sym_sec->output_section;
  bfd_vma sym = symval - addend;

  if (sym_os == os)
    return 0;
  if (symval >= pc)
    return riscv_relax_os_follows (os, sym_os) ? 0 : pc - os->vma;
  if (bfd_is_abs_section (sym_os) || bfd_is_und_section (sym_os)
      || riscv_relax_os_follows (sym_os, os))
    return 0;
  return sym > sym_os->vma ? sym - sym_os->vma : 0;
}

/* Relax AUIPC + JALR into JAL.  */

static bool
_bfd_riscv_relax_call (bfd *abfd, asection *sec, asection *sym_sec,
		       struct bfd_link_info *link_info,
		       struct elf_link_hash_entry *_h ATTRIBUTE_UNUSED,
		       Elf_Internal_Rela *rel,
		       bfd_vma symval,
		       bfd_vma max_alignment,
		       bfd_vma reserve_size ATTRIBUTE_UNUSED,
		       bool *again,
		       riscv_pcgp_relocs *pcgp_relocs,
		       bool undefined_weak ATTRIBUTE_UNUSED)
{
  bfd_byte *contents = elf_section_data (sec)->this_hdr.contents;
  bfd_vma foff = symval - (sec_addr (sec) + rel->r_offset);
  bool near_zero = ((symval + RISCV_IMM_REACH / 2) < RISCV_IMM_REACH
		    && !riscv_jvt_layout_pending (link_info));
  bfd_vma auipc, jalr;
  int rd, r_type, len = 4, rvc = elf_elfheader (abfd)->e_flags & EF_RISCV_RVC;

  /* If the call crosses section boundaries, an alignment directive could
     cause the PC-relative offset to later increase, so we need to add in the
     max alignment of any section inclusive from the call to the target.
     Otherwise, we only need to use the alignment of the current section.
     Deleted bytes can also move the call away from a target in another
     output section (PR 35029).  */
  if (VALID_JTYPE_IMM (foff))
    {
      if (sym_sec->output_section == sec->output_section
	  && sym_sec->output_section != bfd_abs_section_ptr)
	max_alignment = (bfd_vma) 1 << sym_sec->output_section->alignment_power;
      else
	max_alignment += riscv_relax_xsec_growth (sec, symval - foff,
						  sym_sec, symval,
						  rel->r_addend);
      foff += ((bfd_signed_vma) foff < 0 ? -max_alignment : max_alignment);
    }

  /* See if this function call can be shortened.  */
  if (!VALID_JTYPE_IMM (foff) && !(!bfd_link_pic (link_info) && near_zero))
    return true;

  /* Shorten the function call.  */
  BFD_ASSERT (rel->r_offset + 8 <= sec->size);

  auipc = bfd_getl32 (contents + rel->r_offset);
  jalr = bfd_getl32 (contents + rel->r_offset + 4);
  rd = (jalr >> OP_SH_RD) & OP_MASK_RD;
  rvc = rvc && VALID_CJTYPE_IMM (foff);

  /* C.J exists on RV32 and RV64, but C.JAL is RV32-only.  */
  rvc = rvc && (rd == 0 || (rd == X_RA && ARCH_SIZE == 32));

  if (rvc)
    {
      /* Relax to C.J[AL] rd, addr.  */
      r_type = R_RISCV_RVC_JUMP;
      auipc = rd == 0 ? MATCH_C_J : MATCH_C_JAL;
      len = 2;
    }
  else if (VALID_JTYPE_IMM (foff))
    {
      /* Relax to JAL rd, addr.  */
      r_type = R_RISCV_JAL;
      auipc = MATCH_JAL | (rd << OP_SH_RD);
    }
  else
    {
      /* Near zero, relax to JALR rd, x0, addr.  */
      r_type = R_RISCV_LO12_I;
      auipc = MATCH_JALR | (rd << OP_SH_RD);
    }

  /* Replace the R_RISCV_CALL reloc.  */
  rel->r_info = ELFNN_R_INFO (ELFNN_R_SYM (rel->r_info), r_type);
  /* Replace the AUIPC.  */
  riscv_put_insn (8 * len, auipc, contents + rel->r_offset);

  /* Delete unnecessary JALR and reuse the R_RISCV_RELAX reloc.
     For JAL, use R_RISCV_DELETE_AND_RELAX to preserve the ability to
     further relax to C.J/C.JAL in a second pass.  */
  *again = true;
  return riscv_relax_delete_bytes (abfd, sec, rel->r_offset + len, 8 - len,
				   link_info, pcgp_relocs, rel + 1,
				   r_type == R_RISCV_JAL);
}

/* Relax JAL to C.J or C.JAL.  */

static bool
_bfd_riscv_relax_jal (bfd *abfd, asection *sec, asection *sym_sec,
		      struct bfd_link_info *link_info,
		      struct elf_link_hash_entry *h ATTRIBUTE_UNUSED,
		      Elf_Internal_Rela *rel,
		      bfd_vma symval,
		      bfd_vma max_alignment,
		      bfd_vma reserve_size ATTRIBUTE_UNUSED,
		      bool *again,
		      riscv_pcgp_relocs *pcgp_relocs,
		      bool undefined_weak ATTRIBUTE_UNUSED)
{
  bfd_byte *contents = elf_section_data (sec)->this_hdr.contents;
  bfd_vma foff = symval - (sec_addr (sec) + rel->r_offset);
  bool rvc = elf_elfheader (abfd)->e_flags & EF_RISCV_RVC;

  /* Can't relax to compressed instruction without RVC.  */
  if (!rvc)
    return true;

  bfd_vma jal = bfd_getl32 (contents + rel->r_offset);
  int rd = (jal >> OP_SH_RD) & OP_MASK_RD;

  /* C.J exists on RV32 and RV64, but C.JAL is RV32-only.  */
  if (!(rd == 0 || (rd == X_RA && ARCH_SIZE == 32)))
    return true;

  /* If the jump crosses section boundaries, an alignment directive could
     cause the PC-relative offset to later increase, so we need to add in the
     max alignment of any section inclusive from the jump to the target.
     Otherwise, we only need to use the alignment of the current section.
     Deleted bytes can also move the jump away from a target in another
     output section (PR 35029).  */
  if (VALID_CJTYPE_IMM (foff))
    {
      if (sym_sec->output_section == sec->output_section
	  && sym_sec->output_section != bfd_abs_section_ptr)
	max_alignment = (bfd_vma) 1 << sym_sec->output_section->alignment_power;
      else
	max_alignment += riscv_relax_xsec_growth (sec, symval - foff,
						  sym_sec, symval,
						  rel->r_addend);
      foff += ((bfd_signed_vma) foff < 0 ? -max_alignment : max_alignment);
    }

  /* See if this jump can be shortened.  */
  if (!VALID_CJTYPE_IMM (foff))
    return true;

  /* Shorten the jump.  */
  BFD_ASSERT (rel->r_offset + 4 <= sec->size);

  /* Relax to C.J[AL] rd, addr.  */
  int r_type = R_RISCV_RVC_JUMP;
  bfd_vma insn = (rd == 0) ? MATCH_C_J : MATCH_C_JAL;

  /* Replace the R_RISCV_JAL reloc.  */
  rel->r_info = ELFNN_R_INFO (ELFNN_R_SYM (rel->r_info), r_type);
  /* Replace the JAL with C.J or C.JAL.  */
  riscv_put_insn (8 * 2, insn, contents + rel->r_offset);

  /* Delete 2 bytes and reuse the R_RISCV_RELAX reloc.  */
  *again = true;
  return riscv_relax_delete_bytes (abfd, sec, rel->r_offset + 2, 2,
				   link_info, pcgp_relocs, rel + 1, false);
}

/* Traverse all output sections and return the max alignment.

   If gp is zero, then all the output section alignments are
   possible candidates;  Otherwise, only the output sections
   which are in the [gp-2K, gp+2K) range need to be considered.  */

static bfd_vma
_bfd_riscv_get_max_alignment (asection *sec, bfd_vma gp)
{
  unsigned int max_alignment_power = 0;
  asection *o;

  for (o = sec->output_section->owner->sections; o != NULL; o = o->next)
    {
      bool valid = true;
      if (gp
	  && !(VALID_ITYPE_IMM (sec_addr (o) - gp)
	       || VALID_ITYPE_IMM (sec_addr (o) + o->size - gp)))
	valid = false;

      if (valid && o->alignment_power > max_alignment_power)
	max_alignment_power = o->alignment_power;
    }

  return (bfd_vma) 1 << max_alignment_power;
}

/* Relax non-PIC global variable references to GP-relative references.  */

static bool
_bfd_riscv_relax_lui (bfd *abfd,
		      asection *sec,
		      asection *sym_sec,
		      struct bfd_link_info *link_info,
		      struct elf_link_hash_entry *_h ATTRIBUTE_UNUSED,
		      Elf_Internal_Rela *rel,
		      bfd_vma symval,
		      bfd_vma max_alignment,
		      bfd_vma reserve_size,
		      bool *again,
		      riscv_pcgp_relocs *pcgp_relocs,
		      bool undefined_weak)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (link_info);
  bfd_byte *contents = elf_section_data (sec)->this_hdr.contents;
  /* Can relax to x0 even when gp relaxation is disabled.  */
  bfd_vma gp = htab->params->relax_gp
	       ? riscv_global_pointer_value (link_info)
	       : 0;
  bfd_vma data_segment_alignment = link_info->relro
				   ? ELF_MAXPAGESIZE + ELF_COMMONPAGESIZE
				   : ELF_MAXPAGESIZE;
  int use_rvc = elf_elfheader (abfd)->e_flags & EF_RISCV_RVC;

  BFD_ASSERT (rel->r_offset + 4 <= sec->size);

  if (!undefined_weak && gp)
    {
      /* If gp and the symbol are in the same output section, which is not the
	 abs section, then consider only that output section's alignment.  */
      struct bfd_link_hash_entry *h =
	bfd_link_hash_lookup (link_info->hash, RISCV_GP_SYMBOL, false, false,
			      true);
      if (h->u.def.section->output_section == sym_sec->output_section
	  && sym_sec->output_section != bfd_abs_section_ptr)
	max_alignment = (bfd_vma) 1 << sym_sec->output_section->alignment_power;
      else
	{
	  /* Consider output section alignments which are in [gp-2K, gp+2K). */
	  max_alignment = htab->max_alignment_for_gp;
	  if (max_alignment == (bfd_vma) -1)
	    {
	      max_alignment = _bfd_riscv_get_max_alignment (sec, gp);
	      htab->max_alignment_for_gp = max_alignment;
	    }
	}

      /* PR27566, for default linker script, if a symbol's value outsides the
	 bounds of the defined section, then it may cross the data segment
	 alignment, so we should reserve more size about MAXPAGESIZE and
	 COMMONPAGESIZE, since the data segment alignment might move the
	 section forward.  */
      if (symval < sec_addr (sym_sec)
	  || symval > (sec_addr (sym_sec) + sym_sec->size))
	max_alignment = data_segment_alignment > max_alignment
			? data_segment_alignment : max_alignment;
    }

  /* Is the reference in range of x0 or gp?
     Valid gp range conservatively because of alignment issue.

     Should we also consider the alignment issue for x0 base?  */
  if (undefined_weak
      || VALID_ITYPE_IMM (symval)
      || (symval >= gp
	  && VALID_ITYPE_IMM (symval - gp + max_alignment + reserve_size))
      || (symval < gp
	  && VALID_ITYPE_IMM (symval - gp - max_alignment - reserve_size)))
    {
      unsigned sym = ELFNN_R_SYM (rel->r_info);
      switch (ELFNN_R_TYPE (rel->r_info))
	{
	case R_RISCV_LO12_I:
	  rel->r_info = ELFNN_R_INFO (sym, R_RISCV_GPREL_I);
	  return true;

	case R_RISCV_LO12_S:
	  rel->r_info = ELFNN_R_INFO (sym, R_RISCV_GPREL_S);
	  return true;

	case R_RISCV_HI20:
	  /* Delete unnecessary LUI and reuse the reloc.  */
	  *again = true;
	  return riscv_relax_delete_bytes (abfd, sec, rel->r_offset, 4,
					   link_info, pcgp_relocs, rel, false);

	default:
	  abort ();
	}
    }

  /* Can we relax LUI to C.LUI?  Alignment might move the section forward;
     account for this assuming page alignment at worst. In the presence of 
     RELRO segment the linker aligns it by one page size, therefore sections
     after the segment can be moved more than one page. */

  if (use_rvc
      && ELFNN_R_TYPE (rel->r_info) == R_RISCV_HI20
      && VALID_CITYPE_LUI_IMM (RISCV_CONST_HIGH_PART (symval))
      && VALID_CITYPE_LUI_IMM (RISCV_CONST_HIGH_PART (symval)
			       + data_segment_alignment))
    {
      /* Replace LUI with C.LUI if legal (i.e., rd != x0 and rd != x2/sp).  */
      bfd_vma lui = bfd_getl32 (contents + rel->r_offset);
      unsigned rd = ((unsigned)lui >> OP_SH_RD) & OP_MASK_RD;
      if (rd == 0 || rd == X_SP)
	return true;

      lui = (lui & (OP_MASK_RD << OP_SH_RD)) | MATCH_C_LUI;
      bfd_putl32 (lui, contents + rel->r_offset);

      /* Replace the R_RISCV_HI20 reloc.  */
      rel->r_info = ELFNN_R_INFO (ELFNN_R_SYM (rel->r_info), R_RISCV_RVC_LUI);

      /* Delete extra bytes and reuse the R_RISCV_RELAX reloc.  */
      *again = true;
      return riscv_relax_delete_bytes (abfd, sec, rel->r_offset + 2, 2,
				       link_info, pcgp_relocs, rel + 1, false);
    }

  return true;
}

/* Relax non-PIC TLS references to TP-relative references.  */

static bool
_bfd_riscv_relax_tls_le (bfd *abfd,
			 asection *sec,
			 asection *sym_sec ATTRIBUTE_UNUSED,
			 struct bfd_link_info *link_info,
			 struct elf_link_hash_entry *_h ATTRIBUTE_UNUSED,
			 Elf_Internal_Rela *rel,
			 bfd_vma symval,
			 bfd_vma max_alignment ATTRIBUTE_UNUSED,
			 bfd_vma reserve_size ATTRIBUTE_UNUSED,
			 bool *again,
			 riscv_pcgp_relocs *pcgp_relocs,
			 bool undefined_weak ATTRIBUTE_UNUSED)
{
  /* See if this symbol is in range of tp.  */
  if (RISCV_CONST_HIGH_PART (tpoff (link_info, symval)) != 0)
    return true;

  BFD_ASSERT (rel->r_offset + 4 <= sec->size);
  switch (ELFNN_R_TYPE (rel->r_info))
    {
    case R_RISCV_TPREL_LO12_I:
      rel->r_info = ELFNN_R_INFO (ELFNN_R_SYM (rel->r_info), R_RISCV_TPREL_I);
      return true;

    case R_RISCV_TPREL_LO12_S:
      rel->r_info = ELFNN_R_INFO (ELFNN_R_SYM (rel->r_info), R_RISCV_TPREL_S);
      return true;

    case R_RISCV_TPREL_HI20:
    case R_RISCV_TPREL_ADD:
      /* Delete unnecessary instruction and reuse the reloc.  */
      *again = true;
      return riscv_relax_delete_bytes (abfd, sec, rel->r_offset, 4, link_info,
				       pcgp_relocs, rel, false);

    default:
      abort ();
    }
}

/* Relax TLSDESC (global-dynamic) references to TLS IE or LE references. */

static bool
_bfd_riscv_relax_tlsdesc (bfd *abfd,
			  asection *sec,
			  asection *sym_sec,
			  struct bfd_link_info *link_info,
			  struct elf_link_hash_entry *h,
			  Elf_Internal_Rela *rel,
			  bfd_vma symval,
			  bfd_vma max_alignment ATTRIBUTE_UNUSED,
			  bfd_vma reserve_size ATTRIBUTE_UNUSED,
			  bool *again,
			  riscv_pcgp_relocs *pcgp_relocs,
			  bool undefined_weak)
{
  BFD_ASSERT (rel->r_offset + 4 <= sec->size);
  BFD_ASSERT (bfd_link_executable (link_info));
  riscv_pcgp_hi_reloc *hi = NULL;
  bool local_exec;
  unsigned sym;

  /* Chain the _LO relocs to their corresponding _HI reloc to compute the
     actual target address.  */
  switch (ELFNN_R_TYPE (rel->r_info)) {
    case R_RISCV_TLSDESC_HI20: {
      /* If the corresponding lo relocation has already been seen then it's not
	 safe to relax this relocation.  */
      if (riscv_find_pcgp_lo_reloc (pcgp_relocs, rel->r_offset))
	return true;
      riscv_record_pcgp_hi_reloc (pcgp_relocs,
				  rel->r_offset,
				  rel->r_addend,
				  symval,
				  ELFNN_R_SYM (rel->r_info),
				  sym_sec,
				  h,
				  undefined_weak);
      sym = ELFNN_R_SYM (rel->r_info);
      break;
    }

    case R_RISCV_TLSDESC_LOAD_LO12:
    case R_RISCV_TLSDESC_ADD_LO12:
    case R_RISCV_TLSDESC_CALL: {
      bfd_vma hi_sec_off = symval - sec_addr (sym_sec);
      hi = riscv_find_pcgp_hi_reloc (pcgp_relocs, hi_sec_off);
      if (hi == NULL) {
	riscv_record_pcgp_lo_reloc (pcgp_relocs, hi_sec_off);
	return true;
      }
      sym = hi->hi_sym;
      symval = hi->hi_addr;
      sym_sec = hi->sym_sec;
      h = hi->h;
      break;
    }
    default:
      abort ();
  }

  local_exec = SYMBOL_REFERENCES_LOCAL (link_info, h);

  switch (ELFNN_R_TYPE (rel->r_info)) {
    case R_RISCV_TLSDESC_HI20:
      *again = true;
      if (! riscv_relax_delete_bytes (abfd, sec, rel->r_offset, 4, link_info,
				      pcgp_relocs, rel, false))
	return false;
      break;
    case R_RISCV_TLSDESC_LOAD_LO12:
      if (! riscv_relax_delete_bytes (abfd, sec, rel->r_offset, 4, link_info,
				      pcgp_relocs, rel, false))
	return false;
      break;
    case R_RISCV_TLSDESC_ADD_LO12:
      if (local_exec)
	{
	  rel->r_info = ELFNN_R_INFO (sym, R_RISCV_TLSDESC_LE_HI);
	  rel->r_addend += hi->hi_addend;
	}
      else
	rel->r_info = ELFNN_R_INFO (sym, R_RISCV_TLSDESC_IE_HI);
      break;
    case R_RISCV_TLSDESC_CALL:
      if (local_exec)
	{
	  rel->r_info = ELFNN_R_INFO (sym, R_RISCV_TLSDESC_LE_LO);
	  rel->r_addend += hi->hi_addend;
	}
      else
	/* Keep the label symbol.  The auipc and load at the label are
	   deleted, so it now points to the IE auipc, and this reloc pairs
	   with it like a %pcrel_lo.  */
	rel->r_info = ELFNN_R_INFO (ELFNN_R_SYM (rel->r_info),
				    R_RISCV_TLSDESC_IE_LO);
      break;
    default:
      abort ();
  }

  return true;
}


/* Implement R_RISCV_ALIGN by deleting excess alignment NOPs.
   Once we've handled an R_RISCV_ALIGN, we can't relax anything else.  */

static bool
_bfd_riscv_relax_align (bfd *abfd, asection *sec,
			asection *sym_sec,
			struct bfd_link_info *link_info,
			struct elf_link_hash_entry *_h ATTRIBUTE_UNUSED,
			Elf_Internal_Rela *rel,
			bfd_vma symval,
			bfd_vma max_alignment ATTRIBUTE_UNUSED,
			bfd_vma reserve_size ATTRIBUTE_UNUSED,
			bool *again ATTRIBUTE_UNUSED,
			riscv_pcgp_relocs *pcgp_relocs ATTRIBUTE_UNUSED,
			bool undefined_weak ATTRIBUTE_UNUSED)
{
  bfd_byte *contents = elf_section_data (sec)->this_hdr.contents;
  bfd_vma alignment = 1, pos;
  while (alignment <= rel->r_addend)
    alignment *= 2;

  symval -= rel->r_addend;
  bfd_vma aligned_addr = ((symval - 1) & ~(alignment - 1)) + alignment;
  bfd_vma nop_bytes = aligned_addr - symval;

  /* Once we've handled an R_RISCV_ALIGN, we can't relax anything else.  */
  sec->sec_flg0 = true;

  /* Make sure there are enough NOPs to actually achieve the alignment.  */
  if (rel->r_addend < nop_bytes)
    {
      _bfd_error_handler
	(_("%pB(%pA+%#" PRIx64 "): %" PRId64 " bytes required for alignment "
	   "to %" PRId64 "-byte boundary, but only %" PRId64 " present"),
	 abfd, sym_sec, (uint64_t) rel->r_offset,
	 (int64_t) nop_bytes, (int64_t) alignment, (int64_t) rel->r_addend);
      bfd_set_error (bfd_error_bad_value);
      return false;
    }

  /* Delete the reloc.  */
  rel->r_info = ELFNN_R_INFO (0, R_RISCV_NONE);

  /* If the number of NOPs is already correct, there's nothing to do.  */
  if (nop_bytes == rel->r_addend)
    return true;

  /* Write as many RISC-V NOPs as we need.  */
  for (pos = 0; pos < (nop_bytes & -4); pos += 4)
    bfd_putl32 (RISCV_NOP, contents + rel->r_offset + pos);

  /* Write a final RVC NOP if need be.  */
  if (nop_bytes % 4 != 0)
    bfd_putl16 (RVC_NOP, contents + rel->r_offset + pos);

  /* Delete excess bytes.  */
  return riscv_relax_delete_bytes (abfd, sec, rel->r_offset + nop_bytes,
				   rel->r_addend - nop_bytes, link_info,
				   NULL, NULL, false);
}

/* Return true if the symbol has an absolute address that cannot change
   during relaxation.  Note that this does not include values defined by
   scripts, such as ABSOLUTE(.), because those may still change with the
   layout.  */

static bool
riscv_symbol_address_fixed_p (asection *sym_sec,
			      const struct bfd_link_hash_entry *h)
{
  return bfd_is_abs_section (sym_sec) && (h == NULL || !h->ldscript_def);
}

/* Check whether the target is in range of x0 or gp.  */

static bool
riscv_relax_pc_in_range (asection *sec, asection *sym_sec,
			 struct bfd_link_info *link_info,
			 const struct bfd_link_hash_entry *h, bfd_vma symval,
			 bfd_vma max_alignment, bfd_vma reserve_size,
			 bool undefined_weak)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (link_info);
  bfd_vma gp = htab->params->relax_gp
	       ? riscv_global_pointer_value (link_info)
	       : 0;

  /* Can relax to x0 even when gp relaxation is disabled or gp relaxation
     is enabled while the global pointer is 0.  */
  if (gp == 0)
    return VALID_ITYPE_IMM (symval);

  /* An undefined weak reference has no object size to reserve.  */
  if (undefined_weak)
    reserve_size = 0;

  bfd_vma data_segment_alignment = link_info->relro
				   ? ELF_MAXPAGESIZE + ELF_COMMONPAGESIZE
				   : ELF_MAXPAGESIZE;

  struct bfd_link_hash_entry *gp_h
    = bfd_link_hash_lookup (link_info->hash, RISCV_GP_SYMBOL, false,
			   false, true);

  bool target_is_fixed
    = undefined_weak || riscv_symbol_address_fixed_p (sym_sec, h);
  bool gp_is_fixed
    = riscv_symbol_address_fixed_p (gp_h->u.def.section, gp_h);

  /* No alignment margin is needed when both addresses are fixed.  */
  if (target_is_fixed && gp_is_fixed)
    max_alignment = 0;
  else
    {
      /* If gp and the symbol are in the same output section, which is not the
	 abs section, then consider only that output section's alignment.  */
      if (gp_h->u.def.section->output_section == sym_sec->output_section
	  && sym_sec->output_section != bfd_abs_section_ptr)
	max_alignment = (bfd_vma) 1 << sym_sec->output_section->alignment_power;
      else
	{
	  /* Consider output section alignments which are in [gp-2K, gp+2K). */
	  max_alignment = htab->max_alignment_for_gp;
	  if (max_alignment == (bfd_vma) -1)
	    {
	      max_alignment = _bfd_riscv_get_max_alignment (sec, gp);
	      htab->max_alignment_for_gp = max_alignment;
	    }
	}

      /* PR27566, for default linker script, if a symbol's value outsides the
	 bounds of the defined section, then it may cross the data segment
	 alignment, so we should reserve more size about MAXPAGESIZE and
	 COMMONPAGESIZE, since the data segment alignment might move the
	 section forward.  */
      if (symval < sec_addr (sym_sec)
	  || symval > (sec_addr (sym_sec) + sym_sec->size))
	max_alignment = data_segment_alignment > max_alignment
			? data_segment_alignment : max_alignment;
    }

  /* Is the reference in range of x0 or gp?
     Valid gp range conservatively because of alignment issue.

     Should we also consider the alignment issue for x0 base?  */

  /* We shall not accept an undefined weak reference unconditionally
     here because it may have a non-zero addend.
     Check the actual GP displacement before applying the margin, and use
     its sign to choose the margin direction.  */
  bfd_signed_vma gp_offset = symval - gp;
  if (VALID_ITYPE_IMM (symval)
      || (VALID_ITYPE_IMM (gp_offset)
	  && (gp_offset >= 0
	      ? VALID_ITYPE_IMM (gp_offset + max_alignment + reserve_size)
	      : VALID_ITYPE_IMM (gp_offset - max_alignment - reserve_size))))
    return true;

  return false;
}

/* Relax PC-relative references to GP-relative references.  */

static bool
_bfd_riscv_relax_pc (bfd *abfd ATTRIBUTE_UNUSED,
		     asection *sec,
		     asection *sym_sec,
		     struct bfd_link_info *link_info,
		     struct elf_link_hash_entry *_h,
		     Elf_Internal_Rela *rel,
		     bfd_vma symval,
		     bfd_vma max_alignment,
		     bfd_vma reserve_size,
		     bool *again,
		     riscv_pcgp_relocs *pcgp_relocs,
		     bool undefined_weak)
{
  BFD_ASSERT (rel->r_offset + 4 <= sec->size);

  /* Chain the _LO relocs to their cooresponding _HI reloc to compute the
     actual target address.  */
  riscv_pcgp_hi_reloc hi_reloc;
  memset (&hi_reloc, 0, sizeof (hi_reloc));
  switch (ELFNN_R_TYPE (rel->r_info))
    {
    case R_RISCV_PCREL_LO12_I:
    case R_RISCV_PCREL_LO12_S:
      {
	/* If the %lo has an addend, it isn't for the label pointing at the
	   hi part instruction, but rather for the symbol pointed at by the
	   hi part instruction.  So we must subtract it here for the lookup.
	   It is still used below in the final symbol address.  */
	bfd_vma hi_sec_off = symval - sec_addr (sym_sec) - rel->r_addend;
	riscv_pcgp_hi_reloc *hi = riscv_find_pcgp_hi_reloc (pcgp_relocs,
							    hi_sec_off);
	if (hi == NULL)
	  {
	    riscv_record_pcgp_lo_reloc (pcgp_relocs, hi_sec_off);
	    return true;
	  }

	hi_reloc = *hi;
	symval = hi_reloc.hi_addr;
	sym_sec = hi_reloc.sym_sec;
	_h = hi_reloc.h;

	/* HI already checked the target size, do not count twice here.  */
	reserve_size = 0;

	/* We can not know whether the undefined weak symbol is referenced
	   according to the information of R_RISCV_PCREL_LO12_I/S.  Therefore,
	   we have to record the 'undefined_weak' flag when handling the
	   corresponding R_RISCV_HI20 reloc in riscv_record_pcgp_hi_reloc.  */
	undefined_weak = hi_reloc.undefined_weak;
      }
      break;

    case R_RISCV_PCREL_HI20:
      /* Mergeable symbols and code might later move out of range.  */
      if (! undefined_weak
	  && sym_sec->flags & (SEC_MERGE | SEC_CODE))
	return true;

      /* If the cooresponding lo relocation has already been seen then it's not
         safe to relax this relocation.  */
      if (riscv_find_pcgp_lo_reloc (pcgp_relocs, rel->r_offset))
	return true;

      break;

    default:
      abort ();
    }

  if (riscv_relax_pc_in_range (sec, sym_sec, link_info,
			       _h ? &_h->root : NULL, symval,
			       max_alignment, reserve_size, undefined_weak))
    {
      unsigned sym = hi_reloc.hi_sym;
      switch (ELFNN_R_TYPE (rel->r_info))
	{
	case R_RISCV_PCREL_LO12_I:
	  rel->r_info = ELFNN_R_INFO (sym, R_RISCV_GPREL_I);
	  rel->r_addend += hi_reloc.hi_addend;
	  return true;

	case R_RISCV_PCREL_LO12_S:
	  rel->r_info = ELFNN_R_INFO (sym, R_RISCV_GPREL_S);
	  rel->r_addend += hi_reloc.hi_addend;
	  return true;

	case R_RISCV_PCREL_HI20:
	  riscv_record_pcgp_hi_reloc (pcgp_relocs,
				      rel->r_offset,
				      rel->r_addend,
				      symval,
				      ELFNN_R_SYM(rel->r_info),
				      sym_sec,
				      _h,
				      undefined_weak);
	  /* Delete unnecessary AUIPC and reuse the reloc.  */
	  *again = true;
	  return riscv_relax_delete_bytes (abfd, sec, rel->r_offset, 4,
					   link_info, pcgp_relocs, rel,
					   false);

	default:
	  abort ();
	}
    }

  return true;
}

/* Called by after_allocation to set the information of data segment
   before relaxing.  */

void
bfd_elfNN_riscv_set_data_segment_info (struct bfd_link_info *info,
                                       int *data_segment_phase)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  htab->data_segment_phase = data_segment_phase;
}

/* A relax pass.  riscv_init_relax_passes picks the passes for a link and
   their order; info->relax_pass indexes that list.  */

typedef struct riscv_relax_pass
{
  const char *name;

  /* Whether the pass still runs when target specific optimizations are
     disabled.  */
  bool required;

  /* Decide how to relax RELOCS[*I].  Set *FUNC to the relax function, or
     leave it NULL to skip the reloc.  May step *I over a paired
     R_RISCV_RELAX.  Return false on error.  A NULL SELECT skips the
     relocation scan; the layout pass only recomputes addresses, while
     the JVT planning pass operates on previously recorded groups.  */
  bool (*select) (bfd *, asection *, struct bfd_link_info *,
		  Elf_Internal_Rela *, unsigned int *, relax_func_t *);

  /* If non-NULL, called after all relocs of a section are scanned.  */
  void (*finish_section) (riscv_pcgp_relocs *);

  /* If non-NULL, called once the pass is done with all sections.  */
  void (*finish) (void);
} riscv_relax_pass;

/* If RELOCS[*I] is paired with R_RISCV_RELAX, step *I over the
   R_RISCV_RELAX and return true.  */

static bool
riscv_relax_skip_paired_relax (asection *sec, Elf_Internal_Rela *relocs,
			       unsigned int *i)
{
  Elf_Internal_Rela *rel = relocs + *i;

  if (*i == sec->reloc_count - 1
      || ELFNN_R_TYPE ((rel + 1)->r_info) != R_RISCV_RELAX
      || rel->r_offset != (rel + 1)->r_offset)
    return false;

  ++*i;
  return true;
}

/* Shorten code sequences for LUI/CALL/TPREL/PCREL relocs and delete the
   obsolete bytes.  */

static bool
riscv_relax_select_shorten (bfd *abfd ATTRIBUTE_UNUSED, asection *sec,
			    struct bfd_link_info *info,
			    Elf_Internal_Rela *relocs, unsigned int *i,
			    relax_func_t *func)
{
  int type = ELFNN_R_TYPE (relocs[*i].r_info);
  relax_func_t f;

  if (type == R_RISCV_CALL
      || type == R_RISCV_CALL_PLT)
    f = _bfd_riscv_relax_call;
  else if (type == R_RISCV_HI20
	   || type == R_RISCV_LO12_I
	   || type == R_RISCV_LO12_S)
    f = _bfd_riscv_relax_lui;
  else if (type == R_RISCV_TPREL_HI20
	   || type == R_RISCV_TPREL_ADD
	   || type == R_RISCV_TPREL_LO12_I
	   || type == R_RISCV_TPREL_LO12_S)
    f = _bfd_riscv_relax_tls_le;
  else if (bfd_link_executable (info)
	   && (type == R_RISCV_TLSDESC_HI20
	       || type == R_RISCV_TLSDESC_LOAD_LO12
	       || type == R_RISCV_TLSDESC_ADD_LO12
	       || type == R_RISCV_TLSDESC_CALL))
    f = _bfd_riscv_relax_tlsdesc;
  else if (!bfd_link_pic (info)
	   && (type == R_RISCV_PCREL_HI20
	       || type == R_RISCV_PCREL_LO12_I
	       || type == R_RISCV_PCREL_LO12_S))
    f = _bfd_riscv_relax_pc;
  else if (type == R_RISCV_JAL)
    f = _bfd_riscv_relax_jal;
  else
    return true;

  /* Only relax this reloc if it is paired with R_RISCV_RELAX.  */
  if (!riscv_relax_skip_paired_relax (sec, relocs, i))
    return true;

  riscv_relax_delete_bytes = _riscv_relax_delete_piecewise;
  *func = f;
  return true;
}

/* Record candidates after the first ordinary shortening pass.  Some
   transfers between input sections await the final table placement.
   Recording does not change any section sizes.  */

static bool
riscv_relax_select_jvt_record (bfd *abfd ATTRIBUTE_UNUSED, asection *sec,
			       struct bfd_link_info *info,
			       Elf_Internal_Rela *relocs, unsigned int *i,
			       relax_func_t *func)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  int type = ELFNN_R_TYPE (relocs[*i].r_info);

  /* Data-segment layout may scan the input sections again without advancing
     relax_trip.  Do not count the same relocation twice.  */
  if (info->relax_trip != 0 || *htab->data_segment_phase != 0
      || (htab->jvt_htab != NULL && htab->jvt_htab->selection_done))
    return true;

  if (type != R_RISCV_CALL && type != R_RISCV_CALL_PLT
      && type != R_RISCV_JAL)
    return true;
  if (!riscv_relax_skip_paired_relax (sec, relocs, i))
    return true;
  if (!riscv_ensure_jvt_htab (htab))
    return false;

  *func = _bfd_riscv_jvt_record;
  return true;
}

/* Select once, even if GC removed the last section with relocations.
   The planner operates on the recorded groups, not on a relocation.  */

static bool
riscv_relax_jvt_plan (struct bfd_link_info *info)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  riscv_jvt_htab_t *jvt_htab = htab->jvt_htab;
  riscv_jvt_args args = {jvt_htab, 0, 0};

  if (jvt_htab == NULL || jvt_htab->selection_done
      || jvt_htab->jvt_sec == NULL || discarded_section (jvt_htab->jvt_sec))
    return true;
  if (!riscv_jvt_profiling (jvt_htab, &args))
    return false;
  if (jvt_htab->end_idx > 0
      && (!bfd_set_section_alignment (jvt_htab->jvt_sec, 6)
	  || !bfd_set_section_size (jvt_htab->jvt_sec,
				    (bfd_size_type) jvt_htab->end_idx
				    * RISCV_ELF_WORD_BYTES)))
    return false;

  jvt_htab->selection_done = true;
  htab->max_alignment = htab->max_alignment_for_gp = (bfd_vma) -1;
  return true;
}

/* Rewrite the selected sites.  A rewritten relocation has TABLE_JUMP type,
   so further sizing trips cannot rewrite it a second time.  */

static bool
riscv_relax_select_jvt_rewrite (bfd *abfd ATTRIBUTE_UNUSED, asection *sec,
				struct bfd_link_info *info,
				Elf_Internal_Rela *relocs, unsigned int *i,
				relax_func_t *func)
{
  riscv_jvt_htab_t *jvt_htab = riscv_elf_hash_table (info)->jvt_htab;
  int type = ELFNN_R_TYPE (relocs[*i].r_info);

  if (jvt_htab == NULL || !jvt_htab->selection_done
      || jvt_htab->end_idx <= 0)
    return true;
  if (type != R_RISCV_CALL && type != R_RISCV_CALL_PLT
      && type != R_RISCV_JAL)
    return true;
  if (!riscv_relax_skip_paired_relax (sec, relocs, i))
    return true;

  riscv_relax_delete_bytes = _riscv_relax_delete_immediate;
  *func = _bfd_riscv_jvt_mark;
  return true;
}

/* Handle code alignment directives.  */

static bool
riscv_relax_select_align (bfd *abfd ATTRIBUTE_UNUSED,
			  asection *sec ATTRIBUTE_UNUSED,
			  struct bfd_link_info *info ATTRIBUTE_UNUSED,
			  Elf_Internal_Rela *relocs, unsigned int *i,
			  relax_func_t *func)
{
  if (ELFNN_R_TYPE (relocs[*i].r_info) != R_RISCV_ALIGN)
    return true;

  riscv_relax_delete_bytes = _riscv_relax_delete_immediate;
  *func = _bfd_riscv_relax_align;
  return true;
}

/* No-op pass to recalculate output section VMAs (e.g. after .eh_frame
   edits or SIZEOF_HEADERS changes) before shortening instructions.  */
static const riscv_relax_pass riscv_relax_pass_layout =
  { "layout", false, NULL, NULL, NULL };

static const riscv_relax_pass riscv_relax_pass_shorten =
  { "shorten", false, riscv_relax_select_shorten, NULL, NULL };

static const riscv_relax_pass riscv_relax_pass_jvt_record =
  { "zcmt-record", false, riscv_relax_select_jvt_record, NULL, NULL };

static const riscv_relax_pass riscv_relax_pass_jvt_plan =
  { "zcmt-plan", false, NULL, NULL, NULL };

static const riscv_relax_pass riscv_relax_pass_jvt_rewrite =
  { "zcmt-rewrite", false, riscv_relax_select_jvt_rewrite, NULL, NULL };

static const riscv_relax_pass riscv_relax_pass_align =
  { "align", true, riscv_relax_select_align, NULL, NULL };

static void
riscv_add_relax_pass (struct riscv_elf_link_hash_table *htab,
		      const riscv_relax_pass *pass)
{
  BFD_ASSERT (htab->num_relax_passes < RISCV_MAX_RELAX_PASSES);
  htab->relax_passes[htab->num_relax_passes++] = pass;
}

/* Run the FINISH hook of the pass that ran last, if any.  */

static void
riscv_finish_relax_pass (struct riscv_elf_link_hash_table *htab)
{
  int cur = htab->cur_relax_pass;

  if (cur >= 0 && htab->relax_passes[cur]->finish != NULL)
    htab->relax_passes[cur]->finish ();
  htab->cur_relax_pass = -1;
}

/* Choose the relax passes for this link.  The linker calls this before
   relaxation starts, after the input attributes are merged into the
   output.  Return the
   number of passes, which the linker stores in info->relax_pass.  */

unsigned int
bfd_elfNN_riscv_init_relax_passes (struct bfd_link_info *info)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);

  htab->num_relax_passes = 0;
  htab->cur_relax_pass = -1;

  riscv_add_relax_pass (htab, &riscv_relax_pass_layout);
  riscv_add_relax_pass (htab, &riscv_relax_pass_shorten);
  if (riscv_use_jvt (info))
    {
      riscv_add_relax_pass (htab, &riscv_relax_pass_jvt_record);
      riscv_add_relax_pass (htab, &riscv_relax_pass_jvt_plan);
      riscv_add_relax_pass (htab, &riscv_relax_pass_jvt_rewrite);
      /* Revisit range-dependent choices with the actual table, after
	 rewriting has reached its fixed point but before final alignment.  */
      riscv_add_relax_pass (htab, &riscv_relax_pass_shorten);
    }
  riscv_add_relax_pass (htab, &riscv_relax_pass_align);

  return htab->num_relax_passes;
}

/* Return true if SEC has an R_RISCV_TPREL_LO12_I/S without
   R_RISCV_RELAX, for the same symbol and addend as REL, or for any
   symbol if REL is NULL.  Matching is by symbol, not by sequence, so
   other relaxable sequences for the same symbol are kept too.  */

static bool
riscv_tls_le_has_unrelaxable_lo (asection *sec, Elf_Internal_Rela *relocs,
				 Elf_Internal_Rela *rel)
{
  for (unsigned int i = 0; i < sec->reloc_count; i++)
    {
      Elf_Internal_Rela *r = relocs + i;
      int type = ELFNN_R_TYPE (r->r_info);

      if ((type == R_RISCV_TPREL_LO12_I || type == R_RISCV_TPREL_LO12_S)
	  && (rel == NULL
	      || (ELFNN_R_SYM (r->r_info) == ELFNN_R_SYM (rel->r_info)
		  && r->r_addend == rel->r_addend)))
	{
	  unsigned int j = i;
	  if (!riscv_relax_skip_paired_relax (sec, relocs, &j))
	    return true;
	}
    }
  return false;
}

/* Relax a section, using the pass that info->relax_pass selects.  */

static bool
_bfd_riscv_relax_section (bfd *abfd, asection *sec,
			  struct bfd_link_info *info,
			  bool *again)
{
  Elf_Internal_Shdr *symtab_hdr = &elf_symtab_hdr (abfd);
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  struct bfd_elf_section_data *data = elf_section_data (sec);
  Elf_Internal_Rela *relocs;
  bool ret = false;
  unsigned int i;
  bfd_vma max_alignment, reserve_size = 0;
  riscv_pcgp_relocs pcgp_relocs;
  const riscv_relax_pass *pass;
  static asection *first_section = NULL;
  bool tls_le_unpaired_lo;

  *again = false;

  if ((unsigned int) info->relax_pass >= htab->num_relax_passes)
    return true;

  /* Run the FINISH hook of the previous pass once a new pass starts.  */
  if (htab->cur_relax_pass != info->relax_pass)
    {
      riscv_finish_relax_pass (htab);
      htab->cur_relax_pass = info->relax_pass;
    }
  pass = htab->relax_passes[info->relax_pass];

  if (bfd_link_relocatable (info)
      || (info->disable_target_specific_optimizations
	  && !pass->required)
      /* The exp_seg_relro_adjust is enum phase_enum (0x4),
	 and defined in ld/ldexp.h.  */
      || *(htab->data_segment_phase) == 4
      /* It's not safe to do relaxations when relr are updating the section
	 layouts.  */
      || htab->layout_mutating_for_relr)
    return true;

  if (pass == &riscv_relax_pass_jvt_plan)
    return riscv_relax_jvt_plan (info);

  if (pass->select == NULL || sec->sec_flg0 || sec->reloc_count == 0
      || (sec->flags & SEC_RELOC) == 0 || (sec->flags & SEC_HAS_CONTENTS) == 0)
    return true;

  /* Record the first relax section, so that we can reset the
     max_alignment_for_gp for the repeated relax passes.  */
  if (first_section == NULL)
    first_section = sec;
  else if (first_section == sec)
    htab->max_alignment_for_gp = -1;

  riscv_init_pcgp_relocs (&pcgp_relocs);

  /* Read this BFD's relocs if we haven't done so already.  */
  if (data->relocs)
    relocs = data->relocs;
  else if (!(relocs = _bfd_elf_link_read_relocs (abfd, sec, NULL, NULL,
						 info->keep_memory)))
    goto fail;

  /* Estimate the maximum alignment for all output sections once time
     should be enough.  */
  max_alignment = htab->max_alignment;
  if (max_alignment == (bfd_vma) -1)
    {
      max_alignment = _bfd_riscv_get_max_alignment (sec, 0/* gp */);
      htab->max_alignment = max_alignment;
    }

  /* Unrelaxable TPREL_LO12 relocs are rare; check for them once.  */
  tls_le_unpaired_lo
    = riscv_tls_le_has_unrelaxable_lo (sec, relocs, NULL);

  /* Examine and consider relaxing each reloc.  */
  for (i = 0; i < sec->reloc_count; i++)
    {
      struct elf_link_hash_entry *h = NULL;
      asection *sym_sec;
      Elf_Internal_Rela *rel = relocs + i;
      relax_func_t relax_func;
      bfd_vma symval;
      char symtype;
      bool undefined_weak = false;

      relax_func = NULL;
      riscv_relax_delete_bytes = NULL;
      if (!pass->select (abfd, sec, info, relocs, &i, &relax_func))
	goto fail;
      if (relax_func == NULL)
	continue;

      /* Keep the lui/add if a TPREL_LO12 for the same symbol is not
	 relaxable, since it still uses their result.  */
      if (relax_func == _bfd_riscv_relax_tls_le
	  && tls_le_unpaired_lo
	  && (ELFNN_R_TYPE (rel->r_info) == R_RISCV_TPREL_HI20
	      || ELFNN_R_TYPE (rel->r_info) == R_RISCV_TPREL_ADD)
	  && riscv_tls_le_has_unrelaxable_lo (sec, relocs, rel))
	continue;

      data->relocs = relocs;

      /* Read this BFD's contents if we haven't done so already.  */
      if (!data->this_hdr.contents
	  && !bfd_malloc_and_get_section (abfd, sec, &data->this_hdr.contents))
	goto fail;

      /* Read this BFD's symbols if we haven't done so already.  */
      if (symtab_hdr->sh_info != 0
	  && !symtab_hdr->contents
	  && !(symtab_hdr->contents =
	       (unsigned char *) bfd_elf_get_elf_syms (abfd, symtab_hdr,
						       symtab_hdr->sh_info,
						       0, NULL, NULL, NULL)))
	goto fail;

      /* Get the value of the symbol referred to by the reloc.  */
      if (ELFNN_R_SYM (rel->r_info) < symtab_hdr->sh_info)
	{
	  /* A local symbol.  */
	  Elf_Internal_Sym *isym = ((Elf_Internal_Sym *) symtab_hdr->contents
				    + ELFNN_R_SYM (rel->r_info));
	  reserve_size = (isym->st_size - rel->r_addend) > isym->st_size
	    ? 0 : isym->st_size - rel->r_addend;

	  /* Relocate against local STT_GNU_IFUNC symbol.  we have created
	     a fake global symbol entry for this, so deal with the local ifunc
	     as a global.  */
	  if (ELF_ST_TYPE (isym->st_info) == STT_GNU_IFUNC)
	    continue;

	  if (isym->st_shndx == SHN_UNDEF)
	    sym_sec = sec, symval = rel->r_offset;
	  else
	    {
	      if (isym->st_shndx == SHN_ABS)
		sym_sec = bfd_abs_section_ptr;
	      else
		{
		  sym_sec = bfd_section_from_elf_index (abfd, isym->st_shndx);
		  /* Do not relax against a bad or reserved section index.  */
		  if (sym_sec == NULL)
		    continue;
		}
#if 0
	      /* The purpose of this code is unknown.  It breaks linker scripts
		 for embedded development that place sections at address zero.
		 This code is believed to be unnecessary.  Disabling it but not
		 yet removing it, in case something breaks.  */
	      if (sec_addr (sym_sec) == 0)
		continue;
#endif
	      symval = isym->st_value;
	    }
	  symtype = ELF_ST_TYPE (isym->st_info);
	}
      else
	{
	  unsigned long indx;
	  bool jvt_base_undefweak;

	  indx = ELFNN_R_SYM (rel->r_info) - symtab_hdr->sh_info;
	  h = elf_sym_hashes (abfd)[indx];

	  while (h->root.type == bfd_link_hash_indirect
		 || h->root.type == bfd_link_hash_warning)
	    h = (struct elf_link_hash_entry *) h->root.u.i.link;

	  /* Disable the relaxation for ifunc.  */
	  if (h != NULL && h->type == STT_GNU_IFUNC)
	    continue;

	  /* A weak reference to the linker-owned JVT base is not necessarily
	     zero: final linking defines it if Zcmt selection creates a table.
	     Keep its address materialization intact until that decision is
	     known.  Ordinary weak-symbol relaxation is unchanged when Zcmt
	     relaxation is disabled.  */
	  jvt_base_undefweak
	    = (h->root.type == bfd_link_hash_undefweak
	       && riscv_use_jvt (info)
	       && h->root.root.string != NULL
	       && strcmp (h->root.root.string,
			  RISCV_TABLE_JUMP_BASE_SYMBOL) == 0);

	  /* Maybe we should check UNDEFWEAK_NO_DYNAMIC_RELOC here?  But that
	     will break the undefweak relaxation testcases, so just make sure
	     we won't do relaxations for linker_def symbols in short-term.  */
	  if (h->root.type == bfd_link_hash_undefweak
	      && !jvt_base_undefweak
	      /* The linker_def symbol like __ehdr_start that may be undefweak
		 for now, but will be guaranteed to be defined later.  */
	      && !h->root.linker_def
	      && (relax_func == _bfd_riscv_relax_lui
		  || relax_func == _bfd_riscv_relax_pc))
	    {
	      /* For the lui and auipc relaxations, since the symbol
		 value of an undefined weak symbol is always be zero,
		 we can optimize the patterns into a single LI/MV/ADDI
		 instruction.

		 Note that, creating shared libraries and pie output may
		 break the rule above.  Fortunately, since we do not relax
		 pc relocs when creating shared libraries and pie output,
		 and the absolute address access for R_RISCV_HI20 isn't
		 allowed when "-fPIC" is set, the problem of creating shared
		 libraries can not happen currently.  Once we support the
		 auipc relaxations when creating shared libraries, then we will
		 need the more rigorous checking for this optimization.  */
	      undefined_weak = true;
	    }

	  /* This line has to match the via_pltcheck in
	     riscv_elf_relocate_section in the R_RISCV_CALL[_PLT] case.  */
	  if (h->plt.offset != MINUS_ONE)
	    {
	      sym_sec = htab->elf.splt;
	      symval = h->plt.offset;
	    }
	  else if (undefined_weak)
	    {
	      symval = 0;
	      sym_sec = bfd_und_section_ptr;
	    }
	  else if ((h->root.type == bfd_link_hash_defined
		    || h->root.type == bfd_link_hash_defweak)
		   && h->root.u.def.section != NULL
		   && h->root.u.def.section->output_section != NULL)
	    {
	      symval = h->root.u.def.value;
	      sym_sec = h->root.u.def.section;
	    }
	  else if (relax_func == _bfd_riscv_relax_tlsdesc)
	    {
	      /* The symbol is not defined in a regular object, e.g. it comes
		 from a shared library.  TLSDESC relaxation does not use its
		 value, but must still run, since check_relocs has already
		 picked IE for it.  */
	      symval = 0;
	      sym_sec = bfd_und_section_ptr;
	    }
	  else
	    continue;

	  if (h->type != STT_FUNC)
	    reserve_size =
	      (h->size - rel->r_addend) > h->size ? 0 : h->size - rel->r_addend;
	  symtype = h->type;
	}

      if (sym_sec->sec_info_type == SEC_INFO_TYPE_MERGE
          && (sym_sec->flags & SEC_MERGE))
	{
	  /* At this stage in linking, no SEC_MERGE symbol has been
	     adjusted, so all references to such symbols need to be
	     passed through _bfd_merged_section_offset.  (Later, in
	     relocate_section, all SEC_MERGE symbols *except* for
	     section symbols have been adjusted.)

	     gas may reduce relocations against symbols in SEC_MERGE
	     sections to a relocation against the section symbol when
	     the original addend was zero.  When the reloc is against
	     a section symbol we should include the addend in the
	     offset passed to _bfd_merged_section_offset, since the
	     location of interest is the original symbol.  On the
	     other hand, an access to "sym+addend" where "sym" is not
	     a section symbol should not include the addend;  Such an
	     access is presumed to be an offset from "sym";  The
	     location of interest is just "sym".  */
	   if (symtype == STT_SECTION)
	     symval += rel->r_addend;

	   symval = _bfd_merged_section_offset (abfd, &sym_sec, symval);

	   if (symtype != STT_SECTION)
	     symval += rel->r_addend;
	}
      else
	symval += rel->r_addend;

      symval += sec_addr (sym_sec);

      /* Inserting a JVT cannot separate two positions in one input.
	 But even a small table can move one endpoint across an arbitrarily
	 large ALIGN in the script, including inside a single output.
	 Leave inter-input jumps and address-based shortenings for the
	 ordinary pass after the table has been laid out.  */
      if (pass == &riscv_relax_pass_shorten && riscv_jvt_layout_pending (info)
	  && (((relax_func == _bfd_riscv_relax_call
		|| relax_func == _bfd_riscv_relax_jal) && sec != sym_sec)
	      || relax_func == _bfd_riscv_relax_pc
	      || relax_func == _bfd_riscv_relax_lui
	      || relax_func == _bfd_riscv_relax_tls_le))
	{
	  if (info->relax_trip == 0 && *htab->data_segment_phase == 0)
	    {
	      /* Count a CALL pair at six bytes, a JAL at two and a possible
		 data-instruction deletion at four.  Some will not shorten or
		 lie outside the span.  Overcounting merely lowers the score.  */
	      bfd_vma n = (relax_func == _bfd_riscv_relax_call ? 6
			   : relax_func == _bfd_riscv_relax_jal ? 2 : 4);
	      bfd_vma *total = &htab->jvt_htab->deferred_bytes;
	      *total = *total > (bfd_vma) -1 - n ? (bfd_vma) -1 : *total + n;
	    }
	  continue;
	}

      if (!relax_func (abfd, sec, sym_sec, info, h, rel, symval,
		       max_alignment, reserve_size, again,
		       &pcgp_relocs, undefined_weak))
	goto fail;
    }

  if (pass->finish_section != NULL)
    pass->finish_section (&pcgp_relocs);

  /* Resolve R_RISCV_DELETE relocations.  */
  if (!riscv_relax_resolve_delete_relocs (abfd, sec, info, relocs))
    goto fail;

  ret = true;

 fail:
  if (relocs != data->relocs)
    free (relocs);
  riscv_free_pcgp_relocs (&pcgp_relocs, abfd, sec);

  return ret;
}

#if ARCH_SIZE == 32
# define PRSTATUS_SIZE			204
# define PRSTATUS_OFFSET_PR_CURSIG	12
# define PRSTATUS_OFFSET_PR_PID		24
# define PRSTATUS_OFFSET_PR_REG		72
# define ELF_GREGSET_T_SIZE		128
# define PRPSINFO_SIZE			128
# define PRPSINFO_OFFSET_PR_PID		16
# define PRPSINFO_OFFSET_PR_FNAME	32
# define PRPSINFO_OFFSET_PR_PSARGS	48
# define PRPSINFO_PR_FNAME_LENGTH	16
# define PRPSINFO_PR_PSARGS_LENGTH	80
#else
# define PRSTATUS_SIZE			376
# define PRSTATUS_OFFSET_PR_CURSIG	12
# define PRSTATUS_OFFSET_PR_PID		32
# define PRSTATUS_OFFSET_PR_REG		112
# define ELF_GREGSET_T_SIZE		256
# define PRPSINFO_SIZE			136
# define PRPSINFO_OFFSET_PR_PID		24
# define PRPSINFO_OFFSET_PR_FNAME	40
# define PRPSINFO_OFFSET_PR_PSARGS	56
# define PRPSINFO_PR_FNAME_LENGTH	16
# define PRPSINFO_PR_PSARGS_LENGTH	80
#endif

/* Write PRSTATUS and PRPSINFO note into core file.  This will be called
   before the generic code in elf.c.  By checking the compiler defines we
   only perform any action here if the generic code would otherwise not be
   able to help us.  The intention is that bare metal core dumps (where the
   prstatus_t and/or prpsinfo_t might not be available) will use this code,
   while non bare metal tools will use the generic elf code.  */

static char *
riscv_write_core_note (bfd *abfd ATTRIBUTE_UNUSED,
                       char *buf ATTRIBUTE_UNUSED,
                       int *bufsiz ATTRIBUTE_UNUSED,
                       int note_type ATTRIBUTE_UNUSED, ...)
{
  switch (note_type)
    {
    default:
      return NULL;

#if !defined (HAVE_PRPSINFO_T)
    case NT_PRPSINFO:
      {
	char data[PRPSINFO_SIZE] ATTRIBUTE_NONSTRING;
	va_list ap;

	va_start (ap, note_type);
	memset (data, 0, sizeof (data));
	strncpy (data + PRPSINFO_OFFSET_PR_FNAME, va_arg (ap, const char *),
                 PRPSINFO_PR_FNAME_LENGTH);
#if GCC_VERSION == 8000 || GCC_VERSION == 8001
	DIAGNOSTIC_PUSH;
	/* GCC 8.0 and 8.1 warn about 80 equals destination size with
	   -Wstringop-truncation:
	   https://gcc.gnu.org/bugzilla/show_bug.cgi?id=85643
	 */
	DIAGNOSTIC_IGNORE_STRINGOP_TRUNCATION;
#endif
	strncpy (data + PRPSINFO_OFFSET_PR_PSARGS, va_arg (ap, const char *),
                 PRPSINFO_PR_PSARGS_LENGTH);
#if GCC_VERSION == 8000 || GCC_VERSION == 8001
	DIAGNOSTIC_POP;
#endif
	va_end (ap);
	return elfcore_write_note (abfd, buf, bufsiz,
				   "CORE", note_type, data, sizeof (data));
      }
#endif /* !HAVE_PRPSINFO_T */

#if !defined (HAVE_PRSTATUS_T)
    case NT_PRSTATUS:
      {
        char data[PRSTATUS_SIZE];
        va_list ap;
        long pid;
        int cursig;
        const void *greg;

        va_start (ap, note_type);
        memset (data, 0, sizeof(data));
        pid = va_arg (ap, long);
        bfd_put_32 (abfd, pid, data + PRSTATUS_OFFSET_PR_PID);
        cursig = va_arg (ap, int);
        bfd_put_16 (abfd, cursig, data + PRSTATUS_OFFSET_PR_CURSIG);
        greg = va_arg (ap, const void *);
        memcpy (data + PRSTATUS_OFFSET_PR_REG, greg,
                PRSTATUS_SIZE - PRSTATUS_OFFSET_PR_REG - ARCH_SIZE / 8);
        va_end (ap);
        return elfcore_write_note (abfd, buf, bufsiz,
                                   "CORE", note_type, data, sizeof (data));
      }
#endif /* !HAVE_PRSTATUS_T */
    }
}

/* Support for core dump NOTE sections.  */

static bool
riscv_elf_grok_prstatus (bfd *abfd, Elf_Internal_Note *note)
{
  switch (note->descsz)
    {
      default:
	return false;

      case PRSTATUS_SIZE: /* sizeof(struct elf_prstatus) on Linux/RISC-V.  */
	/* pr_cursig */
	elf_tdata (abfd)->core->signal
	  = bfd_get_16 (abfd, note->descdata + PRSTATUS_OFFSET_PR_CURSIG);

	/* pr_pid */
	elf_tdata (abfd)->core->lwpid
	  = bfd_get_32 (abfd, note->descdata + PRSTATUS_OFFSET_PR_PID);
	break;
    }

  /* Make a ".reg/999" section.  */
  return _bfd_elfcore_make_pseudosection (abfd, ".reg", ELF_GREGSET_T_SIZE,
					  note->descpos + PRSTATUS_OFFSET_PR_REG);
}

static bool
riscv_elf_grok_psinfo (bfd *abfd, Elf_Internal_Note *note)
{
  switch (note->descsz)
    {
      default:
	return false;

      case PRPSINFO_SIZE: /* sizeof(struct elf_prpsinfo) on Linux/RISC-V.  */
	/* pr_pid */
	elf_tdata (abfd)->core->pid
	  = bfd_get_32 (abfd, note->descdata + PRPSINFO_OFFSET_PR_PID);

	/* pr_fname */
	elf_tdata (abfd)->core->program = _bfd_elfcore_strndup
	  (abfd, note->descdata + PRPSINFO_OFFSET_PR_FNAME,
           PRPSINFO_PR_FNAME_LENGTH);

	/* pr_psargs */
	elf_tdata (abfd)->core->command = _bfd_elfcore_strndup
	  (abfd, note->descdata + PRPSINFO_OFFSET_PR_PSARGS,
           PRPSINFO_PR_PSARGS_LENGTH);
	break;
    }

  /* Note that for some reason, a spurious space is tacked
     onto the end of the args in some (at least one anyway)
     implementations, so strip it off if it exists.  */

  {
    char *command = elf_tdata (abfd)->core->command;
    int n = strlen (command);

    if (0 < n && command[n - 1] == ' ')
      command[n - 1] = '\0';
  }

  return true;
}

/* Set the right mach type.  */

static bool
riscv_elf_object_p (bfd *abfd)
{
  /* There are only two mach types in RISCV currently.  */
  if (strcmp (abfd->xvec->name, "elf32-littleriscv") == 0
      || strcmp (abfd->xvec->name, "elf32-bigriscv") == 0)
    bfd_default_set_arch_mach (abfd, bfd_arch_riscv, bfd_mach_riscv32);
  else
    bfd_default_set_arch_mach (abfd, bfd_arch_riscv, bfd_mach_riscv64);

  return true;
}

/* Determine whether an object attribute tag takes an integer, a
   string or both.  */

static int
riscv_elf_obj_attrs_arg_type (obj_attr_tag_t tag)
{
  return (tag & 1) != 0 ? ATTR_TYPE_FLAG_STR_VAL : ATTR_TYPE_FLAG_INT_VAL;
}

static bool
riscv_final_link (bfd *abfd, struct bfd_link_info *info)
{
  struct riscv_elf_link_hash_table *htab = riscv_elf_hash_table (info);
  riscv_jvt_htab_t *jvt_htab = htab->jvt_htab;

  if (riscv_use_jvt (info)
      && !riscv_define_jvt_base_symbol (abfd, info))
    return false;

  if (!_bfd_elf_final_link (abfd, info))
    return false;

  if (riscv_use_jvt (info)
      && jvt_htab != NULL
      && jvt_htab->jvt_sec != NULL
      && jvt_htab->jvt_sec->size != 0
      && (jvt_htab->jvt_sec->flags & SEC_EXCLUDE) == 0)
    {
      asection *sec = jvt_htab->jvt_sec;
      asection *out_sec = sec->output_section;

      if (!bfd_set_section_contents (abfd, out_sec, jvt_htab->jvt_addrs,
				     (file_ptr) sec->output_offset, sec->size))
	return false;
    }

  return true;
}

/* Do not choose mapping symbols as a function name.  */

static bfd_size_type
riscv_maybe_function_sym (const asymbol *sym,
			  asection *sec,
			  bfd_vma *code_off)
{
  if (sym->flags & BSF_LOCAL
      && (riscv_elf_is_mapping_symbols (sym->name)
	  || _bfd_elf_is_local_label_name (sec->owner, sym->name)))
    return 0;

  return _bfd_elf_maybe_function_sym (sym, sec, code_off);
}

/* Treat the following cases as target special symbols, they are
   usually omitted.  */

static bool
riscv_elf_is_target_special_symbol (bfd *abfd, asymbol *sym)
{
  /* PR27584, local and empty symbols.  Since they are usually
     generated for pcrel relocations.  */
  return (!sym->name[0]
	  || _bfd_elf_is_local_label_name (abfd, sym->name)
	  /* PR27916, mapping symbols.  */
	  || riscv_elf_is_mapping_symbols (sym->name));
}

static int
riscv_elf_additional_program_headers (bfd *abfd,
				      struct bfd_link_info *info)
{
  int ret = 0;

  if (info == NULL)
    return 0;

  /* See if we need a PT_RISCV_ATTRIBUTES segment.  */
  if (bfd_get_section_by_name (abfd, RISCV_ATTRIBUTES_SECTION_NAME))
    ++ret;

  return ret;
}

static bool
riscv_elf_modify_segment_map (bfd *abfd,
			      struct bfd_link_info *info)
{
  asection *s;
  struct elf_segment_map *m, **pm;
  size_t amt;

  if (info == NULL)
    return true;

  /* If there is a .riscv.attributes section, we need a PT_RISCV_ATTRIBUTES
     segment.  */
  s = bfd_get_section_by_name (abfd, RISCV_ATTRIBUTES_SECTION_NAME);
  if (s != NULL)
    {
      for (m = elf_seg_map (abfd); m != NULL; m = m->next)
	if (m->p_type == PT_RISCV_ATTRIBUTES)
	  break;
      /* If there is already a PT_RISCV_ATTRIBUTES header, avoid adding
	 another.  */
      if (m == NULL)
	{
	  amt = sizeof (*m);
	  m = bfd_zalloc (abfd, amt);
	  if (m == NULL)
	    return false;

	  m->p_type = PT_RISCV_ATTRIBUTES;
	  m->count = 1;
	  m->sections[0] = s;

	  /* We want to put it after the PHDR and INTERP segments.  */
	  pm = &elf_seg_map (abfd);
	  while (*pm != NULL
		 && ((*pm)->p_type == PT_PHDR
		     || (*pm)->p_type == PT_INTERP))
	    pm = &(*pm)->next;

	  m->next = *pm;
	  *pm = m;
	}
    }

  return true;
}

/* Merge non-visibility st_other attributes.  */

static void
riscv_elf_merge_symbol_attribute (struct elf_link_hash_entry *h,
				  unsigned int st_other,
				  bool definition ATTRIBUTE_UNUSED,
				  bool dynamic ATTRIBUTE_UNUSED)
{
  unsigned int isym_sto = st_other & ~ELF_ST_VISIBILITY (-1);
  unsigned int h_sto = h->other & ~ELF_ST_VISIBILITY (-1);

  if (isym_sto == h_sto)
    return;

  if (isym_sto & ~STO_RISCV_VARIANT_CC)
    _bfd_error_handler (_("unknown attribute for symbol `%s': 0x%02x"),
			h->root.root.string, isym_sto);

  if (isym_sto & STO_RISCV_VARIANT_CC)
    h->other |= STO_RISCV_VARIANT_CC;
}

/* Report ABFD for not having PROPERTY, as requested by -z OPTION.  */

static void
riscv_report_missing_cfi_property (struct bfd_link_info *info, bfd *abfd,
				   riscv_report_policy report,
				   const char *option, const char *property)
{
  if (report == RISCV_REPORT_ERROR)
    info->callbacks->einfo (_("%X%pB: error: -z %s: file does not have "
			      "%s property\n"), abfd, option, property);
  else if (report == RISCV_REPORT_WARNING)
    info->callbacks->einfo (_("%pB: warning: -z %s: file does not have "
			      "%s property\n"), abfd, option, property);
}

/* Report each input without the CFI properties for -z zicfilp-*-report=
   and -z zicfiss-report=.  This must run before the properties are
   merged, since the merge adds the forced properties to one of the
   inputs.  */

static void
riscv_report_missing_cfi_properties (struct bfd_link_info *info)
{
  struct _bfd_riscv_elf_obj_tdata *tdata
    = _bfd_riscv_elf_tdata (info->output_bfd);
  bfd *abfd;

  if (tdata->zicfilp_unlabeled_report == RISCV_REPORT_NONE
      && tdata->zicfiss_report == RISCV_REPORT_NONE)
    return;

  /* Only check the inputs whose properties get merged.  */
  for (abfd = info->input_bfds; abfd != NULL; abfd = abfd->link.next)
    {
      if (bfd_get_flavour (abfd) != bfd_target_elf_flavour
	  || (abfd->flags & (DYNAMIC | BFD_PLUGIN | BFD_LINKER_CREATED)) != 0
	  || bfd_count_sections (abfd) == 0
	  || elf_elfheader (abfd)->e_machine != EM_RISCV)
	continue;

      elf_property_list *p
	= _bfd_elf_find_property (elf_properties (abfd),
				  GNU_PROPERTY_RISCV_FEATURE_1_AND, NULL);
      uint32_t number = p != NULL ? p->property.u.number : 0;

      if (!(number & GNU_PROPERTY_RISCV_FEATURE_1_CFI_LP_UNLABELED))
	riscv_report_missing_cfi_property
	  (info, abfd, tdata->zicfilp_unlabeled_report,
	   "zicfilp-unlabeled-report",
	   "GNU_PROPERTY_RISCV_FEATURE_1_CFI_LP_UNLABELED");

      if (!(number & GNU_PROPERTY_RISCV_FEATURE_1_CFI_SS))
	riscv_report_missing_cfi_property
	  (info, abfd, tdata->zicfiss_report, "zicfiss-report",
	   "GNU_PROPERTY_RISCV_FEATURE_1_CFI_SS");
    }
}

/* Implement elf_backend_setup_gnu_properties for RISC-V.  It serves as a
   wrapper function for _bfd_riscv_elf_link_setup_gnu_properties to account
   for the effect of GNU properties of the output_bfd.  */

static bfd *
elfNN_riscv_link_setup_gnu_properties (struct bfd_link_info *info)
{
  uint32_t and_prop = _bfd_riscv_elf_tdata (info->output_bfd)->gnu_and_prop;

  riscv_report_missing_cfi_properties (info);

  bfd *pbfd = _bfd_riscv_elf_link_setup_gnu_properties (info, &and_prop);

  _bfd_riscv_elf_tdata (info->output_bfd)->gnu_and_prop = and_prop;

  if (and_prop & GNU_PROPERTY_RISCV_FEATURE_1_CFI_LP_UNLABELED)
    _bfd_riscv_elf_tdata (info->output_bfd)->plt_type = PLT_ZICFILP_UNLABELED;

  setup_plt_values (info->output_bfd, riscv_elf_hash_table (info),
		    _bfd_riscv_elf_tdata (info->output_bfd)->plt_type);

  return pbfd;
}

/* Implement elf_backend_fixup_gnu_properties for RISC-V.  Clear the
   bits turned off by -z zicfilp=never and -z zicfiss=never after the
   properties are merged.  */

static void
elfNN_riscv_link_fixup_gnu_properties (struct bfd_link_info *info,
				       elf_property_list **listp)
{
  uint32_t never = _bfd_riscv_elf_tdata (info->output_bfd)->gnu_and_prop_never;
  elf_property_list *p;

  if (never == 0)
    return;

  for (; (p = *listp) != NULL; listp = &p->next)
    if (p->property.pr_type == GNU_PROPERTY_RISCV_FEATURE_1_AND
	&& p->property.pr_kind == property_number)
      {
	p->property.u.number &= ~never;
	/* The generic code keeps an empty processor specific property,
	   so remove it here.  */
	if (p->property.u.number == 0)
	  *listp = p->next;
	break;
      }
}

/* Implement elf_backend_merge_gnu_properties for RISC-V.  It serves as a
   wrapper function for _bfd_riscv_elf_merge_gnu_properties to account
   for the effect of GNU properties of the output_bfd.  */

static bool
elfNN_riscv_merge_gnu_properties (struct bfd_link_info *info, bfd *abfd,
				  bfd *bbfd ATTRIBUTE_UNUSED,
				  elf_property *aprop, elf_property *bprop)
{
  uint32_t and_prop = _bfd_riscv_elf_tdata (info->output_bfd)->gnu_and_prop;

  return _bfd_riscv_elf_merge_gnu_properties (info, abfd, aprop, bprop,
					      and_prop);
}

#define TARGET_LITTLE_SYM			riscv_elfNN_vec
#define TARGET_LITTLE_NAME			"elfNN-littleriscv"
#define TARGET_BIG_SYM				riscv_elfNN_be_vec
#define TARGET_BIG_NAME				"elfNN-bigriscv"

#define elf_info_to_howto_rel			NULL
#define elf_info_to_howto			riscv_info_to_howto_rela

#define bfd_elfNN_bfd_reloc_name_lookup		riscv_reloc_name_lookup
#define bfd_elfNN_bfd_link_hash_table_create	\
  riscv_elf_link_hash_table_create
#define bfd_elfNN_bfd_reloc_type_lookup		riscv_reloc_type_lookup
#define bfd_elfNN_bfd_merge_private_bfd_data	\
  riscv_elf_merge_private_bfd_data
#define bfd_elfNN_bfd_is_target_special_symbol	\
  riscv_elf_is_target_special_symbol
#define bfd_elfNN_bfd_relax_section		_bfd_riscv_relax_section
#define bfd_elfNN_mkobject			elfNN_riscv_mkobject
#define bfd_elfNN_get_synthetic_symtab		\
  elfNN_riscv_get_synthetic_symtab
#define bfd_elfNN_new_section_hook		elfNN_riscv_new_section_hook
#define bfd_elfNN_bfd_final_link		riscv_final_link

#define elf_backend_reloc_type_class		riscv_reloc_type_class
#define elf_backend_copy_indirect_symbol	riscv_elf_copy_indirect_symbol
#define elf_backend_create_dynamic_sections	\
  riscv_elf_create_dynamic_sections
#define elf_backend_check_relocs		riscv_elf_check_relocs
#define elf_backend_adjust_dynamic_symbol	riscv_elf_adjust_dynamic_symbol
#define elf_backend_late_size_sections		riscv_elf_late_size_sections
#define elf_backend_relocate_section		riscv_elf_relocate_section
#define elf_backend_finish_dynamic_symbol	riscv_elf_finish_dynamic_symbol
#define elf_backend_finish_dynamic_sections	\
  riscv_elf_finish_dynamic_sections
#define elf_backend_plt_sym_val			riscv_elf_plt_sym_val
#define elf_backend_grok_prstatus		riscv_elf_grok_prstatus
#define elf_backend_grok_psinfo			riscv_elf_grok_psinfo
#define elf_backend_object_p			riscv_elf_object_p
#define elf_backend_write_core_note		riscv_write_core_note
#define elf_backend_maybe_function_sym		riscv_maybe_function_sym
#define elf_backend_additional_program_headers \
  riscv_elf_additional_program_headers
#define elf_backend_modify_segment_map		riscv_elf_modify_segment_map
#define elf_backend_merge_symbol_attribute	\
  riscv_elf_merge_symbol_attribute
#define elf_backend_init_index_section		_bfd_elf_init_1_index_section
#define elf_backend_setup_gnu_properties	\
  elfNN_riscv_link_setup_gnu_properties
#define elf_backend_merge_gnu_properties	\
  elfNN_riscv_merge_gnu_properties
#define elf_backend_fixup_gnu_properties	\
  elfNN_riscv_link_fixup_gnu_properties
#define elf_backend_size_relative_relocs	riscv_elf_size_relative_relocs
#define elf_backend_finish_relative_relocs	riscv_elf_finish_relative_relocs

#define elf_backend_can_gc_sections		1
#define elf_backend_can_refcount		1
#define elf_backend_want_got_plt		1
#define elf_backend_plt_readonly		1
#define elf_backend_plt_alignment		4
#define elf_backend_want_plt_sym		1
#define elf_backend_got_header_size		(ARCH_SIZE / 8)
#define elf_backend_want_dynrelro		1
#define elf_backend_rela_normal			1
#define elf_backend_dtrel_excludes_plt	1
#define elf_backend_default_execstack		0

#undef  elf_backend_obj_attrs_vendor
#define elf_backend_obj_attrs_vendor		"riscv"
#undef  elf_backend_obj_attrs_arg_type
#define elf_backend_obj_attrs_arg_type		riscv_elf_obj_attrs_arg_type
#undef  elf_backend_obj_attrs_section_type
#define elf_backend_obj_attrs_section_type	SHT_RISCV_ATTRIBUTES
#undef  elf_backend_obj_attrs_section
#define elf_backend_obj_attrs_section		RISCV_ATTRIBUTES_SECTION_NAME
#define elf_backend_obj_attrs_handle_unknown	\
  riscv_elf_obj_attrs_handle_unknown

#include "elfNN-target.h"
