/* aarch64-gen.c -- Generate tables and routines for opcode lookup and
   instruction encoding and decoding.
   Copyright (C) 2012-2026 Free Software Foundation, Inc.
   Contributed by ARM Ltd.

   This file is part of the GNU opcodes library.

   This library is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3, or (at your option)
   any later version.

   It is distributed in the hope that it will be useful, but WITHOUT
   ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
   or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public
   License for more details.

   You should have received a copy of the GNU General Public License
   along with this program; see the file COPYING3. If not,
   see <http://www.gnu.org/licenses/>.  */

#include "sysdep.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <ctype.h>

#include "libiberty.h"
#include "getopt.h"
#include "opcode/aarch64.h"

#define VERIFIER(x) NULL
#include "aarch64-tbl.h"

static int debug = 0;

/* Table of labels for opcode nodes.  We use this to stabilize the indices of
   the data structures as the list of opcodes expands.  */
const char **opcode_node_labels;

/* Structure used in the decoding tree to group a list of aarch64_opcode
   entries.  */

struct opcode_node
{
  aarch64_insn opcode;
  aarch64_insn mask;
  /* Index of the entry in the original table; the top 2 bits help
     determine the table.  */
  unsigned int index;
  struct opcode_node *next;
};

typedef struct opcode_node opcode_node;

/* Allocate and initialize an opcode_node.  */
static opcode_node*
new_opcode_node (void)
{
  opcode_node* ent = malloc (sizeof (opcode_node));

  if (!ent)
    abort ();

  ent->opcode = 0;
  ent->mask = 0;
  ent->index = -1;
  ent->next = NULL;

  return ent;
}

/* Free an entire opcode linked list.  HEAD is a pointer to the first
   opcode_node in the list.  */
static void free_opcode_list (opcode_node *head)
{
  while (head)
    {
      opcode_node *next = head->next;
      free (head);
      head = next;
    }
}

/* Given OPCODE_NODE, return the corresponding aarch64_opcode*.  */
static const aarch64_opcode*
get_aarch64_opcode (const opcode_node *opcode_node)
{
  if (opcode_node == NULL)
    return NULL;
  return &aarch64_opcode_table[opcode_node->index];
}

/* Create a linked list of OPCODE_NODEs containing all opcodes marked
   F_HAS_ALIAS.  */
static opcode_node*
generate_has_alias_list (void)
{
  opcode_node *head;
  opcode_node **tail = &head;
  for (unsigned int index = 0; ; index++)
    {
      const struct aarch64_opcode *ent = &aarch64_opcode_table[index];
      if (!ent->name)
	break;

      if (!opcode_has_alias (ent))
	  continue;

      opcode_node *node = new_opcode_node ();
      node->opcode = ent->opcode;
      node->mask = ent->mask;
      node->index = index;
      *tail = node;
      tail = &node->next;
    }
  return head;
}

/* Return the first opcode_node in has_alias_list aliased by *ENT, or NULL if
   no such opcode exists.  */
static opcode_node*
get_aliased_opcode (aarch64_insn opcode, aarch64_insn mask,
		    opcode_node *has_alias_list)
{
  opcode_node *node;
  for (node = has_alias_list; node != NULL; node = node->next)
    if ((mask & node->mask) == node->mask
	&& (opcode & node->mask) == (node->opcode & node->mask))
      return node;
  return NULL;
}

static unsigned int table_error_count = 0;

static void __attribute__ ((format (printf, 2, 3)))
report_error (const struct aarch64_opcode *ent, const char *format, ...)
{
  va_list ap;
  va_start (ap, format);
  fprintf (stderr, "%s (%08x,%08x): ",
	    ent->name, ent->opcode, ent->mask);
  vfprintf (stderr, format, ap);
  fprintf (stderr, "\n");
  va_end (ap);
  table_error_count++;
}

/* Verify various properties of the opcode table.  This allows some errors to
   be detected at build time.  */
static void
validate_table (opcode_node *has_alias_list)
{
  const struct aarch64_opcode *ent;

  bool iclass_has_subclasses_p[last_iclass + 1] = { false };

  for (ent = aarch64_opcode_table; ent->name; ent++)
    {
      bool match = false;

      unsigned int operand_count = 0;
      while (operand_count < ARRAY_SIZE (ent->operands)
	     && ent->operands[operand_count] != AARCH64_OPND_NIL)
	operand_count++;

      /* F_PSEUDO needs to be used together with F_ALIAS to indicate an alias
	 opcode is a programmer friendly pseudo instruction available only in
	 the assembly code (thus will not show up in the disassembly).  */
      if (pseudo_opcode_p (ent) && !alias_opcode_p (ent))
	report_error (ent, "pseudo instruction not marked as alias.");

      /* The alias hierarchy is flat-structured to keep algorithms simple.  */
      if (alias_opcode_p (ent) && opcode_has_alias (ent))
	report_error (ent, "alias cannot also be marked F_HAS_ALIAS.");

      if (alias_opcode_p (ent)
	  && !get_aliased_opcode (ent->opcode, ent->mask, has_alias_list))
	report_error (ent, "alias has no compatible aliased opcode.");

      /* Check that opcodes marked F_HAS_ALIAS actually have an alias.  */
      if (opcode_has_alias (ent))
	{
	  bool alias_found = false;
	  const struct aarch64_opcode *ent2;
	  for (ent2 = aarch64_opcode_table; ent2->name; ent2++)
	    {
	      if (alias_opcode_p (ent2)
		  && (ent->mask & ent2->mask) == ent->mask
		  && (ent->opcode & ent->mask) == (ent2->opcode & ent->mask))
		{
		  alias_found = true;
		  break;
		}
	    }
	  if (!alias_found)
	    report_error (ent, "marked F_HAS_ALIAS with no aliases.");
	}

      /* Check tied_operand against operands[].  */
      for (unsigned int i = 1; i < ARRAY_SIZE (ent->operands); ++i)
	{
	  if (ent->operands[i] == AARCH64_OPND_NIL)
	    break;

	  if (ent->operands[i] != ent->operands[0])
	    continue;
	  match = true;

	  if (i != ent->tied_operand)
	    report_error (ent, "operands 1 and %u match, but tied=%u",
			  i + 1, ent->tied_operand);
	}
      if (!match && ent->tied_operand
	  /* SME LDR/STR (array vector) tie together inner immediates only.  */
	  && ent->iclass != sme_ldr && ent->iclass != sme_str)
	report_error (ent, "no operands match, but tied=%u",
		      ent->tied_operand);

      /* Check that the qualifier sequence lengths match the number of
	 operands.  */
      bool qlf_end = false;
      for (unsigned int i = 0; i < ARRAY_SIZE (ent->qualifiers_list); i++)
	{
	  for (unsigned int j = 0; j < ARRAY_SIZE (ent->qualifiers_list[0]); j++)
	    {
	      if (j >= operand_count || qlf_end)
		{
		  if (ent->qualifiers_list[i][j] != AARCH64_OPND_QLF_UNUSED)
		    report_error (ent, "Qualifier %u for sequence %u should be UNUSED.",
				  j, i);
		}
	      else if (ent->qualifiers_list[i][j] == AARCH64_OPND_QLF_UNUSED)
		{
		  if (j == 0)
		    {
		      qlf_end = true;
		      if (i == 0 && operand_count > 0)
			report_error (ent, "no qualifiers specified.");
		    }
		  else
		    report_error (ent, "Qualifier %u for sequence %u is missing.",
				  j, i);
		}
	    }
	}

      if (ent->flags & F_SUBCLASS)
	iclass_has_subclasses_p[ent->iclass] = true;
    }

  for (ent = aarch64_opcode_table; ent->name; ent++)
    {
      /* If a subclass is set for one insn of an iclass, every insn of that
	 iclass must have non-zero subclass field.  */
      if ((iclass_has_subclasses_p[ent->iclass] && !(ent->flags & F_SUBCLASS))
	  || (!iclass_has_subclasses_p[ent->iclass]
	      && (ent->flags & F_SUBCLASS)))
	report_error (ent, "unexpected subclass");
    }

  if (table_error_count)
    {
      fprintf (stderr, "%u errors, exiting\n", table_error_count);
      xexit (3);
    }
}

/* Create linked lists of opcode table entries sorted by priority then by
   opcode table order.  We build up several linked lists for each relevant set
   of alias and priority flags, then splice the lists together at the end.
   *TREE_OPCODES points to the list of opcode_nodes used in the decode tree.
   *ALIAS_OPCODES contains opcodes used in aarch64_find_next_alias_opcode.  */
static void
read_table (opcode_node **tree_opcodes, opcode_node **alias_opcodes)
{
  /* Linked lists for non-alias, P0 alias, P1 alias, P2 alias, P3 alias.  */
  opcode_node *heads[5] = {};
  opcode_node **tails[5];
  for (int i = 0; i < 5; i++)
    tails[i] = &heads[i];

  for (unsigned int index = 0; ; index++)
    {
      const struct aarch64_opcode *ent = &aarch64_opcode_table[index];
      if (!ent->name)
	break;

      /* Pseudo instructions are never used in disassembly.  */
      if (pseudo_opcode_p (ent))
	continue;

      unsigned int part = 0;
      if (alias_opcode_p (ent))
	part = 1 + opcode_priority (ent);

      opcode_node *node = new_opcode_node ();
      node->opcode = ent->opcode;
      node->mask = ent->mask;
      node->index = index;
      *tails[part] = node;
      tails[part] = &node->next;
    }

  *tails[2] = heads[1]; /* Append P0 to P1.  */
  *tails[3] = heads[2]; /* Append P1P0 to P2.  */
  *tails[4] = heads[3]; /* Append P2P1P0 to P3.  */

  *tree_opcodes = heads[0];
  *alias_opcodes = heads[4];
}

static inline void
print_one_opcode_node (opcode_node* ent)
{
  printf ("%s\t%08x\t%08x\t%d\n", get_aarch64_opcode (ent)->name,
	  get_aarch64_opcode (ent)->opcode, get_aarch64_opcode (ent)->mask,
	  (int) ent->index);
}

/* As an internal debugging utility, print out the list of nodes pointed
   by the linked list HEAD.  */
static void
print_opcode_nodes (opcode_node *head)
{
  opcode_node* node = head;
  printf ("print_opcode_nodes table:\n");
  while (node)
    {
      print_one_opcode_node (node);
      node = node->next;
    }
}

/* Record details of the longest chain of opcode entries starting from a leaf of the
   decoding decision tree.  */
static int longest_decode_chain_length = 0;
static int longest_decode_chain_start_index;

/* The mapping used for the switch statement in aarch64_find_next_opcode.  After
   failing to decode an instruction using the opcode at position INDEX in the
   opcode table, we should next try the opcode at position
   next_opcode_map[INDEX].  If that entry is -1, then there are no more opcodes
   left to try, in which case aarch64_find_next_opcode will return null

   The map will be filled in incrementally by divide_table_1.  */
static int *next_opcode_map;

static void __attribute__ ((format (printf, 2, 3)))
indented_print (unsigned int indent, const char *format, ...)
{
  va_list ap;
  va_start (ap, format);
  printf ("%*s", (int) indent, "");
  vprintf (format, ap);
  va_end (ap);
}

/* Given a list of opcodes headed by *OPCODES, try to establish one bit that
   is shared by all the opcodes in the list as one of base opcode bits.  If
   such a bit is found, divide the list of the opcodes into two based on the
   value of the bit.

   The function recursively call itself until OPCODE is undividable.

   LIVE_MASK indicates which bits might be relevant for choosing between the
   remaining opcodes.  Any unset bit in the mask is a position where all
   remaining opcodes have the same bit value.

   N.B. the nature of this algrithm determines that given any value in the
   32-bit space, the computed decision tree will always be able to find one or
   more opcodes entries for it, regardless whether there is a valid instruction
   defined for this value or not.  In order to detect the undefined values,
   when the caller obtains the opcode entry/entries, it should at least compare
   the bit-wise AND result of the value and the mask with the base opcode
   value; if the two are different, it means that the value is undefined
   (although the value may be still undefined when the comparison is the same,
   in which case call aarch64_opcode_decode to carry out further checks).  */

static void
print_decision_tree_1 (unsigned int indent,
		       opcode_node *opcodes,
		       aarch64_insn live_mask,
		       unsigned int chain_length)
{
  assert (opcodes != NULL);

  /* PATTERN is only used to generate comment in the code.  */
  static char pattern[33] = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx";
  /* Low bits in PATTERN will be printed first which then look as the high
     bits in comment.  We need to reverse the index to get correct print.  */
  unsigned int msb = sizeof (pattern) - 2;

  opcode_node *node;

  aarch64_insn mask_and = live_mask;
  aarch64_insn opcode_or = 0;
  aarch64_insn opcode_and = -1;
  for (node = opcodes; node; node = node->next)
    {
      if (!(mask_and & node->mask))
	  break;
      mask_and &= node->mask;
      opcode_or |= node->opcode;
      opcode_and &= node->opcode;
    }

  opcode_node *blocked_node = node;

  if (blocked_node)
    {
      /* Temporarily force blocked_node to the first opcode, to match the
	 existing generated code.  */
      blocked_node = opcodes;

      /* No usable bits can fully split the remaining opcodes.  If there are
	 any more opcodes after node, chain them together now.  */
      chain_length++;
      for (node = blocked_node; node->next; node = node->next, chain_length++)
	next_opcode_map[node->index] = node->next->index;

      if (blocked_node == opcodes)
	{
	  /* No usable bits can eliminate the first opcode value, so this will
	     be a leaf.  */
	  indented_print (indent, "/* 33222222222211111111110000000000\n");
	  indented_print (indent, "   10987654321098765432109876543210\n");
	  indented_print (indent, "   %s.  */\n", pattern);
	  indented_print (indent, "return %s;\n",
			  opcode_node_labels[opcodes->index]);
	  free_opcode_list (opcodes);
	  if (chain_length > longest_decode_chain_length)
	    {
	      longest_decode_chain_length = chain_length;
	      longest_decode_chain_start_index = opcodes->index;
	    }
	  return;
	}

      /* We can still do a partial split.  Any earlier nodes will need to chain
	 to blocked_node.  Link them directly for now, but this may be
	 overridden at a deeper recursion level.  */
      for (node = opcodes; ; node = node->next)
	{
	  next_opcode_map[node->index] = blocked_node->index;
	  if (node->next == blocked_node)
	    {
	      /* Truncate the remaining opcodes list here.  */
	      node->next = NULL;
	      free_opcode_list (blocked_node);
	      break;
	    }
	}
    }

  /* Any bits that are always one or zero in the remaining opcodes aren't
     usable.  */
  live_mask &= ~(mask_and & (opcode_and | ~opcode_or));

  /* Check whether any of the masked bits split the remaining opcodes into
     two nonempty lists.  */
  mask_and &= (opcode_or & ~opcode_and);
  if (!mask_and)
    {
      /* None of our selected bits work, so recurse to look for an earlier
	 blocking node (with these bits removed from live_mask).  */
      print_decision_tree_1 (indent, opcodes, live_mask, chain_length);
      return;
    }

  /* We've found some usable bits.  Pick the least significant one.  */
  unsigned int bitno = 0;
  while (!(mask_and & (1 << bitno)))
    ++bitno;

  aarch64_insn bitmask = (1 << bitno);
  live_mask &= ~bitmask;

  /* Split the list in two, according to the value of the chosen bit.  */
  opcode_node *list0;
  opcode_node *list1;
  opcode_node **tail0 = &list0;
  opcode_node **tail1 = &list1;

  for (node = opcodes; node; node = node->next)
    {
      if ((node->opcode & bitmask) == 0)
	{
	  *tail0 = node;
	  tail0 = &node->next;
	}
      else
	{
	  *tail1 = node;
	  tail1 = &node->next;
	}
    }
  *tail0 = NULL;
  *tail1 = NULL;

  if (debug)
    {
      printf ("List 0\n");
      print_opcode_nodes (list0);
      printf ("List 1\n");
      print_opcode_nodes (list1);
    }

  /* Walk down the decoder tree, and recurse.  */
  indented_print (indent, "if (((word >> %d) & 0x1) == 0)\n", bitno);
  indented_print (indent, "  {\n");
  pattern[msb - bitno] = '0';
  print_decision_tree_1 (indent + 4, list0, live_mask, chain_length);
  indented_print (indent, "  }\n");
  indented_print (indent, "else\n");
  indented_print (indent, "  {\n");
  pattern[msb - bitno] = '1';
  print_decision_tree_1 (indent + 4, list1, live_mask, chain_length);
  indented_print (indent, "  }\n");
  pattern[msb - bitno] = 'x';
}

/* Generate aarch64_opcode_lookup in C code to the standard output.  */

static void
print_decision_tree (opcode_node *opcodes)
{
  if (debug)
    printf ("Enter print_decision_tree\n");

  /* Allocate and initialise next_opcode_map.  */
  unsigned count = sizeof (aarch64_opcode_table) / sizeof (aarch64_opcode);
  next_opcode_map = malloc (count * sizeof (int));
  for (int i = 0; i < count; i++)
    next_opcode_map[i] = -1;

  printf ("/* Called by aarch64_opcode_lookup.  */\n\n");

  printf ("static enum aarch64_opcode_idx\n");
  printf ("aarch64_opcode_lookup_1 (uint32_t word)\n");
  printf ("{\n");

  print_decision_tree_1 (2, opcodes, -1, 0);

  printf ("}\n\n");


  printf ("/* Lookup opcode WORD in the opcode table.  N.B. all alias\n");
  printf ("   opcodes are ignored here.  */\n\n");

  printf ("const aarch64_opcode *\n");
  printf ("aarch64_opcode_lookup (uint32_t word)\n");
  printf ("{\n");
  printf ("  return aarch64_opcode_table + aarch64_opcode_lookup_1 (word);\n");
  printf ("}\n");

  if (debug)
    printf ("Longest decode chain is length %d, starting from %s\n",
	    longest_decode_chain_length,
	    opcode_node_labels[longest_decode_chain_start_index]);
}

/* Generate aarch64_find_next_opcode in C code to the standard output.  */

static void
print_find_next_opcode ()
{
  if (debug)
    printf ("Enter print_find_next_opcode\n");

  printf ("\n");
  printf ("const aarch64_opcode *\n");
  printf ("aarch64_find_next_opcode (const aarch64_opcode *opcode)\n");
  printf ("{\n");
  printf ("  /* Use the index as the key to locate the next opcode.  */\n");
  printf ("  enum aarch64_opcode_idx key = opcode - aarch64_opcode_table;\n");
  printf ("  enum aarch64_opcode_idx value;\n");
  printf ("  switch (key)\n");
  printf ("    {\n");

  unsigned count = sizeof (aarch64_opcode_table) / sizeof (aarch64_opcode);
  for (int i = 0; i < count; i++)
    {
      if (next_opcode_map[i] != -1)
	{
	  printf ("    case %s:\n", opcode_node_labels[i]);
	  printf ("      value = %s;\n      break;\n",
		  opcode_node_labels[next_opcode_map[i]]);
	}
    }

  printf ("    default: return NULL;\n");
  printf ("    }\n\n");

  printf ("  return aarch64_opcode_table + value;\n");
  printf ("}\n");
}

/* Generate aarch64_find_real_opcode in C code to the standard output.
   TABLE points to the alias info table, while NUM indicates the number of
   entries in the table.  */

static void
print_find_real_opcode (opcode_node *has_alias_list)
{
  int i;

  if (debug)
    printf ("Enter print_find_real_opcode\n");

  printf ("\n");
  printf ("const aarch64_opcode *\n");
  printf ("aarch64_find_real_opcode (const aarch64_opcode *opcode)\n");
  printf ("{\n");
  printf ("  /* Use the index as the key to locate the real opcode.  */\n");
  printf ("  enum aarch64_opcode_idx key = opcode - aarch64_opcode_table;\n");
  printf ("  enum aarch64_opcode_idx value;\n");
  printf ("  switch (key)\n");
  printf ("    {\n");

  for (unsigned int index = 0; ; index++)
    {
      const struct aarch64_opcode *ent = &aarch64_opcode_table[index];
      if (!ent->name)
	break;

      if ((ent->flags & F_ALIAS) && (ent->flags & F_CONV))
	{
	  opcode_node *aliased = get_aliased_opcode (ent->opcode, ent->mask,
						     has_alias_list);
	  printf ("    case %s:\n", opcode_node_labels[index]);
	  printf ("      value = %s;\n", opcode_node_labels[aliased->index]);
	  printf ("      break;\n");
	}
    }

  printf ("    default: return NULL;\n");
  printf ("    }\n\n");
  printf ("  return aarch64_opcode_table + value;\n");
  printf ("}\n");
}

/* Generate aarch64_find_next_alias_opcode in C code to the standard output.
   HAS_ALIAS_LIST points to the list of aliased opcodes, while alias_opcodes
   points to the list of alias opcodes sorted by priority.  We compute the
   alias/aliased pairings on the fly, and print each corresponding
   case statement immediately.  */

static void
print_find_next_alias_opcode (opcode_node *has_alias_list,
			      opcode_node *alias_opcodes)
{
  if (debug)
    printf ("Enter print_find_next_alias_opcode\n");

  printf ("\n");
  printf ("const aarch64_opcode *\n");
  printf ("aarch64_find_next_alias_opcode (const aarch64_opcode *opcode)\n");
  printf ("{\n");
  printf ("  /* Use the index as the key to locate the next opcode.  */\n");
  printf ("  enum aarch64_opcode_idx key = opcode - aarch64_opcode_table;\n");
  printf ("  enum aarch64_opcode_idx value;\n");
  printf ("  switch (key)\n");
  printf ("    {\n");

  for (opcode_node *alias = alias_opcodes; alias; alias = alias->next)
    {
      opcode_node *aliased = get_aliased_opcode (alias->opcode, alias->mask,
						 has_alias_list);
      printf ("    case %s:\n      value = %s;\n      break;\n",
	      opcode_node_labels[aliased->index],
	      opcode_node_labels[alias->index]);

      /* Use aliased->index to store the last alias index in the chain.  */
      aliased->index = alias->index;
    }

  printf ("    default: return NULL;\n");
  printf ("    }\n\n");

  printf ("  return aarch64_opcode_table + value;\n");
  printf ("}\n");
}

/* Structure to help generate the operand table.  */
struct operand
{
  const char *class;
  const char *inserter;
  const char *extractor;
  const char *str;
  const char *flags;
  aarch64_field fields[6];
  const char *desc;
  unsigned processed : 1;
  unsigned has_inserter : 1;
  unsigned has_extractor : 1;
};

typedef struct operand operand;

#ifdef X
#undef X
#endif

#ifdef Y
#undef Y
#endif

#ifdef F
#undef F
#endif

#define FLD(lsb, w)  { .num = lsb, .width = w }

#define FLD_CONST_0  { .num = 0, .width = 1, .is_const = true }
#define FLD_CONST_00 { .num = 0, .width = 2, .is_const = true }
#define FLD_CONST_01 { .num = 1, .width = 2, .is_const = true }
#define FLD_CONST_1  { .num = 1, .width = 1, .is_const = true }

/* The parentheses used when calling this macro ensure that the list of fields
   appears as a single argument to the X and Y macros.  */
#define F(...) {__VA_ARGS__}

/* Get the operand information in strings.  */

static operand operands[] =
{
    {"NIL", "0", "0", "", "0", {}, "<none>", 0, 0, 0},
#define X(a,b,c,d,e,f,g)	\
    {#a, #b, #c, d, #e, f, g, 0, 0, 0},
#define Y(a,b,d,e,f,g)		\
    {#a, "ins_"#b, "ext_"#b, d, #e, f, g, 0, 0, 0},
    AARCH64_OPERANDS
    {"NIL", "0", "0", "", "0", {}, "DUMMY", 0, 0, 0},
};

#undef F
#undef X

static void
process_operand_table (void)
{
  int i;
  operand *opnd;
  const int num = sizeof (operands) / sizeof (operand);

  for (i = 0, opnd = operands; i < num; ++i, ++opnd)
    {
      opnd->has_inserter = opnd->inserter[0] != '0';
      opnd->has_extractor = opnd->extractor[0] != '0';
    }
}

/* Generate aarch64_operands in C to the standard output.  */

static void
print_operand_table (void)
{
  int i;
  operand *opnd;
  const int num = sizeof (operands) / sizeof (operand);

  if (debug)
    printf ("Enter print_operand_table\n");

  printf ("\n");
  printf ("const struct aarch64_operand aarch64_operands[] =\n");
  printf ("{\n");

  for (i = 0, opnd = operands; i < num; ++i, ++opnd)
    {
      char flags[256];
      flags[0] = '\0';
      if (opnd->flags[0] != '0')
	sprintf (flags, "%s", opnd->flags);
      if (opnd->has_inserter)
	{
	  if (flags[0] != '\0')
	    strcat (flags, " | ");
	  strcat (flags, "OPD_F_HAS_INSERTER");
	}
      if (opnd->has_extractor)
	{
	  if (flags[0] != '\0')
	    strcat (flags, " | ");
	  strcat (flags, "OPD_F_HAS_EXTRACTOR");
	}
      if (flags[0] == '\0')
	{
	  flags[0] = '0';
	  flags[1] = '\0';
	}
      char fields[256] = "";
      char *str = fields;
      for (int j = 0; j < 6; j++)
	{
	  aarch64_field field = opnd->fields[j];
	  if (field.width == 0)
	    continue;
	  if (j != 0)
	    str += sprintf (str, ", ");
	  str += sprintf (str, "{%d, %d, %s}",
			  field.width, field.num,
			  field.is_const ? "true" : "false");
	}
    printf ("  {AARCH64_OPND_CLASS_%s, \"%s\", %s, {%s}, \"%s\"},\n",
	    opnd->class, opnd->str, flags, fields, opnd->desc);
    }
  printf ("};\n");
}

/* Generate aarch64_insert_operand in C to the standard output.  */
static void
print_operand_inserter (void)
{
  int i;
  operand *opnd;
  const int num = sizeof (operands) / sizeof (operand);

  if (debug)
    printf ("Enter print_operand_inserter\n");

  printf ("\n");
  printf ("bool\n");
  printf ("aarch64_insert_operand (const aarch64_operand *self,\n\
			   const aarch64_opnd_info *info,\n\
			   aarch64_insn *code, const aarch64_inst *inst,\n\
			   aarch64_operand_error *errors)\n");
  printf ("{\n");
  printf ("  /* Use the index as the key.  */\n");
  printf ("  enum aarch64_opnd key = self - aarch64_operands;\n");
  printf ("  switch (key)\n");
  printf ("    {\n");

  for (i = 0, opnd = operands; i < num; ++i, ++opnd)
    opnd->processed = 0;

  for (i = 0, opnd = operands; i < num; ++i, ++opnd)
    {
      if (!opnd->processed && opnd->has_inserter)
	{
	  int j = i + 1;
	  const int len = strlen (opnd->inserter);
	  operand *opnd2 = opnd + 1;
	  printf ("    case AARCH64_OPND_%s:\n", opnd->str);
	  opnd->processed = 1;
	  for (; j < num; ++j, ++opnd2)
	    {
	      if (!opnd2->processed
		  && opnd2->has_inserter
		  && len == strlen (opnd2->inserter)
		  && strncmp (opnd->inserter, opnd2->inserter, len) == 0)
		{
		  printf ("    case AARCH64_OPND_%s:\n", opnd2->str);

		  opnd2->processed = 1;
		}
	    }
	  printf ("      return aarch64_%s (self, info, code, inst, errors);\n",
		  opnd->inserter);
	}
    }

  printf ("    default: assert (0); abort ();\n");
  printf ("    }\n");
  printf ("}\n");
}

/* Generate aarch64_extract_operand in C to the standard output.  */

static void
print_operand_extractor (void)
{
  int i;
  operand *opnd;
  const int num = sizeof (operands) / sizeof (operand);

  if (debug)
    printf ("Enter print_operand_extractor\n");

  printf ("\n");
  printf ("bool\n");
  printf ("aarch64_extract_operand (const aarch64_operand *self,\n\
			   aarch64_opnd_info *info,\n\
			   aarch64_insn code, const aarch64_inst *inst,\n\
			   aarch64_operand_error *errors)\n");
  printf ("{\n");
  printf ("  /* Use the index as the key.  */\n");
  printf ("  enum aarch64_opnd key = self - aarch64_operands;\n");
  printf ("  switch (key)\n");
  printf ("    {\n");

  for (i = 0, opnd = operands; i < num; ++i, ++opnd)
    opnd->processed = 0;

  for (i = 0, opnd = operands; i < num; ++i, ++opnd)
    {
      if (!opnd->processed && opnd->has_extractor)
	{
	  int j = i + 1;
	  const int len = strlen (opnd->extractor);
	  operand *opnd2 = opnd + 1;
	  printf ("    case AARCH64_OPND_%s:\n", opnd->str);
	  opnd->processed = 1;
	  for (; j < num; ++j, ++opnd2)
	    {
	      if (!opnd2->processed
		  && opnd2->has_extractor
		  && len == strlen (opnd2->extractor)
		  && strncmp (opnd->extractor, opnd2->extractor, len) == 0)
		{
		  printf ("    case AARCH64_OPND_%s:\n", opnd2->str);
		  opnd2->processed = 1;
		}
	    }
	  printf ("      return aarch64_%s (self, info, code, inst, errors);\n",
		  opnd->extractor);
	}
    }

  printf ("    default: assert (0); abort ();\n");
  printf ("    }\n");
  printf ("}\n");
}

/* Generate a set of labels for the opcode table, so that we can refer to index
   entries through stable names.  The general format for the label is:
	<opcode>_<mnemonic>(_operand_name)*
   We currently do not need to use the qualifiers to discriminate further, and
   hopefully never will.  */
#define ENUM_PFX ""
#define MAX_LABEL_LEN 100
void
label_opcode_nodes (void)
{
  unsigned count = sizeof (aarch64_opcode_table) / sizeof (aarch64_opcode);
  unsigned i;
  const aarch64_opcode *opc;

  opcode_node_labels = malloc (count * sizeof (char *));

  for (i = 0, opc = aarch64_opcode_table; i < count - 1; ++i, ++opc)
    {
      char buf[MAX_LABEL_LEN];
      char *p;
      unsigned j;
      size_t l;
      int written;

      written = snprintf (buf, MAX_LABEL_LEN, "A64_OPID_%08x_%s",
			  opc->opcode, opc->name);
      assert (written >= 0
	      && written < MAX_LABEL_LEN);
      p = buf + written;

      for (j = 0;
	   j < AARCH64_MAX_OPND_NUM && opc->operands[j] != AARCH64_OPND_NIL;
	   j++)
	{
	  written = snprintf (p, MAX_LABEL_LEN - (p - buf), "_%s",
			      operands[opc->operands[j]].str);
	  assert (written >= 0
		  && written < MAX_LABEL_LEN - (p - buf));
	  p += written;
	}

      /* Sanitize the opcode name into something that can be used as
	 an identifier.  */
      for (p = buf; *p != '\0'; ++p)
	if (!(isalpha (*p) || isdigit (*p) || *p == '_'))
	  *p = '_';

      opcode_node_labels[i] = strdup (buf);
    }

  opcode_node_labels[i] = "A64_OPID_MAX";
}

/* Emit the opcode labels as an enum  */
void
print_opcode_labels_defn (void)
{
  unsigned count = sizeof (aarch64_opcode_table) / sizeof (aarch64_opcode);
  unsigned i;

  printf ("/* Mnemonic names for the indices in the aarch64_opcode table,\n"
	  "   so that we can refer to the entries by name.  This serves two\n"
	  "   main purposes.  Firstly, the names change rarely, if at all,\n"
	  "   so diffs in the generated files as instructions are added to\n"
	  "   the table are much smaller.  Secondly, the names are useful\n"
	  "   when   viewing the generated code in, for example, a debugger,\n"
	  "   giving a better indication of what is going on.\n\n");
  printf ("   The format of the names is:\n"
	  "\tA64_OPID_<opcode>_<mnemonic>[_<operand_type>]*\n"
	  "   The operand modifier information is not included in the names\n"
	  "   as this would make them too long and is currently unnecessary\n"
	  "   for generating a unique name.  */\n\n");

  printf ("enum aarch64_opcode_idx\n{\n");
  for (i = 0; i < count; ++i)
    printf ("  %s,\n", opcode_node_labels[i]);
  printf ("};\n");
}


/* Table indexed by opcode enumerator stores the index of the corresponding
   opcode entry in aarch64_opcode_table.  */
static unsigned op_enum_table [OP_TOTAL_NUM];

/* Print out the routine which, given the opcode enumerator, returns the
   corresponding opcode entry pointer.  */

static void
print_get_opcode (void)
{
  int i;
  const int num = OP_TOTAL_NUM;
  const aarch64_opcode *opcode;

  if (debug)
    printf ("Enter print_get_opcode\n");

  /* Fill in the internal table.  */
  opcode = aarch64_opcode_table;
  while (opcode->name != NULL)
    {
      if (opcode->op != OP_NIL)
	{
	  /* Assert opcode enumerator be unique, in other words, no shared by
	     different opcodes.  */
	  if (op_enum_table[opcode->op] != 0)
	    {
	      fprintf (stderr, "Opcode %u is shared by different %s and %s.\n",
		       opcode->op,
		       aarch64_opcode_table[op_enum_table[opcode->op]].name,
		       opcode->name);
	      assert (0);
	      abort ();
	    }
	  assert (opcode->op < OP_TOTAL_NUM);
	  op_enum_table[opcode->op] = opcode - aarch64_opcode_table;
	}
      ++opcode;
    }

  /* Print the table.  */
  printf ("\n");
  printf ("/* Indexed by an enum aarch64_op enumerator, the value is the\n"
	  "   offset of the corresponding aarch64_opcode entry in the\n"
	  "   aarch64_opcode_table.  */\n\n");
  printf ("static const enum aarch64_opcode_idx op_enum_table [] =\n");
  printf ("{\n");
  for (i = 0; i < num; ++i)
    printf ("  %s,\n", opcode_node_labels[op_enum_table[i]]);
  printf ("};\n");

  /* Print the function.  */
  printf ("\n");
  printf ("/* Given the opcode enumerator OP, return the pointer to the\n"
	  "   corresponding opcode entry.  */\n");
  printf ("\n");
  printf ("const aarch64_opcode *\n");
  printf ("aarch64_get_opcode (enum aarch64_op op)\n");
  printf ("{\n");
  printf ("  return aarch64_opcode_table + op_enum_table[op];\n");
  printf ("}\n");
}

/* Print out the content of an opcode table (not in use).  */
static void ATTRIBUTE_UNUSED
print_table (struct aarch64_opcode* table)
{
  struct aarch64_opcode *ent = table;
  do
    {
      printf ("%s\t%08x\t%08x\n", ent->name, (unsigned int)ent->opcode,
	      (unsigned int)ent->mask);
    } while ((++ent)->name);
}

static const char * program_name = NULL;

/* Program options.  */
struct option long_options[] =
{
  {"debug",   no_argument,       NULL, 'd'},
  {"version", no_argument,       NULL, 'V'},
  {"help",    no_argument,       NULL, 'h'},
  {"gen-opc", no_argument,       NULL, 'c'},
  {"gen-asm", no_argument,       NULL, 'a'},
  {"gen-dis", no_argument,       NULL, 's'},
  {"gen-idx", no_argument,       NULL, 'i'},
  {0,         no_argument,       NULL, 0}
};

static void
print_version (void)
{
  printf ("%s: version 1.0\n", program_name);
  xexit (0);
}

static void
usage (FILE * stream, int status)
{
  fprintf (stream, "Usage: %s [-V | --version] [-d | --debug] [--help]\n",
	   program_name);
  fprintf (stream,
	   "\t[ [-c | --gen-opc] | [-a | --gen-asm] "
	   "| [-s | --gen-dis] | [ --gen-idx | -i ]]\n");
  xexit (status);
}

int
main (int argc, char **argv)
{
  extern int chdir (char *);
  int c;
  int gen_opcode_p = 0;
  int gen_assembler_p = 0;
  int gen_disassembler_p = 0;
  int gen_indices_p = 0;

  program_name = *argv;
  xmalloc_set_program_name (program_name);

  while ((c = getopt_long (argc, argv, "vVdhacsi", long_options, 0)) != EOF)
    switch (c)
      {
      case 'V':
      case 'v':
	print_version ();
	break;
      case 'd':
	debug = 1;
	break;
      case 'h':
      case '?':
	usage (stderr, 0);
	break;
      case 'i':
	gen_indices_p = 1;
	break;
      case 'c':
	gen_opcode_p = 1;
	break;
      case 'a':
	gen_assembler_p = 1;
	break;
      case 's':
	gen_disassembler_p = 1;
	break;
      default:
      case 0:
	break;
      }

  if (argc == 1 || optind != argc)
    usage (stdout, 1);

  if (gen_opcode_p + gen_assembler_p + gen_disassembler_p + gen_indices_p > 1)
    {
      printf ("Please specify only one of the following options\n\t"
	      "[-c | --gen-opc] [-a | --gen-asm] "
	      "[-s | --gen-dis] [-i | --gen-idx]\n");
      xexit (2);
    }

  opcode_node *has_alias_list = generate_has_alias_list ();

  validate_table (has_alias_list);

  label_opcode_nodes ();

  printf
    ("/* This file is automatically generated by aarch64-gen.  "
     "Do not edit!  */\n");
  printf
    ("/* Copyright (C) 2012-2026 Free Software Foundation, Inc.\n"
     "   Contributed by Arm Ltd.\n\n"
     "   This file is part of the GNU opcodes library.\n\n"
     "   This library is free software; you can redistribute it and/or modify\n"
     "   it under the terms of the GNU General Public License as published by\n"
     "   the Free Software Foundation; either version 3, or (at your option)\n"
     "   any later version.\n\n"
     "   It is distributed in the hope that it will be useful, but WITHOUT\n"
     "   ANY WARRANTY; without even the implied warranty of MERCHANTABILITY\n"
     "   or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public\n"
     "   License for more details.\n\n"
     "   You should have received a copy of the GNU General Public License\n"
     "   along with this program; see the file COPYING3. If not,\n"
     "   see <http://www.gnu.org/licenses/>.  */\n");

  printf ("\n");
  if (gen_indices_p)
    print_opcode_labels_defn ();
  else
    {
      printf ("#include \"sysdep.h\"\n");
      printf ("#include \"aarch64-tbl-2.h\"\n");
      if (gen_opcode_p)
	printf ("#include \"aarch64-opc.h\"\n");
      if (gen_assembler_p)
	printf ("#include \"aarch64-asm.h\"\n");
      if (gen_disassembler_p)
	printf ("#include \"aarch64-dis.h\"\n");
      printf ("\n");
    }

  /* Generate opcode entry lookup for the disassembler.  */
  if (gen_disassembler_p)
    {

      opcode_node *tree_opcodes;
      opcode_node *alias_opcodes;
      read_table (&tree_opcodes, &alias_opcodes);
      if (debug)
	{
	  print_opcode_nodes (tree_opcodes);
	  print_opcode_nodes (alias_opcodes);
	}

      print_decision_tree (tree_opcodes);
      print_find_next_opcode ();
      free (next_opcode_map);

      /* print_find_next_alias_opcode modifies the indices in has_alias_list
	 destructively, but we don't need them afterwards.  */
      print_find_next_alias_opcode (has_alias_list, alias_opcodes);
      free_opcode_list (alias_opcodes);
    }

  if (gen_assembler_p)
    print_find_real_opcode (has_alias_list);

  free_opcode_list (has_alias_list);

  /* Generate operand table.  */
  process_operand_table ();

  if (gen_assembler_p)
    print_operand_inserter ();

  if (gen_disassembler_p)
    print_operand_extractor ();

  if (gen_opcode_p)
    print_operand_table ();

  /* Generate utility to return aarch64_opcode entry given an enumerator.  */
  if (gen_opcode_p)
    print_get_opcode ();

  exit (0);
}
