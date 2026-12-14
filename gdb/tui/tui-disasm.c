/* Disassembly display.

   Copyright (C) 1998-2026 Free Software Foundation, Inc.

   Contributed by Hewlett-Packard Company.

   This file is part of GDB.

   This program is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3 of the License, or
   (at your option) any later version.

   This program is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with this program.  If not, see <http://www.gnu.org/licenses/>.  */

#include "arch-utils.h"
#include "symtab.h"
#include "breakpoint.h"
#include "frame.h"
#include "value.h"
#include "source.h"
#include "disasm.h"
#include "tui/tui.h"
#include "tui/tui-command.h"
#include "tui/tui-data.h"
#include "tui/tui-winsource.h"
#include "tui/tui-status.h"
#include "tui/tui-disasm.h"
#include "progspace.h"
#include "objfiles.h"
#include "cli/cli-style.h"
#include "tui/tui-location.h"
#include "gdbsupport/selftest.h"
#include "inferior.h"
#include "valprint.h"
#include <algorithm>
#include <climits>

/* In this file a column is a byte of text that is not part of an
   escape sequence.  That is the number of columns the text takes in
   the terminal, unless it has a multi-byte character, a tab or a
   control character in it, see tui_plain_text_p.  */

struct tui_asm_line
{
  CORE_ADDR addr = 0;

  /* The address and its <symbol+offset> label.  */
  std::string addr_string;

  /* The number of columns ADDR_STRING takes.  */
  size_t addr_size = 0;

  /* The number of columns of ADDR_STRING that are a symbol name, and
     the length of that name in characters.  */
  int addr_name_columns = 0;
  int addr_name_length = 0;

  /* True if ADDR_STRING is plain text, see tui_plain_text_p.  */
  bool addr_plain = false;

  /* The disassembled instruction.  */
  std::string insn;

  /* The number of columns INSN takes when it starts at a tab stop.  */
  int insn_width = 0;
};

/* Helper function to find the number of characters in STR, skipping
   any ANSI escape sequences.  */
static size_t
len_without_escapes (const std::string &str)
{
  size_t len = 0;
  const char *ptr = str.c_str ();
  char c;

  while ((c = *ptr) != '\0')
    {
      if (c == '\033')
	{
	  ui_file_style style;
	  size_t n_read;
	  if (style.parse (ptr, &n_read))
	    ptr += n_read;
	  else
	    {
	      /* Shouldn't happen, but just skip the ESC if it somehow
		 does.  */
	      ++ptr;
	    }
	}
      else
	{
	  ++len;
	  ++ptr;
	}
    }
  return len;
}

/* Return true if STR is made of printable ASCII characters only,
   apart from ANSI escape sequences if ALLOW_ESCAPES is true.  Such
   text takes one column in the terminal for each of its bytes,
   wherever it starts.  A multi-byte character takes fewer columns
   than it has bytes, and a tab or a control character can take more
   than one.  */

static bool
tui_plain_text_p (const std::string &str, bool allow_escapes)
{
  const char *ptr = str.c_str ();
  char c;

  while ((c = *ptr) != '\0')
    {
      ui_file_style style;
      size_t n_read;

      if (allow_escapes && c == '\033' && style.parse (ptr, &n_read))
	ptr += n_read;
      else if (c >= 0x20 && c < 0x7f)
	++ptr;
      else
	return false;
    }
  return true;
}

/* Return a buffer to disassemble into, for text that is going to be
   shown in a TUI window.  */

static string_file
tui_disasm_buffer ()
{
  return string_file (disassembler_styling
		      && gdb_stdout->can_emit_style_escape ());
}

/* Print the address TAL->addr and its label into TAL, using OUT as a
   scratch buffer.  A symbol name longer than MAX_NAME_LENGTH is
   shortened.  */

static void
tui_format_address (struct gdbarch *gdbarch, tui_asm_line *tal,
		    string_file &out, int max_name_length)
{
  symbol_name_limit limit (max_name_length);

  print_address (gdbarch, tal->addr, &out, &limit);
  tal->addr_string = out.release ();
  tal->addr_size = (out.term_out ()
		    ? len_without_escapes (tal->addr_string)
		    : tal->addr_string.size ());
  tal->addr_name_columns = limit.printed_bytes;
  tal->addr_name_length = limit.printed_length;

  /* The escape sequences that style the label are only there when
     OUT has styling enabled.  One that is part of a symbol name is
     never plain text: it stops being an escape sequence when the name
     is cut in the middle of it.  */
  tal->addr_plain = (tui_plain_text_p (tal->addr_string, out.term_out ())
		     && tui_plain_text_p (limit.printed_name, false));
}

/* Function to disassemble up to COUNT instructions starting from address
   PC into the ASM_LINES vector (which will be emptied of any previous
   contents).  Return the address after the last disassembled instruction.
   When ADDR_SIZE is non-null then place the maximum size of an address and
   label into the value pointed to by ADDR_SIZE, and fill in every field
   on each item in ASM_LINES.  Otherwise only the addr field of each item
   in ASM_LINES is defined.

   It is worth noting that ASM_LINES might not have COUNT entries when this
   function returns.  If the disassembly is truncated for some other
   reason, for example, we hit invalid memory, then ASM_LINES can have
   fewer entries than requested.  */
static CORE_ADDR
tui_disassemble (struct gdbarch *gdbarch,
		 std::vector<tui_asm_line> &asm_lines,
		 CORE_ADDR pc, int count,
		 size_t *addr_size = nullptr)
{
  string_file gdb_dis_out = tui_disasm_buffer ();
  struct ui_file *stream = (addr_size == nullptr
			    ? (decltype (stream))&null_stream
			    : (decltype (stream))&gdb_dis_out);

  /* Must start with an empty list.  */
  asm_lines.clear ();

  /* Now construct each line.  */
  for (int i = 0; i < count; ++i)
    {
      tui_asm_line tal;

      /* Save the instruction address.  */
      tal.addr = pc;

      try
	{
	  pc += gdb_print_insn (gdbarch, pc, stream, NULL);
	}
      catch (const gdb_exception_error &except)
	{
	  /* If PC points to an invalid address then we'll catch a
	     MEMORY_ERROR here, this should stop the disassembly, but
	     otherwise is fine.  */
	  if (except.error != MEMORY_ERROR)
	    throw;
	  return pc;
	}

      /* If that's all we need, continue.  */
      if (addr_size == nullptr)
	{
	  asm_lines.push_back (std::move (tal));
	  continue;
	}

      /* Capture the disassembled instruction, and measure it the way
	 it is going to be drawn, with tabs expanded and control
	 characters made visible.  */
      tal.insn = gdb_dis_out.release ();
      const char *ptr = tal.insn.c_str ();
      tui_copy_source_line (&ptr, &tal.insn_width);

      /* And capture the address the instruction is at.  */
      tui_format_address (gdbarch, &tal, gdb_dis_out, -1);

      *addr_size = std::max (*addr_size, tal.addr_size);

      asm_lines.push_back (std::move (tal));
    }
  return pc;
}

/* Look backward from ADDR for an address from which we can start
   disassembling, this needs to be something we can be reasonably
   confident will fall on an instruction boundary.  We use msymbol
   addresses, or the start of a section.  */

static CORE_ADDR
tui_find_backward_disassembly_start_address (CORE_ADDR addr)
{
  if (addr == 0)
    {
      /* We cannot go backwards from zero.  */
      return addr;
    }

  bound_minimal_symbol msym_prev;
  bound_minimal_symbol msym
    = lookup_minimal_symbol_by_pc_section (addr - 1, nullptr,
					   lookup_msym_prefer::TEXT,
					   &msym_prev);
  if (msym.minsym != nullptr)
    return msym.value_address ();
  else if (msym_prev.minsym != nullptr)
    return msym_prev.value_address ();

  /* Find the first section with start address before ADDR, and use its start
     address.  */
  struct obj_section *section = find_pc_section (addr - 1);
  if (section != NULL)
    return section->addr ();

  return addr;
}

/* Find the disassembly address that corresponds to FROM lines above
   or below the PC.  Variable sized instructions are taken into
   account by the algorithm.  */
static CORE_ADDR
tui_find_disassembly_address (struct gdbarch *gdbarch, CORE_ADDR pc, int from)
{
  CORE_ADDR new_low;
  int max_lines;

  max_lines = (from > 0) ? from : - from;
  if (max_lines == 0)
    return pc;

  std::vector<tui_asm_line> asm_lines;

  new_low = pc;
  if (from > 0)
    {
      /* Always disassemble 1 extra instruction here, then if the last
	 instruction fails to disassemble we will take the address of the
	 previous instruction that did disassemble as the result.  */
      tui_disassemble (gdbarch, asm_lines, pc, max_lines + 1);
      if (asm_lines.empty ())
	return pc;
      new_low = asm_lines.back ().addr;
    }
  else
    {
      /* In order to disassemble backwards we need to find a suitable
	 address to start disassembling from and then work forward until we
	 re-find the address we're currently at.  We can then figure out
	 which address will be at the top of the TUI window after our
	 backward scroll.  During our backward disassemble we need to be
	 able to distinguish between the case where the last address we
	 _can_ disassemble is ADDR, and the case where the disassembly
	 just happens to stop at ADDR, for this reason we increase
	 MAX_LINES by one.  */
      max_lines++;

      /* When we disassemble a series of instructions this will hold the
	 address of the last instruction disassembled.  */
      CORE_ADDR last_addr;

      /* And this will hold the address of the next instruction that would
	 have been disassembled.  */
      CORE_ADDR next_addr;

      /* As we search backward if we find an address that looks like a
	 promising starting point then we record it in this structure.  If
	 the next address we try is not a suitable starting point then we
	 will fall back to the address held here.  */
      std::optional<CORE_ADDR> possible_new_low;

      /* The previous value of NEW_LOW so we know if the new value is
	 different or not.  */
      CORE_ADDR prev_low;

      do
	{
	  /* Find an address from which we can start disassembling.  */
	  prev_low = new_low;
	  new_low = tui_find_backward_disassembly_start_address (new_low);

	  /* Disassemble forward.  */
	  next_addr = tui_disassemble (gdbarch, asm_lines, new_low, max_lines);
	  if (asm_lines.empty ())
	    break;
	  last_addr = asm_lines.back ().addr;

	  /* If disassembling from the current value of NEW_LOW reached PC
	     (or went past it) then this would do as a starting point if we
	     can't find anything better, so remember it.  */
	  if (last_addr >= pc && new_low != prev_low
	      && asm_lines.size () >= max_lines)
	    possible_new_low.emplace (new_low);

	  /* Continue searching until we find a value of NEW_LOW from which
	     disassembling MAX_LINES instructions doesn't reach PC.  We
	     know this means we can find the required number of previous
	     instructions then.  */
	}
      while ((last_addr > pc
	      || (last_addr == pc && asm_lines.size () < max_lines))
	     && new_low != prev_low);

      /* If we failed to disassemble the required number of lines, try to fall
	 back to a previous possible start address in POSSIBLE_NEW_LOW.  */
      if (asm_lines.size () < max_lines)
	{
	  if (!possible_new_low.has_value ())
	    return new_low;

	  /* Take the best possible match we have.  */
	  new_low = *possible_new_low;
	  next_addr = tui_disassemble (gdbarch, asm_lines, new_low, max_lines);
	}

      /* The following walk forward assumes that ASM_LINES contains exactly
	 MAX_LINES entries.  */
      gdb_assert (asm_lines.size () == max_lines);

      /* Scan forward disassembling one instruction at a time until
	 the last visible instruction of the window matches the pc.
	 We keep the disassembled instructions in the 'lines' window
	 and shift it downward (increasing its addresses).  */
      int pos = max_lines - 1;
      last_addr = asm_lines.back ().addr;
      if (last_addr < pc)
	do
	  {
	    pos++;
	    if (pos >= max_lines)
	      pos = 0;

	    CORE_ADDR old_next_addr = next_addr;
	    std::vector<tui_asm_line> single_asm_line;
	    next_addr = tui_disassemble (gdbarch, single_asm_line,
					 next_addr, 1);
	    /* If there are some problems while disassembling exit.  */
	    if (next_addr <= old_next_addr)
	      return pc;
	    gdb_assert (single_asm_line.size () == 1);
	    asm_lines[pos] = single_asm_line[0];
	  } while (next_addr <= pc);
      pos++;
      if (pos >= max_lines)
	 pos = 0;
      new_low = asm_lines[pos].addr;

      /* When scrolling backward the addresses should move backward, or at
	 the very least stay the same if we are at the first address that
	 can be disassembled.  */
      gdb_assert (new_low <= pc);
    }
  return new_low;
}

/* Return the column at which instructions start when the longest
   address and label takes ADDR_SIZE columns.  */

static size_t
tui_insn_column (size_t addr_size)
{
  size_t tab_len = tui_tab_width;

  return (1 + addr_size / tab_len) * tab_len;
}

/* A symbol name is not made shorter than this many characters for
   the sake of the window.  Less than this says too little about the
   function, and the line is better left to run off the edge of the
   window.  */

constexpr int tui_min_name_length = 8;

/* Pick the column at which the instructions start in a window with
   room for WIDTH columns, when not everything fits.  All the columns
   are multiples of TAB_LEN.

   MIN_COLUMN is the first column the instructions can start at, with
   the symbol names in the labels as short as they can get, and
   LABEL_COLUMN is the column they start at with the labels as they
   are.  MAX_INSN_WIDTH is the number of columns to keep free for the
   instructions, see tui_wanted_insn_width.  */

static int
tui_choose_insn_column (int width, int tab_len, int min_column,
			int label_column, int max_insn_width)
{
  /* An instruction that can be seen in full is never cut off to show
     more of a label.  The labels get the columns that are left.  */
  int column = std::min (label_column,
			 (width - max_insn_width) / tab_len * tab_len);

  return std::clamp (column, min_column,
		     std::max (label_column, min_column));
}

/* Return the columns the label of LINE takes apart from its symbol
   name.  */

static int
tui_label_chrome (const tui_asm_line &line)
{
  return (int) line.addr_size - line.addr_name_columns;
}

/* Return the size of the longest address and label in ASM_LINES.  */

static size_t
tui_max_addr_size (const std::vector<tui_asm_line> &asm_lines)
{
  size_t max_addr_size = 0;

  for (const tui_asm_line &line : asm_lines)
    max_addr_size = std::max (max_addr_size, line.addr_size);
  return max_addr_size;
}

/* Return the longest the symbol names in the labels of ASM_LINES can
   be for the instructions to start at COLUMN, or INT_MAX if they are
   short enough as they are.  */

static int
tui_label_name_limit (const std::vector<tui_asm_line> &asm_lines, int column)
{
  int limit = INT_MAX;

  for (const tui_asm_line &line : asm_lines)
    {
      /* The labels are in the columns before COLUMN, with a space
	 after them.  */
      int room = column - 1 - tui_label_chrome (line);
      if (line.addr_name_columns > room)
	limit = std::min (limit, room);
    }
  return limit;
}

/* An instruction that is too wide to be shown in full, however short
   the labels get, is still shown up to this many columns if the
   labels allow it.  That is enough for the mnemonic and the start of
   the operands.  */

constexpr int tui_min_insn_columns = 16;

/* Return the number of columns to keep free for the instructions of
   ASM_LINES in a window with room for WIDTH columns, where the
   instructions cannot start before MIN_COLUMN.

   This is the width of the widest instruction that can be shown in
   full.  An instruction that cannot is left to run off the edge of
   the window, rather than have it take columns from the labels of
   the lines that do fit, but it counts for tui_min_insn_columns, so
   that no line is left without the start of its instruction.  */

static int
tui_wanted_insn_width (const std::vector<tui_asm_line> &asm_lines,
		       int width, int min_column)
{
  int wanted = 0;

  for (const tui_asm_line &line : asm_lines)
    {
      int insn_width = line.insn_width;

      if (min_column + insn_width > width)
	insn_width = std::min (insn_width, tui_min_insn_columns);
      wanted = std::max (wanted, insn_width);
    }
  return wanted;
}

/* ASM_LINES is about to be shown in a window with room for WIDTH
   columns, and some of its lines are too long for that.  Shorten the
   symbol names in the labels of ASM_LINES so that as many
   instructions as possible can be seen, and return the size of the
   longest address and label that results.  */

static size_t
tui_shorten_asm_lines (struct gdbarch *gdbarch,
		       std::vector<tui_asm_line> &asm_lines, int width)
{
  /* The caller checked that this is less than WIDTH.  */
  int tab_len = tui_tab_width;

  /* The columns can only be worked out for plain text, see
     tui_plain_text_p.  Leave the lines as they are otherwise.  */
  for (const tui_asm_line &line : asm_lines)
    if (!line.addr_plain)
      return tui_max_addr_size (asm_lines);

  string_file out = tui_disasm_buffer ();

  /* Print the labels again with their names as short as they can
     get.  How short that is cannot be told without doing it: dropping
     a scope from a C++ name can leave fewer characters than the
     limit.  */
  std::vector<tui_asm_line> shortest = asm_lines;
  for (tui_asm_line &line : shortest)
    if (line.addr_name_length > tui_min_name_length)
      tui_format_address (gdbarch, &line, out, tui_min_name_length);

  /* Replace the labels in ASM_LINES with those, and return the size
     of the longest one.  */
  auto use_shortest = [&] ()
    {
      for (size_t i = 0; i < asm_lines.size (); ++i)
	{
	  asm_lines[i].addr_string = std::move (shortest[i].addr_string);
	  asm_lines[i].addr_size = shortest[i].addr_size;
	  asm_lines[i].addr_name_columns = shortest[i].addr_name_columns;
	  asm_lines[i].addr_name_length = shortest[i].addr_name_length;
	}
      return tui_max_addr_size (asm_lines);
    };

  /* The instructions cannot start before this column.  */
  int min_column = tui_insn_column (tui_max_addr_size (shortest));

  int max_insn_width = tui_wanted_insn_width (asm_lines, width, min_column);

  int column
    = tui_choose_insn_column (width, tab_len, min_column,
			      tui_insn_column (tui_max_addr_size (asm_lines)),
			      max_insn_width);

  /* Use all the columns up to that one.  The labels all get the same
     limit, so one function has one name in every line.  */
  int label_limit = std::max (tui_label_name_limit (asm_lines, column),
			      tui_min_name_length);
  for (tui_asm_line &line : asm_lines)
    if (line.addr_name_length > label_limit)
      tui_format_address (gdbarch, &line, out, label_limit);

  /* The labels are in the columns before COLUMN, with a space after
     them.  If they are not after all, use the shortest labels, which
     have been measured.  */
  size_t addr_size = tui_max_addr_size (asm_lines);
  if ((int) addr_size <= column - 1)
    return addr_size;

  return use_shortest ();
}

/* Function to set the disassembly window's content.  */
bool
tui_disasm_window::set_contents (struct gdbarch *arch,
				 const struct symtab_and_line &sal)
{
  int i;
  int max_lines;
  CORE_ADDR cur_pc;
  int insn_pos;

  CORE_ADDR pc = sal.pc;
  if (pc == 0)
    return false;

  m_gdbarch = arch;
  m_start_line_or_addr.loa = LOA_ADDRESS;
  m_start_line_or_addr.u.addr = pc;
  cur_pc = tui_location.addr ();

  /* Window size, excluding highlight box.  */
  max_lines = height - box_size ();

  /* Get temporary table that will hold all strings (addr & insn).  */
  std::vector<tui_asm_line> asm_lines;
  size_t addr_size = 0;
  tui_disassemble (m_gdbarch, asm_lines, pc, max_lines, &addr_size);

  /* Align instructions to the same column.  */
  insn_pos = tui_insn_column (addr_size);

  /* A long symbol name can push the instructions out of the window,
     or take up so much of a line that the instruction is cut off.  If
     that happened, shorten the names to fit the window.  There is
     nothing to be done in a window narrower than a tab stop.  */
  int width = view_width ();
  if (width > 0
      && tui_tab_width < (unsigned int) width
      && std::any_of (asm_lines.begin (), asm_lines.end (),
		      [=] (const tui_asm_line &line)
			{
			  return insn_pos + line.insn_width > width;
			}))
    {
      addr_size = tui_shorten_asm_lines (m_gdbarch, asm_lines, width);
      insn_pos = tui_insn_column (addr_size);
    }

  /* Now construct each line.  */
  m_content.resize (max_lines);
  m_max_length = -1;
  for (i = 0; i < max_lines; i++)
    {
      tui_source_element *src = &m_content[i];

      std::string line;
      CORE_ADDR addr;

      if (i < asm_lines.size ())
	{
	  line
	    = (asm_lines[i].addr_string
	       + n_spaces (insn_pos - asm_lines[i].addr_size)
	       + asm_lines[i].insn);
	  addr = asm_lines[i].addr;
	}
      else
	{
	  line = "";
	  addr = 0;
	}

      const char *ptr = line.c_str ();
      int line_len;
      src->line = tui_copy_source_line (&ptr, &line_len);
      m_max_length = std::max (m_max_length, line_len);

      src->line_or_addr.loa = LOA_ADDRESS;
      src->line_or_addr.u.addr = addr;
      src->is_exec_point = (addr == cur_pc && line.size () > 0);
    }
  return true;
}


void
tui_get_begin_asm_address (struct gdbarch **gdbarch_p, CORE_ADDR *addr_p)
{
  struct gdbarch *gdbarch = get_current_arch ();
  CORE_ADDR addr = 0;

  if (tui_location.addr () == 0)
    {
      if (current_program_space->has_full_symbols ()
	  || current_program_space->has_partial_symbols ())
	{
	  set_default_source_symtab_and_line ();
	  symtab_and_line sal
	    = get_current_source_symtab_and_line (current_program_space);

	  if (sal.symtab != nullptr)
	    find_pc_for_line (sal.symtab, sal.line, &addr);
	}

      if (addr == 0)
	{
	  bound_minimal_symbol main_symbol
	    = lookup_minimal_symbol (current_program_space, main_name ());
	  if (main_symbol.minsym != nullptr)
	    {
	      addr = main_symbol.value_address ();
	      addr = gdbarch_convert_from_func_ptr_addr
		       (gdbarch, addr, current_inferior ()->top_target ());
	    }
	}
    }
  else				/* The target is executing.  */
    {
      gdbarch = tui_location.gdbarch ();
      addr = tui_location.addr ();
    }

  *gdbarch_p = gdbarch;
  *addr_p = addr;
}

/* Determine what the low address will be to display in the TUI's
   disassembly window.  This may or may not be the same as the low
   address input.  */
CORE_ADDR
tui_get_low_disassembly_address (struct gdbarch *gdbarch,
				 CORE_ADDR low, CORE_ADDR pc)
{
  int pos;

  /* Determine where to start the disassembly so that the pc is about
     in the middle of the viewport.  */
  if (tui_disasm_win () != nullptr)
    pos = tui_disasm_win ()->height;
  else if (tui_cmd_win () == nullptr)
    pos = tui_term_height () / 2 - 2;
  else
    pos = tui_term_height () - tui_cmd_win ()->height - 2;
  pos = (pos - 2) / 2;

  pc = tui_find_disassembly_address (gdbarch, pc, -pos);

  if (pc < low)
    pc = low;
  return pc;
}

/* Scroll the disassembly forward or backward vertically.  */
void
tui_disasm_window::do_scroll_vertical (int num_to_scroll)
{
  if (!m_content.empty ())
    {
      CORE_ADDR pc;

      pc = m_start_line_or_addr.u.addr;

      symtab_and_line sal {};
      sal.pspace = current_program_space;
      sal.pc = tui_find_disassembly_address (m_gdbarch, pc, num_to_scroll);
      update_source_window_as_is (m_gdbarch, sal);
    }
}

bool
tui_disasm_window::location_matches_p (struct bp_location *loc, int line_no)
{
  return (m_content[line_no].line_or_addr.loa == LOA_ADDRESS
	  && m_content[line_no].line_or_addr.u.addr == loc->address);
}

bool
tui_disasm_window::addr_is_displayed (CORE_ADDR addr) const
{
  if (m_content.size () < SCROLL_THRESHOLD)
    return false;

  for (size_t i = 0; i < m_content.size () - SCROLL_THRESHOLD; ++i)
    {
      if (m_content[i].line_or_addr.loa == LOA_ADDRESS
	  && m_content[i].line_or_addr.u.addr == addr)
	return true;
    }

  return false;
}

void
tui_disasm_window::maybe_update (struct gdbarch *gdbarch, symtab_and_line sal)
{
  CORE_ADDR low;

  if (find_pc_partial_function (sal.pc, NULL, &low, NULL) == 0)
    {
      /* There is no symbol available for current PC.  There is no
	 safe way how to "disassemble backwards".  */
      low = sal.pc;
    }
  else
    low = tui_get_low_disassembly_address (gdbarch, low, sal.pc);

  struct tui_line_or_address a;

  a.loa = LOA_ADDRESS;
  a.u.addr = low;
  if (!addr_is_displayed (sal.pc))
    {
      sal.pc = low;
      update_source_window (gdbarch, sal);
    }
  else
    {
      a.u.addr = sal.pc;
      set_is_exec_point_at (a);
    }
}

void
tui_disasm_window::display_start_addr (struct gdbarch **gdbarch_p,
				       CORE_ADDR *addr_p)
{
  *gdbarch_p = m_gdbarch;
  *addr_p = m_start_line_or_addr.u.addr;
}

#if GDB_SELF_TEST
namespace selftests {
namespace tui {
namespace disasm {

static void
run_tests ()
{
  if (current_inferior () != nullptr)
    {
      gdbarch *gdbarch = current_inferior ()->arch ();

      /* Check that tui_find_disassembly_address robustly handles the case of
	 being passed a PC for which gdb_print_insn throws a MEMORY_ERROR.  */
      SELF_CHECK (tui_find_disassembly_address (gdbarch, 0, 1) == 0);
      SELF_CHECK (tui_find_disassembly_address (gdbarch, 0, -1) == 0);
    }

  /* Labels that fit are left alone.  */
  SELF_CHECK (tui_choose_insn_column (78, 8, 16, 24, 30) == 24);

  /* Long labels get the columns the instructions leave.  */
  SELF_CHECK (tui_choose_insn_column (78, 8, 32, 200, 26) == 48);

  /* An instruction that fits at an earlier column is not cut off for
     the sake of the labels.  */
  SELF_CHECK (tui_choose_insn_column (115, 8, 32, 96, 65) == 48);

  /* When the labels can get shorter than expected, so that the
     instructions can start at column 24, a 36 column instruction
     fits in a 60 column window, and it decides the column.  */
  SELF_CHECK (tui_choose_insn_column (60, 8, 24, 200, 36) == 24);

  {
    std::vector<tui_asm_line> labels (2);
    labels[0].addr_size = 27;
    labels[0].addr_name_columns = 3;
    labels[0].addr_name_length = 3;
    labels[1].addr_size = 92;
    labels[1].addr_name_columns = 80;
    labels[1].addr_name_length = 80;
    SELF_CHECK (tui_max_addr_size (labels) == 92);

    /* The second label has 12 columns apart from its name.  */
    SELF_CHECK (tui_label_name_limit (labels, 32) == 19);
    SELF_CHECK (tui_label_name_limit (labels, 48) == 35);
    SELF_CHECK (tui_label_name_limit (labels, 96) == INT_MAX);
  }

  /* Only printable ASCII text has one column for each byte.  */
  SELF_CHECK (tui_plain_text_p ("0x1129 <name+4 at a b.c:7>", false));
  SELF_CHECK (tui_plain_text_p ("\033[34m0x1129\033[m <name+4>", true));
  SELF_CHECK (!tui_plain_text_p ("\033[34m0x1129\033[m <name+4>", false));
  SELF_CHECK (!tui_plain_text_p ("0x1129 <name\033+4>", true));
  SELF_CHECK (!tui_plain_text_p ("0x1129 <name+4 at a\tb.c:7>", true));
  SELF_CHECK (!tui_plain_text_p ("0x1129 <name+4 at a\rb.c:7>", true));
  SELF_CHECK (!tui_plain_text_p ("0x1129 <abc\303\251+4>", true));
  SELF_CHECK (!tui_plain_text_p ("0x1129 <name\177+4>", true));

  /* Nothing fits: the labels get as short as they can.  */
  SELF_CHECK (tui_choose_insn_column (20, 8, 32, 200, 0) == 32);
  SELF_CHECK (tui_choose_insn_column (40, 8, 32, 200, 11) == 32);

  {
    std::vector<tui_asm_line> insns (2);
    insns[0].insn_width = 11;
    insns[1].insn_width = 55;

    /* Both fit, and the widest one counts.  */
    SELF_CHECK (tui_wanted_insn_width (insns, 100, 32) == 55);

    /* The second does not fit, but keeps room for its start.  */
    SELF_CHECK (tui_wanted_insn_width (insns, 80, 32) == 16);

    /* Neither fits.  A short instruction does not need more room
       than it has columns.  */
    SELF_CHECK (tui_wanted_insn_width (insns, 40, 32) == 16);
    insns.pop_back ();
    SELF_CHECK (tui_wanted_insn_width (insns, 40, 32) == 11);

    /* With that, the instruction starts inside a 40 column window
       rather than at its right edge.  */
    SELF_CHECK (tui_choose_insn_column (40, 8, 32, 200, 11) < 40);
  }
}

} /* namespace disasm */
} /* namespace tui */
} /* namespace selftests */
#endif /* GDB_SELF_TEST */

INIT_GDB_FILE (tui_disasm)
{
#if GDB_SELF_TEST
  selftests::register_test ("tui-disasm", selftests::tui::disasm::run_tests);
#endif
}
