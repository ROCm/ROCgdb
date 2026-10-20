/* PDB symbol reader.

   Copyright (C) 2026 Free Software Foundation, Inc.
   Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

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

/* Read module/global symbols and provide computed variable locations.

   References:
     - microsoft-pdb cvinfo.h: https://github.com/microsoft/microsoft-pdb  */

#include "symtab.h"
#include "ax-gdb.h"
#include "gdbtypes.h"
#include "objfiles.h"
#include "buildsym.h"
#include "complaints.h"
#include "block.h"
#include "pdb/pdb-internal.h"
#include "frame.h"
#include "inferior.h"
#include "target.h"
#include "value.h"
#include "top.h"
#include "gdbarch.h"
#include "gdbcore.h"
#include "event-top.h"
#include "symfile.h"
#include "gdbsupport/scoped_restore.h"

#include <string.h>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include "gdbsupport/selftest.h"

namespace pdb
{

/* Parser for a CodeView symbol stream.  */

class pdb_sym_parser
{
public:
  pdb_sym_parser (pdb_per_objfile *pdb_, buildsym_compunit *cu_,
		  pdb_sym_flags flags_, pdb_range_pair_vec *func_ranges_,
		  enum language lang_,
		  pdb_symbol_lines *sym_lines_ = nullptr)
    : m_pdb (pdb_),
      m_cu (cu_),
      flags (flags_),
      m_func_ranges (func_ranges_),
      m_lang (lang_),
      m_sym_lines (sym_lines_)
  {
    reset_frame_regs ();
  }

  /* Initialize the frame base registers for a new procedure to the
     architecture's default (RSP on amd64).  S_FRAMEPROC can override
     the bases for locals and parameters independently.  A procedure
     without S_FRAMEPROC must not inherit the preceding procedure's
     frame registers.  */

  void reset_frame_regs ()
  {
    gdbarch *gdbarch = m_pdb->objfile->arch ();
    cur_frame_gdb_regnum = gdbarch_codeview_default_frame_regnum_p (gdbarch)
			     ? gdbarch_codeview_default_frame_regnum (gdbarch)
			     : -1;
    cur_param_frame_gdb_regnum = cur_frame_gdb_regnum;
  }

  DISABLE_COPY_AND_ASSIGN (pdb_sym_parser);

  /* Local-frame register, also used to resolve CV_REG_VFRAME.  */
  int cur_frame_gdb_regnum = -1;

  /* Parameter-frame register from S_FRAMEPROC.  */
  int cur_param_frame_gdb_regnum = -1;

  /* Select the frame register for SYM's parameter or local location.  */

  int frame_regnum_for (const symbol *sym) const
  {
    return (sym != nullptr && sym->is_argument ())
	     ? cur_param_frame_gdb_regnum
	     : cur_frame_gdb_regnum;
  }

  enum language lang () const
  {
    return m_lang;
  }

  /* Give the function FUNC, whose code starts at ENTRY_PC, the symtab of
     its source file once the compunit is built; see pdb_symbol_lines.  */
  void queue_function_file (symbol *func, CORE_ADDR entry_pc)
  {
    if (m_sym_lines == nullptr)
      return;
    auto it = m_sym_lines->at_pc.find (entry_pc);
    if (it == m_sym_lines->at_pc.end ())
      return;
    m_sym_lines->to_apply.push_back ({ func, it->second->name });
  }

  /* CodeView record handlers.  */
  void handle_func_sym (gdb_byte *rec_data, uint16_t rectype);
  void handle_pub_sym (gdb_byte *rec_data, uint16_t rectype);
  void handle_var_sym (gdb_byte *rec_data, uint16_t rectype,
		       const char *alias = nullptr);
  void handle_local_sym (gdb_byte *rec_data, uint16_t rectype);
  void handle_regrel_sym (gdb_byte *rec_data, uint16_t rectype);
  void handle_register_sym (gdb_byte *rec_data, uint16_t rectype);
  void handle_const_sym (gdb_byte *rec_data, uint16_t rectype,
			 uint16_t reclen);
  void handle_label_sym (gdb_byte *rec_data, uint16_t rectype);
  void handle_block_sym (gdb_byte *rec_data, uint16_t rectype);
  void handle_thunk_sym (gdb_byte *rec_data, uint16_t rectype);
  void handle_scope_end_sym (gdb_byte *rec_data, uint16_t rectype);
  void push_empty_scope ();
  void handle_defrange_regrel (gdb_byte *rec_data, uint16_t reclen);
  void handle_defrange_reg (gdb_byte *rec_data, uint16_t reclen);
  void handle_defrange_fprel (gdb_byte *rec_data, uint16_t reclen);
  void handle_defrange_fprel_fullscope (gdb_byte *rec_data);
  void handle_procref_sym (gdb_byte *rec_data, uint16_t rectype);
  void handle_dataref_sym (gdb_byte *rec_data, uint16_t rectype);
  void handle_frameproc_sym (gdb_byte *rec_data);

  /* End the current S_LOCAL/S_DEFRANGE sequence.  */

  void clear_last_local ()
  {
    m_last_local = nullptr;
  }

  /* True when an S_LOCAL named NAME was already read in the current
     scope.  MSVC emits both S_LOCAL+S_DEFRANGE* and the legacy
     S_REGREL32 / S_REGISTER for the same variable; the S_LOCAL+DEFRANGE
     location is strictly more precise, so the legacy record is skipped when
     an S_LOCAL of the same name exists.  */
  bool local_already_defined (const char *name)
  {
    return (name != nullptr && !m_scope_stack.empty ()
	    && m_scope_stack.back ().local_names.count (name) != 0);
  }

  /* Expose open scopes for end-of-stream recovery.  */
  pdb_scope_stack &scope_stack ()
  {
    return m_scope_stack;
  }

private:

  pdb_per_objfile *m_pdb;
  buildsym_compunit *m_cu;
  pdb_sym_flags flags;
  pdb_range_pair_vec *m_func_ranges;
  enum language m_lang;

  /* The module's C13 line table: line rows by address, and the symbols
     waiting to be given their source file and line once the compunit is
     built.  Null when the records are only dumped.  */
  pdb_symbol_lines *m_sym_lines = nullptr;

  pdb_scope_stack m_scope_stack;
  symbol *m_last_local = nullptr;
  int m_remaining_params = 0;
};

/* There are about 200 different symbol types in microsoft-pdb cvinfo.h.
   Below are the supported record types.  */

/* S_GPROC32 / S_LPROC32 - Global/local functions [cvinfo.h: PROCSYM32]
       uint32_t pParent
       uint32_t pEnd
       uint32_t pNext
       uint32_t len          procedure code size
       uint32_t DbgStart
       uint32_t DbgEnd
       uint32_t typind       type index
       uint32_t off          offset in section
       uint16_t seg          section number
       uint8_t  flags
       char     name[]  */
inline constexpr auto PDB_SYMBOL_FUNC_TYPE_OFFS = 24;
inline constexpr auto PDB_SYMBOL_FUNC_CODE_SIZE_OFFS = 12;
/* Offset of the first instruction after the prologue, relative to the
   procedure start.  */
inline constexpr auto PDB_SYMBOL_FUNC_DBGSTART_OFFS = 16;
inline constexpr auto PDB_SYMBOL_FUNC_SECTION_OFFS_OFFS = 28;
inline constexpr auto PDB_SYMBOL_FUNC_SECTION_NUM_OFFS = 32;
inline constexpr auto PDB_SYMBOL_FUNC_FLAGS_OFFS = 34;

/* CV_PROCFLAGS bit for a procedure that does not return.  */
inline constexpr uint8_t CV_PFLAG_NEVER = 0x08;

/* S_GDATA32 / S_LDATA32 - Global/local data/variable [cvinfo.h: DATASYM32]
   S_GTHREAD32 / S_LTHREAD32 - Thread-local variable [cvinfo.h: THREADSYM32]
       uint32_t typind      TPI type index
       uint32_t offset      offset within section
       uint16_t segment     section number
       char     name[]
   A thread-local variable's section is the image's .tls template, and its
   offset is also its offset in each thread's copy of that template.  */
inline constexpr auto PDB_SYMBOL_VAR_TYPE_OFFS = 0;
inline constexpr auto PDB_SYMBOL_VAR_SECTION_OFFS_OFFS = 4;
inline constexpr auto PDB_SYMBOL_VAR_SECTION_NUM_OFFS = 8;

/* S_PUB32 - Public symbol (name + address, no type info) [cvinfo.h: PUBSYM32]
       uint32_t flags       public flags
       uint32_t offset      offset within section
       uint16_t segment     section number
       char     name[]  */
inline constexpr auto PDB_SYMBOL_PUB_FLAGS_OFFS = 0;
inline constexpr auto PDB_SYMBOL_PUB_SECT_OFFS_OFFS = 4;
inline constexpr auto PDB_SYMBOL_PUB_SECT_NUM_OFFS = 8;
inline constexpr auto PDB_SYMBOL_PUB_NAME_OFFS = 10;

/* S_PUB32 flag bits (CV_PUBSYMFLAGS in cvinfo.h).  */
inline constexpr uint32_t CV_PUBSYMFLAGS_FUNCTION = 0x02;

/* S_LOCAL - Local variable [cvinfo.h: LOCALSYM]
      uint32_t typind       TPI type index
      uint16_t flags        CV_LVARFLAGS bitfield (param, optimized out, etc.)
      char     name[]  */
inline constexpr auto PDB_SYMBOL_LOCAL_TYPE_OFFS = 0;
inline constexpr auto PDB_SYMBOL_LOCAL_FLAGS_OFFS = 4;
inline constexpr auto PDB_SYMBOL_LOCAL_NAME_OFFS = 6;

/* CV_LVARFLAGS bitfield (S_LOCAL flags field)  [cvinfo.h: CV_LVARFLAGS].  */
/* Variable is a parameter.  */
inline constexpr auto CV_LVARFLAG_IS_PARAM = 0x0001;
/* Variable optimized out.  */
inline constexpr auto CV_LVARFLAG_OPT_OUT = 0x0100;

/*  S_BLOCK32 - Block scope marker [cvinfo.h: BLOCKSYM32]
       uint32_t pParent    offset to parent scope record
       uint32_t pEnd       offset to S_END record for this block
       uint32_t len        length of code in bytes
       uint32_t offs       offset within section
       uint16_t seg        section number
       char     name[]  */
inline constexpr auto PDB_SYMBOL_BLOCK_CODE_SIZE_OFFS = 8;
inline constexpr auto PDB_SYMBOL_BLOCK_SECTION_OFFS_OFFS = 12;
inline constexpr auto PDB_SYMBOL_BLOCK_SECTION_NUM_OFFS = 16;
inline constexpr auto PDB_SYMBOL_BLOCK_NAME_OFFS = 18;

/*  S_REGISTER - Register variable [cvinfo.h: REGSYM]
       uint32_t typind     TPI type index
       uint16_t reg        CV register
       char     name[]  */
inline constexpr auto PDB_SYMBOL_REG_TYPE_OFFS = 0;
inline constexpr auto PDB_SYMBOL_REG_REG_OFFS = 4;
inline constexpr auto PDB_SYMBOL_REG_NAME_OFFS = 6;

/*   S_REGREL32 record layout [cvinfo.h: REGREL32]
       uint32_t off        offset from register
       uint32_t typind     TPI type index
       uint16_t reg        CV register ID
       char     name[]  */
inline constexpr auto PDB_SYMBOL_REGREL_OFFS_OFFS = 0;
inline constexpr auto PDB_SYMBOL_REGREL_TYPE_OFFS = 4;
inline constexpr auto PDB_SYMBOL_REGREL_REG_OFFS = 8;
inline constexpr auto PDB_SYMBOL_REGREL_NAME_OFFS = 10;

/*   S_CONSTANT - Constant value.  [cvinfo.h: CONSTSYM]
       uint32_t typind      TPI type index
       uint16_t value       numeric leaf containing value
       char     name[]  */
inline constexpr auto PDB_SYMBOL_CONST_TYPE_OFFS = 0;

/*  S_LABEL32 - Code label [cvinfo.h: LABELSYM32]
       uint32_t offs        offset within section
       uint16_t seg         section number
       uint8_t  flags       CV_PROCFLAGS
       char     name[]  */
inline constexpr auto PDB_SYMBOL_LABEL_OFFS_OFFS = 0;
inline constexpr auto PDB_SYMBOL_LABEL_SEG_OFFS = 4;
inline constexpr auto PDB_SYMBOL_LABEL_NAME_OFFS = 7;

/*  S_FRAMEPROC - Frame procedure info [cvinfo.h: FRAMEPROCSYM]
       uint32_t cbFrame        count of bytes of total frame of procedure
       uint32_t cbPad          count of bytes of padding in the frame
       uint32_t offPad         offset (FP relative) to padding start
       uint32_t cbSaveRegs     count of bytes of callee save registers
       uint32_t offExHdlr      offset of exception handler
       uint16_t sectExHdlr     section id of exception handler
       uint32_t flags          bit fields:
	       bits 14-15 = encodedLocalBasePointer
			      (0=none, 1=RSP, 2=RBP, 3=R13)
	       bits 16-17 = encodedParamBasePointer, same encoding
   The reader uses three of these fields.  cbFrame tells whether the
   procedure has a frame at all.  encodedLocalBasePointer names the
   register that frame-relative locals are counted from, and
   encodedParamBasePointer the register for parameters.  */
inline constexpr auto PDB_SYMBOL_FRAMEPROC_FRAME_SIZE_OFFS = 0;
inline constexpr auto PDB_SYMBOL_FRAMEPROC_FLAGS_OFFS = 22;
inline constexpr auto PDB_FRAMEPROC_LOCAL_BP_SHIFT = 14;
inline constexpr auto PDB_FRAMEPROC_PARAM_BP_SHIFT = 16;
inline constexpr auto PDB_FRAMEPROC_BP_MASK = 0x3;

/* S_THUNK32 - Thunk record for indirect calls [cvinfo.h: THUNKSYM32]
       uint32_t pParent    pointer to the parent
       uint32_t pEnd       pointer to this block's end
       uint32_t pNext      pointer to next symbol
       uint32_t off        offset within section
       uint16_t seg        section number
       uint16_t len        length of thunk
       uint8_t  ord        type of thunk
       char     name[]    */
inline constexpr auto PDB_SYMBOL_THUNK_SECTION_OFFS_OFFS = 12;
inline constexpr auto PDB_SYMBOL_THUNK_SECTION_NUM_OFFS = 16;
inline constexpr auto PDB_SYMBOL_THUNK_CODE_SIZE_OFFS = 18;
inline constexpr auto PDB_SYMBOL_THUNK_NAME_OFFS = 21;

/*  S_PROCREF / S_LPROCREF / S_DATAREF - Symbol reference [cvinfo.h: REFSYM2]
       uint32_t sumName     checksum of symbol name
       uint32_t ibSym       symbol offset in module stream
       uint16_t imod        module index
       char     name[]  */
inline constexpr auto PDB_SYMBOL_REF_SYM_OFFSET_OFFS = 4;

/*  S_DEFRANGE_REGISTER - S_LOCAL reg location [cvinfo.h: DEFRANGESYMREGISTER]
       uint16_t reg        CV register ID
       uint16_t attr       attributes
       Followed by variable-length range and gap record.  */
inline constexpr auto PDB_SYMBOL_DEFRANGE_REG_REG_OFFS = 0;
inline constexpr auto PDB_SYMBOL_DEFRANGE_REG_RANGE_OFFS = 4;
inline constexpr auto PDB_SYMBOL_DEFRANGE_REG_GAPS_OFFS = 12;

/*  S_DEFRANGE_REGISTER_REL - Register-relative location for S_LOCAL
       uint16_t reg        CV register ID
       uint16_t flags      bit 0 = spilledUdtMember, bits 4-15 = offsetParent
       int32_t  off        offset from register
       Followed by variable-length range and gap records.  */
inline constexpr auto PDB_SYMBOL_DEFRANGE_REGREL_REG_OFFS = 0;
inline constexpr auto PDB_SYMBOL_DEFRANGE_REGREL_FLAGS_OFFS = 2;
inline constexpr auto PDB_SYMBOL_DEFRANGE_REGREL_OFFSET_OFFS = 4;
inline constexpr auto PDB_SYMBOL_DEFRANGE_REGREL_RANGE_OFFS = 8;
inline constexpr auto PDB_SYMBOL_DEFRANGE_REGREL_GAPS_OFFS = 16;
inline constexpr auto PDB_DEFRANGE_REGREL_SPILLED_MEMBER = 0x1;

/*  S_DEFRANGE_FRAMEPOINTER_REL - FP-relative location for S_LOCAL
       int32_t  off          offset from frame pointer
       uint32_t offStart     section-relative start PC
       uint16_t isectStart   section index
       uint16_t cbRange      byte length of range
       uint16_t gaps[]       variable-length gaps array  */
inline constexpr auto PDB_SYMBOL_DEFRANGE_FPREL_OFFSET_OFFS = 0;
inline constexpr auto PDB_SYMBOL_DEFRANGE_FPREL_OFFSTART_OFFS = 4;
inline constexpr auto PDB_SYMBOL_DEFRANGE_FPREL_GAPS_OFFS = 12;

/* S_DEFRANGE* address range [cvinfo.h: CV_lvar_addr_range]
       uint32_t offStart       section-relative start offset
       uint16_t isectStart     section index
       uint16_t cbRange        byte length of range  */
inline constexpr auto CV_RANGE_OFF_START_OFFS = 0;
inline constexpr auto CV_RANGE_ISECT_OFFS = 4;
inline constexpr auto CV_RANGE_CBRANGE_OFFS = 6;

/*  S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE - FP-relative, entire function
       int32_t  offs          offset from frame pointer  */
inline constexpr auto PDB_SYMBOL_DEFRANGE_FPREL_FULLSCOPE_OFFSET_OFFS = 0;

/* The offsets of the names of records the reader does not read.  The dump
   prints their names.  */

/* S_OBJNAME: sig(4) name(...)    [cvinfo.h: OBJNAMESYM].  */
inline constexpr auto PDB_SYMBOL_OBJNAME_NAME_OFFS = 4;

/* S_BPREL32: off(4) typind(4) name(...)   [cvinfo.h: BPRELSYM32].  */
inline constexpr auto PDB_SYMBOL_BPREL_NAME_OFFS = 8;

/* S_EXPORT: ordinal(2) flags(2) name(...)  [cvinfo.h: EXPORTSYM].  */
inline constexpr auto PDB_SYMBOL_EXPORT_NAME_OFFS = 4;

/* S_SECTION: sectnum(2) align(1) pad(1) rva(4) len(4) chars(4) name().  */
inline constexpr auto PDB_SYMBOL_SECTION_NAME_OFFS = 16;

/* S_COFFGROUP: len(4) chars(4) off(4) seg(2) name(...).  */
inline constexpr auto PDB_SYMBOL_COFFGROUP_NAME_OFFS = 14;

/* S_FILESTATIC: typind(4) modfileoffs(4) flags(2) name(...).  */
inline constexpr auto PDB_SYMBOL_FILESTATIC_NAME_OFFS = 10;

/* Virtual frame pointer (resolved via S_FRAMEPROC or FPO data).
   Shared across all CodeView architectures.  */
inline constexpr auto CV_REG_VFRAME = 30006;

/* Return the GDB register number of the CodeView register CV_REG, or -1
   when the architecture does not map it or has no CodeView mapping at all.
   The callers make a location in such a register unavailable, so one
   register the architecture does not know costs only that location.

   CodeView numbers registers for each architecture, and the architecture
   maps them through its gdbarch_codeview_reg_to_regnum method.
   CV_REG_VFRAME stands for the frame register of the procedure being read,
   which its S_FRAMEPROC gives.  The pdb_sym_parser that is reading
   (pdb->cur_parser) keeps that register up to date.  */

static int
cv_reg_to_gdb_regnum (pdb_per_objfile *pdb, uint16_t cv_reg)
{
  if (cv_reg == CV_REG_VFRAME)
    {
      gdb_assert (pdb->cur_parser != nullptr);
      return pdb->cur_parser->cur_frame_gdb_regnum;
    }

  gdbarch *gdbarch = pdb->objfile->arch ();
  if (!gdbarch_codeview_reg_to_regnum_p (gdbarch))
    return -1;

  return gdbarch_codeview_reg_to_regnum (gdbarch, cv_reg);
}

/* Return a value of the given type marked entirely unavailable.  */

static value *
value_unavailable (type *type)
{
  value *val = value::allocate (type);
  val->mark_bytes_unavailable (0, type->length ());
  return val;
}

/* See pdb-internal.h.  */

const pdb_loc_entry *
pdb_loclist_select (const pdb_loclist_baton *baton, CORE_ADDR pc,
		    bool *gapped)
{
  const pdb_loc_entry *found = nullptr;
  const pdb_loc_entry *full_scope = nullptr;

  *gapped = false;

  /* Use the full-scope location only outside all explicit ranges.
     Within a gap, another explicit range may provide a location at
     the same PC.  Otherwise the variable has no location there, even
     if a full-scope entry exists.  */

  for (auto *e = baton->entries; e != nullptr; e = e->next)
    {
      /* A full-scope location has no explicit address range.  */
      if (e->is_full_scope)
	{
	  if (full_scope == nullptr)
	    full_scope = e;

	  continue;
	}

      /* The entry holds linked addresses; bring it to where the section
	 was loaded before comparing.  */
      CORE_ADDR reloc = baton->pdb->section_reloc (e->section);

      if (pc < e->start + reloc || pc >= e->end + reloc)
	continue;

      /* Check gaps.  */
      bool in_gap = false;
      for (int i = 0; i < e->num_gaps; i++)
	{
	  if (pc >= e->gaps[i].start + reloc && pc < e->gaps[i].end + reloc)
	    {
	      in_gap = true;
	      break;
	    }
	}

      if (in_gap)
	{
	  *gapped = true;
	  continue;
	}

      found = e;
    }

  if (found != nullptr)
    return found;

  return *gapped ? nullptr : full_scope;
}

/* Mark values of PDB locals and parameters as frame-scoped so that
   watchpoints remain associated with the correct invocation.  */

static value *
pdb_frame_scoped (value *v)
{
  v->set_scope (v->scope () | LOCATION_SCOPE_FRAME);
  return v;
}

/* symbol_computed_ops: read a variable described by a pdb_loclist_baton.
   Walks the parsed location entries to find the one matching current PC.  */

static value *
pdb_loclist_read_variable (symbol *symbol, const frame_info_ptr &frame)
{
  gdb_assert (symbol != nullptr);

  auto *baton = (pdb_loclist_baton *) SYMBOL_LOCATION_BATON (symbol);

  if (baton == nullptr || baton->entries == nullptr)
    return pdb_frame_scoped (value::allocate_optimized_out (symbol->type ()));

  /* GDB asks with no frame to learn whether one is needed.  Answering from
     the selected frame says none is, and the read that follows then loses
     the frame the caller meant.  */
  if (frame == nullptr)
    throw_error (DWARF2_FRAME_CONTEXT_MISSING,
		 _("No frame selected for PDB location of \"%s\"."),
		 symbol->natural_name ());

  frame_info_ptr frame_info = frame;

  CORE_ADDR pc = get_frame_address_in_block (frame_info);
  bool gapped;
  const pdb_loc_entry *e = pdb_loclist_select (baton, pc, &gapped);

  if (e == nullptr)
    return pdb_frame_scoped (value::allocate_optimized_out (symbol->type ()));

  int gdb_regnum = e->gdb_regnum;
  int32_t offset = e->offset;
  bool is_register = e->is_register;

  if (gdb_regnum < 0)
    return pdb_frame_scoped (value_unavailable (symbol->type ()));

  if (is_register)
    return pdb_frame_scoped (value_from_register (symbol->type (), gdb_regnum,
						  frame_info, 0, 0));

  CORE_ADDR regval;
  try
    {
      regval = get_frame_register_unsigned (frame_info, gdb_regnum);
    }
  catch (const gdb_exception_error &ex)
    {
      if (ex.error == NOT_AVAILABLE_ERROR)
	return pdb_frame_scoped (value_unavailable (symbol->type ()));
      throw;
    }

  CORE_ADDR addr = regval + offset;

  value *v = value_at_lazy (symbol->type (), addr);
  /* A frame-relative value is in the program's stack.  GDB keeps a cache
     of the stack memory it has read ("set stack-cache", on by default)
     and reads values marked as stack through it, so reading the same
     bytes again does not go back to the program.  */
  v->set_stack (true);
  return pdb_frame_scoped (v);
}

/* Implement the describe_location method of symbol_computed_ops.  Print
   what kind of location SYMBOL has: optimized out, a location list, a
   register, or a register plus an offset.  */

static void
pdb_loclist_describe_location (symbol *symbol, CORE_ADDR, ui_file *stream)
{
  const auto *baton
    = (const pdb_loclist_baton *) SYMBOL_LOCATION_BATON (symbol);

  if (baton == nullptr || baton->entries == nullptr)
    {
      gdb_printf (stream, "optimized out");
      return;
    }

  int regnum = baton->entries->gdb_regnum;
  std::string reg
    = (regnum >= 0
       ? string_printf ("register $%s",
			gdbarch_register_name (baton->pdb->objfile->arch (),
					       regnum))
       : std::string ("an unknown register"));

  if (baton->entries->next != nullptr)
    gdb_printf (stream, "location list");
  else if (baton->entries->is_register)
    gdb_printf (stream, "%s", reg.c_str ());
  else
    gdb_printf (stream, "%s + %d", reg.c_str (),
		(int) baton->entries->offset);
}

/* Implement the tracepoint_var_ref method of symbol_computed_ops.
   Tracepoints cannot read PDB variables, so report them as optimized
   out.  */

static void
pdb_loclist_tracepoint_var_ref (symbol *symbol, agent_expr *ax,
				axs_value *value)
{
  value->optimized_out = true;
  value->type = symbol->type ();
}

/* Implement the generate_c_location method of symbol_computed_ops.  */

static void
pdb_loclist_generate_c_location (symbol *symbol, string_file *stream,
				 gdbarch *gdbarch,
				 std::vector<bool> &registers_used,
				 CORE_ADDR pc, const char *result_name)
{
  error (_("The compile command does not support PDB locations: %s"),
	 symbol->print_name ());
}

static const symbol_computed_ops pdb_loclist_funcs =
{
  pdb_loclist_read_variable,
  /* read_variable_at_entry: CodeView carries no entry values.  */
  nullptr,
  pdb_loclist_describe_location,
  /* location_has_loclist.  */
  0,
  pdb_loclist_tracepoint_var_ref,
  pdb_loclist_generate_c_location
};

/* LOC_COMPUTED implementation index, registered during file init.  */
static int pdb_loclist_index;

/* Location of an S_GTHREAD32 / S_LTHREAD32 variable.  */

struct pdb_tls_baton
{
  /* Offset of the variable in its image's thread-local storage block.  */
  uint32_t offset;
};

/* symbol_computed_ops: read a thread-local variable in the selected
   thread.  Each thread has its own copy of the image's .tls template;
   target_translate_tls_address finds the selected thread's copy
   (windows_get_thread_local_address).  */

static value *
pdb_tls_read_variable (symbol *symbol, const frame_info_ptr &)
{
  if (inferior_ptid == null_ptid)
    throw_error (DWARF2_THREAD_CONTEXT_MISSING,
		 _("Reading thread-local variable \"%s\" requires a thread"
		   " to be in focus."),
		 symbol->natural_name ());

  const auto *baton = (const pdb_tls_baton *) SYMBOL_LOCATION_BATON (symbol);
  CORE_ADDR addr = target_translate_tls_address (symbol->objfile (),
						 baton->offset,
						 symbol->natural_name ());
  value *v = value_at_lazy (symbol->type (), addr);
  v->set_scope (v->scope () | LOCATION_SCOPE_THREAD);
  return v;
}

static void
pdb_tls_describe_location (symbol *symbol, CORE_ADDR, ui_file *stream)
{
  const auto *baton = (const pdb_tls_baton *) SYMBOL_LOCATION_BATON (symbol);

  gdb_printf (stream,
	      _("a thread-local variable at offset 0x%x "
		"in the thread-local storage for `%s'"),
	      baton->offset, objfile_name (symbol->objfile ()));
}

static const symbol_computed_ops pdb_tls_funcs =
{
  pdb_tls_read_variable,
  /* read_variable_at_entry.  */
  nullptr,
  pdb_tls_describe_location,
  /* location_has_loclist.  */
  0,
  pdb_loclist_tracepoint_var_ref,
  pdb_loclist_generate_c_location
};

/* LOC_COMPUTED implementation index of thread-local variables.  */
static int pdb_tls_index;

static void
pdb_init_loclist (void)
{
  pdb_loclist_index = register_symbol_computed_impl (LOC_COMPUTED,
						     &pdb_loclist_funcs);
  pdb_tls_index = register_symbol_computed_impl (LOC_COMPUTED,
						 &pdb_tls_funcs);
}

/* See pdb-internal.h.  */

bool
pdb_is_pdb_location (const symbol *sym)
{
  return (sym->loc_class () == LOC_COMPUTED
	  && sym->computed_ops () == &pdb_loclist_funcs);
}

/* Make SYM a thread-local variable at OFFSET in its image's block.  */

static void
pdb_set_tls_location (symbol *sym, pdb_per_objfile *pdb, uint32_t offset)
{
  auto *baton = OBSTACK_ZALLOC (&pdb->objfile->objfile_obstack,
				pdb_tls_baton);
  baton->offset = offset;
  SYMBOL_LOCATION_BATON (sym) = baton;
  sym->set_loc_class_index (pdb_tls_index);
}

/* See pdb-internal.h.  */

std::optional<pdb_sym_record_hdr>
pdb_parse_sym_record_hdr (const gdb_byte *rec, const gdb_byte *end)
{
  if (end - rec < PDB_RECORD_HDR_SIZE)
    return std::nullopt;

  pdb_sym_record_hdr hdr;
  hdr.len = read_u16 (rec + PDB_RECORD_LEN_OFFS);
  hdr.type = read_u16 (rec + PDB_RECORD_TYPE_OFFS);

  if (hdr.len < 2 || rec + hdr.rec_size () > end)
    return std::nullopt;

  return hdr;
}

/* See pdb-internal.h.  */

const char *
pdb_extract_string (const gdb_byte *p, const gdb_byte *end)
{
  if (p >= end)
    return nullptr;
  if (memchr (p, '\0', end - p) == nullptr)
    return nullptr;
  return (const char *) p;
}

/* Create a full-scope location baton (S_REGREL32, S_REGISTER).  */

static void
pdb_set_symbol_location (symbol *sym, pdb_per_objfile *pdb, int gdb_regnum,
			 int32_t offset, bool is_register)
{
  objfile *objfile = pdb->objfile;
  pdb_loclist_baton *baton = OBSTACK_ZALLOC (&objfile->objfile_obstack,
					     pdb_loclist_baton);
  baton->pdb = pdb;

  auto *entry = OBSTACK_ZALLOC (&objfile->objfile_obstack, pdb_loc_entry);
  entry->gdb_regnum = gdb_regnum;
  entry->offset = offset;
  entry->is_register = is_register;
  entry->is_full_scope = true;

  baton->entries = entry;
  SYMBOL_LOCATION_BATON (sym) = baton;
  sym->set_loc_class_index (pdb_loclist_index);
}

/* Prepend a location to SYM's existing baton.  START and END are addresses
   as linked into the executable; the section's load offset is added when
   the location is looked up.  */

static void
pdb_add_loc_entry (symbol *sym, pdb_per_objfile *pdb, CORE_ADDR start,
		   CORE_ADDR end, uint16_t section, int gdb_regnum,
		   int32_t offset, bool is_register, bool is_full_scope,
		   const std::vector<pdb_defrange_gap> &gaps)
{
  auto *baton = (pdb_loclist_baton *) SYMBOL_LOCATION_BATON (sym);
  auto num_gaps = static_cast<int> (gaps.size ());

  /* Store gaps immediately after the entry on the objfile obstack.  */
  size_t alloc_size = sizeof (pdb_loc_entry) + num_gaps * sizeof (pdb_loc_gap);
  auto *entry = XOBNEWVAR (&pdb->objfile->objfile_obstack, pdb_loc_entry,
			   alloc_size);

  entry->start = start;
  entry->end = end;
  entry->section = section;
  entry->gdb_regnum = gdb_regnum;
  entry->offset = offset;
  entry->is_register = is_register;
  entry->is_full_scope = is_full_scope;
  entry->num_gaps = num_gaps;

  /* Resolve gap offsets to absolute CORE_ADDR.  */
  for (int i = 0; i < num_gaps; i++)
    {
      entry->gaps[i].start = start + gaps[i].offset;
      entry->gaps[i].end = entry->gaps[i].start + gaps[i].length;
    }

  /* Prepend to linked list.  */
  entry->next = baton->entries;
  baton->entries = entry;
}

/* Parsed symbol fields shared by the record-specific builders.  */
struct pdb_sym
{
  uint16_t rectype;
  /* NAME and RAW_NAME may point into the record, so they live only as long
     as the module's stream buffer: copy them to keep them.  */
  const char *name = nullptr;
  /* The name as the record holds it, which the dump prints.  NAME is
     canonicalized for GDB's symbols.  */
  const char *raw_name = "";
  uint32_t type_index = 0;
  pdb_per_objfile *pdb;
  gdb_byte *rec_data;
  buildsym_compunit *cu;
  symbol *sym = nullptr;

protected:
  pdb_sym (gdb_byte *rec_data_in, uint16_t rectype_in, pdb_per_objfile *pdb_in,
	   buildsym_compunit *cu_in = nullptr)
    : rectype (rectype_in),
      pdb (pdb_in),
      rec_data (rec_data_in),
      cu (cu_in)
  {
  }

  /* Set name from a byte offset into rec_data.  */
  void set_name (uint32_t offset)
  {
    raw_name = CSTR (rec_data + offset);
    name = pdb_canonical_name (pdb, raw_name);
  }

  /* Set type_index from a byte offset into rec_data.  */
  void set_type (uint32_t offset)
  {
    type_index = read_u32 (rec_data + offset);
  }

  /* Allocate a symbol with names, language and domain.  */

  void
  allocate_symbol (domain_enum domain)
  {
    sym = pdb->objfile->new_symbol<symbol> ();
    gdb_assert (pdb->cur_parser != nullptr);
    sym->set_language (pdb->cur_parser->lang (),
		       &pdb->objfile->objfile_obstack);
    sym->compute_and_set_names (name, true, pdb->objfile->per_bfd);
    sym->set_domain (domain);
  }

  /* Undo any load bias in ADDR, as pub_mangled_names is keyed by
     unrelocated address.  */
  CORE_ADDR unrelocated_pub_key (CORE_ADDR addr) const
  {
    return addr - pdb->objfile->text_section_offset ();
  }

  /* The S_PUB32 public at ADDR that names the symbol OWN: one that is OWN
     itself, as for a C or extern "C" function or an alias, or else a
     decorated one ("?...").  When identical code folding gave the address
     several decorated publics, only one whose decoration starts with
     OWN's unqualified name ("?name@") is taken.  Null when none.  */

  const char *find_linkage_public (CORE_ADDR addr, const char *own) const
  {
    auto it = pdb->pub_mangled_names.find (unrelocated_pub_key (addr));
    if (it == pdb->pub_mangled_names.end ())
      return nullptr;

    const pdb_publics_at &pubs = it->second;
    if (own != nullptr)
      {
	auto found = pubs.names.find (own);
	if (found != pubs.names.end ())
	  return found->data ();
      }
    if (pubs.num_decorated <= 1 || own == nullptr)
      return pubs.num_decorated == 1 ? pubs.decorated : nullptr;

    const char *last = own;
    for (const char *p = strstr (own, "::"); p != nullptr;
	 p = strstr (p + 2, "::"))
      last = p + 2;
    auto found = pubs.decorated_by_name.find (std::string_view (last));
    return found == pubs.decorated_by_name.end () ? nullptr : found->second;
  }

  /* Name the symbol.  GDB keeps both a symbol's natural name and its
     linkage name; the CodeView record gives only the natural name,
     NATURAL, and the linkage name is that of an S_PUB32 public symbol at
     ADDR that names OWN, see find_linkage_public; without one the symbol
     has NATURAL only.  */

  void set_symbol_names (CORE_ADDR addr, const char *natural,
			 const char *own)
  {
    natural = pdb_canonical_name (pdb, natural);

    const char *linkage = find_linkage_public (addr, own);
    if (linkage != nullptr)
      {
	sym->compute_and_set_names (linkage, true, pdb->objfile->per_bfd);
	/* Set the demangled name from the CodeView record.  */
	const char *demangled
	  = obstack_strdup (&pdb->objfile->objfile_obstack, natural);
	sym->set_demangled_name (demangled, &pdb->objfile->objfile_obstack);
      }
    else
      sym->compute_and_set_names (natural, true, pdb->objfile->per_bfd);
  }

  /* Allocate a symbol using the public name at ADDR when available: the
     one that names OWN, by default the record's own name.  */

  void allocate_symbol_named (domain_enum domain, CORE_ADDR addr,
			      const char *natural, const char *own = nullptr)
  {
    sym = pdb->objfile->new_symbol<symbol> ();
    gdb_assert (pdb->cur_parser != nullptr);
    sym->set_language (pdb->cur_parser->lang (),
		       &pdb->objfile->objfile_obstack);
    set_symbol_names (addr, natural, own != nullptr ? own : name);
    sym->set_domain (domain);
  }

  /* Give SYM a full-scope register location and add it to the locals.
     Unknown registers produce unavailable values.  */

  void set_register_location (uint16_t cv_reg, int32_t offset,
			      bool is_register)
  {
    /* -1 for a register GDB does not know.  */
    int gdb_regnum = cv_reg_to_gdb_regnum (pdb, cv_reg);
    if (gdb_regnum < 0)
      pdb_complaint ("unsupported CV register %u for '%s'", cv_reg,
		     sym->natural_name ());

    pdb_set_symbol_location (sym, pdb, gdb_regnum, offset, is_register);
    add_symbol_to_list (sym, cu->get_local_symbols ());
  }

  /* Return a printable type name, or an empty string on failure.  */

  std::string type_name ()
  {
    if (type_index == 0)
      return {};
    try
      {
	return type_to_string (&pdb_tpi_resolve_type (pdb, type_index));
      }
    catch (const gdb_exception &)
      {
	return {};
      }
  }

  /* Set symbol type via TPI resolution.  */
  void sym_set_type ()
  {
    sym->set_type (&pdb_tpi_resolve_type (pdb, type_index));
  }

  /* Helper to set type on a given symbol via TPI resolution.  */
  void set_gdb_sym_type (symbol *sym_arg)
  {
    sym_arg->set_type (&pdb_tpi_resolve_type (pdb, type_index));
  }

public:
  /* Print NAME, a name read from the PDB, between backquotes, and end the
     line.  Print each byte that is not printable as a hexadecimal escape,
     so that a name cannot send control sequences to the terminal.  */

  static void dump_name (const char *name)
  {
    std::string out;
    for (const char *p = name; *p != '\0'; p++)
      {
	unsigned char c = *p;
	if (c < 0x20 || c >= 0x7f || c == '\\')
	  out += string_printf ("\\x%02x", c);
	else
	  out += c;
      }
    gdb_printf (" `%s`\n", out.c_str ());
  }

  /* Print the SIZE bytes at OFFSET in the section named SECT_NAME as the
     section, the offset and the offset of the last byte.  Print an empty
     range, of SIZE 0, as the section and the offset only, as it has no
     last byte.  */

  static void dump_range (const char *sect_name, uint32_t offset,
			  uint32_t size)
  {
    if (size == 0)
      gdb_printf ("  %s:%08X", sect_name, offset);
    else
      gdb_printf ("  %s:%08X-%08X", sect_name, offset,
		  (uint32_t) (offset + size - 1));
  }
};

/* See pdb-internal.h.  */

const char *
pdb_per_objfile::get_section_name (uint16_t sect_num) const
{
  if (sect_num == 0)
    return "(none)";
  bfd *abfd = objfile->obfd.get ();
  if (abfd == nullptr || !section_valid (sect_num))
    return "(unknown)";

  uint16_t idx = 0;
  for (auto *sect = abfd->sections; sect != nullptr; sect = sect->next)
    {
      if (++idx == sect_num)
	return bfd_section_name (sect);
    }

  return "(unknown)";
}

/* S_GPROC32 / S_LPROC32 / S_GPROC32_ID / S_LPROC32_ID.  */
struct pdb_func_sym final : pdb_sym
{
  uint32_t code_sz;
  uint32_t sect_offs;
  uint16_t sect_num;

  pdb_func_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb,
		buildsym_compunit *cu)
    : pdb_sym (rec_data, rectype, pdb, cu)
  {
    set_type (PDB_SYMBOL_FUNC_TYPE_OFFS);
    set_name (PDB_SYMBOL_FUNC_NAME_OFFS);

    /* The type of an _ID record is an IPI id, which names the signature.
       Without that id's record the procedure has no type.  */
    if (rectype == S_GPROC32_ID || rectype == S_LPROC32_ID)
      {
	m_id = type_index;
	uint32_t sig_ti;
	if (pdb_ipi_lookup_func_id (pdb, type_index, &sig_ti))
	  type_index = sig_ti;
	else
	  type_index = 0;
      }

    code_sz = read_u32 (rec_data + PDB_SYMBOL_FUNC_CODE_SIZE_OFFS);
    sect_offs = read_u32 (rec_data + PDB_SYMBOL_FUNC_SECTION_OFFS_OFFS);
    sect_num = read_u16 (rec_data + PDB_SYMBOL_FUNC_SECTION_NUM_OFFS);
    m_flags = read_u8 (rec_data + PDB_SYMBOL_FUNC_FLAGS_OFFS);
  }

  /* Make the function's symbol; ADDR is its address, from the record's
     section and offset.  */
  symbol *create_gdb_sym (CORE_ADDR addr)
  {
    /* Give only a C++ function's natural name its parameter list.  PDB
       stores a C++ function name without one (e.g. "ns_a::ns_a_func"),
       and GDB expects the natural name of a C++ function to carry one so
       overloads stay distinct.  C has no overloads and its natural name
       is the bare identifier, so a list there would corrupt every frame
       line and symbol print.  */
    gdb_assert (pdb->cur_parser != nullptr);
    enum language lang = pdb->cur_parser->lang ();

    type *func_type = &pdb_tpi_resolve_function_type (pdb, type_index);
    const char *natural = pdb_function_name (pdb, name, func_type, lang);

    /* Mark a function that never returns (CV_PFLAG_NEVER, as for exit
       or a [[noreturn]] function), so that "finish" and "return" warn
       that it does not return normally.  The functions of a signature
       that do not return share a marked copy of its type.  The copy is
       needed because GDB keeps the mark in the function's type, and
       functions with the same signature share one type.  */
    if ((m_flags & CV_PFLAG_NEVER) != 0)
      {
	type *&copy = pdb->tpi.no_return_types[func_type];
	if (copy == nullptr)
	  {
	    copy = copy_type (func_type);
	    INIT_FUNC_SPECIFIC (copy);
	    *copy->main_type->type_specific.func_stuff
	      = *func_type->main_type->type_specific.func_stuff;
	    TYPE_NO_RETURN (copy) = 1;
	  }
	func_type = copy;
      }

    /* The address also gives the function's linkage name, from a public
       there; see set_symbol_names.  */
    allocate_symbol_named (FUNCTION_DOMAIN, addr, natural);

    pdb->cur_parser->queue_function_file (sym, addr);
    sym->set_loc_class_index (LOC_BLOCK);
    sym->set_type (func_type);
    sym->set_section_index (sect_num - 1);
    bool is_global = (rectype == S_GPROC32 || rectype == S_GPROC32_ID);
    auto &list = is_global ? cu->get_global_symbols ()
			   : cu->get_file_symbols ();
    add_symbol_to_list (sym, list);
    return sym;
  }

  /* Print the procedure's code range, its size and type, and its name.  An
     _ID record also shows the IPI id that names its type.  */

  void dump ()
  {
    auto tn = type_name ();
    dump_range (pdb->get_section_name (sect_num), sect_offs, code_sz);
    gdb_printf (" [sz:%u]", code_sz);
    if (rectype == S_GPROC32_ID || rectype == S_LPROC32_ID)
      gdb_printf (" id=%04X", m_id);
    gdb_printf (" ti=%04X", type_index);
    if (!tn.empty ())
      gdb_printf (" (%s)", tn.c_str ());
    dump_name (raw_name);
  }

private:
  uint8_t m_flags;
  /* The IPI id an _ID record names its type by.  */
  uint32_t m_id = 0;
};

/* S_GDATA32 / S_LDATA32 / S_GTHREAD32 / S_LTHREAD32.  */
struct pdb_var_sym final : pdb_sym
{
  pdb_var_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb,
	       buildsym_compunit *cu)
    : pdb_sym (rec_data, rectype, pdb, cu)
  {
    set_type (PDB_SYMBOL_VAR_TYPE_OFFS);
    m_sect_offs = read_u32 (rec_data + PDB_SYMBOL_VAR_SECTION_OFFS_OFFS);
    m_sect_num = read_u16 (rec_data + PDB_SYMBOL_VAR_SECTION_NUM_OFFS);
    set_name (PDB_SYMBOL_VAR_NAME_OFFS);
  }

  /* Create the symbol, or with ALIAS a global symbol of that name for
     the same object.  */

  symbol *create_gdb_sym (bool in_scope = false, const char *alias = nullptr)
  {
    if (!pdb->section_valid (m_sect_num))
      {
	pdb_complaint ("PDB: bad section %u for '%s'", m_sect_num, name);
	return nullptr;
      }

    CORE_ADDR addr = pdb->map_section_offset_to_pc (m_sect_num, m_sect_offs);

    allocate_symbol_named (VAR_DOMAIN, addr,
			   alias != nullptr ? alias : name, alias);
    if (rectype == S_GTHREAD32 || rectype == S_LTHREAD32)
      {
	pdb_set_tls_location (sym, pdb, m_sect_offs);
	set_gdb_sym_type (sym);
      }
    else
      {
	sym->set_loc_class_index (LOC_STATIC);
	set_gdb_sym_type (sym);
	sym->set_value_address (addr);

	sym->set_section_index (m_sect_num - 1);
      }
    bool is_global = (alias != nullptr || rectype == S_GDATA32
		      || rectype == S_GTHREAD32);

    /* A static declared in a function body outlives the call but is named
       only from inside it, so it belongs to that block.  */
    std::vector<symbol *> *list;
    if (is_global)
      list = &cu->get_global_symbols ();
    else if (in_scope)
      list = &cu->get_local_symbols ();
    else
      list = &cu->get_file_symbols ();

    add_symbol_to_list (sym, *list);
    return sym;
  }

  void dump ()
  {
    auto tn = type_name ();
    auto sect_name = pdb->get_section_name (m_sect_num);
    gdb_printf ("  %s:%08X ti=%04X", sect_name, m_sect_offs, type_index);
    if (!tn.empty ())
      gdb_printf (" (%s)", tn.c_str ());
    dump_name (raw_name);
  }

private:
  uint32_t m_sect_offs;
  uint16_t m_sect_num;
};

/* S_PUB32: public symbol (name + address, no type info).  */
struct pdb_pub_sym final : pdb_sym
{
  pdb_pub_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb,
	       buildsym_compunit *cu)
    : pdb_sym (rec_data, rectype, pdb, cu)
  {
    m_pub_flags = read_u32 (rec_data + PDB_SYMBOL_PUB_FLAGS_OFFS);
    m_sect_offs = read_u32 (rec_data + PDB_SYMBOL_PUB_SECT_OFFS_OFFS);
    m_sect_num = read_u16 (rec_data + PDB_SYMBOL_PUB_SECT_NUM_OFFS);
    set_name (PDB_SYMBOL_PUB_NAME_OFFS);
  }

  /* Print the public's address, its flags and its name.  */

  void dump ()
  {
    auto sect_name = pdb->get_section_name (m_sect_num);
    gdb_printf ("  %s:%08X flags=%08X", sect_name, m_sect_offs, m_pub_flags);
    dump_name (raw_name);
  }

private:
  uint32_t m_pub_flags;
  uint32_t m_sect_offs;
  uint16_t m_sect_num;
};

/* S_LOCAL.  */
struct pdb_local_sym final : pdb_sym
{
  uint16_t flags;

  pdb_local_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb,
		 buildsym_compunit *cu)
    : pdb_sym (rec_data, rectype, pdb, cu)
  {
    set_type (PDB_SYMBOL_LOCAL_TYPE_OFFS);
    set_name (PDB_SYMBOL_LOCAL_NAME_OFFS);
    flags = read_u16 (rec_data + PDB_SYMBOL_LOCAL_FLAGS_OFFS);
  }

  symbol *create_gdb_sym ()
  {
    allocate_symbol (VAR_DOMAIN);
    set_gdb_sym_type (sym);

    if (flags & CV_LVARFLAG_IS_PARAM)
      sym->set_is_argument (true);

    /* S_LOCAL carries type + name only; actual location comes from
       subsequent S_DEFRANGE* records.  Default to optimized-out until
       DEFRANGE records attach a real location via pdb_add_loc_entry.  */
    sym->set_loc_class_index (LOC_OPTIMIZED_OUT);
    return sym;
  }

  void dump ()
  {
    auto tn = type_name ();
    gdb_printf ("  ti=%04X", type_index);
    if (!tn.empty ())
      gdb_printf (" (%s)", tn.c_str ());
    gdb_printf (" flags=%04X `%s`\n", flags, name);
  }
};

/* S_REGREL32: register-relative local variable.  */
struct pdb_regrel_sym final : pdb_sym
{
  pdb_regrel_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb,
		  buildsym_compunit *cu)
    : pdb_sym (rec_data, rectype, pdb, cu)
  {
    set_type (PDB_SYMBOL_REGREL_TYPE_OFFS);
    set_name (PDB_SYMBOL_REGREL_NAME_OFFS);
    m_offset = read_i32 (rec_data + PDB_SYMBOL_REGREL_OFFS_OFFS);
    m_cv_reg = read_u16 (rec_data + PDB_SYMBOL_REGREL_REG_OFFS);
  }

  symbol *create_gdb_sym ()
  {
    allocate_symbol (VAR_DOMAIN);
    sym_set_type ();
    set_register_location (m_cv_reg, m_offset, false);
    return sym;
  }

  void dump ()
  {
    auto tn = type_name ();
    gdb_printf ("  reg=%u%+d ti=%04X", m_cv_reg, m_offset, type_index);
    if (!tn.empty ())
      gdb_printf (" (%s)", tn.c_str ());
    dump_name (raw_name);
  }

private:
  int32_t m_offset;
  uint16_t m_cv_reg;
};

/* S_REGISTER: variable lives directly in a register.  */
struct pdb_register_sym final : pdb_sym
{
  pdb_register_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb,
		    buildsym_compunit *cu)
    : pdb_sym (rec_data, rectype, pdb, cu)
  {
    set_type (PDB_SYMBOL_REG_TYPE_OFFS);
    set_name (PDB_SYMBOL_REG_NAME_OFFS);
    m_cv_reg = read_u16 (rec_data + PDB_SYMBOL_REG_REG_OFFS);
  }

  symbol *create_gdb_sym ()
  {
    allocate_symbol (VAR_DOMAIN);
    sym_set_type ();

    set_register_location (m_cv_reg, 0, true);
    return sym;
  }

  void dump ()
  {
    auto tn = type_name ();
    gdb_printf ("  reg=%u ti=%04X", m_cv_reg, type_index);
    if (!tn.empty ())
      gdb_printf (" (%s)", tn.c_str ());
    dump_name (raw_name);
  }

private:
  uint16_t m_cv_reg;
};

/* S_CONSTANT: compile-time constant value.  */
struct pdb_constant_sym final : pdb_sym
{
  pdb_constant_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb,
		    buildsym_compunit *cu, uint16_t reclen)
    : pdb_sym (rec_data, rectype, pdb, cu),
      m_reclen (reclen)
  {
    set_type (PDB_SYMBOL_CONST_TYPE_OFFS);

    /* RECLEN counts the 2-byte record kind before the body.  */
    uint32_t body = m_reclen >= 2 ? m_reclen - 2 : 0;
    uint32_t max_len = body > PDB_SYMBOL_CONST_VALUE_OFFS
			 ? body - PDB_SYMBOL_CONST_VALUE_OFFS
			 : 0;
    uint32_t consumed = pdb_cv_read_numeric (rec_data
					       + PDB_SYMBOL_CONST_VALUE_OFFS,
					     max_len, &m_value);
    const char *value_name
      = (consumed > 0
	 ? pdb_extract_string (rec_data + PDB_SYMBOL_CONST_VALUE_OFFS
				 + consumed, rec_data + body)
	 : nullptr);
    if (value_name != nullptr)
      raw_name = value_name;
    else
      pdb_complaint ("truncated S_CONSTANT record");
    name = (value_name != nullptr
	    ? pdb_canonical_name (pdb, value_name) : "");
  }

  symbol *create_gdb_sym (bool local)
  {
    if (cu == nullptr)
      return nullptr;
    allocate_symbol (VAR_DOMAIN);
    sym_set_type ();
    sym->set_loc_class_index (LOC_CONST);
    sym->set_value_longest ((LONGEST) m_value);
    auto &list = local ? cu->get_local_symbols () : cu->get_global_symbols ();
    add_symbol_to_list (sym, list);
    return sym;
  }

  void dump ()
  {
    auto tn = type_name ();
    gdb_printf ("  ti=%04X", type_index);
    if (!tn.empty ())
      gdb_printf (" (%s)", tn.c_str ());
    gdb_printf (" val=%" PRIu64, m_value);
    dump_name (raw_name);
  }

private:
  uint64_t m_value = 0;
  uint16_t m_reclen;
};

/* S_LABEL32: code label.  */
struct pdb_label_sym final : pdb_sym
{
  pdb_label_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb,
		 buildsym_compunit *cu)
    : pdb_sym (rec_data, rectype, pdb, cu)
  {
    m_sect_offs = read_u32 (rec_data + PDB_SYMBOL_LABEL_OFFS_OFFS);
    m_sect_num = read_u16 (rec_data + PDB_SYMBOL_LABEL_SEG_OFFS);
    set_name (PDB_SYMBOL_LABEL_NAME_OFFS);
    /* cl spells a source label "$NAME"; its own labels are "$LN<n>".  */
    if (name[0] == '$'
	&& !(startswith (name + 1, "LN") && c_isdigit (name[3])))
      ++name;
  }

  symbol *create_gdb_sym ()
  {
    if (!pdb->section_valid (m_sect_num))
      {
	pdb_complaint ("PDB: bad section %u for label '%s'", m_sect_num, name);
	return nullptr;
      }
    allocate_symbol (LABEL_DOMAIN);
    sym->set_loc_class_index (LOC_LABEL);
    sym->set_type (type_allocator (pdb->objfile, language_c)
		   .copy_type (builtin_type (pdb->objfile)->builtin_core_addr));
    CORE_ADDR addr = pdb->map_section_offset_to_pc (m_sect_num, m_sect_offs);
    sym->set_value_address (addr);
    sym->set_section_index (m_sect_num - 1);
    add_symbol_to_list (sym, cu->get_local_symbols ());
    return sym;
  }

  void dump ()
  {
    auto sect_name = pdb->get_section_name (m_sect_num);
    gdb_printf ("  %s:%08X", sect_name, m_sect_offs);
    dump_name (raw_name);
  }

private:
  uint32_t m_sect_offs;
  uint16_t m_sect_num;
};

/* S_BLOCK32.  */
struct pdb_block_sym final : pdb_sym
{
  uint32_t code_sz;
  uint32_t sect_offs;
  uint16_t sect_num;

  pdb_block_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb,
		 buildsym_compunit *cu)
    : pdb_sym (rec_data, rectype, pdb, cu)
  {
    code_sz = read_u32 (rec_data + PDB_SYMBOL_BLOCK_CODE_SIZE_OFFS);
    sect_offs = read_u32 (rec_data + PDB_SYMBOL_BLOCK_SECTION_OFFS_OFFS);
    sect_num = read_u16 (rec_data + PDB_SYMBOL_BLOCK_SECTION_NUM_OFFS);
    set_name (PDB_SYMBOL_BLOCK_NAME_OFFS);
  }

  /* Print the block's address, its size and its name.  */

  void dump ()
  {
    auto sect_name = pdb->get_section_name (sect_num);
    gdb_printf ("  %s:%08X sz=%u", sect_name, sect_offs, code_sz);
    dump_name (raw_name);
  }
};

/* An S_THUNK32 record, a thunk of an indirect call.  */
struct pdb_thunk_sym final : pdb_sym
{
  pdb_thunk_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb)
    : pdb_sym (rec_data, rectype, pdb)
  {
    m_sect_offs = read_u32 (rec_data + PDB_SYMBOL_THUNK_SECTION_OFFS_OFFS);
    m_sect_num = read_u16 (rec_data + PDB_SYMBOL_THUNK_SECTION_NUM_OFFS);
    m_code_sz = read_u16 (rec_data + PDB_SYMBOL_THUNK_CODE_SIZE_OFFS);
    set_name (PDB_SYMBOL_THUNK_NAME_OFFS);
  }

  /* Print the thunk's address, its size and its name.  */

  void dump ()
  {
    auto sect_name = pdb->get_section_name (m_sect_num);
    gdb_printf ("  %s:%08X sz=%u", sect_name, m_sect_offs, m_code_sz);
    dump_name (raw_name);
  }

private:
  uint32_t m_sect_offs;
  uint16_t m_sect_num;
  uint32_t m_code_sz;
};

/* Scope marker (S_END, S_INLINESITE_END, S_PROC_ID_END): no data.  */
struct pdb_scope_end_sym final : pdb_sym
{
  pdb_scope_end_sym (gdb_byte *rec_data, uint16_t rectype,
		     pdb_per_objfile *pdb)
    : pdb_sym (rec_data, rectype, pdb)
  {
  }

  /* Print that the record closes a scope.  */

  void dump ()
  {
    gdb_printf ("  (scope end marker)\n");
  }
};

/* Common base for the ranged S_DEFRANGE_* records (REGISTER, REGISTER_REL,
   FRAMEPOINTER_REL).  Holds the shared CV_lvar_addr_range + gap-list parsing,
   the location-building helper and the range/gaps dump tail.  Each derived
   record reads its own record-specific fields and resolves its own GDB
   register number before calling add_location.  */
struct pdb_defrange_sym : pdb_sym
{
  pdb_defrange_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb,
		    uint16_t reclen, buildsym_compunit *cu)
    : pdb_sym (rec_data, rectype, pdb, cu),
      m_reclen (reclen)
  {
  }

protected:
  /* Parse range fields (offStart, isect, cbRange) from a given offset.  */
  void parse_range (uint32_t range_offs)
  {
    m_range.section_offset = read_u32 (rec_data + range_offs
				       + CV_RANGE_OFF_START_OFFS);
    m_range.section_index = read_u16 (rec_data + range_offs
				      + CV_RANGE_ISECT_OFFS);
    m_range.length = read_u16 (rec_data + range_offs + CV_RANGE_CBRANGE_OFFS);
  }

  /* Parse the variable-length gap array from a given offset.  */
  void parse_gaps (uint32_t gaps_offs)
  {
    int data_size = m_reclen - 2;
    int gaps_bytes = data_size - (int) gaps_offs;
    int num_gaps = (gaps_bytes > 0) ? gaps_bytes / 4 : 0;
    const gdb_byte *gaps_ptr = rec_data + gaps_offs;
    for (int i = 0; i < num_gaps; i++)
      {
	auto gap_offset = read_u16 (gaps_ptr);
	auto gap_len = read_u16 (gaps_ptr + 2);
	m_gaps.push_back ({ gap_offset, gap_len });
	gaps_ptr += 4;
      }
  }

  /* Attach the parsed range/gaps to LAST_LOCAL as a location valid across
     [start, start + length) using the already-resolved GDB_REGNUM.  */
  void add_location (symbol *last_local, int gdb_regnum, int32_t offset,
		     bool is_register)
  {
    if (last_local == nullptr)
      return;

    if (!pdb->range_in_section (m_range.section_index, m_range.section_offset,
				m_range.length))
      {
	pdb_complaint ("PDB: location range at %u:0x%x, 0x%x bytes, is not "
		       "within a section", m_range.section_index,
		       m_range.section_offset, m_range.length);
	return;
      }

    /* Keep the range where the linker put it: the objfile can be relocated
       after this runs, and nothing revisits these entries.  */
    CORE_ADDR start
      = pdb->map_section_offset_unrelocated (m_range.section_index,
					     m_range.section_offset);

    pdb_add_loc_entry (last_local, pdb, start, start + m_range.length,
		       m_range.section_index, gdb_regnum, offset, is_register,
		       false, m_gaps);
  }

  /* Print the record's range and its gaps, then end the line.  The caller
     prints the part of the line that depends on the record's kind first.
     A range or a gap of length 0 is printed as its start only, as it has
     no last byte.  */
  void dump_range_tail ()
  {
    auto sect_name = pdb->get_section_name (m_range.section_index);
    gdb_printf (" range=[%s:%08X", sect_name, m_range.section_offset);
    if (m_range.length != 0)
      gdb_printf ("-%08X",
		  (uint32_t) (m_range.section_offset + m_range.length - 1));
    gdb_printf ("]");
    if (!m_gaps.empty ())
      {
	gdb_printf (" gaps=[");
	for (size_t i = 0; i < m_gaps.size (); ++i)
	  {
	    if (i > 0)
	      gdb_printf (", ");
	    uint32_t gap_start = m_range.section_offset + m_gaps[i].offset;
	    gdb_printf ("%08X", gap_start);
	    if (m_gaps[i].length != 0)
	      gdb_printf ("-%08X",
			  (uint32_t) (gap_start + m_gaps[i].length - 1));
	  }

	gdb_printf ("]");
      }

    gdb_printf ("\n");
  }

  /* PC range where this location is valid.  */
  struct
  {
    uint32_t section_offset;
    uint16_t section_index;
    uint16_t length;
  } m_range;
  uint16_t m_reclen;
  std::vector<pdb_defrange_gap> m_gaps;
};

/* S_DEFRANGE_REGISTER_REL: register-relative location for S_LOCAL.  */
struct pdb_defrange_regrel_sym final : pdb_defrange_sym
{
  pdb_defrange_regrel_sym (gdb_byte *rec_data, uint16_t rectype,
			   pdb_per_objfile *pdb, uint16_t reclen,
			   buildsym_compunit *cu = nullptr)
    : pdb_defrange_sym (rec_data, rectype, pdb, reclen, cu)
  {
    m_cv_reg = read_u16 (rec_data + PDB_SYMBOL_DEFRANGE_REGREL_REG_OFFS);
    m_flags = read_u16 (rec_data + PDB_SYMBOL_DEFRANGE_REGREL_FLAGS_OFFS);
    m_base_offset = read_i32 (rec_data
			      + PDB_SYMBOL_DEFRANGE_REGREL_OFFSET_OFFS);
    parse_range (PDB_SYMBOL_DEFRANGE_REGREL_RANGE_OFFS);
    parse_gaps (PDB_SYMBOL_DEFRANGE_REGREL_GAPS_OFFS);
  }

  void create_gdb_sym (symbol *last_local)
  {
    /* A record with the spilled-member flag gives the location of one
       member of a structure variable, not of the variable: the optimizer
       has split the variable into its members and keeps this one at the
       register plus offset.  Bits 4-15 of the flags give the member's
       offset in the variable.  The reader keeps one location per
       variable, so it ignores the record, and a variable split this way
       shows as optimized out.  */
    if ((m_flags & PDB_DEFRANGE_REGREL_SPILLED_MEMBER) != 0)
      return;

    add_location (last_local, cv_reg_to_gdb_regnum (pdb, m_cv_reg),
		  m_base_offset, false);
  }

  /* Print the register, the offset, the member the record describes if
     any, and the range.  */

  void dump ()
  {
    gdb_printf ("  reg=%u%+d", m_cv_reg, m_base_offset);
    if ((m_flags & PDB_DEFRANGE_REGREL_SPILLED_MEMBER) != 0)
      gdb_printf (" member@%u", m_flags >> 4);
    dump_range_tail ();
  }

private:
  uint16_t m_cv_reg;
  uint16_t m_flags;
  int32_t m_base_offset;
};

/* S_DEFRANGE_REGISTER: register location for S_LOCAL.  */
struct pdb_defrange_reg_sym final : pdb_defrange_sym
{
  pdb_defrange_reg_sym (gdb_byte *rec_data, uint16_t rectype,
			pdb_per_objfile *pdb, uint16_t reclen,
			buildsym_compunit *cu = nullptr)
    : pdb_defrange_sym (rec_data, rectype, pdb, reclen, cu)
  {
    m_cv_reg = read_u16 (rec_data + PDB_SYMBOL_DEFRANGE_REG_REG_OFFS);
    parse_range (PDB_SYMBOL_DEFRANGE_REG_RANGE_OFFS);
    parse_gaps (PDB_SYMBOL_DEFRANGE_REG_GAPS_OFFS);
  }

  void create_gdb_sym (symbol *last_local)
  {
    add_location (last_local, cv_reg_to_gdb_regnum (pdb, m_cv_reg), 0, true);
  }

  /* Print the register and the range.  */

  void dump ()
  {
    gdb_printf ("  reg=%u", m_cv_reg);
    dump_range_tail ();
  }

private:
  uint16_t m_cv_reg;
};

/* S_DEFRANGE_FRAMEPOINTER_REL: FP-relative location with explicit range
   and gaps.  The frame register is supplied by the caller (resolved from
   the enclosing function's S_FRAMEPROC).  */
struct pdb_defrange_fprel_sym final : pdb_defrange_sym
{
  pdb_defrange_fprel_sym (gdb_byte *rec_data, uint16_t rectype,
			  pdb_per_objfile *pdb, uint16_t reclen,
			  buildsym_compunit *cu = nullptr)
    : pdb_defrange_sym (rec_data, rectype, pdb, reclen, cu)
  {
    m_fp_offset = read_i32 (rec_data + PDB_SYMBOL_DEFRANGE_FPREL_OFFSET_OFFS);
    parse_range (PDB_SYMBOL_DEFRANGE_FPREL_OFFSTART_OFFS);
    parse_gaps (PDB_SYMBOL_DEFRANGE_FPREL_GAPS_OFFS);
  }

  void create_gdb_sym (symbol *last_local, int frame_regnum)
  {
    add_location (last_local, frame_regnum, m_fp_offset, false);
  }

  /* Print the offset from the frame register and the range.  */

  void dump ()
  {
    gdb_printf ("  fp%+d", m_fp_offset);
    dump_range_tail ();
  }

private:
  int32_t m_fp_offset;
};

/* S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE: FP-relative location for
   S_LOCAL, valid for the entire enclosing function.  */
struct pdb_defrange_fprel_fullscope_sym final : pdb_sym
{
  pdb_defrange_fprel_fullscope_sym (gdb_byte *rec_data, uint16_t rectype,
				    pdb_per_objfile *pdb,
				    buildsym_compunit *cu = nullptr)
    : pdb_sym (rec_data, rectype, pdb, cu)
  {
    m_fp_offset = read_i32 (rec_data
			    + PDB_SYMBOL_DEFRANGE_FPREL_FULLSCOPE_OFFSET_OFFS);
  }

  void create_gdb_sym (symbol *last_local, int frame_regnum)
  {
    if (last_local == nullptr)
      return;
    pdb_add_loc_entry (last_local, pdb, 0, 0, 0, frame_regnum, m_fp_offset,
		       false, true, {});
  }

  /* Print the offset from the frame register, which applies in the whole
     procedure.  */

  void dump ()
  {
    gdb_printf ("  fp%+d\n", m_fp_offset);
  }

private:
  int32_t m_fp_offset;
};

/* S_PROCREF / S_LPROCREF: reference to a procedure in a module stream.  */
struct pdb_procref_sym : pdb_sym
{
  pdb_procref_sym (gdb_byte *rec_data, uint16_t rectype, pdb_per_objfile *pdb)
    : pdb_sym (rec_data, rectype, pdb)
  {
    m_sym_offset = read_u32 (rec_data + PDB_SYMBOL_REF_SYM_OFFSET_OFFS);
    m_mod_index = read_u16 (rec_data + PDB_SYMBOL_REF_MOD_INDEX_OFFS);
    set_name (PDB_SYMBOL_REF_NAME_OFFS);
  }

  void dump ()
  {
    gdb_printf ("  mod=%u/%u", m_mod_index, m_sym_offset);
    dump_name (raw_name);
  }

private:
  uint32_t m_sym_offset;
  uint16_t m_mod_index;
};

/* S_DATAREF: reference to a data symbol in a module stream.
   Layout matches S_PROCREF, so this reuses pdb_procref_sym parsing.  */
struct pdb_dataref_sym final : pdb_procref_sym
{
  using pdb_procref_sym::pdb_procref_sym;
};

/* Handle S_GPROC32 / S_LPROC32 / S_GPROC32_ID / S_LPROC32_ID, whose body
   pdb_sym_body_valid has checked.  Opens a scope; the matching S_END will
   close it.  */

void
pdb_sym_parser::handle_func_sym (gdb_byte *rec_data, uint16_t rectype)
{
  pdb_func_sym fsym (rec_data, rectype, m_pdb, m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      fsym.dump ();
      return;
    }

  if (!m_pdb->section_valid (fsym.sect_num))
    {
      pdb_complaint ("bad section %u for function '%s'", fsym.sect_num,
		     fsym.name);
      push_empty_scope ();
      return;
    }

  /* Skip a function whose range runs past the end of its section.  Such
     a range would make the function's block, and its compunit's, claim
     the addresses of other code.  */
  if (!m_pdb->range_in_section (fsym.sect_num, fsym.sect_offs, fsym.code_sz))
    {
      pdb_complaint ("function '%s' at %u:0x%x, 0x%x bytes, runs past "
		     "its section", fsym.name, fsym.sect_num, fsym.sect_offs,
		     fsym.code_sz);
      push_empty_scope ();
      return;
    }

  reset_frame_regs ();

  CORE_ADDR start = m_pdb->map_section_offset_to_pc (fsym.sect_num,
						     fsym.sect_offs);
  auto *sym = fsym.create_gdb_sym (start);

  /* Determine how many S_REGREL32 records are function parameters.
     Look up the function's TPI type record to get parmcount.  */
  m_remaining_params = pdb_tpi_get_func_param_count (m_pdb, fsym.type_index);

  CORE_ADDR end = start + fsym.code_sz;
  m_cu->push_context (start);
  m_cu->set_current_context_function (sym);

  if (m_func_ranges != nullptr)
    m_func_ranges->push_back ({ start, end });

  pdb_scope_frame frame { end };
  frame.start = start;
  m_scope_stack.push_back (frame);
}

/* Print an S_PUB32 record when dumping, and do nothing otherwise.
   pdb_build_minsyms makes minimal symbols from S_PUB32 records, and the
   typed S_GPROC32 and S_GDATA32 records give the full symbols.  */

void
pdb_sym_parser::handle_pub_sym (gdb_byte *rec_data, uint16_t rectype)
{
  if ((flags & PDB_DUMP_SYM) == 0)
    return;

  pdb_pub_sym sym (rec_data, rectype, m_pdb, m_cu);
  sym.dump ();
}

/* Handle S_GDATA32 / S_LDATA32 / S_GTHREAD32 / S_LTHREAD32.  */

void
pdb_sym_parser::handle_var_sym (gdb_byte *rec_data, uint16_t rectype,
			       const char *alias)
{
  pdb_var_sym sym (rec_data, rectype, m_pdb, m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      return;
    }

  sym.create_gdb_sym (!m_scope_stack.empty (), alias);
}

/* Handle S_LOCAL.  Updates m_last_local so subsequent
   S_DEFRANGE* records can add location entries to the symbol's baton.
   Allocates the baton with entries=nullptr; DEFRANGE handlers fill it in.  */

void
pdb_sym_parser::handle_local_sym (gdb_byte *rec_data, uint16_t rectype)
{
  pdb_local_sym sym (rec_data, rectype, m_pdb, m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      m_last_local = nullptr;
      return;
    }

  if (m_scope_stack.empty ())
    {
      pdb_complaint ("local '%s' is outside any procedure",
		     sym.name != nullptr ? sym.name : "");
      m_last_local = nullptr;
      return;
    }

  auto *gdb_sym = sym.create_gdb_sym ();
  if (sym.name != nullptr && !m_scope_stack.empty ())
    m_scope_stack.back ().local_names.insert (sym.name);

  /* If the compiler marked this variable as optimized out, keep it as
     LOC_OPTIMIZED_OUT and leave m_last_local null so subsequent DEFRANGE
     records are skipped.  */
  if (sym.flags & CV_LVARFLAG_OPT_OUT)
    {
      add_symbol_to_list (gdb_sym, m_cu->get_local_symbols ());
      m_last_local = nullptr;
      return;
    }

  /* Allocate the loclist baton with no entries.  S_DEFRANGE* records will add
     parsed entries via pdb_add_loc_entry.  */
  pdb_loclist_baton *baton = OBSTACK_ZALLOC (&m_pdb->objfile->objfile_obstack,
					     pdb_loclist_baton);
  baton->entries = nullptr;
  baton->pdb = m_pdb;

  SYMBOL_LOCATION_BATON (gdb_sym) = baton;
  gdb_sym->set_loc_class_index (pdb_loclist_index);
  add_symbol_to_list (gdb_sym, m_cu->get_local_symbols ());
  m_last_local = gdb_sym;
}

/* Handle S_REGREL32: a variable at an offset from a register.  */

void
pdb_sym_parser::handle_regrel_sym (gdb_byte *rec_data, uint16_t rectype)
{
  pdb_regrel_sym sym (rec_data, rectype, m_pdb, m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      return;
    }

  /* Skip the legacy S_REGREL32 if S_LOCAL already created this variable.  */
  if (local_already_defined (sym.name))
    return;

  auto *gdb_sym = sym.create_gdb_sym ();

  /* The first m_remaining_params S_REGREL32 records after a function start
     are parameters (including implicit 'this' for member functions).  */
  if (m_remaining_params > 0)
    {
      gdb_sym->set_is_argument (true);
      m_remaining_params--;
    }
}

/* Handle S_REGISTER: variable in a register.  */

void
pdb_sym_parser::handle_register_sym (gdb_byte *rec_data, uint16_t rectype)
{
  pdb_register_sym sym (rec_data, rectype, m_pdb, m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      return;
    }

  /* Skip if S_LOCAL already created this variable.  */
  if (local_already_defined (sym.name))
    return;

  sym.create_gdb_sym ();
}

/* Handle S_CONSTANT: compile-time constant.  */

void
pdb_sym_parser::handle_const_sym (gdb_byte *rec_data, uint16_t rectype,
				  uint16_t reclen)
{
  pdb_constant_sym sym (rec_data, rectype, m_pdb, m_cu, reclen);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      return;
    }

  sym.create_gdb_sym (!m_scope_stack.empty ());
}

/* Handle S_LABEL32.  */

void
pdb_sym_parser::handle_label_sym (gdb_byte *rec_data, uint16_t rectype)
{
  pdb_label_sym sym (rec_data, rectype, m_pdb, m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      return;
    }

  sym.create_gdb_sym ();
}

/* Handle S_BLOCK32.
   Opens a nested scope; the matching S_END will close it.  */

void
pdb_sym_parser::handle_block_sym (gdb_byte *rec_data, uint16_t rectype)
{
  pdb_block_sym sym (rec_data, rectype, m_pdb, m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      return;
    }

  /* A block belongs to a procedure, an inline site or another block.  At
     the top level it would have no enclosing scope to lie inside.  */
  if (m_scope_stack.empty ())
    {
      pdb_complaint ("PDB: block at %u:0x%x is outside any procedure",
		     sym.sect_num, sym.sect_offs);
      push_empty_scope ();
      return;
    }

  /* A block in a scope that makes no block, such as an inline site without
     code ranges or a skipped procedure, would attach to the enclosing
     block, which holds other code.  */
  const pdb_scope_frame &parent = m_scope_stack.back ();
  if (parent.end == 0)
    {
      push_empty_scope ();
      return;
    }

  if (!m_pdb->range_in_section (sym.sect_num, sym.sect_offs, sym.code_sz))
    {
      pdb_complaint ("PDB: block at %u:0x%x, 0x%x bytes, is not within a "
		     "section", sym.sect_num, sym.sect_offs, sym.code_sz);
      push_empty_scope ();
      return;
    }

  CORE_ADDR start = m_pdb->map_section_offset_to_pc (sym.sect_num,
						     sym.sect_offs);
  CORE_ADDR end = start + sym.code_sz;
  if (start < parent.start || end > parent.end)
    {
      pdb_complaint ("PDB: block at %u:0x%x, 0x%x bytes, is outside its "
		     "enclosing scope", sym.sect_num, sym.sect_offs,
		     sym.code_sz);
      push_empty_scope ();
      return;
    }

  m_cu->push_context (start);
  pdb_scope_frame frame { end };
  frame.start = start;
  m_scope_stack.push_back (frame);
}

/* Handle S_THUNK32.  Opens a scope; the matching S_END will close it.  */

void
pdb_sym_parser::handle_thunk_sym (gdb_byte *rec_data, uint16_t rectype)
{
  if (flags & PDB_DUMP_SYM)
    {
      pdb_thunk_sym (rec_data, rectype, m_pdb).dump ();
      return;
    }

  push_empty_scope ();
}

/* Open a scope with no code range and no symbols, for a record whose own
   scope is not read; see pdb_sym_opens_scope.  */

void
pdb_sym_parser::push_empty_scope ()
{
  m_cu->push_context (0);
  m_scope_stack.push_back ({ 0 });
}

/* Handle S_END / S_INLINESITE_END / S_PROC_ID_END.
   Close the innermost open scope.  */

void
pdb_sym_parser::handle_scope_end_sym (gdb_byte *rec_data, uint16_t rectype)
{
  if (flags & PDB_DUMP_SYM)
    {
      pdb_scope_end_sym (rec_data, rectype, m_pdb).dump ();
      return;
    }

  if (!m_scope_stack.empty ())
    {
      pdb_scope_frame frame = m_scope_stack.back ();
      m_scope_stack.pop_back ();
      /* Thunks and inline sites open scopes with end 0.  For such a scope
	 buildsym would make a block that starts where its parent starts
	 and ends at 0, and the blockvector would give that block every
	 address from the parent's start up.  So the scope's symbols are
	 dropped; with no symbols and the block not required, pop_context
	 makes no block.  */
      if (frame.end == 0)
	m_cu->get_local_symbols ().clear ();
      m_cu->pop_context (frame.end, nullptr, frame.end != 0);
    }
}

/* Handle S_DEFRANGE_REGISTER_REL: attach register-relative location
   to the most recent S_LOCAL symbol.  On success, adds the symbol to the
   local symbols list.  */

void
pdb_sym_parser::handle_defrange_regrel (gdb_byte *rec_data, uint16_t reclen)
{
  pdb_defrange_regrel_sym sym (rec_data, S_DEFRANGE_REGISTER_REL, m_pdb, reclen,
			       m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      return;
    }

  sym.create_gdb_sym (m_last_local);
}

/* Handle S_DEFRANGE_REGISTER.  Attach the register location to the most
   recent S_LOCAL symbol.  */

void
pdb_sym_parser::handle_defrange_reg (gdb_byte *rec_data, uint16_t reclen)
{
  pdb_defrange_reg_sym sym (rec_data, S_DEFRANGE_REGISTER, m_pdb, reclen, m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      return;
    }

  sym.create_gdb_sym (m_last_local);
}

/* Handle S_DEFRANGE_FRAMEPOINTER_REL.  Attach the frame-relative location,
   with its code range and gaps, to the most recent S_LOCAL symbol.  */

void
pdb_sym_parser::handle_defrange_fprel (gdb_byte *rec_data, uint16_t reclen)
{
  pdb_defrange_fprel_sym sym (rec_data, S_DEFRANGE_FRAMEPOINTER_REL, m_pdb,
			      reclen, m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      return;
    }

  sym.create_gdb_sym (m_last_local, frame_regnum_for (m_last_local));
}

/* Handle S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE.  Attach the
   frame-relative location, which is valid in the whole function, to the
   most recent S_LOCAL symbol.  */

void
pdb_sym_parser::handle_defrange_fprel_fullscope (gdb_byte *rec_data)
{
  pdb_defrange_fprel_fullscope_sym sym (rec_data,
					S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE,
					m_pdb, m_cu);

  if (flags & PDB_DUMP_SYM)
    {
      sym.dump ();
      return;
    }

  sym.create_gdb_sym (m_last_local, frame_regnum_for (m_last_local));
}

/* Handle S_PROCREF / S_LPROCREF.  */

void
pdb_sym_parser::handle_procref_sym (gdb_byte *rec_data, uint16_t rectype)
{
  pdb_procref_sym rsym (rec_data, rectype, m_pdb);

  if (flags & PDB_DUMP_SYM)
    rsym.dump ();
}

/* Handle S_DATAREF.  */

void
pdb_sym_parser::handle_dataref_sym (gdb_byte *rec_data, uint16_t rectype)
{
  pdb_dataref_sym rsym (rec_data, rectype, m_pdb);

  if (flags & PDB_DUMP_SYM)
    rsym.dump ();
}

/* S_FRAMEPROC: set the frame registers of the procedure being read.  A
   local whose location is frame-relative is at an offset from
   cur_frame_gdb_regnum, which is also what CV_REG_VFRAME stands for; a
   frame-relative parameter is at an offset from
   cur_param_frame_gdb_regnum.  S_FRAMEPROC names both registers in its
   flags, bits 14-15 for locals and 16-17 for parameters; an encoding the
   architecture does not map gives its default frame register.

   Usually both are RSP.  They differ when the procedure realigns its
   stack.  For a local declared __declspec(align(64)), clang-cl's code
   sets RBP to a fixed offset from RSP and then rounds RSP down to a
   multiple of 64.  The rounding removes 0 to 63 bytes, unknown until run
   time, so the distance from RSP to the caller's part of the stack is not
   fixed.  S_FRAMEPROC then gives RSP for locals and RBP for parameters.  */

void
pdb_sym_parser::handle_frameproc_sym (gdb_byte *rec_data)
{
  gdbarch *gdbarch = m_pdb->objfile->arch ();
  uint32_t fp_flags = read_u32 (rec_data + PDB_SYMBOL_FRAMEPROC_FLAGS_OFFS);

  auto decode = [&] (int shift) -> int
    {
      uint32_t enc = (fp_flags >> shift) & PDB_FRAMEPROC_BP_MASK;

      int regnum = -1;
      if (gdbarch_codeview_local_base_pointer_regnum_p (gdbarch))
	regnum = gdbarch_codeview_local_base_pointer_regnum (gdbarch, enc);
      if (regnum < 0 && gdbarch_codeview_default_frame_regnum_p (gdbarch))
	regnum = gdbarch_codeview_default_frame_regnum (gdbarch);

      return regnum;
    };

  int regnum = decode (PDB_FRAMEPROC_LOCAL_BP_SHIFT);
  int param_regnum = decode (PDB_FRAMEPROC_PARAM_BP_SHIFT);

  cur_frame_gdb_regnum = regnum;
  cur_param_frame_gdb_regnum = param_regnum;

  if (flags & PDB_DUMP_SYM)
    {
      const char *fp_name
	= (regnum >= 0 ? gdbarch_register_name (gdbarch, regnum) : "?");
      const char *pfp_name
	= (param_regnum >= 0 ? gdbarch_register_name (gdbarch, param_regnum)
			     : "?");
      gdb_printf ("  frame size:%u local_fp:%s param_fp:%s\n",
		  read_u32 (rec_data + PDB_SYMBOL_FRAMEPROC_FRAME_SIZE_OFFS),
		  fp_name, pfp_name);
    }
}

/* Dump name for symbol types not yet handled by the reader.  */

static void
handle_sym_dump (const gdb_byte *rec_data, uint32_t name_offset,
		 pdb_sym_flags flags)
{
  if (flags & PDB_DUMP_SYM)
    {
      gdb_printf ("  {unsupported}");
      pdb_sym::dump_name (CSTR (rec_data + name_offset));
    }
}

/* See pdb-internal.h.  */

std::string
pdb_sym_rec_type_name (uint16_t rectype)
{
  switch (rectype)
    {
    case S_SKIP:
      return "S_SKIP";
    case S_GPROC32:
      return "S_GPROC32";
    case S_LPROC32:
      return "S_LPROC32";
    case S_GPROC32_ID:
      return "S_GPROC32_ID";
    case S_LPROC32_ID:
      return "S_LPROC32_ID";
    case S_GDATA32:
      return "S_GDATA32";
    case S_LDATA32:
      return "S_LDATA32";
    case S_LOCAL:
      return "S_LOCAL";
    case S_UDT:
      return "S_UDT";
    case S_BLOCK32:
      return "S_BLOCK32";
    case S_REGREL32:
      return "S_REGREL32";
    case S_PUB32:
      return "S_PUB32";
    case S_REGISTER:
      return "S_REGISTER";
    case S_CONSTANT:
      return "S_CONSTANT";
    case S_LABEL32:
      return "S_LABEL32";
    case S_END:
      return "S_END";
    case S_INLINESITE:
      return "S_INLINESITE";
    case S_INLINESITE_END:
      return "S_INLINESITE_END";
    case S_PROC_ID_END:
      return "S_PROC_ID_END";
    case S_THUNK32:
      return "S_THUNK32";
    case S_DEFRANGE_REGISTER:
      return "S_DEFRANGE_REGISTER";
    case S_DEFRANGE_REGISTER_REL:
      return "S_DEFRANGE_REGISTER_REL";
    case S_PROCREF:
      return "S_PROCREF";
    case S_LPROCREF:
      return "S_LPROCREF";
    case S_DATAREF:
      return "S_DATAREF";
    case S_ANNOTATIONREF:
      return "S_ANNOTATIONREF";
    case S_OBJNAME:
      return "S_OBJNAME";
    case S_COMPILE2:
      return "S_COMPILE2";
    case S_COMPILE3:
      return "S_COMPILE3";
    case S_ENVBLOCK:
      return "S_ENVBLOCK";
    case S_UNAMESPACE:
      return "S_UNAMESPACE";
    case S_BPREL32:
      return "S_BPREL32";
    case S_LTHREAD32:
      return "S_LTHREAD32";
    case S_GTHREAD32:
      return "S_GTHREAD32";
    case S_LMANDATA:
      return "S_LMANDATA";
    case S_GMANDATA:
      return "S_GMANDATA";
    case S_BUILDINFO:
      return "S_BUILDINFO";
    case S_FRAMEPROC:
      return "S_FRAMEPROC";
    case S_CALLSITEINFO:
      return "S_CALLSITEINFO";
    case S_FILESTATIC:
      return "S_FILESTATIC";
    case S_EXPORT:
      return "S_EXPORT";
    case S_SECTION:
      return "S_SECTION";
    case S_COFFGROUP:
      return "S_COFFGROUP";
    case S_TRAMPOLINE:
      return "S_TRAMPOLINE";
    case S_FRAMECOOKIE:
      return "S_FRAMECOOKIE";
    case S_HEAPALLOCSITE:
      return "S_HEAPALLOCSITE";
    case S_CALLEES:
      return "S_CALLEES";
    case S_CALLERS:
      return "S_CALLERS";
    case S_POGODATA:
      return "S_POGODATA";
    case S_INLINESITE2:
      return "S_INLINESITE2";
    case S_TOKENREF:
      return "S_TOKENREF";
    case S_GMANPROC:
      return "S_GMANPROC";
    case S_LMANPROC:
      return "S_LMANPROC";
    case S_COBOLUDT:
      return "S_COBOLUDT";
    case S_MANCONSTANT:
      return "S_MANCONSTANT";
    case S_SEPCODE:
      return "S_SEPCODE";
    case S_DISCARDED:
      return "S_DISCARDED";
    case S_ANNOTATION:
      return "S_ANNOTATION";
    case S_DEFRANGE:
      return "S_DEFRANGE";
    case S_DEFRANGE_SUBFIELD:
      return "S_DEFRANGE_SUBFIELD";
    case S_DEFRANGE_FRAMEPOINTER_REL:
      return "S_DEFRANGE_FRAMEPOINTER_REL";
    case S_DEFRANGE_SUBFIELD_REGISTER:
      return "S_DEFRANGE_SUBFIELD_REGISTER";
    case S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE:
      return "S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE";
    case S_LOCAL_2005:
      return "S_LOCAL_2005";
    case S_DEFRANGE_2005:
      return "S_DEFRANGE_2005";
    case S_DEFRANGE2_2005:
      return "S_DEFRANGE2_2005";
    case S_ARMSWITCHTABLE:
      return "S_ARMSWITCHTABLE";
    case S_MOD_TYPEREF:
      return "S_MOD_TYPEREF";
    case S_REF_MINIPDB:
      return "S_REF_MINIPDB";
    case S_PDBMAP:
      return "S_PDBMAP";
    case S_LPROC32_DPC:
      return "S_LPROC32_DPC";
    case S_LPROC32_DPC_ID:
      return "S_LPROC32_DPC_ID";
    case S_INLINEES:
      return "S_INLINEES";
    case S_FASTLINK:
      return "S_FASTLINK";
    case S_HOTPATCHFUNC:
      return "S_HOTPATCHFUNC";
    case S_FRAMEREG:
      return "S_FRAMEREG";
    case S_ATTR_FRAMEREL:
      return "S_ATTR_FRAMEREL";
    case S_ATTR_REGISTER:
      return "S_ATTR_REGISTER";
    case S_ATTR_REGREL:
      return "S_ATTR_REGREL";
    case S_ATTR_MANYREG:
      return "S_ATTR_MANYREG";
    case S_VFTABLE32:
      return "S_VFTABLE32";
    case S_WITH32:
      return "S_WITH32";
    case S_MANYREG:
      return "S_MANYREG";
    case S_MANYREG2:
      return "S_MANYREG2";
    case S_LOCALSLOT:
      return "S_LOCALSLOT";
    case S_PARAMSLOT:
      return "S_PARAMSLOT";
    default:
      return string_printf ("(unknown:%04x)", rectype);
    }
}

/* Return the minimum number of record-body bytes that RECTYPE's fixed
   fields need to be read safely.  The record body is the bytes that
   follow the 2-byte record type.  For a record whose name is its last
   field (pdb_sym_has_trailing_name), the minimum is the name's offset
   plus one.  Return 0 for records that carry no fixed fields.  */

static size_t
pdb_sym_min_body_size (uint16_t rectype)
{
  switch (rectype)
    {
    case S_GPROC32:
    case S_LPROC32:
    case S_GPROC32_ID:
    case S_LPROC32_ID:
      return PDB_SYMBOL_FUNC_NAME_OFFS + 1;
    case S_PUB32:
      return PDB_SYMBOL_PUB_NAME_OFFS + 1;
    case S_GDATA32:
    case S_LDATA32:
    case S_GTHREAD32:
    case S_LTHREAD32:
      return PDB_SYMBOL_VAR_NAME_OFFS + 1;
    case S_LOCAL:
      return PDB_SYMBOL_LOCAL_NAME_OFFS + 1;
    case S_REGREL32:
      return PDB_SYMBOL_REGREL_NAME_OFFS + 1;
    case S_REGISTER:
      return PDB_SYMBOL_REG_NAME_OFFS + 1;
    case S_LABEL32:
      return PDB_SYMBOL_LABEL_NAME_OFFS + 1;
    case S_BLOCK32:
      return PDB_SYMBOL_BLOCK_NAME_OFFS + 1;
    case S_THUNK32:
      return PDB_SYMBOL_THUNK_NAME_OFFS + 1;
    case S_FRAMEPROC:
      return PDB_SYMBOL_FRAMEPROC_FLAGS_OFFS + 4;
    case S_CONSTANT:
      /* The type index and the smallest numeric leaf.  */
      return PDB_SYMBOL_CONST_VALUE_OFFS + 2;
    case S_DEFRANGE_REGISTER:
      return PDB_SYMBOL_DEFRANGE_REG_GAPS_OFFS;
    case S_DEFRANGE_REGISTER_REL:
      return PDB_SYMBOL_DEFRANGE_REGREL_GAPS_OFFS;
    case S_DEFRANGE_FRAMEPOINTER_REL:
      return PDB_SYMBOL_DEFRANGE_FPREL_GAPS_OFFS;
    case S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE:
      return PDB_SYMBOL_DEFRANGE_FPREL_FULLSCOPE_OFFSET_OFFS + 4;
    case S_PROCREF:
    case S_LPROCREF:
    case S_DATAREF:
      return PDB_SYMBOL_REF_NAME_OFFS + 1;
    case S_OBJNAME:
      return PDB_SYMBOL_OBJNAME_NAME_OFFS + 1;
    case S_BPREL32:
      return PDB_SYMBOL_BPREL_NAME_OFFS + 1;
    case S_LMANDATA:
    case S_GMANDATA:
      return PDB_SYMBOL_VAR_NAME_OFFS + 1;
    case S_SECTION:
      return PDB_SYMBOL_SECTION_NAME_OFFS + 1;
    case S_EXPORT:
      return PDB_SYMBOL_EXPORT_NAME_OFFS + 1;
    case S_COFFGROUP:
      return PDB_SYMBOL_COFFGROUP_NAME_OFFS + 1;
    case S_FILESTATIC:
      return PDB_SYMBOL_FILESTATIC_NAME_OFFS + 1;
    case S_COBOLUDT:
      return PDB_SYMBOL_UDT_NAME_OFFS + 1;
    default:
      return 0;
    }
}

/* Return whether RECTYPE's last field is a NUL-terminated name that
   starts at pdb_sym_min_body_size (RECTYPE) - 1.  */

static bool
pdb_sym_has_trailing_name (uint16_t rectype)
{
  switch (rectype)
    {
    case S_GPROC32:
    case S_LPROC32:
    case S_GPROC32_ID:
    case S_LPROC32_ID:
    case S_PUB32:
    case S_GDATA32:
    case S_LDATA32:
    case S_GTHREAD32:
    case S_LTHREAD32:
    case S_LOCAL:
    case S_REGREL32:
    case S_REGISTER:
    case S_LABEL32:
    case S_BLOCK32:
    case S_THUNK32:
    case S_PROCREF:
    case S_LPROCREF:
    case S_DATAREF:
    case S_OBJNAME:
    case S_BPREL32:
    case S_LMANDATA:
    case S_GMANDATA:
    case S_SECTION:
    case S_EXPORT:
    case S_COFFGROUP:
    case S_FILESTATIC:
    case S_COBOLUDT:
      return true;
    default:
      return false;
    }
}

/* Return whether the BODY_SIZE-byte body at BODY of a RECTYPE record
   holds its fixed fields and, if the record has a name, its whole
   name.  */

static bool
pdb_sym_body_valid (uint16_t rectype, const gdb_byte *body, size_t body_size)
{
  size_t min_body = pdb_sym_min_body_size (rectype);
  if (body_size < min_body)
    return false;

  return (!pdb_sym_has_trailing_name (rectype)
	  || memchr (body + min_body - 1, 0, body_size - (min_body - 1))
	       != nullptr);
}

/* Whether a RECTYPE record opens a scope that an S_END or S_PROC_ID_END
   closes.  A record skipped as unsupported or malformed still opens one,
   so that its end does not close the enclosing scope.  */

static bool
pdb_sym_opens_scope (uint16_t rectype)
{
  switch (rectype)
    {
    case S_GPROC32:
    case S_LPROC32:
    case S_GPROC32_ID:
    case S_LPROC32_ID:
    case S_LPROC32_DPC:
    case S_LPROC32_DPC_ID:
    case S_GMANPROC:
    case S_LMANPROC:
    case S_BLOCK32:
    case S_THUNK32:
    case S_WITH32:
    case S_SEPCODE:
    case S_INLINESITE:
    case S_INLINESITE2:
      return true;
    default:
      return false;
    }
}

/* CV_CFL_LANG codes carried in the iLanguage field of S_COMPILE*.  D is
   not in Microsoft's list; DMD writes the character 'D'.  */
inline constexpr uint8_t CV_CFL_C = 0x00;
inline constexpr uint8_t CV_CFL_FORTRAN = 0x02;
inline constexpr uint8_t CV_CFL_MASM = 0x03;
inline constexpr uint8_t CV_CFL_PASCAL = 0x04;
inline constexpr uint8_t CV_CFL_OBJC = 0x11;
inline constexpr uint8_t CV_CFL_RUST = 0x15;
inline constexpr uint8_t CV_CFL_GO = 0x16;
inline constexpr uint8_t CV_CFL_D = 'D';

/* iLanguage is the low byte of the flags dword, which is the first
   field of S_COMPILE*.  */
inline constexpr auto PDB_SYMBOL_COMPILE_FLAGS_OFFS = 0;

/* Map a CV_CFL_LANG code to a GDB language.  CV_CFL_CXX, and the codes of
   languages GDB does not know, map to C++.  */

static enum language
pdb_cv_lang_to_language (uint8_t cv_lang)
{
  switch (cv_lang)
    {
    case CV_CFL_C:
      return language_c;
    case CV_CFL_FORTRAN:
      return language_fortran;
    case CV_CFL_MASM:
      return language_asm;
    case CV_CFL_PASCAL:
      return language_pascal;
    case CV_CFL_OBJC:
      return language_objc;
    case CV_CFL_RUST:
      return language_rust;
    case CV_CFL_GO:
      return language_go;
    case CV_CFL_D:
      return language_d;
    default:
      return language_cplus_;
    }
}

/* See pdb-internal.h.  */

enum language
pdb_module_language (pdb_per_objfile *pdb, pdb_module_info *mod_info)
{
  if (mod_info->language != language_unknown)
    return mod_info->language;

  mod_info->language = language_cplus_;
  gdb::byte_vector scratch;
  std::optional<pdb_module_record> compile
    = pdb_module_find_record (pdb, mod_info, [] (uint16_t kind)
	{
	  return kind == S_COMPILE2 || kind == S_COMPILE3;
	}, scratch);
  if (compile.has_value ()
      && compile->data_size > PDB_SYMBOL_COMPILE_FLAGS_OFFS)
    mod_info->language
      = pdb_cv_lang_to_language (read_u8 (compile->data
					  + PDB_SYMBOL_COMPILE_FLAGS_OFFS));

  return mod_info->language;
}

/* See pdb-internal.h.  */

std::optional<pdb_module_record>
pdb_module_find_record (pdb_per_objfile *pdb, pdb_module_info *mod_info,
			gdb::function_view<bool (uint16_t)> wanted,
			gdb::byte_vector &scratch)
{
  uint16_t stream = mod_info->stream_number;
  uint32_t syms_end = mod_info->sym_byte_size;
  if (stream == MODI_NO_STREAM || stream >= pdb->streams.size ()
      || syms_end > pdb->streams[stream].size)
    return std::nullopt;

  uint32_t off = PDB_MODULE_SYMBOLS_OFFS;
  while (off + PDB_RECORD_HDR_SIZE <= syms_end)
    {
      const gdb_byte *rec
	= pdb_stream_bytes (pdb, stream, off, PDB_RECORD_HDR_SIZE, scratch);
      size_t rec_size = read_u16 (rec) + sizeof (uint16_t);
      if (rec_size > syms_end - off)
	return std::nullopt;

      rec = pdb_stream_bytes (pdb, stream, off, rec_size, scratch);
      std::optional<pdb_sym_record_hdr> hdr
	= pdb_parse_sym_record_hdr (rec, rec + rec_size);
      if (!hdr.has_value ())
	return std::nullopt;

      if (wanted (hdr->type))
	return pdb_module_record { hdr->type, rec + PDB_RECORD_DATA_OFFS,
				   rec_size - PDB_RECORD_DATA_OFFS };

      off += rec_size;
    }

  return std::nullopt;
}

/* See pdb-internal.h.  */

const char *
pdb_module_producer (pdb_per_objfile *pdb, pdb_module_info *mod_info)
{
  gdb::byte_vector scratch;
  std::optional<pdb_module_record> compile
    = pdb_module_find_record (pdb, mod_info, [] (uint16_t kind)
	{
	  return kind == S_COMPILE2 || kind == S_COMPILE3;
	}, scratch);
  if (!compile.has_value ())
    return nullptr;

  size_t offs = (compile->kind == S_COMPILE3
		 ? PDB_SYMBOL_COMPILE3_VERSTR_OFFS
		 : PDB_SYMBOL_COMPILE2_VERSTR_OFFS);
  if (offs >= compile->data_size)
    return nullptr;

  const char *ver = pdb_extract_string (compile->data + offs,
					compile->data + compile->data_size);
  if (ver == nullptr || *ver == '\0')
    return nullptr;

  return obstack_strdup (&pdb->objfile->objfile_obstack, ver);
}

/* Return where the code range begins in an S_DEFRANGE_FRAMEPOINTER_REL,
   S_DEFRANGE_REGISTER or S_DEFRANGE_REGISTER_REL record of kind TYPE, as
   an offset in the record's data, or 0 for any other kind.  */

static uint32_t
pdb_defrange_range_offs (uint16_t type)
{
  switch (type)
    {
    case S_DEFRANGE_FRAMEPOINTER_REL:
      return PDB_SYMBOL_DEFRANGE_FPREL_OFFSTART_OFFS;
    case S_DEFRANGE_REGISTER:
      return PDB_SYMBOL_DEFRANGE_REG_RANGE_OFFS;
    case S_DEFRANGE_REGISTER_REL:
      return PDB_SYMBOL_DEFRANGE_REGREL_RANGE_OFFS;
    default:
      return 0;
    }
}

/* Return true if TYPE is one of the S_DEFRANGE_* kinds, including those the
   reader does not use.  The records of a local follow its S_LOCAL, and the
   sequence ends at the first record of another kind.  */

static bool
pdb_is_defrange_record (uint16_t type)
{
  switch (type)
    {
    case S_DEFRANGE:
    case S_DEFRANGE_SUBFIELD:
    case S_DEFRANGE_REGISTER:
    case S_DEFRANGE_FRAMEPOINTER_REL:
    case S_DEFRANGE_SUBFIELD_REGISTER:
    case S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE:
    case S_DEFRANGE_REGISTER_REL:
      return true;
    default:
      return false;
    }
}

/* Find a procedure's prologue end from its parameters' location records
   (see pdb_prologue_end).  Return its section offset, or nothing.

   DATA points just past the procedure record and END past the module's
   last record; SEG and OFF are the procedure's section and offset.  After
   the procedure record come its S_FRAMEPROC, then for each parameter an
   S_LOCAL with the parameter flag followed by its S_DEFRANGE_* records.
   The scan stops at the first record that is none of these.  An empty
   frame is an S_FRAMEPROC with frame size 0 and no frame register.
   A parameter located over the whole scope is readable from the first
   instruction, so it does not constrain the end.  S_DEFRANGE_SUBFIELD_REGISTER
   describes a single member.  Its range does not contribute a start
   address to this inference.

   WANT_RANGE is true from a parameter's S_LOCAL until its first range is
   seen.  EMPTY_FRAME is true while S_FRAMEPROC has reported an empty frame
   and no parameter has been seen.  */

static std::optional<uint32_t>
pdb_infer_prologue_end (gdb_byte *data, const gdb_byte *end, uint16_t seg,
			uint32_t off)
{
  uint32_t common = 0;
  bool want_range = false;
  bool empty_frame = false;
  int located = 0;

  while (data + PDB_RECORD_HDR_SIZE <= end)
    {
      auto hdr = pdb_parse_sym_record_hdr (data, end);
      if (!hdr)
	return {};

      size_t rec_size = hdr->rec_size ();
      gdb_byte *rec = data + PDB_RECORD_DATA_OFFS;
      size_t body = rec_size - PDB_RECORD_DATA_OFFS;
      uint32_t range_offs = pdb_defrange_range_offs (hdr->type);

      if (range_offs != 0)
	{
	  /* Only the first range of each parameter marks where it starts
	     being readable; later ones continue an already-counted one.  */
	  if (want_range)
	    {
	      if (body < range_offs + CV_RANGE_CBRANGE_OFFS + 2
		  || read_u16 (rec + range_offs + CV_RANGE_ISECT_OFFS) != seg)
		return {};

	      uint32_t start = read_u32 (rec + range_offs
					 + CV_RANGE_OFF_START_OFFS);
	      if (located != 0 && start != common)
		return {};

	      common = start;
	      located++;
	      want_range = false;
	    }
	}
      else if (hdr->type == S_LOCAL)
	{
	  if (body < PDB_SYMBOL_LOCAL_NAME_OFFS)
	    return {};
	  if ((read_u16 (rec + PDB_SYMBOL_LOCAL_FLAGS_OFFS)
	       & CV_LVARFLAG_IS_PARAM) == 0)
	    break;
	  want_range = true;
	  empty_frame = false;
	}
      else if (hdr->type == S_FRAMEPROC)
	{
	  if (body < PDB_SYMBOL_FRAMEPROC_FLAGS_OFFS + 4)
	    return {};

	  uint32_t frame_size
	    = read_u32 (rec + PDB_SYMBOL_FRAMEPROC_FRAME_SIZE_OFFS);
	  uint32_t fp_flags = read_u32 (rec + PDB_SYMBOL_FRAMEPROC_FLAGS_OFFS);

	  empty_frame
	    = (frame_size == 0
	       && ((fp_flags >> PDB_FRAMEPROC_LOCAL_BP_SHIFT)
		   & PDB_FRAMEPROC_BP_MASK) == 0
	       && ((fp_flags >> PDB_FRAMEPROC_PARAM_BP_SHIFT)
		   & PDB_FRAMEPROC_BP_MASK) == 0);
	}
      else if (hdr->type == S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE)
	want_range = false;
      else if (!pdb_is_defrange_record (hdr->type))
	break;

      data += rec_size;
    }

  if (located != 0)
    return common;
  if (empty_frame && !want_range)
    return off;

  return {};
}

/* See pdb-internal.h.  */

void
pdb_collect_prologue_ends (pdb_per_objfile *pdb, pdb_module_info *mod_info,
			   gdb_byte *module_stream,
			   std::unordered_map<CORE_ADDR,
					      pdb_prologue_end> *out)
{
  gdb_byte *data = module_stream + PDB_MODULE_SYMBOLS_OFFS;
  const gdb_byte *end = module_stream + mod_info->sym_byte_size;

  while (data + PDB_RECORD_HDR_SIZE <= end)
    {
      auto hdr = pdb_parse_sym_record_hdr (data, end);
      if (!hdr)
	break;

      size_t rec_size = hdr->rec_size ();
      gdb_byte *rec = data + PDB_RECORD_DATA_OFFS;
      size_t body = rec_size - PDB_RECORD_DATA_OFFS;

      switch (hdr->type)
	{
	case S_GPROC32:
	case S_LPROC32:
	case S_GPROC32_ID:
	case S_LPROC32_ID:
	  if (pdb_sym_body_valid (hdr->type, rec, body))
	    {
	      uint32_t dbg_start
		= read_u32 (rec + PDB_SYMBOL_FUNC_DBGSTART_OFFS);
	      uint32_t code_size
		= read_u32 (rec + PDB_SYMBOL_FUNC_CODE_SIZE_OFFS);
	      uint32_t off = read_u32 (rec + PDB_SYMBOL_FUNC_SECTION_OFFS_OFFS);
	      uint16_t seg = read_u16 (rec + PDB_SYMBOL_FUNC_SECTION_NUM_OFFS);
	      bool inferred = false;

	      /* clang-cl leaves DbgStart 0 for most procedures; cl sets it.
		 Without it, find the end from the parameters' ranges.  */
	      if (dbg_start == 0)
		{
		  auto at = pdb_infer_prologue_end (data + rec_size, end, seg,
						    off);
		  if (at.has_value () && *at >= off)
		    {
		      dbg_start = *at - off;
		      inferred = true;
		    }
		}

	      if ((inferred ? dbg_start < code_size
			    : (dbg_start != 0 && dbg_start < code_size))
		  && (uint64_t) off + dbg_start <= UINT32_MAX)
		{
		  CORE_ADDR start = pdb->map_section_offset_to_pc (seg, off);
		  CORE_ADDR after
		    = pdb->map_section_offset_to_pc (seg, off + dbg_start);
		  if (start != 0 && after != 0)
		    out->emplace (start, pdb_prologue_end { after, inferred });
		}
	    }
	  break;

	default:
	  break;
	}

      data += rec_size;
    }
}

/* See pdb-internal.h.  */

void
pdb_parse_symbols (pdb_per_objfile *pdb, pdb_module_info *mod_info,
		   gdb_byte *module_stream, buildsym_compunit *cu,
		   pdb_sym_flags flags, pdb_range_pair_vec *func_ranges,
		   enum language lang, pdb_symbol_lines *sym_lines)
{
  /* The symbols follow the stream's 4-byte CodeView signature.  */
  if (mod_info->sym_byte_size < PDB_MODULE_SYMBOLS_OFFS)
    return;

  gdb_byte *syms_start = module_stream + PDB_MODULE_SYMBOLS_OFFS;
  const gdb_byte *syms_end = module_stream + mod_info->sym_byte_size;
  pdb_sym_parser parser (pdb, cu, flags, func_ranges, lang,
			 sym_lines);
  scoped_restore restore_parser
    = make_scoped_restore (&pdb->cur_parser, &parser);

  /* Read each record's two header values, reclen and rectype.  Each
     iteration checks that both values are available.  */
  gdb_byte *data = syms_start;
  while (data + PDB_RECORD_HDR_SIZE <= syms_end)
    {
      QUIT;
      auto hdr = pdb_parse_sym_record_hdr (data, syms_end);
      if (!hdr)
	{
	  pdb_load_diagnostic (pdb->objfile,
			       "bad record header at offset %td, stopping",
			       (ptrdiff_t) (data - syms_start));
	  break;
	}
      uint16_t reclen = hdr->len;
      uint16_t rectype = hdr->type;
      size_t rec_size = hdr->rec_size ();

      gdb_byte *rec_data = data + PDB_RECORD_DATA_OFFS;

      /* In dump mode, print the record header before dispatching.  */
      if (flags & PDB_DUMP_SYM)
	{
	  auto rec_name = pdb_sym_rec_type_name (rectype);
	  gdb_printf ("    %-38s len:%u", rec_name.c_str (), reclen);
	}

      /* Reject records too small to hold their fixed fields, or whose name
	 runs past the record, before any handler reads them.  */
      size_t body_size = rec_size - PDB_RECORD_DATA_OFFS;
      if (!pdb_sym_body_valid (rectype, rec_data, body_size))
	{
	  if (flags & PDB_DUMP_SYM)
	    gdb_printf ("  {truncated}\n");
	  else
	    {
	      pdb_complaint ("truncated %s record (body=%zu), skipping",
			     pdb_sym_rec_type_name (rectype).c_str (),
			     body_size);
	      if (pdb_sym_opens_scope (rectype))
		parser.push_empty_scope ();
	    }
	  data += rec_size;
	  continue;
	}

      switch (rectype)
	{
	case S_GPROC32:
	case S_LPROC32:
	case S_GPROC32_ID:
	case S_LPROC32_ID:
	  parser.handle_func_sym (rec_data, rectype);
	  break;

	case S_PUB32:
	  parser.handle_pub_sym (rec_data, rectype);
	  break;

	case S_GDATA32:
	case S_LDATA32:
	case S_GTHREAD32:
	case S_LTHREAD32:
	  parser.handle_var_sym (rec_data, rectype);
	  break;

	case S_LOCAL:
	  parser.handle_local_sym (rec_data, rectype);
	  break;

	case S_DEFRANGE_REGISTER:
	  parser.handle_defrange_reg (rec_data, reclen);
	  break;

	case S_DEFRANGE_REGISTER_REL:
	  parser.handle_defrange_regrel (rec_data, reclen);
	  break;

	case S_DEFRANGE_FRAMEPOINTER_REL:
	  parser.handle_defrange_fprel (rec_data, reclen);
	  break;

	case S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE:
	  parser.handle_defrange_fprel_fullscope (rec_data);
	  break;

	case S_REGREL32:
	  parser.handle_regrel_sym (rec_data, rectype);
	  break;

	case S_REGISTER:
	  parser.handle_register_sym (rec_data, rectype);
	  break;

	case S_CONSTANT:
	  parser.handle_const_sym (rec_data, rectype, reclen);
	  break;

	case S_LABEL32:
	  parser.handle_label_sym (rec_data, rectype);
	  break;

	case S_BLOCK32:
	  parser.handle_block_sym (rec_data, rectype);
	  break;

	case S_THUNK32:
	  parser.handle_thunk_sym (rec_data, rectype);
	  break;

	/* Inline sites are not read.  Each opens an empty scope, so that its
	   S_INLINESITE_END closes that scope and not the enclosing one.  */
	case S_INLINESITE:
	case S_INLINESITE2:
	  if (flags & PDB_DUMP_SYM)
	    gdb_printf ("  {unsupported}\n");
	  else
	    parser.push_empty_scope ();
	  break;

	case S_END:
	case S_INLINESITE_END:
	case S_PROC_ID_END:
	  parser.handle_scope_end_sym (rec_data, rectype);
	  break;

	case S_FRAMEPROC:
	  parser.handle_frameproc_sym (rec_data);
	  break;

	/* Records the reader does not read.  The dump prints their names.  */
	case S_OBJNAME:
	  handle_sym_dump (rec_data, PDB_SYMBOL_OBJNAME_NAME_OFFS, flags);
	  break;
	case S_BPREL32:
	  handle_sym_dump (rec_data, PDB_SYMBOL_BPREL_NAME_OFFS, flags);
	  break;
	case S_LMANDATA:
	case S_GMANDATA:
	  handle_sym_dump (rec_data, PDB_SYMBOL_VAR_NAME_OFFS, flags);
	  break;
	case S_SECTION:
	  handle_sym_dump (rec_data, PDB_SYMBOL_SECTION_NAME_OFFS, flags);
	  break;
	case S_EXPORT:
	  handle_sym_dump (rec_data, PDB_SYMBOL_EXPORT_NAME_OFFS, flags);
	  break;
	case S_COFFGROUP:
	  handle_sym_dump (rec_data, PDB_SYMBOL_COFFGROUP_NAME_OFFS, flags);
	  break;
	case S_FILESTATIC:
	  handle_sym_dump (rec_data, PDB_SYMBOL_FILESTATIC_NAME_OFFS, flags);
	  break;
	case S_COBOLUDT:
	  handle_sym_dump (rec_data, PDB_SYMBOL_UDT_NAME_OFFS, flags);
	  break;

	/* Records the reader does not read, and the dump does not decode.  */
	case S_COMPILE2:
	case S_COMPILE3:
	case S_ENVBLOCK:
	case S_BUILDINFO:
	case S_CALLSITEINFO:
	case S_TRAMPOLINE:
	case S_FRAMECOOKIE:
	case S_HEAPALLOCSITE:
	case S_CALLEES:
	case S_CALLERS:
	case S_POGODATA:
	case S_TOKENREF:
	case S_MANCONSTANT:
	case S_DISCARDED:
	case S_ANNOTATION:
	case S_DEFRANGE:
	case S_DEFRANGE_SUBFIELD:
	case S_DEFRANGE_SUBFIELD_REGISTER:
	case S_ARMSWITCHTABLE:
	case S_MOD_TYPEREF:
	case S_REF_MINIPDB:
	case S_PDBMAP:
	case S_INLINEES:
	case S_FASTLINK:
	case S_HOTPATCHFUNC:
	case S_FRAMEREG:
	case S_DATAREF:
	  if (flags & PDB_DUMP_SYM)
	    gdb_printf ("  {unsupported}\n");
	  break;

	/* Preserve the nesting of unsupported scopes so that each end
	   record closes the correct scope.  */
	case S_GMANPROC:
	case S_LMANPROC:
	case S_LPROC32_DPC:
	case S_LPROC32_DPC_ID:
	case S_WITH32:
	case S_SEPCODE:
	  if (flags & PDB_DUMP_SYM)
	    gdb_printf ("  {unsupported}\n");
	  else
	    parser.push_empty_scope ();
	  break;

	default:
	  if (flags & PDB_DUMP_SYM)
	    gdb_printf ("  {unsupported}\n");
	  break;
	}

      /* End the S_LOCAL and S_DEFRANGE_* sequence at the first record that
	 is none of them.  */
      if (rectype != S_LOCAL && !pdb_is_defrange_record (rectype))
	parser.clear_last_local ();

      data += rec_size;
    }

  /* Close the scopes that no S_END closed.  As at S_END, a scope with no
     code range keeps no symbols.  */
  while (!parser.scope_stack ().empty ())
    {
      CORE_ADDR end_addr = parser.scope_stack ().back ().end;
      parser.scope_stack ().pop_back ();
      if (end_addr == 0)
	cu->get_local_symbols ().clear ();
      cu->pop_context (end_addr, nullptr, end_addr != 0);
    }
}

/* Return the data_alias_names aliases of the S_GDATA32 / S_LDATA32 record
   with body REC_DATA.  */

static std::vector<const char *>
pdb_data_aliases (pdb_per_objfile *pdb, const gdb_byte *rec_data,
		  uint16_t rectype)
{
  std::vector<const char *> result;
  if ((rectype != S_GDATA32 && rectype != S_LDATA32)
      || pdb->data_alias_names.empty ())
    return result;

  uint16_t sect_num = read_u16 (rec_data + PDB_SYMBOL_VAR_SECTION_NUM_OFFS);
  if (!pdb->section_valid (sect_num))
    return result;

  CORE_ADDR unrel = pdb->map_section_offset_unrelocated
    (sect_num, read_u32 (rec_data + PDB_SYMBOL_VAR_SECTION_OFFS_OFFS));
  auto [lo, hi] = pdb->data_alias_names.equal_range (unrel);
  for (auto it = lo; it != hi; ++it)
    result.push_back (it->second);
  return result;
}

/* The module that defines the object of the global data record REC_DATA
   of type RECTYPE, found by its address, or UINT16_MAX.  */

static uint16_t
pdb_record_address_owner (const pdb_per_objfile *pdb,
			  const gdb_byte *rec_data, uint16_t rectype)
{
  if (rectype != S_GDATA32 && rectype != S_GTHREAD32 && rectype != S_LDATA32)
    return UINT16_MAX;
  return pdb_data_owner (pdb,
			 read_u16 (rec_data + PDB_SYMBOL_VAR_SECTION_NUM_OFFS),
			 read_u32 (rec_data
				   + PDB_SYMBOL_VAR_SECTION_OFFS_OFFS));
}

/* The module whose compunit gets the symbols of the global data record at
   OFFSET in sym_record_data, or UINT16_MAX for <pdb-globals>.  */

static uint16_t
pdb_global_owner (const pdb_per_objfile *pdb, uint32_t offset)
{
  auto it = pdb->global_owners.find (offset);
  return it == pdb->global_owners.end () ? UINT16_MAX : it->second;
}

/* Walk the SymRecordStream and create global-scope symbols
   (S_GDATA32 / S_LDATA32 / S_CONSTANT) into CU.  A data record whose
   module gets its symbols (see global_owners) is skipped.  */

static void
pdb_load_global_syms (pdb_per_objfile *pdb, buildsym_compunit *cu)
{
  if (pdb->sym_record_data.empty ())
    return;

  gdb_byte *syms_data = pdb->sym_record_data.data ();
  size_t syms_size = pdb->sym_record_data.size ();

  const gdb_byte *syms_end = syms_data + syms_size;
  gdb_byte *data = syms_data;

  pdb_sym_parser parser (pdb, cu, 0, nullptr, language_cplus_);
  scoped_restore restore_parser
    = make_scoped_restore (&pdb->cur_parser, &parser);

  while (data + PDB_RECORD_HDR_SIZE <= syms_end)
    {
      gdb_byte *rec_data = data + PDB_RECORD_DATA_OFFS;

      auto hdr = pdb_parse_sym_record_hdr (data, syms_end);
      if (!hdr)
	{
	  pdb_load_diagnostic (pdb->objfile,
			       "bad record header at offset %td in global "
			       "sym stream, stopping",
			       (ptrdiff_t) (data - syms_data));
	  break;
	}
      uint16_t reclen = hdr->len;
      uint16_t rectype = hdr->type;
      size_t rec_size = hdr->rec_size ();

      /* An S_LDATA32 / S_LTHREAD32 here repeats one in its module stream,
	 which gives the static its symbol.  A public alias of it is a global
	 name only the publics and this record connect.  */
      if (rectype == S_LDATA32)
	{
	  if (!pdb_sym_body_valid (rectype, rec_data,
				   rec_size - PDB_RECORD_DATA_OFFS))
	    pdb_complaint ("truncated %s record in global stream, skipping",
			   pdb_sym_rec_type_name (rectype).c_str ());
	  else if (pdb_global_owner (pdb, data - syms_data) == UINT16_MAX
		   && !pdb_tpi_type_is_fwdref
			(&pdb->tpi,
			 read_u32 (rec_data + PDB_SYMBOL_VAR_TYPE_OFFS)))
	    for (const char *alias : pdb_data_aliases (pdb, rec_data, rectype))
	      parser.handle_var_sym (rec_data, rectype, alias);
	}
      else if (rectype == S_GDATA32 || rectype == S_GTHREAD32)
	{
	  if (!pdb_sym_body_valid (rectype, rec_data,
				   rec_size - PDB_RECORD_DATA_OFFS))
	    pdb_complaint ("truncated %s record in global stream, skipping",
			   pdb_sym_rec_type_name (rectype).c_str ());
	  else if (pdb_global_owner (pdb, data - syms_data) == UINT16_MAX)
	    {
	      uint32_t type_ti = read_u32 (rec_data
					   + PDB_SYMBOL_VAR_TYPE_OFFS);
	      if (!pdb_tpi_type_is_fwdref (&pdb->tpi, type_ti))
		{
		  parser.handle_var_sym (rec_data, rectype);
		  for (const char *alias
		       : pdb_data_aliases (pdb, rec_data, rectype))
		    parser.handle_var_sym (rec_data, rectype, alias);
		}
	    }
	}
      else if (rectype == S_CONSTANT)
	{
	  if (!pdb_sym_body_valid (rectype, rec_data,
				   rec_size - PDB_RECORD_DATA_OFFS))
	    pdb_complaint ("truncated %s record in global stream, skipping",
			   pdb_sym_rec_type_name (rectype).c_str ());
	  else
	    parser.handle_const_sym (rec_data, rectype, reclen);
	}

      data += rec_size;
    }
}

/* See pdb-internal.h.  */

void
pdb_read_sym_record_stream (pdb_per_objfile *pdb)
{
  uint16_t idx = pdb->sym_record_stream;
  if (idx == 0 || idx == 0xFFFF)
    return;

  /* Move the stream into the owned buffer.  GSI lookups reference these
     bytes directly for the objfile's lifetime.  */
  pdb->sym_record_data = pdb->read_stream (idx);

  /* Keep only the records before the first bad record header, which is
     reported once here; the walks over the stream then end where it ends.
     TODO: drop only the bad record.  The GSI and PSGSI hash records list
     the start of every record, so a walk can resume at the next listed
     start.  */
  const gdb_byte *start = pdb->sym_record_data.data ();
  const gdb_byte *end = start + pdb->sym_record_data.size ();
  for (const gdb_byte *p = start; end - p >= PDB_RECORD_HDR_SIZE; )
    {
      auto hdr = pdb_parse_sym_record_hdr (p, end);
      if (!hdr)
	{
	  pdb_load_diagnostic (pdb->objfile, "bad global symbol record header");
	  pdb->sym_record_data.resize (p - start);
	  return;
	}
      p += hdr->rec_size ();
    }
}

/* See pdb-internal.h.  */

std::optional<pdb_gsi_hdr>
pdb_parse_gsi_hash_header (gdb_byte *data, uint32_t data_size)
{
  if (data_size < GSI_HASH_HDR_SIZE)
    {
      pdb_warning ("GSI hash data truncated: need %d bytes for the header,"
		   " have %u", GSI_HASH_HDR_SIZE, data_size);
      return std::nullopt;
    }

  pdb_gsi_hdr hdr = {};
  hdr.sig = read_u32 (data + 0);
  hdr.ver = read_u32 (data + 4);
  uint32_t hr_bytes = read_u32 (data + 8);
  uint32_t bucket_bytes = read_u32 (data + 12);

  /* Older layouts lay the hash records and buckets out differently.  */
  if (hdr.sig != GSI_HASH_HDR_SIGNATURE || hdr.ver != GSI_HASH_HDR_VERSION)
    {
      pdb_warning ("GSI hash header has signature 0x%x and version 0x%x,"
		   " which are not read", hdr.sig, hdr.ver);
      return std::nullopt;
    }

  uint64_t needed = (uint64_t) GSI_HASH_HDR_SIZE + hr_bytes + bucket_bytes;
  if (needed > data_size)
    {
      pdb_warning ("GSI hash data truncated: need %" PRIu64 " bytes,"
		   " have %u", needed, data_size);
      return std::nullopt;
    }

  hdr.hr = gdb::make_array_view (data + GSI_HASH_HDR_SIZE, hr_bytes);
  hdr.bucket = gdb::make_array_view (hdr.hr.data () + hr_bytes, bucket_bytes);
  return hdr;
}

/* Print the symbol record at REC_DATA of kind RECTYPE and length RECLEN,
   from the global symbol record stream.  RECLEN counts the kind field but
   not itself.  Print {truncated} for a record too short for its kind, and
   {unsupported} for a kind the dump does not decode.  */

void
pdb_dump_parse_record (pdb_per_objfile *pdb, gdb_byte *rec_data,
		       uint16_t rectype, uint16_t reclen)
{
  /* RECLEN counts the record kind but not itself.  */
  if (reclen < 2 || !pdb_sym_body_valid (rectype, rec_data, reclen - 2))
    {
      gdb_printf ("  {truncated}\n");
      return;
    }
  pdb_sym_parser parser (pdb, nullptr, PDB_DUMP_SYM, nullptr, language_cplus_);
  scoped_restore restore_parser
    = make_scoped_restore (&pdb->cur_parser, &parser);

  switch (rectype)
    {
    case S_PUB32:
      parser.handle_pub_sym (rec_data, rectype);
      break;
    case S_PROCREF:
    case S_LPROCREF:
      parser.handle_procref_sym (rec_data, rectype);
      break;
    case S_DATAREF:
      parser.handle_dataref_sym (rec_data, rectype);
      break;
    case S_CONSTANT:
      parser.handle_const_sym (rec_data, rectype, reclen);
      break;
    case S_GDATA32:
    case S_LDATA32:
    case S_GTHREAD32:
    case S_LTHREAD32:
      parser.handle_var_sym (rec_data, rectype);
      break;
    default:
      gdb_printf ("  {unsupported}\n");
      break;
    }
}

/* See pdb-internal.h.  */

void
pdb_publics_at::add (const char *name)
{
  /* The GSI may list one public twice.  */
  if (!names.emplace (name).second || name[0] != '?')
    return;

  decorated = name;
  num_decorated++;
  const char *at = strchr (name + 1, '@');
  if (at != nullptr)
    decorated_by_name.emplace (std::string_view (name + 1, at - (name + 1)),
			       name);
}

/* See pdb-internal.h.  */

std::optional<pdb_sym_record_hdr>
pdb_psgsi_hash_record (const pdb_per_objfile *pdb,
		       gdb::array_view<const gdb_byte> hr, uint32_t i,
		       uint32_t *offset)
{
  const gdb_byte *rec = hr.data () + i * GSI_HASH_RECORD_SIZE;
  uint32_t offs = read_u32 (rec + GSI_HASH_RECORD_SYMOFFS_OFFS);
  if (offs == 0)
    return std::nullopt;

  offs -= 1;
  size_t size = pdb->sym_record_data.size ();
  if (offs > size || size - offs < PDB_RECORD_HDR_SIZE)
    {
      pdb_complaint ("PSGSI hash record %u: offset %u out of range "
		     "(sym_record_size=%zu)", i, offs, size);
      return std::nullopt;
    }

  /* The whole record must lie in the stream.  */
  const gdb_byte *syms = pdb->sym_record_data.data ();
  auto hdr = pdb_parse_sym_record_hdr (syms + offs, syms + size);
  if (!hdr)
    {
      pdb_complaint ("PSGSI hash record %u: bad record header at "
		     "offset %u", i, offs);
      return std::nullopt;
    }

  *offset = offs;
  return hdr;
}

/* See pdb-internal.h.  */

std::optional<pdb_public>
pdb_psgsi_public (const pdb_per_objfile *pdb,
		  gdb::array_view<const gdb_byte> hr, uint32_t i)
{
  uint32_t offs;
  auto hdr = pdb_psgsi_hash_record (pdb, hr, i, &offs);
  if (!hdr || hdr->type != S_PUB32)
    return std::nullopt;

  const gdb_byte *sym_start = pdb->sym_record_data.data () + offs;
  uint16_t reclen = hdr->len;
  size_t rec_size = hdr->rec_size ();

  /* Reject an S_PUB32 body that is too short.  The body must hold at
     least the flags, the section offset and the section number, plus one
     byte for the NUL-terminated name, which may be empty.  */
  const gdb_byte *rec_data = sym_start + PDB_RECORD_DATA_OFFS;
  const gdb_byte *rec_end = sym_start + rec_size;
  if (rec_data + PDB_SYMBOL_PUB_NAME_OFFS + 1 > rec_end)
    {
      pdb_complaint ("PSGSI hash record %u: S_PUB32 body truncated"
		     " (reclen=%u)", i, reclen);
      return std::nullopt;
    }

  pdb_public pub;
  pub.flags = read_u32 (rec_data + PDB_SYMBOL_PUB_FLAGS_OFFS);
  pub.offset = read_u32 (rec_data + PDB_SYMBOL_PUB_SECT_OFFS_OFFS);
  pub.section = read_u16 (rec_data + PDB_SYMBOL_PUB_SECT_NUM_OFFS);
  pub.name = pdb_extract_string (rec_data + PDB_SYMBOL_PUB_NAME_OFFS,
				 rec_end);
  if (pub.name == nullptr)
    {
      pdb_complaint ("PSGSI hash record %u: S_PUB32 name not"
		     " NUL-terminated", i);
      return std::nullopt;
    }

  /* Reject a public with an empty name, because stripping its leading
     character throws.  minimal_symbol_reader strips the target's leading
     symbol character from a name.  For x86-64 PE that character is NUL,
     which the first character of an empty name matches.  */
  if (*pub.name == '\0')
    {
      pdb_complaint ("PSGSI hash record %u: S_PUB32 without a name", i);
      return std::nullopt;
    }

  if (!pdb->section_valid (pub.section))
    return std::nullopt;

  /* A public may sit at the end of its section, as a linker's end
     marker does, but not past it.  */
  if (!pdb->range_in_section (pub.section, pub.offset, 0))
    {
      pdb_complaint ("S_PUB32 %s: offset 0x%x is past the end of"
		     " section %u", pub.name, pub.offset, pub.section);
      return std::nullopt;
    }

  return pub;
}

/* Return the natural names of the data objects that the S_GDATA32 and
   S_LDATA32 records of PDB's symbol record stream describe, with each
   object's section, keyed by unrelocated address.  A record that is cut
   short, whose name has no terminator or is empty, or whose offset is not
   in its section gives no name.  */

static std::unordered_map<CORE_ADDR, std::pair<const char *, uint16_t>>
pdb_data_names (pdb_per_objfile *pdb)
{
  std::unordered_map<CORE_ADDR, std::pair<const char *, uint16_t>> names;
  const gdb_byte *rec = pdb->sym_record_data.data ();
  const gdb_byte *rec_end = rec + pdb->sym_record_data.size ();

  while (rec_end - rec >= PDB_RECORD_HDR_SIZE)
    {
      auto hdr = pdb_parse_sym_record_hdr (rec, rec_end);
      if (!hdr)
	break;

      size_t rec_size = hdr->rec_size ();
      const gdb_byte *body = rec + PDB_RECORD_DATA_OFFS;

      if ((hdr->type == S_GDATA32 || hdr->type == S_LDATA32)
	  && pdb_sym_body_valid (hdr->type, body,
				 rec_size - PDB_RECORD_DATA_OFFS))
	{
	  uint32_t sect_offs
	    = read_u32 (body + PDB_SYMBOL_VAR_SECTION_OFFS_OFFS);
	  uint16_t sect_num = read_u16 (body + PDB_SYMBOL_VAR_SECTION_NUM_OFFS);
	  const char *name
	    = pdb_extract_string (body + PDB_SYMBOL_VAR_NAME_OFFS,
				  rec + rec_size);

	  if (pdb->range_in_section (sect_num, sect_offs, 0)
	      && name != nullptr && *name != '\0')
	    names.emplace
	      (pdb->map_section_offset_unrelocated (sect_num, sect_offs),
	       std::make_pair (name, sect_num));
	}

      rec += rec_size;
    }

  return names;
}

/* See pdb-internal.h.  */

void
pdb_build_minsyms (pdb_per_objfile *pdb)
{
  if (pdb->sym_record_data.empty ())
    return;

  if (pdb->psgsi_stream == 0 || pdb->psgsi_stream == 0xFFFF)
    return;

  auto minsym_start = std::chrono::steady_clock::now ();

  /* Read the PSGSI stream.  Only this function uses it, and it is freed
     at scope exit.  */
  auto data_buf = pdb->read_stream (pdb->psgsi_stream);
  if (data_buf.size () < PSGSI_HDR_SIZE)
    {
      pdb_load_diagnostic (pdb->objfile, "PSGSI stream too small");
      return;
    }

  gdb_byte *data = data_buf.data ();

  gdb_byte *gsi_data = data + PSGSI_HDR_SIZE;

  uint32_t sym_hash_size = read_u32 (data + PSGSI_HDR_SYM_HASH_OFFS);
  size_t gsi_avail = data_buf.size () - PSGSI_HDR_SIZE;
  if (sym_hash_size > gsi_avail)
    {
      pdb_load_diagnostic (pdb->objfile, "bad PSGSI hash size %u",
			   sym_hash_size);
      return;
    }

  auto gsi = pdb_parse_gsi_hash_header (gsi_data, sym_hash_size);
  if (!gsi)
    return;

  minimal_symbol_reader reader (pdb->objfile);
  size_t num_minsyms = 0;

  /* Unrelocated addresses that have a public.  */
  std::unordered_set<CORE_ADDR> pub_addrs;

  /* Show a data object that has both a public and a data record by its
     natural name.  A public carries only the decorated name, and there is
     no MSVC demangler.  */
  std::unordered_map<CORE_ADDR, std::pair<const char *, uint16_t>> data_names
    = pdb_data_names (pdb);

  /* Static functions, keyed by unrelocated address: their S_LPROCREF names
     the S_LPROC32 that has the address.  */
  std::unordered_map<CORE_ADDR, std::pair<const char *, uint16_t>> func_names;
  {
    gdb_byte *rec = pdb->sym_record_data.data ();
    const gdb_byte *rec_end = rec + pdb->sym_record_data.size ();

    while (rec + PDB_RECORD_HDR_SIZE <= rec_end)
      {
	auto hdr = pdb_parse_sym_record_hdr (rec, rec_end);
	if (!hdr)
	  break;

	size_t rec_size = hdr->rec_size ();
	gdb_byte *body = rec + PDB_RECORD_DATA_OFFS;

	if (hdr->type == S_LPROCREF
	    && rec_size - PDB_RECORD_DATA_OFFS > PDB_SYMBOL_REF_NAME_OFFS)
	  {
	    uint32_t sym_off = read_u32 (body + PDB_SYMBOL_REF_SYM_OFFSET_OFFS);
	    uint16_t imod = read_u16 (body + PDB_SYMBOL_REF_MOD_INDEX_OFFS);
	    const char *fname
	      = pdb_extract_string (body + PDB_SYMBOL_REF_NAME_OFFS,
				    rec + rec_size);
	    if (imod != 0 && imod <= pdb->modules.size ()
		&& fname != nullptr && *fname != '\0')
	      {
		uint16_t stream = pdb->modules[imod - 1].stream_number;
		const uint32_t need = PDB_RECORD_DATA_OFFS
				      + PDB_SYMBOL_FUNC_SECTION_NUM_OFFS + 2;
		if (stream < pdb->streams.size ()
		    && (uint64_t) sym_off + need <= pdb->streams[stream].size)
		  {
		    gdb::byte_vector scratch;
		    const gdb_byte *p
		      = pdb_stream_bytes (pdb, stream, sym_off, need, scratch);
		    uint16_t ptype = read_u16 (p + PDB_RECORD_TYPE_OFFS);
		    const gdb_byte *pbody = p + PDB_RECORD_DATA_OFFS;
		    uint16_t sect
		      = read_u16 (pbody + PDB_SYMBOL_FUNC_SECTION_NUM_OFFS);
		    uint32_t offs
		      = read_u32 (pbody + PDB_SYMBOL_FUNC_SECTION_OFFS_OFFS);
		    if ((ptype == S_LPROC32 || ptype == S_LPROC32_ID)
			&& pdb->range_in_section (sect, offs, 0))
		      func_names.emplace
			(pdb->map_section_offset_unrelocated (sect, offs),
			 std::make_pair (fname, sect));
		  }
	      }
	  }

	rec += rec_size;
      }
  }

  /* Walk GSI hash records (microsoft-pdb gsi.h: HRFile).
     Each record is GSI_HASH_RECORD_SIZE (8) bytes:
       uint32_t offs: SymRecordStream byte offset, stored as offset+1
		      so that 0 can mean "empty slot"
       uint32_t cref: reference count (unused here)  */
  for (uint32_t i = 0; i < gsi->hr.size () / GSI_HASH_RECORD_SIZE; i++)
    {
      std::optional<pdb_public> pub = pdb_psgsi_public (pdb, gsi->hr, i);
      if (!pub)
	continue;
      const char *name = pub->name;
      uint32_t pub_flags = pub->flags;
      uint16_t sect_num = pub->section;
      uint32_t sect_offs = pub->offset;

      /* Use the unrelocated address, because GDB adds the section offsets
	 to a minimal symbol itself.  A DLL's offsets are already set when
	 its symbols are read.  */
      CORE_ADDR unrel = pdb->map_section_offset_unrelocated (sect_num,
							     sect_offs);

      pub_addrs.insert (unrel);

      /* Skip "??_C@" names, which name MSVC string literals.  ELF keeps a
	 string literal as a local .LC label outside the symbol table.  As
	 a minimal symbol it would label every pointer to a literal
	 ("<??_C@...> \"text\"").  */
      if (startswith (name, "??_C@"))
	continue;

      pdb->pub_mangled_names[unrel].add (name);

      /* An undecorated public naming a data record differently is an alias
	 of it, e.g. __attribute__((alias)).  A decorated name always differs
	 from the record's name, so decorated aliases are not recognized.
	 TODO: recognize them once there is an MSVC demangler.  */
      const bool decorated = name[0] == '?';

      /* The cvpsfFunction flag of CV_PUBSYMFLAGS marks a public that is
	 code.  */
      const bool is_function = (pub_flags & CV_PUBSYMFLAGS_FUNCTION) != 0;
      enum minimal_symbol_type type = is_function ? mst_text : mst_data;
      const char *msym_name = name;

      if (!is_function)
	{
	  auto nat = data_names.find (unrel);
	  if (nat != data_names.end ())
	    {
	      if (decorated)
		msym_name = nat->second.first;
	      else if (strcmp (name, nat->second.first) != 0)
		pdb->data_alias_names.emplace (unrel, name);
	    }
	}

      int sect_idx = sect_num - 1;
      reader.record_with_info (msym_name, unrelocated_addr (unrel), type,
			       sect_idx);
      num_minsyms++;
    }

  /* Publics only cover what the linker exported, so a file-static object has
     none and its address would resolve to whichever public happens to
     precede it.  The data records name the rest.  */
  for (const auto &[unrel, info] : data_names)
    {
      if (pub_addrs.count (unrel) != 0)
	continue;

      const char *sname = pdb->get_section_name (info.second);
      bool bss = sname != nullptr && strcmp (sname, ".bss") == 0;
      reader.record_with_info (info.first, unrelocated_addr (unrel),
			       bss ? mst_file_bss : mst_file_data,
			       info.second - 1);
      num_minsyms++;
    }

  /* Likewise a static function, as an ELF .symtab lists local ones.  */
  for (const auto &[unrel, info] : func_names)
    if (pub_addrs.count (unrel) == 0)
      {
	reader.record_with_info (info.first, unrelocated_addr (unrel),
				 mst_file_text, info.second - 1);
	num_minsyms++;
      }

  double minsym_ms
    = std::chrono::duration<double, std::milli>
	(std::chrono::steady_clock::now () - minsym_start).count ();
  pdb_dbg_printf ("Recorded %zu minimal symbols in %.2f ms", num_minsyms,
		  minsym_ms);
  reader.install ();

  /* Make the function FOO that has an import address slot __imp_FOO the
     import thunk, as coffread does for a PE symbol table.

     TODO: coffread should do this once for all minimal symbols of a PE
     objfile, those of the PDB included, instead of this copy of its loop;
     see TODO.md R2.  */
  bfd *abfd = pdb->objfile->obfd.get ();
  int lead = abfd != nullptr ? bfd_get_symbol_leading_char (abfd) : '\0';
  for (minimal_symbol *msym : pdb->objfile->msymbols ())
    {
      const char *name = msym->linkage_name ();
      if (msym->type () != mst_data)
	continue;
      if (startswith (name, "__imp_"))
	name += 6;
      else if (startswith (name, "_imp_"))
	name += 5;
      else
	continue;
      if (lead != '\0' && *name == lead)
	name++;
      bound_minimal_symbol thunk
	= lookup_minimal_symbol (current_program_space, name, pdb->objfile);
      if (thunk.minsym != nullptr && thunk.minsym->type () == mst_text)
	thunk.minsym->set_type (mst_solib_trampoline);
    }
}

/* See pdb-internal.h.  */

void
pdb_load_global_syms_cu (pdb_per_objfile *pdb)
{
  if (pdb->sym_record_data.empty ())
    return;

  auto start = std::chrono::steady_clock::now ();

  scoped_restore decrementer = increment_reading_symtab ();

  buildsym_compunit cu (pdb->objfile, "<pdb-globals>", "", language_c, 0);
  cu.record_debugformat ("CodeView");
  pdb_load_global_syms (pdb, &cu);
  cu.end_compunit_symtab (0);

  double ms = std::chrono::duration<double, std::milli>
    (std::chrono::steady_clock::now () - start).count ();
  pdb_dbg_printf ("built <pdb-globals> eagerly in %.2f ms", ms);
}

/* See pdb-internal.h.  */

void
pdb_index_global_owners (pdb_per_objfile *pdb)
{
  gdb_byte *syms = pdb->sym_record_data.data ();
  const gdb_byte *end = syms + pdb->sym_record_data.size ();
  size_t owned = 0;
  for (gdb_byte *data = syms; data + PDB_RECORD_HDR_SIZE <= end; )
    {
      auto hdr = pdb_parse_sym_record_hdr (data, end);
      if (!hdr)
	break;

      gdb_byte *rec_data = data + PDB_RECORD_DATA_OFFS;
      if (pdb_sym_body_valid (hdr->type, rec_data,
			      hdr->rec_size () - PDB_RECORD_DATA_OFFS))
	{
	  uint16_t module = pdb_record_address_owner (pdb, rec_data,
						      hdr->type);
	  if (module != UINT16_MAX)
	    {
	      pdb->global_owners.emplace (data - syms, module);
	      pdb->module_globals[module].push_back (data - syms);
	      owned++;
	    }
	}
      data += hdr->rec_size ();
    }

  pdb_dbg_printf ("%zu global data records belong to modules", owned);
}

/* See pdb-internal.h.  */

void
pdb_build_module_globals (pdb_per_objfile *pdb, buildsym_compunit *cu,
			  uint16_t module, enum language lang,
			  pdb_symbol_lines *sym_lines)
{
  auto found = pdb->module_globals.find (module);
  if (found == pdb->module_globals.end ())
    return;

  pdb_sym_parser parser (pdb, cu, 0, nullptr, lang, sym_lines);
  scoped_restore restore_parser
    = make_scoped_restore (&pdb->cur_parser, &parser);
  for (uint32_t offset : found->second)
    {
      gdb_byte *rec = pdb->sym_record_data.data () + offset;
      uint16_t rectype = read_u16 (rec + PDB_RECORD_TYPE_OFFS);
      gdb_byte *rec_data = rec + PDB_RECORD_DATA_OFFS;
      if (pdb_tpi_type_is_fwdref (&pdb->tpi,
				  read_u32 (rec_data
					    + PDB_SYMBOL_VAR_TYPE_OFFS)))
	continue;

      /* A file-static object has its symbol from the module stream; only
	 its public aliases come from here.  */
      if (rectype != S_LDATA32)
	parser.handle_var_sym (rec_data, rectype);
      for (const char *alias : pdb_data_aliases (pdb, rec_data, rectype))
	parser.handle_var_sym (rec_data, rectype, alias);
    }
}

#if GDB_SELF_TEST

namespace selftests {

/* Test pdb_parse_sym_record_hdr.  Build an 8-byte record and check that
   the header's length counts the bytes after it and at least the kind,
   and that the record must end inside the buffer.  */

static void
test_sym_record_hdr ()
{
  gdb::byte_vector rec { 0x06, 0x00, 0x0d, 0x11, 1, 2, 3, 4 };
  const gdb_byte *end = rec.data () + rec.size ();
  std::optional<pdb_sym_record_hdr> hdr
    = pdb_parse_sym_record_hdr (rec.data (), end);
  SELF_CHECK (hdr.has_value ());
  SELF_CHECK (hdr->len == 6 && hdr->type == 0x110d && hdr->rec_size () == 8);

  /* Check a record that ends one byte past the buffer.  */
  SELF_CHECK (!pdb_parse_sym_record_hdr (rec.data (), end - 1).has_value ());
  /* Check lengths too small for the kind.  */
  for (gdb_byte len : { 0, 1 })
    {
      gdb::byte_vector small = rec;
      small[0] = len;
      SELF_CHECK (!pdb_parse_sym_record_hdr (small.data (),
					     small.data () + small.size ())
		  .has_value ());
    }
  /* Check buffers with fewer than 4 bytes left.  */
  for (size_t left = 0; left < 4; left++)
    SELF_CHECK (!pdb_parse_sym_record_hdr (rec.data (), rec.data () + left)
		.has_value ());
  /* Check a length of 0xffff that runs past a short buffer.  */
  rec[0] = 0xff;
  rec[1] = 0xff;
  SELF_CHECK (!pdb_parse_sym_record_hdr (rec.data (), end).has_value ());
}

/* Test pdb_psgsi_hash_record.  Check that the record a hash record names
   lies in the symbol record stream, also when the offset is so large that
   adding the header size wraps past 2^32.  A hash record names the record
   by its offset plus one, and the offset is file data.  */

static void
test_psgsi_hash_record ()
{
  pdb_per_objfile pdb (nullptr);
  /* Build two records of 8 bytes.  An S_PUB32 cut short is fine here,
     because only the header is read.  */
  pdb.sym_record_data = { 0x06, 0x00, 0x0e, 0x11, 1, 2, 3, 4,
			  0x06, 0x00, 0x0e, 0x11, 5, 6, 7, 0 };
  const uint32_t size = pdb.sym_record_data.size ();

  gdb::byte_vector hr;
  for (uint32_t stored : { 0u, 1u, 9u, 0xfffffffeu, 0xffffffffu, size + 1,
			   size - 2, 6u })
    {
      put_u32 (hr, hr.size (), stored);
      put_u32 (hr, hr.size (), 1);
    }

  uint32_t offset = 0;
  /* Check an empty slot.  */
  SELF_CHECK (!pdb_psgsi_hash_record (&pdb, hr, 0, &offset).has_value ());

  /* Check the two records.  */
  for (uint32_t i : { 1u, 2u })
    {
      auto hdr = pdb_psgsi_hash_record (&pdb, hr, i, &offset);
      SELF_CHECK (hdr.has_value () && hdr->type == 0x110e
		  && hdr->rec_size () == 8 && offset == (i - 1) * 8);
    }

  /* Check offsets past the stream, at its end, and with fewer bytes left
     than a header takes.  */
  for (uint32_t i : { 3u, 4u, 5u, 6u })
    SELF_CHECK (!pdb_psgsi_hash_record (&pdb, hr, i, &offset).has_value ());

  /* Check a header whose record runs past the stream.  */
  SELF_CHECK (!pdb_psgsi_hash_record (&pdb, hr, 7, &offset).has_value ());
}

/* Append to PDB's symbol record stream a record of KIND whose body is
   BODY, and to HR the hash record naming it.  */

static void
add_sym_record (pdb_per_objfile &pdb, gdb::byte_vector &hr, uint16_t kind,
		const gdb::byte_vector &body)
{
  gdb::byte_vector &syms = pdb.sym_record_data;
  uint32_t offset = syms.size ();
  uint16_t len = body.size () + 2;
  syms.push_back (len & 0xff);
  syms.push_back (len >> 8);
  syms.push_back (kind & 0xff);
  syms.push_back (kind >> 8);
  syms.insert (syms.end (), body.begin (), body.end ());
  put_u32 (hr, hr.size (), offset + 1);
  put_u32 (hr, hr.size (), 1);
}

/* Return the body of an S_PUB32 of FLAGS at SECTION:OFFSET named NAME.
   Leave out the terminator unless TERMINATED.  */

static gdb::byte_vector
pub32_body (uint32_t flags, uint16_t section, uint32_t offset,
	    const std::string &name, bool terminated = true)
{
  gdb::byte_vector body;
  put_u32 (body, PDB_SYMBOL_PUB_FLAGS_OFFS, flags);
  put_u32 (body, PDB_SYMBOL_PUB_SECT_OFFS_OFFS, offset);
  body.push_back (section & 0xff);
  body.push_back (section >> 8);
  body.insert (body.end (), name.begin (), name.end ());
  if (terminated)
    body.push_back (0);
  return body;
}

/* Test pdb_psgsi_public.  Check that an S_PUB32 is read only when it is
   whole, its name has its terminator and is not empty, and its section is
   one of the image's.  */

static void
test_psgsi_public ()
{
  pdb_per_objfile pdb (nullptr);
  pdb.section_addresses = { 0x140001000, 0x140002000 };
  pdb.section_sizes = { 0x100, 0x200 };

  gdb::byte_vector hr;
  add_sym_record (pdb, hr, S_PUB32, pub32_body (2, 1, 0x10, "alive"));
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 1, 0x10, ""));
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 1, 0x10, "open", false));
  gdb::byte_vector cut = pub32_body (0, 1, 0x10, "");
  cut.resize (PDB_SYMBOL_PUB_NAME_OFFS);
  add_sym_record (pdb, hr, S_PUB32, cut);
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 3, 0x10, "nosect"));
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 0, 0x10, "zero"));
  add_sym_record (pdb, hr, S_GDATA32, pub32_body (0, 1, 0x10, "data"));
  put_u32 (hr, hr.size (), 0);
  put_u32 (hr, hr.size (), 0);

  std::optional<pdb_public> pub = pdb_psgsi_public (&pdb, hr, 0);
  SELF_CHECK (pub.has_value () && strcmp (pub->name, "alive") == 0
	      && pub->flags == 2 && pub->section == 1 && pub->offset == 0x10);

  /* Check that no public is read for an empty name, a name without its
     terminator, a record cut short, a section the image does not have,
     another kind and an empty slot.  */
  for (uint32_t i = 1; i < 8; i++)
    SELF_CHECK (!pdb_psgsi_public (&pdb, hr, i).has_value ());
}

/* Test that a public may sit at the end of its section, as a linker's
   end marker does, but not past it.  */

static void
test_psgsi_public_range ()
{
  pdb_per_objfile pdb (nullptr);
  pdb.section_addresses = { 0x140001000, 0x140002000 };
  pdb.section_sizes = { 0x100, 0x200 };

  gdb::byte_vector hr;
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 2, 0x200, "end"));
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 1, 0x101, "far"));
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 1, 0xffffffff, "wrap"));

  SELF_CHECK (pdb_psgsi_public (&pdb, hr, 0).has_value ());
  SELF_CHECK (!pdb_psgsi_public (&pdb, hr, 1).has_value ());
  SELF_CHECK (!pdb_psgsi_public (&pdb, hr, 2).has_value ());
}

/* Test pdb_parse_gsi_hash_header.  Check that a GSI hash header is read
   only in the layout of GSIHashSCImpvV70, and only when the hash records
   and buckets it counts are in the data, and that each header it does not
   read is reported.  */

static void
test_gsi_hash_header ()
{
  auto header = [] (uint32_t sig, uint32_t ver, uint32_t hr_bytes,
		    uint32_t bucket_bytes)
    {
      gdb::byte_vector data;
      put_u32 (data, 0, sig);
      put_u32 (data, 4, ver);
      put_u32 (data, 8, hr_bytes);
      put_u32 (data, 12, bucket_bytes);
      data.resize (GSI_HASH_HDR_SIZE + 16, 0);
      return data;
    };

  gdb::byte_vector data = header (GSI_HASH_HDR_SIGNATURE,
				  GSI_HASH_HDR_VERSION, 8, 8);
  auto hdr = pdb_parse_gsi_hash_header (data.data (), data.size ());
  SELF_CHECK (hdr.has_value () && hdr->hr.size () == 8
	      && hdr->hr.data () == data.data () + GSI_HASH_HDR_SIZE);
  SELF_CHECK (hdr.has_value () && hdr->bucket.size () == 8
	      && hdr->bucket.data () == hdr->hr.data () + 8);

  /* Check another signature, another version, more records or buckets
     than the data holds, and data shorter than the header.  */
  struct test_warnings final : warning_hook_handler_type
  {
    void warn (const char *, va_list) override
    {
      count++;
    }

    int count = 0;
  };
  test_warnings warnings;
  scoped_restore_warning_hook restore (&warnings);

  data = header (0, GSI_HASH_HDR_VERSION, 8, 8);
  SELF_CHECK (!pdb_parse_gsi_hash_header (data.data (), data.size ()));
  data = header (GSI_HASH_HDR_SIGNATURE, 0x12345678, 8, 8);
  SELF_CHECK (!pdb_parse_gsi_hash_header (data.data (), data.size ()));
  data = header (GSI_HASH_HDR_SIGNATURE, GSI_HASH_HDR_VERSION, 8, 9);
  SELF_CHECK (!pdb_parse_gsi_hash_header (data.data (), data.size ()));
  data = header (GSI_HASH_HDR_SIGNATURE, GSI_HASH_HDR_VERSION,
		 0xffffffff, 0xffffffff);
  SELF_CHECK (!pdb_parse_gsi_hash_header (data.data (), data.size ()));
  SELF_CHECK (!pdb_parse_gsi_hash_header (data.data (),
					  GSI_HASH_HDR_SIZE - 1));
  SELF_CHECK (warnings.count == 5);
}

/* Append the 16-bit value V to BODY.  */

static void
append_u16 (gdb::byte_vector &body, uint16_t v)
{
  body.push_back (v & 0xff);
  body.push_back (v >> 8);
}

/* Return the body of an S_GPROC32 record for the procedure NAME, which has
   SIZE bytes at section 1 and offset OFFSET and whose DbgStart is
   DBG_START.  */

static gdb::byte_vector
proc_body (const char *name, uint32_t offset, uint32_t size,
	   uint32_t dbg_start = 0)
{
  gdb::byte_vector body;
  put_u32 (body, 0, 0);
  put_u32 (body, 4, 0);
  put_u32 (body, 8, 0);
  put_u32 (body, PDB_SYMBOL_FUNC_CODE_SIZE_OFFS, size);
  put_u32 (body, PDB_SYMBOL_FUNC_DBGSTART_OFFS, dbg_start);
  put_u32 (body, 20, size);
  put_u32 (body, PDB_SYMBOL_FUNC_TYPE_OFFS, 0);
  put_u32 (body, PDB_SYMBOL_FUNC_SECTION_OFFS_OFFS, offset);
  append_u16 (body, 1);
  body.push_back (0);
  body.insert (body.end (), name, name + strlen (name) + 1);
  return body;
}

/* Return the body of an S_LOCAL record for the int NAME whose CV_LVARFLAGS
   are FLAGS.  */

static gdb::byte_vector
local_body (const char *name, uint16_t flags = 0)
{
  gdb::byte_vector body;
  put_u32 (body, PDB_SYMBOL_LOCAL_TYPE_OFFS, 0x74);
  append_u16 (body, flags);
  body.insert (body.end (), name, name + strlen (name) + 1);
  return body;
}

/* Append to BODY a CV_lvar_addr_range of LENGTH bytes at SECTION:OFFSET.  */

static void
append_range (gdb::byte_vector &body, uint16_t section, uint32_t offset,
	      uint16_t length)
{
  put_u32 (body, body.size (), offset);
  append_u16 (body, section);
  append_u16 (body, length);
}

/* Append to BODY a gap of LENGTH bytes that starts OFFSET bytes after the
   start of the range.  */

static void
append_gap (gdb::byte_vector &body, uint16_t offset, uint16_t length)
{
  append_u16 (body, offset);
  append_u16 (body, length);
}

/* Return the body of an S_DEFRANGE_REGISTER record for CV_REG over the
   range of LENGTH bytes at SECTION:OFFSET.  */

static gdb::byte_vector
defrange_reg_body (uint16_t cv_reg, uint16_t section, uint32_t offset,
		   uint16_t length)
{
  gdb::byte_vector body;
  append_u16 (body, cv_reg);
  append_u16 (body, 0);
  append_range (body, section, offset, length);
  return body;
}

/* Return the body of an S_DEFRANGE_REGISTER_REL record for the location
   CV_REG plus FRAME_OFFSET over the range of LENGTH bytes at
   SECTION:OFFSET.  FLAGS are the record's flags, among them
   PDB_DEFRANGE_REGREL_SPILLED_MEMBER for a slot that holds one member of
   the variable.  */

static gdb::byte_vector
defrange_regrel_body (uint16_t cv_reg, int32_t frame_offset, uint16_t section,
		      uint32_t offset, uint16_t length, uint16_t flags = 0)
{
  gdb::byte_vector body;
  append_u16 (body, cv_reg);
  append_u16 (body, flags);
  put_u32 (body, body.size (), frame_offset);
  append_range (body, section, offset, length);
  return body;
}

/* Return the body of an S_DEFRANGE_SUBFIELD_REGISTER record whose
   offParent field is PARENT, for a member in CV_REG over the range of
   LENGTH bytes at SECTION:OFFSET.  */

static gdb::byte_vector
defrange_subfield_reg_body (uint16_t cv_reg, uint32_t parent,
			    uint16_t section, uint32_t offset, uint16_t length)
{
  gdb::byte_vector body;
  append_u16 (body, cv_reg);
  append_u16 (body, 0);
  put_u32 (body, body.size (), parent);
  append_range (body, section, offset, length);
  return body;
}

/* Return the body of an S_DEFRANGE_FRAMEPOINTER_REL record for the location
   FRAME_OFFSET from the frame register over the range of LENGTH bytes at
   SECTION:OFFSET.  */

static gdb::byte_vector
defrange_fprel_body (int32_t frame_offset, uint16_t section, uint32_t offset,
		     uint16_t length)
{
  gdb::byte_vector body;
  put_u32 (body, 0, frame_offset);
  append_range (body, section, offset, length);
  return body;
}

/* Return the body of an S_FRAMEPROC record for a frame of FRAME_SIZE bytes
   whose flags are FLAGS.  */

static gdb::byte_vector
frameproc_body (uint32_t frame_size, uint32_t flags)
{
  gdb::byte_vector body (PDB_SYMBOL_FRAMEPROC_FLAGS_OFFS + 4, 0);
  put_u32 (body, PDB_SYMBOL_FRAMEPROC_FRAME_SIZE_OFFS, frame_size);
  put_u32 (body, PDB_SYMBOL_FRAMEPROC_FLAGS_OFFS, flags);
  return body;
}

/* Read the module whose records are in M, in a test PDB with one section of
   0x1000 bytes at 0x140001000, and call CHECK with the PDB and the module's
   compunit.  */

static void
read_one_module (const test_module &m,
		 gdb::function_view<void (pdb_per_objfile *pdb,
					  compunit_symtab *cu)> check)
{
  std::vector<pdb_module_info> modules (1);
  modules[0].module_name = (char *) "a.obj";
  modules[0].sc_section = 1;
  modules[0].sc_offset = 0;
  modules[0].sc_size = 0x1000;
  std::vector<gdb::byte_vector> streams { m.stream (&modules[0]) };

  test_read_modules (modules, streams, test_tpi (), nullptr,
		     [&] (pdb_per_objfile *pdb)
    {
      SELF_CHECK (pdb->modules[0].cu != nullptr);
      check (pdb, pdb->modules[0].cu);
    });
}

/* Return the symbol NAME in CU, or nullptr when CU has none.  */

static symbol *
find_symbol (compunit_symtab *cu, const char *name)
{
  const blockvector *bv = cu->blockvector ();
  for (int i = 0; i < bv->num_blocks (); i++)
    for (symbol *sym : bv->block (i)->multidict_symbols ())
      if (strcmp (sym->linkage_name (), name) == 0)
	return sym;
  return nullptr;
}

/* Return the location baton of the local NAME in CU, or nullptr when CU has
   no such local or the local has no baton.  */

static const pdb_loclist_baton *
find_baton (compunit_symtab *cu, const char *name)
{
  symbol *sym = find_symbol (cu, name);
  if (sym == nullptr || !pdb_is_pdb_location (sym))
    return nullptr;
  return (const pdb_loclist_baton *) SYMBOL_LOCATION_BATON (sym);
}

/* Return the number of entries of BATON.  */

static int
count_entries (const pdb_loclist_baton *baton)
{
  int count = 0;
  for (const pdb_loc_entry *e = baton->entries; e != nullptr; e = e->next)
    count++;
  return count;
}

/* Test pdb_loclist_select.  Build entries by hand and check which one
   answers at each address: a range, the gap in it, a second range that
   covers the gap, and a whole-scope entry that a narrower range
   overrides.  */

static void
test_loclist_select ()
{
  test_pdb file;
  file.streams.resize (5);
  file.build ();
  test_module_reader r (file, 1);
  if (r.pdb == nullptr)
    return;

  std::vector<gdb::unique_xmalloc_ptr<pdb_loc_entry>> storage;
  auto make = [&] (CORE_ADDR start, CORE_ADDR end, int regnum, bool full,
		   const std::vector<std::pair<CORE_ADDR, CORE_ADDR>> &gaps)
    {
      size_t size = (sizeof (pdb_loc_entry)
		     + gaps.size () * sizeof (pdb_loc_gap));
      auto *e = (pdb_loc_entry *) xcalloc (1, size);
      storage.emplace_back (e);
      e->start = start;
      e->end = end;
      e->section = full ? 0 : 1;
      e->gdb_regnum = regnum;
      e->is_register = true;
      e->is_full_scope = full;
      e->num_gaps = gaps.size ();
      for (size_t i = 0; i < gaps.size (); i++)
	{
	  e->gaps[i].start = gaps[i].first;
	  e->gaps[i].end = gaps[i].second;
	}
      return e;
    };

  pdb_loc_entry *ranged = make (0x140001000, 0x140001040, 1, false,
				{ { 0x140001010, 0x140001020 } });
  pdb_loc_entry *covering = make (0x140001010, 0x140001020, 2, false, {});
  pdb_loc_entry *full = make (0, 0, 3, true, {});

  pdb_loclist_baton baton {};
  baton.pdb = r.pdb;
  bool gapped;

  /* Check a range with a gap: the start and the end of the gap are in it
     and after it.  */
  baton.entries = ranged;
  SELF_CHECK (pdb_loclist_select (&baton, 0x140001008, &gapped) == ranged
	      && !gapped);
  SELF_CHECK (pdb_loclist_select (&baton, 0x140001010, &gapped) == nullptr
	      && gapped);
  SELF_CHECK (pdb_loclist_select (&baton, 0x14000101f, &gapped) == nullptr
	      && gapped);
  SELF_CHECK (pdb_loclist_select (&baton, 0x140001020, &gapped) == ranged
	      && !gapped);
  SELF_CHECK (pdb_loclist_select (&baton, 0x140001040, &gapped) == nullptr
	      && !gapped);

  /* Check that a second range answers in the gap of the first, and that
     the gap is still reported.  */
  covering->next = ranged;
  baton.entries = covering;
  SELF_CHECK (pdb_loclist_select (&baton, 0x140001018, &gapped) == covering
	      && gapped);
  SELF_CHECK (pdb_loclist_select (&baton, 0x140001008, &gapped) == ranged
	      && !gapped);

  /* Check a whole-scope entry: a range overrides it, an uncovered gap
     leaves no location, and it answers outside every range.  */
  full->next = ranged;
  baton.entries = full;
  SELF_CHECK (pdb_loclist_select (&baton, 0x140001008, &gapped) == ranged
	      && !gapped);
  SELF_CHECK (pdb_loclist_select (&baton, 0x140001018, &gapped) == nullptr
	      && gapped);
  SELF_CHECK (pdb_loclist_select (&baton, 0x140001100, &gapped) == full
	      && !gapped);
}

/* Test the prologue end of a procedure.  Check pdb_infer_prologue_end on
   the records that follow a procedure: parameters whose first ranges agree
   or differ, a parameter without a range, an empty frame, a range in
   another section, a register-relative first range, a parameter located
   over the whole scope or only by member records, and records cut
   short.  Check that pdb_collect_prologue_ends does not wrap a DbgStart
   that passes the end of the 32-bit section offsets.  */

static void
test_prologue_ends ()
{
  struct record
  {
    uint16_t kind;
    gdb::byte_vector body;
  };

  auto infer = [] (const std::vector<record> &records)
    {
      gdb::byte_vector data;
      for (const record &rec : records)
	{
	  append_u16 (data, rec.body.size () + 2);
	  append_u16 (data, rec.kind);
	  data.insert (data.end (), rec.body.begin (), rec.body.end ());
	}
      return pdb_infer_prologue_end (data.data (), data.data () + data.size (),
				     1, 0x100);
    };
  auto param = [] (const char *name)
    {
      return record { S_LOCAL, local_body (name, CV_LVARFLAG_IS_PARAM) };
    };
  auto range = [] (uint32_t start, uint16_t section = 1)
    {
      return record { S_DEFRANGE_REGISTER,
		      defrange_reg_body (328, section, start, 0x10) };
    };
  auto frame = [] (uint32_t size)
    {
      return record { S_FRAMEPROC, frameproc_body (size, 0) };
    };

  /* Check parameters whose first ranges agree; later ranges do not count.  */
  SELF_CHECK (infer ({ frame (0x20), param ("a"), range (0x108), param ("b"),
		       range (0x108) }) == 0x108u);
  SELF_CHECK (infer ({ frame (0x20), param ("a"), range (0x108),
		       range (0x200), param ("b"), range (0x108) }) == 0x108u);

  /* Check parameters whose first ranges differ, and no parameter with a
     range.  */
  SELF_CHECK (!infer ({ frame (0x20), param ("a"), range (0x108),
			param ("b"), range (0x10c) }).has_value ());
  SELF_CHECK (!infer ({ frame (0x20), param ("a") }).has_value ());
  SELF_CHECK (!infer ({ frame (0x20) }).has_value ());

  /* Check a parameter without a range, followed by one with.  */
  SELF_CHECK (infer ({ frame (0x20), param ("a"), param ("b"),
		       range (0x108) }) == 0x108u);

  /* Check an empty frame: the procedure's own offset when it has no
     parameter, a parameter's range when it has one, and no answer when its
     parameter has none.  */
  SELF_CHECK (infer ({ frame (0) }) == 0x100u);
  SELF_CHECK (infer ({ frame (0), param ("a"), range (0x108) }) == 0x108u);
  SELF_CHECK (!infer ({ frame (0), param ("a") }).has_value ());

  /* Check a range in another section, and a register-relative first range.  */
  SELF_CHECK (!infer ({ frame (0x20), param ("a"),
			range (0x108, 2) }).has_value ());
  SELF_CHECK (infer ({ frame (0x20), param ("a"),
		       { S_DEFRANGE_REGISTER_REL,
			 defrange_regrel_body (335, 8, 1, 0x108, 0x10) } })
	      == 0x108u);

  /* Check that a parameter located over the whole scope, or only by the
     records of its members, does not end the scan: the parameters after
     it still count.  */
  record full_scope { S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE,
		      gdb::byte_vector (4, 0) };
  record member { S_DEFRANGE_SUBFIELD_REGISTER,
		  defrange_subfield_reg_body (328, 0, 1, 0x100, 0x10) };
  for (const record &middle : { full_scope, member })
    {
      SELF_CHECK (!infer ({ frame (0x20), param ("a"), range (0x108),
			    param ("b"), middle, param ("c"),
			    range (0x10c) }).has_value ());
      SELF_CHECK (infer ({ frame (0x20), param ("a"), range (0x108),
			   param ("b"), middle, param ("c"),
			   range (0x108) }) == 0x108u);
    }

  /* Check that a local that is no parameter ends the scan, and that a
     record cut short gives no answer.  */
  SELF_CHECK (infer ({ frame (0x20), param ("a"), range (0x108),
		       { S_LOCAL, local_body ("v") }, param ("b"),
		       range (0x10c) }) == 0x108u);
  SELF_CHECK (!infer ({ frame (0x20),
			{ S_LOCAL, gdb::byte_vector (3, 0) } }).has_value ());

  /* Check that DbgStart added to the procedure's offset does not wrap.  A
     procedure at the end of the offsets whose DbgStart would wrap to a
     low offset gets no prologue end; an ordinary one gets its own.  */
  test_pdb pdb_file;
  pdb_file.streams.resize (5);
  pdb_file.build ();
  test_module_reader r (pdb_file, 1);
  if (r.pdb == nullptr)
    return;

  test_module m;
  m.symbol (S_GPROC32, proc_body ("wraps", 0xfffffff0, 0x40, 0x20));
  m.symbol (S_END, {});
  m.symbol (S_GPROC32, proc_body ("fits", 0x10, 0x40, 0x20));
  m.symbol (S_END, {});
  pdb_module_info info;
  gdb::byte_vector stream = m.stream (&info);
  std::unordered_map<CORE_ADDR, pdb_prologue_end> ends;
  pdb_collect_prologue_ends (r.pdb, &info, stream.data (), &ends);
  SELF_CHECK (ends.size () == 1);
  auto fits = ends.find (0x140001010);
  SELF_CHECK (fits != ends.end () && fits->second.pc == 0x140001030
	      && !fits->second.inferred);
}

/* Return the body of an S_BLOCK32 record for an unnamed block of SIZE bytes
   at SECTION:OFFSET.  */

static gdb::byte_vector
block_body (uint16_t section, uint32_t offset, uint32_t size)
{
  gdb::byte_vector body (PDB_SYMBOL_BLOCK_NAME_OFFS, 0);
  put_u32 (body, PDB_SYMBOL_BLOCK_CODE_SIZE_OFFS, size);
  put_u32 (body, PDB_SYMBOL_BLOCK_SECTION_OFFS_OFFS, offset);
  body[PDB_SYMBOL_BLOCK_SECTION_NUM_OFFS] = section & 0xff;
  body[PDB_SYMBOL_BLOCK_SECTION_NUM_OFFS + 1] = section >> 8;
  body.push_back (0);
  return body;
}

/* Test the scopes the reader opens for S_BLOCK32.  Build a procedure with a
   block in its code, and one in no section.  After the procedure add an
   extra S_END, then a block that no procedure encloses and no S_END closes.
   Check that the block in the code holds its local at the block's
   addresses.  Check that the other two blocks make no GDB block and keep no
   local, so that the compunit has only its global and static blocks, the
   procedure's block and the one lexical block, and that no block ends
   before it starts.  */

static void
test_scopes ()
{
  test_module m;
  m.symbol (S_GPROC32, proc_body ("p", 0, 0x40));
  m.symbol (S_BLOCK32, block_body (1, 0x10, 0x10));
  m.symbol (S_LOCAL, local_body ("in_block"));
  m.symbol (S_END, {});
  m.symbol (S_BLOCK32, block_body (9, 0x20, 0x10));
  m.symbol (S_LOCAL, local_body ("bad_section"));
  m.symbol (S_END, {});
  m.symbol (S_END, {});
  m.symbol (S_END, {});
  m.symbol (S_BLOCK32, block_body (1, 0x80, 0x10));
  m.symbol (S_LOCAL, local_body ("orphan"));

  read_one_module (m, [] (pdb_per_objfile *, compunit_symtab *cu)
    {
      const blockvector *bv = cu->blockvector ();
      SELF_CHECK (bv->num_blocks () == 4);
      for (int i = 0; i < bv->num_blocks (); i++)
	SELF_CHECK (bv->block (i)->start () <= bv->block (i)->end ());

      SELF_CHECK (find_symbol (cu, "bad_section") == nullptr);
      SELF_CHECK (find_symbol (cu, "orphan") == nullptr);

      /* The local is in the block of the block's 0x10 bytes.  */
      symbol *local = find_symbol (cu, "in_block");
      SELF_CHECK (local != nullptr);
      const block *holder = nullptr;
      for (int i = 0; i < bv->num_blocks (); i++)
	for (symbol *sym : bv->block (i)->multidict_symbols ())
	  if (sym == local)
	    holder = bv->block (i);
      SELF_CHECK (holder != nullptr && holder->start () == 0x140001010
		  && holder->end () == 0x140001020);
    });
}

/* Return true if OUT holds TEXT.  */

static bool
has_text (const std::string &out, const std::string &text)
{
  return out.find (text) != std::string::npos;
}

/* Run the GDB command COMMAND and return what it printed.  */

static std::string
command_output (const std::string &command)
{
  std::string out;
  execute_command_to_string (out, command.c_str (), 0, false);
  return out;
}

/* Test pdb_sym_rec_type_name.  Check the name of a known kind, of S_SKIP,
   and the form of a kind GDB does not know.  */

static void
test_sym_rec_type_name ()
{
  SELF_CHECK (pdb_sym_rec_type_name (S_GPROC32) == "S_GPROC32");
  SELF_CHECK (pdb_sym_rec_type_name (S_SKIP) == "S_SKIP");
  SELF_CHECK (pdb_sym_rec_type_name (0x9999) == "(unknown:9999)");
}

/* Test "maint info pdb-symbols" on a module built in memory.  The module
   has a procedure with a local whose range and gap are empty, a procedure
   of size 0, an S_GPROC32_ID, a thunk whose name holds an escape byte, a
   record of a kind GDB does not know, and a procedure record cut short.
   Check each record's line: the range of an empty procedure or range
   shows its start only, the _ID procedure shows its id, the escape byte
   is printed as \x1b, and the last two records print {unsupported} and
   {truncated}.  Check the section names of 0 and of a section that is
   not there, and that stream= and modi= reject a bad value.  */

static void
test_symbols_command ()
{
  test_module m;
  m.symbol (S_GPROC32, proc_body ("f", 0, 0x40));
  m.symbol (S_LOCAL, local_body ("v"));
  gdb::byte_vector empty_range = defrange_reg_body (328, 1, 0x10, 0);
  append_gap (empty_range, 4, 0);
  m.symbol (S_DEFRANGE_REGISTER, empty_range);
  m.symbol (S_END, {});
  m.symbol (S_GPROC32, proc_body ("empty", 0x40, 0));
  m.symbol (S_END, {});
  gdb::byte_vector id_proc = proc_body ("idf", 0x50, 0x10);
  put_u32 (id_proc, PDB_SYMBOL_FUNC_TYPE_OFFS, 0x1234);
  m.symbol (S_GPROC32_ID, id_proc);
  m.symbol (S_END, {});
  gdb::byte_vector thunk (PDB_SYMBOL_THUNK_NAME_OFFS, 0);
  thunk[PDB_SYMBOL_THUNK_SECTION_NUM_OFFS] = 1;
  for (const char *p = "t\x1b[31m"; *p != '\0'; p++)
    thunk.push_back (*p);
  thunk.push_back (0);
  m.symbol (S_THUNK32, thunk);
  m.symbol (S_END, {});
  m.symbol (0x9999, { 1, 2 });
  m.symbol (S_GPROC32, gdb::byte_vector (4, 0));

  read_one_module (m, [] (pdb_per_objfile *pdb, compunit_symtab *)
    {
      pdb->pdb_file_path = "pdb-selftest.pdb";
      const std::string path = " path=pdb-selftest.pdb";
      std::string out = command_output ("maint info pdb-symbols" + path);
      SELF_CHECK (has_text (out, "00000000-0000003F [sz:64] ti=0000"));
      SELF_CHECK (has_text (out, "range=[(unknown):00000010] gaps=[00000014]"));
      SELF_CHECK (has_text (out, ":00000040 [sz:0] ti=0000 `empty`"));
      SELF_CHECK (has_text (out, "[sz:16] id=1234 ti=0000 `idf`"));
      SELF_CHECK (has_text (out, "sz=0 `t\\x1b[31m`"));
      SELF_CHECK (!has_text (out, "\x1b"));
      SELF_CHECK (has_text (out, "(unknown:9999)"));
      SELF_CHECK (has_text (out, "{unsupported}"));
      SELF_CHECK (has_text (out, "{truncated}"));
      SELF_CHECK (has_text (out, "(scope end marker)"));

      SELF_CHECK (strcmp (pdb->get_section_name (0), "(none)") == 0);
      SELF_CHECK (strcmp (pdb->get_section_name (2), "(unknown)") == 0);

      SELF_CHECK (error_of ([&] { command_output ("maint info pdb-symbols"
						   + path + " stream=sym"); })
		  == "Unknown argument \"stream=sym\"; the arguments are "
		     "path=, modi=.");
      SELF_CHECK (error_of ([&] { command_output ("maint info pdb-symbols"
						   + path + " modi=1"); })
		  == "Module index 1 out of range: the last module is 0.");
    });
}

/* Test "maint info pdb-sym-records" and "maint info pdb-psi" on streams
   built in memory.  The symbol record stream holds an S_PUB32 and a record
   of a kind GDB does not know.  The PSGSI's hash records name both, then
   hold an empty slot and an offset past the stream.  Its address map
   names the S_PUB32 and an offset past the stream.  Check each record's
   line, that the empty slot is printed as empty, that both bad offsets
   are printed as out of bounds, and that neither command takes modi=.
   Check that pdb_dump_parse_record prints a record whose length cannot
   hold its kind as cut short.  */

static void
test_sym_records_commands ()
{
  pdb_per_objfile records (nullptr);
  gdb::byte_vector hr;
  add_sym_record (records, hr, S_PUB32, pub32_body (0, 1, 0x100, "pub"));
  add_sym_record (records, hr, 0x9999, { 0, 0 });
  put_u32 (hr, hr.size (), 0);
  put_u32 (hr, hr.size (), 1);
  put_u32 (hr, hr.size (), 0x8000);
  put_u32 (hr, hr.size (), 1);

  gdb::byte_vector gsi;
  put_u32 (gsi, 0, GSI_HASH_HDR_SIGNATURE);
  put_u32 (gsi, 4, GSI_HASH_HDR_VERSION);
  put_u32 (gsi, 8, hr.size ());
  put_u32 (gsi, 12, 0);
  gsi.insert (gsi.end (), hr.begin (), hr.end ());
  gdb::byte_vector addr_map;
  put_u32 (addr_map, 0, 0);
  put_u32 (addr_map, 4, 0x7fff);
  gdb::byte_vector psgsi (PSGSI_HDR_SIZE, 0);
  put_u32 (psgsi, PSGSI_HDR_SYM_HASH_OFFS, gsi.size ());
  put_u32 (psgsi, PSGSI_HDR_ADDR_MAP_OFFS, addr_map.size ());
  psgsi.insert (psgsi.end (), gsi.begin (), gsi.end ());
  psgsi.insert (psgsi.end (), addr_map.begin (), addr_map.end ());

  test_pdb file;
  file.streams.resize (5);
  file.streams.push_back (psgsi);
  file.build ();
  test_module_reader r (file, 1);
  if (r.pdb == nullptr)
    return;
  r.pdb->sym_record_data = records.sym_record_data;
  r.pdb->psgsi_stream = 5;
  r.pdb->pdb_file_path = "pdb-selftest.pdb";
  const std::string path = " path=pdb-selftest.pdb";

  std::string out = command_output ("maint info pdb-sym-records" + path);
  SELF_CHECK (has_text (out, "[0] 110e S_PUB32"));
  SELF_CHECK (has_text (out, "flags=00000000 `pub`"));
  SELF_CHECK (has_text (out, "[1] 9999 (unknown:9999)"));
  SELF_CHECK (has_text (out, "{unsupported}"));

  out = command_output ("maint info pdb-psi" + path);
  SELF_CHECK (has_text (out, "[0] offset:0"));
  SELF_CHECK (has_text (out, "[2] (empty)"));
  SELF_CHECK (has_text (out, "[3] offset=32767 (out of bounds)"));
  SELF_CHECK (has_text (out, "Address map: 2 entries"));
  SELF_CHECK (has_text (out, "[1] offset=32767 (out of bounds)"));

  for (const char *command : { "maint info pdb-sym-records",
			       "maint info pdb-psi" })
    SELF_CHECK (error_of ([&] { command_output (std::string (command) + path
						 + " modi=0"); })
		== "Unknown argument \"modi=0\"; the arguments are path=.");

  for (uint16_t reclen : { 0, 1 })
    {
      std::string printed;
      execute_fn_to_string (printed, [&] ()
	{
	  pdb_dump_parse_record (r.pdb, r.pdb->sym_record_data.data () + 4,
				 S_PUB32, reclen);
	}, false);
      SELF_CHECK (has_text (printed, "{truncated}"));
    }
}

/* Test how the reader attaches locations to locals.  Build procedures and
   check the entries of each local's baton.  A procedure's S_FRAMEPROC gives
   the frame register of its frame-relative locals, and the next procedure
   without one gets the default register again.  An S_DEFRANGE_* record the
   reader does not use must not end the sequence of a local's ranges.  A
   range in no section, one that runs past its section and one in a register
   GDB does not map give no entry, no entry, and an entry without a
   register.  Gaps are kept in all three ranged forms.  The record of a
   spilled member gives no location, and an optimized-out local keeps none
   after a range.  A parameter takes the S_FRAMEPROC's parameter base
   pointer, which can differ from the one of the locals.  */

static void
test_defrange_parse ()
{
  /* The S_FRAMEPROC flags that give RBP for locals and RSP for
     parameters, and R13 for both.  */
  const uint32_t rbp_frame = ((2 << PDB_FRAMEPROC_LOCAL_BP_SHIFT)
			      | (1 << PDB_FRAMEPROC_PARAM_BP_SHIFT));
  const uint32_t r13_frame = ((3 << PDB_FRAMEPROC_LOCAL_BP_SHIFT)
			      | (3 << PDB_FRAMEPROC_PARAM_BP_SHIFT));

  test_module m;
  m.symbol (S_GPROC32, proc_body ("framed", 0, 0x40));
  m.symbol (S_FRAMEPROC, frameproc_body (0x20, rbp_frame));
  m.symbol (S_LOCAL, local_body ("a"));
  m.symbol (S_DEFRANGE_FRAMEPOINTER_REL, defrange_fprel_body (-8, 1, 0, 0x40));
  m.symbol (S_LOCAL, local_body ("pa", CV_LVARFLAG_IS_PARAM));
  m.symbol (S_DEFRANGE_FRAMEPOINTER_REL, defrange_fprel_body (16, 1, 0, 0x40));
  m.symbol (S_END, {});

  m.symbol (S_GPROC32, proc_body ("plain", 0x40, 0x40));
  m.symbol (S_LOCAL, local_body ("b"));
  m.symbol (S_DEFRANGE_FRAMEPOINTER_REL,
	    defrange_fprel_body (4, 1, 0x40, 0x40));
  m.symbol (S_LOCAL, local_body ("c"));
  m.symbol (S_DEFRANGE_REGISTER, defrange_reg_body (328, 1, 0x40, 0x10));
  m.symbol (S_DEFRANGE, gdb::byte_vector (8, 0));
  m.symbol (S_DEFRANGE_REGISTER, defrange_reg_body (331, 1, 0x50, 0x10));
  m.symbol (S_LOCAL, local_body ("d"));
  m.symbol (S_DEFRANGE_REGISTER, defrange_reg_body (328, 9, 0x40, 0x10));
  m.symbol (S_LOCAL, local_body ("e"));
  m.symbol (S_DEFRANGE_REGISTER, defrange_reg_body (328, 1, 0xff0, 0x20));
  m.symbol (S_LOCAL, local_body ("f"));
  m.symbol (S_DEFRANGE_REGISTER, defrange_reg_body (9999, 1, 0x40, 0x10));

  /* A range with two gaps in each of the three ranged forms.  */
  m.symbol (S_LOCAL, local_body ("g"));
  m.symbol (S_DEFRANGE_SUBFIELD, gdb::byte_vector (12, 0));
  gdb::byte_vector reg_gaps = defrange_reg_body (328, 1, 0x40, 0x40);
  append_gap (reg_gaps, 0x10, 8);
  append_gap (reg_gaps, 0x28, 4);
  m.symbol (S_DEFRANGE_REGISTER, reg_gaps);
  m.symbol (S_LOCAL, local_body ("h"));
  gdb::byte_vector regrel_gaps = defrange_regrel_body (335, 24, 1, 0x40, 0x40);
  append_gap (regrel_gaps, 0x20, 0x10);
  m.symbol (S_DEFRANGE_REGISTER_REL, regrel_gaps);
  m.symbol (S_LOCAL, local_body ("i"));
  gdb::byte_vector fprel_gaps = defrange_fprel_body (4, 1, 0x40, 0x40);
  append_gap (fprel_gaps, 8, 4);
  m.symbol (S_DEFRANGE_FRAMEPOINTER_REL, fprel_gaps);

  /* The record of a spilled member, and a range after an optimized-out
     local.  */
  m.symbol (S_LOCAL, local_body ("j"));
  m.symbol (S_DEFRANGE_REGISTER_REL,
	    defrange_regrel_body (335, 24, 1, 0x40, 0x40,
				  PDB_DEFRANGE_REGREL_SPILLED_MEMBER | 128));
  m.symbol (S_LOCAL, local_body ("k", CV_LVARFLAG_OPT_OUT));
  m.symbol (S_DEFRANGE_REGISTER, defrange_reg_body (328, 1, 0x40, 0x10));
  m.symbol (S_END, {});

  /* A procedure whose S_FRAMEPROC gives R13 for locals and parameters.  */
  m.symbol (S_GPROC32, proc_body ("viar13", 0x80, 0x40));
  m.symbol (S_FRAMEPROC, frameproc_body (0x20, r13_frame));
  m.symbol (S_LOCAL, local_body ("l"));
  m.symbol (S_DEFRANGE_FRAMEPOINTER_REL,
	    defrange_fprel_body (12, 1, 0x80, 0x40));
  m.symbol (S_END, {});

  read_one_module (m, [] (pdb_per_objfile *pdb, compunit_symtab *cu)
    {
      gdbarch *arch = pdb->objfile->arch ();
      int rsp = gdbarch_codeview_default_frame_regnum (arch);
      int rbp = gdbarch_codeview_local_base_pointer_regnum (arch, 2);
      int rax = gdbarch_codeview_reg_to_regnum (arch, 328);
      int rdx = gdbarch_codeview_reg_to_regnum (arch, 331);
      int r13 = gdbarch_codeview_local_base_pointer_regnum (arch, 3);
      SELF_CHECK (rsp >= 0 && rbp >= 0 && rsp != rbp);

      /* Check that the S_FRAMEPROC's register applies to its procedure and
	 that the next procedure falls back to the default.  */
      const pdb_loclist_baton *a = find_baton (cu, "a");
      SELF_CHECK (a != nullptr && count_entries (a) == 1
		  && a->entries->gdb_regnum == rbp
		  && a->entries->offset == -8 && !a->entries->is_register);
      const pdb_loclist_baton *pa = find_baton (cu, "pa");
      SELF_CHECK (pa != nullptr && count_entries (pa) == 1
		  && pa->entries->gdb_regnum == rsp
		  && pa->entries->offset == 16);
      const pdb_loclist_baton *l = find_baton (cu, "l");
      SELF_CHECK (l != nullptr && count_entries (l) == 1
		  && l->entries->gdb_regnum == r13);
      const pdb_loclist_baton *b = find_baton (cu, "b");
      SELF_CHECK (b != nullptr && count_entries (b) == 1
		  && b->entries->gdb_regnum == rsp && b->entries->offset == 4);

      /* Check that both ranges around the S_DEFRANGE are kept.  */
      const pdb_loclist_baton *c = find_baton (cu, "c");
      SELF_CHECK (c != nullptr && count_entries (c) == 2);
      if (c != nullptr && count_entries (c) == 2)
	SELF_CHECK ((c->entries->gdb_regnum == rax
		     && c->entries->next->gdb_regnum == rdx)
		    || (c->entries->gdb_regnum == rdx
			&& c->entries->next->gdb_regnum == rax));

      /* Check the ranges in no section and past their section.  */
      for (const char *name : { "d", "e" })
	{
	  const pdb_loclist_baton *baton = find_baton (cu, name);
	  SELF_CHECK (baton != nullptr && baton->entries == nullptr);
	}

      /* Check the register GDB does not map.  */
      const pdb_loclist_baton *f = find_baton (cu, "f");
      SELF_CHECK (f != nullptr && count_entries (f) == 1
		  && f->entries->gdb_regnum == -1);

      /* Check the gaps of the three forms: their addresses, and the
	 register and offset of each entry.  */
      const pdb_loclist_baton *g = find_baton (cu, "g");
      SELF_CHECK (g != nullptr && count_entries (g) == 1
		  && g->entries->is_register && g->entries->gdb_regnum == rax
		  && g->entries->num_gaps == 2
		  && g->entries->gaps[0].start == 0x140001050
		  && g->entries->gaps[0].end == 0x140001058
		  && g->entries->gaps[1].start == 0x140001068
		  && g->entries->gaps[1].end == 0x14000106c);
      const pdb_loclist_baton *h = find_baton (cu, "h");
      SELF_CHECK (h != nullptr && count_entries (h) == 1
		  && !h->entries->is_register && h->entries->offset == 24
		  && h->entries->num_gaps == 1
		  && h->entries->gaps[0].start == 0x140001060
		  && h->entries->gaps[0].end == 0x140001070);
      const pdb_loclist_baton *i = find_baton (cu, "i");
      SELF_CHECK (i != nullptr && count_entries (i) == 1
		  && i->entries->gdb_regnum == rsp && i->entries->num_gaps == 1
		  && i->entries->gaps[0].start == 0x140001048
		  && i->entries->gaps[0].end == 0x14000104c);

      /* Check that a spilled member gives no location, and that a local the
	 compiler marked optimized out keeps none after a range.  */
      const pdb_loclist_baton *j = find_baton (cu, "j");
      SELF_CHECK (j != nullptr && j->entries == nullptr);
      symbol *k = find_symbol (cu, "k");
      SELF_CHECK (k != nullptr && !pdb_is_pdb_location (k)
		  && k->loc_class () == LOC_OPTIMIZED_OUT);
    });
}

/* Test a register-relative location whose register is CV_REG_VFRAME, the
   frame register of the procedure's S_FRAMEPROC.  Check that the
   location uses RBP.  */

static void
test_defrange_vframe ()
{
  test_module m;
  m.symbol (S_GPROC32, proc_body ("framed", 0, 0x40));
  m.symbol (S_FRAMEPROC,
	    frameproc_body (0x20, 2 << PDB_FRAMEPROC_LOCAL_BP_SHIFT));
  m.symbol (S_LOCAL, local_body ("vf"));
  m.symbol (S_DEFRANGE_REGISTER_REL,
	    defrange_regrel_body (CV_REG_VFRAME, 12, 1, 0, 0x40));
  m.symbol (S_END, {});

  read_one_module (m, [] (pdb_per_objfile *pdb, compunit_symtab *cu)
    {
      gdbarch *arch = pdb->objfile->arch ();
      int rbp = gdbarch_codeview_local_base_pointer_regnum (arch, 2);
      const pdb_loclist_baton *vf = find_baton (cu, "vf");
      SELF_CHECK (vf != nullptr && count_entries (vf) == 1
		  && vf->entries->gdb_regnum == rbp
		  && vf->entries->offset == 12);
    });
}

/* Test S_BLOCK32 records that must make no block.  A block inside an
   inline site without code ranges, inside a procedure that is skipped for
   its bad section, and one that lies outside its procedure keep no local,
   so that the compunit has only its global and static blocks and the two
   procedures' blocks.  */

static void
test_scope_blocks ()
{
  test_module m;
  m.symbol (S_GPROC32, proc_body ("caller", 0, 0x40));
  m.symbol (S_BLOCK32, block_body (1, 0x80, 0x10));
  m.symbol (S_LOCAL, local_body ("outside_block"));
  m.symbol (S_END, {});
  m.symbol (S_END, {});
  gdb::byte_vector skipped = proc_body ("skipped", 0x100, 0x40);
  skipped[PDB_SYMBOL_FUNC_SECTION_NUM_OFFS] = 9;
  m.symbol (S_GPROC32, skipped);
  m.symbol (S_BLOCK32, block_body (1, 0x110, 0x10));
  m.symbol (S_LOCAL, local_body ("in_skipped_block"));
  m.symbol (S_END, {});
  m.symbol (S_END, {});
  m.symbol (S_GPROC32, proc_body ("other", 0x200, 0x40));
  m.symbol (S_END, {});

  read_one_module (m, [] (pdb_per_objfile *, compunit_symtab *cu)
    {
      const blockvector *bv = cu->blockvector ();
      SELF_CHECK (bv->num_blocks () == 4);
      for (int i = 0; i < bv->num_blocks (); i++)
	SELF_CHECK (bv->block (i)->start () <= bv->block (i)->end ());
      for (const char *name : { "outside_block", "in_skipped_block" })
	SELF_CHECK (find_symbol (cu, name) == nullptr);
    });
}

/* Test pdb_sym_body_valid.  Check that every record kind the reader
   reads has a minimum body, and that a kind whose last field is a name
   needs the name's terminator inside the record.  */

static void
test_sym_body_valid ()
{
  const uint16_t kinds[] = {
    S_GPROC32, S_LPROC32, S_GPROC32_ID, S_LPROC32_ID, S_PUB32, S_GDATA32,
    S_LDATA32, S_THUNK32,
    S_LOCAL, S_BLOCK32, S_FRAMEPROC, S_DEFRANGE_REGISTER,
    S_DEFRANGE_REGISTER_REL, S_DEFRANGE_FRAMEPOINTER_REL,
    S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE,
    S_OBJNAME, S_BPREL32, S_LMANDATA, S_GMANDATA, S_SECTION, S_EXPORT,
    S_COFFGROUP, S_FILESTATIC, S_COBOLUDT,
    S_CONSTANT, S_DATAREF, S_GTHREAD32, S_LTHREAD32, S_PROCREF, S_LPROCREF,
    S_LABEL32, S_REGISTER, S_REGREL32,
  };

  for (uint16_t kind : kinds)
    {
      size_t min = pdb_sym_min_body_size (kind);
      SELF_CHECK (min > 0);

      /* Check a body one byte short.  */
      gdb::byte_vector body (min - 1, 0);
      SELF_CHECK (!pdb_sym_body_valid (kind, body.data (), body.size ()));

      /* Check the minimum, which is an empty name or the fixed fields
	 alone.  */
      body.assign (min, 0);
      SELF_CHECK (pdb_sym_body_valid (kind, body.data (), body.size ()));

      if (!pdb_sym_has_trailing_name (kind))
	continue;

      /* Check a name that runs to the end of the record.  */
      body.assign (min + 8, 'A');
      SELF_CHECK (!pdb_sym_body_valid (kind, body.data (), body.size ()));
      body.back () = 0;
      SELF_CHECK (pdb_sym_body_valid (kind, body.data (), body.size ()));
    }

  /* Check that a kind the reader does not read needs no body.  */
  SELF_CHECK (pdb_sym_body_valid (0xffff, nullptr, 0));
}

/* Test pdb_extract_string.  Check that a string is read only when its
   terminator is inside the buffer.  */

static void
test_extract_string ()
{
  const gdb_byte name[] = { 'a', 'b', 'c', 0, 'd' };
  SELF_CHECK (pdb_extract_string (name, name + 4) == (const char *) name);
  SELF_CHECK (pdb_extract_string (name, name + 3) == nullptr);
  SELF_CHECK (pdb_extract_string (name + 3, name + 4)
	      == (const char *) name + 3);
  SELF_CHECK (pdb_extract_string (name + 4, name + 5) == nullptr);
  SELF_CHECK (pdb_extract_string (name, name) == nullptr);
  SELF_CHECK (pdb_extract_string (name + 4, name) == nullptr);
}

/* Return the body of an S_GDATA32 or S_LDATA32 at SECTION:OFFSET named
   NAME.  Leave out the terminator unless TERMINATED.  */

static gdb::byte_vector
data32_body (uint16_t section, uint32_t offset, const std::string &name,
	     bool terminated = true)
{
  gdb::byte_vector body;
  put_u32 (body, PDB_SYMBOL_VAR_TYPE_OFFS, 0x74);
  put_u32 (body, PDB_SYMBOL_VAR_SECTION_OFFS_OFFS, offset);
  body.push_back (section & 0xff);
  body.push_back (section >> 8);
  body.insert (body.end (), name.begin (), name.end ());
  if (terminated)
    body.push_back (0);
  return body;
}

/* Test pdb_data_names.  Check that the data records name the objects in
   their sections, and that the first record at an address gives its
   name.  A record names nothing when it is past the end of its section,
   in no section of the image, cut short, or has an empty or unterminated
   name.  */

static void
test_data_names ()
{
  pdb_per_objfile pdb (nullptr);
  pdb.section_addresses = { 0x140001000, 0x140002000 };
  pdb.section_sizes = { 0x100, 0x200 };

  gdb::byte_vector hr;
  add_sym_record (pdb, hr, S_GDATA32, data32_body (1, 0x10, "global"));
  add_sym_record (pdb, hr, S_LDATA32, data32_body (2, 0x200, "at_end"));
  add_sym_record (pdb, hr, S_GDATA32, data32_body (2, 0x201, "past_end"));
  add_sym_record (pdb, hr, S_GDATA32, data32_body (1, 0xffffffff, "wrap"));
  add_sym_record (pdb, hr, S_GDATA32, data32_body (3, 0x10, "nosect"));
  add_sym_record (pdb, hr, S_GDATA32, data32_body (0, 0x10, "zero"));
  add_sym_record (pdb, hr, S_GDATA32, data32_body (1, 0x20, ""));
  add_sym_record (pdb, hr, S_GDATA32, data32_body (1, 0x30, "open", false));
  add_sym_record (pdb, hr, S_LDATA32, data32_body (1, 0x10, "second"));
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 1, 0x40, "public"));
  gdb::byte_vector cut = data32_body (1, 0x50, "");
  cut.resize (PDB_SYMBOL_VAR_NAME_OFFS);
  add_sym_record (pdb, hr, S_GDATA32, cut);

  auto names = pdb_data_names (&pdb);
  SELF_CHECK (names.size () == 2);

  auto global = names.find (0x140001010);
  SELF_CHECK (global != names.end ()
	      && strcmp (global->second.first, "global") == 0
	      && global->second.second == 1);
  auto at_end = names.find (0x140002200);
  SELF_CHECK (at_end != names.end ()
	      && strcmp (at_end->second.first, "at_end") == 0
	      && at_end->second.second == 2);
}

/* Test the minimal symbols of a PSGSI's publics.  Check that a global
   variable's minimal symbol has its source name from its global data
   record, that a string literal or a public without a name has none, and
   that a function that has an __imp_ or _imp_ import address slot is an
   import thunk.  */

static void
test_minsyms ()
{
  /* Collect the symbol records without an objfile.  */
  pdb_per_objfile pdb (nullptr);
  gdb::byte_vector hr;
  add_sym_record (pdb, hr, S_PUB32,
		  pub32_body (0, 1, 0x100, "?g_counter@@3HA"));
  add_sym_record (pdb, hr, S_GDATA32, data32_body (1, 0x100, "g_counter"));
  add_sym_record (pdb, hr, S_PUB32,
		  pub32_body (0, 1, 0x200, "??_C@_05ABCDEF@hello@"));
  add_sym_record (pdb, hr, S_PUB32,
		  pub32_body (CV_PUBSYMFLAGS_FUNCTION, 1, 0x300, "Import"));
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 1, 0x400, "__imp_Import"));
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 1, 0x500, ""));
  add_sym_record (pdb, hr, S_PUB32,
		  pub32_body (CV_PUBSYMFLAGS_FUNCTION, 1, 0x600, "Other"));
  add_sym_record (pdb, hr, S_PUB32, pub32_body (0, 1, 0x700, "_imp_Other"));

  /* Build the PSGSI from its header, the GSI hash header and the hash
     records, with no buckets.  */
  gdb::byte_vector gsi;
  put_u32 (gsi, 0, GSI_HASH_HDR_SIGNATURE);
  put_u32 (gsi, 4, GSI_HASH_HDR_VERSION);
  put_u32 (gsi, 8, hr.size ());
  put_u32 (gsi, 12, 0);
  gsi.insert (gsi.end (), hr.begin (), hr.end ());
  gdb::byte_vector psgsi (PSGSI_HDR_SIZE, 0);
  put_u32 (psgsi, PSGSI_HDR_SYM_HASH_OFFS, gsi.size ());
  psgsi.insert (psgsi.end (), gsi.begin (), gsi.end ());

  test_pdb with_psgsi;
  with_psgsi.streams.resize (5);
  with_psgsi.streams.push_back (psgsi);
  with_psgsi.build ();
  test_module_reader r2 (with_psgsi, 1);
  if (r2.pdb == nullptr)
    return;
  r2.pdb->sym_record_data = pdb.sym_record_data;
  r2.pdb->psgsi_stream = 5;
  pdb_build_minsyms (r2.pdb);

  objfile *objf = r2.obj.objfile;
  bound_minimal_symbol var
    = lookup_minimal_symbol (current_program_space, "g_counter", objf);
  SELF_CHECK (var.minsym != nullptr);
  SELF_CHECK (lookup_minimal_symbol (current_program_space, "?g_counter@@3HA",
				     objf).minsym == nullptr);
  bound_minimal_symbol thunk
    = lookup_minimal_symbol (current_program_space, "Import", objf);
  SELF_CHECK (thunk.minsym != nullptr
	      && thunk.minsym->type () == mst_solib_trampoline);
  bound_minimal_symbol other
    = lookup_minimal_symbol (current_program_space, "Other", objf);
  SELF_CHECK (other.minsym != nullptr
	      && other.minsym->type () == mst_solib_trampoline);
  for (minimal_symbol *msym : objf->msymbols ())
    SELF_CHECK (!startswith (msym->linkage_name (), "??_C@")
		&& msym->linkage_name ()[0] != '\0');
}

/* Test pdb_cv_lang_to_language.  Check each CV_CFL_LANG code that names a
   language GDB knows, C++, and codes of languages GDB does not know.  */

static void
test_cv_language ()
{
  SELF_CHECK (pdb_cv_lang_to_language (CV_CFL_C) == language_c);
  SELF_CHECK (pdb_cv_lang_to_language (0x01) == language_cplus_);
  SELF_CHECK (pdb_cv_lang_to_language (CV_CFL_FORTRAN) == language_fortran);
  SELF_CHECK (pdb_cv_lang_to_language (CV_CFL_MASM) == language_asm);
  SELF_CHECK (pdb_cv_lang_to_language (CV_CFL_PASCAL) == language_pascal);
  SELF_CHECK (pdb_cv_lang_to_language (CV_CFL_OBJC) == language_objc);
  SELF_CHECK (pdb_cv_lang_to_language (CV_CFL_RUST) == language_rust);
  SELF_CHECK (pdb_cv_lang_to_language (CV_CFL_GO) == language_go);
  SELF_CHECK (pdb_cv_lang_to_language (CV_CFL_D) == language_d);
  /* COBOL, C#, Objective-C++ and Swift.  */
  for (uint8_t code : { 0x06, 0x0a, 0x12, 0x13 })
    SELF_CHECK (pdb_cv_lang_to_language (code) == language_cplus_);
}

} /* namespace selftests */

#endif /* GDB_SELF_TEST */

} /* namespace pdb */

INIT_GDB_FILE (pdb_read_symbols)
{
  pdb::pdb_init_loclist ();

#if GDB_SELF_TEST
  selftests::register_test ("pdb-sym-record-hdr",
			    pdb::selftests::test_sym_record_hdr);
  selftests::register_test ("pdb-psgsi-hash-record",
			    pdb::selftests::test_psgsi_hash_record);
  selftests::register_test ("pdb-psgsi-public",
			    pdb::selftests::test_psgsi_public);
  selftests::register_test ("pdb-psgsi-public-range",
			    pdb::selftests::test_psgsi_public_range);
  selftests::register_test ("pdb-gsi-hash-header",
			    pdb::selftests::test_gsi_hash_header);
  selftests::register_test ("pdb-loclist-select",
			    pdb::selftests::test_loclist_select);
  selftests::register_test ("pdb-prologue-ends",
			    pdb::selftests::test_prologue_ends);
  selftests::register_test ("pdb-scopes",
			    pdb::selftests::test_scopes);
  selftests::register_test ("pdb-sym-rec-type-name",
			    pdb::selftests::test_sym_rec_type_name);
  selftests::register_test ("pdb-symbols-command",
			    pdb::selftests::test_symbols_command);
  selftests::register_test ("pdb-sym-records-commands",
			    pdb::selftests::test_sym_records_commands);
  selftests::register_test ("pdb-defrange-parse",
			    pdb::selftests::test_defrange_parse);
  selftests::register_test ("pdb-defrange-vframe",
			    pdb::selftests::test_defrange_vframe);
  selftests::register_test ("pdb-scope-blocks",
			    pdb::selftests::test_scope_blocks);
  selftests::register_test ("pdb-sym-body-valid",
			    pdb::selftests::test_sym_body_valid);
  selftests::register_test ("pdb-extract-string",
			    pdb::selftests::test_extract_string);
  selftests::register_test ("pdb-data-names",
			    pdb::selftests::test_data_names);
  selftests::register_test ("pdb-minsyms",
			    pdb::selftests::test_minsyms);
  selftests::register_test ("pdb-cv-language",
			    pdb::selftests::test_cv_language);
#endif
}
