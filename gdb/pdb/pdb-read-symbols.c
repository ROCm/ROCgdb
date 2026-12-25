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

/* Read module and global symbols.

   References:
     - microsoft-pdb cvinfo.h: https://github.com/microsoft/microsoft-pdb  */

#include "symtab.h"
#include "gdbtypes.h"
#include "objfiles.h"
#include "buildsym.h"
#include "complaints.h"
#include "pdb/pdb-internal.h"
#include "event-top.h"
#include "gdbsupport/scoped_restore.h"

#include <string.h>
#include <string>
#include <unordered_map>
#include <chrono>
#include "gdbsupport/selftest.h"

namespace pdb
{

/* Parser for a CodeView symbol stream.  */

class pdb_sym_parser
{
public:
  pdb_sym_parser (pdb_per_objfile *pdb_, buildsym_compunit *cu_,
		  pdb_range_pair_vec *func_ranges_,
		  enum language lang_,
		  pdb_symbol_lines *sym_lines_)
    : m_pdb (pdb_),
      m_cu (cu_),
      m_func_ranges (func_ranges_),
      m_lang (lang_),
      m_sym_lines (sym_lines_)
  {
  }

  DISABLE_COPY_AND_ASSIGN (pdb_sym_parser);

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
  void handle_thunk_sym ();
  void handle_scope_end_sym ();
  void push_empty_scope ();

  /* Expose open scopes for end-of-stream recovery.  */
  pdb_scope_stack &scope_stack ()
  {
    return m_scope_stack;
  }

private:

  pdb_per_objfile *m_pdb;
  buildsym_compunit *m_cu;
  pdb_range_pair_vec *m_func_ranges;
  enum language m_lang;

  /* The module's C13 line table: line rows by address, and the symbols
     waiting to be given their source file and line once the compunit is
     built.  Null when the records are only dumped.  */
  pdb_symbol_lines *m_sym_lines = nullptr;

  pdb_scope_stack m_scope_stack;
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
inline constexpr auto PDB_SYMBOL_FUNC_SECTION_OFFS_OFFS = 28;
inline constexpr auto PDB_SYMBOL_FUNC_SECTION_NUM_OFFS = 32;
inline constexpr auto PDB_SYMBOL_FUNC_FLAGS_OFFS = 34;

/* CV_PROCFLAGS bit for a procedure that does not return.  */
inline constexpr uint8_t CV_PFLAG_NEVER = 0x08;

/* S_GDATA32 / S_LDATA32 - Global/local data/variable [cvinfo.h: DATASYM32]
       uint32_t typind      TPI type index
       uint32_t offset      offset within section
       uint16_t segment     section number
       char     name[]  */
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

/* S_THUNK32 - Thunk record for indirect calls [cvinfo.h: THUNKSYM32]
       uint32_t pParent    pointer to the parent
       uint32_t pEnd       pointer to this blocks end
       uint32_t pNext      pointer to next symbol
       uint32_t off        offset within section
       uint16_t seg        section number
       uint16_t len        length of thunk
       uint8_t  ord        type of thunk
       char     name[]    */
inline constexpr auto PDB_SYMBOL_THUNK_NAME_OFFS = 21;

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

/* Parsed symbol fields shared by the record-specific builders.  */
struct pdb_sym
{
  uint16_t rectype;
  /* NAME and RAW_NAME may point into the record, so they live only as long
     as the module's stream buffer: copy them to keep them.  */
  const char *name = nullptr;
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
    name = pdb_canonical_name (pdb, CSTR (rec_data + offset));
  }

  /* Set type_index from a byte offset into rec_data.  */
  void set_type (uint32_t offset)
  {
    type_index = read_u32 (rec_data + offset);
  }

  /* Undo any load bias in ADDR, as pub_mangled_names is keyed by
     unrelocated address.  */
  CORE_ADDR unrelocated_pub_key (CORE_ADDR addr) const
  {
    return addr - pdb->objfile->text_section_offset ();
  }

  /* The S_PUB32 public at ADDR that names this record: one that is the
     record's own name, as for a C or extern "C" function, or else a
     decorated one ("?...").  When identical code folding gave the address
     several decorated publics, only one whose decoration starts with the
     record's unqualified name ("?name@") is taken.  Null when none.  */

  const char *find_linkage_public (CORE_ADDR addr) const
  {
    auto it = pdb->pub_mangled_names.find (unrelocated_pub_key (addr));
    if (it == pdb->pub_mangled_names.end ())
      return nullptr;

    const pdb_publics_at &pubs = it->second;
    if (name != nullptr)
      {
	auto own = pubs.names.find (name);
	if (own != pubs.names.end ())
	  return own->data ();
      }
    if (pubs.num_decorated <= 1 || name == nullptr)
      return pubs.num_decorated == 1 ? pubs.decorated : nullptr;

    const char *last = name;
    for (const char *p = strstr (name, "::"); p != nullptr;
	 p = strstr (p + 2, "::"))
      last = p + 2;
    auto found = pubs.decorated_by_name.find (std::string_view (last));
    return found == pubs.decorated_by_name.end () ? nullptr : found->second;
  }

  /* Name the symbol.  GDB keeps both a symbol's natural name and its
     linkage name; the CodeView record gives only the natural name,
     NATURAL, and the linkage name is that of an S_PUB32 public symbol at
     ADDR, see find_linkage_public; without one the symbol has NATURAL
     only.  */

  void set_symbol_names (CORE_ADDR addr, const char *natural)
  {
    natural = pdb_canonical_name (pdb, natural);

    const char *linkage = find_linkage_public (addr);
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

  /* Allocate a symbol using the public name at ADDR when available.  */

  void allocate_symbol_named (domain_enum domain, CORE_ADDR addr,
			      const char *natural)
  {
    sym = pdb->objfile->new_symbol<symbol> ();
    gdb_assert (pdb->cur_parser != nullptr);
    sym->set_language (pdb->cur_parser->lang (),
		       &pdb->objfile->objfile_obstack);
    set_symbol_names (addr, natural);
    sym->set_domain (domain);
  }
};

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

private:
  uint8_t m_flags;
};

/* Handle S_GPROC32 / S_LPROC32 / S_GPROC32_ID / S_LPROC32_ID, whose body
   pdb_sym_body_valid has checked.  Opens a scope; the matching S_END will
   close it.  */

void
pdb_sym_parser::handle_func_sym (gdb_byte *rec_data, uint16_t rectype)
{
  pdb_func_sym fsym (rec_data, rectype, m_pdb, m_cu);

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

  CORE_ADDR start = m_pdb->map_section_offset_to_pc (fsym.sect_num,
						     fsym.sect_offs);
  auto *sym = fsym.create_gdb_sym (start);

  CORE_ADDR end = start + fsym.code_sz;
  m_cu->push_context (start);
  m_cu->set_current_context_function (sym);

  if (m_func_ranges != nullptr)
    m_func_ranges->push_back ({ start, end });

  pdb_scope_frame frame { end };
  m_scope_stack.push_back (frame);
}

/* Handle S_THUNK32.  Opens a scope; the matching S_END will close it.  */

void
pdb_sym_parser::handle_thunk_sym ()
{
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

/* Handle S_END / S_PROC_ID_END.
   Close the innermost open scope.  */

void
pdb_sym_parser::handle_scope_end_sym ()
{
  if (!m_scope_stack.empty ())
    {
      pdb_scope_frame frame = m_scope_stack.back ();
      m_scope_stack.pop_back ();
      m_cu->pop_context (frame.end, nullptr, frame.end != 0);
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
      return PDB_SYMBOL_VAR_NAME_OFFS + 1;
    case S_THUNK32:
      return PDB_SYMBOL_THUNK_NAME_OFFS + 1;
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
    case S_THUNK32:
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

/* See pdb-internal.h.  */

void
pdb_parse_symbols (pdb_per_objfile *pdb, pdb_module_info *mod_info,
		   gdb_byte *module_stream, buildsym_compunit *cu,
		   pdb_range_pair_vec *func_ranges,
		   enum language lang, pdb_symbol_lines *sym_lines)
{
  /* The symbols follow the stream's 4-byte CodeView signature.  */
  if (mod_info->sym_byte_size < PDB_MODULE_SYMBOLS_OFFS)
    return;

  gdb_byte *syms_start = module_stream + PDB_MODULE_SYMBOLS_OFFS;
  const gdb_byte *syms_end = module_stream + mod_info->sym_byte_size;
  pdb_sym_parser parser (pdb, cu, func_ranges, lang,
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
      uint16_t rectype = hdr->type;
      size_t rec_size = hdr->rec_size ();

      gdb_byte *rec_data = data + PDB_RECORD_DATA_OFFS;

      /* Reject records too small to hold their fixed fields, or whose name
	 runs past the record, before any handler reads them.  */
      size_t body_size = rec_size - PDB_RECORD_DATA_OFFS;
      if (!pdb_sym_body_valid (rectype, rec_data, body_size))
	{
	  if (pdb_sym_opens_scope (rectype))
	    parser.push_empty_scope ();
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

	case S_THUNK32:
	  parser.handle_thunk_sym ();
	  break;

	/* Records not read yet that open a scope, which their S_END
	   closes.  */
	case S_BLOCK32:
	case S_GMANPROC:
	case S_LMANPROC:
	case S_LPROC32_DPC:
	case S_LPROC32_DPC_ID:
	case S_WITH32:
	case S_SEPCODE:
	  parser.push_empty_scope ();
	  break;

	case S_END:
	case S_PROC_ID_END:
	  parser.handle_scope_end_sym ();
	  break;
	}

      data += rec_size;
    }

  /* Close any remaining open scopes.  */
  while (!parser.scope_stack ().empty ())
    {
      CORE_ADDR end_addr = parser.scope_stack ().back ().end;
      parser.scope_stack ().pop_back ();
      cu->pop_context (end_addr, nullptr, end_addr != 0);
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

/* Validate and parse a GSI hash region at DATA with DATA_SIZE bytes.
   Returns the parsed header on success, std::nullopt on failure.  The data
   pointer must point to the GSIHashHdr (i.e. past any PublicsStreamHeader).  */

static std::optional<pdb_gsi_hdr>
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
  return hdr;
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

/* The natural names of the data objects that the S_GDATA32 and S_LDATA32
   records of PDB's symbol record stream describe, keyed by unrelocated
   address.  A record cut short, one whose name has no terminator or is
   empty, and one whose offset is not in its section give no name.  */

static std::unordered_map<CORE_ADDR, const char *>
pdb_data_names (pdb_per_objfile *pdb)
{
  std::unordered_map<CORE_ADDR, const char *> names;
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
	       name);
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

  /* Show a data object that has both a public and a data record by its
     natural name.  A public carries only the decorated name, and there is
     no MSVC demangler.  */
  std::unordered_map<CORE_ADDR, const char *> data_names
    = pdb_data_names (pdb);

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

      /* Skip "??_C@" names, which name MSVC string literals.  ELF keeps a
	 string literal as a local .LC label outside the symbol table.  As
	 a minimal symbol it would label every pointer to a literal
	 ("<??_C@...> \"text\"").  */
      if (startswith (name, "??_C@"))
	continue;

      pdb->pub_mangled_names[unrel].add (name);
      const bool decorated = name[0] == '?';

      /* The cvpsfFunction flag of CV_PUBSYMFLAGS marks a public that is
	 code.  */
      const bool is_function = (pub_flags & CV_PUBSYMFLAGS_FUNCTION) != 0;
      enum minimal_symbol_type type = is_function ? mst_text : mst_data;
      const char *msym_name = name;

      if (!is_function)
	{
	  auto nat = data_names.find (unrel);
	  if (nat != data_names.end () && decorated)
	    msym_name = nat->second;
	}

      int sect_idx = sect_num - 1;
      reader.record_with_info (msym_name, unrelocated_addr (unrel), type,
			       sect_idx);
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

/* Test pdb_sym_body_valid.  Check that every record kind the reader
   reads has a minimum body, and that a kind whose last field is a name
   needs the name's terminator inside the record.  */

static void
test_sym_body_valid ()
{
  const uint16_t kinds[] = {
    S_GPROC32, S_LPROC32, S_GPROC32_ID, S_LPROC32_ID, S_PUB32, S_GDATA32,
    S_LDATA32, S_THUNK32,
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
	      && strcmp (global->second, "global") == 0);
  auto at_end = names.find (0x140002200);
  SELF_CHECK (at_end != names.end ()
	      && strcmp (at_end->second, "at_end") == 0);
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
