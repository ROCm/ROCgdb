/* PDB debugging format support for GDB - Header file.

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

#ifndef GDB_PDB_PDB_INTERNAL_H
#define GDB_PDB_PDB_INTERNAL_H

#include "pdb/pdb.h"
#include "gdbtypes.h"
#include "symtab.h"
#include "buildsym.h"
#include "gdbsupport/filestuff.h"
#include "gdbsupport/array-view.h"
#include "gdbsupport/byte-vector.h"
#include "gdbsupport/function-view.h"

#include <array>
#include <string>
#include <vector>
#include <memory>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

struct objfile;

namespace pdb
{

/* Half-open PC ranges [first, second).  */
using pdb_range_pair_vec = std::vector<std::pair<CORE_ADDR, CORE_ADDR>>;

struct pdb_per_objfile;

/* Open scope while walking a module's symbols.  */
struct pdb_scope_frame
{
  /* End address handed to buildsym pop_context.  */
  CORE_ADDR end;
  /* Start address handed to buildsym push_context for a procedure, inline
     site or block; 0 for a scope that makes no block.  */
  CORE_ADDR start = 0;
  /* Names of this scope's S_LOCAL variables, which legacy S_REGREL32 and
     S_REGISTER records may repeat.  */
  std::unordered_set<std::string_view> local_names;
};

/* Scopes opened and not yet closed while walking a module's symbols,
   innermost last.  */
using pdb_scope_stack = std::vector<pdb_scope_frame>;

/* Return the little-endian 64-bit value at P.  */

inline uint64_t
read_u64 (const void *p)
{
  return bfd_getl64 (p);
}

/* Return the little-endian 32-bit value at P.  */

inline uint32_t
read_u32 (const void *p)
{
  return bfd_getl32 (p);
}

/* Return the little-endian signed 32-bit value at P.  */

inline int32_t
read_i32 (const void *p)
{
  return static_cast<int32_t> (bfd_getl_signed_32 (p));
}

/* Return the little-endian 16-bit value at P.  */

inline uint16_t
read_u16 (const void *p)
{
  return bfd_getl16 (p);
}

/* Return the little-endian signed 16-bit value at P.  */

inline int16_t
read_i16 (const void *p)
{
  return static_cast<int16_t> (bfd_getl_signed_16 (p));
}

/* Return the byte at P.  */

inline uint8_t
read_u8 (const void *p)
{
  return *static_cast<const uint8_t *> (p);
}

/* Return the signed byte at P.  */

inline int8_t
read_i8 (const void *p)
{
  return *static_cast<const int8_t *> (p);
}

/* Round a ULONGEST value up to the next N-byte boundary.  */

inline ULONGEST
align_up (ULONGEST val, int n)
{
  return ::align_up (val, n);
}

/* Round P up to an N-byte boundary, preserving its type.  */

template<typename T>
inline T *
align_up (T *p, int n)
{
  return (T *) ::align_up ((uintptr_t) p, n);
}

/* Return true if N is a power of 2.  N must be non-zero.  */

inline bool
is_power_of_2 (uint32_t n)
{
  return (n & (n - 1)) == 0;
}

/* Cast DATA, the bytes of a NUL-terminated name, to a C string.  */
#define CSTR(data) ((const char *) (data))

/* The value of "set debug pdb-read".  The reader prints debug messages when it
   is non-zero, and at 2 and above it also traces symbol lookups and source path
   conversion.  */
extern unsigned int pdb_read_debug;

/* Print a "pdb" debug statement if pdb_read_debug is non-zero.  */
#define pdb_dbg_printf(fmt, ...)                                       \
  debug_prefixed_printf_cond_func (pdb_read_debug >= 1, "pdb", nullptr, \
				   fmt, ##__VA_ARGS__)

/* Print a "pdb qf" debug statement about the quick functions if
   pdb_read_debug is at least 2.  */
#define pdb_qf_printf(fmt, ...) \
  debug_prefixed_printf_cond (pdb_read_debug >= 2, "pdb qf", fmt, ##__VA_ARGS__)

/* Error: fatal issue that stops the operation.  */
#define pdb_error(fmt, ...) error (_("PDB Error: " fmt), ##__VA_ARGS__)

/* Emit a warning.  */
#define pdb_warning(fmt, ...) warning (_("PDB Warning: " fmt), ##__VA_ARGS__)

/* Emit a complaint.  */
#define pdb_complaint(fmt, ...) \
  complaint (_("PDB Complaint: " fmt), ##__VA_ARGS__)

/* Use a warning for OBJF_MAINLINE and a complaint for other objfiles,
   allowing missing dependency PDB diagnostics to be suppressed.  */
#define pdb_load_diagnostic(objf, fmt, ...)		\
  do							\
    {							\
      const ::objfile *diag_objfile_ = (objf);		\
      if (diag_objfile_ != nullptr			\
	  && (diag_objfile_->flags & OBJF_MAINLINE) != 0)	\
	pdb_warning (fmt, ##__VA_ARGS__);		\
      else						\
	pdb_complaint (fmt, ##__VA_ARGS__);		\
    }							\
  while (0)

/* The MSF SuperBlock is the first block in the PDB file and contains some
   basic information like the block size, number of blocks, and most
   importantly the location of the stream directory, which is used to locate
   all the other streams in the file.  The SuperBlock is 56 bytes long, but
   we only need a few fields from it.  Each stream is split across multiple
   blocks as recorded in this directory.  The directory itself might be split
   into multiple blocks which is described by the block map in the MSF
   SuperBlock.
   https://llvm.org/docs/PDB/MsfFile.html  */
inline constexpr std::string_view PDB_MSF_MAGIC
  ("Microsoft C/C++ MSF 7.00\r\n\x1A" "DS\0\0\0", 32);
inline constexpr auto PDB_MSF_MAGIC_SIZE = PDB_MSF_MAGIC.size ();

inline constexpr auto MSF_HEADER_SIZE = 56;

/* Block size in bytes.  */
inline constexpr auto MSF_BLOCK_SIZE_OFFS = 32;
/* Number of blocks.  */
inline constexpr auto MSF_NUM_BLOCKS_OFFS = 40;
/* Number of directory bytes.  */
inline constexpr auto MSF_NUM_DIRECTORY_BYTES_OFFS = 44;
/* Block number of the directory block map.  */
inline constexpr auto MSF_BLOCK_MAP_ADDR_OFFS = 52;

/* PDB streams.  */
inline constexpr auto PDB_STREAM_PDB = 1;
inline constexpr auto PDB_STREAM_TPI = 2;
inline constexpr auto PDB_STREAM_DBI = 3;
inline constexpr auto PDB_STREAM_IPI = 4;
/* Invalid stream - microsoft-pdb/msf.cpp.  */
inline constexpr auto PDB_NO_STREAM = 0xFFFFFFFF;

/* Size of the per-record header, which holds a uint16_t RecordLen and a
   uint16_t RecordKind.  */
inline constexpr auto CV_REC_HDR_SIZE = 4;

/* Named streams such as /names and /LinkInfo have no fixed stream number.
   The named stream map in the PDB info stream (stream 1) associates their
   names with MSF stream numbers.  The /names stream holds the global
   string table used to resolve file names in C13 line information.
   See: https://llvm.org/docs/PDB/HashTable.html.

   PDB info stream layout:
     0:  Version
     4:  Signature
     8:  Age
     12: GUID
     28: Named stream map:
	StringBuffer:
	- Size (4 bytes)
	- Buffer (variable - null-terminated stream names)
	HashTable:
	- Size (4 bytes)
	- Capacity (4 bytes)
	- present bit vector:
	- PresentWordCount (4 bytes)
	- PresentWords[PresentWordCount]
	- deleted bit vector:
	- DeletedWordCount (4 bytes)
	- DeletedWords[DeletedWordCount]
	- Table: (key=uint32 StringBuffer offset, value=uint32 stream number)
   Each set bit in PresentWords identifies an occupied hash table slot.
   The number of set bits should equal the table size.  To look up a name,
   compare it with the string at each occupied entry's StringBuffer offset.
   The matching entry's value is the stream number.

   PresentWordCount is the number of 32-bit words in the bit vector.
   For a table with 70 slots, bits 0 to 5 of PresentWords[2], if present,
   correspond to slots 64 to 69.

   /names stream layout:
     0: Signature (4): 0xEFFEEFFE
     4: Hash version (4): 1
     8: String data size (4)
     12: String data/table (variable)
     The string data is followed by a hash table.  */

/* Offset of the named stream map.  */
inline constexpr auto INFO_STREAM_HASH_MAP_OFFS = 28;
/* Fixed Info header size.  */
inline constexpr auto INFO_STREAM_MIN_SIZE = 28;
/* StringBuffer size.  */
inline constexpr auto NAMES_MAP_STRBUF_SIZE_OFFS = 0;
/* StringBuffer.  */
inline constexpr auto NAMES_MAP_STRBUF_OFFS = 4;
/* uint32_t size.  */
inline constexpr auto NAMES_MAP_UINT32_SIZE = 4;
/* Hash table size.  */
inline constexpr auto HASH_TABLE_SIZE_OFFS = 0;
/* Hash table capacity.  */
inline constexpr auto HASH_TABLE_CAPACITY_OFFS = 4;
/* PresentWordCount (4 bytes).  */
inline constexpr auto HASH_TABLE_PRESENT_CNT_OFFS = 8;
/* Hash table header size.  */
inline constexpr auto HASH_TABLE_PRESENT_WORD_OFFS = 12;
/* Bits per uint32_t word.  */
inline constexpr auto HASH_TABLE_BIT_WORD_SIZE = 32;
/* Bytes per uint32_t word.  */
inline constexpr auto HASH_TABLE_BYTES_PER_WORD = 4;
/* Hash entry size (key + value).  */
inline constexpr auto HASH_TABLE_ENTRY_SIZE = 8;
/* Hash entry key size.  */
inline constexpr auto HASH_TABLE_KEY_SIZE = 4;
/* Signature (4 bytes).  */
inline constexpr auto NAMES_STREAM_SIGNATURE_OFFS = 0;
/* String data byte count (4 bytes), excluding header and hash table.  */
inline constexpr auto NAMES_STREAM_DATA_SIZE_OFFS = 8;
/* Expected signature.  */
inline constexpr auto NAMES_STREAM_SIGNATURE_VAL = 0xEFFEEFFE;
/* Minimum size (12 bytes).  */
inline constexpr auto NAMES_STREAM_MIN_SIZE = 12;

/* DBI stream contains the debug information (line numbers, symbols, etc.)
   for all the modules (object files) linked into the program.
   See: https://llvm.org/docs/PDB/DbiStream.html
   The stream layout:
      - DBI stream header (fixed 64 bytes)
      - Module Info Headers: array of variable-length headers, one per module.
	The length of each header is 64 bytes plus the variable
	size for the names of the module and object file, padded to
	a 4-byte boundary.
      - Contribution section: maps PE sections to modules.
      - Section Map: not used here.
      - File Info substream: defines the mapping from module to the source
	files that contribute to that module.
      - Type Server Map Substream: not used here.
      - EC Substream: not used here.
      - Optional Debug Header Stream.
      - Module streams.  Each module stream contains the debug information
	for the corresponding module, in three parts:
	- Symbol records.
	- C11 line info records.  Ignored (old line info format).
	- C13 line info records.
   See: https://llvm.org/docs/PDB/DbiStream.html  */

/* DBI stream header layout (NewDBIHdr in microsoft-pdb)
   We only need a few fields from the header, and use it for checks only.
   The header also holds the Version Header (4 bytes) at 4, the Build
   Num. (2 bytes) at 14 and the Dll Ver. (2 bytes) at 18.  */
/* Version Signature (4 bytes).  */
inline constexpr auto DBI_HDR_SIGNATURE_OFFS = 0;
/* Age (4 bytes).  */
inline constexpr auto DBI_HDR_AGE_OFFS = 8;
/* Global Symbol Stream Index (2 bytes).  */
inline constexpr auto DBI_HDR_GSI_STREAM_OFFS = 12;
/* Public Symbol Stream Index (2 bytes).  */
inline constexpr auto DBI_HDR_PSGSI_STREAM_OFFS = 16;
/* Symbol Record Stream (2 bytes).  */
inline constexpr auto DBI_HDR_SYM_RECORD_STREAM_OFFS = 20;
/* Module Info Size (4 bytes).  */
inline constexpr auto DBI_HDR_MODULE_SIZE_OFFS = 24;
/* Section Contrib Size (4 bytes).  */
inline constexpr auto DBI_HDR_SECT_CONTRIB_OFFS = 28;
/* Section Map Size (4 bytes).  */
inline constexpr auto DBI_HDR_SECT_MAP_OFFS = 32;
/* File Info Size (4 bytes).  */
inline constexpr auto DBI_HDR_SOURCE_INFO_OFFS = 36;

/* Total header size.  */
inline constexpr auto DBI_HDR_SIZE = 64;

/* Expected signature value.  */
inline constexpr auto DBI_HDR_SIGNATURE_VAL = 0xFFFFFFFF;
/* Substreams start here.  */
inline constexpr auto DBI_HDR_MODULE_INFO_OFFS = DBI_HDR_SIZE;

/* The File Info substream lists the source files of each module.  It follows
   the Section Map substream, and DBI_HDR_SOURCE_INFO_OFFS holds its size.  A
   4-byte header holds the number of modules and of source files, and these
   arrays follow it:
      Module index array: num modules x 2 bytes
      File count array: num modules x 2 bytes
      File name offset array: one 4-byte offset per file, summed over all
	modules
      Names buffer: the file names the offsets point into
   Each module has its slice of the file name offset array.  Where each
   slice starts is not stored anywhere, so the reader sums the file counts of
   the modules before a module to find where its slice starts.  */

/* Offset of NumModules (uint16_t) in the header.  */
inline constexpr auto FILE_INFO_HDR_NUM_MODULES_OFFS = 0;
/* Header size: NumModules and NumSourceFiles.  */
inline constexpr auto FILE_INFO_HDR_SIZE = 4;
/* The module index array starts right after the header.  */
inline constexpr auto FILE_INFO_MOD_INDICES_OFFS = FILE_INFO_HDR_SIZE;
/* Size of one module index or file count.  */
inline constexpr auto FILE_INFO_ELEMENT_SIZE = 2;

/* Section Contribution offsets within a Module Info header.  */

/* Section identifier (2 bytes).  */
inline constexpr auto MODI_SC_ISECT_OFFS = 4;
/* Offset in the section (4 bytes).  */
inline constexpr auto MODI_SC_OFFSET_OFFS = 8;
/* Size of the contribution (4 bytes).  */
inline constexpr auto MODI_SC_SIZE_OFFS = 12;

/* The Section Contribution substream follows Module Info.  It holds a version
   word and then one entry per contribution.  A V2 entry appends a 4-byte COFF
   section index to the Ver60 layout.  */
inline constexpr uint32_t DBI_SC_VER_60 = 0xeffe0000 + 19970605;
inline constexpr uint32_t DBI_SC_VER_2 = 0xeffe0000 + 20140516;
inline constexpr auto DBI_SC_ENTRY_SIZE = 28;
inline constexpr auto DBI_SC2_ENTRY_SIZE = 32;
/* Section index (2 bytes).  */
inline constexpr auto DBI_SC_ISECT_OFFS = 0;
/* Offset in the section (4 bytes).  */
inline constexpr auto DBI_SC_OFFSET_OFFS = 4;
/* Size of the contribution (4 bytes).  */
inline constexpr auto DBI_SC_SIZE_OFFS = 8;
/* Characteristics of the section the contribution is in (4 bytes).  */
inline constexpr auto DBI_SC_CHARACTERISTICS_OFFS = 12;
/* Module index, 0-based (2 bytes).  */
inline constexpr auto DBI_SC_IMOD_OFFS = 16;

/* Flags of a section's Characteristics, the word in each PE/COFF section
   header that says what the section holds and how it may be accessed
   (IMAGE_SCN_* in the PE/COFF specification).  A section contribution
   repeats the flags of its section.  A contribution of code, which the
   PC-to-module map of the lazy index is built from, has one of these: the
   section holds code (IMAGE_SCN_CNT_CODE) or may be executed
   (IMAGE_SCN_MEM_EXECUTE).  */
inline constexpr uint32_t PDB_SCN_CODE = 0x00000020;
inline constexpr uint32_t PDB_SCN_EXECUTE = 0x20000000;

/* Module Info Header (ModInfo in microsoft-pdb) specifies the sizes
   of various debug data blocks in the corresponding module stream.
   Total size is 64 bytes plus the variable-length names.  It also holds
   the Flags (2 bytes) at 32 and the Num. of Source files (2 bytes) at
   48.  */

/* ModuleSymStream (2 bytes).  */
inline constexpr auto MODI_STREAM_NUM_OFFS = 34;
/* Symbol stream size (4 bytes).  */
inline constexpr auto MODI_SYM_BYTES_OFFS = 36;
/* C11 Bytes Size (4 bytes).  */
inline constexpr auto MODI_C11_BYTES_OFFS = 40;
/* C13 Bytes Size (4 bytes).  */
inline constexpr auto MODI_C13_BYTES_OFFS = 44;
/* Size of the fixed part of the header.  */
inline constexpr auto MODI_FIXED_SIZE = 64;

/* A module stream starts with a 4-byte CV signature, and the symbol records
   follow it.  */
/* Offset past CV signature to symbols.  */
inline constexpr auto PDB_MODULE_SYMBOLS_OFFS = 4;

/* The C13 line data maps a module's code addresses to source files and lines.
   It follows the C11 area of a module stream, and a leading 4-byte
   CV_SIGNATURE_C13 is accepted before it.  The sizes below are in bytes.

   The data is a sequence of subsections, each 4-byte aligned:
      4: type  (DEBUG_S_LINES, DEBUG_S_FILECHKSMS, ...)
      4: size
      var: data (size bytes, then padding to a 4-byte boundary)

   DEBUG_S_FILECHKSMS is the module's file table, which holds one
   CV_FileChecksum per source file.  Line data names a file by the byte offset
   of its entry there (a file id), and the entry gives the name's offset in the
   /names string table.

   DEBUG_S_LINES is the line table of one contiguous code range, which with
   clang-cl is one function's code.  A line entry (CV_Line) maps a code address
   in the range to a source line.  The range's entries are stored in consecutive
   groups by source file, each headed by a CV_FileBlock naming the file, because
   a line entry holds no file.  A file gets a new group each time the code
   returns to it.

      CV_LineSection (12 bytes): the code range
	 4: offs    : start of the range within the PE section
	 2: seci    : PE section number (1-based, e.g. .text)
	 2: flags   : bit 0: CV_LINES_HAVE_COLUMNS
	 4: code_sz : size of the range

      then one or more groups, each:
      CV_FileBlock (12 bytes)
	 4: file_id    : the file's byte offset in DEBUG_S_FILECHKSMS
	 4: num_lines  : number of CV_Line entries in the group
	 4: block_size : size of the group: header, lines and columns
      CV_Line[num_lines] (8 bytes each)
	 4: offs       : code offset from CV_LineSection.offs
	 4: line_start : bits 0-23: start line; bits 24-30: end-line delta;
			 bit 31: statement (1) or expression (0)
      With CV_LINES_HAVE_COLUMNS, CV_Column[num_lines] follows:
	 2: start column
	 2: end column  */

/* The CV_LineSection flags bit that is set when each file block's lines are
   followed by CV_Column records.  */
inline constexpr uint16_t CV_LINES_HAVE_COLUMNS = 0x0001;

/* The size of a C13 subsection's header, which holds the subsection's type and
   size in 4 bytes each.  */
inline constexpr auto C13_SUBSECT_HEADER_SIZE = 8;

/* CV Signatures.  */
inline constexpr auto CV_SIGNATURE_SIZE = 4;
inline constexpr uint32_t CV_SIGNATURE_C13 = 4;

/* Supported C13 subsection types.  */
inline constexpr auto DEBUG_S_LINES = 0xF2;
inline constexpr auto DEBUG_S_FILECHKSMS = 0xF4;

/* RSDS data from the PE CodeView record.  */
struct pdb_rsds_info
{
  std::array<gdb_byte, 16> guid = {};
  uint32_t age = 0;
  std::string pdb_path;
};

/* Read the RSDS record from the PE Debug Directory.
   Returns nullopt if ABFD is not a PE file, has no CODEVIEW/RSDS entry, or
   the entry exists but uses an unsupported format.  */
extern std::optional<pdb_rsds_info> pdb_read_rsds_info (bfd *abfd);

/* A pdb_pe_image holds what pdb_parse_rsds reads of a PE image.  This is
   the image base, the RVA and size of the debug data directory, the size
   of the file (0 when unknown), and the address and size of each
   section.  READ reads LEN bytes at OFFSET of section I into BUF and
   returns whether it could.  READ_FILE does the same at OFFSET of the
   file.  */

struct pdb_pe_image
{
  uint64_t image_base = 0;
  uint32_t debug_dir_rva = 0;
  uint32_t debug_dir_size = 0;
  uint64_t file_size = 0;

  struct section
  {
    uint64_t vma;
    uint64_t size;
  };
  std::vector<section> sections;

  gdb::function_view<bool (size_t i, gdb_byte *buf, uint64_t offset,
			   uint64_t len)> read;

  gdb::function_view<bool (uint64_t offset, gdb_byte *buf,
			   uint64_t len)> read_file;
};

/* Return the RSDS record of the debug directory of IMAGE, as
   pdb_read_rsds_info returns it.  */
extern std::optional<pdb_rsds_info> pdb_parse_rsds (const pdb_pe_image &image);

/* Return the number of bytes SECT spans in memory.  BFD gives an
   initialized PE section its raw size, which is less than its virtual
   size when the section ends in uninitialized data.  .data ends so when
   lld merges .bss into it, and the objects in that tail still belong to
   the section.  */
extern bfd_size_type pdb_section_extent (bfd *abfd, asection *sect);

/* Return the 16-byte CodeView GUID at GUID formatted as a canonical
   XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX string.  */
extern std::string pdb_format_guid (const gdb_byte *guid);

/* Whether a usable file exists at a path.  */
using pdb_file_present_ftype = gdb::function_view<bool (const std::string &)>;

/* Find the PDB file of the executable at EXE_PATH whose RSDS record is
   RSDS.  Locations are tried in
   the following order:
    1. <EXE dir>/<PDB basename from RSDS>.
    2. <EXE path with extension replaced by .pdb>.
    3. For each entry of 'set debug-file-directory': <entry>/<PDB name>,
       the PDB name being the RSDS basename, else the EXE's name with
       .pdb.
    4. The full RSDS path, unless it is a network or device path or is not
       absolute on this host.
    5. Each directory <dir> of _NT_ALT_SYMBOL_PATH, then _NT_SYMBOL_PATH:
       <dir>/<EXE extension>/<PDB name>, then <dir>/<PDB name>.  See
       https://learn.microsoft.com/en-us/windows/win32/debug/symbol-paths
       and microsoft-pdb PDB/dbi/locator.cpp.
    6. The same for the registry's SymbolSearchPath, under
       HKEY_CURRENT_USER then HKEY_LOCAL_MACHINE, on a Windows host.
   Symbol server entries (SRV*, SYMSRV*, CACHE*) in 5 and 6 are skipped.
   TODO: Download the PDB they name.
   The first file that MATCHES accepts is returned.  When MATCHES accepts
   none, the first file found is, and loading reports its GUID or age; see
   pdb_validate_guid.  EXE_PATH is the executable's path.  MAINLINE says
   whether to report, with "set verbose on", that no PDB was found.  */
extern std::string pdb_find_pdb_file (const char *exe_path,
				      const pdb_rsds_info &rsds, bool mainline,
				      pdb_file_present_ftype matches);

/* Find the PDB that the RSDS record RSDS names for the executable at
   EXE_PATH.  EXE_PATH must not be a null pointer.  PRESENT is called with
   each candidate path and returns true if a file exists there.  Return
   the path of the PDB, or an empty string if there is none.  */
extern std::string pdb_find_pdb_file (const char *exe_path,
				      const pdb_rsds_info &rsds,
				      pdb_file_present_ftype present);

/* Convert a Unix/MSYS2-style PATH to a native path, with every '\' turned
   into '/'.  A path that is not Unix-style is otherwise unchanged.  */
std::string pdb_convert_path (const char *path);

/* The checksum kinds a DEBUG_S_FILECHKSMS entry records for its file.  */
inline constexpr uint8_t CHKSUM_TYPE_NONE = 0;
inline constexpr uint8_t CHKSUM_TYPE_MD5 = 1;
inline constexpr uint8_t CHKSUM_TYPE_SHA1 = 2;
inline constexpr uint8_t CHKSUM_TYPE_SHA_256 = 3;

/* Per-file info from DEBUG_S_FILECHKSMS.  */
struct pdb_file_info
{
  /* Filename borrowed from names_data; null if unresolved.  */
  const char *filename;
  /* Checksum kind, a CHKSUM_TYPE_* value.  */
  uint8_t checksum_type;
  /* Valid checksum length in bytes.  */
  uint8_t checksum_size;
  /* Checksum borrowed from the module's obstack-backed file_checksums.  */
  const gdb_byte *checksum;
};

/* A module's stream number when the module has no stream.  */
inline constexpr uint16_t MODI_NO_STREAM = 0xFFFF;

/* PDB Module information.  */
struct pdb_module_info
{
  /* The module name.  It points into pdb_per_objfile::dbi_data.  */
  const char *module_name = nullptr;

  /* The object file name.  It points into pdb_per_objfile::dbi_data.  */
  const char *obj_file_name = nullptr;

  /* Module debug stream index; 0xFFFF means no stream.  */
  uint16_t stream_number = MODI_NO_STREAM;
  /* The size in bytes of the symbol area.  It includes the leading
     CodeView signature.  */
  uint32_t sym_byte_size = 0;
  /* Size of C11 records in the module stream.  */
  uint32_t c11_byte_size = 0;
  /* Size of C13 records in the module stream.  */
  uint32_t c13_byte_size = 0;

  /* The section contribution in the module's Module Info record.  It tells
     whether the module has code, and is the compunit's range only for a
     module without functions; otherwise its functions give that range.
     1-based section index; 0 means none.  */
  uint16_t sc_section = 0;
  /* Offset within section.  */
  uint32_t sc_offset = 0;
  /* Size of contribution in bytes.  */
  uint32_t sc_size = 0;

  /* The module's DEBUG_S_FILECHKSMS subsection.  A line block or an inline
     site names its source file by the byte offset of the file's entry
     here, and the entry holds the file name's offset in /names.  */
  const gdb_byte *file_checksums = nullptr;
  uint32_t file_checksums_size = 0;

  /* Set when pdb_build_module starts on this module, so a lookup made
     during the build does not build it again.  It stays set when the
     module yields no compunit; CU is the result, or null.  */
  bool expanded = false;
  compunit_symtab *cu = nullptr;

  /* Source language of this module, cached on first use.  */
  enum language language = language_unknown;

  /* Primary source file named by the module's S_BUILDINFO, on the objfile
     obstack, or null; read on first use.  */
  const char *source_file = nullptr;
  /* The build's current directory from the same record, or null.  */
  const char *comp_dir = nullptr;
  bool source_file_read = false;
  /* The names of this module's NUM_FILES files in the Names Buffer (in
     pdb_per_objfile), read on first use (pdb_read_module_files) from the
     module's slice of the file name offset array, FILE_NAME_OFFSETS
     below.  */
  uint16_t num_files = 0;
  const char **files = nullptr;

  /* The offsets into the Names Buffer of each file in this module.  They are
     filled in when the PDB is initialized, because the location of each
     module's offset slice depends on the sizes of the slices before it.  */
  const gdb_byte *file_name_offsets = nullptr;

  /* C13 file list for maintenance info pdb-files-c13.  The entry array
     uses the objfile obstack and borrows names/checksums via pdb_file_info.
     Its count is not limited to a 16-bit field.  */
  bool files_c13_read = false;
  pdb_file_info *files_c13 = nullptr;
  uint32_t num_files_c13 = 0;
};

/* Indexed raw TPI/IPI record.  Payload bytes borrow the PDB mapping or an
   objfile-obstack copy when the payload spans MSF blocks.  */
struct pdb_tpi_type
{
  /* CodeView record type (LF_*).  */
  uint16_t leaf;
  /* Payload after RecordKind, excluding both header words.  */
  const gdb_byte *data;
  /* Size of data: RecordLen less the 2 bytes of RecordKind.  */
  uint32_t data_len;
};

/* TPI/IPI record index.  IPI uses the array and index bounds only; the
   GDB type cache belongs to TPI.  */
struct pdb_tpi_context
{
  /* The raw TPI records, one per type index, read when the PDB is loaded.
     A type index finds its record here; the GDB type is built from the
     record later, the first time it is needed.  */
  pdb_tpi_type *types = nullptr;
  /* Type index of the first record; smaller indices are built-in types.  */
  uint32_t type_idx_begin = 0;
  /* One past the last type index.  */
  uint32_t type_idx_end = 0;

  /* Cache of the GDB types built so far, by type index; null until a type
     is built.  Built-in types are cached here too.  */
  type **type_cache = nullptr;

  /* Type used for unsupported types.  */
  type *undefined_type = nullptr;

  /* Type of a procedure whose type index names no procedure type; see
     pdb_tpi_resolve_function_type.  */
  type *untyped_function_type = nullptr;

  /* The parameter list pdb_function_name printed for each function type,
     so that it is printed once however many procedures have the type.
     The entry is null when the list was too long to print.  */
  std::unordered_map<const type *, const char *> printed_param_lists;

  /* The copy of each function type that marks a function that does not
     return (CV_PFLAG_NEVER), shared by the functions of the type.  */
  std::unordered_map<type *, type *> no_return_types;

  /* Type indices whose types are being built right now.  Reaching one of
     them again means the types refer to each other in a cycle; the reader
     then reports it and uses a placeholder type instead of recursing
     forever.  */
  std::vector<uint32_t> types_in_progress;
};

/* MSF stream.  */
struct msf_stream
{
  /* Size in bytes of the stream.  */
  uint32_t size;

  /* List of blocks that, when concatenated, form the stream.  */
  std::vector<uint32_t> block_nums;
};

/* A pdb_file_mapping is a read-only memory mapping of the whole PDB
   file.  The file stays mapped for the objfile's lifetime.  */

struct pdb_file_mapping
{
  pdb_file_mapping () = default;
  ~pdb_file_mapping ();
  pdb_file_mapping (const pdb_file_mapping &) = delete;
  pdb_file_mapping &operator= (const pdb_file_mapping &) = delete;

  bool ok () const { return base != nullptr; }

  /* Mapping base, or null when unmapped.  */
  const gdb_byte *base = nullptr;
  /* Mapped length in bytes (the PDB file size).  */
  uint64_t size = 0;
};

/* The names of the S_PUB32 public symbols at one address, indexed so that
   finding a record's public costs the same however many share the
   address.  Names point into the symbol record stream.  */

struct pdb_publics_at
{
  /* Add the public NAME.  */
  void add (const char *name);

  /* Every public at the address.  */
  std::unordered_set<std::string_view> names;

  /* The decorated publics ("?..."), each under the unqualified name its
     decoration starts with ("?name@").  The first one added wins.  */
  std::unordered_map<std::string_view, const char *> decorated_by_name;

  /* The last decorated public added, and the number of them.  */
  const char *decorated = nullptr;
  size_t num_decorated = 0;
};

/* PDB per-objfile data.  */

struct pdb_per_objfile
{
  explicit pdb_per_objfile (::objfile *objfile)
    : objfile (objfile)
  {
  }

  /* Associated objfile, not owned by this context.  */
  ::objfile *objfile;

  /* Path of the loaded PDB file on disk.  */
  std::string pdb_file_path;

  /* MSF SuperBlock.  */
  uint32_t block_size = 0;
  /* log2 (block_size).  */
  uint32_t block_shift = 0;
  uint32_t num_blocks = 0;
  uint32_t num_dir_bytes = 0;
  uint32_t block_map_addr = 0;

  /* Stream directory.  */
  std::vector<msf_stream> streams;

  /* Owned, cached stream buffers.  These are read once at PDB load
     time and never reassigned or resized afterwards, so interior
     pointers (string_table, file_info_names_buffer, per-module
     file_name_offsets, GSI/PSI record pointers) stay valid for the
     objfile's lifetime.  */
  /* PDB_STREAM_PDB.  */
  gdb::byte_vector info_data;
  /* /names stream.  */
  gdb::byte_vector names_data;
  /* PDB_STREAM_DBI.  */
  gdb::byte_vector dbi_data;
  /* Symbol record stream.  It lives as long as the objfile, as the GSI
     records and the pdb-sym-records dump point into it.  */
  gdb::byte_vector sym_record_data;
  /* PDB file mapping.  */
  pdb_file_mapping file_mapping;

  /* The S_PUB32 public symbols at each unrelocated address; identical
     code folding (/OPT:ICF) gives several functions one address.  A
     procedure or data record gives only a symbol's natural name; its
     linkage name is that of a public at its address.  Keys are unrelocated
     because the map is filled when the PDB is loaded, before the image is
     relocated.  */
  std::unordered_map<CORE_ADDR, pdb_publics_at> pub_mangled_names;

  /* Public aliases of global and file-static variables, indexed by
     unrelocated address.  CodeView has no explicit alias record.
     If an undecorated S_PUB32 name differs from the variable's name
     at the same address, we treat it as an alias.  Each alias gets
     the variable's type.

     The names point into sym_record_data.  */
  std::unordered_multimap<CORE_ADDR, const char *> data_alias_names;

  /* The module that defines each global variable.

     A compiler writes the record of a global variable (S_GDATA32, or
     S_GTHREAD32 for a thread-local one) into the symbols of the object
     file that defines it.  The linker moves these records out of the
     module streams into the one global symbol stream, so a record no
     longer says which module it came from.  Its address still does: the
     DBI stream lists, for every module, the pieces of the image its object
     file contributed (contribs).  The module that contributed the bytes at
     a variable's address defined the variable, and its compunit gets the
     variable's symbol, so the variable is listed under its source file.
     The public aliases of a file-static object, other names for it that
     only its copy in the global symbol stream connects to it, go to its
     module the same way; the object's own symbol comes from the module
     stream.

     Before any symbol is built, one pass over the global symbol stream
     finds the module of every such record (pdb_index_global_owners).
     Expanding a module then builds the symbols of its records
     (pdb_build_module_globals).  A record no module owns is built into
     <pdb-globals>: a constant or a typedef, which has no address, and
     common data, which the linker allocates itself (pdb_data_owner).

     GLOBAL_OWNERS maps a record's offset in sym_record_data to its
     module, and MODULE_GLOBALS a module to the offsets of its records.  */
  std::unordered_map<uint32_t, uint16_t> global_owners;
  std::unordered_map<uint16_t, std::vector<uint32_t>> module_globals;

  /* Module info.  */
  std::vector<pdb_module_info> modules;

  /* A section contribution is the SIZE bytes at OFFSET in SECTION of the image
     that the object file of module MODULE_INDEX contributed.  The DBI Section
     Contribution substream lists them.  */
  struct pdb_section_contrib
  {
    uint16_t section;
    uint16_t module_index;
    uint32_t offset;
    uint32_t size;
  };

  /* Every code contribution, sorted by section and offset.  The list is
     empty when the substream is absent or unreadable.  */
  std::vector<pdb_section_contrib> code_contribs;

  /* Every contribution, of any section, sorted by section and offset.  */
  std::vector<pdb_section_contrib> contribs;

  /* The VMA of each section from the PE/COFF BFD, indexed by the
     CodeView section number minus 1.  */
  std::vector<CORE_ADDR> section_addresses;
  /* Size of each section in section_addresses, the larger of its raw
     and virtual sizes.  */
  std::vector<bfd_size_type> section_sizes;

  /* The symbol parser that is walking a symbol stream, or null.  The
     function that creates the parser sets this for the parser's lifetime,
     so that helpers such as cv_reg_to_gdb_regnum can reach the parser's
     frame registers without them being passed through every signature.  */
  class pdb_sym_parser *cur_parser = nullptr;

  /* The File Info substream's Names Buffer.  It is per PDB, not per
     module, so it is read with the PDB, and points into the DBI stream,
     which stays alive.  */
  const gdb_byte *file_info_names_buffer = nullptr;
  uint32_t file_info_names_buffer_size = 0;

  /* Age from the DBI header; 0 in old PDBs.  */
  uint32_t dbi_age = 0;
  /* Symbol record stream number from DBI header.  */
  uint16_t sym_record_stream = 0;
  /* Global Symbol Information stream index.  */
  uint16_t gsi_stream = 0;
  /* Public Symbol Information stream index.  */
  uint16_t psgsi_stream = 0;

  /* The string table of the /names stream.  It holds null-terminated strings
     that records refer to by byte offset, such as the source file name of a
     CV_FileChecksum entry.  It points into names_data.  */
  const gdb_byte *string_table = nullptr;
  uint32_t string_table_size = 0;

  /* Parsed TPI stream; empty when the PDB has none or it is malformed.  */
  pdb_tpi_context tpi;

  /* Parsed IPI (id) stream, whose records symbol records name by index;
     ipi.types is null when the stream is absent.  */
  pdb_tpi_context ipi;

  /* Copy a stream by index out of the file mapping.  Returns an owned
     buffer.  To cache a stream for the lifetime of the objfile, move the
     result into one of the dedicated owning fields above (info_data,
     names_data, dbi_data, sym_record_data).  Returns an empty vector if
     the stream doesn't exist.  */
  gdb::byte_vector read_stream (uint32_t stream_idx) const;

  /* Map a (section, offset) pair to a relocated PC.  Return 0 on failure, which
     is an invalid section index, missing section addresses, or an OFFSET that a
     32-bit section offset cannot hold, as a sum of record fields can be.  */
  CORE_ADDR map_section_offset_to_pc (uint16_t section,
				      uint64_t offset) const;

  /* Map a (section, offset) pair to its address as linked, before
     relocation.  Return 0, after a complaint, for an invalid section.  */
  CORE_ADDR map_section_offset_unrelocated (uint16_t section, uint32_t offset);

  /* Load offset of 1-based SECTION, added to its linked addresses; 0 for an
     invalid section.  */
  CORE_ADDR section_reloc (uint16_t section) const;

  /* True if SECTION is valid (maps to a known section address).
     Section 0 is reserved.  */
  bool section_valid (uint16_t section) const
  {
    return section != 0 && section <= section_addresses.size ();
  }

  /* True if SECTION is valid and holds the SIZE bytes at OFFSET.  */
  bool range_in_section (uint16_t section, uint32_t offset,
			 uint32_t size) const
  {
    if (!section_valid (section))
      return false;
    bfd_size_type section_size = section_sizes[section - 1];
    return offset <= section_size && size <= section_size - offset;
  }

  /* Return the name of the BFD section that the CodeView section number
     SECT_NUM names.  Return "(none)" for 0 and "(unknown)" for a number
     that names no section.  */
  const char *get_section_name (uint16_t sect_num) const;
};

/* The 12-byte header of a DEBUG_S_LINES subsection.  It gives the code range
   that the subsection's line entries cover.  See microsoft-pdb cvinfo.h.  */
struct CV_LineSection
{
  static constexpr uint32_t SIZE = 12;

  explicit CV_LineSection (const gdb_byte *p)
    : offs (read_u32 (p + 0)),
      seci (read_u16 (p + 4)),
      flags (read_u16 (p + 6)),
      code_sz (read_u32 (p + 8))
  {
  }

  uint32_t offs;
  uint16_t seci;
  uint16_t flags;
  uint32_t code_sz;
};

/* The 12-byte header of a group of consecutive line entries in a DEBUG_S_LINES
   range whose code comes from one source file.  It names that file, and the
   entries follow it.  See microsoft-pdb cvinfo.h.  */
struct CV_FileBlock
{
  static constexpr uint32_t SIZE = 12;

  explicit CV_FileBlock (const gdb_byte *p)
    : file_id (read_u32 (p + 0)),
      num_lines (read_u32 (p + 4)),
      block_size (read_u32 (p + 8))
  {
  }

  uint32_t file_id;
  uint32_t num_lines;
  uint32_t block_size;
};

/* An entry of the module's file table, DEBUG_S_FILECHKSMS.  It gives the source
   file's name, as an offset in /names, and the file's checksum.  The 6-byte
   header (offFileName, cbChecksum, ChecksumKind) is followed by cbChecksum
   checksum bytes, and the entry is padded to 4 bytes.  CHECKSUM points at the
   bytes, or is nullptr if there are none.  See microsoft-pdb cvinfo.h.  */
struct CV_FileChecksum
{
  static constexpr uint32_t HDR_SIZE = 6;

  explicit CV_FileChecksum (const gdb_byte *p)
    : file_name_offs (read_u32 (p + 0)),
      checksum_size (read_u8 (p + 4)),
      checksum_type (read_u8 (p + 5)),
      checksum (checksum_size != 0 ? p + HDR_SIZE : nullptr)
  {
  }

  uint32_t file_name_offs;
  uint8_t checksum_size;
  uint8_t checksum_type;
  const gdb_byte *checksum;
};

/* A line entry maps a code address, given as an offset from the start of its
   DEBUG_S_LINES range, to a source line.  The code from that address up to the
   next entry's address comes from that line.  The entry is 8 bytes long.  Its
   second word packs linenumStart (bits 0-23), deltaLineEnd (bits 24-30) and
   fStatement (bit 31), and the constructor keeps linenumStart.  See
   microsoft-pdb cvinfo.h.  */
struct CV_Line
{
  static constexpr uint32_t SIZE = 8;

  explicit CV_Line (const gdb_byte *p)
    : offs (read_u32 (p + 0)),
      line_start (read_u32 (p + 4) & 0x00FFFFFF)
  {
  }

  uint32_t offs;
  uint32_t line_start;
};

/* Callback type for pdb_walk_c13_line_blocks.  Invoked once per
   DEBUG_S_LINES file block with the resolved filename, the line section
   header and a pointer to NUM_LINES consecutive on-disk CV_Line records
   that the callback can wrap as needed.  */
using pdb_line_block_fn
  = gdb::function_view<void (const char *filename, CV_LineSection line_sect,
			     const gdb_byte *lines, uint32_t num_lines)>;

/* Return the module that contributed the code at relocated PC, or nullptr.  The
   lookup uses PDB's code section contributions, because a module compiled with
   a section per function (/Gy) has a contribution per function, while its
   header, and so its compunit's range, names only the first.  */
extern pdb_module_info *pdb_module_at_pc (pdb_per_objfile *pdb,
					  CORE_ADDR pc);

/* Return the pdb_per_objfile associated with OBJFILE, or nullptr if
   no PDB data has been loaded for this objfile.  */
extern pdb_per_objfile *get_pdb_per_objfile (objfile *objfile);

/* Expand MODULE into its own compunit_symtab and return it.  Return the
   cached compunit on later calls.  Return nullptr when the module has no
   useful debug data, and after a warning that its data is malformed.  */
extern compunit_symtab *pdb_build_module (pdb_per_objfile *pdb,
					  pdb_module_info *mod);

/* Flags for pdb_parse_symbols.  */
enum pdb_sym_flag : unsigned
{
  /* Print the records instead of creating GDB symbols.  */
  PDB_DUMP_SYM = 1 << 0,
};
DEF_ENUM_FLAGS_TYPE (enum pdb_sym_flag, pdb_sym_flags);

/* Source files for a module's procedure symbols, and the module's line
   table.

   A procedure record (S_GPROC32, S_LPROC32) gives a function's name,
   type, address and size, but not the source file it is defined in;
   only the line table shows that, by the file of the line entry at the
   function's entry PC.  AT_PC maps the PC of every line entry in the
   module to its file's subfile, and each procedure symbol is queued in
   TO_APPLY with the name of the subfile at its entry PC.  A subfile gets
   its symtab only when the compunit is built, so each queued symbol is
   given that symtab afterwards (otherwise GDB's buildsym puts the symbol
   in the module's main source file).

   ROWS are the line table entries of the whole module: one per CV_Line
   that maps to a PC, plus those the reader adds at prologue ends and at
   the end of each code range.  They are sorted by PC and recorded in the
   compunit once all line blocks are read.  */

struct pdb_symbol_lines
{
  struct pending
  {
    struct symbol *sym;
    /* The name of the subfile, which buildsym frees when it merges the
       subfile into the main source file at the end of the compunit.  */
    std::string file;
  };

  /* Row PC -> the file of the first row there.  */
  std::unordered_map<CORE_ADDR, struct ::subfile *> at_pc;

  /* Symbols awaiting their symtab, applied after the compunit is built.  */
  std::vector<pending> to_apply;

  /* Every row of the module, across all files.  The rows are collected first
     and emitted in address order, so that a file's run can be closed where the
     next file's code starts.  */
  struct row
  {
    CORE_ADDR pc;
    /* A line of 0 ends the line before, and no source line applies from PC
       on.  */
    int line;
    struct ::subfile *subfile;
    linetable_entry_flags flags;
    /* The row at a procedure's entry point.  */
    bool entry = false;
  };
  std::vector<row> rows;
};

/* Parse CodeView symbol records from a module stream into GDB symbols.
   MODULE_STREAM is the raw module stream data (caller owns it).
   When FLAGS has PDB_DUMP_SYM, the records are printed instead, and CU
   and FUNC_RANGES may be null.
   If FUNC_RANGES is non-null, each function's [start, end) is appended
   so the caller can register discontiguous block ranges.  LANG is the
   module's language, and SYM_LINES, when not null, the module's line rows,
   which give each function its source file.  */
extern void pdb_parse_symbols (pdb_per_objfile *pdb, pdb_module_info *mod_info,
			       gdb_byte *module_stream, buildsym_compunit *cu,
			       pdb_sym_flags flags,
			       pdb_range_pair_vec *func_ranges,
			       enum language lang,
			       pdb_symbol_lines *sym_lines = nullptr);

/* A procedure's prologue end.  CodeView line rows have no prologue_end
   flag, so the reader adds a row with that flag at this address when it
   builds the line table.

   The address comes from one of two places:

   - The DbgStart field of the procedure's S_GPROC32 or S_LPROC32: the
     prologue end as an offset from the procedure's first instruction.
     Microsoft cl sets it; clang-cl leaves it 0, which means "not given".

   - Otherwise the parameters' location records.  An S_LOCAL with the
     parameter flag can be followed by S_DEFRANGE_* records.  A ranged
     location specifies a start (section and offset) and a length in bytes.
     A full-scope location has no explicit start and does not constrain
     the prologue end.
     In unoptimized clang-cl code the first range of every parameter
     starts at the instruction after the prologue's last store, so all
     first ranges start at the same address, the prologue end.  In
     optimized code the parameters usually stay in the registers they are
     passed in: every first range starts at the procedure's first
     instruction, which is then the prologue end, and nothing is skipped.
     Parameters without a usable range, including optimized-out parameters
     with no location records, do not contribute a start address.
     When the first ranges
     start at different addresses, as when optimized code overwrites a
     parameter before reading it, or when no parameter has a range, the
     prologue end is unknown.  A procedure without parameters whose
     S_FRAMEPROC reports no frame ends its prologue at its first
     instruction.

   PC is the relocated address of the prologue end.  INFERRED is false
   for an explicit DbgStart and true for an inferred address.  */
struct pdb_prologue_end
{
  CORE_ADDR pc;
  bool inferred;
};

/* Find the prologue end of every procedure in the module's symbol stream
   MODULE_STREAM and store it in OUT.  The key is the procedure's entry,
   the relocated address of its first instruction; the value is its
   pdb_prologue_end.  A procedure whose prologue end is unknown, or whose
   DbgStart lies outside its code, gets no element.  The line table is
   built from OUT before the symbols are read, so this scans the
   procedure records separately.  */
extern void pdb_collect_prologue_ends
  (pdb_per_objfile *pdb, pdb_module_info *mod_info, gdb_byte *module_stream,
   std::unordered_map<CORE_ADDR, pdb_prologue_end> *out);

/* Return a module's language from its first S_COMPILE2/S_COMPILE3 record, and
   cache it in the module.  Return C++ when there is no such record or its
   language code is not one GDB tells apart.  */

extern enum language pdb_module_language (pdb_per_objfile *pdb,
					  pdb_module_info *mod_info);

/* The offsets of the compiler version string in the data of S_COMPILE2
   and S_COMPILE3 records, after their fixed fields.  S_COMPILE3 carries
   one more version word than S_COMPILE2.  */
inline constexpr auto PDB_SYMBOL_COMPILE2_VERSTR_OFFS = 18;
inline constexpr auto PDB_SYMBOL_COMPILE3_VERSTR_OFFS = 22;

/* A symbol record of a module stream that pdb_module_find_record
   found.  */

struct pdb_module_record
{
  /* The record kind.  */
  uint16_t kind;

  /* The record's data, after its header, and its size.  The data lives in
     the module stream's mapping or in the caller's scratch buffer.  */
  const gdb_byte *data;
  size_t data_size;
};

/* Return the first symbol record of MOD_INFO's stream whose kind WANTED
   accepts, or std::nullopt when there is none.  Only the bytes up to that
   record are read, so finding a record near the start of a large stream
   is cheap.  SCRATCH holds the record when the stream's mapping cannot.
   The walk stops at a record that is malformed or runs past the module's
   symbols.  */

extern std::optional<pdb_module_record>
  pdb_module_find_record (pdb_per_objfile *pdb, pdb_module_info *mod_info,
			  gdb::function_view<bool (uint16_t)> wanted,
			  gdb::byte_vector &scratch);

/* Return the compiler version string MOD_INFO's S_COMPILE2 or S_COMPILE3
   record gives, on the objfile obstack, or nullptr when the module has no
   such record or its version is empty or does not fit in it.  */

extern const char *pdb_module_producer (pdb_per_objfile *pdb,
					pdb_module_info *mod_info);

/* Read the symbol record stream into pdb->sym_record_data.  */
extern void pdb_read_sym_record_stream (pdb_per_objfile *pdb);

/* Create a <pdb-globals> CU, load global symbols into it via
   pdb_load_global_syms, and finalize the compunit.  */
extern void pdb_load_global_syms_cu (pdb_per_objfile *pdb);

/* Return the module whose object file contributed the byte at
   SECTION:OFFSET of the image, which is the module that defines an object
   there, or UINT16_MAX when there is no such module or it cannot have a
   compunit: it has no symbol stream, as an object compiled without debug
   information, or it is the linker's own module, "* Linker *".  The
   linker's module holds common data, such as a C tentative definition
   that Microsoft cl compiles, which every unit declaring it may define,
   so no unit owns it.  The lookup searches pdb->contribs.  */
extern uint16_t pdb_data_owner (const pdb_per_objfile *pdb, uint16_t section,
				uint32_t offset);

/* Find the module of every global variable record in the global symbol
   stream, and of the public aliases of every file-static object, by its
   address (pdb_data_owner), and fill pdb->global_owners and
   pdb->module_globals.  See global_owners for the mechanism.  */
extern void pdb_index_global_owners (pdb_per_objfile *pdb);

/* Add to CU, the compunit being built for MODULE in language LANG, the
   symbols of the global variables MODULE defines, whose records the
   linker moved to the global symbol stream: each variable, in the global
   block, and the public aliases of MODULE's file-static objects, whose own
   symbols come from MODULE's stream.  Queue source positions in
   SYM_LINES.  */
extern void pdb_build_module_globals (pdb_per_objfile *pdb,
				      buildsym_compunit *cu, uint16_t module,
				      enum language lang,
				      pdb_symbol_lines *sym_lines);

/* A location gap: addresses in an entry's range where the variable is not
   at that location.  START and END are linked addresses; the section's
   load offset is added at lookup.  */
struct pdb_loc_gap
{
  /* The first address of the gap.  */
  CORE_ADDR start;
  /* The address after the gap.  */
  CORE_ADDR end;
};

/* A gap as encoded in CodeView S_DEFRANGE_* records: relative byte
   offset from the defrange's start, and the gap's byte length.
   Converted to linked PC bounds by pdb_add_loc_entry.  */
struct pdb_defrange_gap
{
  uint16_t offset;
  uint16_t length;
};

/* One parsed location from a DEFRANGE or a full-scope register record.
   The entry and its trailing gap array use the objfile obstack.  PC bounds
   are stored as linked; selection applies the current section relocation.  */
struct pdb_loc_entry
{
  /* The next entry of the variable, or null.  */
  pdb_loc_entry *next;
  /* The first address of the range as linked, before relocation.  A
     full-scope entry does not use it.  */
  CORE_ADDR start;
  /* The address after the range as linked, before relocation.  A
     full-scope entry does not use it.  */
  CORE_ADDR end;
  /* The 1-based section whose load offset relocates START, END and the
     gaps at lookup.  */
  uint16_t section;
  /* The GDB register number, or -1 when the register is not supported.  */
  int gdb_regnum;
  /* The byte offset from the register.  */
  int32_t offset;
  /* True when the value is in the register itself and not in memory.  */
  bool is_register;
  /* True when the entry is valid in the whole enclosing function.  */
  bool is_full_scope;
  /* The number of entries of GAPS.  A full-scope entry has none.  */
  int num_gaps;
  /* The gaps, stored right after the entry.  */
  pdb_loc_gap gaps[];
};

/* Hold the locations of one variable.  ENTRIES lists them, and
   pdb_loclist_select picks the one that applies at a PC.  The parser
   builds each entry when it reads the symbol records.  The baton is
   allocated on the objfile obstack.  */
struct pdb_loclist_baton
{
  /* Linked list of parsed location entries (nullptr if none).  */
  pdb_loc_entry *entries;

  /* Context for current section relocation, not owned by this baton.  */
  pdb_per_objfile *pdb;
};

/* Return true if SYM has a PDB-computed location (pdb_loclist_funcs).  */
extern bool pdb_is_pdb_location (const symbol *sym);

/* Return the entry of BATON that describes the variable at PC, or nullptr
   when none does.  Set *GAPPED when a range covering PC has a gap there,
   which no whole-scope entry overrides.  */
extern const pdb_loc_entry *pdb_loclist_select (const pdb_loclist_baton *baton,
						CORE_ADDR pc, bool *gapped);

/* Print the symbol record at REC_DATA of kind RECTYPE and length RECLEN,
   from the global symbol record stream.  RECLEN counts the kind field but
   not itself.  */
extern void pdb_dump_parse_record (pdb_per_objfile *pdb, gdb_byte *rec_data,
				   uint16_t rectype, uint16_t reclen);

/* Build minimal symbols from S_PUB32 records in the PSGSI stream.
   PDB init calls this after the sections are available.  */
extern void pdb_build_minsyms (pdb_per_objfile *pdb);

/* Read LEN bytes from stream STREAM_IDX starting at OFF, where OFF is a
   logical offset into the stream (the stream seen as one flat array).

   If the range lies within a single block a simple pointer to the file mapping
   is returned and SCRATCH is left untouched.  If the range spans multiple
   blocks, the bytes are gathered, block by block, into SCRATCH and a pointer
   into SCRATCH is returned; in that case the returned pointer equals
   scratch.data ().

   PDB->file_mapping must be mapped.  STREAM_IDX must be less than
   pdb->streams.size (): it is asserted, not checked, so a stream number
   from the file needs checking first.  A range past the end of the stream
   is an error, thrown with pdb_error.  */
extern const gdb_byte *pdb_stream_bytes (const pdb_per_objfile *pdb,
					 uint32_t stream_idx, uint32_t off,
					 uint32_t len,
					 gdb::byte_vector &scratch);

/* Read the names of MOD's source files into MOD->files.  The names come
   from the DBI File Info substream's names buffer, at the offsets
   pdb_read_file_info_substream found for MOD.  Only the first call reads
   them.  */
extern void pdb_read_module_files (pdb_per_objfile *pdb, pdb_module_info *mod);

/* Print the MSF layout of PDB: its block geometry, the PDB Info stream
   header, the named streams, the DBI symbol stream numbers and the size
   of every stream, with BLOCKS also each stream's blocks.  */
extern void pdb_print_streams (const pdb_per_objfile *pdb, bool blocks);

/* Read a module's debug stream and extract file checksums onto the
   objfile obstack.  Returns an owned buffer with the raw stream data;
   the caller keeps it alive as long as the data is needed.  Returns
   an empty vector if the module has no stream.  */
extern gdb::byte_vector pdb_read_module_stream (pdb_per_objfile *pdb,
						pdb_module_info *mod);

/* Return the raw TPI/IPI record at TYPE_IDX, or nullptr if the record array
   is unavailable or the index is outside its range.  */
const pdb_tpi_type *pdb_tpi_get_type (const pdb_tpi_context *tpi,
				      uint32_t type_idx);

/* CodeView simple types (cvinfo.h).  Indices below 0x1000 encode kind in
   bits 0-7 and pointer mode in bits 8-10; bit 11 is reserved.  */

/* Extract kind (bits 0-7) from a simple type index.  */
inline uint32_t
cv_simple_kind (uint32_t ti)
{
  return ti & 0xFF;
}

/* Extract mode (bits 8-11, of which bit 11 is reserved) from a simple
   type index.  */
inline uint32_t
cv_simple_mode (uint32_t ti)
{
  return (ti >> 8) & 0x0F;
}

/* True if TI is a simple (built-in) type index.  */
inline bool
cv_ti_is_simple (uint32_t ti)
{
  return ti < 0x1000;
}

/* SimpleTypeKind values.  */
inline constexpr auto CV_NONE = 0x00;
inline constexpr auto CV_VOID = 0x03;
inline constexpr auto CV_HRESULT = 0x08;
inline constexpr auto CV_SIGNED_CHAR = 0x10;
inline constexpr auto CV_UNSIGNED_CHAR = 0x20;
inline constexpr auto CV_NARROW_CHAR = 0x70;
inline constexpr auto CV_WIDE_CHAR = 0x71;
inline constexpr auto CV_CHAR16 = 0x7a;
inline constexpr auto CV_CHAR32 = 0x7b;
inline constexpr auto CV_CHAR8 = 0x7c;
inline constexpr auto CV_SHORT = 0x11;
inline constexpr auto CV_USHORT = 0x21;
inline constexpr auto CV_INT8 = 0x68;
inline constexpr auto CV_UINT8 = 0x69;
inline constexpr auto CV_LONG = 0x12;
inline constexpr auto CV_ULONG = 0x22;
inline constexpr auto CV_QUAD = 0x13;
inline constexpr auto CV_UQUAD = 0x23;
inline constexpr auto CV_INT16 = 0x72;
inline constexpr auto CV_UINT16 = 0x73;
inline constexpr auto CV_INT32 = 0x74;
inline constexpr auto CV_UINT32 = 0x75;
inline constexpr auto CV_INT64 = 0x76;
inline constexpr auto CV_UINT64 = 0x77;
inline constexpr auto CV_OCT = 0x14;
inline constexpr auto CV_UOCT = 0x24;
inline constexpr auto CV_INT128 = 0x78;
inline constexpr auto CV_UINT128 = 0x79;
inline constexpr auto CV_FLOAT32 = 0x40;
inline constexpr auto CV_FLOAT64 = 0x41;
inline constexpr auto CV_FLOAT80 = 0x42;
inline constexpr auto CV_COMPLEX32 = 0x50;
inline constexpr auto CV_COMPLEX64 = 0x51;
inline constexpr auto CV_COMPLEX80 = 0x52;
inline constexpr auto CV_BOOL8 = 0x30;

/* SimpleTypeMode values.  */
/* No indirection.  */
inline constexpr auto CV_TM_DIRECT = 0;
/* 16-bit near, far and huge pointers.  */
inline constexpr auto CV_TM_NPTR = 1;
inline constexpr auto CV_TM_FPTR = 2;
inline constexpr auto CV_TM_HPTR = 3;
/* 32-bit near pointer.  */
inline constexpr auto CV_TM_NPTR32 = 4;
/* 32-bit far pointer.  */
inline constexpr auto CV_TM_FPTR32 = 5;
/* 64-bit near pointer.  */
inline constexpr auto CV_TM_NPTR64 = 6;
/* 128-bit near pointer.  */
inline constexpr auto CV_TM_NPTR128 = 7;

/* Global Symbol Streams.

   The DBI header references three stream indices that together form
   the global symbol infrastructure:

   1. Symbol Records Stream: index at DBI_HDR_SYM_RECORD_STREAM_OFFS.
      Array of symbol records that GSI and PSGSI streams reference.
      Layout of each symbol record matches the layout of CodeView symbol
      records in module streams:
	  uint16_t reclen    : length of data after this field
	  uint16_t rectype   : CodeView record type
	  uint8_t  data[]    : record-type-specific payload
   2. Global Symbol Index (GSI stream) - its index is in the DBI header.
      GSI is a hash table that maps the symbol name to the location in the
      module symbol records where the symbol is fully described.
      Contains mostly S_PROCREF / S_LPROCREF / S_DATAREF records
      (which are cross-references pointing into module streams),
      plus S_UDT, S_CONSTANT, etc.  Layout:
	GSI Header (GSIHashHdr in microsoft-pdb gsi.h):
	  uint32_t VerSignature  (0)  always 0xFFFFFFFF
	  uint32_t VerHdr        (4)  always 0xeffe0000 + 19990810
	  uint32_t cbHr          (8)  byte count of hash records
	  uint32_t cbBuckets     (12) byte count of bucket data
	HashRecord[cbHr/8]:
	  uint32_t Off   (0)  1-based byte offset into SymRecordStream
	  uint32_t CRef  (4)  reference count (vestigial, always 1)
	Bucket data (cbBuckets bytes):
	  uint32_t bitmap[ceil(4097/32)]: one bit per bucket
	  uint32_t offsets[popcount(bitmap)]: compressed array,
	    one byte-offset-into-HR-array per present bucket

      Name lookup algorithm:
	1. Hash the name with hashStringV1 (XOR 4-byte LE chunks,
	   fold remainder, apply bit mixing), then mod 4097.
	2. Check bitmap[hash/32] bit (hash%32).  If unset, miss.
	3. Count set bits before that position (rank query) to get
	   the index into the compressed offsets[] array.
	4. offsets[rank] gives the byte offset into the HR array.
	   Walk contiguous HashRecords from that point; re-hash each
	   record's symbol name and stop when the bucket changes.
	5. strcmp the name to find an exact match.

   3. PSGSI stream (DBI_HDR_PSGSI_STREAM_OFFS): Public Symbol Index
      Indexes the publicly exported symbols (S_PUB32 only).
      Embeds a complete GSI hash table after a metadata header.
      Layout (byte offsets from stream start):

	Offset 0-27: PublicsStreamHeader (28 bytes = PSGSI_HDR_SIZE):
	  0-3:   uint32_t SymHash;         byte size of embedded GSI hash data
	  4-7:   uint32_t AddrMap;        byte size of address map
	  8-11:  uint32_t NumThunks;      number of thunk records
	  12-15: uint32_t SizeOfThunk;    size of each thunk
	  16-17: uint16_t ISectThunkTable; PE section of thunk table
	  18-19: uint16_t padding;        reserved
	  20-23: uint32_t OffThunkTable;  offset to thunk table
	  24-27: uint32_t NumSections;    number of sections

	Offset 28+: GSI Hash Data (SymHash bytes):
	  GSI Header (see GSI).
	  HashRecord[] (see GSI):
	  Bucket data (see GSI):

	Offset 28 + SymHash+: Address map (AddrMap bytes)
	  uint32_t AddrMap[]             (sorted address-order indices)

   Usage during init (pdb_read_pdb_file):
     - pdb_read_sym_record_stream: caches SymRecordStream into
       pdb->sym_record_data.
     - pdb_build_minsyms: walks PSGSI hash records, resolves each
       S_PUB32 in sym_record_data, creates minimal_symbol entries.  */

/* On-disk size of the GSI hash header (first 4 uint32_t fields).  */
inline constexpr auto GSI_HASH_HDR_SIZE = 16;
/* VerSignature and VerHdr of the only layout read (GSIHashSCImpvV70).  */
inline constexpr uint32_t GSI_HASH_HDR_SIGNATURE = 0xFFFFFFFF;
inline constexpr uint32_t GSI_HASH_HDR_VERSION = 0xeffe0000 + 19990810;

inline constexpr auto PSGSI_HDR_SIZE = 28;
inline constexpr auto PSGSI_HDR_SYM_HASH_OFFS = 0;
inline constexpr auto PSGSI_HDR_ADDR_MAP_OFFS = 4;

inline constexpr auto GSI_HASH_RECORD_SIZE = 8;
inline constexpr auto GSI_HASH_RECORD_SYMOFFS_OFFS = 0;

/* GSI hash header (GSIHashHdr in microsoft-pdb gsi.h).
   For PSGSI, it comes after PublicsStreamHeader main header.  */
struct pdb_gsi_hdr
{
  /* VerSignature (always 0xFFFFFFFF).  */
  uint32_t sig;
  /* VerHdr.  */
  uint32_t ver;
  /* HashRecord array.  */
  gdb::array_view<gdb_byte> hr;
  /* Bucket data (after records).  */
  gdb::array_view<gdb_byte> bucket;
};

/* Return the header of the GSI hash region of DATA_SIZE bytes at DATA, with
   views of its hash records and its buckets, or std::nullopt when the
   region is malformed.  DATA points to the GSI hash header, past any
   publics stream header.  */
extern std::optional<pdb_gsi_hdr>
pdb_parse_gsi_hash_header (gdb_byte *data, uint32_t data_size);

/* CodeView symbol record kinds.  */
/* Global procedure.  */
inline constexpr auto S_GPROC32 = 0x1110;
/* Local procedure.  */
inline constexpr auto S_LPROC32 = 0x110f;
/* Global procedure with ID.  */
inline constexpr auto S_GPROC32_ID = 0x1147;
/* Local procedure with ID.  */
inline constexpr auto S_LPROC32_ID = 0x1146;
/* Global data.  */
inline constexpr auto S_GDATA32 = 0x110d;
/* Local data.  */
inline constexpr auto S_LDATA32 = 0x110c;
/* Local variable.  */
inline constexpr auto S_LOCAL = 0x113e;
/* User-defined type.  */
inline constexpr auto S_UDT = 0x1108;
/* Block scope.  */
inline constexpr auto S_BLOCK32 = 0x1103;
/* Register-relative var.  */
inline constexpr auto S_REGREL32 = 0x1111;
/* Public symbol.  */
inline constexpr auto S_PUB32 = 0x110e;
/* Register variable.  */
inline constexpr auto S_REGISTER = 0x1106;
/* Constant value.  */
inline constexpr auto S_CONSTANT = 0x1107;
/* Code label.  */
inline constexpr auto S_LABEL32 = 0x1105;
/* End of scope.  */
inline constexpr auto S_END = 0x0006;
/* Padding that a tool left in place of a removed record.  */
inline constexpr auto S_SKIP = 0x0007;
/* Opens inlined function scope.  */
inline constexpr auto S_INLINESITE = 0x114d;
/* Closes an inlined function scope.  */
inline constexpr auto S_INLINESITE_END = 0x114e;
/* Closes procedure scope.  */
inline constexpr auto S_PROC_ID_END = 0x114f;
/* Thunk (opens scope).  */
inline constexpr auto S_THUNK32 = 0x1102;
/* Reference to procedure.  */
inline constexpr auto S_PROCREF = 0x1125;
/* Reference to local procedure.  */
inline constexpr auto S_LPROCREF = 0x1127;

/* CodeView symbol kinds the dump names.  The reader reads some of them
   (S_FRAMEPROC), keeps others for their scope or range sequence, and
   ignores the rest.  */
/* Object file name.  */
inline constexpr auto S_OBJNAME = 0x1101;
/* Compiler info v2.  */
inline constexpr auto S_COMPILE2 = 0x1116;
/* Reference to data in module stream.  */
inline constexpr auto S_DATAREF = 0x1126;
/* Reference to annotation.  */
inline constexpr auto S_ANNOTATIONREF = 0x1128;
/* Compiler info v3.  */
inline constexpr auto S_COMPILE3 = 0x113c;
/* Environment block (key/value pairs).  */
inline constexpr auto S_ENVBLOCK = 0x113d;
/* Using namespace.  */
inline constexpr auto S_UNAMESPACE = 0x1124;
/* BP-relative variable.  */
inline constexpr auto S_BPREL32 = 0x110b;
/* Local thread-local storage.  */
inline constexpr auto S_LTHREAD32 = 0x1112;
/* Global thread-local storage.  */
inline constexpr auto S_GTHREAD32 = 0x1113;
/* Managed local data.  */
inline constexpr auto S_LMANDATA = 0x111c;
/* Managed global data.  */
inline constexpr auto S_GMANDATA = 0x111d;
/* Build information.  */
inline constexpr auto S_BUILDINFO = 0x114c;
/* Frame procedure info.  */
inline constexpr auto S_FRAMEPROC = 0x1012;
/* Call site information.  */
inline constexpr auto S_CALLSITEINFO = 0x1139;
/* File-scoped static.  */
inline constexpr auto S_FILESTATIC = 0x1153;
/* Exported symbol.  */
inline constexpr auto S_EXPORT = 0x1138;
/* PE section info.  */
inline constexpr auto S_SECTION = 0x1136;
/* COFF group info.  */
inline constexpr auto S_COFFGROUP = 0x1137;
/* Trampoline thunk.  */
inline constexpr auto S_TRAMPOLINE = 0x112c;
/* Security cookie on stack frame.  */
inline constexpr auto S_FRAMECOOKIE = 0x113a;
/* Heap allocation site.  */
inline constexpr auto S_HEAPALLOCSITE = 0x115e;
/* Callee list.  */
inline constexpr auto S_CALLEES = 0x115a;
/* Caller list.  */
inline constexpr auto S_CALLERS = 0x115b;
/* Profile-guided optimization data.  */
inline constexpr auto S_POGODATA = 0x115c;
/* Inline site v2.  */
inline constexpr auto S_INLINESITE2 = 0x115d;
/* Managed token reference.  */
inline constexpr auto S_TOKENREF = 0x1129;
/* Managed global procedure.  */
inline constexpr auto S_GMANPROC = 0x112a;
/* Managed local procedure.  */
inline constexpr auto S_LMANPROC = 0x112b;
/* COBOL UDT.  */
inline constexpr auto S_COBOLUDT = 0x1109;
/* Managed constant.  */
inline constexpr auto S_MANCONSTANT = 0x112d;
/* Separated code.  */
inline constexpr auto S_SEPCODE = 0x1132;
/* Discarded symbol.  */
inline constexpr auto S_DISCARDED = 0x113b;
/* Annotation.  */
inline constexpr auto S_ANNOTATION = 0x1019;
/* Local variable (2005 format).  */
inline constexpr auto S_LOCAL_2005 = 0x1133;
/* Def range (2005 format).  */
inline constexpr auto S_DEFRANGE_2005 = 0x1134;
/* Def range v2 (2005 format).  */
inline constexpr auto S_DEFRANGE2_2005 = 0x1135;
/* ARM switch table / jump table.  */
inline constexpr auto S_ARMSWITCHTABLE = 0x1159;
/* Module type reference.  */
inline constexpr auto S_MOD_TYPEREF = 0x115f;
/* Reference to mini PDB.  */
inline constexpr auto S_REF_MINIPDB = 0x1160;
/* PDB path mapping.  */
inline constexpr auto S_PDBMAP = 0x1161;
/* DPC local procedure.  */
inline constexpr auto S_LPROC32_DPC = 0x1155;
/* DPC local procedure with ID.  */
inline constexpr auto S_LPROC32_DPC_ID = 0x1156;
/* Inlinee list.  */
inline constexpr auto S_INLINEES = 0x1168;
/* Fast link info.  */
inline constexpr auto S_FASTLINK = 0x1167;
/* Hot-patch function.  */
inline constexpr auto S_HOTPATCHFUNC = 0x1169;
/* Frame register.  */
inline constexpr auto S_FRAMEREG = 0x1166;
/* Attributed frame-relative.  */
inline constexpr auto S_ATTR_FRAMEREL = 0x112e;
/* Attributed register.  */
inline constexpr auto S_ATTR_REGISTER = 0x112f;
/* Attributed register-relative.  */
inline constexpr auto S_ATTR_REGREL = 0x1130;
/* Attributed many-register.  */
inline constexpr auto S_ATTR_MANYREG = 0x1131;
/* Virtual function table.  */
inline constexpr auto S_VFTABLE32 = 0x100c;
/* WITH scope.  */
inline constexpr auto S_WITH32 = 0x1104;
/* Many-register variable.  */
inline constexpr auto S_MANYREG = 0x110a;
/* Many-register variable v2.  */
inline constexpr auto S_MANYREG2 = 0x1117;
/* Local managed slot.  */
inline constexpr auto S_LOCALSLOT = 0x111a;
/* Parameter managed slot.  */
inline constexpr auto S_PARAMSLOT = 0x111b;

/* Range of a local as a program evaluation index; not read.  */
inline constexpr auto S_DEFRANGE = 0x113f;
/* Range of a member of a local as a program evaluation index; not
   read.  */
inline constexpr auto S_DEFRANGE_SUBFIELD = 0x1140;
/* Variable in register.  */
inline constexpr auto S_DEFRANGE_REGISTER = 0x1141;
/* At an offset from the frame register.  */
inline constexpr auto S_DEFRANGE_FRAMEPOINTER_REL = 0x1142;
/* Sub-field in register.  */
inline constexpr auto S_DEFRANGE_SUBFIELD_REGISTER = 0x1143;
/* At an offset from the frame register, in the whole function.  */
inline constexpr auto S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE = 0x1144;
/* Register-relative.  */
inline constexpr auto S_DEFRANGE_REGISTER_REL = 0x1145;

/* Symbol record.  Layout:
     uint16_t reclen    (length of data following reclen)
     uint16_t rectype   (symbol type)
     ...  record-type-specific data ...  */
inline constexpr auto PDB_RECORD_LEN_OFFS = 0;
inline constexpr auto PDB_RECORD_TYPE_OFFS = 2;
inline constexpr auto PDB_RECORD_DATA_OFFS = 4;
inline constexpr auto PDB_RECORD_HDR_SIZE = 4;

/* Name/field offsets in module symbol record bodies.  */
inline constexpr auto PDB_SYMBOL_FUNC_NAME_OFFS = 35;
inline constexpr auto PDB_SYMBOL_VAR_NAME_OFFS = 10;
inline constexpr auto PDB_SYMBOL_UDT_NAME_OFFS = 4;
/* S_CONSTANT: the numeric leaf follows the type index; the name follows
   the leaf.  */
inline constexpr auto PDB_SYMBOL_CONST_VALUE_OFFS = 4;
inline constexpr auto PDB_SYMBOL_REF_MOD_INDEX_OFFS = 8;
inline constexpr auto PDB_SYMBOL_REF_NAME_OFFS = 10;

/* CodeView type and id leaf kinds.  */

/* Virtual function table shape.  */
inline constexpr auto LF_VTSHAPE = 0x000a;
/* Label type.  */
inline constexpr auto LF_LABEL = 0x000e;
/* modifier (const, volatile).  */
inline constexpr auto LF_MODIFIER = 0x1001;
/* Pointer to another type.  */
inline constexpr auto LF_POINTER = 0x1002;
/* IPI id of a non-member function.  */
inline constexpr auto LF_FUNC_ID = 0x1601;
/* IPI id of a member function.  */
inline constexpr auto LF_MFUNC_ID = 0x1602;
inline constexpr auto LF_STRING_ID = 0x1605;
/* IPI build information: count (u16), then count LF_STRING_ID indices
   (u32): current directory, build tool, source file, PDB, command line.  */
inline constexpr auto LF_BUILDINFO = 0x1603;
inline constexpr uint32_t LF_BUILDINFO_CWD = 0;
inline constexpr uint32_t LF_BUILDINFO_SOURCE = 2;

/* LF_FUNC_ID: scopeId (u32 IPI id, 0 for global scope),
   type (u32 TPI signature index), NUL-terminated name.  */
inline constexpr auto LF_FUNC_ID_TYPE_OFFS = 4;
inline constexpr auto LF_FUNC_ID_NAME_OFFS = 8;
/* LF_MFUNC_ID: parentType (u32 TPI class index),
   type (u32 TPI signature index), NUL-terminated name.  */
inline constexpr auto LF_MFUNC_ID_TYPE_OFFS = 4;
inline constexpr auto LF_MFUNC_ID_NAME_OFFS = 8;

/* Procedure type.  */
inline constexpr auto LF_PROCEDURE = 0x1008;
/* Member function type.  */
inline constexpr auto LF_MFUNCTION = 0x1009;
/* Argument list for procedures.  */
inline constexpr auto LF_ARGLIST = 0x1201;
/* Field list for structs/classes.  */
inline constexpr auto LF_FIELDLIST = 0x1203;
/* Bit field.  */
inline constexpr auto LF_BITFIELD = 0x1205;
/* Method overload list.  */
inline constexpr auto LF_METHODLIST = 0x1206;
/* Array type.  */
inline constexpr auto LF_ARRAY = 0x1503;
/* Class type.  */
inline constexpr auto LF_CLASS = 0x1504;
/* Structure type.  */
inline constexpr auto LF_STRUCTURE = 0x1505;
/* Union type.  */
inline constexpr auto LF_UNION = 0x1506;
/* Enumeration type.  */
inline constexpr auto LF_ENUM = 0x1507;
/* Interface type.  */
inline constexpr auto LF_INTERFACE = 0x1519;
/* Numeric leaf encoding values.  These are prefix tags for variable-length
   integers embedded inside type records (struct sizes, member offsets,
   enum values).  See pdb_cv_read_numeric().  */
inline constexpr auto LF_NUMERIC = 0x8000;
inline constexpr auto LF_CHAR = 0x8000;
inline constexpr auto LF_SHORT = 0x8001;
inline constexpr auto LF_USHORT = 0x8002;
inline constexpr auto LF_LONG = 0x8003;
inline constexpr auto LF_ULONG = 0x8004;
inline constexpr auto LF_QUADWORD = 0x8009;
inline constexpr auto LF_UQUADWORD = 0x800a;
/* Forward reference.  */
inline constexpr auto CV_PROP_FWDREF = 0x0080;

/* LF_PROCEDURE payload (after RecordKind).
       uint32_t rvtype      return type index
       uint8_t  calltype    calling convention (CV_call_e)
       uint8_t  funcattr    attributes (unused)
       uint16_t parmcount   number of parameters
       uint32_t arglist     type index of argument list  */
inline constexpr auto LF_PROC_RVTYPE_OFFS = 0;
inline constexpr auto LF_PROC_CALLTYPE_OFFS = 4;
inline constexpr auto LF_PROC_PARMCOUNT_OFFS = 6;
inline constexpr auto LF_PROC_ARGLIST_OFFS = 8;
/* Minimum record data size.  */
inline constexpr auto LF_PROC_SIZE = 12;

/* LF_MFUNCTION payload (after RecordKind).
       uint32_t rvtype       return type index
       uint32_t classtype    containing class type index
       uint32_t thistype     this pointer type index
       uint8_t  calltype     calling convention (CV_call_e)
       uint8_t  funcattr     attributes (unused)
       uint16_t parmcount    number of parameters
       uint32_t arglist      type index of argument list
       int32_t  thisadjust   this adjuster (unused)  */
inline constexpr auto LF_MFUNC_RVTYPE_OFFS = 0;
inline constexpr auto LF_MFUNC_CLASSTYPE_OFFS = 4;
inline constexpr auto LF_MFUNC_THISTYPE_OFFS = 8;
inline constexpr auto LF_MFUNC_PARMCOUNT_OFFS = 14;
inline constexpr auto LF_MFUNC_ARGLIST_OFFS = 16;
/* Minimum record data size.  */
inline constexpr auto LF_MFUNC_SIZE = 24;

/* CV_call_e value for the platform's ordinary C calling convention.  */
inline constexpr uint8_t CV_CALL_NEAR_C = 0x00;

/* LF_CLASS / LF_STRUCTURE field offsets.
       uint16_t count          number of members
       uint16_t property       CV_prop_t flags (bit 7 = fwdref)
       uint32_t field_list     type index of LF_FIELDLIST
       uint32_t derived        type index of derived-from list
       uint32_t vshape         type index of vshape table
       numeric  size           structure byte size (variable length)
       char[]   name           null-terminated name follows size
       [char[] unique_name]    present when property bit 9 is set.  */
inline constexpr auto LF_STRUCT_PROPERTY_OFFS = 2;
inline constexpr auto LF_STRUCT_FIELDLIST_OFFS = 4;
/* Numeric leaf/name start.  */
inline constexpr auto LF_STRUCT_DATA_OFFS = 16;
inline constexpr auto LF_STRUCT_MIN_SIZE = 16;

/* LF_UNION field offsets.
       uint16_t count
       uint16_t property
       uint32_t field_list
       numeric  size            union byte size (variable length)
       char[]   name            null-terminated name follows size
       [char[] unique_name]     present when property bit 9 is set.  */
inline constexpr auto LF_UNION_PROPERTY_OFFS = 2;
inline constexpr auto LF_UNION_FIELDLIST_OFFS = 4;
inline constexpr auto LF_UNION_DATA_OFFS = 8;
inline constexpr auto LF_UNION_MIN_SIZE = 8;

/* LF_ENUM field offsets.
       uint16_t count          number of enumerators
       uint16_t property       CV_prop_t flags
       uint32_t utype          underlying integer type index
       uint32_t field_list     type index of LF_FIELDLIST
       char[]   name           null-terminated name
       [char[] unique_name]    present when property bit 9 is set.  */
inline constexpr auto LF_ENUM_PROPERTY_OFFS = 2;
inline constexpr auto LF_ENUM_UTYPE_OFFS = 4;
inline constexpr auto LF_ENUM_FIELDLIST_OFFS = 8;
inline constexpr auto LF_ENUM_NAME_OFFS = 12;
inline constexpr auto LF_ENUM_MIN_SIZE = 12;

/* LF_MODIFIER sub-record layout.
       uint32_t type          modified type index
       uint16_t attr          CV_modifier_e flags.  */
inline constexpr auto LF_MOD_TYPE_OFFS = 0;
inline constexpr auto LF_MOD_ATTR_OFFS = 4;
/* Minimum record data size.  */
inline constexpr auto LF_MOD_SIZE = 6;

/* LF_POINTER sub-record layout.
       uint32_t utype         underlying type index
       uint32_t attr          packed CV_pointer_attr bitfield.
     A pointer to member (pmem / pmfunc) has two more fields:
       uint32_t pmclass       containing class type index
       uint16_t pmenum        member-pointer representation (not read).  */
inline constexpr auto LF_POINTER_UTYPE_OFFS = 0;
inline constexpr auto LF_POINTER_ATTR_OFFS = 4;
/* Minimum record data size.  */
inline constexpr auto LF_POINTER_SIZE = 8;
/* Containing-class type index of a pointer to member.  */
inline constexpr auto LF_POINTER_PMCLASS_OFFS = 8;

/* LF_POINTER attribute bitfield (uint32_t at LF_POINTER_ATTR_OFFS).
   Bit layout (little-endian):
     bits  0- 4 : ptrtype     (CV_ptrtype_e)
     bits  5- 7 : ptrmode     (CV_ptrmode_e)
     bit      8 : isflat32
     bit      9 : isvolatile
     bit     10 : isconst
     bit     11 : isunaligned
     bit     12 : isrestrict
     bits 13-18 : size        (pointer size in bytes)
     bit     19 : ismocom
     bit     20 : islref
     bit     21 : isrref
     bits 22-31 : unused.  */
inline constexpr uint32_t LF_POINTER_ATTR_PTRTYPE_MASK = 0x1F;
inline constexpr uint32_t LF_POINTER_ATTR_PTRMODE_SHIFT = 5;
inline constexpr uint32_t LF_POINTER_ATTR_PTRMODE_MASK = 0x7;
inline constexpr uint32_t LF_POINTER_ATTR_ISVOLATILE = 1u << 9;
inline constexpr uint32_t LF_POINTER_ATTR_ISCONST = 1u << 10;
inline constexpr uint32_t LF_POINTER_ATTR_ISRESTRICT = 1u << 12;
inline constexpr uint32_t LF_POINTER_ATTR_SIZE_SHIFT = 13;
inline constexpr uint32_t LF_POINTER_ATTR_SIZE_MASK = 0x3F;

/* LF_ARRAY sub-record layout.
       uint32_t elemtype      element type index
       uint32_t idxtype       indexing type index
       gdb_byte data[]        numeric leaf for total size in bytes,
			      followed by NUL-terminated name.  */
inline constexpr auto LF_ARRAY_ELEMTYPE_OFFS = 0;
inline constexpr auto LF_ARRAY_IDXTYPE_OFFS = 4;
inline constexpr auto LF_ARRAY_DATA_OFFS = 8;
inline constexpr auto LF_ARRAY_MIN_SIZE = 8;

/* LF_BITFIELD sub-record layout.
       uint32_t type          underlying type index
       uint8_t  length        number of bits
       uint8_t  position      starting bit position.  */
inline constexpr auto LF_BITFIELD_TYPE_OFFS = 0;
inline constexpr auto LF_BITFIELD_LENGTH_OFFS = 4;
inline constexpr auto LF_BITFIELD_POSITION_OFFS = 5;
/* Minimum record data size.  */
inline constexpr auto LF_BITFIELD_SIZE = 6;

/* LF_ARGLIST sub-record layout.
       uint32_t count         number of type indices
       uint32_t arg[count]    array of type indices.
   A trailing type index 0 marks an ellipsis, not a void parameter.  The
   count includes that marker; it excludes an implicit 'this' parameter.  */
inline constexpr auto LF_ARGLIST_COUNT_OFFS = 0;
inline constexpr auto LF_ARGLIST_ARGS_OFFS = 4;
inline constexpr auto LF_ARGLIST_MIN_SIZE = 4;

/* CV_modifier_e: Modifier attribute bits in LF_MODIFIER attr.  */
/* const modifier.  */
inline constexpr auto CV_MODIFIER_CONST = 0x01;
/* volatile modifier.  */
inline constexpr auto CV_MODIFIER_VOLATILE = 0x02;


/* CV_ptrmode_e: pointer/reference mode, bits 5-7 of LF_POINTER attr.  */
/* Ordinary pointer (*).  */
inline constexpr auto CV_PTRMODE_POINTER = 0;
/* Lvalue reference (&).  */
inline constexpr auto CV_PTRMODE_LVALUE_REF = 1;
/* Pointer to data member (T C::*).  */
inline constexpr auto CV_PTRMODE_PMEM = 2;
/* Pointer to member function (R (C::*)(...)).  */
inline constexpr auto CV_PTRMODE_PMFUNC = 3;
/* Rvalue reference (&&).  */
inline constexpr auto CV_PTRMODE_RVALUE_REF = 4;

/* Extract CV_ptrmode_e from LF_POINTER.  */

inline uint32_t
cv_ptr_mode (uint32_t attr)
{
  return (attr >> LF_POINTER_ATTR_PTRMODE_SHIFT)
	 & LF_POINTER_ATTR_PTRMODE_MASK;
}

/* Extract the pointer size in bytes from LF_POINTER.  */

inline uint32_t
cv_ptr_size (uint32_t attr)
{
  return (attr >> LF_POINTER_ATTR_SIZE_SHIFT) & LF_POINTER_ATTR_SIZE_MASK;
}

/* CV_ptrtype_e: address representation, bits 0-4 of LF_POINTER attr.  */
/* Flat 32-bit address.  */
inline constexpr auto CV_PTRTYPE_NEAR32 = 0x0a;
/* 64-bit address.  */
inline constexpr auto CV_PTRTYPE_64 = 0x0c;

/* Extract CV_ptrtype_e from LF_POINTER.  */

inline uint32_t
cv_ptr_type (uint32_t attr)
{
  return attr & LF_POINTER_ATTR_PTRTYPE_MASK;
}

/* Return the address width in bytes of CV_ptrtype_e PTRTYPE, or 0 for the
   16-bit, segmented and based representations.  */

inline uint32_t
cv_ptr_type_width (uint32_t ptrtype)
{
  switch (ptrtype)
    {
    case CV_PTRTYPE_NEAR32:
      return 4;
    case CV_PTRTYPE_64:
      return 8;
    default:
      return 0;
    }
}

/* Return true when MODE is a pointer to member (pmem or pmfunc).  */

inline bool
cv_ptr_is_member (uint32_t mode)
{
  return mode == CV_PTRMODE_PMEM || mode == CV_PTRMODE_PMFUNC;
}

/* Human-readable name for a CV_ptrmode_e value (for dumps).  */

inline const char *
cv_ptr_mode_name (uint32_t mode)
{
  switch (mode)
    {
    case CV_PTRMODE_POINTER:
      return "ptr";
    case CV_PTRMODE_LVALUE_REF:
      return "lvref";
    case CV_PTRMODE_PMEM:
      return "pmem";
    case CV_PTRMODE_PMFUNC:
      return "pmfunc";
    case CV_PTRMODE_RVALUE_REF:
      return "rvref";
    default:
      return "?";
    }
}

/* Return the name of the CodeView symbol record kind RECTYPE, or
   "(unknown:NNNN)" for a kind GDB does not know.  */
extern std::string pdb_sym_rec_type_name (uint16_t rectype);

/* Index raw TPI records (stream 2) and allocate the type cache.  Missing
   streams and detected format errors raise pdb_error.  Record indexing
   does not construct GDB types.  */
extern void pdb_read_tpi_stream (pdb_per_objfile *pdb);

/* Read and parse the IPI (id) stream (stream 4) into pdb->ipi.  The IPI uses
   the same record container as TPI and holds LF_FUNC_ID / LF_MFUNC_ID records.
   Returns false (non-fatal) when the stream is absent or malformed.  */
bool pdb_read_ipi_stream (pdb_per_objfile *pdb);

/* Resolve an IPI item id (an LF_FUNC_ID or LF_MFUNC_ID) to the TPI index
   of its signature, SIG_TI.  Returns false for an invalid record.  */

bool pdb_ipi_lookup_func_id (pdb_per_objfile *pdb, uint32_t item_id,
			     uint32_t *sig_ti);

/* Read a CodeView numeric leaf.
   Returns number of bytes consumed (0 on error).  */
uint32_t pdb_cv_read_numeric (const gdb_byte *data, uint32_t max_len,
			      uint64_t *value);

/* Return the name that follows a numeric leaf in type record REC, and
   set *VALUE to the leaf's value.  The leaf starts at OFFS in the
   record's data, and the name after it is NUL-terminated.  Return
   nullptr when the leaf or the name does not fit in the record.  */
const char *pdb_cv_numeric_and_name (const pdb_tpi_type *rec, uint32_t offs,
				     uint64_t *value);

/* Return the NUL-terminated string at P in the bounded buffer [P, END),
   or nullptr if the range holds no NUL byte.  The reader uses this to
   read variable-length name fields from PDB records without reading out
   of bounds.  */
const char *pdb_extract_string (const gdb_byte *p, const gdb_byte *end);

/* Resolve a TPI index to a GDB type after TPI initialization.  Unsupported
   indices/leaves return an error placeholder.  */
type &pdb_tpi_resolve_type (pdb_per_objfile *pdb, uint32_t type_index);

/* Resolve TYPE_INDEX as the type of a procedure.  An index that names no
   procedure type (none, a simple type, another kind of record) gives a
   non-prototyped function returning void, as GDB requires a function's
   symbol to have a function type.  */
type &pdb_tpi_resolve_function_type (pdb_per_objfile *pdb,
				     uint32_t type_index);

/* Return the raw LF_PROCEDURE/LF_MFUNCTION parameter count, adding one for
   LF_MFUNCTION only if its 'this' TI is nonzero.  Return 0 for an absent,
   truncated or non-function record; no parameter types are resolved.  */
int pdb_tpi_get_func_param_count (pdb_per_objfile *pdb, uint32_t type_idx);

/* Return NAME, the name of a function of type FUNCTION_TYPE, as GDB names
   it.  A C++ function's name gets its parameter list appended and is
   canonicalized.  NAME is returned unchanged for other languages.  */
const char *pdb_function_name (pdb_per_objfile *pdb, const char *name,
			       type *function_type, enum language lang);

/* Return true if TYPE_IDX refers to a compound type (struct/union/enum)
   that is a forward reference (incomplete type).  Returns false for
   simple types, non-compound records, or out-of-range indices.  */
bool pdb_tpi_type_is_fwdref (const pdb_tpi_context *tpi, uint32_t type_idx);

/* Return the canonical C++ spelling of NAME for tag and symbol lookup.
   Canonicalization reconciles spellings such as "Buffer<int,3>" and
   "Buffer<int, 3>".  Callers retain the returned pointer, so unchanged
   names must already have persistent storage.  A rewritten name is
   stored once for the objfile and lives as long as it; equal rewritten
   names return the same pointer.  */
extern const char *pdb_canonical_name (pdb_per_objfile *pdb,
				       const char *name);

/* Header of a symbol record in the PDB symbol stream.  */

struct pdb_sym_record_hdr
{
  /* Length of the data following LEN.  */
  uint16_t len;

  /* Symbol record type.  */
  uint16_t type;

  /* Size of the full record.  */
  size_t rec_size () const
  {
    return len + sizeof (len);
  }
};

/* Decode the symbol record header at REC, where END is one past the
   buffer.  Return std::nullopt if fewer than PDB_RECORD_HDR_SIZE bytes
   are left, if LEN is too small to hold the record kind, or if the full
   record extends past END.  */

std::optional<pdb_sym_record_hdr>
pdb_parse_sym_record_hdr (const gdb_byte *rec, const gdb_byte *end);

/* Return the header of the record that PSGSI hash record I of HR names
   in PDB's symbol record stream, and store its offset there in *OFFSET.
   A hash record stores the offset plus one, and 0 marks an empty slot.
   Return std::nullopt for an empty slot, and also, after a complaint,
   for a record that does not lie in the stream.  */

std::optional<pdb_sym_record_hdr>
pdb_psgsi_hash_record (const pdb_per_objfile *pdb,
		       gdb::array_view<const gdb_byte> hr, uint32_t i,
		       uint32_t *offset);

/* A public symbol of the PSGSI.  It holds the symbol's name, its
   CV_PUBSYMFLAGS, and the section and offset where the symbol is.  */

struct pdb_public
{
  const char *name;
  uint32_t flags;
  uint16_t section;
  uint32_t offset;
};

/* Return the public that PSGSI hash record I of HR names.  Return
   std::nullopt for an empty slot or a record of another kind.  Also
   return std::nullopt, after a complaint, for an S_PUB32 that is cut
   short, whose name has no terminator or is empty, or whose offset is
   past the end of its section.  Pass over a public in no section of the
   image silently.  */

std::optional<pdb_public>
pdb_psgsi_public (const pdb_per_objfile *pdb,
		  gdb::array_view<const gdb_byte> hr, uint32_t i);

/* Read MOD's source files and their checksums into MOD->files_c13, for
   "maint info pdb-files-c13".  They come from MOD's C13 file checksum
   table (DEBUG_S_FILECHKSMS), which, unlike the DBI File Info substream
   with its 16-bit file count per module, has no count limit.  The table
   is read from MOD's stream when it is not kept yet.  Only the first
   call reads them.  */
extern void pdb_read_module_files_c13 (pdb_per_objfile *pdb,
				       pdb_module_info *mod);

/* Walk all DEBUG_S_LINES subsections in MOD's C13 data.  For each file
   block, invoke CALLBACK with the file's name, the block's header and
   its raw line array.  MODULE_STREAM is MOD's stream.  */
extern void pdb_walk_c13_line_blocks (const pdb_per_objfile *pdb,
				      pdb_module_info *mod,
				      gdb_byte *module_stream,
				      pdb_line_block_fn callback);

#if GDB_SELF_TEST

/* The reader's self tests build PDBs in memory and read them with the
   reader's own functions.  A test builds the file as an MSF 7.00 file
   that holds the streams it lists.  The tests check what the reader does
   with the bytes of a PDB, and they need no objfile, because the MSF
   container and the streams in it are read from the file mapping
   alone.  */

namespace selftests {

/* A PDB built in memory.  BLOCK_SIZE is that of the MSF file; STREAMS[I]
   is the content of stream I.  */

struct test_pdb
{
  uint32_t block_size = 4096;
  std::vector<gdb::byte_vector> streams;

  /* The file's bytes, after build.  */
  gdb::byte_vector bytes;

  /* The block that holds the stream directory, after build.  */
  uint32_t directory_block = 0;

  /* Lay the streams out in MSF 7.00 form into BYTES.  Block 0 holds the
     SuperBlock, and blocks 1 and 2 hold the free block maps.  Each stream
     follows in blocks of its own.  The stream directory's two blocks and
     the block that lists them come last.  */
  void build ();

  /* Replace the stream directory with the uint32_t values WORDS, and set
     the SuperBlock's directory size to match.  */
  void set_directory (const std::vector<uint32_t> &words);
};

/* A test_pdb_reader is a pdb_per_objfile without an objfile.  It reads
   the bytes of a test_pdb as its file mapping.  */

struct test_pdb_reader
{
  explicit test_pdb_reader (const test_pdb &file);
  ~test_pdb_reader ();

  /* Read the SuperBlock and the stream directory, as loading a PDB does.
     Throws as the reader does on a malformed file.  */
  void read_msf ();

  pdb_per_objfile pdb;
};

/* An objfile with no file, as the JIT reader makes, on which the reader
   builds types and compunits.  It describes an x86-64 Windows program of
   NUM_SECTIONS sections, none of them relocated.  OBJFILE is null, and
   the test that made it is reported skipped, when GDB has no such
   architecture.  The objfile is removed with the object.  */

struct test_objfile
{
  explicit test_objfile (size_t num_sections);
  ~test_objfile ();

  ::objfile *objfile = nullptr;
};

/* The symbol records and C13 line data of a module, built in memory.  */

struct test_module
{
  /* Append a symbol record of KIND whose body is BODY.  */
  void symbol (uint16_t kind, const gdb::byte_vector &body);

  /* Append an S_GPROC32 named NAME, of type TYPE and CV_PROCFLAGS FLAGS,
     for the SIZE bytes at SECTION:OFFSET, and its S_END.  */
  void procedure (const char *name, uint16_t section, uint32_t offset,
		  uint32_t size, uint32_t type = 0, uint8_t flags = 0);

  /* Add a file whose name is at NAME_OFFSET in the /names stream to the
     checksum table, and return its file id.  */
  uint32_t file (uint32_t name_offset);

  /* Add a DEBUG_S_LINES subsection for the SIZE bytes at SECTION:OFFSET.  It
     holds one block of FILE_ID, whose rows are the (offset, line) pairs
     ROWS.  */
  void lines (uint16_t section, uint32_t offset, uint32_t size,
	      uint32_t file_id,
	      const std::vector<std::pair<uint32_t, uint32_t>> &rows);

  /* Return the module stream, and set the symbol and C13 sizes of MODULE.  The
     stream holds the symbols and then the C13 subsections, with the file
     checksums first unless there are none.  */
  gdb::byte_vector stream (pdb_module_info *module) const;

  /* The symbols, which start with the C13 signature.  */
  gdb::byte_vector syms { 4, 0, 0, 0 };
  gdb::byte_vector checksums;
  std::vector<gdb::byte_vector> line_subsections;
};

/* A pdb_per_objfile that reads the PDB FILE for a test_objfile of
   NUM_SECTIONS sections and is registered on it as for a loaded program.
   Its MSF is read.  Section I + 1 is at 0x140001000 + 0x1000 * I and is
   0x1000 bytes long.  PDB is null when OBJFILE is.  */

struct test_module_reader
{
  test_module_reader (const test_pdb &file, size_t num_sections);
  ~test_module_reader ();

  test_objfile obj;
  pdb_per_objfile *pdb = nullptr;
};

/* The records of a TPI or IPI stream, built in memory.  */

struct test_tpi
{
  /* Append a record of LEAF whose body is BODY, padded as the linker
     pads it; return its type index.  */
  uint32_t add (uint16_t leaf, const gdb::byte_vector &body);

  /* Append an LF_ARGLIST of ARGS and return its type index.  */
  uint32_t arglist (const std::vector<uint32_t> &args);

  /* Append an LF_PROCEDURE returning RET, with the COUNT parameters
     ARGLIST lists, and return its type index.  */
  uint32_t procedure (uint32_t ret, uint32_t arglist, uint16_t count);

  /* A 64-bit LF_POINTER to TARGET; return its type index.  */
  uint32_t pointer (uint32_t target);

  /* Return the stream, a TPI_VERSION_V80 header followed by the
     records.  */
  gdb::byte_vector stream () const;

  gdb::byte_vector records;
  uint32_t next = 0x1000;
};

/* Read MODULES, whose streams are STREAMS, with the types of TPI, into
   compunits in order, as expanding them does.  The modules are read for a
   test_objfile of one section.  SETUP is called before they are read and
   CHECK after.  The files of the modules are named from the /names data
   "\0a.cpp\0b.cpp\0", at offsets 1 and 7.  Nothing is called when GDB
   has no x86-64 Windows architecture.  */

void test_read_modules
  (std::vector<pdb_module_info> modules,
   const std::vector<gdb::byte_vector> &streams, const test_tpi &tpi,
   gdb::function_view<void (pdb_per_objfile *pdb)> setup,
   gdb::function_view<void (pdb_per_objfile *pdb)> check,
   const test_tpi *ipi = nullptr);

/* Write V to BYTES at OFFSET, little-endian.  */
void put_u32 (gdb::byte_vector &bytes, size_t offset, uint32_t v);

/* Append the LEN low bytes of V to BYTES, little-endian.  */
void append_le (gdb::byte_vector &bytes, uint64_t v, int len);

/* Run BODY and return the message of the error it throws, without the
   "PDB Error: " prefix, or "" when it throws none.  */
std::string error_of (gdb::function_view<void ()> body);

} /* namespace selftests */

#endif /* GDB_SELF_TEST */

} /* namespace pdb */

#endif /* GDB_PDB_PDB_INTERNAL_H */
