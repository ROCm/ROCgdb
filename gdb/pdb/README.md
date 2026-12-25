# PDB Reader for GDB - Architecture & Data Flow

## Overview

PDB is a multi-stream file container where different streams provide different
debug information. Streams are composed of multiple blocks, which don't have to
be consecutive. The blocks are the actual physical parts of the file - the PDB
file itself consists of multiple fixed-size blocks (except for the header).

The reader reads the following from the PDB at load.

### MSF header (SuperBlock)

The MSF SuperBlock is the first block in the PDB file and contains basic
information such as the block size, number of blocks, and most importantly,
the location of the stream directory, which is used to locate all other
streams in the file. The SuperBlock is 56 bytes long.

### Stream directory

The stream directory, whose blocks the SuperBlock's block map lists, specifies
which block belongs to which stream. Each stream can span multiple physical
blocks that are not necessarily contiguous.

With the information from the stream directory, we are able to parse any stream.

### PDB Info stream (stream 1)

Basic information stream - its most significant part is the location of the
"/names" stream (the String Table) which contains the list of all the files
compiled into the PDB.

### Names stream (String Table)

Contains info on all the files used by all modules compiled into the PDB.
The names are read into the String Table, loaded eagerly because almost any
operation (break, info sources ...) references a module's files to get line
information, so preloading avoids repeated lookups.

### DBI stream (stream 3)

The DBI stream contains the debug info (line numbers, symbols, etc.) for all
the modules (object files) linked into the program. Each module's debug info is
in a different stream. Loading the PDB reads the header, which contains info on
per module streams, and then every module's stream.

### DBI File Info substream

A substream is a piece of data located at a given offset in a stream.
The File Info substream contains info on all the files used by all the modules
compiled into the PDB - the Names Buffer. Names Buffer actually duplicates the
String Table but it also adds the information on files that go into each module.
This is suitable for Quick Functions that check if a file is in a module;
obtaining this info from the String Table would require expanding the parts
of the module stream, to get the sections that reference per module files
(indices into String Buffer).

### TPI stream (stream 2)

The TPI (Type Program Information) stream contains all non-builtin type
records used by the program - pointers, modifiers, arrays, procedures, member
functions, structs, classes, unions, enums, bitfields, argument lists, etc.

A **type index** is a 32-bit integer that uniquely identifies a type. Indices
below 0x1000 are reserved for simple/builtin types (encoded within the index).
Indices 0x1000 and above correspond to records in the TPI stream, assigned
sequentially: the first record is 0x1000, the second 0x1001, etc. Symbol records
and other type records reference types by their type index.

Each variable-length record in the stream consists of a 2-byte
`RecordLen`, a 2-byte `RecordKind` (the "leaf type" identifier such as
`LF_POINTER`, `LF_MODIFIER`, `LF_ARRAY`, `LF_PROCEDURE`,
`LF_ARGLIST`...), and a payload whose
layout depends on the leaf type. Fields within a record can reference other
types by their type index, forming a directed graph (e.g. an `LF_POINTER` record
contains the type index of the pointee type).

Reading the stream at load time only *indexes* it; no GDB type is created then.
Two structures come out of that, and each exists because CodeView leaves out
something DWARF gives a reader for free:

- **A table of records, addressed by type index.**  Records are variable length
  and refer to each other by number, so nothing can jump to type 0x1234 without
  having already walked everything before it.  Walking the stream once and
  remembering where each record starts turns every later reference into an
  array lookup.  DWARF needs no equivalent, because a reference to another DIE
  is already a byte offset.

- **A cache of the GDB types already built.**  Filled as types are requested,
  so an index is converted at most once.

A record becomes a GDB type only when something asks for it - printing a
variable, running `ptype`, or setting a breakpoint on a method.

### IPI stream (stream 4)

The IPI (Id Program Information) stream layout is identical to the TPI but it
is used to describe various symbols by their name.  E.g. which function this
is, which source file it came from, which compiler invocation produced it.

While the linker can merge the same types from various object files into one
TPI type, the names would defeat that comparison, so everything that is a name
rather than a shape was moved out into a second stream.

What it holds that matters to a debugger:

- **A function's identity** - its name and the type index of its signature.
  The record of a free function (`LF_FUNC_ID`) also records the function's
  namespace.  The record of a member function (`LF_MFUNC_ID`) also records the
  function's class.
- **Strings** - a string record (`LF_STRING_ID`) holds one string, such as a
  namespace name or a file path.  A long string is split into parts: its
  record also points to a list of other string records (`LF_SUBSTR_LIST`)
  that hold the other parts.
- **Build information** - compiler executable, working directory, source file,
  output PDB, and the full command line.
- **Where a type was declared** - the source file and line of a class or
  struct definition.

### Module Streams

Module streams contain the debug information for individual modules (object
files). Various debug sections are specified using identifiers - e.g. symbols
or line information or file info. The line information is in C13 sections
(C11 sections are obsolete). C13 sections are split into subsections, most
importantly Checksums and Lines. The Checksums subsection references the
String Table to provide the source files that belong to the module, while the
Lines subsection maps addresses to source lines (analogous to `.debug_line` in
DWARF).

### Symbol Record Stream / GSI / PSGSI

The Symbol Record Stream (referenced by the DBI header) contains all global
symbol records - procedures and global data, the file-static data that the
publics never mention, the cross-reference records the GSI indexes, and the
public symbols themselves.

The PSGSI (Public Symbol Index) stream is PDB's equivalent of the ELF symbol
table (`.symtab`/`.dynsym`) - it contains a hash table whose hash records point
into the Symbol Record Stream to locate the public symbols stored there.
The stream also carries an address-sorted map of the same publics.  The reader
ignores that map and iterates the hash records instead, because building
minimal symbols needs to visit every public exactly once and does not care
about their order.

#### How the minimal symbol table is built

Minimal symbols are the address-to-name table GDB falls back on when it has no
full symbol - `info symbol`, `x/` and the names annotating disassembly all come
from here.  Building it needs both streams above, and takes three passes.

First the reader walks the symbol record stream and notes, for every global and
file-static *data* object, its plain source-level name and the section it lives
in, keyed by address.

Then it walks the publics hash table.  Each public supplies an address, a
decorated name, and a flag saying whether it is code or data, which decides
whether the minimal symbol is a text or a data one.  Two things happen per
entry:

- The decorated name is filed under that address.  It is the only place a
  linkage name exists in the file, and other parts of the reader attach it to a
  full symbol later.
- For a data address, the plain name from the first pass is preferred over the
  decorated one - with no MSVC demangler, the decorated form is what the user
  would otherwise be shown.

Finally, every data object seen in the first pass that no public covered is
recorded on its own, as file-local data, or file-local bss when its section
says so.  This last pass is what makes file statics visible at all: publics
describe only what the linker exported, so a `static` object has none, and
without this its address resolves to whichever exported symbol happens to
precede it, and `info symbol`, `x/` and disassembly near a static name the
wrong symbol.

If the publics index stream is absent, no minimal symbols are built.

The GSI (Global Symbol Index) stream is a hash table for O(1) name to symbol
lookup similar to DWARF's .debug_names. It indexes cross-reference records
(S_PROCREF, S_LPROCREF, S_DATAREF) that point into module streams - each
reference carries module index and offset, telling the reader which module
contains the full symbol definition.

## PDB Discovery

The PDB is looked for in this order: next to the EXE under the base name the
RSDS record of the executable's debug directory gives, next to the EXE under
the EXE's own name with `.pdb` for its extension, in each entry of GDB's
`debug-file-directory` (`set debug-file-directory`), at the full path the
RSDS record gives, then in the directories `_NT_ALT_SYMBOL_PATH` and
`_NT_SYMBOL_PATH` name and, on Windows, those of the registry's
`SymbolSearchPath`.

TODO: Download PDBs from the symbol servers that `SRV*` entries name, as
Windows debuggers do for the system DLLs.

TODO: Search the local symbol stores that debuggers fill from a symbol
server: `<store>/<pdb>/<GUID><age>/<pdb>`, for plain `_NT_SYMBOL_PATH`
directories and the local directories of `SRV*` and `CACHE*` entries.

A network path (`\\host\share\...`) or device path recorded in the RSDS
record is not opened: opening it from an untrusted executable would make
Windows send the user's credentials to that host. Nor is a recorded path
that is not absolute on the host GDB runs on.

### Path Conversion (MSYS2)

PDBs produced under MSYS2 can have Linux-style paths which are converted into
Windows-style paths before storing them in symtab line tables, so that GDB
can load them. This either requires prepending the MSYS2 root
(e.g. /home/PATH -> C:/msys2/home/PATH) or converting drive information
(e.g. /c/PATH -> C:/PATH).

The MSYS2 root must be specified using the MSYS2_ROOT environment variable.

## Maintenance Commands

`pdb-loaded-files` takes no arguments.  `pdb-streams` accepts
`path=<pdb-path>` and `blocks=on|off`, `pdb-types`
accepts `path=` and `kind=`, and the others
accept `path=` and `modi=N` to select a specific PDB / module.  If omitted,
the default (main program) PDB and all modules are used.  An unknown
argument, a PDB that is not loaded or a module that is not there is an error.

| Command                            | What it shows                                             |
|------------------------------------|-----------------------------------------------------------|
| `maintenance info pdb-loaded-files`| Paths of the PDB files GDB read                           |
| `maintenance info pdb-streams`     | MSF block geometry, PDB Info header (version, signature,  |
|                                    | age, GUID), named streams, DBI symbol stream numbers and  |
|                                    | stream sizes; `blocks=on` adds each stream's MSF blocks   |
| `maintenance info pdb-modules`     | Modules with stream numbers, file counts and the byte     |
|                                    | sizes of their symbol, C11 and C13 parts                  |
| `maintenance info pdb-files`       | Source files per module (DBI File Info substream)         |
| `maintenance info pdb-files-c13`   | Source files per module (C13 checksums), with checksum    |
|                                    | type (MD5/SHA-1/SHA-256) and hash values                  |
| `maintenance info pdb-lines`       | C13 line info: section:offset ranges and line mappings    |
| `maintenance info pdb-symbols`     | Raw CodeView symbol records from module streams           |
| `maintenance info pdb-sym-records` | Records from the global Symbol Record Stream              |
| `maintenance info pdb-gsi`         | GSI (Global Symbol Index) hash table dump                 |
| `maintenance info pdb-psi`         | PSGSI (Public Symbol Index) hash table dump, address map  |
| `maintenance info pdb-locations`   | Variable location batons (ranges, register/offset, gaps); |
|                                    | optional `modi=N`, `symbol=NAME` and `pc=ADDR` filters    |
| `maintenance info pdb-types`       | TPI type records from the PDB                             |

## GDB Integration and Initialization Order

`coff_reader::symfile_read()` reads DWARF first, then looks for a separate
debug file, and calls `pdb_initialize_objfile()` only for an executable that
has neither.  lld-link writes a PDB for every link with `-debug`, so a DWARF
build names one too; it holds only the C runtime's CodeView, which is why a
separate debug file comes first.  `pdb_initialize_objfile()` returns true
only when it loaded the PDB that the executable's RSDS record names.  An
RSDS record with an empty path, as lld-link `/build-id` writes, names none.
A missing, mismatched or malformed PDB returns false, and GDB reads no debug
information.  When PDB support is not compiled in, a stub returns false.

Initialization then loads the PDB in this order:

1. Map the PDB file read-only, validate the MSF magic and header, and read
   the stream directory (which maps every stream to its blocks).
2. Read the PDB Info stream, validate its GUID/age against the EXE's RSDS
   record, and load the `/names` string table.  A mismatch aborts the load:
   symbol offsets, line tables and type indices are all keyed to the exact
   build that produced the EXE, so a PDB from another build cannot be used
   at all.  Aborting also discards the `pdb_per_objfile` that steps 1-2 had
   already attached to the objfile, so the refused file is not left behind
   for `maint info pdb-loaded-files` and the other maintenance commands to
   report as loaded.
3. Parse the DBI stream: module headers and the stream indices for the symbol,
   GSI and PSGSI streams.
4. Index the TPI (types) and IPI (ids) streams.  Records are indexed but not
   resolved; a type is built the first time a symbol references it.
5. Read PE section addresses from BFD, used to relocate section:offset pairs
   into real addresses.
6. Build minimal symbols from the public symbol stream.
7. Expand every module (`pdb_expand_all_modules()`) into a compunit.

A malformed PDB that fails a check in steps 1-5 or 7 is dropped as a
mismatched one is, with the error shown as a warning.  The `/names` stream
and the DBI File Info substream only name source files, so a malformed one
is reported and costs the file names, not the PDB.  A malformed public
symbol stream in step 6 is not: a warning names the fault, and the PDB
loads without some or all of its minimal symbols.  A module whose stream is
malformed loses its own symbols and lines only, and is skipped with a
warning.  Counts and sizes read from the file are checked against the
bytes that hold them in 64-bit arithmetic, a stream cannot have more
blocks than the file, and a chain of types that refer to one another
stops at a depth of 1000 with an unsupported type.

## Build & Configuration

- `gdb/configure.ac` / `gdb/configure` - PDB support is built when any Windows
  target is configured or when `--enable-targets=all` is used.  Can be forced
  with `--enable-gdb-pdb-support=yes` or disabled with `=no`.  Defines
  `PDB_FORMAT_AVAILABLE`.
- `gdb/Makefile.in` - adds `pdb` subdir; defines `PDB_SRCS` / `PDB_OBS`,
  which hold the whole reader and are built only with it.
- `gdb/config.in` - `PDB_FORMAT_AVAILABLE` macro.  Without it, `pdb.h`
  defines `pdb_initialize_objfile` as an inline function that loads no
  PDB, as `dwarf2/public.h` does for DWARF.

## Supported

- The PDB that the executable's RSDS debug record names, found next to the
  executable under that name, as `<executable>.pdb`, or at the recorded
  path.  A PDB whose GUID differs from the executable's, or whose age is
  lower, is refused, and nothing is read from it.  An executable with
  DWARF is read as DWARF, and the PDB it names is not read.
- Minimal symbols from the public symbols (`S_PUB32`).  A data object is
  named by the source name of its global record.
- Line tables (`DEBUG_S_LINES`, `DEBUG_S_FILECHKSMS`), for breakpoints by
  line, stepping and `list`.  MSYS2 paths are converted to Windows paths.
- Functions (`S_GPROC32`, `S_LPROC32`, `S_THUNK32`) with their address
  ranges, and function types built from built-in types (`LF_PROCEDURE`,
  `LF_ARGLIST`).
- `maintenance info pdb-loaded-files`.
- The PDB is also looked for in each `debug-file-directory` entry, in the
  directories that `_NT_ALT_SYMBOL_PATH` and `_NT_SYMBOL_PATH` list, and on a
  Windows host in the `SymbolSearchPath` registry value.  Symbol server
  entries are skipped.
- `maintenance info pdb-streams`, `pdb-modules`, `pdb-files`,
  `pdb-files-c13` and `pdb-lines`.
- Pointers, references and pointers to members (`LF_POINTER`), `const` and
  `volatile` (`LF_MODIFIER`), arrays (`LF_ARRAY`) and bit-fields
  (`LF_BITFIELD`).  `maintenance info pdb-types`.
- The IPI stream: a procedure recorded by id (`S_GPROC32_ID`,
  `S_LPROC32_ID`) takes its type from `LF_FUNC_ID` or `LF_MFUNC_ID`; when
  the IPI has no record for its id, its type is lost and shows as `void`.
  lld-link writes `S_GPROC32`/`S_LPROC32` with the signature in the PDB
  for the `_ID` records clang-cl and cl put in an object.  A module's
  compunit is named after its source file (`LF_BUILDINFO`) and records the
  compiler
  (`S_COMPILE2`, `S_COMPILE3`).
- Locals and parameters (`S_LOCAL`) at the locations their ranges give
  (`S_DEFRANGE_REGISTER`, `S_DEFRANGE_REGISTER_REL`,
  `S_DEFRANGE_FRAMEPOINTER_REL`, `S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE`),
  with the frame base from `S_FRAMEPROC`, and lexical blocks (`S_BLOCK32`).
  A variable the optimizer splits into its members
  (`S_DEFRANGE_SUBFIELD_REGISTER`, or `S_DEFRANGE_REGISTER_REL` with the
  spilled-member flag) shows as optimized out.
  The line table marks where each function's prologue ends.
  `maintenance info pdb-locations`.
- `maintenance info pdb-symbols`, `pdb-sym-records` and `pdb-psi`.
- Global and file-static variables (`S_GDATA32`, `S_LDATA32`), constants
  (`S_CONSTANT`) and thread-local variables (`S_GTHREAD32`, `S_LTHREAD32`).
  File-static data and functions get minimal symbols, and an undecorated
  public naming a data object differently is an alias of it.  A global
  variable goes into the compunit of the module that contributed the bytes
  at its address; constants, global typedefs and common data the linker
  allocates have no module and go into `<pdb-globals>`.
  `maintenance info pdb-gsi`.
- Variables relative to a register (`S_REGREL32`) or held in one
  (`S_REGISTER`), and labels (`S_LABEL32`).

## Memory Allocations

Most of the allocations use the objfile obstack.

The TPI and IPI index ranges are checked before anything is allocated for
them: they must start at 0x1000, be ordered, and hold no more records than
their record bytes can.

Non-obstack allocations:

- `pdb_per_objfile` - registered via `registry<objfile>::key`, deleted
  with the objfile.
- `buildsym_compunit` - a local of the function building a compunit, such
  as `pdb_build_module()`.
- Streams are copied out of the file mapping into `gdb::byte_vector`s by
  `read_stream()`.  The ones kept for the
  objfile's lifetime live in `pdb_per_objfile` (`info_data`, `names_data`,
  `dbi_data`, `sym_record_data`); the others, such as a module's stream, are
  freed when the reading function returns.

**Memory-mapped:**
- The whole PDB file is mapped read-only for the objfile's lifetime
  (`pdb_map_file`) as soon as it is opened; the MSF magic, the SuperBlock,
  the stream directory and every stream are read from the mapping.
  `pdb_stream_bytes()` returns a pointer into the mapping
  when the requested range lies inside one MSF block, and gathers into a
  caller-supplied scratch buffer only when it crosses a block boundary.
  Only a regular file is mapped, with the size its handle reports, and the
  file's handles are closed once it is mapped.  On Windows the file is
  opened with `FILE_SHARE_DELETE`, so lld can still replace the PDB while
  GDB has it mapped; with a plain `fopen` lld failed to write it
  ("Stream Error").  It is also shared for writing, as `fopen` shares it.
  On a POSIX host another process can truncate a mapped file, and GDB then
  faults (SIGBUS) on a read past the new end.

## Source Files and What They Do

### `pdb.h` and `pdb-internal.h` - Interfaces and Data Structures

`pdb.h` declares the entry point the COFF reader calls.  `pdb-internal.h`
holds the types, constants and prototypes shared by the reader's files.  One
context object per objfile holds everything read from the file - stream
layout, module list, section addresses, the type and symbol indexes - and
dies with the objfile.  It also holds one record per module and the type
stream with its cache.  A local's location ranges are kept with its symbol,
on the objfile obstack.

### `pdb.c` - MSF Parsing, Stream Assembly, Module Expansion

The orchestrator: file I/O, block assembly, stream parsing, and turning a
module into something GDB can use.  It is the entry point the COFF reader
calls, and it drives the other readers in the order listed above.

Serving stream bytes is its job too.  A range inside a single block is handed
out as a pointer into the mapped file; only a range crossing a block boundary
is copied.

Expanding a module produces a compilation unit with its line table and block
tree.  These details are easy to get wrong and are handled here:

- **Where a breakpoint on a function lands.**  Procedures are scanned for the
  end of their prologue before lines are read, so the line table can mark the
  entry past the parameter stores.  When the record does not say where the
  prologue ends, it is inferred from where the parameters become live, or from
  the frame description for a procedure that sets nothing up.
- **Line ordering across files.**  Rows are collected and sorted by address
  before being handed over, so a run of lines from one file is closed where
  another file's code begins - which happens whenever a header is inlined.
  At one address an end marker goes first, since buildsym drops the rows at
  an end marker's address: Microsoft cl can list a procedure's line block
  before the block that ends where the procedure starts.
- **Primary file.**  The compilation unit is named after the module's source
  file (from `LF_BUILDINFO`), as a DWARF CU is named after its source file,
  so no file table is named after the `.obj`.
- **Modules with no code.**  A module whose DBI record has no section
  contribution (it declares only data, constants or types) is still read
  when it has a symbol stream.  Its compilation unit gets an empty address
  range, so it never claims a PC, and is dropped if it holds procedures,
  which cannot be placed without a range, or no file or global symbols.
  A module without a symbol stream (an object compiled without debug info)
  gets no compilation unit, as DWARF gives such
  an object no CU; a PC in its code has no symbol table.  Nor does a module
  that has code but declares nothing and has no lines: lld's `Import:DLL`
  modules describe their import thunks only with `S_THUNK32`, and a
  compilation unit over a thunk would hide its minimal symbol from
  `info functions`.

What GDB gets from all this is a compilation unit per module tagged as
`CodeView`, the usual block tree and the hooks GDB calls to look symbols up.
Every module is expanded when the PDB is loaded.

### `pdb-read-types.c` - TPI Stream Parsing & Type Resolution

Reads the TPI stream header, builds an indexed array of `pdb_tpi_type` records
(pointers into the file mapping, or into a copy for a record that crosses
an MSF block), and resolves type
indices to GDB `struct type` on demand with caching.

`pdb_read_tpi_stream()` is the entry point: it indexes every record without
resolving it.  `pdb_tpi_resolve_type()` is the on-demand resolver - it builds
and caches a `struct type` the first time a symbol references an index,
dispatching per leaf kind (pointer, array, ...).

### `pdb-read-symbols.c` - CodeView Symbol Parsing & Location Handling

Parses CodeView symbol records from module streams and the global symbol record
stream. Creates GDB symbols with resolved types and locations.

`pdb_parse_symbols()` is the per-module entry point; `pdb_load_global_syms()`
adds globals and constants and `pdb_build_minsyms()` builds minimal symbols
from public symbols.  At runtime `pdb_loclist_read_variable()` serves a
variable's value through GDB's `symbol_computed_ops`.

The `pdb_sym` wrapper structs are stack-allocated during parsing - they
exist only long enough to extract fields from the raw record and call
`create_gdb_sym()`, which creates the obstack-allocated GDB symbol.

### `pdb-read-sepcode.c` - Separated Code

Reads a module's `S_SEPCODE` records, the regions of a procedure's code that
the compiler placed away from the rest of its body.  A record follows the
S_END of its procedure, so `pdb_sepcode_table::collect()` reads them before
the module's other records.  `separated_ranges()` gives a procedure's
regions as PC ranges for its block, and `code_origins()` the bases that its
inline sites measure code offsets from: the procedure, then each region.

### `pdb-path.c` - PDB File Discovery

Searches for the PDB file using multiple strategies in priority order:

1. RSDS basename in the EXE directory
2. `<exe-name>.pdb` next to the executable
3. Each entry in `debug-file-directory`: `<dir>/<pdb-basename>`
4. Full RSDS embedded path
5. `_NT_ALT_SYMBOL_PATH` / `_NT_SYMBOL_PATH` (semicolon-separated;
   `SRV*`/`SYMSRV*`/`CACHE*` entries are skipped: symbol servers are not
   supported)
6. Windows registry `Software\Microsoft\VisualStudio\MSPDB\SymbolSearchPath`
   (HKCU then HKLM)

Also contains `pdb_read_rsds_info()` which reads the RSDS debug directory
entry from the PE executable to extract GUID, age, and PDB path, and
`pdb_convert_path()`, which converts MSYS2 source paths
(see [Path Conversion](#path-conversion-msys2)).

### `pdb-cmd.c` - Diagnostic / Introspection Commands

Registers all `maintenance info pdb-*` commands (listed under
[Maintenance Commands](#maintenance-commands)), with their arguments.
