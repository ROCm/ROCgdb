# gdb.pdb - the PDB reader test suite

Tests for GDB's Microsoft PDB debug-format reader (`gdb/pdb/`). Source-compiled
tests use the compiler the run names. YAML tests generate their PDBs at test
time using `llvm-pdbutil`, `llvm-readobj` and `python3`. Generated files stay in
the individual test's output directory, not the source tree.

No executable/PDB pairs or batch/shell rebuild utilities are stored here.

Two kinds of input:

- **Compiled** - matching executable/debug-info pairs, built by the selected
  compiler during the test.
- **YAML** - PDBs *assembled* from hand-written CodeView records by
  `llvm-pdbutil yaml2pdb`, not compiled from source. These test the reader
  against authored records, including unusual and malformed inputs independent
  of compiler emission choices. They copy a companion PE that is built once
  per run from `pdb-yaml-stub.c`. The YAML sources are committed;
  generated PDBs and executables are not. Synthetic symbols do not describe
  the stub's machine code, so these tests provide load-only coverage.

## Running

```bash
cd build/gdb/testsuite
R=C:/AMD/ROCm/7.2
runtest --tool gdb \
  CC_FOR_TARGET="$R/bin/clang.exe -resource-dir=$R/bin/lib/clang/21 -fstack-protector-strong" \
  CXX_FOR_TARGET="$R/bin/clang++.exe -resource-dir=$R/bin/lib/clang/21 -fstack-protector-strong" \
  LDFLAGS_FOR_TARGET=-fuse-ld=lld WINDOWS_DEBUG_FORMAT=pdb 'gdb.pdb/*.exp'
```

Any clang that targets `x86_64-pc-windows-msvc` will do; add
`--target=x86_64-pc-windows-msvc` to one that does not by default.
`-resource-dir` is needed with the HIP SDK's clang, whose built-in
resource directory lacks the `clang_rt` libraries. Without
`WINDOWS_DEBUG_FORMAT=pdb` the gdb.pdb tests are unsupported; see
`WINDOWS_DEBUG_FORMAT` in `gdb/testsuite/README`. Do not pass `GDB=`
without `GDB_DATA_DIRECTORY`: GDB then runs without its data directory.

Tests that need `--readnow` coverage add it themselves.

### Selftests

The reader's format checks also run as GDB selftests, on any host and
without a compiler or `llvm-pdbutil`: `maint selftest pdb-` runs them, and
`gdb.gdb/unittest.exp` runs them with the rest of the selftests. They build
small PDBs, records and paths in memory and check each rule the reader
applies to the sizes, counts and names it reads from them. A `.exp` here
checks what a selftest cannot: that GDB keeps running when a PDB is
rejected, and what loading prints.

### Per-test compiler options

The run's compiler supplies the debug format. Each `.exp`
chooses the optimization level required by its source and assertions
(`optimize=-O0` or `optimize=-O2`) in the options it passes to
`pdb_prepare_for_testing`, which builds with `prepare_for_testing` and checks
that GDB loaded the generated PDB. Use distinct output names if a single test
deliberately builds more than one variant.

Failure to compile or to load the generated PDB returns nonzero and must stop
the caller. Merely having PDB support in GDB is not enough: a run whose
compiler writes DWARF does not exercise these compiled PDB tests.
`gdb_compile` translates the GCC options that `clang` and `lld-link` do not
take for the MSVC target (`msvc_abi_compile_args` in `lib/gdb.exp`); it
never chooses an optimization level itself.

### Microsoft cl builds

Some tests also build their program with Microsoft cl, through
`pdb_cl_prepare_for_testing`: cl compiles with `/Z7` and the optimization the
test names, and LLVM's `lld-link` or Microsoft `link` links. cl and
link run in the environment that Visual Studio's `vcvars64.bat` sets up.
`PDB_VCVARS` names that script; without it `vswhere` finds the newest
installation with the C++ tools. `lld-link` is looked for where
`llvm-pdbutil` is: in `LLVM_BIN`, `HIP_SDK` and `HIP_PATH`, in the LLVM and
ROCm installations, then on `PATH`. With no cl the cl leg is unsupported, as
is an `lld-link` leg with no `lld-link`; a cl build that fails is untested.
These legs catch a cl release that records something the YAML fixtures do not
author, and what link writes differently from lld-link.

### MSVC ABI choices and known gaps

`gdb_compile` makes these choices for the shared `gdb.base`/`gdb.cp` tests:

- A C++ compile that names no standard is built as C++17, GCC's default
  (clang defaults to C++14 for the MSVC target).
- `-std=c++98/03/11` is compiled as C++14, because the MSVC STL headers
  need it.  A source that relies on C++03 itself, such as `casts03.cc`
  naming a function `decltype`, no longer compiles.
- A C source in a C++ build is compiled as C++, as `g++` does.  The
  `-x LANG` option that `gdb_compile` adds for such a source applies to
  the sources only, not to the objects linked in after them.
- Code is compiled with a stack protector, as cl and clang-cl do by
  default (`/GS`), when the run's `CC_FOR_TARGET` and `CXX_FOR_TARGET`
  pass `-fstack-protector-strong`, as the example above does.
- GNU ld's options are dropped (`-Wl,--...`, `-Wl,-z,...`, `-Wl,-B...`,
  `-Wl,-T...`, `-Wl,-soname`, `-Wl,-rpath`), except `--build-id`, which
  becomes lld-link's `-build-id`, and `--gc-sections`, which becomes
  `-opt:ref`.
- `-Wl,-e,SYMBOL` is dropped: the CRT startup must stay the entry point,
  since it pulls in the C runtime.
- `-nostdlib` links without default libraries and with `_start` as the
  entry point, as GNU ld does.
- Options that a command does not use are accepted, as GCC accepts them
  (`-Wno-unused-command-line-argument`).

Not done yet:

- `gdb.base/tailcall-msym.exp` adds ELF `.type` and `.size` directives to
  the assembly it compiles, which the COFF assembler rejects; the test
  already skips Cygwin.
- `nopie` is ignored, so every image loads at a random address.  Tests that
  read an address before `run` and expect it afterwards fail
  (`gdb.base/maint-info-inline-frames-and-blocks.exp`).  lld's
  `-dynamicbase:no` is the candidate; it has not been tested here.
- A test that declares its own `printf` (`gdb.cp/virtfunc.exp`) links only
  with `legacy_stdio_definitions.lib`, which `gdb_compile` does not add.
- Objects compiled with `debug` and then linked without it lose their
  CodeView: lld writes a PDB only for `-debug`, and `gdb_compile` adds only
  `-debug:symtab` (`gdb.cp/infcall-nodebug-c-d1.exp`, `c++-d1`,
  `gdb.base/break-on-linker-gcd-function.exp`).  DWARF sections survive such
  a link.  The link should get `-debug` when an input object carries
  CodeView.
- Windows will not replace an image GDB holds, so `gdb_compile` exits GDB
  before relinking.  A test that recompiles and keeps using the session
  then talks to a closed spawn (`gdb.base/cached-source-file.exp`).

Testsuite library and tests (not `gdb_compile`):

- Many tests expect `Breakpoint N, ...` right after `Continuing.`; a Windows
  process has runtime worker threads, so GDB prints `[New Thread ...]` and
  `Thread 1 hit Breakpoint N, ...` (`gdb.cp/ovldbreak.exp`,
  `gdb.base/infcall-failure.exp`, `func-ptrs.exp`).  `gdb_continue_to_end`
  already allows `[Thread ... exited]` lines for `*-*-mingw*`; individual
  patterns do not.
- Tests that need GCC's `__GNUC__` attributes (`gdb.opt/inline-bt.exp`,
  `inline-break.exp`) or GCC location views (`gdb.opt/empty-inline*.exp`)
  run under clang and fail; they should report UNSUPPORTED.

---

# 1. Tests

The tests include source-compiled sessions, YAML-authored records and
PDB discovery/identity checks. A test that sets a breakpoint with
`break FILE:LINE` and does not `run` the program checks linespec resolution,
not execution.

## 1.1 Compiled-fixture tests

Every compiled test uses `pdb_prepare_for_testing` with the run's compiler,
and the Microsoft cl legs `pdb_cl_prepare_for_testing`. The exception is
`pdb-separate-debug`, which builds with `build_executable`, because it
moves the DWARF to a separate file before GDB loads the program.

| Test | Loads | Named source | Inferior | Covers |
|---|---|---|---|---|
| [`pdb-load.exp`](pdb-load.exp) | built at test time | `pdb-test.cpp` | no | A program the run's compiler built gets its PDB loaded |
| [`pdb-simple-info.exp`](pdb-simple-info.exp) | built at test time | `pdb-test.cpp` | yes | End-to-end session: breakpoints, `info sources/functions/variables/frame/args/locals`, stepping, `finish`, `set variable`, shadowed constants |
| [`pdb-publics.exp`](pdb-publics.exp) | built at test time, also with Microsoft cl | `pdb-publics.cpp` | no | Public symbols as minimal symbols: `main` is found by its address and section, the C++ global `g_counter` by its source name rather than its decorated public name, and a function called through an import thunk is a trampoline |
| [`pdb-readnever.exp`](pdb-readnever.exp) | built at test time | `pdb-test.cpp` | no | `symbol-file -readnever` still loads the PDB for its public symbols, so `main` is a minimal symbol, but reads no symbol table |
| [`pdb-bss-tail.exp`](pdb-bss-tail.exp) | built at test time | `pdb-bss-tail.c` | no | A global in the uninitialized tail of `.data`, past the bytes `.data` has in the file, as lld links `.bss`, still gets the minimal symbol of its public |
| [`pdb-i386.exp`](pdb-i386.exp) | built at test time (clang-cl i686, lld-link, no CRT) | `pdb-i386.c` | no | The PDB of an i386 image is refused with a warning; only x86-64 is read |
| [`pdb-lines.exp`](pdb-lines.exp) | built at test time with `/Gy` (`-ffunction-sections` for clang), by clang and by Microsoft cl and link | `pdb-lines.c` | no | Line tables of functions that each have a section contribution of their own: a source line maps to its code and a function's address to its line, a line breakpoint and `list` |
| [`pdb-prologue.exp`](pdb-prologue.exp) | built at test time | `pdb-prologue.c` | yes | A breakpoint on a one-line function lands where its parameters become readable, without `DbgStart`. Also built with cl, linked with lld-link and with link: the prologue ends at `DbgStart` |
| [`pdb-info-cmd.exp`](pdb-info-cmd.exp) | built at test time | `pdb-test.cpp` | no | `maint info pdb-gsi`: header, hash records and selected linker-produced symbols, captured from the test's GDB session |
| [`pdb-restrict.exp`](pdb-restrict.exp) | built at test time | `pdb-restrict.c` | no | `restrict` and `const restrict` pointers, an unqualified pointer and a restrict parameter |
| [`pdb-noreturn.exp`](pdb-noreturn.exp) | built at test time | `pdb-noreturn.c` | yes | `CV_PFLAG_NEVER` makes `finish` ask before leaving a noreturn function but not one sharing its signature; near C calling convention |
| [`pdb-tls.exp`](pdb-tls.exp) | built at test time | `pdb-tls.c` | yes | `S_GTHREAD32` / `S_LTHREAD32` read per thread: worker and main thread see their own copies; no thread before `run` |
| [`pdb-module-globals.exp`](pdb-module-globals.exp) | built at test time | `pdb-module-globals-a.c`, `pdb-module-globals-b.c` | yes | Initialized, read-only, zero-initialized and thread-local globals are listed by `info variables` under the file that defines them, found by a file-qualified name and read; a C tentative definition that Microsoft cl makes common data stays in `<pdb-globals>`. Also built with cl, linked with lld-link and with link |

## 1.2 Overlap between compiled and YAML fixtures

These tests overlap in reader behavior, but retain different record provenance
and assertions. Synthetic records do not establish what the selected compiler
emitted.
Overlap alone does not justify deleting a compiled test.

| Compiled test | Related YAML test | Distinction |
|---|---|---|
| [`pdb-info-cmd.exp`](pdb-info-cmd.exp) | [`pdb-yaml-globals.exp`](pdb-yaml-globals.exp) | Both dump `maint info pdb-gsi`. The YAML fixture's hash table is injected (section 3.4) so every record and offset is known exactly; the compiled one shows what a real linker produced |

Load-only coverage and compiler provenance are separate properties.

## 1.3 YAML-fixture tests

Each test calls `pdb_prepare_yaml` to assemble its committed
`pdb-yaml-<name>.in.yaml` into `pdb-yaml-stub.pdb` in its own output directory.
The raw-symbol test generates the shared fixture sources it needs.
The helper reuses `pdb_llvm_pdbutil` for tool discovery and applies
the section-contribution and optional globals-stream patchers.
Each test copies the companion PE built once per run from
[`pdb-yaml-stub.c`](pdb-yaml-stub.c) and loads it with the freshly generated
`pdb-yaml-stub.pdb`. No synthetic fixture starts an inferior; its symbols do
not describe the stub's code.

| Test | Fixture | Covers |
|---|---|---|
| [`pdb-yaml-symbols.exp`](pdb-yaml-symbols.exp) | `pdb-yaml-symbols` | Module symbol records the fixture carries (procs, `S_FRAMEPROC`, `S_REGREL32`, `S_REGISTER`, `S_LOCAL` with four defrange forms, `S_BLOCK32`, `S_LABEL32`, `S_THUNK32`, `S_CONSTANT`, `S_UDT`, `S_UNAMESPACE`, `S_PUB32`): what GDB builds from the ones the reader supports; the label's value |
| [`pdb-yaml-defrange.exp`](pdb-yaml-defrange.exp) | `pdb-yaml-defrange` | Defrange gaps in all three ranged forms, and locals described by several overlapping or disjoint ranges. Checked through `maint info pdb-locations` (the built location baton) and `info scope` |
| [`pdb-yaml-scopes.exp`](pdb-yaml-scopes.exp) | `pdb-yaml-scopes` | The scope each local lands in: two sibling `S_BLOCK32` blocks, and an `S_INLINESITE` without code ranges, whose `S_INLINESITE_END` closes only its own scope. Checked through `info scope` |
| [`pdb-yaml-skipscope.exp`](pdb-yaml-skipscope.exp) | `pdb-yaml-skipscope` | A procedure the reader skips still opens a scope, so its `S_END` does not close the procedure that encloses it |
| [`pdb-yaml-dbgstart.exp`](pdb-yaml-dbgstart.exp) | `pdb-yaml-dbgstart` | A procedure whose `DbgStart` is set, as cl writes it, and with one line row: the line table gets a prologue-end row at `DbgStart`, where a breakpoint on the procedure lands |
| [`pdb-yaml-prologue.exp`](pdb-yaml-prologue.exp) | `pdb-yaml-prologue` | Procedures with `DbgStart` 0, as clang-cl writes them, each with one line row: the prologue end comes from where every parameter's first `S_DEFRANGE_*` record starts. A parameter `S_LOCAL` without `S_DEFRANGE_*` records is skipped, a non-parameter local ends the parameters, registers from the entry flag the entry row, as does an empty frame without parameters; differing starts, no ranges, or a frame without parameters give no prologue-end row. Checked through `maint info line-table` and `break` |
| [`pdb-yaml-staticrange.exp`](pdb-yaml-staticrange.exp) | `pdb-yaml-staticrange` | A file-static procedure that an `S_LPROCREF` names gets a minimal symbol only when its offset is inside its section |
| [`pdb-yaml-infocmd.exp`](pdb-yaml-infocmd.exp) | `pdb-yaml-infocmd` | The dump commands: `pdb-loaded-files`, `pdb-modules`, `pdb-files`, `pdb-files-c13`, `pdb-lines`, `pdb-symbols`, `pdb-psi` |
| [`pdb-yaml-rawsyms.exp`](pdb-yaml-rawsyms.exp) | `pdb-yaml-symbols` (shared) | `maint info pdb-symbols` against authored bytes: record kind, type index, value and address range for each |
| [`pdb-yaml-globals.exp`](pdb-yaml-globals.exp) | `pdb-yaml-globals` | The globals stream and its GSI hash table, injected after `yaml2pdb` (section 3.4): header constants, populated hash records, `S_GDATA32` / `S_LDATA32` / `S_CONSTANT` reachable both in the dump and in the symbol tables, and `S_UDT` in the dump |

---

## 1.4 Which PDB gets loaded

Where the reader looks for a PDB, and whether it accepts the one it finds,
are checked by the selftests `pdb-find-pdb-file`, `pdb-find-pdb-file-search`,
`pdb-rsds-info` and `pdb-validate-guid`, on PE images and PDBs they build in
memory. The tests below load what a compiler produced.

| Test | Covers |
|---|---|
| [`pdb-cl-load.exp`](pdb-cl-load.exp) | A program Microsoft cl compiled from `pdb-test.cpp` gets its PDB loaded, whether lld-link or Microsoft link wrote it |
| [`pdb-separate-debug.exp`](pdb-separate-debug.exp) | An executable whose DWARF is in a separate debug file, and whose RSDS record names a PDB, is read from the separate debug file: the PDB lld-link writes for a DWARF build holds only the C runtime's CodeView |

---

# 2. Supporting files

| File | Purpose |
|---|---|
| [`pdb-yaml-setsc.py`](pdb-yaml-setsc.py) | Patches a module's DBI module-info section/offset/size in place, so that its procedures are read |
| [`pdb-yaml-addglobals.py`](pdb-yaml-addglobals.py) | Adds the records in a `.globals` specification and their GSI hash table to the generated PDB |
| [`pdb-yaml-stub.c`](pdb-yaml-stub.c) | Source of the companion PE, compiled once per run by `pdb_yaml_shared_stub` |
| [`lib-pdb.exp`](../lib/lib-pdb.exp) | Shared support probe and fixture utilities, and the Microsoft cl builds |

Reader-side documentation lives in `gdb/pdb/README.md` (stream layout, init
order, supported records).

---

# 3. How the YAML fixtures work

## 3.1 Why a companion PE

A standalone `.pdb` cannot be loaded. GDB reaches a PDB through the PE's
CodeView **RSDS** record and validates GUID/age before using it. Each test
copies a stub PE and stamps its generated PDB with the identity read from
that executable. The stub's RSDS names `pdb-yaml-stub.pdb`, so the generated
PDB uses that basename next to the executable.

`pdb_yaml_shared_stub` builds the stub once per run, in the `pdb-yaml-stub`
directory of the gdb.pdb outputs, and reads its GUID/age once: building it
takes longer than the rest of a test's preparation. The RSDS record also
names the PDB by its absolute path, which for the shared stub is in that
directory; the PDB lld wrote there is deleted, so a test whose own PDB is
missing finds none.

The PDB supplies section-relative offsets; GDB combines them with section
addresses from the PE. Address-bearing fixtures use segment 1, the stub's
`.text`; the synthetic functions do not have matching executable bodies.

## 3.2 Regenerating

Running a YAML test regenerates its PDB in that test's output directory.
The companion PE is compiled once per run. The helper reads its GUID/age
with `llvm-readobj`, substitutes the YAML placeholders, runs `yaml2pdb`,
and applies the module-contribution and optional globals
patches.
No separate rebuild script is required. Commit fixture sources, not generated
executables or PDBs.

## 3.3 `yaml2pdb` quirks

- **Check diagnostics as well as status.** The generator treats an `error:`
  diagnostic as failure even if `yaml2pdb` exits successfully.
- **`!Lines` blocks require an explicit `Columns: []`.**
- **A module may carry both a line table and symbol records.** `yaml2pdb`
  preserves `Modi: Records` alongside `!Lines` / `!InlineeLines` /
  `!FileChecksums` — `pdb-yaml-infocmd` does it.

## 3.4 The globals stream: injected, not authored

`yaml2pdb` cannot write it. `MappingTraits<PdbObject>::mapping` has no globals
key, and `yamlToPdb` feeds the GSI builder only through
`GsiBuilder.addPublicSymbols()`, deserializing every `PublicsStream` record as
`PublicSym32` under `cantFail`. Rechecked on LLVM 22.1.0: `pdb2yaml` offers
`--publics-stream` and no globals flag, and `llvm-pdbutil merge` is types-only
(it emits an empty DBI and no globals stream at all).

So the stream is filled in afterwards by
[`pdb-yaml-addglobals.py`](pdb-yaml-addglobals.py). `pdb_prepare_yaml` invokes
it after `yaml2pdb` when a sidecar `<feat>.globals` specification exists.
That specification supplies one record per line.

This is cheap because `yaml2pdb` already emits a correctly shaped *empty* GSI -
a 16-byte header plus 516 bytes of all-zero bucket data (512-byte bitmap, a
4-byte gap, no filled buckets) - and both streams sit well inside their
allocated blocks:

| Stream | Size | Capacity | Slack |
|---|---|---|---|
| Symbol Records | 24 B | 4096 B | 4072 B |
| Global Symbol Hash | 532 B | 4096 B | 3564 B |

So injection only rewrites bytes in place and patches one size field per
stream in the MSF directory. The block map and free page map never change, and
no block-allocation code is needed. `--check` reports the sizes without
writing; the script refuses to run if a fixture ever outgrows its blocks.

The encoding follows `create_globals_stream()` in `ld/pdb.c`, this tree's own
PDB writer. The one trap: a bucket's stored offset is its first record's index
times `0xc`, the size of Microsoft's *in-memory* hash record, not the 8-byte
on-disk one. Using 8 produces a file that still parses.

GDB cannot validate the writer on its own, so check new fixtures with
`llvm-pdbutil dump --globals` as well.

Consequences:

- `pdb-yaml-globals.exp` checks the authored GSI and symbol records;
  `pdb-info-cmd.exp` checks a linker-produced GSI from a test-time build.

The post-processor separates symbol-record insertion from GSI construction.
The global-symbol
pass reads the Symbol Records Stream linearly. The GSI dump additionally
needs hash records referencing that stream, and a valid writer also needs
correct bucket serialization. The patcher refuses
to allocate new blocks; supporting growth beyond the existing capacity would
require MSF directory and allocation-metadata updates. Recheck LLVM's
authoring schema when changing versions.

## 3.5 Adding a YAML fixture

1. Write `pdb-yaml-<name>.in.yaml` using the `__GUID__` / `__AGE__`
   placeholders.
2. Write `pdb-yaml-<name>.exp` calling `pdb_prepare_yaml`. The helper detects
   module symbols from `Modi:` and globals from the optional `.globals` file.
3. Run the test with `WINDOWS_DEBUG_FORMAT=pdb`. Commit the source and test,
   not the generated `.pdb`.

## 3.6 Adding a compiled fixture

Add source files and an `.exp` using `standard_testfile` and
`pdb_prepare_for_testing`, as "Per-test compiler options" above says. Supply
all translation units as a source list. Choose the optimization level in
the test; the run's compiler and `gdb_compile` supply the default debug and
link flags.
Each consumer builds its own output, even when sources are shared.

Use source markers with `gdb_get_line_number` for line-dependent assertions.
Changes to shared sources still require running their consumers: statement
ordering, variable lifetimes and inlining affect the expected stops and values.
