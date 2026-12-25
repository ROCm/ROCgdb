# gdb.pdb - the PDB reader test suite

Tests for GDB's Microsoft PDB debug-format reader (`gdb/pdb/`). Tests build
their programs during the test, with the selected DejaGnu board or with
Microsoft cl. Generated files stay in the individual test's output
directory, not the source tree.

No executable/PDB pairs or batch/shell rebuild utilities are stored here.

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
without a compiler: `maint selftest pdb-` runs them, and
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
installation with the C++ tools. `lld-link` is looked for in `LLVM_BIN`,
`HIP_SDK` and `HIP_PATH`, in the LLVM and ROCm installations, then on
`PATH`. With no cl the cl leg is unsupported, as is an `lld-link` leg with
no `lld-link`; a cl build that fails is untested. These legs catch a cl
release that records something the other tests do not cover, and what link
writes differently from lld-link.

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

The tests include source-compiled sessions and PDB discovery/identity
checks.

## 1.1 Compiled-fixture tests

Every compiled test uses `pdb_prepare_for_testing` with the selected board.

| Test | Loads | Named source | Inferior | Covers |
|---|---|---|---|---|
| [`pdb-load.exp`](pdb-load.exp) | built at test time | `pdb-test.cpp` | no | A program the run's compiler built gets its PDB loaded |
| [`pdb-simple-info.exp`](pdb-simple-info.exp) | built at test time | `pdb-test.cpp` | yes | End-to-end session: breakpoints, `info sources/functions/line`, `backtrace`, `list`, stepping, `finish`, function types, public symbols |
| [`pdb-publics.exp`](pdb-publics.exp) | built at test time, also with Microsoft cl | `pdb-publics.cpp` | no | Public symbols as minimal symbols: `main` is found by its address and section, the C++ global `g_counter` by its source name rather than its decorated public name, and a function called through an import thunk is a trampoline |
| [`pdb-readnever.exp`](pdb-readnever.exp) | built at test time | `pdb-test.cpp` | no | `symbol-file -readnever` still loads the PDB for its public symbols, so `main` is a minimal symbol, but reads no symbol table |
| [`pdb-bss-tail.exp`](pdb-bss-tail.exp) | built at test time | `pdb-bss-tail.c` | no | A global in the uninitialized tail of `.data`, past the bytes `.data` has in the file, as lld links `.bss`, still gets the minimal symbol of its public |
| [`pdb-i386.exp`](pdb-i386.exp) | built at test time (clang-cl i686, lld-link, no CRT) | `pdb-i386.c` | no | The PDB of an i386 image is refused with a warning; only x86-64 is read |
| [`pdb-lines.exp`](pdb-lines.exp) | built at test time with `/Gy`, by the board and by Microsoft cl and link | `pdb-lines.c` | no | Line tables of functions that each have a section contribution of their own: a source line maps to its code and a function's address to its line, a line breakpoint and `list` |

## 1.2 Which PDB gets loaded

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
| [`lib-pdb.exp`](../lib/lib-pdb.exp) | Shared support probe, the compiled-test helper and the Microsoft cl builds |

Reader-side documentation lives in `gdb/pdb/README.md` (stream layout, init
order, supported records).

---

# 3. Adding a compiled fixture

Add source files and an `.exp` using `standard_testfile` and
`pdb_prepare_for_testing`, as "Per-test compiler options" above says. Supply
all translation units as a source list. Choose the optimization level in
the test; the run's compiler and `gdb_compile` supply the default debug and
link flags.
Each consumer builds its own output, even when sources are shared.

Use source markers with `gdb_get_line_number` for line-dependent assertions.
Changes to shared sources still require running their consumers: statement
ordering, variable lifetimes and inlining affect the expected stops and values.
