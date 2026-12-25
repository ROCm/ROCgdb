# Changelog for ROCgdb

Full documentation for ROCgdb is available at
[rocm.docs.amd.com/rocgdb](https://rocm.docs.amd.com/projects/ROCgdb/en/latest/index.html)

## ROCgdb-X for ROCm-next

### Added

- Add support for reading Microsoft PDB debug information for Windows
  executables, such as the PDB files clang-cl, lld-link and Microsoft cl
  produce.  For an executable without DWARF, GDB reads the PDB that the
  executable's debug directory names, when its GUID matches, its age is
  at least the executable's and its DBI age, if it has one, is the
  executable's.  GDB also looks for the PDB in the debug-file-directory,
  in the _NT_ALT_SYMBOL_PATH and _NT_SYMBOL_PATH directories and in the
  registry's SymbolSearchPath.  GDB names each compilation unit after its
  source file.  GDB reads its public symbols, line tables,
  functions, types, local and global variables, lexical blocks and
  prologue ends.  The reader is built for Windows targets and with
  --enable-targets=all; the new configure option
  --enable-gdb-pdb-support=yes|no|auto overrides that.
  "set debug pdb-read" reports what the reader does.
  "maint info pdb-loaded-files" lists the PDB files read, and the other
  "maint info pdb-*" commands print their contents.

## ROCgdb-18.1 for ROCm-10.3

### Added

- Support for local memory (LDS) out-of-range address exception reporting
  on architectures that support it (gfx12.5 or later).  When enabled, GDB
  reports a SIGBUS instead of the access silently failing.  Off by default;
  can be set and viewed with:
  - `set  amdgpu lds-exception [on|off]`
  - `show amdgpu lds-exception`
- Helper scripts installed by the distribution under `/usr/share/gdb/auto-load`
  and `/usr/local/share/gdb/auto-load`, such as the python3-dbg
  pretty-printers, are now auto-loaded on Linux.  Previously, ROCgdb's custom
  datadir caused these locations to be ignored.  The paths are part of the
  default `auto-load` search path and can be adjusted with the standard
  `set auto-load` settings.
- The "maint info amdgpu address-aliases" command evaluates an
  expression to an address and shows the address it aliases to in
  every address space of the current AMD GPU architecture.
- Add support for building ROCgdb with AMD GPU debugging enabled on
  Windows (native Windows / MinGW builds).  TheRock-based builds are
  not supported in this release; support is planned for a future
  release.
- `rocgdb-emulate`, a wrapper that runs ROCgdb against a mirage-emulated
  GPU (MI300X, MI350X, MI450X), auto-detecting the target from `--profile`,
  `ROCGDB_EMULATE_PROFILE`, the program's offload bundle, or the ROCm tree's
  build configuration, in that order.
- ROCgdb now prints a warning the first time a new thread of a process is
  held stopped because scheduler-locking is in effect.  For example, with
  `set scheduler-locking on`, restarting a HIP program with `run` appears
  to hang, because the HIP runtime waits for threads that are held
  stopped.  The warning names the thread that is held stopped and shows
  the current scheduler-locking setting.  Scheduler-locking also holds new
  GPU waves, but ROCgdb doesn't warn about them, so a program that only
  waits for GPU work, for example in `hipDeviceSynchronize`, can still
  appear to hang without a warning.
- Add a "maint info amdgpu wave-count" command that prints the number of
  active heterogeneous waves in an inferior.

### Changed

- ROCgdb is now based on GDB 18, previously GDB 16.  This brings in the
  upstream GDB changes between the two releases.  See the GDB `NEWS` file
  for details.

### Resolved issues

- Fixed the problem where dereferencing a generic pointer in a HIP
  program, as in `print *ptr`, was giving a "Cannot access memory..."
  error.  Related to that, bugs involving casting and assignment of
  pointer variables and `#`-specified address-space addresses
  (e.g. `local#0x1234`) are fixed.
- Fixed expressions using `decltype`, such as
  `print alignof(decltype(threadIdx))`, failing with a syntax error when a
  loaded library with debug information, such as a debug build of the ROCm
  runtime, contains the `std::nullptr_t` type.

## ROCgdb-16.3 for ROCm-10.2

### Added

- Support for the following architectures:
  - `gfx1170`
  - `gfx1171`
  - `gfx1172`
  - `gfx11-7-generic`
  - `gfx1250-strict`
- Support for workgroup clusters.  GDB now includes cluster coordinates
  in the target id of a GPU thread, if the dispatch is running in cluster
  mode.  Also, the "info dispatch" command shows cluster dimensions.

### Resolved issues

- If a GPU thread caused SIGSEGV, which is by default reported imprecisely,
  but also hit a breakpoint, ROCgdb would hide SIGSEGV and show the
  breakpoint hit.  This is fixed to prioritize and show SIGSEGV instead.

## ROCgdb-16.3 for ROCm-10.1

### Added

- For AMD64 and AMDGPU targets, print backtrace information for
  Clang's __builtin_verbose_trap.  The debug information emited
  by the compiler describes the category and message arguments
  passed to the built-in as a call to an inlined function, and
  ROCgdb presents it as the context of frame #0:
  #0 ... __clang_trap_msg$<category>$<message> () at ...
- Improve "maint print address-spaces" command to display properties
  of address spaces supported by an architecture.  For each address
  space, print its name, DWARF id, address size, null address, and
  access class.
- The "catch hiperr" feature is now exposed to MI too, with a new
  `-catch-hiperr` command and related fields in `*stopped` records.
  See the "HIP Runtime Error" subsection of the "GDB/MI Catchpoint
  Commands" section in the ROCgdb manual.

## ROCgdb-16.3 for ROCm-10.0

### Added

- The address space operator '#' is recognized in Fortran programs too.
  This allows evaluating expressions like 'private_lane#0x08' in Fortran
  applications that offload kernels to an AMD GPU.

## ROCgdb-16-3 for ROCm-7.14

### Added

- Dumping core of AMD GPU programs with the "gcore" command is now
  significantly faster, particularly for kernels that use small
  amounts of VRAM.
- New "catch hiperr" command that stops the inferior when a HIP API
  call returns an error.  The convenience variable `$_hiperr` holds
  the error code at the catchpoint.

## ROCgdb-16-3 for ROCm-7.13

### Added

- Support for the `gfx1153` architecture.

## ROCgdb-16-3 for ROCm-7.11

### Added

- Support for the HIP language and its built-in variables:
  - `threadIdx`
  - `blockIdx`
  - `blockDim`
  - `gridDim`
  - `warpSize`

## ROCgdb-16-3 for ROCm-7.2

### Added

- GDB now determines the name of AMD GPU threads based on the name of
  their kernel function.

## ROCgdb-16-3 for ROCm-7.0

### Added

- Support for the following architectures:
  - `gfx950`
  - `gfx1150`
  - `gfx1151`
- Support for FP4, FP6 and FP8 micro-scaling (MX) data types with the `gfx950`
  architecture.

### Removed

- Support for the gfx940 and gfx941 architectures.

## ROCgdb-15.2 for ROCm-6.4

### Added

- Support for debugging shaders compiled for the following generic targets:
  - `gfx9-generic`
  - `gfx9-4-generic`
  - `gfx10-1-generic`
  - `gfx10-3-generic`
  - `gfx11-generic`
  - `gfx12-generic`

## ROCgdb-15.2 (for ROCm-6.3)

### Added

- Support for gfx1200 and gfx1201 architectures.
- Support for precise ALU exception reporting for supported architectures.
  Precise ALU exceptions reporting is controlled with the following commands:
  - set amdgpu precise-alu-exceptions
  - show amdgpu precise-alu-exceptions

### Changed

- The `sysroot` or `solib-search-path` settings can now be used to locate files
  containing GPU code objects when opening a core dump.  This allows opening
  GPU code objects on systems different from the one where the core dump was
  generated.

### Resolved issues

- Fixed possible hangs when opening some AMDGPU core dumps in ROCgdb.
- Addressed cases where the `roccoremerge` utility improperly handled LOAD
  segment copy from the host core dump to the combined core dump.

## ROCgdb-14.2 (for ROCm-6.2)

### Added

- 'info agents' now prints the agent location as "DDD:BB:DD.F", where "DDDD" is
  the agent's PCI domain.
- Introduce the `coremerge` utility to merge a host core dump and a GPU-only
  AMDGPU core dump into a unified AMDGPU corefile.
- Support for generating and opening core files for heterogeneous processes.

## ROCgdb-13.2 (for ROCm-6.0)

### Added

- Add support for gfx1100, gfx1101, and gfx1102.
- Added support for gfx940, gfx941 and gfx942.

### Known Issues

- ROCgdb cannot debug a program on an AMDGPU device past a `s_sendmsg
  sendmsg(MSG_DEALLOC_VGPRS)` instruction.  If an exception is reported
  after this instruction has been executed (including asynchronous
  exceptions), the wave is killed and the exceptions are only reported by
  the ROCm runtime.

## ROCgdb-13.2 (for ROCm-5.7)

- Support for watchpoints on scratch memory addresses.

## ROCgdb-13.1 (for ROCm-5.6)

### Optimized
- Improved performances when handling the end of a process with a large
  number of threads.

### Known Issues
- On certain configurations, ROCgdb can show the following warning message:

    warning: Probes-based dynamic linker interface failed.
    Reverting to original interface.

  This does not affect ROCgdb's functionalities.
