# ROCgdb command reference (GPU-relevant)

Verified against `rocgdb` from ROCm 10.1 (GNU gdb 16.3, ROCdbgapi 0.80) on gfx942 (MI300X).
Commands marked ⚠ exist in the manual but not in this build. Run `help <cmd>` to check other builds.

## Contents
1. Launching & attaching
2. Settings (amdgpu, scheduler, non-stop, divergence, debug logging)
3. Heterogeneous entities: agents, queues, dispatches, threads (waves), lanes
4. Breakpoints, catchpoints, dprintf
5. Watchpoints
6. Convenience variables & functions, HIP built-ins
7. Memory & address spaces
8. Registers
9. Stepping and execution control
10. Core files
11. Scripting, batch, MI

---

## 1. Launching & attaching

```sh
rocgdb ./app                          # then: run [args]
rocgdb --args ./app a b c             # args from command line
rocgdb -q -batch -x cmds.gdb --args ./app   # scripted, non-interactive
rocgdb -ex "set amdgpu precise-memory on" -ex run --args ./app
rocgdb -p <pid>                       # attach to a running (e.g. hung) process
rocgdb ./app combined.core            # open a (merged) core file; also: core-file <file>
rocgdb --args python3 train.py        # Python front-ends: debug the interpreter process
```

Inside rocgdb: `set args ...`, `set environment VAR=val`, `unset environment VAR`,
`run`, `start` (break at main), `attach <pid>`, `detach`, `kill`.

Attaching works on a running GPU process (verified). Waves created before attach may show `?` in
their position (`AMDGPU Wave 1:2:?:1 (?,?,?)/?`) on some architectures unless the process was started
with `HSA_ENABLE_DEBUG=1`.

## 2. Settings

| Command | Meaning |
|---|---|
| `set amdgpu precise-memory on\|off` | Wait for each memory op to complete so faults and watchpoints report an exact PC. Slows the GPU heavily. Set before `run` or `attach`. `show amdgpu precise-memory` → `on (currently enabled)` |
| `set amdgpu precise-alu-exceptions on\|off` | Exact PC for ALU (FP/int) exceptions. Warns if HW doesn't support it (gfx942: not supported) |
| `show amdgpu version` | ROCdbgapi version and library path |
| `set scheduler-locking off\|on\|step\|replay` | Which threads/waves resume. Default in this build is `replay`, which acts like `off` for live runs. `step` = only the selected wave moves during step/next. `on` = only the selected thread moves for everything; this can deadlock |
| `set non-stop on` | Set before `run`/`attach`. Stopping one wave lets others keep running. Use `continue -a`, `interrupt -a` |
| `maint set lane-divergence-support on\|off` | Default on. step/next skip regions where the selected lane is inactive |
| `set language hip` / `auto` | Force the HIP parser, needed for `threadIdx` etc. when you are stopped in host code |
| `set debug amd-dbgapi on` | Log ROCgdb↔dbgapi target activity |
| `set debug amd-dbgapi-lib log-level off\|error\|warning\|info\|trace\|verbose` | ROCdbgapi library's own logging |
| `set breakpoint pending on` | Don't ask, just create pending breakpoints for not-yet-loaded device code |
| `set pagination off`, `set print pretty on`, `set print elements 0` | Usability |

Logging recipe:
```gdb
set logging file rocgdb-debug.log
set logging debugredirect on
set logging enabled on
set debug amd-dbgapi-lib log-level verbose
set debug amd-dbgapi on
```

## 3. Heterogeneous entities

```gdb
info agents [ID...]           # GPUs: Id State Target-Id Architecture Device-Name Cores Threads Location(PCI)
info queues [ID...]           # Id Target-Id Type Read Write Size Address
info dispatches [ID...]       # Id Target-Id Grid Workgroup Fence Kernel-Function
info dispatches -full         # + Address Spaces (Shared=LDS bytes, Private=scratch/lane), Kernel Descriptor, Kernel Args, Completion Signal
queue find REGEXP             # e.g. queue find "QID 1"
dispatch find REGEXP          # matches target id or kernel name, e.g. dispatch find gemm
thread find REGEXP            # waves are named after their kernel: thread find bad_kernel
info threads                  # CPU threads + "AMDGPU Wave a:q:d:w (x,y,z)/n "kernel" frame"
thread N                      # select a wave
thread apply all -s -- bt 1   # -s: silently skip errors; -q: no headers
taas CMD                      # = thread apply all -s CMD
info lanes [-active|-inactive|-all] [ID...]   # lanes of current wave: Id State(A/I) Target-Id Frame
lane N                        # select lane (work-item) within current wave
lane apply all|LIST [-active|-inactive|-all] [-s] [-q] -- CMD
```

Example output (MI300X):
```
  Id   Target Id                      Grid      Workgroup Fence   Kernel Function
* 1    AMDGPU Dispatch 1:1:1 (PKID 2) [256,1,1] [64,1,1]  B|As|Rs bad_kernel(int*, int const*, int)
* 7    AMDGPU Wave 1:1:1:2 (1,0,0)/0 "bad_kernel" bad_kernel (out=..., in=..., n=256) at t.cpp:5
  0    A     AMDGPU Lane 1:1:1:2/0 (1,0,0)[0,0,0] bad_kernel (...) at t.cpp:5
```

⚠ `lane find REGEXP`, `laas`, `lfaas`: not in this build.

## 4. Breakpoints, catchpoints, dprintf

```gdb
break kernel_name                    # function name (mangled-aware). Pending until code object loads
break file.cpp:LINE                  # works for device lines once loaded. Pending lines may first bind wrongly
break *0x7ffff4c32800                # by address (no debug info / asm kernels)
tbreak ...                           # one-shot: other waves hitting it are continued silently
break LOC if COND                    # COND is evaluated per active lane. Stop lists matching lanes
condition N COND | ignore N COUNT | disable N | delete N | info breakpoints
with breakpoint pending on -- break kern
rbreak ^gemm_                        # only matches already-loaded symbols
dprintf file.cpp:LINE,"gid=%d v=%f\n", gid, v   # prints once per wave stop, not per lane
commands N ... end                   # attach commands to a breakpoint
catch hiperr [if $_hiperr == hipErrorOutOfMemory]   # stop when a HIP API returns an error
tcatch hiperr
catch throw | catch signal SIGABRT | catch load | catch unload
```

Selecting one work-item:
```gdb
set language hip
break kern if blockIdx.x == 3 && blockIdx.y == 0 && threadIdx.x == 17
break kern if (blockIdx.x * blockDim.x + threadIdx.x) == 4242
break kern if $_lane == 5 && blockIdx.x == 2        # instead of ⚠ break -lane 5
break kern if $_streq($_lane_workgroup_pos, "[7,3,0]")
break kern if $_streq($_dispatch_pos, "(2,1,0)/1")
```
Stop message: `Thread 7 "bad_kernel" hit Breakpoint 2, with lane 13, bad_kernel (...) at t.cpp:5`.
ROCgdb auto-selects the first matching lane.

Pitfalls:
- Device breakpoints start **pending** ("Function "x" not defined") until the code object loads at
  first launch (deferred loading). `HIP_ENABLE_DEFERRED_LOADING=0` loads all code objects at startup.
  This costs startup time and open files. It is unsafe with `fork`.
- Line breakpoints set before load may bind to the wrong code object from the same file, then get
  corrected later. Prefer function names for unloaded code.
- Do not put breakpoints inside an `s_clause` group (ISA-level).
- ⚠ `break -lane N` / `watch -lane N` are not in this build.

## 5. Watchpoints

```gdb
watch -l out[5]                          # -l/-location: watch the address, not the expression scope
watch -l *(float*)0x7fffe6800014
watch -l *(int*)private_lane#0x28        # scratch (per-lane) memory
rwatch / awatch                          # NOT supported precisely on GPU (falls back to slow sw)
info watchpoints
```
- 4 hardware **write** watchpoints max on GPU. Combined with x86: ≤4 total, ≤32 bytes in total.
- GPU watchpoints arm only once the runtime is initialized. On re-run they are re-armed only on the
  CPU, so set them again after the runtime loads.
- DMA (SDMA) copies do not trigger them. `HSA_ENABLE_SDMA=0` forces blit kernels.
- Without precise memory, the stop PC can be late. ROCgdb warns. Report shows `Old value`/`New value`.

## 6. Convenience variables & functions

| Name | Value (example) |
|---|---|
| `threadIdx`, `blockIdx`, `blockDim`, `gridDim` | `{x = 13, y = 0, z = 0}` (HIP built-ins, current lane) |
| `warpSize` | `64` (wave64) or `32` |
| `$_lane` | current lane index (`13`) |
| `$_lane_count` | lanes per wave (`64`) |
| `$_dispatch_pos` | `"(1,0,0)/0"` work-group / wave-in-group |
| `$_wave_id` | `"(1,0,0)/0"` (+ cluster prefix if dispatch uses clusters) |
| `$_thread_workgroup_pos` | `"0"` wave number in work-group |
| `$_lane_workgroup_pos` | `"[13,0,0]"` work-item position in group |
| `$_thread`, `$_gthread` | GDB thread number (per-inferior / global) |
| `$_hiperr` | HIP error enum at a `catch hiperr` stop (`hipErrorInvalidValue`). Use `p/d` for the number |
| `$_siginfo`, `$_exitcode`, `$bpnum` | standard GDB |
| `$_streq(a,b)`, `$_regex(s,re)`, `$_memeq(a,b,n)`, `$_strlen(s)` | functions for conditions (need Python build) |
| `$_any_caller_matches(re, n)`, `$_caller_is(name)` | stack-based conditions |

User variables: `set $gid = blockIdx.x*blockDim.x + threadIdx.x`.

## 7. Memory & address spaces

```gdb
maint print address-spaces
# Name         DWARF Addr Bits  Null Address Access
# global           0        64          0x0    all
# generic          1        64          0x0    all
# private_wave     6        32   0xffffffff    all
# private_lane     5        32   0xffffffff    all
# local            3        32   0xffffffff    all
```
- Syntax: `ASPACE#ADDR`, e.g. `x/16wx local#0x0`, `p *(float*)private_lane#0x28`,
  `x/8gx global#0x7fffe6800000`.
- `p &tile` (a `__shared__` array) → `(int (*)[64]) local#0x0`. `p &local` → `private_lane#0x28`.
- `local#` depends on the selected wave's work-group. `private_lane#` depends on the selected lane.
- Generic (flat) pointers in device code are plain 64-bit values that resolve to global, LDS or scratch.
- `x/Ni ADDR` for instructions, `x/Nwx` for 32-bit words, `x/Ngx` for 64-bit, `x/Nf` for floats.
- Known compiler limitation: DWARF locations for `__shared__` *variables* are sometimes reported as
  `local#0x0`. Cross-check against `ds_*` instruction offsets in the disassembly.
- Host memory (pinned / managed) and device global memory share the virtual address space, so `x` works
  on device pointers from a CPU thread too, if the memory is host-accessible. Device-only VRAM is
  readable through the debugger.

## 8. Registers (see isa-and-registers.md for bit meanings)

```gdb
info registers                 # general
info registers scalar | vector | system
info registers pc exec vcc
p $pc ; p/x $exec ; p/x $vcc ; p $mode ; p $trapsts ; p $status ; p/x $m0
p/x $s0 ; p/x $v2              # vector reg shows all lanes ({0x0, 0x1, ...})
p/x $v2[13]                    # one lane's element
ptype $mode                    # bitfield layout with names
p $mode |= (1 << 12)           # (state-changing!) enable EXCP_EN.INVALID
```

## 9. Execution control

```gdb
continue | c                   # resumes all (subject to scheduler-locking)
next | step | finish | until | advance LOC
stepi | nexti                  # one ISA instruction
display/i $pc                  # show next instruction at each stop
interrupt (non-stop: interrupt -a) | Ctrl-C
signal 0 / queue-signal 0      # resume suppressing the pending GPU signal (queue may still be dead)
info signals SIGSEGV ; handle SIGSEGV stop print
```
- In a wave, all active lanes execute together. Stepping "your" lane steps the whole wave.
- With divergence support, `next` keeps going until the selected lane is active again.
- `Ctrl-C` cannot interrupt when only a GPU wave is resumed and every CPU thread is stopped
  (`scheduler-locking on` after a full stop). Avoid that combination.
- Stepping occasionally appears to wait forever. Press `Ctrl-C` and retry.

## 10. Core files

```gdb
gcore [file]                   # live: write a heterogeneous core (host + GPU state)
core-file combined.core        # or: rocgdb ./app combined.core
set sysroot /path              # find code objects moved from the original machine
set solib-search-path /path
info sharedlibrary             # lists code objects: file:///path/app#offset=8192&size=34184, memory://pid#offset=...
```
The `roccoremerge` workflow is in `core-dumps.md`.

## 11. Scripting, batch, MI

```sh
rocgdb -q -batch \
  -ex "set pagination off" -ex "set breakpoint pending on" \
  -ex "set amdgpu precise-memory on" -ex run \
  -ex "info dispatches" -ex "info threads" -ex bt -ex "info lanes -active" \
  -ex "x/4i \$pc-8" -ex kill --args ./app
```
- Use `timeout 300 rocgdb ...` in automation.
- `-batch` answers "y" to kill prompts.
- Python API: `gdb.selected_thread()`, `gdb.parse_and_eval("$_lane")`, `gdb.execute(cmd, to_string=True)`.
  There are no Python bindings for agents, queues or dispatches. Parse `info dispatches` text instead.
- MI: `-catch-hiperr`, lanes and address spaces are exposed. IDEs (VS Code cppdbg/`miDebuggerPath`)
  can point at `rocgdb`.
