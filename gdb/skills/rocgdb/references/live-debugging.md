# Live debugging recipes

Each recipe is a copy-pasteable command sequence followed by how to read the output.
All were run on MI300X (gfx942) with ROCm 10.1 rocgdb.

## Contents
- A. Memory access fault (SIGSEGV / SIGBUS)
- B. Device assert / trap (SIGABRT, SIGTRAP)
- C. Wrong results: zoom into one work-item
- D. Divergence (if/else, loops with lane-dependent trip count)
- E. LDS / shared-memory and barrier bugs
- F. Hang / deadlock / spin: attach
- G. HIP API errors
- H. Floating-point exceptions (NaN/Inf origin): SIGFPE
- I. Watching who writes a value
- J. Multi-GPU, multi-process, fork/exec
- K. Scheduler locking and non-stop
- L. Large grids: keep the debugger responsive

---

## A. Memory access fault

The symptom without a debugger:
```
Memory access fault by GPU node-2 (Agent handle: 0x...) on address (nil). Reason: Unknown.
:0:rocdevice.cpp :3948: ... [faulting addr: 0x0, kernel: bad_kernel(int*, int const*, int)]
Aborted (core dumped)
```

```gdb
set pagination off
set breakpoint pending on
set amdgpu precise-memory on
run
# → Thread 7 "bad_kernel" received signal SIGSEGV, Segmentation fault.
#   bad_kernel (out=0x0, in=0x7fffe6801000, n=256) at t.cpp:13
show amdgpu precise-memory          # must say "(currently enabled)"
bt
info lanes -active                  # which work-items were live
p gid                               # for the auto-selected lane
x/2i $pc-8                          # →  flat_store_dword v[0:1], v2   ← culprit (PC is one past it)
p/x $v0[$_lane]                     # low 32 bits of the address for this lane
p/x $v1[$_lane]                     # high 32 bits
lane apply all -active -s -- p gid  # find which lanes had a bad index
info dispatches -full               # grid / block / LDS / scratch sizes
```

Reading it:
- **SIGSEGV**: page not mapped or wrong permission. Typical causes are a null pointer or freed buffer,
  out of bounds, a host pointer that was never registered, or a pointer from another device without peer access.
- **SIGBUS**: address outside the GPU virtual address range. Usually garbage or uninitialized pointers or
  bad 64-bit math.
- The fault message's `faulting addr` is page-granular. The exact address comes from the address
  registers of the memory instruction (`v[0:1]` for flat/global, or `s[..]` base plus `v` offset).
- Without precise memory, the reported line can be later (e.g. `}` / `s_endpgm`). Turn it on and rerun.
- `info lanes -active` prints each lane's frame **with its own argument values**. An outlier such as
  `bad_kernel (out=0x0, ...)` on lane 13 while every other lane shows a valid pointer identifies the
  faulting work-item immediately.
- A fault in one wave does **not** tell you which lane faulted. Evaluate the address expression on
  every active lane with `lane apply`.
- Checklist: compute linear index → compare to allocation size (`info dispatches -full` for grid) →
  look for int overflow (`int` index × `sizeof` > 2³¹), missing `if (gid < n)` guard, wrong
  `hipMalloc` size, host pointer passed to kernel, use-after-free across streams.

## B. Device assert / trap

`assert(cond)` in device code, `__builtin_trap()`, and `abort()` all execute `s_trap 2`, which raises **SIGABRT** in the wave.
`__builtin_debugtrap()` → `s_trap 3` → **SIGTRAP**, only when a debugger is attached (no-op otherwise).
That makes it a handy "stop here only when debugging" hook.

```gdb
run
# Thread N "kern" received signal SIGABRT
bt                       # frame 0 may be __clang_trap_msg$<category>$<message> for __builtin_verbose_trap
frame 1
info lanes -active       # lanes that reached the trap
lane apply all -active -s -- p <assert operands>
```

## C. Wrong results: zoom into one work-item

1. Find a bad output index on the host (compare against a reference) → say element `4242`.
2. Translate to coordinates: `blockIdx.x = 4242 / blockDim.x`, `threadIdx.x = 4242 % blockDim.x`
   (for 2-D/3-D grids, compute each dimension).
3. Then:
```gdb
set breakpoint pending on
set language hip
break my_kernel if blockIdx.x == 66 && threadIdx.x == 18
run
set language auto
p threadIdx
p blockIdx
info args
info locals
next                                  # step source lines; watch values evolve
display acc                           # auto-print a variable at each stop
until 57                              # run to line 57 (end of loop)
p acc
p a[0]@16                             # print 16 elements from a[0]
p/x *(unsigned*)&f                    # reinterpret float bits
```
4. Compare to a neighbouring good lane: `lane apply 17 18 19 -- p acc`.
5. Check: off-by-one tile bounds, partial last block, uncoalesced index transposition,
   `__syncthreads()` missing before reading LDS written by another wave, integer division
   truncation, `float` accumulation order, use of `warpSize` assumptions (32 vs 64).

Tip: a breakpoint at line N stops once per wave. With a condition, it stops only in the wave that
holds the matching lane, and that lane is auto-selected. Verify with `p $_lane`.

## D. Divergence

```gdb
break kern.cpp:10            # inside an if-branch
run
info lanes -active           # who took the branch
info lanes -inactive         # who did not (their locals are NOT meaningful here)
p/x $exec                    # hardware active-lane mask (bit i = lane i)
lane apply all -active -s -- p cond_value
```
- Source position shown for inactive lanes is the wave's physical PC, not the lane's logical one.
- `next` on a lane that becomes inactive keeps executing until the lane is active again (default
  `maint set lane-divergence-support on`). To follow the hardware exactly instead, use `stepi` with `display/i $pc`
  and watch `$exec` change at `s_and_saveexec_b64`, `s_or_b64 exec`, `s_cbranch_execz`.
- Stepping one lane can let other lanes in the same wave finish functions. They run in lockstep.

## E. LDS / shared memory and barriers

```gdb
p &tile                         # → (int (*)[64]) local#0x0
p tile                          # LDS array of the selected wave's work-group
x/16wx local#0x0                # raw view
p *(float*)local#0x40
info dispatches -full           # "Shared(256)" = bytes of LDS the dispatch allocated
thread apply all -s -q -- p $_dispatch_pos   # which waves belong to which group
```
- Waves of the **same** work-group share `local#`. Switch waves with `thread N` and compare.
- Barrier bug signs: waves of the same group stopped at different `__syncthreads()` lines. Check with
  `thread apply all -s -- bt 1`. Or reading LDS before a barrier returns stale data.
- Bank conflicts and races don't fault. Use a watchpoint on an LDS address
  (`watch -l *(int*)local#0x40`) with precise memory to see who writes it.

## F. Hang / deadlock / spin

```sh
HSA_ENABLE_DEBUG=1 ./app &          # recommended so waves report positions after attach
rocgdb -p $(pidof app)
```
```gdb
info dispatches                       # which kernel(s) are still in flight
info threads                          # waves and where they are; CPU threads (who's waiting)
thread apply all -s -- bt 2
thread 5
p *flag                               # inspect the spin condition
x/4i $pc                              # s_sleep / s_waitcnt / s_barrier / atomic loop?
# Optional experiment (mutates state! ask first):
set var *flag = 1
detach
```
- A CPU thread inside `hipDeviceSynchronize` / `hipStreamSynchronize` / `BusyWaitSignal::WaitRelaxed`
  means the host is waiting on the GPU.
- All waves sitting at `s_barrier`: some wave of the group exited early or is waiting elsewhere.
- Spin on a flag set by another kernel or by the host: check stream ordering and whether that
  producer kernel is resident (cooperative launch / occupancy). Check memory scope too (`volatile`,
  `__atomic` with system scope for host-visible flags).
- Cooperative groups `grid.sync()` hangs when the grid exceeds the co-resident limit.
- No debugger allowed (production)? Use the debug agent: `kill -QUIT <pid>` prints every wave
  (see `debug-agent.md`).

## G. HIP API errors

```gdb
catch hiperr                                       # all errors
catch hiperr if $_hiperr == hipErrorOutOfMemory     # specific one
run
# Thread 1 "app" hit Catchpoint 1 (HIP error)
# HIP API call failed with error hipErrorInvalidValue (1): invalid argument
bt                    # frame #2 is the HIP API, frames above are the caller
frame 3
info locals
p/d $_hiperr
```
Complement with `AMD_LOG_LEVEL=3` (or 4) for the runtime's view of the failing call.

## H. Floating-point exceptions (find the first NaN/Inf)

GPU FP exceptions are masked by default. Enable them per wave via `$mode` (gfx9/10/11; gfx12 uses
`$trap_ctrl`). On gfx9, also clear `DX10_CLAMP`, or exceptions are not reported.

```gdb
break kern
run
ptype $mode                              # see bit names
p $mode &= ~(1 << 8)                     # clear DX10_CLAMP  (gfx < 12)
p $mode |= (1 << 12)                     # EXCP_EN.INVALID   (NaN from invalid op)
p $mode |= (1 << 14)                     # EXCP_EN.DIV0      (float div by 0)
p $mode |= (1 << 15)                     # EXCP_EN.OVERFLOW
p $mode |= (1 << 18)                     # EXCP_EN.INT_DIV0
continue
# → received signal SIGFPE, Arithmetic exception
p $trapsts                               # EXCP.INVALID / EXCP.DIV0 ... which one fired
x/2i $pc-8
```
- The `$mode` change applies only to the waves you modify. To cover all waves, set it at the kernel
  entry breakpoint in each wave (a `commands` block on that breakpoint), or add a tiny
  `__device__` hook like the test suite's `enable_alu_exceptions()`.
- `$trapsts` shows *sticky* status bits even when the exception was not enabled. That is a cheap first check.
- Precise ALU reporting: `set amdgpu precise-alu-exceptions on` where supported. Otherwise the PC may
  be a few instructions later.

## I. Who writes this value?

```gdb
break kern
run
watch -l out[5]                 # or: watch -l *(float*)0x7fffe6800014
continue
# Thread 6 "bad_kernel" hit Hardware watchpoint 3: -location out[5]
# Old value = 0
# New value = 10
p $_lane                        # writer lane (lane attribution is best-effort)
bt
```
Use precise memory for accurate locations. Remember the limit of 4 hardware watchpoints and that DMA copies don't trigger them.

## J. Multi-GPU, multi-process, fork/exec

- `info agents` lists every visible GPU. Restrict visibility to shrink noise:
  `HIP_VISIBLE_DEVICES=0` / `ROCR_VISIBLE_DEVICES=0`.
- Wave ids start with the agent number (`AMDGPU Wave 2:...` = second agent).
- Peer access faults: SIGSEGV on an address that belongs to another agent's allocation. Check
  `hipDeviceEnablePeerAccess`.
- Only **one** rocgdb (or debug agent) can debug a GPU process at a time. On some devices
  (gfx908) only one debugged process may use a device at all
  (`amd-dbgapi: warning: At least one agent is busy`). Partition GPUs with containers/cgroups.
- fork/exec: `set follow-fork-mode child`, `set detach-on-fork off`, `info inferiors`. Precise-memory
  is inherited. With `HIP_ENABLE_DEFERRED_LOADING=0`, a forking app may crash.
- MPI/torchrun: start ranks normally, then `rocgdb -p <pid of rank>`; or use the debug agent with
  `--output=agent.%p.log` to find the failing rank first.

## K. Scheduler locking & non-stop

```gdb
set scheduler-locking step      # recommended for single-wave stepping
next
set scheduler-locking off
```
- `on`: only the selected thread runs on `continue`. This deadlocks if the wave needs other waves
  (barrier, producer/consumer) or host runtime threads. New waves are held.
- Pre-gfx90a devices: locking can behave unintuitively (forward-progress limits).
- Non-stop (`set non-stop on` **before** `run`): other waves keep running when one stops.
  `continue -a` resumes all, `interrupt -a` stops all. Breakpoints inserted while waves run may not
  be seen until those waves next stop.

## L. Keep it responsive on large grids

- Use `tbreak` or a narrow `if` condition. A plain breakpoint in a 10k-wave kernel stops every wave.
- Delete or disable the breakpoint once you've stopped where you wanted (`delete`, `disable N`).
- Shrink the problem (smaller grid, one GPU) when practical.
- `thread apply all` over thousands of waves is slow. Filter first with `thread find kern` or
  `dispatch find`.
