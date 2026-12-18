---
name: rocgdb
description: >
  Debug AMD GPU (ROCm/HIP/OpenMP offload) programs with ROCgdb and the ROCr Debug Agent
  (librocm-debug-agent). Use for GPU memory access faults, SIGSEGV/SIGBUS/SIGILL/SIGFPE/SIGABRT in a
  wave, device asserts, GPU hangs/deadlocks, wrong kernel results, lane divergence, HIP API errors,
  NaN origins, and GPU core dumps (gpucore, core.<pid>.gpu, roccoremerge, gcore). Covers live
  run/attach, kernel and per-work-item breakpoints, waves/lanes, address spaces (local, private_lane,
  global), GPU registers, watchpoints, precise-memory, scheduler locking, catch hiperr,
  info agents/queues/dispatches/lanes, and debug-agent reports (HSA_TOOLS_LIB,
  ROCM_DEBUG_AGENT_OPTIONS). Tailored for GPU kernel, math-library (rocBLAS/hipBLASLt/Tensile/asm),
  AI framework (PyTorch/JAX/Triton/RCCL) and ROCm runtime developers.
---

# Debugging AMD GPUs with ROCgdb and the ROCr Debug Agent

ROCgdb is GDB with an AMD GPU target. One inferior holds both CPU threads and **GPU waves**; each
wave is a GDB *thread*, each work-item in it is a *lane*. Everything GDB does (bt, print, x,
breakpoints, watchpoints, signals, gcore) works on waves, plus GPU-specific commands for agents,
queues, dispatches, lanes and address spaces.

The ROCr Debug Agent is a lightweight alternative: a library injected via `HSA_TOOLS_LIB` that,
without a debugger, prints the state of faulting (or all) waves: registers, LDS and
disassembly with source.

## Step 1: pick the tool from the symptom

| Situation | Start with | Then |
|---|---|---|
| Crash: `Memory access fault by GPU node-N ... on address 0x...` | Debug agent: `HSA_TOOLS_LIB=librocm-debug-agent.so.2 ROCM_DEBUG_AGENT_OPTIONS=--precise-memory ./app` | rocgdb with `set amdgpu precise-memory on` → `run` → stops on the faulting wave |
| Ran standalone, got a plain HIP error string back (e.g. from `hipDeviceSynchronize`) and the process just exited — **no crash, no core** | Same underlying fault; the async abort path lost the race (see golden rule 6) | Don't wait for a crash. Re-run under rocgdb directly with `set amdgpu precise-memory on` → `run`, which stops deterministically |
| Crash only at scale / in CI / unreproducible interactively | Core dump: `ulimit -c unlimited; HSA_ENABLE_DEBUG=1 ./app` → `roccoremerge` → `rocgdb app combined.core` | `references/core-dumps.md` |
| Device `assert()` / `__builtin_trap()` → `SIGABRT` | rocgdb `run` (stops at `s_trap 2`) | `bt`, select lane, inspect |
| Wrong numerical results | rocgdb conditional breakpoint on one work-item | `references/live-debugging.md` §Wrong results |
| Hang / deadlock / spinning kernel | `rocgdb -p <pid>` (or debug agent + `kill -QUIT <pid>`) | `info dispatches`, `thread apply all bt 1`, inspect loop variables |
| A HIP API returns an error (or framework says "HIP error") | `catch hiperr` → `run` | `bt` shows the call site; `p $_hiperr` |
| Floating-point NaN/Inf origin | Enable `$mode` exception bits → `SIGFPE` | `references/isa-and-registers.md` |
| Many processes (torchrun, MPI) | Debug agent with `--output=agent.%p.log` per rank | attach rocgdb to the failing rank |

## Step 2: tailor to the persona

Detect the persona from context (what they build, what code they show) and read the matching
section of `references/personas.md`:

- **GPU kernel developer** (writes HIP/OpenMP kernels, has source, can rebuild `-g -O0`):
  breakpoints on work-items, lane inspection, LDS/private memory, divergence, watchpoints.
- **Math-library developer** (rocBLAS, hipBLASLt, rocFFT, Tensile, Composable Kernel, hand-written
  asm, `-O3`, often no device debug info, code objects loaded from `.co`/`.hsaco` files):
  instruction-level debugging, kernarg decoding, register-level inspection, breakpoints by
  address or symbol, comparing waves.
- **AI framework developer** (PyTorch/JAX/TensorFlow/Triton/RCCL, Python driver, hundreds of code
  objects, async launches, multi-process): serialize launches, `catch hiperr`, attach to a
  rank, debug agent for triage, JIT `memory://` code objects.
- **Runtime developer** (ROCr, CLR/HIP, ROCdbgapi, KFD interaction): host-side runtime
  breakpoints, `info queues/dispatches`, amd-dbgapi logs, core-dump plumbing, non-stop mode,
  queue-error behaviour.

## Step 3: essential mental model

```
inferior ─ agent (GPU, "info agents") ─ queue ("info queues") ─ dispatch/kernel launch
          ("info dispatches") ─ wave = GDB thread ("info threads") ─ lane = work-item ("info lanes")
```

Thread and lane names encode position (as printed by this build):

```
AMDGPU Wave 1:1:1:2 (1,0,0)/0            agent:queue:dispatch:wave (work-group x,y,z)/wave-in-group
AMDGPU Lane 1:1:1:2/13 (1,0,0)[13,0,0]   .../lane (work-group)[work-item x,y,z in group]
```

Stop reports name the lanes: `Thread 7 "bad_kernel" hit Breakpoint 2, with lane 13, ...` or
`with lanes [0-63]`.

## Step 4: the 25 commands that do 90% of the work

```gdb
# --- session setup (put in ~/.gdbinit or a -x file) ---
set pagination off
set breakpoint pending on            # device code objects load lazily → breakpoints start pending
set amdgpu precise-memory on         # exact PC for memory faults/watchpoints (slows GPU)
catch hiperr                         # stop when any HIP API returns an error; p $_hiperr

# --- stop where you want ---
break my_kernel                                                # all waves (64 lanes each!)
tbreak my_kernel                                               # first wave only, then auto-delete
break file.cpp:42 if blockIdx.x == 3 && threadIdx.x == 17      # one work-item (set language hip first if in host code)
break file.cpp:42 if $_lane == 5 && blockIdx.x == 2            # lane-qualified (use instead of 'break -lane')
break file.cpp:42 if $_streq($_dispatch_pos, "(2,0,0)/1")      # specific wave by position

# --- orient ---
info agents | info queues | info dispatches -full | info threads
thread 7                         # select a wave
info lanes -active               # which work-items are executing
lane 13                          # select a work-item
p threadIdx / blockIdx / blockDim / gridDim / warpSize
p $_lane  $_dispatch_pos  $_lane_workgroup_pos  $_wave_id

# --- inspect ---
bt | info locals | info args
lane apply all -active -s -- p myvar        # one value per active lane
thread apply all -s -- bt 1                 # where every wave/CPU thread is
x/16wx local#0x0                            # LDS;  also private_lane#, private_wave#, global#, generic#
p/x $exec | info registers system | p $trapsts
x/2i $pc-8                                  # the instruction BEFORE the reported PC is usually the culprit

# --- watch / step ---
watch -l *(int*)0x7fffe6800014              # HW write watchpoint (max 4 on GPU, writes only)
set scheduler-locking step | next | step | stepi
```

Full command reference with options and output examples: `references/commands.md`.

## Golden rules

1. **Build for debugging when you can.** `hipcc -g -O0` (or `-ggdb`). At `-O2`/`-O3` locals become
   `<optimized out>`, lines merge, and UB-driven "bugs" can vanish or move. Without `-g` you still
   get symbols, disassembly and registers.
2. **Turn on precise memory before the run** for any memory fault or watchpoint. Without it the
   reported PC can be many instructions after the access; ROCgdb warns
   `precise memory violation signal reporting is not enabled`. Check
   `show amdgpu precise-memory` → `on (currently enabled)`.
3. **Even with precise mode, the PC points just after the faulting instruction.** Use
   `x/2i $pc-8` (or `disassemble /s`) and look at the preceding `global_/flat_/buffer_/ds_` op.
4. **Select the right wave *and* lane before trusting a value.** Vector values are per lane;
   inactive lanes' locals are meaningless; `local#` is per work-group; `private_lane#` per lane.
5. **Never break unconditionally in a hot kernel** on a big grid: thousands of waves stop.
   Use `tbreak`, `if` conditions, or a breakpoint in a branch only one work-item takes.
6. **A GPU signal kills the queue.** After SIGSEGV/SIGABRT/SIGILL in a wave, the runtime puts the
   queue into an error state; continuing will usually abort the process. Inspect first and
   save a core (`gcore`) if you need to revisit. **The abort/core-dump path is not guaranteed**:
   verified on live hardware that a standalone (no debugger, no debug agent) run can race the
   async abort callback against the synchronous HIP error return — the process sometimes just
   gets a translated error back (e.g. from `hipDeviceSynchronize`) and exits normally with
   nothing to inspect. Don't rely on a bare run reliably crashing; reproduce under rocgdb with
   `set amdgpu precise-memory on` for a deterministic stop.
7. **Don't run the debug agent under rocgdb.** Only one debugger client can attach to the process:
   `HSA_TOOLS_LIB=librocm-debug-agent.so.2` inside rocgdb aborts with
   `amd_dbgapi_process_attach ... failed (rc=-10)`.
8. **Report state precisely**: wave target id, lane, work-item/work-group coordinates, PC and
   instruction, address + address space, and which precision/scheduler settings were active.

## Build-specific facts verified on ROCm 10.1 rocgdb (GDB 16.3, ROCdbgapi 0.80, gfx942)

The ROCgdb manual documents some features that this build does not have. Check with `help <cmd>`
before relying on them. Core items in this list (the `-lane` error text, precise-memory
determinism, `$trapsts` decoding) were also spot-re-verified live on ROCm 10.2 rocgdb (GDB 16.3)
on gfx90a — treat them as confirmed across both builds/architectures unless noted otherwise:

- `break -lane N ...` → `invalid explicit location argument, "-lane"`. **Use `if $_lane == N`.**
- `lane find`, `laas`, `lfaas` → not implemented. **Use `lane apply all -active -s -- <cmd>`.**
- `rbreak REGEX` does not create pending breakpoints ("No breakpoints made") until code objects
  are loaded. Stop at a kernel first, or use `HIP_ENABLE_DEFERRED_LOADING=0`.
- `dprintf` on GPU code prints **once per wave stop** (for the reporting lane), not per lane.
- `set amdgpu precise-alu-exceptions on` warns `could not be enabled` on gfx942. It needs newer
  hardware support; `show` reports `(currently disabled)`.
- `$_wave_id` and `$_dispatch_pos` both print `"(x,y,z)/wave"`; `$_thread_workgroup_pos` is a
  string like `"0"`; `$_lane_workgroup_pos` is `"[x,y,z]"`.
- `lane apply ...` with no live process triggered an internal-error assertion in this build. Only
  use lane commands with a stopped GPU thread selected.

## Reference files (read as needed)

| File | Read when |
|---|---|
| `references/commands.md` | Exact syntax/options of every GPU-relevant command, convenience variable, setting |
| `references/live-debugging.md` | Step-by-step recipes: memory fault, wrong result, divergence, hang/attach, HIP errors, FP exceptions, multi-GPU, non-stop, scheduler locking |
| `references/core-dumps.md` | Producing, merging, opening and triaging GPU core dumps; `gcore`; lightweight cores; moved code objects |
| `references/debug-agent.md` | rocr-debug-agent options, reading its report, SIGQUIT snapshots, saving code objects |
| `references/isa-and-registers.md` | AMDGPU registers, `$mode`/`$trapsts` bits, signals ↔ hardware events, `s_trap` codes, reading disassembly around a fault |
| `references/personas.md` | Persona-specific playbooks: kernel, math library, AI framework, runtime developer |
| `references/environment.md` | Every environment variable that matters (HSA_*, HIP_*, AMD_*), containers, permissions, troubleshooting rocgdb itself |
| `scripts/rocgdb-helpers.gdb` | Ready-made user commands: `gpu-setup`, `gpu-overview`, `gpu-where`, `gpu-fault`, `gpu-lanes`, `gpu-waves` |

## How to work with the user

- If you can run commands, reproduce first with the **lightest** tool (debug agent or core dump),
  then use interactive rocgdb. Run rocgdb non-interactively with
  `rocgdb -q -batch -x cmds.gdb --args ./app args`, or with repeated `-ex`, so the output can be captured.
  Use `timeout` because a wrong scheduler-locking setting can hang the session.
- Before running the user's real workload, confirm. GPU debugging changes timing, and precise
  memory and serialization can hide races.
- When the user pastes output (debug-agent report, `info threads`, fault message), interpret it
  directly: wave state, stop reason, faulting instruction and registers.
