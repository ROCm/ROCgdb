# Persona playbooks

Pick the persona, then follow its playbook. They overlap; borrow freely.

---

## 1. GPU kernel developer (HIP / OpenMP offload / Fortran offload)

**Typical problems**: index math, bounds, LDS races, missing barriers, divergence, wrong reductions,
assert in device code, memory faults.

**Build**: `hipcc -g -O0 --offload-arch=<gfx> ...` (only the arch you debug, for faster builds and fewer
code objects). For OpenMP: `amdclang -fopenmp --offload-arch=gfx942 -g -O0`. For Fortran: `amdflang`
(the `#` address-space operator works in Fortran expressions too).

**Workflow**
1. Crash? → `set amdgpu precise-memory on`, `run`, `bt`, `x/2i $pc-8`,
   `lane apply all -active -s -- p <index>`. (live-debugging.md §A)
2. Wrong value at element *k*? → convert *k* → (`blockIdx`, `threadIdx`) → conditional breakpoint →
   `next`/`display`. (§C)
3. Shared memory? → `p tile`, `x/16wx local#0`, compare waves of the same group. (§E)
4. Divergence? → `info lanes -active/-inactive`, `p/x $exec`. (§D)
5. Need "stop only when debugging" in code → `__builtin_debugtrap()` (no-op without a debugger).

**Handy one-liners**
```gdb
set $gid = blockIdx.x*blockDim.x + threadIdx.x
lane apply all -active -s -q -- p $gid
p arr[0]@32
p/x $exec
thread apply all -s -q -- p $_dispatch_pos
```
OpenMP offload: kernels are named `__omp_offloading_<dev>_<file>_<func>_l<line>`. Use
`info functions __omp_offloading` once loaded, or `dispatch find omp`.

---

## 2. Math-library developer (rocBLAS, hipBLASLt, rocFFT, rocSOLVER, Tensile, Composable Kernel, asm kernels)

**Typical problems**: a specific size or transpose combination faults or gives wrong numbers;
kernels are `-O3`, templated, often hand-written assembly (Tensile `.co`/`.hsaco`) with **no DWARF**;
code objects are loaded at runtime from files (`hipModuleLoad`); thousands of kernel variants.

**Workflow**
1. Reproduce with the library's bench/client on the single failing case
   (e.g. `rocblas-bench -f gemm -m ... --transposeA T`, `hipblaslt-bench ...`). Print the solution or kernel name:
   `ROCBLAS_LAYER=2` (bench-style log of each call), `HIPBLASLT_LOG_MASK=32` (bench log),
   library-specific solution logging (e.g. Tensile's `TENSILE_DB`; check your version's docs), or
   `AMD_LOG_LEVEL=3`, which shows the kernel name of every launch.
2. First triage with the debug agent: `ROCM_DEBUG_AGENT_OPTIONS="-p -s co_dump"`. It saves the exact
   code object and shows the faulting ISA with full VGPR/SGPR dumps.
3. In rocgdb:
   ```gdb
   set breakpoint pending on
   set amdgpu precise-memory on
   break Cijk_Ailk_Bljk_HHS_BH_MT128x128x32_...     # mangled/asm symbol names work as minimal symbols
   run
   dispatch find Cijk                                # confirm which variant actually launched
   info dispatches -full                             # grid, workgroup, LDS (Shared), scratch, Kernel Args
   x/16gx <Kernel Args address>                      # decode A/B/C/D pointers, strides, sizes
   display/i $pc
   set scheduler-locking step
   stepi
   info registers vector                             # or p/x $v12 for one VGPR across lanes
   p/x $v12[5]
   p $a0                                             # AccVGPRs: MFMA accumulators (CDNA)
   x/32wx local#0x0                                  # LDS tile contents
   ```
4. Without symbols you can break by address: `break *0x7ffff4c31b00` (from `info sharedlibrary`
   ranges or `disassemble`).
5. Compare a good and a bad wave: `thread A`, dump VGPRs, `thread B`, dump again, then diff
   (`set logging` to files).
6. For buffer instructions, decode the V# in `s[r:r+3]` to check `num_records` (OOB returns 0 and does
   **not** fault, so wrong results with no crash point to a buffer bound).
7. FP issues (NaN in output): enable `$mode` exception bits at kernel entry (isa-and-registers.md) to
   trap the first invalid op. Check `FP_DENORM` (flush) settings in `$mode` versus expectations.

Notes:
- `-O3` kernels: `<optimized out>` is normal. Work from registers + disassembly.
- Code objects from files show in `info sharedlibrary` as `file:///.../library/kernels.co#offset=..`.
  When the library unloads modules, breakpoints go pending again.
- Precise memory slows big GEMMs heavily. Use the smallest failing size.
- Mixed-precision/MX types (FP8/FP6/FP4 on gfx950) print as native types in ROCgdb.

---

## 3. AI framework developer (PyTorch, JAX/XLA, TensorFlow, Triton, ONNX Runtime, RCCL, vLLM)

**Typical problems**: `HIP error: an illegal memory access was encountered` reported **later**, on an
unrelated op (async launches); `Memory access fault by GPU` aborting a training job; hangs in
collectives; JIT kernels (Triton/XLA) with no source; multi-process launches.

**Workflow**
1. Make errors synchronous to find the real op:
   `AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1` (PyTorch: plus `TORCH_USE_HIP_DSA=1` if built with it).
   `AMD_LOG_LEVEL=3` names the kernel at each launch (very verbose; use `AMD_LOG_LEVEL_FILE`).
2. Triage with the debug agent (no code changes, works under Python):
   ```sh
   HSA_TOOLS_LIB=librocm-debug-agent.so.2 \
   ROCM_DEBUG_AGENT_OPTIONS="--precise-memory --output=agent.%p.log" python train.py
   ```
   The report names the kernel (e.g. `triton_poi_fused_add_0`, `at::native::...`) and the faulting
   instruction.
3. Debug the Python process directly:
   ```sh
   rocgdb -ex "set breakpoint pending on" -ex "set amdgpu precise-memory on" \
          -ex "catch hiperr" --args python repro.py
   ```
   `bt` on a CPU thread shows the C++ framework frames (`at::native::...`). With `python3-dbg` or
   py-bt support you get Python frames too.
   - Break on a framework kernel: `break at::native::vectorized_elementwise_kernel` (templated; use
     `rbreak` after load or `dispatch find elementwise` while stopped).
   - Triton/JIT kernels load from `memory://` or temp files. Break **after** they load (stop at
     `catch hiperr`, a host breakpoint on `hipModuleLaunchKernel`, or `catch load`). Then
     `info functions triton_` and break by name or address.
4. Hang in a collective (RCCL) or across ranks:
   ```sh
   HSA_ENABLE_DEBUG=1 torchrun ...           # then, for the stuck rank:
   rocgdb -p <pid> -ex "info dispatches" -ex "thread apply all -s -q -- bt 3" -batch
   ```
   or `kill -QUIT <pid>` with the debug agent loaded. Waves of `ncclDevKernel_*` spinning on
   `s_sleep`/flag loads mean a peer never arrived. Compare ranks. Use `NCCL_DEBUG=INFO` (RCCL honors it).
5. Out-of-memory / bad launch configs: `catch hiperr if $_hiperr == hipErrorOutOfMemory`, then `bt`.
6. Core dumps on clusters: set `HSA_COREDUMP_PATTERN=/scratch/gpucore.%h.%p`, `ulimit -c unlimited`,
   then merge offline (core-dumps.md). Cores can be tens of GB on 192 GB GPUs. Prefer
   `HSA_ENABLE_LIGHTWEIGHT_COREDUMP=1` or the debug agent first.

Notes:
- Only one debugger client per process. Don't combine the debug agent with rocgdb, rocprofv3 PC
  sampling, or other dbgapi users.
- Many code objects: a huge `info sharedlibrary` is normal. Keep deferred loading on (the default).
- Restrict to the failing GPU: `HIP_VISIBLE_DEVICES=<n>`.

---

## 4. Runtime developer (ROCr / CLR-HIP / ROCdbgapi / KFD / compiler)

**Typical problems**: queue creation/teardown, code-object loading, signal/completion bugs, AQL packet
contents, interrupt handling, debugger/runtime interaction, core-dump generation.

**Workflow**
- Build runtimes with debug info (`-DCMAKE_BUILD_TYPE=Debug`) and point the app at them via
  `LD_LIBRARY_PATH`. Confirm with `info sharedlibrary` (no `(*)` = has symbols).
- Host-side breakpoints in runtime internals work as in plain GDB:
  ```gdb
  break rocr::AMD::AqlQueue::AqlQueue
  break rocr::core::Runtime::VMFaultHandler
  break hip::ihipModuleLaunchKernel
  break amd::roc::VirtualGPU::submitKernelInternal
  catch hiperr
  ```
- Correlate host and device views:
  ```gdb
  info queues            # Type HSA/AQL, read/write dispatch ids, ring address/size
  info dispatches -full  # kernel descriptor, kernargs, completion signal (match with AQL packet)
  x/16wx <queue Address> # raw AQL packets in the ring (64 B each)
  ```
- Queue-error path: a GPU signal → ROCr marks the queue in error → `hsa_amd_register_system_event_handler`
  callbacks → CLR `Memory access fault by GPU` → `abort()` → GPU core dump (amd_core_dump.cpp) → host
  core. Break on the callback to stop before abort.
- Debugger plumbing:
  ```gdb
  show amdgpu version
  set debug amd-dbgapi-lib log-level verbose   # or info/trace
  set debug amd-dbgapi on
  set logging file dbgapi.log
  set logging debugredirect on
  set logging enabled on
  ```
  Look for `amd-dbgapi: warning: At least one agent is busy` (another debugger, or gfx908 limits)
  and `precise ... could not be enabled` (KFD or firmware support).
- Non-stop is useful for runtime threads: `set non-stop on` before `run`. Then stop only the wave
  while ROCr's async event threads keep running.
- `HSA_ENABLE_DEBUG=1` makes the runtime set up the trap handler's ttmp registers so wave positions are
  known after attach and in cores.
- Forked children and `exec`: precise memory is inherited. Watch for
  `HIP_ENABLE_DEFERRED_LOADING=0` + fork crashes.
- Testing ROCgdb itself: `ROCgdb/gdb/testsuite/gdb.rocm/*.exp` are the authoritative examples of
  expected CLI behaviour. Run with
  `make check-gdb TESTS="gdb.rocm/precise-memory.exp"` in a configured build tree.
- Bug reports for rocgdb or dbgapi: include `show version`, `show amdgpu version`, `info agents`,
  `uname -r`, KFD/firmware versions (`cat /sys/module/amdgpu/version`, `dmesg | grep -i amdgpu`),
  and the verbose dbgapi log.
