# Environment variables, setup & troubleshooting

## Variables that matter for debugging

| Variable | Component | Effect / when to use |
|---|---|---|
| `HSA_TOOLS_LIB=librocm-debug-agent.so.2` | ROCr | Load the debug agent (not under rocgdb) |
| `ROCM_DEBUG_AGENT_OPTIONS="..."` | debug agent | `-a -p -e -s[DIR] -c -z -o FILE -d -l LEVEL` (see debug-agent.md) |
| `HSA_TOOLS_REPORT_LOAD_FAILURE=1` | ROCr | Explain why a tools lib didn't load |
| `HSA_ENABLE_DEBUG=1` | ROCr | Wave position metadata for attach/cores; marginal launch overhead |
| `HSA_COREDUMP_PATTERN=...` | ROCr | GPU core file name / `\|pipe` |
| `HSA_ENABLE_LIGHTWEIGHT_COREDUMP=1` | ROCr | Small GPU cores (no VRAM contents) |
| `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1` | ROCr | No GPU core on fault |
| `HSA_COREDUMP_SHOW_PROGRESS=1` | ROCr | Progress for big dumps |
| `HSA_ENABLE_SDMA=0` | ROCr | Copies via blit kernels instead of DMA, so watchpoints see copy writes |
| `HSA_XNACK=1` | ROCr | Enable XNACK (page-fault retry; needed for HMM/managed memory on MI200/MI300) |
| `HIP_ENABLE_DEFERRED_LOADING=0` | CLR/HIP | Load all code objects at startup, so breakpoints resolve immediately (more open files; unsafe with fork) |
| `AMD_SERIALIZE_KERNEL=3` | CLR | Wait before/after every launch; makes async errors surface at the culprit |
| `AMD_SERIALIZE_COPY=3` | CLR | Same for copies |
| `HIP_LAUNCH_BLOCKING=1` | CLR | Same as AMD_SERIALIZE_KERNEL=2 |
| `AMD_LOG_LEVEL=1..5`, `AMD_LOG_MASK`, `AMD_LOG_LEVEL_FILE` | CLR | Runtime logging (3 = info with API calls/launches) |
| `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` | HIP/ROCr | Limit GPUs (less noise, avoids busy-agent conflicts) |
| `GPU_MAX_HW_QUEUES=1` | CLR | Fewer HW queues; simpler queue picture |

Shell / kernel:
```sh
ulimit -c unlimited                                  # cores (host and GPU)
sudo sysctl kernel.core_pattern=/proc/%p/cwd/core.%p # host core next to the app (not apport)
cat /proc/sys/kernel/yama/ptrace_scope               # must be 0 to attach to non-children (or use sudo)
```

## Compiler flags
| Flag | Why |
|---|---|
| `-g` / `-ggdb` | Device + host DWARF (variables, lines, call frames) |
| `-O0` | Reliable variables and lines. `-O1+` gives `<optimized out>` and merged lines |
| `-gline-tables-only` | Lines only. Smaller, but no locals |
| `--offload-arch=gfx942` (only what you need) | Fewer code objects; must match the GPU (check `rocminfo`) |
| `-fgpu-rdc` | Separate compilation. Fine for debugging; symbols cross TUs |
| `-mllvm -amdgpu-spill-cfi-saved-regs` | Added automatically with `-g`. Keeps CFI valid for backtraces |
| `-save-temps` | Keep `.s` ISA for comparison with the disassembly |

Get ISA offline: extract the device code objects embedded in a binary, then disassemble:
```sh
/opt/rocm/llvm/bin/llvm-objdump --offloading ./app      # writes app.0.hip-amdgcn-amd-amdhsa--gfx942
/opt/rocm/llvm/bin/llvm-objdump -d --source app.0.hip-amdgcn-amd-amdhsa--gfx942
```
(Older ROCm: `roc-obj-ls` / `roc-obj-extract`, or `clang-offload-bundler --unbundle`.) Debug-agent
`--save-code-objects` files can be disassembled the same way.

## Containers
- Map `/dev/kfd` and the needed `/dev/dri/renderD*` (and `/dev/dri/card*`).
- Add `--cap-add=SYS_PTRACE --security-opt seccomp=unconfined`.
- Group: `render` (Ubuntu ≥ 20.04) or `video`.
- One rocgdb per GPU device set. Use disjoint device sets per container to debug in parallel.

## Troubleshooting rocgdb

| Symptom | Fix |
|---|---|
| Breakpoint stays `pending`, never hits | Kernel not launched yet, wrong name (templates/`extern "C"`), code object for another arch, or deferred loading → stop later, check `info sharedlibrary`, try `HIP_ENABLE_DEFERRED_LOADING=0` |
| Line breakpoint hits the "wrong" place first | Pending line resolved against another code object. Use function names |
| `<optimized out>` everywhere | Build `-O0 -g`. Otherwise read registers and disassembly |
| No `AMDGPU Wave` threads after attach | Waves already finished, or another debugger owns the GPU (`agent is busy`). Check `info agents` |
| `(?,?,?)/?` in wave names | Started without `HSA_ENABLE_DEBUG=1` before attach (gfx90a etc.) |
| `warning: precise memory ... could not be enabled` | HW/KFD lacks support. The PC is not exact |
| `invalid explicit location argument, "-lane"` | Build lacks `-lane`. Use `if $_lane == N` |
| Debugger seems stuck on `next`/`stepi` | Wave waiting on others under `scheduler-locking on`. Ctrl-C, `set scheduler-locking step`/`off` |
| Ctrl-C does nothing | All CPU threads stopped and only a wave resumed. Kill rocgdb from another shell (`kill -INT` won't help); avoid that setup |
| Very slow with many waves | Use `tbreak` / conditions, delete breakpoints, smaller grid |
| `Couldn't get registers: No such process` | Inferior exited while wave events were pending. Harmless |
| `ELF file ABI version (0) is not supported` | Code Object v2. Rebuild (v3+ required) |
| `amd_dbgapi_process_attach ... failed (rc=-10)` | Debug agent loaded under rocgdb (or two dbgapi clients). Drop `HSA_TOOLS_LIB` |
| `Probes-based dynamic linker interface failed` | Harmless warning |
| Watchpoint never triggers | Set it after the runtime initialized; >4 watchpoints falls back to software; DMA copies are not seen |
| `apport: error: argument -s/--signal-number: expected one argument` / `GPU coredump: handler exited with error` on a GPU fault | System `core_pattern` pipes to `apport`, which isn't compatible with ROCr's GPU-coredump handler invocation on this config, so no GPU core is written. Set `HSA_COREDUMP_PATTERN=/path/gpucore.%p` (an explicit file, not a pipe) to bypass it |
| rocgdb internal error / assertion | Capture `set debug amd-dbgapi-lib log-level verbose` log + steps; report at https://github.com/ROCm/ROCgdb/issues |
