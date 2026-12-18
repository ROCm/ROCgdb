# ROCr Debug Agent (librocm-debug-agent)

A ROCr tools library that uses ROCdbgapi **in-process**. On a GPU queue error it prints the state of
the faulting waves (or all waves): registers, LDS and disassembly with source lines. It needs no
debugger session, which makes it ideal for CI, clusters, and first triage.

## Enable
```sh
HSA_TOOLS_LIB=librocm-debug-agent.so.2 ./app                 # on the default lib path
HSA_TOOLS_LIB=/opt/rocm/lib/librocm-debug-agent.so.2 ./app   # explicit
ROCM_DEBUG_AGENT_OPTIONS="--precise-memory --output=agent.%p.log" \
  HSA_TOOLS_LIB=librocm-debug-agent.so.2 ./app
```
- Build with `-ggdb` (or `-g`) to get source interleaved with disassembly. `-O0` makes it intuitive.
  Without debug info you get instructions starting at the PC.
- Combine with `HSA_TOOLS_LIB="libA.so libB.so"` if other tools are loaded. `HSA_TOOLS_REPORT_LOAD_FAILURE=1`
  shows why a tool lib failed to load.
- **Do not use under rocgdb.** The agent's `amd_dbgapi_process_attach` fails with `rc=-10` and aborts.
- Python apps: `HSA_TOOLS_LIB=... python train.py`. The environment is inherited by workers and ranks;
  use `%p` in `--output` to separate them.

## Options (`ROCM_DEBUG_AGENT_OPTIONS`)
| Option | Meaning |
|---|---|
| `-a`, `--all` | Print **all** waves, not just those with an exception |
| `-p`, `--precise-memory` | Precise memory: PC is right after the faulting memory instruction |
| `-e`, `--precise-alu-exceptions` | Precise ALU exception PC (if HW supports) |
| `-s [DIR]`, `--save-code-objects[=DIR]` | Save every loaded code object (file named after its URI). DIR accepts `%` tokens |
| `-c`, `--load-all-code-objects` | Parse code objects as they load (vs. on demand) |
| `-z`, `--lazy` | Inspect code objects only after an exception (cheaper); incompatible with `-c` |
| `-o FILE`, `--output=FILE` | Write the report to FILE instead of stderr. `%` tokens supported |
| `-d`, `--disable-linux-signals` | Don't install the SIGQUIT handler, so Ctrl-\\ gives a normal core |
| `-l LEVEL`, `--log-level=LEVEL` | `none` (default) / `info` / `warning` / `error` for agent and dbgapi logs |
| `-h`, `--help` | Print usage and abort |

`%` tokens (ROCm 10.1+, agent 2.2): `%p` pid, `%h` host, `%t` epoch secs, `%e` exe name, `%u` uid,
`%g` gid, `%%` literal.

## Triggers
- **Memory fault**: `System event (HSA_AMD_GPU_MEMORY_FAULT_EVENT: ...)` plus `Faulting page:` and
  waves with `reason: MEMORY_VIOLATION`.
- **Assert trap**: `s_trap 2` (`assert`, `__builtin_trap`) → `reason: ASSERT_TRAP`.
- **Illegal instruction** → `reason: ILLEGAL_INSTRUCTION`.
- **SIGQUIT** (`kill -QUIT <pid>` or Ctrl-\\): snapshot of **all** waves while the app runs.
  This is the go-to tool for **hangs**. Waves show `(running)`.

## Reading the report
```
Queue error (HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception.)
--------------------------------------------------------
wave_1: pc=0x7b4f4374a8c0 (kernel_code_entry=0x7b4f4374a300 <bad_kernel(int*, int const*, int)>,
        kernargs=0x7b0f0fa00300) (stopped, reason: MEMORY_VIOLATION)

system registers:  m0 status trapsts mode ttmp4..ttmp13 exec vcc xnack_mask flat_scratch
scalar registers:  s0..sN
vector registers:  v0: [0] ... [63] ...
Local memory content:   0x0000: ...                        (LDS of the work-group)

Disassembly for function bad_kernel(int*, int const*, int):
    code object: file:///path/app#offset=8192&size=34184
    loaded at: [0x...-0x...]
/path/t.cpp:
12        out[gid] = local + in[gid];
    0x... <+1464>:    flat_store_dword v[0:1], v2
 => 0x... <+1472>:    s_endpgm
```
How to interpret:
1. `reason:` is the event type. `pc` is the **next** instruction, so the instruction above `=>` is
   the culprit (exact with `--precise-memory`).
2. Decode the culprit's operands with the register dump. For `flat_store_dword v[0:1], v2`, the
   address of lane *i* is `(v1[i] << 32) | v0[i]`. Lanes with a bad address show null or garbage high bits.
3. `exec` tells which lanes were active. Only those lanes' vector values are meaningful.
4. `kernargs=` is the kernel-argument segment address. With rocgdb on a core you can
   `x/8gx <kernargs>` to see pointer arguments.
5. Memory faults don't name the wave. Each wave in the report has its own `reason`, so look for
   `MEMORY_VIOLATION`.
6. Without `-p`, `=>` may sit many instructions after the access (often `s_endpgm` or `s_waitcnt`).

## Recipes
```sh
# CI triage: precise, saved per-process, keep code objects for later disassembly
ROCM_DEBUG_AGENT_OPTIONS="-p -o crash.%e.%p.log -s co.%p" \
  HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 HSA_TOOLS_LIB=librocm-debug-agent.so.2 ./app

# Hang snapshot
HSA_TOOLS_LIB=librocm-debug-agent.so.2 ./app & sleep 30; kill -QUIT $!

# Multi-rank (torchrun / mpirun)
export HSA_TOOLS_LIB=librocm-debug-agent.so.2
export ROCM_DEBUG_AGENT_OPTIONS="--precise-memory --output=/tmp/agent.%h.%p.log"
torchrun --nproc_per_node=8 train.py
```
Limitations: disassembly is only shown when the PC is inside a known code object. Source
correlation needs a `libdw` that understands the code object's DWARF.
