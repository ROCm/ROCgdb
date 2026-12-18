# AMDGPU registers, signals and ISA-level debugging

## Register groups
```gdb
info registers scalar        # s0..sN (uniform per wave), plus special scalars
info registers vector        # v0..vN (one 32-bit value per lane); a0..aN AccVGPRs on CDNA (MI100+)
info registers system        # mode, trapsts, xnack_mask, flat_scratch, status (+ m0, ttmp*)
info registers trap          # ttmp* trap temporaries (filled by trap handler / KFD)
maint print reggroups
```

| Register | What it tells you |
|---|---|
| `$pc` | Next instruction (wave). After an exception, the instruction *before* it is the culprit |
| `$exec` (64-bit, or 32 in wave32) | Active-lane mask. Bit *i* = lane *i* executes vector ops |
| `$vcc` | Vector condition code (per-lane compare result) |
| `$scc` (in `status.SCC`) | Scalar condition code |
| `$m0` | Misc: LDS limits, `s_movrel` index, GDS, sendmsg |
| `$vN`, `$vN[lane]` | Per-lane values. `p/x $v2[13]`, `p/f $v7[3]` |
| `$aN` | Accumulation VGPRs (MFMA results on CDNA) |
| `$sN` | Uniform values. The kernel-arg pointer is usually in s[0:1] or s[4:5] at entry; see the kernel descriptor |
| `$flat_scratch` | Scratch base (private memory) |
| `$xnack_mask` | Lanes with pending XNACK retry (page-fault replay) |
| `$status` | Wave state bits: `SCC EXECZ VCCZ IN_BARRIER HALT TRAP TRAP_EN VALID SCRATCH_EN IDLE ...` |
| `$mode` | FP rounding/denorm, `DX10_CLAMP`, `IEEE`, **exception enables `EXCP_EN.*`** |
| `$trapsts` | Sticky exception status: `EXCP.INVALID DENORM DIV0 OVERFLOW UNDERFLOW INEXACT INT_DIV0 ADDR_WATCH MEM_VIOL`, `ILLEGAL_INST`, `XNACK_ERROR`, `EXCP_CYCLE` |
| `$trap_ctrl` (gfx12) | Exception enables moved here from `$mode` |

`ptype $mode` / `ptype $trapsts` / `ptype $status` print the bitfield layout of the current arch.
Printing them decodes the set bits, e.g. `trapsts 0x90000100 [ EXCP.MEM_VIOL XNACK_ERROR DP_RATE=FULL ]`.

gfx9 (`gfx942`) `$mode` bits: FP_ROUND.32 @0-1, FP_ROUND.64_16 @2-3, FP_DENORM.32 @4-5,
FP_DENORM.64_16 @6-7, DX10_CLAMP @8, IEEE @9, EXCP_EN.INVALID @12, .DENORM @13, .DIV0 @14,
.OVERFLOW @15, .UNDERFLOW @16, .INEXACT @17, .INT_DIV0 @18, .ADDR_WATCH @19.

## Signals ↔ hardware events

| Wave signal | Cause |
|---|---|
| SIGSEGV | Global/flat access to an unmapped page or with the wrong permission (`EXCP.MEM_VIOL`) |
| SIGBUS | Address outside the GPU virtual range |
| SIGILL | Illegal instruction (`ILLEGAL_INST`): corrupted code, wrong target arch, jump to data |
| SIGFPE | Enabled FP/int exception (see `$mode` / `$trapsts`) |
| SIGABRT | `s_trap 2`: `assert()`, `__builtin_trap()`, `abort()` |
| SIGTRAP | `s_trap 3` (`__builtin_debugtrap()`, only when a debugger is attached), breakpoints, single-step |

After any of SIGSEGV/SIGBUS/SIGILL/SIGFPE/SIGABRT is delivered, ROCr marks the **queue** in error.
Every wave on it is inhibited and the app is usually aborted by the runtime's callback.
`handle SIGSEGV nostop noprint pass` does not make the queue usable. `signal 0` suppresses delivery
(where the arch allows), but the computation is still wrong.
One instruction can raise several signals. They are reported one per continue.

## Reading the faulting instruction
```gdb
x/2i $pc-8                     # usually enough (most instrs 4 or 8 bytes)
x/6i $pc-20
disassemble /s $pc-64,$pc+16   # with source lines
disassemble /r                 # raw bytes too
display/i $pc                  # with stepi
```
Decoding memory ops (lane *i*):
| Instruction family | Address |
|---|---|
| `flat_*/global_* v[a:a+1], ..., off` | `((u64)v[a+1][i] << 32) \| v[a][i]` |
| `global_* vX, ..., s[b:b+1]` | `s[b:b+1] + zext(vX[i]) + imm offset` |
| `buffer_* ..., s[r:r+3] (V#)` | buffer resource base (`s[r]`, `s[r+1]&0xffff`) + `voffset` + `soffset` + `offset` |
| `scratch_*` | private (`private_lane#`) |
| `ds_*` | LDS (`local#`) address in `vX[i]` + offset |
| `s_load_*/s_buffer_load_*` | scalar loads: `s[b:b+1]` + offset (kernargs, constants) |

```gdb
# Example: culprit = flat_store_dword v[0:1], v2
lane apply all -active -s -q -- p/x ((unsigned long)$v1[$_lane] << 32) | $v0[$_lane]
```

`s_waitcnt vmcnt(0)` after a store: imprecise faults often show up here or at `s_endpgm`. Enable
precise memory.

## Stepping at ISA level
```gdb
set scheduler-locking step
display/i $pc
stepi           # one instruction for the whole wave
nexti           # step over s_call / s_swappc_b64
p/x $exec       # watch it change at s_and_saveexec / s_or_b64 exec / s_cbranch_execz
```
- Do not place breakpoints inside `s_clause` groups.
- ROCgdb cannot debug past `s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)` (gfx11+ kernel tail).
- Stepping or resuming from an illegal instruction may behave differently from real hardware.

## Kernel arguments without debug info
At kernel entry, the kernarg pointer is in the SGPR pair that the kernel descriptor enables
(commonly `s[0:1]` for HIP; `s[4:5]` if the private segment buffer is enabled). `info dispatches -full`
prints the **Kernel Args** address directly:
```gdb
info dispatches -full                 # → Kernel Args 0x000079723b200300
x/8gx 0x000079723b200300              # pointer args are 8 bytes each in declaration order
x/4wx 0x000079723b200300+16           # int args
```
Hidden kernargs (block counts, group sizes, etc.) follow the explicit ones.

## Generic targets / arch
- `info agents` shows the arch (`gfx942`). Code objects may be `gfx9-4-generic` etc.; ROCgdb supports
  generic targets.
- Wave size: `p warpSize` or `$_lane_count` (64 on CDNA/gfx9; RDNA can be wave32 or wave64).
- `xnack-`/`xnack+` and `sramecc` features matter. A code object built for the wrong feature set
  won't load and no breakpoint will hit. Check `info sharedlibrary` and the
  `rocminfo | grep amdgcn` target string.
