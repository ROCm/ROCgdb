# rocgdb skill

An agent skill (Claude Code / OpenCode / any SKILL.md-aware agent) for debugging AMD GPU programs
with **ROCgdb** and the **ROCr Debug Agent**: live debugging, attaching to hangs, GPU core dumps,
and crash reports. Written for four personas: GPU kernel developers, math-library developers, AI
framework developers, and ROCm runtime developers.

## Layout
```
rocgdb/
├── SKILL.md                         # router: symptom → tool, persona, core commands, golden rules
├── references/
│   ├── commands.md                  # full command/option/convenience-variable reference
│   ├── live-debugging.md            # recipes: fault, assert, wrong result, divergence, LDS, hang, HIP errors, FP, watch
│   ├── core-dumps.md                # gcore, ROCr GPU cores, roccoremerge, triage, remote cores
│   ├── debug-agent.md               # HSA_TOOLS_LIB / ROCM_DEBUG_AGENT_OPTIONS, reading reports
│   ├── isa-and-registers.md         # registers, $mode/$trapsts bits, signals, decoding faulting instr
│   ├── personas.md                  # per-persona playbooks
│   └── environment.md               # env vars, compiler flags, containers, troubleshooting
├── scripts/rocgdb-helpers.gdb       # gpu-setup / gpu-overview / gpu-where / gpu-fault / gpu-lanes / gpu-waves
└── evals/evals.json                 # test prompts with expected behaviour
```

## Install
```bash
cp -r rocgdb ~/.claude/skills/           # Claude Code
cp -r rocgdb ~/.config/opencode/skills/  # OpenCode (or <project>/.opencode/skills/)
```

## Validation
Commands and outputs were run on ROCm 10.1 (`GNU gdb (ROCm-10.1.0) 16.3`, ROCdbgapi 0.80.0) on
8× MI300X (gfx942), and cross-checked against `ROCgdb/gdb/doc/gdb.texinfo`, the
`gdb.rocm` testsuite, `rocr-debug-agent` sources and ROCr `flag.h` / `amd_core_dump.cpp`.

Core claims (precise-memory determinism, the exact `break -lane` error text, `$trapsts` bit
decoding, the debug-agent PC-points-past-the-fault rule) were additionally spot-re-verified live
on ROCm 10.2 rocgdb (`GNU gdb (ROCm-10.2.0) 16.3`) on 4× MI210 (gfx90a).

Differences between this build and the manual are listed under "Build-specific facts" in SKILL.md
(`break -lane`, `lane find`, `laas` are not available; use `$_lane` conditions and `lane apply`).

## Helper script quick use
```bash
rocgdb -x ~/.claude/skills/rocgdb/scripts/rocgdb-helpers.gdb -ex gpu-setup -ex run --args ./app
(gdb) gpu-fault          # after a GPU signal or in a core
(gdb) gpu-lanes p gid    # value in every active lane
```
