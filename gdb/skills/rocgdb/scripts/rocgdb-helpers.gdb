# rocgdb-helpers.gdb: convenience commands for AMD GPU debugging with ROCgdb.
# Load with:  rocgdb -x rocgdb-helpers.gdb ...   or   (gdb) source rocgdb-helpers.gdb
# All commands are read-only except gpu-setup (debugger settings only).

define gpu-setup
  set pagination off
  set print pretty on
  set breakpoint pending on
  set amdgpu precise-memory on
  catch hiperr
  show amdgpu version
  show amdgpu precise-memory
end
document gpu-setup
Recommended session settings: no paging, pending breakpoints, precise memory
reporting, and a catchpoint on HIP API errors.  Run before 'run'/'attach'.
end

define gpu-overview
  info agents
  info queues
  info dispatches -full
  info threads
end
document gpu-overview
Show agents, queues, dispatches (with LDS/scratch sizes and kernarg address) and
all CPU threads / GPU waves.
end

define gpu-where
  printf "wave-pos=%s  lane=%d/%d  item-in-group=%s\n", $_dispatch_pos, $_lane, $_lane_count, $_lane_workgroup_pos
  p threadIdx
  p blockIdx
  p blockDim
  p gridDim
  bt
end
document gpu-where
Print the selected wave/lane position (work-group, work-item, lane) and backtrace.
Requires a GPU wave to be selected.
end

define gpu-fault
  printf "--- stop context ---\n"
  gpu-where
  printf "--- precise memory ---\n"
  show amdgpu precise-memory
  printf "--- instructions around PC (culprit is usually the one before =>) ---\n"
  x/4i $pc-8
  printf "--- wave state ---\n"
  info registers system
  p/x $exec
  printf "--- active lanes ---\n"
  info lanes -active
end
document gpu-fault
One-shot triage after a GPU signal (SIGSEGV/SIGBUS/SIGILL/SIGFPE/SIGABRT) or in a core
file: position, faulting instruction, system registers, exec mask, active lanes.
end

python
class GpuLanes(gdb.Command):
    """Run a command in every active lane of the selected wave, e.g.: gpu-lanes p gid"""
    def __init__(self):
        super(GpuLanes, self).__init__("gpu-lanes", gdb.COMMAND_USER)
    def invoke(self, arg, from_tty):
        if not arg:
            raise gdb.GdbError("usage: gpu-lanes <command>, e.g. gpu-lanes p gid")
        gdb.execute("lane apply all -active -s -q -- " + arg, from_tty)
GpuLanes()
end

define gpu-waves
  thread apply all -s -q -- bt 1
end
document gpu-waves
One-frame backtrace of every CPU thread and GPU wave (hang / barrier analysis).
end
