/* Copyright (C) 2023-2026 Free Software Foundation, Inc.
   Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.

   This file is part of GDB.

   This program is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3 of the License, or
   (at your option) any later version.

   This program is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with this program.  If not, see <http://www.gnu.org/licenses/>.  */

#include <hip/hip_runtime.h>
#include <vector>
#include <stdio.h>
#include <stdlib.h>
#include "gdb_watchdog.h"
#include "rocm-test-utils.h"

/* Number of waves launched for each of the two kernels.  */
constexpr int num_waves = 2;

/* Number of waves launched in total, for "kern" and "aux_kernel".  */
constexpr int total_waves = 2 * num_waves;

/* Number of waves, from both kernels, that have started running.  */
__device__ int waves_arrived = 0;

/* Record that the calling wave is running.  Must be called by a single
   lane per wave.  */

__device__ void
wave_arrive ()
{
  atomicAdd (&waves_arrived, 1);
}

/* Wait until every wave of both kernels is running.  */

__device__ void
wait_all_waves ()
{
  while (atomicAdd (&waves_arrived, 0) < total_waves)
    {
      /* Sleep a bit to avoid hogging the GPU.  */
      __builtin_amdgcn_s_sleep (64);
    }
}

__device__ int __attribute__ ((optnone))
bar ()
{
  return threadIdx.x;
}

__device__ int __attribute__ ((optnone))
baz ()
{
  return 0;
}

__device__ int
foo ()
{
  if (blockIdx.x % 2 == 0)
    return bar ();
  else
    return baz ();
}

__global__ void
kern (int *ret, int n)
{
  /* The workgroups are not guaranteed to be dispatched at the same time.
     Make sure all the waves GDB expects to see exist before any of them can
     reach a breakpoint in bar or baz.  Each workgroup is a single wave,
     because main launches the kernels with a block size of warpSize.  */
  if (threadIdx.x == 0)
    {
      wave_arrive ();
      wait_all_waves ();
    }
  __syncthreads ();

  size_t global_idx = threadIdx.x + (blockIdx.x * blockDim.x);
  if (global_idx < n)
    ret[global_idx] = foo ();
}

/* Secondary kernel, meant to run concurrently on a separate stream.  */

__global__ void
aux_kernel ()
{
  if (threadIdx.x == 0)
    wave_arrive ();

  while (1)
    __builtin_amdgcn_s_sleep (1);
}

int
main (int argc, char* argv[])
{
  /* So that the "kern" waves don't wait forever if another wave never
     starts.  */
  gdb_watchdog (30);

  int device_id;
  CHECK (hipGetDevice (&device_id));
  hipDeviceProp_t props;
  CHECK (hipGetDeviceProperties (&props, device_id));

  int *dev_buf;
  CHECK (hipMalloc (&dev_buf, num_waves * props.warpSize * sizeof (int)));

  hipStream_t st1;
  hipStream_t st2;
  CHECK (hipStreamCreate (&st1));
  CHECK (hipStreamCreate (&st2));

  aux_kernel<<<num_waves, props.warpSize, 0, st1>>> ();
  kern<<<num_waves, props.warpSize, 0, st2>>> (dev_buf,
					       num_waves * props.warpSize);
  CHECK (hipStreamSynchronize (st2));

  std::vector<int> result (num_waves * props.warpSize);
  CHECK (hipMemcpy (result.data (), dev_buf,
		    num_waves * props.warpSize * sizeof (int),
		    hipMemcpyDeviceToHost));

}
