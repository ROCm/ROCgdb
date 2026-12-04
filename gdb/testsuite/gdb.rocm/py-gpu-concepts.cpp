/* Copyright 2026 Free Software Foundation, Inc.
   Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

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
#include <stdio.h>
#include <stdlib.h>
#include "gdb_watchdog.h"

#define CHECK(cmd)                                                            \
  {                                                                           \
    hipError_t error = cmd;                                                   \
    if (error != hipSuccess)                                                  \
      {                                                                       \
	fprintf (stderr, "error: '%s'(%d) at %s:%d\n",                        \
		 hipGetErrorString (error), error, __FILE__, __LINE__);       \
	exit (EXIT_FAILURE);                                                  \
      }                                                                       \
  }

__device__ void __attribute__ ((noinline, optnone))
divergent_hook (int *out, int tid, int val)
{
  out[tid] = val; /* break-divergent */
}

__global__ void
py_test_kernel (int *out_buf)
{
  __shared__ int lds_buf[64];

  int tid = threadIdx.x;
  int val = tid * 10 + 1;

  lds_buf[tid] = 0x1000 + tid;
  __threadfence_block ();
  __syncthreads ();

  int lds_val = lds_buf[tid];
  out_buf[tid] = lds_val; /* break-uniform */

  if ((tid % 2) == 0)
    divergent_hook (out_buf, tid, val);
}

int
main ()
{
  gdb_watchdog (30);

  int *d_out = nullptr;
  CHECK (hipMalloc (&d_out, 64 * sizeof (int)));

  hipLaunchKernelGGL (py_test_kernel, dim3 (1), dim3 (64), 0, 0, d_out);
  CHECK (hipDeviceSynchronize ());

  CHECK (hipFree (d_out));
  return 0;
}
