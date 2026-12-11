/* This testcase is part of GDB, the GNU debugger.

   Copyright 2026 Free Software Foundation, Inc.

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
#include "rocm-test-utils.h"

/* Volatile so that optimization keeps every store and the kernel
   breakpoint lines stay distinct.  */
__device__ volatile int device_sink;

/* Watched by the test with a software watchpoint.  Volatile so that
   LTO does not remove the otherwise write-only variable.  */
volatile int watched_global;

__global__ void
kernel ()
{
  device_sink = 1; /* Break here first.  */

  for (int i = 0; i < 20; i++)
    device_sink += i;

  device_sink = 2; /* Break here second.  */
}

int
main ()
{
  kernel<<<1, 1>>> ();
  CHECK (hipDeviceSynchronize ());

  watched_global = 1;
  return 0;
}
