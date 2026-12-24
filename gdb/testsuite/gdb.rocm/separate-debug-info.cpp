/* Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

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
#include "rocm-test-utils.h"

__global__ void
kernel (int value, int *result)
{
  int device_value = value + 1;
  *result = device_value; /* Device breakpoint.  */
}

int
main ()
{
  int *result;
  CHECK (hipMallocManaged (&result, sizeof (*result)));
  *result = -1;
  int host_value = 41;
  HOST_NOP; /* Host breakpoint.  */
  hipLaunchKernelGGL (kernel, dim3 (1), dim3 (1), 0, 0, host_value, result);
  CHECK (hipGetLastError ());
  CHECK (hipDeviceSynchronize ());
  int status = *result == 42 ? EXIT_SUCCESS : EXIT_FAILURE;
  CHECK (hipFree (result));
  return status;
}
