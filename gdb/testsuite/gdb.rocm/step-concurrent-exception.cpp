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

#include "hip/hip_runtime.h"
#include <string.h>

/* The sleep gives us a few instructions between the kernel entry and the
   faulting instruction, so that the instruction under test is reached with
   a plain single-step rather than as the first, displaced, step.  */

__global__ void
kern_s_trap ()
{
  __builtin_amdgcn_s_sleep (8);
  asm volatile ("s_trap 2");
}

__global__ void
kern_null_load ()
{
  __builtin_amdgcn_s_sleep (8);
  volatile int *p = nullptr;
  int v = *p;
  (void) v;
}

int
main (int argc, char **argv)
{
  if (argc > 1 && strcmp (argv[1], "null-load") == 0)
    kern_null_load<<<1, 1>>> ();
  else
    kern_s_trap<<<1, 1>>> ();

  return hipDeviceSynchronize () != hipSuccess;
}
