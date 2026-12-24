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

__global__ void
kern_null_load ()
{
  volatile int *p = nullptr;
  [[maybe_unused]] int v = *p;
}

__global__ void
kern_s_trap ()
{
  asm volatile ("s_trap 2");
}

__global__ void
kern_illegal ()
{
  /* 0xdeadbeef is a known invalid instruction encoding.  */
  asm volatile (".byte 0xef, 0xbe, 0xad, 0xde");
}

int
main (int argc, char **argv)
{
  if (argc > 1 && strcmp (argv[1], "s_trap") == 0)
    kern_s_trap<<<1, 1>>> ();
  else if (argc > 1 && strcmp (argv[1], "illegal-inst") == 0)
    kern_illegal<<<1, 1>>> ();
  else
    kern_null_load<<<1, 1>>> ();

  return hipDeviceSynchronize () != hipSuccess;
}
