/* Copyright 2026 Free Software Foundation, Inc.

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

/* Zero-initialized data, in .bss.  */
int global_b = 0;

/* A tentative definition: Microsoft cl makes it common data, which the
   linker allocates in a contribution of its own module.  */
int global_common;

/* Thread-local data.  */
__declspec (thread) int global_tls_b = 13;

int
in_b (void)
{
  global_b = 14;
  global_common = 15;
  return global_b + global_common + global_tls_b; /* read globals */
}
