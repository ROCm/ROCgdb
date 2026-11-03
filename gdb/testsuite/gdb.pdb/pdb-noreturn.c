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

#include <stdlib.h>

volatile int counter;

/* Same signature as never_returns, so both share one TPI record.  */

__declspec (noinline) void
checkpoint (void)
{
  counter++;
}

__declspec (noreturn) __declspec (noinline) void
never_returns (void)
{
  counter++;
  exit (3);
}

int
main (void)
{
  checkpoint ();
  if (counter == 1)
    never_returns ();
  return 0;
}
