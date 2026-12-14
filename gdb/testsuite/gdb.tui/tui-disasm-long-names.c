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

#define CAT(a, b) a ## b
#define EXPAND_CAT(a) CAT(a, a)

/* A function name of 176 characters.  */
#define NAME_1 n0123456789
#define NAME_2 EXPAND_CAT(NAME_1)
#define NAME_4 EXPAND_CAT(NAME_2)
#define NAME_8 EXPAND_CAT(NAME_4)
#define NAME_16 EXPAND_CAT(NAME_8)

volatile int global;

int
NAME_16 (int i)
{
  global += i;			/* break here */
  global += i;
  return global * 2;
}

int
main (void)
{
  return NAME_16 (1);
}
