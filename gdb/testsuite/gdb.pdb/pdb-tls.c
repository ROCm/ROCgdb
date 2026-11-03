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

#include <windows.h>

__declspec (thread) int thread_value = 57;
static __declspec (thread) int file_thread_value = 3;

void
checkpoint (void)
{
}

static DWORD WINAPI
worker (LPVOID arg)
{
  thread_value = 100;
  file_thread_value = 4;
  checkpoint ();
  return 0;
}

int
main (void)
{
  HANDLE h = CreateThread (NULL, 0, worker, NULL, 0, NULL);
  WaitForSingleObject (h, INFINITE);
  CloseHandle (h);
  return thread_value + file_thread_value != 60;
}
