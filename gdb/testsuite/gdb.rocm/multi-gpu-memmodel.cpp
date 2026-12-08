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

struct shared_state
{
  int payload;
  unsigned int counter;
  int seen_payload;
  unsigned int seen_counter;
};

__global__ void
publish_kernel (shared_state *state, int value)
{
  state->payload = value;
  __threadfence_system ();
  NOP (0);		/* Break after fence.  */
  atomicAdd_system (&state->counter, 0x55555555u);
  WAIT_MEM;

  /* Devices without precise memory can miss watchpoints near the end
     of a kernel.  Give the watchpoint time to be reported.  */
  for (int i = 0; i < 100000; ++i)
    __builtin_amdgcn_s_sleep (8);
}

__global__ void
observe_kernel (shared_state *state)
{
  state->seen_counter
    = __hip_atomic_load (&state->counter, __ATOMIC_ACQUIRE,
			 __HIP_MEMORY_SCOPE_SYSTEM);
  state->seen_payload = state->payload;
  WAIT_MEM;
  NOP (0);		/* Break after peer read.  */
}

/* Inspected by GDB.  Keep the array pointer in memory even with
   optimization; hipGetDeviceCount takes an int *.  */
int num_devices;
/* 0: no peer access, 1: usable, 2: no fine-grained allocation support.  */
int *volatile usable;

int
main ()
{
  CHECK (hipGetDeviceCount (&num_devices));
  usable = new int[num_devices] ();

  if (num_devices >= 2)
    for (int dev = 0; dev < num_devices; ++dev)
      {
	int access, fine_grain;
	int next = (dev + 1) % num_devices;
	CHECK (hipDeviceCanAccessPeer (&access, next, dev));
	CHECK (hipDeviceGetAttribute (&fine_grain,
				      hipDeviceAttributeFineGrainSupport,
				      dev));
	usable[dev] = !access ? 0 : fine_grain ? 1 : 2;
      }

  HOST_NOP;		/* Break after device query.  */
  for (int dev = 0; dev < num_devices; ++dev)
    {
      if (usable[dev] != 1)
	continue;

      int next = (dev + 1) % num_devices;
      int value = 100 + dev;
      shared_state initial = {0, 0x55555555u, 0, 0};
      void *raw;
      CHECK (hipSetDevice (dev));
      CHECK (hipExtMallocWithFlags (&raw, sizeof (shared_state),
				    hipDeviceMallocFinegrained));
      auto *state = (shared_state *) raw;
      CHECK (hipMemcpy (state, &initial, sizeof (initial),
			hipMemcpyHostToDevice));

      publish_kernel<<<1, 1>>> (state, value);
      CHECK (hipGetLastError ());
      /* Serialize the kernels so stops are deterministic.  This
	 tests debugging the fence and atomic, not whether removing
	 the fence would change what the reader sees.  */
      CHECK (hipDeviceSynchronize ());

      CHECK (hipSetDevice (next));
      CHECK (hipDeviceEnablePeerAccess (dev, 0));
      observe_kernel<<<1, 1>>> (state);
      CHECK (hipGetLastError ());
      CHECK (hipDeviceSynchronize ());

      CHECK (hipSetDevice (dev));
      shared_state result;
      CHECK (hipMemcpy (&result, state, sizeof (result),
			hipMemcpyDeviceToHost));
      CHECK (hipFree (state));

      if (result.seen_payload != value || result.seen_counter != 0xaaaaaaaau)
	{
	  fprintf (stderr, "GPU %d reading GPU %d: payload %d, counter %#x\n",
		   next, dev, result.seen_payload, result.seen_counter);
	  return 1;
	}
    }

  delete[] usable;
  return 0;
}
