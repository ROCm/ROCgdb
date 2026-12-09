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

#include <chrono>
#include <unistd.h>
#include <hip/hip_runtime.h>
#include "rocm-test-utils.h"

struct handoff
{
  int hold;
  int value;
  int seen;
};

/* Keep the event queued behind this kernel until the host releases it.  */

__global__ void
record_kernel (handoff *data, int value)
{
  while (__hip_atomic_load (&data->hold, __ATOMIC_ACQUIRE,
			    __HIP_MEMORY_SCOPE_SYSTEM))
    {
      WAIT_MEM;
      __builtin_amdgcn_s_sleep (8);
    }

  NOP (0);		/* Break in writer.  */
  data->value = value;
}

/* Read the payload only after the stream's event wait has completed.  */

__global__ void
wait_kernel (handoff *data)
{
  data->seen = data->value;
  WAIT_MEM;
  NOP (0);		/* Break in reader.  */
}

/* Inspected by GDB.  hipGetDeviceCount takes a plain int *.  */
int num_devices;
volatile int event_pending;
volatile int reader_pending;

/* Query STREAM without blocking forever if a dependency never clears.  */

static bool
wait_for_stream (hipStream_t stream)
{
  auto deadline
    = std::chrono::steady_clock::now () + std::chrono::seconds (30);
  while (true)
    {
      hipError_t status = hipStreamQuery (stream);
      if (status == hipSuccess)
	return true;
      if (status != hipErrorNotReady)
	CHECK (status);
      if (std::chrono::steady_clock::now () >= deadline)
	return false;
      usleep (1000);
    }
}

/* Release HOLD before reporting STATUS.  The writer may already be
   queued, and exiting through CHECK would leave it spinning.  */

static int
check_after_launch (hipError_t status, volatile int *hold)
{
  if (status == hipSuccess)
    return 0;

  __atomic_store_n (hold, 0, __ATOMIC_RELEASE);
  fprintf (stderr, "error: '%s'(%d)\n", hipGetErrorString (status), status);
  return 1;
}

int
main ()
{
  CHECK (hipGetDeviceCount (&num_devices));
  HOST_NOP;		/* Break after device query.  */
  if (num_devices < 2)
    return 0;

  /* Use host-coherent memory accessible from both devices, so this
     test does not require device-to-device memory access.  */
  void *raw;
  CHECK (hipHostMalloc (&raw, sizeof (handoff), hipHostMallocCoherent));
  auto *data = (handoff *) raw;
  for (int dev = 0; dev < num_devices; ++dev)
    {
      int next = (dev + 1) % num_devices;
      int value = 100 + dev;
      data->hold = 1;
      data->value = 0;
      data->seen = 0;

      hipStream_t writer, reader;
      hipEvent_t event;
      CHECK (hipSetDevice (dev));
      CHECK (hipStreamCreateWithFlags (&writer, hipStreamNonBlocking));
      CHECK (hipEventCreateWithFlags (&event, hipEventDisableTiming));

      /* Initialize the reader device before holding work on the writer.  */
      CHECK (hipSetDevice (next));
      CHECK (hipStreamCreateWithFlags (&reader, hipStreamNonBlocking));
      wait_kernel<<<1, 1, 0, reader>>> (data);
      CHECK (hipGetLastError ());
      if (!wait_for_stream (reader))
	{
	  fprintf (stderr, "GPU %d reader warm-up did not finish\n", next);
	  return 1;
	}

      CHECK (hipSetDevice (dev));
      record_kernel<<<1, 1, 0, writer>>> (data, value);
      if (check_after_launch (hipGetLastError (), &data->hold)
	  || check_after_launch (hipEventRecord (event, writer),
				 &data->hold)
	  || check_after_launch (hipSetDevice (next), &data->hold)
	  || check_after_launch (hipStreamWaitEvent (reader, event, 0),
				 &data->hold))
	return 1;
      wait_kernel<<<1, 1, 0, reader>>> (data);
      if (check_after_launch (hipGetLastError (), &data->hold))
	return 1;

      hipError_t event_status = hipEventQuery (event);
      hipError_t reader_status = hipStreamQuery (reader);
      event_pending = event_status == hipErrorNotReady;
      reader_pending = reader_status == hipErrorNotReady;
      HOST_NOP;		/* Break with event wait queued.  */
      __atomic_store_n (&data->hold, 0, __ATOMIC_RELEASE);
      if (!event_pending || !reader_pending)
	{
	  fprintf (stderr, "GPU %d event status %d, GPU %d stream status %d\n",
		   dev, event_status, next, reader_status);
	  return 1;
	}

      if (!wait_for_stream (reader))
	{
	  fprintf (stderr, "GPU %d did not finish waiting for GPU %d\n",
		   next, dev);
	  return 1;
	}
      CHECK (hipStreamDestroy (reader));
      CHECK (hipSetDevice (dev));
      if (!wait_for_stream (writer))
	{
	  fprintf (stderr, "GPU %d writer stream did not finish\n", dev);
	  return 1;
	}
      CHECK (hipStreamDestroy (writer));
      CHECK (hipEventDestroy (event));
      if (data->seen != value)
	{
	  fprintf (stderr, "GPU %d read %d from GPU %d, expected %d\n",
		   next, data->seen, dev, value);
	  return 1;
	}
      /* The handoff is complete.  GDB stops here so a failure while
	 releasing the streams is not reported as the next GPU failing
	 to queue its event.  */
      HOST_NOP;		/* Break after event handoff.  */
    }
  CHECK (hipHostFree (raw));
  return 0;
}
