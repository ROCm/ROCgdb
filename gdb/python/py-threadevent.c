/* Copyright (C) 2009-2026 Free Software Foundation, Inc.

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

#include "py-event.h"
#include "infrun.h"
#include "gdbthread.h"

/* See py-event.h.  */

gdbpy_ref<>
py_get_event_thread (ptid_t ptid)
{
  if (non_stop)
    {
      thread_info *thread
	= current_inferior ()->find_thread (ptid);
      if (thread != nullptr)
	return thread_to_thread_object (thread);
      PyErr_SetString (PyExc_RuntimeError, "Could not find event thread");
      return NULL;
    }
  return py_none ();
}

gdbpy_ref<>
create_thread_event_object (PyTypeObject *py_type, gdbpy_borrowed_ref<> thread)
{
  gdbpy_ref<> thread_event_obj = create_event_object (py_type);
  if (thread_event_obj == NULL)
    return NULL;

  if (evpy_add_attribute (thread_event_obj, "inferior_thread", thread) < 0)
    return NULL;

  gdbpy_ref<> lane_obj = py_none ();
  PyObject *thread_py = thread;
  if (thread_py != nullptr && PyObject_TypeCheck (thread_py, &thread_object_type))
    {
      thread_object *thr_obj = (thread_object *) thread_py;
      if (thr_obj->thread != nullptr
	  && thr_obj->thread->state () != THREAD_EXITED
	  && thr_obj->thread->has_simd_lanes ())
	{
	  lane_obj = lane_to_lane_object (thr_obj->thread,
					  thr_obj->thread->current_simd_lane ());
	  if (lane_obj == nullptr)
	    return NULL;
	}
    }

  if (evpy_add_attribute (thread_event_obj, "lane", lane_obj) < 0)
    return NULL;

  return thread_event_obj;
}

/* Emits a thread exit event for THREAD */

int
emit_thread_exit_event (thread_info * thread)
{
  if (!evregpy_has_listeners_p (gdb_py_events.thread_exited))
    return 0;

  auto py_thr = thread_to_thread_object (thread);

  if (py_thr == nullptr)
    return -1;

  auto inf_thr = create_thread_event_object (&thread_exited_event_object_type,
					     py_thr);
  if (inf_thr == nullptr)
    return -1;

  return evpy_emit_event (inf_thr, gdb_py_events.thread_exited);
}
