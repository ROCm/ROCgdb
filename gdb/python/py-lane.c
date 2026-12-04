/* Python interface to SIMD lanes.

   Copyright (C) 2026 Free Software Foundation, Inc.
   Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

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

#include "gdbthread.h"
#include "inferior.h"
#include "frame.h"
#include "target.h"
#include "value.h"
#include "python-internal.h"

struct lane_object : public PyObject
{
  /* The InferiorThread object to which this lane belongs.  */
  thread_object *thread_obj;

  /* The 0-based SIMD lane index within the thread.  */
  int lane;

  /* Saved context when used as a Python context manager ("with lane:").  */
  bool ctx_active;
  ptid_t saved_ptid;
  int saved_inf_num;
  int saved_lane;
};

/* Helper returning true if LANE_OBJ refers to a live thread with a valid
   SIMD lane index.  */

static bool
lanepy_is_valid_internal (lane_object *lane_obj)
{
  if (lane_obj->thread_obj == nullptr
      || lane_obj->thread_obj->thread == nullptr)
    return false;

  thread_info *thr = lane_obj->thread_obj->thread;
  if (thr->state () == THREAD_EXITED || !thr->has_simd_lanes ())
    return false;

  scoped_restore_current_thread restore_thread;
  switch_to_thread (thr);
  gdbarch *arch = target_thread_architecture (thr->ptid);
  int count = gdbarch_supported_lanes_count (arch, thr);
  return lane_obj->lane >= 0 && lane_obj->lane < count;
}

#define LANEPY_REQUIRE_VALID(LaneObj)					\
  do {									\
    if (!lanepy_is_valid_internal (LaneObj))				\
      {									\
	PyErr_SetString (PyExc_RuntimeError,				\
			 _("Lane is no longer valid."));		\
	return nullptr;							\
      }									\
  } while (0)

/* See python-internal.h.  */

gdbpy_ref<>
lane_to_lane_object (thread_info *thr, int lane)
{
  gdb_assert (thr != nullptr);

  gdbpy_ref<> thr_obj = thread_to_thread_object (thr);
  if (thr_obj == nullptr)
    return nullptr;

  gdbpy_ref<lane_object> obj (PyObject_New (lane_object, &lane_object_type));
  if (obj == nullptr)
    return nullptr;

  obj->thread_obj = (thread_object *) thr_obj.release ();
  obj->lane = lane;
  obj->ctx_active = false;
  obj->saved_ptid = null_ptid;
  obj->saved_inf_num = 0;
  obj->saved_lane = 0;

  return gdbpy_ref<> ((PyObject *) obj.release ());
}

static void
lanepy_dealloc (PyObject *self)
{
  lane_object *lane_obj = (lane_object *) self;

  Py_XDECREF (lane_obj->thread_obj);
  Py_TYPE (self)->tp_free (self);
}

/* Implementation of Lane.num -> int.  */

static PyObject *
lanepy_get_num (PyObject *self, void *ignore)
{
  lane_object *lane_obj = (lane_object *) self;
  return gdb_py_object_from_longest (lane_obj->lane).release ();
}

/* Implementation of Lane.thread -> gdb.InferiorThread.  */

static PyObject *
lanepy_get_thread (PyObject *self, void *ignore)
{
  lane_object *lane_obj = (lane_object *) self;

  if (lane_obj->thread_obj == nullptr)
    return py_none ().release ();

  Py_INCREF (lane_obj->thread_obj);
  return (PyObject *) lane_obj->thread_obj;
}

/* Implementation of Lane.target_id -> str.  */

static PyObject *
lanepy_get_target_id (PyObject *self, void *ignore)
{
  lane_object *lane_obj = (lane_object *) self;
  LANEPY_REQUIRE_VALID (lane_obj);

  try
    {
      thread_info *thr = lane_obj->thread_obj->thread;
      scoped_restore_current_thread restore_thread;
      switch_to_thread (thr);
      std::string str = target_lane_to_str (thr, lane_obj->lane);
      return host_string_to_python_string (str.c_str ()).release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

/* Implementation of Lane.workgroup_pos -> (x, y, z) or None.  */

static PyObject *
lanepy_get_workgroup_pos (PyObject *self, void *ignore)
{
  lane_object *lane_obj = (lane_object *) self;
  LANEPY_REQUIRE_VALID (lane_obj);

  try
    {
      thread_info *thr = lane_obj->thread_obj->thread;
      scoped_restore_current_thread restore_thread;
      switch_to_thread (thr);
      opt_vec3_u32_t pos = target_lane_workgroup_pos (thr, lane_obj->lane);
      if (!pos.has_value ())
	return py_none ().release ();

      gdbpy_ref<> x (gdb_py_object_from_ulongest ((*pos)[0]));
      gdbpy_ref<> y (gdb_py_object_from_ulongest ((*pos)[1]));
      gdbpy_ref<> z (gdb_py_object_from_ulongest ((*pos)[2]));
      if (x == nullptr || y == nullptr || z == nullptr)
	return nullptr;

      gdbpy_ref<> tup (PyTuple_New (3));
      if (tup == nullptr)
	return nullptr;

      PyTuple_SET_ITEM (tup.get (), 0, x.release ());
      PyTuple_SET_ITEM (tup.get (), 1, y.release ());
      PyTuple_SET_ITEM (tup.get (), 2, z.release ());
      return tup.release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

/* Implementation of Lane.is_valid () -> bool.  */

static PyObject *
lanepy_is_valid (PyObject *self, PyObject *args)
{
  lane_object *lane_obj = (lane_object *) self;
  bool valid = false;

  try
    {
      valid = lanepy_is_valid_internal (lane_obj);
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }

  return PyBool_FromLong (valid);
}

/* Implementation of Lane.is_active () -> bool.  */

static PyObject *
lanepy_is_active (PyObject *self, PyObject *args)
{
  lane_object *lane_obj = (lane_object *) self;
  LANEPY_REQUIRE_VALID (lane_obj);

  try
    {
      thread_info *thr = lane_obj->thread_obj->thread;
      return PyBool_FromLong (thr->is_simd_lane_active (lane_obj->lane));
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

/* Implementation of Lane.switch () -> None.  */

static PyObject *
lanepy_switch (PyObject *self, PyObject *args)
{
  lane_object *lane_obj = (lane_object *) self;
  LANEPY_REQUIRE_VALID (lane_obj);

  try
    {
      thread_info *thr = lane_obj->thread_obj->thread;
      switch_to_thread (thr);
      switch_to_lane (lane_obj->lane);
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }

  return py_none ().release ();
}

/* Implementation of Lane.eval (expression) -> gdb.Value.
   Evaluates EXPRESSION in the context of this thread and lane, then
   restores the previous thread and lane selection.  */

static PyObject *
lanepy_eval (PyObject *self, PyObject *args, PyObject *kw)
{
  lane_object *lane_obj = (lane_object *) self;
  LANEPY_REQUIRE_VALID (lane_obj);

  static const char *keywords[] = { "expression", nullptr };
  const char *expr_str = nullptr;

  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "s", keywords, &expr_str))
    return nullptr;

  try
    {
      thread_info *thr = lane_obj->thread_obj->thread;
      scoped_restore_current_thread restore_thread;
      switch_to_thread (thr);
      scoped_restore_current_simd_lane restore_lane (thr);
      switch_to_lane (lane_obj->lane);

      struct value *val = parse_and_eval (expr_str);
      return value_to_value_object (val).release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

/* Implementation of Lane.__enter__ () -> self.
   Temporarily switches GDB focus to this thread and lane.  */

static PyObject *
lanepy_enter (PyObject *self, PyObject *args)
{
  lane_object *lane_obj = (lane_object *) self;
  LANEPY_REQUIRE_VALID (lane_obj);

  if (lane_obj->ctx_active)
    {
      PyErr_SetString (PyExc_RuntimeError,
		       _("Lane context manager is already active."));
      return nullptr;
    }

  try
    {
      lane_obj->saved_ptid = inferior_ptid;
      lane_obj->saved_inf_num = current_inferior ()->num;
      if (inferior_ptid != null_ptid)
	lane_obj->saved_lane = inferior_thread ()->current_simd_lane ();
      else
	lane_obj->saved_lane = 0;

      thread_info *thr = lane_obj->thread_obj->thread;
      switch_to_thread (thr);
      switch_to_lane (lane_obj->lane);
      lane_obj->ctx_active = true;
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }

  Py_INCREF (self);
  return self;
}

/* Implementation of Lane.__exit__ (exc_type, exc_val, exc_tb) -> False.
   Restores the thread and lane that were selected before __enter__.  */

static PyObject *
lanepy_exit (PyObject *self, PyObject *args)
{
  lane_object *lane_obj = (lane_object *) self;

  if (lane_obj->ctx_active)
    {
      lane_obj->ctx_active = false;
      try
	{
	  inferior *inf = find_inferior_id (lane_obj->saved_inf_num);
	  if (inf != nullptr)
	    {
	      if (lane_obj->saved_ptid != null_ptid)
		{
		  thread_info *thr = inf->find_thread (lane_obj->saved_ptid);
		  if (thr != nullptr && thr->state () != THREAD_EXITED)
		    {
		      switch_to_thread (thr);
		      if (thr->has_simd_lanes ())
			switch_to_lane (lane_obj->saved_lane);
		    }
		}
	      else
		switch_to_inferior_no_thread (inf);
	    }
	}
      catch (const gdb_exception &except)
	{
	  return gdbpy_handle_gdb_exception (nullptr, except);
	}
    }

  return PyBool_FromLong (0);
}

static PyObject *
lanepy_richcompare (PyObject *self, PyObject *other, int op)
{
  if (!PyObject_TypeCheck (other, &lane_object_type))
    {
      Py_INCREF (Py_NotImplemented);
      return Py_NotImplemented;
    }

  lane_object *lhs = (lane_object *) self;
  lane_object *rhs = (lane_object *) other;
  bool equal = (lhs->thread_obj == rhs->thread_obj
		&& lhs->lane == rhs->lane);

  if (op == Py_EQ)
    return PyBool_FromLong (equal);
  if (op == Py_NE)
    return PyBool_FromLong (!equal);

  Py_INCREF (Py_NotImplemented);
  return Py_NotImplemented;
}

static Py_hash_t
lanepy_hash (PyObject *self)
{
  lane_object *lane_obj = (lane_object *) self;
  Py_hash_t h = (Py_hash_t) ((uintptr_t) lane_obj->thread_obj
			     ^ ((uintptr_t) lane_obj->lane * 2654435761u));
  return h == -1 ? -2 : h;
}

static PyObject *
lanepy_repr (PyObject *self)
{
  lane_object *lane_obj = (lane_object *) self;

  if (lane_obj->thread_obj == nullptr
      || lane_obj->thread_obj->thread == nullptr)
    return PyUnicode_FromFormat ("<%s (invalid)>", Py_TYPE (self)->tp_name);

  thread_info *thr = lane_obj->thread_obj->thread;
  return PyUnicode_FromFormat ("<%s num=%d thread=%d.%d>",
			       Py_TYPE (self)->tp_name,
			       lane_obj->lane,
			       thr->inf->num, thr->per_inf_num);
}

/* Implementation of gdb.selected_lane () -> gdb.Lane or None.  */

PyObject *
gdbpy_selected_lane (PyObject *self, PyObject *args)
{
  if (inferior_ptid == null_ptid)
    return py_none ().release ();

  try
    {
      thread_info *thr = inferior_thread ();
      if (!thr->has_simd_lanes ())
	return py_none ().release ();

      return lane_to_lane_object (thr, thr->current_simd_lane ()).release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

static int
gdbpy_initialize_lane ()
{
  return gdbpy_type_ready (&lane_object_type);
}

GDBPY_INITIALIZE_FILE (gdbpy_initialize_lane);

static gdb_PyGetSetDef lane_object_getset[] =
{
  { "num", lanepy_get_num, nullptr,
    "The 0-based index of this SIMD lane within its thread.", nullptr },
  { "thread", lanepy_get_thread, nullptr,
    "The gdb.InferiorThread object this lane belongs to.", nullptr },
  { "target_id", lanepy_get_target_id, nullptr,
    "The target-specific string identifying this lane.", nullptr },
  { "workgroup_pos", lanepy_get_workgroup_pos, nullptr,
    "The (x, y, z) work-item coordinates within the workgroup, or None.",
    nullptr },

  { nullptr }
};

static PyMethodDef lane_object_methods[] =
{
  { "is_valid", lanepy_is_valid, METH_NOARGS,
    "is_valid () -> Boolean.\n\
Return true if this lane is valid, false if not." },
  { "is_active", lanepy_is_active, METH_NOARGS,
    "is_active () -> Boolean.\n\
Return true if this lane is currently active in the execution mask." },
  { "switch", lanepy_switch, METH_NOARGS,
    "switch ()\n\
Make this lane (and its thread) the GDB selected lane." },
  { "eval", (PyCFunction) lanepy_eval, METH_VARARGS | METH_KEYWORDS,
    "eval (expression) -> gdb.Value.\n\
Evaluate EXPRESSION in the context of this lane." },
  { "__enter__", lanepy_enter, METH_NOARGS,
    "Enter lane context, temporarily switching GDB focus to this lane." },
  { "__exit__", lanepy_exit, METH_VARARGS,
    "Exit lane context, restoring the previous thread and lane selection." },

  { nullptr }
};

PyTypeObject lane_object_type =
{
  PyVarObject_HEAD_INIT (nullptr, 0)
  "gdb.Lane",				/* tp_name */
  sizeof (lane_object),			/* tp_basicsize */
  0,					/* tp_itemsize */
  lanepy_dealloc,			/* tp_dealloc */
  0,					/* tp_print */
  0,					/* tp_getattr */
  0,					/* tp_setattr */
  0,					/* tp_compare */
  lanepy_repr,				/* tp_repr */
  0,					/* tp_as_number */
  0,					/* tp_as_sequence */
  0,					/* tp_as_mapping */
  lanepy_hash,				/* tp_hash */
  0,					/* tp_call */
  0,					/* tp_str */
  0,					/* tp_getattro */
  0,					/* tp_setattro */
  0,					/* tp_as_buffer */
  Py_TPFLAGS_DEFAULT,			/* tp_flags */
  "GDB SIMD lane object",		/* tp_doc */
  0,					/* tp_traverse */
  0,					/* tp_clear */
  lanepy_richcompare,			/* tp_richcompare */
  0,					/* tp_weaklistoffset */
  0,					/* tp_iter */
  0,					/* tp_iternext */
  lane_object_methods,			/* tp_methods */
  0,					/* tp_members */
  lane_object_getset,			/* tp_getset */
  0,					/* tp_base */
  0,					/* tp_dict */
  0,					/* tp_descr_get */
  0,					/* tp_descr_set */
  0,					/* tp_dictoffset */
  0,					/* tp_init */
  0,					/* tp_alloc */
};
