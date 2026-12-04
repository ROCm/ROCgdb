/* Python interface to AMD GPU debugging concepts (gdb.amdgpu).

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

#if HAVE_AMD_DBGAPI

#include "amd-dbgapi-target.h"
#include "amd-dbgapi-hdep.h"
#include "gdbthread.h"
#include "inferior.h"
#include "symtab.h"
#include "gdbsupport/gdb_regex.h"
#include "python-internal.h"

#include <algorithm>
#include <vector>

/* Forward declarations of Python types in _gdbamdgpu.  */
extern PyTypeObject amdgpu_agent_object_type;
extern PyTypeObject amdgpu_queue_object_type;
extern PyTypeObject amdgpu_dispatch_object_type;
extern PyTypeObject amdgpu_wave_object_type;

/* Helper to resolve an optional gdb.Inferior argument (or None -> current).  */

static inferior *
resolve_inferior_arg (PyObject *inf_arg)
{
  if (inf_arg == nullptr || inf_arg == Py_None)
    {
      inferior *inf = current_inferior ();
      if (inf == nullptr)
	{
	  PyErr_SetString (PyExc_RuntimeError, _("No current inferior."));
	  return nullptr;
	}
      return inf;
    }

  if (!PyObject_TypeCheck (inf_arg, &inferior_object_type))
    {
      PyErr_SetString (PyExc_TypeError,
		       _("inferior must be a gdb.Inferior or None."));
      return nullptr;
    }

  inferior_object *inf_obj = (inferior_object *) inf_arg;
  if (inf_obj->inferior == nullptr)
    {
      PyErr_SetString (PyExc_RuntimeError, _("Inferior no longer exists."));
      return nullptr;
    }

  return inf_obj->inferior;
}

/* Helper to convert a 3-element array of integers to a Python 3-tuple.  */

template <typename T>
static gdbpy_ref<>
vec3_to_py_tuple (const T (&v)[3])
{
  gdbpy_ref<> x (gdb_py_object_from_ulongest (v[0]));
  gdbpy_ref<> y (gdb_py_object_from_ulongest (v[1]));
  gdbpy_ref<> z (gdb_py_object_from_ulongest (v[2]));
  if (x == nullptr || y == nullptr || z == nullptr)
    return nullptr;

  gdbpy_ref<> tup (PyTuple_New (3));
  if (tup == nullptr)
    return nullptr;

  PyTuple_SET_ITEM (tup.get (), 0, x.release ());
  PyTuple_SET_ITEM (tup.get (), 1, y.release ());
  PyTuple_SET_ITEM (tup.get (), 2, z.release ());
  return tup;
}

/* ========================================================================
   gdb.amdgpu.Agent
   ======================================================================== */

struct amdgpu_agent_object : public PyObject
{
  inferior_object *inf_obj;
  amd_dbgapi_agent_id_t agent_id;
};

static gdbpy_ref<>
agent_to_py_object (inferior *inf, amd_dbgapi_agent_id_t agent_id)
{
  if (agent_id == AMD_DBGAPI_AGENT_NONE)
    return py_none ();

  gdbpy_ref<inferior_object> inf_obj = inferior_to_inferior_object (inf);
  if (inf_obj == nullptr)
    return nullptr;

  gdbpy_ref<amdgpu_agent_object> obj
    (PyObject_New (amdgpu_agent_object, &amdgpu_agent_object_type));
  if (obj == nullptr)
    return nullptr;

  obj->inf_obj = inf_obj.release ();
  obj->agent_id = agent_id;
  return gdbpy_ref<> ((PyObject *) obj.release ());
}

static bool
agent_is_valid_internal (amdgpu_agent_object *obj)
{
  if (obj->inf_obj == nullptr || obj->inf_obj->inferior == nullptr)
    return false;

  amd_dbgapi_agent_state_t state;
  return amd_dbgapi_agent_get_info (obj->agent_id, AMD_DBGAPI_AGENT_INFO_STATE,
				    sizeof (state), &state)
	 == AMD_DBGAPI_STATUS_SUCCESS;
}

#define AGENTPY_REQUIRE_VALID(Obj)					\
  do {									\
    if (!agent_is_valid_internal (Obj))					\
      {									\
	PyErr_SetString (PyExc_RuntimeError,				\
			 _("AMDGPU Agent is no longer valid."));	\
	return nullptr;							\
      }									\
  } while (0)

static void
agentpy_dealloc (PyObject *self)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  Py_XDECREF (obj->inf_obj);
  Py_TYPE (self)->tp_free (self);
}

static PyObject *
agentpy_get_id (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  return gdb_py_object_from_ulongest (obj->agent_id.handle).release ();
}

static PyObject *
agentpy_get_inferior (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  if (obj->inf_obj == nullptr)
    return py_none ().release ();
  Py_INCREF (obj->inf_obj);
  return (PyObject *) obj->inf_obj;
}

static PyObject *
agentpy_get_target_id (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  try
    {
      std::string s = amd_dbgapi_agent_target_id_string (obj->agent_id);
      return host_string_to_python_string (s.c_str ()).release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

static PyObject *
agentpy_get_name (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  char *name = nullptr;
  amd_dbgapi_status_t status
    = amd_dbgapi_agent_get_info (obj->agent_id, AMD_DBGAPI_AGENT_INFO_NAME,
				 sizeof (name), &name);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_agent_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  gdb::unique_xmalloc_ptr<char> holder (name);
  return host_string_to_python_string (name).release ();
}

static PyObject *
agentpy_get_architecture (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  amd_dbgapi_architecture_id_t arch_id;
  amd_dbgapi_status_t status
    = amd_dbgapi_agent_get_info (obj->agent_id,
				 AMD_DBGAPI_AGENT_INFO_ARCHITECTURE,
				 sizeof (arch_id), &arch_id);
  if (status == AMD_DBGAPI_STATUS_ERROR_NOT_AVAILABLE)
    return py_none ().release ();
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_agent_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  char *arch_name = nullptr;
  status = amd_dbgapi_architecture_get_info (arch_id,
					     AMD_DBGAPI_ARCHITECTURE_INFO_NAME,
					     sizeof (arch_name), &arch_name);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_architecture_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  gdb::unique_xmalloc_ptr<char> holder (arch_name);
  return host_string_to_python_string (arch_name).release ();
}

static PyObject *
agentpy_get_state (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  amd_dbgapi_agent_state_t state;
  amd_dbgapi_status_t status
    = amd_dbgapi_agent_get_info (obj->agent_id, AMD_DBGAPI_AGENT_INFO_STATE,
				 sizeof (state), &state);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_agent_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  const char *s = (state == AMD_DBGAPI_AGENT_STATE_SUPPORTED)
		  ? "supported" : "unsupported";
  return host_string_to_python_string (s).release ();
}

static PyObject *
agentpy_get_is_supported (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  amd_dbgapi_agent_state_t state;
  amd_dbgapi_status_t status
    = amd_dbgapi_agent_get_info (obj->agent_id, AMD_DBGAPI_AGENT_INFO_STATE,
				 sizeof (state), &state);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_agent_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return PyBool_FromLong (state == AMD_DBGAPI_AGENT_STATE_SUPPORTED);
}

static PyObject *
agentpy_get_cores (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  size_t cores = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_agent_get_info (obj->agent_id,
				 AMD_DBGAPI_AGENT_INFO_EXECUTION_UNIT_COUNT,
				 sizeof (cores), &cores);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_agent_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (cores).release ();
}

static PyObject *
agentpy_get_max_waves_per_core (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  size_t waves = 0;
  amd_dbgapi_status_t status = amd_dbgapi_agent_get_info
    (obj->agent_id, AMD_DBGAPI_AGENT_INFO_MAX_WAVES_PER_EXECUTION_UNIT,
     sizeof (waves), &waves);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_agent_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (waves).release ();
}

static PyObject *
agentpy_get_threads (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  size_t cores = 0, waves = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_agent_get_info (obj->agent_id,
				 AMD_DBGAPI_AGENT_INFO_EXECUTION_UNIT_COUNT,
				 sizeof (cores), &cores);
  if (status == AMD_DBGAPI_STATUS_SUCCESS)
    status = amd_dbgapi_agent_get_info
      (obj->agent_id, AMD_DBGAPI_AGENT_INFO_MAX_WAVES_PER_EXECUTION_UNIT,
       sizeof (waves), &waves);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_agent_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (cores * waves).release ();
}

static PyObject *
agentpy_get_pci_domain (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  uint16_t domain = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_agent_get_info (obj->agent_id,
				 AMD_DBGAPI_AGENT_INFO_PCI_DOMAIN,
				 sizeof (domain), &domain);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_agent_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (domain).release ();
}

static PyObject *
agentpy_get_pci_slot (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  uint16_t slot = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_agent_get_info (obj->agent_id, AMD_DBGAPI_AGENT_INFO_PCI_SLOT,
				 sizeof (slot), &slot);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_agent_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (slot).release ();
}

static PyObject *
agentpy_get_location (PyObject *self, void *ignore)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  uint16_t domain = 0, slot = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_agent_get_info (obj->agent_id,
				 AMD_DBGAPI_AGENT_INFO_PCI_DOMAIN,
				 sizeof (domain), &domain);
  if (status == AMD_DBGAPI_STATUS_SUCCESS)
    status = amd_dbgapi_agent_get_info (obj->agent_id,
					AMD_DBGAPI_AGENT_INFO_PCI_SLOT,
					sizeof (slot), &slot);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_agent_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  std::string loc = string_printf ("%04x:%02x:%02x.%x",
				   domain,
				   (slot >> 8) & 0xff,
				   (slot >> 3) & 0x1f,
				   slot & 0x7);
  return host_string_to_python_string (loc.c_str ()).release ();
}

static PyObject *
agentpy_is_valid (PyObject *self, PyObject *args)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  return PyBool_FromLong (agent_is_valid_internal (obj));
}

/* Forward declarations for cross-object helpers.  */
static gdbpy_ref<> queue_to_py_object (inferior *inf,
				       amd_dbgapi_queue_id_t queue_id);
static gdbpy_ref<> dispatch_to_py_object (inferior *inf,
					  amd_dbgapi_dispatch_id_t dispatch_id);
static gdbpy_ref<> wave_to_py_object (thread_info *thr);

static PyObject *
agentpy_queues (PyObject *self, PyObject *args)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  inferior *inf = obj->inf_obj->inferior;
  amd_dbgapi_process_id_t process_id = get_amd_dbgapi_process_id (inf);
  if (process_id == AMD_DBGAPI_PROCESS_NONE)
    return PyTuple_New (0);

  amd_dbgapi_queue_id_t *queue_list = nullptr;
  size_t queue_count = 0;
  if (amd_dbgapi_process_queue_list (process_id, &queue_count, &queue_list,
				     nullptr)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return PyTuple_New (0);

  gdb::unique_xmalloc_ptr<amd_dbgapi_queue_id_t> holder (queue_list);
  std::vector<amd_dbgapi_queue_id_t> matching;
  for (size_t i = 0; i < queue_count; ++i)
    {
      amd_dbgapi_agent_id_t q_agent;
      if (amd_dbgapi_queue_get_info (queue_list[i],
				     AMD_DBGAPI_QUEUE_INFO_AGENT,
				     sizeof (q_agent), &q_agent)
	  == AMD_DBGAPI_STATUS_SUCCESS
	  && q_agent == obj->agent_id)
	matching.push_back (queue_list[i]);
    }

  std::sort (matching.begin (), matching.end (),
	     [] (amd_dbgapi_queue_id_t a, amd_dbgapi_queue_id_t b)
	     { return a.handle < b.handle; });

  gdbpy_ref<> tup (PyTuple_New (matching.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < matching.size (); ++i)
    {
      gdbpy_ref<> q = queue_to_py_object (inf, matching[i]);
      if (q == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, q.release ());
    }

  return tup.release ();
}

static PyObject *
agentpy_dispatches (PyObject *self, PyObject *args)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  inferior *inf = obj->inf_obj->inferior;
  amd_dbgapi_process_id_t process_id = get_amd_dbgapi_process_id (inf);
  if (process_id == AMD_DBGAPI_PROCESS_NONE)
    return PyTuple_New (0);

  amd_dbgapi_dispatch_id_t *dispatch_list = nullptr;
  size_t dispatch_count = 0;
  if (amd_dbgapi_process_dispatch_list (process_id, &dispatch_count,
					&dispatch_list, nullptr)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return PyTuple_New (0);

  gdb::unique_xmalloc_ptr<amd_dbgapi_dispatch_id_t> holder (dispatch_list);
  std::vector<amd_dbgapi_dispatch_id_t> matching;
  for (size_t i = 0; i < dispatch_count; ++i)
    {
      amd_dbgapi_agent_id_t d_agent;
      if (amd_dbgapi_dispatch_get_info (dispatch_list[i],
					AMD_DBGAPI_DISPATCH_INFO_AGENT,
					sizeof (d_agent), &d_agent)
	  == AMD_DBGAPI_STATUS_SUCCESS
	  && d_agent == obj->agent_id)
	matching.push_back (dispatch_list[i]);
    }

  std::sort (matching.begin (), matching.end (),
	     [] (amd_dbgapi_dispatch_id_t a, amd_dbgapi_dispatch_id_t b)
	     { return a.handle < b.handle; });

  gdbpy_ref<> tup (PyTuple_New (matching.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < matching.size (); ++i)
    {
      gdbpy_ref<> d = dispatch_to_py_object (inf, matching[i]);
      if (d == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, d.release ());
    }

  return tup.release ();
}

static PyObject *
agentpy_waves (PyObject *self, PyObject *args)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  AGENTPY_REQUIRE_VALID (obj);

  inferior *inf = obj->inf_obj->inferior;
  std::vector<thread_info *> matching;
  for (thread_info &tp : inf->non_exited_threads ())
    {
      if (!ptid_is_gpu (tp.ptid))
	continue;
      amd_dbgapi_agent_id_t w_agent;
      if (wave_get_info (&tp, AMD_DBGAPI_WAVE_INFO_AGENT, w_agent)
	  == AMD_DBGAPI_STATUS_SUCCESS
	  && w_agent == obj->agent_id)
	matching.push_back (&tp);
    }

  gdbpy_ref<> tup (PyTuple_New (matching.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < matching.size (); ++i)
    {
      gdbpy_ref<> w = wave_to_py_object (matching[i]);
      if (w == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, w.release ());
    }

  return tup.release ();
}

static PyObject *
agentpy_richcompare (PyObject *self, PyObject *other, int op)
{
  if (!PyObject_TypeCheck (other, &amdgpu_agent_object_type))
    {
      Py_INCREF (Py_NotImplemented);
      return Py_NotImplemented;
    }

  amdgpu_agent_object *lhs = (amdgpu_agent_object *) self;
  amdgpu_agent_object *rhs = (amdgpu_agent_object *) other;
  bool eq = (lhs->inf_obj == rhs->inf_obj
	     && lhs->agent_id == rhs->agent_id);

  if (op == Py_EQ)
    return PyBool_FromLong (eq);
  if (op == Py_NE)
    return PyBool_FromLong (!eq);
  Py_INCREF (Py_NotImplemented);
  return Py_NotImplemented;
}

static Py_hash_t
agentpy_hash (PyObject *self)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  Py_hash_t h = (Py_hash_t) ((uintptr_t) obj->inf_obj
			     ^ (uintptr_t) obj->agent_id.handle);
  return h == -1 ? -2 : h;
}

static PyObject *
agentpy_repr (PyObject *self)
{
  amdgpu_agent_object *obj = (amdgpu_agent_object *) self;
  return PyUnicode_FromFormat ("<%s id=%llu>", Py_TYPE (self)->tp_name,
			       (unsigned long long) obj->agent_id.handle);
}

static gdb_PyGetSetDef amdgpu_agent_getset[] =
{
  { "id", agentpy_get_id, nullptr, "Agent handle ID.", nullptr },
  { "inferior", agentpy_get_inferior, nullptr, "Parent gdb.Inferior.", nullptr },
  { "target_id", agentpy_get_target_id, nullptr, "Target ID string.", nullptr },
  { "name", agentpy_get_name, nullptr, "Agent marketing/device name.", nullptr },
  { "architecture", agentpy_get_architecture, nullptr,
    "AMDGPU architecture name (e.g. 'gfx942'), or None.", nullptr },
  { "state", agentpy_get_state, nullptr,
    "Agent state: 'supported' or 'unsupported'.", nullptr },
  { "is_supported", agentpy_get_is_supported, nullptr,
    "True if this agent is supported for debugging.", nullptr },
  { "cores", agentpy_get_cores, nullptr,
    "Number of execution units (compute units).", nullptr },
  { "max_waves_per_core", agentpy_get_max_waves_per_core, nullptr,
    "Maximum waves per execution unit.", nullptr },
  { "threads", agentpy_get_threads, nullptr,
    "Total wave slots (cores * max_waves_per_core).", nullptr },
  { "pci_domain", agentpy_get_pci_domain, nullptr, "PCI domain.", nullptr },
  { "pci_slot", agentpy_get_pci_slot, nullptr, "PCI slot (BDF).", nullptr },
  { "location", agentpy_get_location, nullptr,
    "Formatted PCI location string (domain:bus:device.function).", nullptr },
  { nullptr }
};

static PyMethodDef amdgpu_agent_methods[] =
{
  { "is_valid", agentpy_is_valid, METH_NOARGS,
    "is_valid () -> bool." },
  { "queues", agentpy_queues, METH_NOARGS,
    "queues () -> tuple of gdb.amdgpu.Queue." },
  { "dispatches", agentpy_dispatches, METH_NOARGS,
    "dispatches () -> tuple of gdb.amdgpu.Dispatch." },
  { "waves", agentpy_waves, METH_NOARGS,
    "waves () -> tuple of gdb.amdgpu.Wave." },
  { nullptr }
};

PyTypeObject amdgpu_agent_object_type =
{
  PyVarObject_HEAD_INIT (nullptr, 0)
  "gdb.amdgpu.Agent",			/* tp_name */
  sizeof (amdgpu_agent_object),		/* tp_basicsize */
  0,					/* tp_itemsize */
  agentpy_dealloc,			/* tp_dealloc */
  0, 0, 0, 0,
  agentpy_repr,				/* tp_repr */
  0, 0, 0,
  agentpy_hash,				/* tp_hash */
  0, 0, 0, 0, 0,
  Py_TPFLAGS_DEFAULT,			/* tp_flags */
  "AMDGPU agent object",		/* tp_doc */
  0, 0,
  agentpy_richcompare,			/* tp_richcompare */
  0, 0, 0,
  amdgpu_agent_methods,			/* tp_methods */
  0,
  amdgpu_agent_getset,			/* tp_getset */
};

/* ========================================================================
   gdb.amdgpu.Queue
   ======================================================================== */

struct amdgpu_queue_object : public PyObject
{
  inferior_object *inf_obj;
  amd_dbgapi_queue_id_t queue_id;
};

static gdbpy_ref<>
queue_to_py_object (inferior *inf, amd_dbgapi_queue_id_t queue_id)
{
  if (queue_id == AMD_DBGAPI_QUEUE_NONE)
    return py_none ();

  gdbpy_ref<inferior_object> inf_obj = inferior_to_inferior_object (inf);
  if (inf_obj == nullptr)
    return nullptr;

  gdbpy_ref<amdgpu_queue_object> obj
    (PyObject_New (amdgpu_queue_object, &amdgpu_queue_object_type));
  if (obj == nullptr)
    return nullptr;

  obj->inf_obj = inf_obj.release ();
  obj->queue_id = queue_id;
  return gdbpy_ref<> ((PyObject *) obj.release ());
}

static bool
queue_is_valid_internal (amdgpu_queue_object *obj)
{
  if (obj->inf_obj == nullptr || obj->inf_obj->inferior == nullptr)
    return false;

  amd_dbgapi_os_queue_type_t type;
  return amd_dbgapi_queue_get_info (obj->queue_id, AMD_DBGAPI_QUEUE_INFO_TYPE,
				    sizeof (type), &type)
	 == AMD_DBGAPI_STATUS_SUCCESS;
}

#define QUEUEPY_REQUIRE_VALID(Obj)					\
  do {									\
    if (!queue_is_valid_internal (Obj))					\
      {									\
	PyErr_SetString (PyExc_RuntimeError,				\
			 _("AMDGPU Queue is no longer valid."));	\
	return nullptr;							\
      }									\
  } while (0)

static void
queuepy_dealloc (PyObject *self)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  Py_XDECREF (obj->inf_obj);
  Py_TYPE (self)->tp_free (self);
}

static PyObject *
queuepy_get_id (PyObject *self, void *ignore)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  return gdb_py_object_from_ulongest (obj->queue_id.handle).release ();
}

static PyObject *
queuepy_get_inferior (PyObject *self, void *ignore)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  if (obj->inf_obj == nullptr)
    return py_none ().release ();
  Py_INCREF (obj->inf_obj);
  return (PyObject *) obj->inf_obj;
}

static PyObject *
queuepy_get_agent (PyObject *self, void *ignore)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  QUEUEPY_REQUIRE_VALID (obj);

  amd_dbgapi_agent_id_t agent_id;
  amd_dbgapi_status_t status
    = amd_dbgapi_queue_get_info (obj->queue_id, AMD_DBGAPI_QUEUE_INFO_AGENT,
				 sizeof (agent_id), &agent_id);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  return agent_to_py_object (obj->inf_obj->inferior, agent_id).release ();
}

static PyObject *
queuepy_get_target_id (PyObject *self, void *ignore)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  QUEUEPY_REQUIRE_VALID (obj);

  try
    {
      std::string s = amd_dbgapi_queue_target_id_string (obj->queue_id);
      return host_string_to_python_string (s.c_str ()).release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

static PyObject *
queuepy_get_type (PyObject *self, void *ignore)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  QUEUEPY_REQUIRE_VALID (obj);

  amd_dbgapi_os_queue_type_t type;
  amd_dbgapi_status_t status
    = amd_dbgapi_queue_get_info (obj->queue_id, AMD_DBGAPI_QUEUE_INFO_TYPE,
				 sizeof (type), &type);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_queue_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  const char *name = "Unknown";
  switch (type)
    {
    case AMD_DBGAPI_OS_QUEUE_TYPE_HSA_AQL:
      name = "HSA";
      break;
    case AMD_DBGAPI_OS_QUEUE_TYPE_AMD_PM4:
      name = "PM4";
      break;
    case AMD_DBGAPI_OS_QUEUE_TYPE_AMD_SDMA:
      name = "DMA";
      break;
    case AMD_DBGAPI_OS_QUEUE_TYPE_AMD_SDMA_XGMI:
      name = "XGMI";
      break;
    case AMD_DBGAPI_OS_QUEUE_TYPE_UNKNOWN:
    default:
      name = "Unknown";
      break;
    }

  return host_string_to_python_string (name).release ();
}

static PyObject *
queuepy_get_address (PyObject *self, void *ignore)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  QUEUEPY_REQUIRE_VALID (obj);

  amd_dbgapi_global_address_t addr = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_queue_get_info (obj->queue_id, AMD_DBGAPI_QUEUE_INFO_ADDRESS,
				 sizeof (addr), &addr);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_queue_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (addr).release ();
}

static PyObject *
queuepy_get_size (PyObject *self, void *ignore)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  QUEUEPY_REQUIRE_VALID (obj);

  amd_dbgapi_size_t size = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_queue_get_info (obj->queue_id, AMD_DBGAPI_QUEUE_INFO_SIZE,
				 sizeof (size), &size);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_queue_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (size).release ();
}

static PyObject *
queuepy_get_read_index (PyObject *self, void *ignore)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  QUEUEPY_REQUIRE_VALID (obj);

  amd_dbgapi_os_queue_packet_id_t rd = 0, wr = 0;
  size_t unused = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_queue_packet_list (obj->queue_id, &rd, &wr, &unused, nullptr);
  if (status == AMD_DBGAPI_STATUS_ERROR_NOT_SUPPORTED)
    return py_none ().release ();
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_queue_packet_list failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (rd).release ();
}

static PyObject *
queuepy_get_write_index (PyObject *self, void *ignore)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  QUEUEPY_REQUIRE_VALID (obj);

  amd_dbgapi_os_queue_packet_id_t rd = 0, wr = 0;
  size_t unused = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_queue_packet_list (obj->queue_id, &rd, &wr, &unused, nullptr);
  if (status == AMD_DBGAPI_STATUS_ERROR_NOT_SUPPORTED)
    return py_none ().release ();
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_queue_packet_list failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (wr).release ();
}

static PyObject *
queuepy_is_valid (PyObject *self, PyObject *args)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  return PyBool_FromLong (queue_is_valid_internal (obj));
}

static PyObject *
queuepy_dispatches (PyObject *self, PyObject *args)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  QUEUEPY_REQUIRE_VALID (obj);

  inferior *inf = obj->inf_obj->inferior;
  amd_dbgapi_process_id_t process_id = get_amd_dbgapi_process_id (inf);
  if (process_id == AMD_DBGAPI_PROCESS_NONE)
    return PyTuple_New (0);

  amd_dbgapi_dispatch_id_t *dispatch_list = nullptr;
  size_t dispatch_count = 0;
  if (amd_dbgapi_process_dispatch_list (process_id, &dispatch_count,
					&dispatch_list, nullptr)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return PyTuple_New (0);

  gdb::unique_xmalloc_ptr<amd_dbgapi_dispatch_id_t> holder (dispatch_list);
  std::vector<amd_dbgapi_dispatch_id_t> matching;
  for (size_t i = 0; i < dispatch_count; ++i)
    {
      amd_dbgapi_queue_id_t d_queue;
      if (amd_dbgapi_dispatch_get_info (dispatch_list[i],
					AMD_DBGAPI_DISPATCH_INFO_QUEUE,
					sizeof (d_queue), &d_queue)
	  == AMD_DBGAPI_STATUS_SUCCESS
	  && d_queue == obj->queue_id)
	matching.push_back (dispatch_list[i]);
    }

  std::sort (matching.begin (), matching.end (),
	     [] (amd_dbgapi_dispatch_id_t a, amd_dbgapi_dispatch_id_t b)
	     { return a.handle < b.handle; });

  gdbpy_ref<> tup (PyTuple_New (matching.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < matching.size (); ++i)
    {
      gdbpy_ref<> d = dispatch_to_py_object (inf, matching[i]);
      if (d == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, d.release ());
    }

  return tup.release ();
}

static PyObject *
queuepy_waves (PyObject *self, PyObject *args)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  QUEUEPY_REQUIRE_VALID (obj);

  inferior *inf = obj->inf_obj->inferior;
  std::vector<thread_info *> matching;
  for (thread_info &tp : inf->non_exited_threads ())
    {
      if (!ptid_is_gpu (tp.ptid))
	continue;
      amd_dbgapi_queue_id_t w_queue;
      if (wave_get_info (&tp, AMD_DBGAPI_WAVE_INFO_QUEUE, w_queue)
	  == AMD_DBGAPI_STATUS_SUCCESS
	  && w_queue == obj->queue_id)
	matching.push_back (&tp);
    }

  gdbpy_ref<> tup (PyTuple_New (matching.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < matching.size (); ++i)
    {
      gdbpy_ref<> w = wave_to_py_object (matching[i]);
      if (w == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, w.release ());
    }

  return tup.release ();
}

static PyObject *
queuepy_richcompare (PyObject *self, PyObject *other, int op)
{
  if (!PyObject_TypeCheck (other, &amdgpu_queue_object_type))
    {
      Py_INCREF (Py_NotImplemented);
      return Py_NotImplemented;
    }

  amdgpu_queue_object *lhs = (amdgpu_queue_object *) self;
  amdgpu_queue_object *rhs = (amdgpu_queue_object *) other;
  bool eq = (lhs->inf_obj == rhs->inf_obj
	     && lhs->queue_id == rhs->queue_id);

  if (op == Py_EQ)
    return PyBool_FromLong (eq);
  if (op == Py_NE)
    return PyBool_FromLong (!eq);
  Py_INCREF (Py_NotImplemented);
  return Py_NotImplemented;
}

static Py_hash_t
queuepy_hash (PyObject *self)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  Py_hash_t h = (Py_hash_t) ((uintptr_t) obj->inf_obj
			     ^ (uintptr_t) obj->queue_id.handle);
  return h == -1 ? -2 : h;
}

static PyObject *
queuepy_repr (PyObject *self)
{
  amdgpu_queue_object *obj = (amdgpu_queue_object *) self;
  return PyUnicode_FromFormat ("<%s id=%llu>", Py_TYPE (self)->tp_name,
			       (unsigned long long) obj->queue_id.handle);
}

static gdb_PyGetSetDef amdgpu_queue_getset[] =
{
  { "id", queuepy_get_id, nullptr, "Queue handle ID.", nullptr },
  { "inferior", queuepy_get_inferior, nullptr, "Parent gdb.Inferior.", nullptr },
  { "agent", queuepy_get_agent, nullptr, "Parent gdb.amdgpu.Agent.", nullptr },
  { "target_id", queuepy_get_target_id, nullptr, "Target ID string.", nullptr },
  { "type", queuepy_get_type, nullptr,
    "Queue type ('HSA', 'PM4', 'DMA', 'XGMI', or 'Unknown').", nullptr },
  { "address", queuepy_get_address, nullptr,
    "Queue ring-buffer base address.", nullptr },
  { "size", queuepy_get_size, nullptr, "Queue size in bytes.", nullptr },
  { "read_index", queuepy_get_read_index, nullptr,
    "Queue packet read index, or None.", nullptr },
  { "write_index", queuepy_get_write_index, nullptr,
    "Queue packet write index, or None.", nullptr },
  { nullptr }
};

static PyMethodDef amdgpu_queue_methods[] =
{
  { "is_valid", queuepy_is_valid, METH_NOARGS, "is_valid () -> bool." },
  { "dispatches", queuepy_dispatches, METH_NOARGS,
    "dispatches () -> tuple of gdb.amdgpu.Dispatch." },
  { "waves", queuepy_waves, METH_NOARGS,
    "waves () -> tuple of gdb.amdgpu.Wave." },
  { nullptr }
};

PyTypeObject amdgpu_queue_object_type =
{
  PyVarObject_HEAD_INIT (nullptr, 0)
  "gdb.amdgpu.Queue",			/* tp_name */
  sizeof (amdgpu_queue_object),		/* tp_basicsize */
  0,					/* tp_itemsize */
  queuepy_dealloc,			/* tp_dealloc */
  0, 0, 0, 0,
  queuepy_repr,				/* tp_repr */
  0, 0, 0,
  queuepy_hash,				/* tp_hash */
  0, 0, 0, 0, 0,
  Py_TPFLAGS_DEFAULT,			/* tp_flags */
  "AMDGPU queue object",		/* tp_doc */
  0, 0,
  queuepy_richcompare,			/* tp_richcompare */
  0, 0, 0,
  amdgpu_queue_methods,			/* tp_methods */
  0,
  amdgpu_queue_getset,			/* tp_getset */
};

/* ========================================================================
   gdb.amdgpu.Dispatch
   ======================================================================== */

struct amdgpu_dispatch_object : public PyObject
{
  inferior_object *inf_obj;
  amd_dbgapi_dispatch_id_t dispatch_id;
};

static gdbpy_ref<>
dispatch_to_py_object (inferior *inf, amd_dbgapi_dispatch_id_t dispatch_id)
{
  if (dispatch_id == AMD_DBGAPI_DISPATCH_NONE)
    return py_none ();

  gdbpy_ref<inferior_object> inf_obj = inferior_to_inferior_object (inf);
  if (inf_obj == nullptr)
    return nullptr;

  gdbpy_ref<amdgpu_dispatch_object> obj
    (PyObject_New (amdgpu_dispatch_object, &amdgpu_dispatch_object_type));
  if (obj == nullptr)
    return nullptr;

  obj->inf_obj = inf_obj.release ();
  obj->dispatch_id = dispatch_id;
  return gdbpy_ref<> ((PyObject *) obj.release ());
}

static bool
dispatch_is_valid_internal (amdgpu_dispatch_object *obj)
{
  if (obj->inf_obj == nullptr || obj->inf_obj->inferior == nullptr)
    return false;

  uint32_t dims = 0;
  return amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				       AMD_DBGAPI_DISPATCH_INFO_GRID_DIMENSIONS,
				       sizeof (dims), &dims)
	 == AMD_DBGAPI_STATUS_SUCCESS;
}

#define DISPATCHPY_REQUIRE_VALID(Obj)					\
  do {									\
    if (!dispatch_is_valid_internal (Obj))				\
      {									\
	PyErr_SetString (PyExc_RuntimeError,				\
			 _("AMDGPU Dispatch is no longer valid."));	\
	return nullptr;							\
      }									\
  } while (0)

static void
dispatchpy_dealloc (PyObject *self)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  Py_XDECREF (obj->inf_obj);
  Py_TYPE (self)->tp_free (self);
}

static PyObject *
dispatchpy_get_id (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  return gdb_py_object_from_ulongest (obj->dispatch_id.handle).release ();
}

static PyObject *
dispatchpy_get_inferior (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  if (obj->inf_obj == nullptr)
    return py_none ().release ();
  Py_INCREF (obj->inf_obj);
  return (PyObject *) obj->inf_obj;
}

static PyObject *
dispatchpy_get_agent (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  amd_dbgapi_agent_id_t agent_id;
  if (amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				    AMD_DBGAPI_DISPATCH_INFO_AGENT,
				    sizeof (agent_id), &agent_id)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  return agent_to_py_object (obj->inf_obj->inferior, agent_id).release ();
}

static PyObject *
dispatchpy_get_queue (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  amd_dbgapi_queue_id_t queue_id;
  if (amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				    AMD_DBGAPI_DISPATCH_INFO_QUEUE,
				    sizeof (queue_id), &queue_id)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  return queue_to_py_object (obj->inf_obj->inferior, queue_id).release ();
}

static PyObject *
dispatchpy_get_target_id (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  try
    {
      std::string s = amd_dbgapi_dispatch_target_id_string (obj->dispatch_id);
      return host_string_to_python_string (s.c_str ()).release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

static PyObject *
dispatchpy_get_grid_dimensions (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  uint32_t dims = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				    AMD_DBGAPI_DISPATCH_INFO_GRID_DIMENSIONS,
				    sizeof (dims), &dims);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_dispatch_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (dims).release ();
}

static PyObject *
dispatchpy_get_grid_sizes (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  uint32_t sizes[3] = { 0, 0, 0 };
  amd_dbgapi_status_t status
    = amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				    AMD_DBGAPI_DISPATCH_INFO_GRID_SIZES,
				    sizeof (sizes), sizes);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_dispatch_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return vec3_to_py_tuple (sizes).release ();
}

static PyObject *
dispatchpy_get_workgroup_sizes (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  uint16_t sizes[3] = { 0, 0, 0 };
  amd_dbgapi_status_t status
    = amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				    AMD_DBGAPI_DISPATCH_INFO_WORKGROUP_SIZES,
				    sizeof (sizes), sizes);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_dispatch_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return vec3_to_py_tuple (sizes).release ();
}

static PyObject *
dispatchpy_get_cluster_sizes (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  amd_dbgapi_cluster_mode_t mode;
  if (amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				    AMD_DBGAPI_DISPATCH_INFO_CLUSTER_MODE,
				    sizeof (mode), &mode)
      != AMD_DBGAPI_STATUS_SUCCESS
      || mode == AMD_DBGAPI_CLUSTER_MODE_DISABLED)
    return py_none ().release ();

  uint32_t sizes[3] = { 0, 0, 0 };
  if (amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				    AMD_DBGAPI_DISPATCH_INFO_CLUSTER_SIZES,
				    sizeof (sizes), sizes)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  return vec3_to_py_tuple (sizes).release ();
}

static PyObject *
dispatchpy_get_barrier (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  amd_dbgapi_dispatch_barrier_t barrier;
  amd_dbgapi_status_t status
    = amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				    AMD_DBGAPI_DISPATCH_INFO_BARRIER,
				    sizeof (barrier), &barrier);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_dispatch_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return PyBool_FromLong (barrier == AMD_DBGAPI_DISPATCH_BARRIER_PRESENT);
}

static const char *
fence_scope_to_str (amd_dbgapi_dispatch_fence_scope_t scope)
{
  switch (scope)
    {
    case AMD_DBGAPI_DISPATCH_FENCE_SCOPE_AGENT:
      return "agent";
    case AMD_DBGAPI_DISPATCH_FENCE_SCOPE_SYSTEM:
      return "system";
    case AMD_DBGAPI_DISPATCH_FENCE_SCOPE_NONE:
    default:
      return "none";
    }
}

static PyObject *
dispatchpy_get_acquire_fence (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  amd_dbgapi_dispatch_fence_scope_t scope;
  amd_dbgapi_status_t status
    = amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				    AMD_DBGAPI_DISPATCH_INFO_ACQUIRE_FENCE,
				    sizeof (scope), &scope);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_dispatch_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return host_string_to_python_string (fence_scope_to_str (scope)).release ();
}

static PyObject *
dispatchpy_get_release_fence (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  amd_dbgapi_dispatch_fence_scope_t scope;
  amd_dbgapi_status_t status
    = amd_dbgapi_dispatch_get_info (obj->dispatch_id,
				    AMD_DBGAPI_DISPATCH_INFO_RELEASE_FENCE,
				    sizeof (scope), &scope);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_dispatch_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return host_string_to_python_string (fence_scope_to_str (scope)).release ();
}

template <amd_dbgapi_dispatch_info_t Query, typename ValT>
static PyObject *
dispatchpy_get_u64_info (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  ValT val = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_dispatch_get_info (obj->dispatch_id, Query,
				    sizeof (val), &val);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_dispatch_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (val).release ();
}

static PyObject *
dispatchpy_get_kernel_name (PyObject *self, void *ignore)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  amd_dbgapi_global_address_t kernel_code = 0;
  amd_dbgapi_status_t status = amd_dbgapi_dispatch_get_info
    (obj->dispatch_id, AMD_DBGAPI_DISPATCH_INFO_KERNEL_CODE_ENTRY_ADDRESS,
     sizeof (kernel_code), &kernel_code);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  try
    {
      scoped_restore_current_thread restore_thread;
      switch_to_inferior_no_thread (obj->inf_obj->inferior);
      auto msym = lookup_minimal_symbol_by_pc_section (kernel_code, nullptr);
      if (msym.minsym == nullptr)
	return py_none ().release ();
      return host_string_to_python_string
	(msym.minsym->print_name ()).release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

static PyObject *
dispatchpy_is_valid (PyObject *self, PyObject *args)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  return PyBool_FromLong (dispatch_is_valid_internal (obj));
}

static PyObject *
dispatchpy_waves (PyObject *self, PyObject *args)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  DISPATCHPY_REQUIRE_VALID (obj);

  inferior *inf = obj->inf_obj->inferior;
  std::vector<thread_info *> matching;
  for (thread_info &tp : inf->non_exited_threads ())
    {
      if (!ptid_is_gpu (tp.ptid))
	continue;
      amd_dbgapi_dispatch_id_t w_dispatch;
      if (wave_get_info (&tp, AMD_DBGAPI_WAVE_INFO_DISPATCH, w_dispatch)
	  == AMD_DBGAPI_STATUS_SUCCESS
	  && w_dispatch == obj->dispatch_id)
	matching.push_back (&tp);
    }

  gdbpy_ref<> tup (PyTuple_New (matching.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < matching.size (); ++i)
    {
      gdbpy_ref<> w = wave_to_py_object (matching[i]);
      if (w == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, w.release ());
    }

  return tup.release ();
}

static PyObject *
dispatchpy_richcompare (PyObject *self, PyObject *other, int op)
{
  if (!PyObject_TypeCheck (other, &amdgpu_dispatch_object_type))
    {
      Py_INCREF (Py_NotImplemented);
      return Py_NotImplemented;
    }

  amdgpu_dispatch_object *lhs = (amdgpu_dispatch_object *) self;
  amdgpu_dispatch_object *rhs = (amdgpu_dispatch_object *) other;
  bool eq = (lhs->inf_obj == rhs->inf_obj
	     && lhs->dispatch_id == rhs->dispatch_id);

  if (op == Py_EQ)
    return PyBool_FromLong (eq);
  if (op == Py_NE)
    return PyBool_FromLong (!eq);
  Py_INCREF (Py_NotImplemented);
  return Py_NotImplemented;
}

static Py_hash_t
dispatchpy_hash (PyObject *self)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  Py_hash_t h = (Py_hash_t) ((uintptr_t) obj->inf_obj
			     ^ (uintptr_t) obj->dispatch_id.handle);
  return h == -1 ? -2 : h;
}

static PyObject *
dispatchpy_repr (PyObject *self)
{
  amdgpu_dispatch_object *obj = (amdgpu_dispatch_object *) self;
  return PyUnicode_FromFormat ("<%s id=%llu>", Py_TYPE (self)->tp_name,
			       (unsigned long long) obj->dispatch_id.handle);
}

static gdb_PyGetSetDef amdgpu_dispatch_getset[] =
{
  { "id", dispatchpy_get_id, nullptr, "Dispatch handle ID.", nullptr },
  { "inferior", dispatchpy_get_inferior, nullptr, "Parent gdb.Inferior.",
    nullptr },
  { "agent", dispatchpy_get_agent, nullptr, "Parent gdb.amdgpu.Agent.",
    nullptr },
  { "queue", dispatchpy_get_queue, nullptr, "Parent gdb.amdgpu.Queue.",
    nullptr },
  { "target_id", dispatchpy_get_target_id, nullptr, "Target ID string.",
    nullptr },
  { "grid_dimensions", dispatchpy_get_grid_dimensions, nullptr,
    "Number of grid dimensions (1, 2, or 3).", nullptr },
  { "grid_sizes", dispatchpy_get_grid_sizes, nullptr,
    "Grid sizes as (x, y, z) tuple.", nullptr },
  { "workgroup_sizes", dispatchpy_get_workgroup_sizes, nullptr,
    "Workgroup sizes as (x, y, z) tuple.", nullptr },
  { "cluster_sizes", dispatchpy_get_cluster_sizes, nullptr,
    "Cluster sizes as (x, y, z) tuple, or None if disabled.", nullptr },
  { "barrier", dispatchpy_get_barrier, nullptr,
    "True if dispatch has barrier bit set.", nullptr },
  { "acquire_fence", dispatchpy_get_acquire_fence, nullptr,
    "Acquire fence scope ('none', 'agent', or 'system').", nullptr },
  { "release_fence", dispatchpy_get_release_fence, nullptr,
    "Release fence scope ('none', 'agent', or 'system').", nullptr },
  { "group_segment_size",
    dispatchpy_get_u64_info<AMD_DBGAPI_DISPATCH_INFO_GROUP_SEGMENT_SIZE,
			    amd_dbgapi_size_t>,
    nullptr, "Shared/group segment (LDS) size in bytes.", nullptr },
  { "private_segment_size",
    dispatchpy_get_u64_info<AMD_DBGAPI_DISPATCH_INFO_PRIVATE_SEGMENT_SIZE,
			    amd_dbgapi_size_t>,
    nullptr, "Private segment size in bytes.", nullptr },
  { "kernel_descriptor_address",
    dispatchpy_get_u64_info<AMD_DBGAPI_DISPATCH_INFO_KERNEL_DESCRIPTOR_ADDRESS,
			    amd_dbgapi_global_address_t>,
    nullptr, "Kernel descriptor address.", nullptr },
  { "kernel_args_address",
    dispatchpy_get_u64_info<
      AMD_DBGAPI_DISPATCH_INFO_KERNEL_ARGUMENT_SEGMENT_ADDRESS,
      amd_dbgapi_global_address_t>,
    nullptr, "Kernel argument segment address.", nullptr },
  { "kernel_code_entry_address",
    dispatchpy_get_u64_info<AMD_DBGAPI_DISPATCH_INFO_KERNEL_CODE_ENTRY_ADDRESS,
			    amd_dbgapi_global_address_t>,
    nullptr, "Kernel code entry point address.", nullptr },
  { "completion_address",
    dispatchpy_get_u64_info<AMD_DBGAPI_DISPATCH_INFO_KERNEL_COMPLETION_ADDRESS,
			    amd_dbgapi_global_address_t>,
    nullptr, "Kernel completion signal address.", nullptr },
  { "kernel_name", dispatchpy_get_kernel_name, nullptr,
    "Resolved kernel function name, or None.", nullptr },
  { nullptr }
};

static PyMethodDef amdgpu_dispatch_methods[] =
{
  { "is_valid", dispatchpy_is_valid, METH_NOARGS, "is_valid () -> bool." },
  { "waves", dispatchpy_waves, METH_NOARGS,
    "waves () -> tuple of gdb.amdgpu.Wave." },
  { nullptr }
};

PyTypeObject amdgpu_dispatch_object_type =
{
  PyVarObject_HEAD_INIT (nullptr, 0)
  "gdb.amdgpu.Dispatch",		/* tp_name */
  sizeof (amdgpu_dispatch_object),	/* tp_basicsize */
  0,					/* tp_itemsize */
  dispatchpy_dealloc,			/* tp_dealloc */
  0, 0, 0, 0,
  dispatchpy_repr,			/* tp_repr */
  0, 0, 0,
  dispatchpy_hash,			/* tp_hash */
  0, 0, 0, 0, 0,
  Py_TPFLAGS_DEFAULT,			/* tp_flags */
  "AMDGPU dispatch object",		/* tp_doc */
  0, 0,
  dispatchpy_richcompare,		/* tp_richcompare */
  0, 0, 0,
  amdgpu_dispatch_methods,		/* tp_methods */
  0,
  amdgpu_dispatch_getset,		/* tp_getset */
};

/* ========================================================================
   gdb.amdgpu.Wave
   ======================================================================== */

struct amdgpu_wave_object : public PyObject
{
  thread_object *thread_obj;
  amd_dbgapi_wave_id_t wave_id;
};

static gdbpy_ref<>
wave_to_py_object (thread_info *thr)
{
  if (thr == nullptr || !ptid_is_gpu (thr->ptid))
    return py_none ();

  gdbpy_ref<> thr_obj = thread_to_thread_object (thr);
  if (thr_obj == nullptr)
    return nullptr;

  gdbpy_ref<amdgpu_wave_object> obj
    (PyObject_New (amdgpu_wave_object, &amdgpu_wave_object_type));
  if (obj == nullptr)
    return nullptr;

  obj->thread_obj = (thread_object *) thr_obj.release ();
  obj->wave_id = get_amd_dbgapi_wave_id (thr->ptid);
  return gdbpy_ref<> ((PyObject *) obj.release ());
}

static bool
wave_is_valid_internal (amdgpu_wave_object *obj)
{
  return (obj->thread_obj != nullptr
	  && obj->thread_obj->thread != nullptr
	  && obj->thread_obj->thread->state () != THREAD_EXITED);
}

#define WAVEPY_REQUIRE_VALID(Obj)					\
  do {									\
    if (!wave_is_valid_internal (Obj))					\
      {									\
	PyErr_SetString (PyExc_RuntimeError,				\
			 _("AMDGPU Wave is no longer valid."));		\
	return nullptr;							\
      }									\
  } while (0)

static void
wavepy_dealloc (PyObject *self)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  Py_XDECREF (obj->thread_obj);
  Py_TYPE (self)->tp_free (self);
}

static PyObject *
wavepy_get_id (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  return gdb_py_object_from_ulongest (obj->wave_id.handle).release ();
}

static PyObject *
wavepy_get_thread (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  if (obj->thread_obj == nullptr)
    return py_none ().release ();
  Py_INCREF (obj->thread_obj);
  return (PyObject *) obj->thread_obj;
}

static PyObject *
wavepy_get_inferior (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  if (obj->thread_obj == nullptr || obj->thread_obj->inf_obj == nullptr)
    return py_none ().release ();
  Py_INCREF (obj->thread_obj->inf_obj);
  return obj->thread_obj->inf_obj;
}

static PyObject *
wavepy_get_agent (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  amd_dbgapi_agent_id_t agent_id;
  if (amd_dbgapi_wave_get_info (obj->wave_id, AMD_DBGAPI_WAVE_INFO_AGENT,
				sizeof (agent_id), &agent_id)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  return agent_to_py_object (obj->thread_obj->thread->inf, agent_id).release ();
}

static PyObject *
wavepy_get_queue (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  amd_dbgapi_queue_id_t queue_id;
  if (amd_dbgapi_wave_get_info (obj->wave_id, AMD_DBGAPI_WAVE_INFO_QUEUE,
				sizeof (queue_id), &queue_id)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  return queue_to_py_object (obj->thread_obj->thread->inf, queue_id).release ();
}

static PyObject *
wavepy_get_dispatch (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  amd_dbgapi_dispatch_id_t dispatch_id;
  if (amd_dbgapi_wave_get_info (obj->wave_id, AMD_DBGAPI_WAVE_INFO_DISPATCH,
				sizeof (dispatch_id), &dispatch_id)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  return dispatch_to_py_object (obj->thread_obj->thread->inf,
				dispatch_id).release ();
}

static PyObject *
wavepy_get_lane_count (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  size_t count = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_wave_get_info (obj->wave_id, AMD_DBGAPI_WAVE_INFO_LANE_COUNT,
				sizeof (count), &count);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_wave_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (count).release ();
}

static PyObject *
wavepy_get_exec_mask (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  uint64_t mask = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_wave_get_info (obj->wave_id, AMD_DBGAPI_WAVE_INFO_EXEC_MASK,
				sizeof (mask), &mask);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_wave_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (mask).release ();
}

static PyObject *
wavepy_get_workgroup_id (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  uint32_t coords[3] = { 0, 0, 0 };
  if (amd_dbgapi_wave_get_info (obj->wave_id,
				AMD_DBGAPI_WAVE_INFO_WORKGROUP_COORD,
				sizeof (coords), coords)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  return vec3_to_py_tuple (coords).release ();
}

static PyObject *
wavepy_get_wave_in_group (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  uint32_t wave_in_group = 0;
  if (amd_dbgapi_wave_get_info (obj->wave_id,
				AMD_DBGAPI_WAVE_INFO_WAVE_NUMBER_IN_WORKGROUP,
				sizeof (wave_in_group), &wave_in_group)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  return gdb_py_object_from_ulongest (wave_in_group).release ();
}

static PyObject *
wavepy_get_cluster_id (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  uint32_t coords[3] = { 0, 0, 0 };
  if (amd_dbgapi_wave_get_info (obj->wave_id,
				AMD_DBGAPI_WAVE_INFO_CLUSTER_COORD,
				sizeof (coords), coords)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return py_none ().release ();

  return vec3_to_py_tuple (coords).release ();
}

static PyObject *
wavepy_get_state (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  amd_dbgapi_wave_state_t state;
  amd_dbgapi_status_t status
    = amd_dbgapi_wave_get_info (obj->wave_id, AMD_DBGAPI_WAVE_INFO_STATE,
				sizeof (state), &state);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_wave_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  const char *s = "unknown";
  switch (state)
    {
    case AMD_DBGAPI_WAVE_STATE_RUN:
      s = "run";
      break;
    case AMD_DBGAPI_WAVE_STATE_SINGLE_STEP:
      s = "single_step";
      break;
    case AMD_DBGAPI_WAVE_STATE_STOP:
      s = "stop";
      break;
    }

  return host_string_to_python_string (s).release ();
}

static PyObject *
wavepy_get_stop_reason (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  amd_dbgapi_wave_stop_reasons_t reason = AMD_DBGAPI_WAVE_STOP_REASON_NONE;
  amd_dbgapi_status_t status
    = amd_dbgapi_wave_get_info (obj->wave_id, AMD_DBGAPI_WAVE_INFO_STOP_REASON,
				sizeof (reason), &reason);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_wave_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (reason).release ();
}

static PyObject *
wavepy_get_stop_reasons (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  amd_dbgapi_wave_stop_reasons_t reason = AMD_DBGAPI_WAVE_STOP_REASON_NONE;
  amd_dbgapi_status_t status
    = amd_dbgapi_wave_get_info (obj->wave_id, AMD_DBGAPI_WAVE_INFO_STOP_REASON,
				sizeof (reason), &reason);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_wave_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  static const struct
  {
    amd_dbgapi_wave_stop_reasons_t bit;
    const char *name;
  } reason_table[] = {
    { AMD_DBGAPI_WAVE_STOP_REASON_BREAKPOINT, "breakpoint" },
    { AMD_DBGAPI_WAVE_STOP_REASON_WATCHPOINT, "watchpoint" },
    { AMD_DBGAPI_WAVE_STOP_REASON_SINGLE_STEP, "single_step" },
    { AMD_DBGAPI_WAVE_STOP_REASON_FP_INPUT_DENORMAL, "fp_input_denormal" },
    { AMD_DBGAPI_WAVE_STOP_REASON_FP_DIVIDE_BY_0, "fp_divide_by_0" },
    { AMD_DBGAPI_WAVE_STOP_REASON_FP_OVERFLOW, "fp_overflow" },
    { AMD_DBGAPI_WAVE_STOP_REASON_FP_UNDERFLOW, "fp_underflow" },
    { AMD_DBGAPI_WAVE_STOP_REASON_FP_INEXACT, "fp_inexact" },
    { AMD_DBGAPI_WAVE_STOP_REASON_FP_INVALID_OPERATION,
      "fp_invalid_operation" },
    { AMD_DBGAPI_WAVE_STOP_REASON_INT_DIVIDE_BY_0, "int_divide_by_0" },
    { AMD_DBGAPI_WAVE_STOP_REASON_DEBUG_TRAP, "debug_trap" },
    { AMD_DBGAPI_WAVE_STOP_REASON_ASSERT_TRAP, "assert_trap" },
    { AMD_DBGAPI_WAVE_STOP_REASON_TRAP, "trap" },
    { AMD_DBGAPI_WAVE_STOP_REASON_MEMORY_VIOLATION, "memory_violation" },
    { AMD_DBGAPI_WAVE_STOP_REASON_ADDRESS_ERROR, "address_error" },
    { AMD_DBGAPI_WAVE_STOP_REASON_ILLEGAL_INSTRUCTION, "illegal_instruction" },
    { AMD_DBGAPI_WAVE_STOP_REASON_ECC_ERROR, "ecc_error" },
    { AMD_DBGAPI_WAVE_STOP_REASON_FATAL_HALT, "fatal_halt" },
  };

  std::vector<const char *> names;
  for (const auto &entry : reason_table)
    if ((reason & entry.bit) != 0)
      names.push_back (entry.name);

  gdbpy_ref<> tup (PyTuple_New (names.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < names.size (); ++i)
    {
      gdbpy_ref<> s (host_string_to_python_string (names[i]));
      if (s == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, s.release ());
    }

  return tup.release ();
}

static PyObject *
wavepy_get_pc (PyObject *self, void *ignore)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  amd_dbgapi_global_address_t pc = 0;
  amd_dbgapi_status_t status
    = amd_dbgapi_wave_get_info (obj->wave_id, AMD_DBGAPI_WAVE_INFO_PC,
				sizeof (pc), &pc);
  if (status != AMD_DBGAPI_STATUS_SUCCESS)
    {
      PyErr_Format (PyExc_RuntimeError,
		    _("amd_dbgapi_wave_get_info failed (%s)"),
		    get_status_string (status));
      return nullptr;
    }

  return gdb_py_object_from_ulongest (pc).release ();
}

static PyObject *
wavepy_is_valid (PyObject *self, PyObject *args)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  return PyBool_FromLong (wave_is_valid_internal (obj));
}

static PyObject *
wavepy_lanes (PyObject *self, PyObject *args, PyObject *kw)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  WAVEPY_REQUIRE_VALID (obj);

  static const char *keywords[] = { "active_only", nullptr };
  int active_only = 0;
  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "|p", keywords,
					&active_only))
    return nullptr;

  try
    {
      thread_info *thr = obj->thread_obj->thread;
      scoped_restore_current_thread restore_thread;
      switch_to_thread (thr);
      gdbarch *arch = target_thread_architecture (thr->ptid);
      int count = gdbarch_supported_lanes_count (arch, thr);
      simd_lanes_mask_t mask = thr->active_simd_lanes_mask ();

      std::vector<int> indices;
      for (int i = 0; i < count; ++i)
	if (!active_only || is_simd_lane_active (mask, i))
	  indices.push_back (i);

      gdbpy_ref<> tup (PyTuple_New (indices.size ()));
      if (tup == nullptr)
	return nullptr;

      for (size_t i = 0; i < indices.size (); ++i)
	{
	  gdbpy_ref<> lane_obj = lane_to_lane_object (thr, indices[i]);
	  if (lane_obj == nullptr)
	    return nullptr;
	  PyTuple_SET_ITEM (tup.get (), i, lane_obj.release ());
	}

      return tup.release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

static PyObject *
wavepy_richcompare (PyObject *self, PyObject *other, int op)
{
  if (!PyObject_TypeCheck (other, &amdgpu_wave_object_type))
    {
      Py_INCREF (Py_NotImplemented);
      return Py_NotImplemented;
    }

  amdgpu_wave_object *lhs = (amdgpu_wave_object *) self;
  amdgpu_wave_object *rhs = (amdgpu_wave_object *) other;
  bool eq = (lhs->thread_obj == rhs->thread_obj
	     && lhs->wave_id == rhs->wave_id);

  if (op == Py_EQ)
    return PyBool_FromLong (eq);
  if (op == Py_NE)
    return PyBool_FromLong (!eq);
  Py_INCREF (Py_NotImplemented);
  return Py_NotImplemented;
}

static Py_hash_t
wavepy_hash (PyObject *self)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  Py_hash_t h = (Py_hash_t) ((uintptr_t) obj->thread_obj
			     ^ (uintptr_t) obj->wave_id.handle);
  return h == -1 ? -2 : h;
}

static PyObject *
wavepy_repr (PyObject *self)
{
  amdgpu_wave_object *obj = (amdgpu_wave_object *) self;
  return PyUnicode_FromFormat ("<%s id=%llu>", Py_TYPE (self)->tp_name,
			       (unsigned long long) obj->wave_id.handle);
}

static gdb_PyGetSetDef amdgpu_wave_getset[] =
{
  { "id", wavepy_get_id, nullptr, "Wave handle ID.", nullptr },
  { "thread", wavepy_get_thread, nullptr,
    "Corresponding gdb.InferiorThread.", nullptr },
  { "inferior", wavepy_get_inferior, nullptr, "Parent gdb.Inferior.", nullptr },
  { "agent", wavepy_get_agent, nullptr, "Parent gdb.amdgpu.Agent.", nullptr },
  { "queue", wavepy_get_queue, nullptr, "Parent gdb.amdgpu.Queue.", nullptr },
  { "dispatch", wavepy_get_dispatch, nullptr,
    "Parent gdb.amdgpu.Dispatch, or None.", nullptr },
  { "lane_count", wavepy_get_lane_count, nullptr,
    "Number of lanes in this wave (32 or 64).", nullptr },
  { "exec_mask", wavepy_get_exec_mask, nullptr,
    "Active lane execution bitmask.", nullptr },
  { "workgroup_id", wavepy_get_workgroup_id, nullptr,
    "Workgroup (x, y, z) coordinates, or None.", nullptr },
  { "wave_in_group", wavepy_get_wave_in_group, nullptr,
    "Wave number within the workgroup, or None.", nullptr },
  { "cluster_id", wavepy_get_cluster_id, nullptr,
    "Cluster (x, y, z) coordinates, or None.", nullptr },
  { "state", wavepy_get_state, nullptr,
    "Wave state ('run', 'single_step', 'stop').", nullptr },
  { "stop_reason", wavepy_get_stop_reason, nullptr,
    "Raw stop reason bitmask.", nullptr },
  { "stop_reasons", wavepy_get_stop_reasons, nullptr,
    "Tuple of human-readable stop reason names.", nullptr },
  { "pc", wavepy_get_pc, nullptr, "Current program counter.", nullptr },
  { nullptr }
};

static PyMethodDef amdgpu_wave_methods[] =
{
  { "is_valid", wavepy_is_valid, METH_NOARGS, "is_valid () -> bool." },
  { "lanes", (PyCFunction) wavepy_lanes, METH_VARARGS | METH_KEYWORDS,
    "lanes (active_only=False) -> tuple of gdb.Lane." },
  { nullptr }
};

PyTypeObject amdgpu_wave_object_type =
{
  PyVarObject_HEAD_INIT (nullptr, 0)
  "gdb.amdgpu.Wave",			/* tp_name */
  sizeof (amdgpu_wave_object),		/* tp_basicsize */
  0,					/* tp_itemsize */
  wavepy_dealloc,			/* tp_dealloc */
  0, 0, 0, 0,
  wavepy_repr,				/* tp_repr */
  0, 0, 0,
  wavepy_hash,				/* tp_hash */
  0, 0, 0, 0, 0,
  Py_TPFLAGS_DEFAULT,			/* tp_flags */
  "AMDGPU wave object",			/* tp_doc */
  0, 0,
  wavepy_richcompare,			/* tp_richcompare */
  0, 0, 0,
  amdgpu_wave_methods,			/* tp_methods */
  0,
  amdgpu_wave_getset,			/* tp_getset */
};

/* ========================================================================
   Module-level functions in gdb.amdgpu
   ======================================================================== */

static PyObject *
amdgpupy_agents (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "inferior", nullptr };
  PyObject *inf_arg = nullptr;

  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "|O", keywords, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  amd_dbgapi_process_id_t process_id = get_amd_dbgapi_process_id (inf);
  if (process_id == AMD_DBGAPI_PROCESS_NONE)
    return PyTuple_New (0);

  amd_dbgapi_agent_id_t *agent_list = nullptr;
  size_t agent_count = 0;
  if (amd_dbgapi_process_agent_list (process_id, &agent_count, &agent_list,
				     nullptr)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return PyTuple_New (0);

  gdb::unique_xmalloc_ptr<amd_dbgapi_agent_id_t> holder (agent_list);
  std::vector<amd_dbgapi_agent_id_t> agents (agent_list,
					     agent_list + agent_count);
  std::sort (agents.begin (), agents.end (),
	     [] (amd_dbgapi_agent_id_t a, amd_dbgapi_agent_id_t b)
	     { return a.handle < b.handle; });

  gdbpy_ref<> tup (PyTuple_New (agents.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < agents.size (); ++i)
    {
      gdbpy_ref<> a = agent_to_py_object (inf, agents[i]);
      if (a == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, a.release ());
    }

  return tup.release ();
}

static PyObject *
amdgpupy_queues (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "inferior", nullptr };
  PyObject *inf_arg = nullptr;

  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "|O", keywords, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  amd_dbgapi_process_id_t process_id = get_amd_dbgapi_process_id (inf);
  if (process_id == AMD_DBGAPI_PROCESS_NONE)
    return PyTuple_New (0);

  amd_dbgapi_queue_id_t *queue_list = nullptr;
  size_t queue_count = 0;
  if (amd_dbgapi_process_queue_list (process_id, &queue_count, &queue_list,
				     nullptr)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return PyTuple_New (0);

  gdb::unique_xmalloc_ptr<amd_dbgapi_queue_id_t> holder (queue_list);
  std::vector<amd_dbgapi_queue_id_t> queues (queue_list,
					     queue_list + queue_count);
  std::sort (queues.begin (), queues.end (),
	     [] (amd_dbgapi_queue_id_t a, amd_dbgapi_queue_id_t b)
	     { return a.handle < b.handle; });

  gdbpy_ref<> tup (PyTuple_New (queues.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < queues.size (); ++i)
    {
      gdbpy_ref<> q = queue_to_py_object (inf, queues[i]);
      if (q == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, q.release ());
    }

  return tup.release ();
}

static PyObject *
amdgpupy_dispatches (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "inferior", nullptr };
  PyObject *inf_arg = nullptr;

  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "|O", keywords, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  amd_dbgapi_process_id_t process_id = get_amd_dbgapi_process_id (inf);
  if (process_id == AMD_DBGAPI_PROCESS_NONE)
    return PyTuple_New (0);

  amd_dbgapi_dispatch_id_t *dispatch_list = nullptr;
  size_t dispatch_count = 0;
  if (amd_dbgapi_process_dispatch_list (process_id, &dispatch_count,
					&dispatch_list, nullptr)
      != AMD_DBGAPI_STATUS_SUCCESS)
    return PyTuple_New (0);

  gdb::unique_xmalloc_ptr<amd_dbgapi_dispatch_id_t> holder (dispatch_list);
  std::vector<amd_dbgapi_dispatch_id_t> dispatches
    (dispatch_list, dispatch_list + dispatch_count);
  std::sort (dispatches.begin (), dispatches.end (),
	     [] (amd_dbgapi_dispatch_id_t a, amd_dbgapi_dispatch_id_t b)
	     { return a.handle < b.handle; });

  gdbpy_ref<> tup (PyTuple_New (dispatches.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < dispatches.size (); ++i)
    {
      gdbpy_ref<> d = dispatch_to_py_object (inf, dispatches[i]);
      if (d == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, d.release ());
    }

  return tup.release ();
}

static PyObject *
amdgpupy_waves (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "inferior", nullptr };
  PyObject *inf_arg = nullptr;

  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "|O", keywords, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  std::vector<thread_info *> gpu_threads;
  for (thread_info &tp : inf->non_exited_threads ())
    if (ptid_is_gpu (tp.ptid))
      gpu_threads.push_back (&tp);

  gdbpy_ref<> tup (PyTuple_New (gpu_threads.size ()));
  if (tup == nullptr)
    return nullptr;

  for (size_t i = 0; i < gpu_threads.size (); ++i)
    {
      gdbpy_ref<> w = wave_to_py_object (gpu_threads[i]);
      if (w == nullptr)
	return nullptr;
      PyTuple_SET_ITEM (tup.get (), i, w.release ());
    }

  return tup.release ();
}

static PyObject *
amdgpupy_selected_wave (PyObject *self, PyObject *args)
{
  if (inferior_ptid == null_ptid || !ptid_is_gpu (inferior_ptid))
    return py_none ().release ();

  return wave_to_py_object (inferior_thread ()).release ();
}

static PyObject *
amdgpupy_wave_for_thread (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "thread", nullptr };
  PyObject *thr_arg = nullptr;

  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "O", keywords, &thr_arg))
    return nullptr;

  if (!PyObject_TypeCheck (thr_arg, &thread_object_type))
    {
      PyErr_SetString (PyExc_TypeError,
		       _("thread must be a gdb.InferiorThread."));
      return nullptr;
    }

  thread_object *thr_obj = (thread_object *) thr_arg;
  if (thr_obj->thread == nullptr)
    {
      PyErr_SetString (PyExc_RuntimeError, _("Thread no longer exists."));
      return nullptr;
    }

  return wave_to_py_object (thr_obj->thread).release ();
}

static PyObject *
amdgpupy_find_queues (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "pattern", "inferior", nullptr };
  const char *pattern = nullptr;
  PyObject *inf_arg = nullptr;

  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "s|O", keywords,
					&pattern, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  try
    {
      compiled_regex rx (pattern, REG_NOSUB, _("Invalid regexp"));

      amd_dbgapi_process_id_t process_id = get_amd_dbgapi_process_id (inf);
      if (process_id == AMD_DBGAPI_PROCESS_NONE)
	return PyTuple_New (0);

      amd_dbgapi_queue_id_t *queue_list = nullptr;
      size_t queue_count = 0;
      if (amd_dbgapi_process_queue_list (process_id, &queue_count, &queue_list,
					 nullptr)
	  != AMD_DBGAPI_STATUS_SUCCESS)
	return PyTuple_New (0);

      gdb::unique_xmalloc_ptr<amd_dbgapi_queue_id_t> holder (queue_list);
      std::vector<amd_dbgapi_queue_id_t> matching;
      for (size_t i = 0; i < queue_count; ++i)
	{
	  std::string tid = amd_dbgapi_queue_target_id_string (queue_list[i]);
	  if (rx.exec (tid.c_str (), 0, nullptr, 0) == 0)
	    matching.push_back (queue_list[i]);
	}

      std::sort (matching.begin (), matching.end (),
		 [] (amd_dbgapi_queue_id_t a, amd_dbgapi_queue_id_t b)
		 { return a.handle < b.handle; });

      gdbpy_ref<> tup (PyTuple_New (matching.size ()));
      if (tup == nullptr)
	return nullptr;

      for (size_t i = 0; i < matching.size (); ++i)
	{
	  gdbpy_ref<> q = queue_to_py_object (inf, matching[i]);
	  if (q == nullptr)
	    return nullptr;
	  PyTuple_SET_ITEM (tup.get (), i, q.release ());
	}

      return tup.release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

static PyObject *
amdgpupy_find_dispatches (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "pattern", "inferior", nullptr };
  const char *pattern = nullptr;
  PyObject *inf_arg = nullptr;

  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "s|O", keywords,
					&pattern, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  try
    {
      compiled_regex rx (pattern, REG_NOSUB, _("Invalid regexp"));

      amd_dbgapi_process_id_t process_id = get_amd_dbgapi_process_id (inf);
      if (process_id == AMD_DBGAPI_PROCESS_NONE)
	return PyTuple_New (0);

      amd_dbgapi_dispatch_id_t *dispatch_list = nullptr;
      size_t dispatch_count = 0;
      if (amd_dbgapi_process_dispatch_list (process_id, &dispatch_count,
					    &dispatch_list, nullptr)
	  != AMD_DBGAPI_STATUS_SUCCESS)
	return PyTuple_New (0);

      gdb::unique_xmalloc_ptr<amd_dbgapi_dispatch_id_t> holder (dispatch_list);
      scoped_restore_current_thread restore_thread;
      switch_to_inferior_no_thread (inf);

      std::vector<amd_dbgapi_dispatch_id_t> matching;
      for (size_t i = 0; i < dispatch_count; ++i)
	{
	  bool matched = false;
	  std::string tid
	    = amd_dbgapi_dispatch_target_id_string (dispatch_list[i]);
	  if (rx.exec (tid.c_str (), 0, nullptr, 0) == 0)
	    matched = true;
	  else
	    {
	      amd_dbgapi_global_address_t kernel_code = 0;
	      if (amd_dbgapi_dispatch_get_info
		    (dispatch_list[i],
		     AMD_DBGAPI_DISPATCH_INFO_KERNEL_CODE_ENTRY_ADDRESS,
		     sizeof (kernel_code), &kernel_code)
		  == AMD_DBGAPI_STATUS_SUCCESS)
		{
		  auto msym
		    = lookup_minimal_symbol_by_pc_section (kernel_code,
							   nullptr);
		  if (msym.minsym != nullptr
		      && rx.exec (msym.minsym->print_name (), 0, nullptr, 0)
			 == 0)
		    matched = true;
		}
	    }

	  if (matched)
	    matching.push_back (dispatch_list[i]);
	}

      std::sort (matching.begin (), matching.end (),
		 [] (amd_dbgapi_dispatch_id_t a, amd_dbgapi_dispatch_id_t b)
		 { return a.handle < b.handle; });

      gdbpy_ref<> tup (PyTuple_New (matching.size ()));
      if (tup == nullptr)
	return nullptr;

      for (size_t i = 0; i < matching.size (); ++i)
	{
	  gdbpy_ref<> d = dispatch_to_py_object (inf, matching[i]);
	  if (d == nullptr)
	    return nullptr;
	  PyTuple_SET_ITEM (tup.get (), i, d.release ());
	}

      return tup.release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

/* Helper to build {"requested": bool, "effective": bool}.  */

static PyObject *
make_feature_status_dict (bool requested, bool effective)
{
  gdbpy_ref<> dict (PyDict_New ());
  if (dict == nullptr)
    return nullptr;

  gdbpy_ref<> req_obj (PyBool_FromLong (requested));
  gdbpy_ref<> eff_obj (PyBool_FromLong (effective));
  if (req_obj == nullptr || eff_obj == nullptr)
    return nullptr;

  if (PyDict_SetItemString (dict.get (), "requested", req_obj.get ()) < 0
      || PyDict_SetItemString (dict.get (), "effective", eff_obj.get ()) < 0)
    return nullptr;

  return dict.release ();
}

static PyObject *
amdgpupy_get_precise_memory (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "inferior", nullptr };
  PyObject *inf_arg = nullptr;
  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "|O", keywords, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  return make_feature_status_dict
    (amd_dbgapi_get_precise_memory_requested (inf),
     amd_dbgapi_get_precise_memory_effective (inf));
}

static PyObject *
amdgpupy_set_precise_memory (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "enabled", "inferior", nullptr };
  int enabled = 0;
  PyObject *inf_arg = nullptr;
  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "p|O", keywords,
					&enabled, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  try
    {
      amd_dbgapi_set_precise_memory (inf, enabled != 0);
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }

  return py_none ().release ();
}

static PyObject *
amdgpupy_get_precise_alu_exceptions (PyObject *self, PyObject *args,
				     PyObject *kw)
{
  static const char *keywords[] = { "inferior", nullptr };
  PyObject *inf_arg = nullptr;
  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "|O", keywords, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  return make_feature_status_dict
    (amd_dbgapi_get_precise_alu_exceptions_requested (inf),
     amd_dbgapi_get_precise_alu_exceptions_effective (inf));
}

static PyObject *
amdgpupy_set_precise_alu_exceptions (PyObject *self, PyObject *args,
				     PyObject *kw)
{
  static const char *keywords[] = { "enabled", "inferior", nullptr };
  int enabled = 0;
  PyObject *inf_arg = nullptr;
  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "p|O", keywords,
					&enabled, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  try
    {
      amd_dbgapi_set_precise_alu_exceptions (inf, enabled != 0);
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }

  return py_none ().release ();
}

static PyObject *
amdgpupy_get_lds_exception (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "inferior", nullptr };
  PyObject *inf_arg = nullptr;
  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "|O", keywords, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  return make_feature_status_dict
    (amd_dbgapi_get_lds_exception_requested (inf),
     amd_dbgapi_get_lds_exception_effective (inf));
}

static PyObject *
amdgpupy_set_lds_exception (PyObject *self, PyObject *args, PyObject *kw)
{
  static const char *keywords[] = { "enabled", "inferior", nullptr };
  int enabled = 0;
  PyObject *inf_arg = nullptr;
  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "p|O", keywords,
					&enabled, &inf_arg))
    return nullptr;

  inferior *inf = resolve_inferior_arg (inf_arg);
  if (inf == nullptr)
    return nullptr;

  try
    {
      amd_dbgapi_set_lds_exception (inf, enabled != 0);
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }

  return py_none ().release ();
}

static PyObject *
amdgpupy_dbgapi_version (PyObject *self, PyObject *args)
{
  uint32_t major = 0, minor = 0, patch = 0;
  amd_dbgapi_get_version (&major, &minor, &patch);
  const char *build = amd_dbgapi_get_build_name ();
  std::string lib_path = get_amd_dbgapi_library_pathname ();

  gdbpy_ref<> dict (PyDict_New ());
  if (dict == nullptr)
    return nullptr;

  gdbpy_ref<> major_obj (gdb_py_object_from_ulongest (major));
  gdbpy_ref<> minor_obj (gdb_py_object_from_ulongest (minor));
  gdbpy_ref<> patch_obj (gdb_py_object_from_ulongest (patch));
  gdbpy_ref<> build_obj (host_string_to_python_string (build ? build : ""));
  gdbpy_ref<> path_obj (host_string_to_python_string (lib_path.c_str ()));
  if (major_obj == nullptr || minor_obj == nullptr || patch_obj == nullptr
      || build_obj == nullptr || path_obj == nullptr)
    return nullptr;

  if (PyDict_SetItemString (dict.get (), "major", major_obj.get ()) < 0
      || PyDict_SetItemString (dict.get (), "minor", minor_obj.get ()) < 0
      || PyDict_SetItemString (dict.get (), "patch", patch_obj.get ()) < 0
      || PyDict_SetItemString (dict.get (), "build", build_obj.get ()) < 0
      || PyDict_SetItemString (dict.get (), "library_path", path_obj.get ()) < 0)
    return nullptr;

  return dict.release ();
}

static PyMethodDef amdgpu_module_methods[] =
{
  { "agents", (PyCFunction) amdgpupy_agents, METH_VARARGS | METH_KEYWORDS,
    "agents (inferior=None) -> tuple of gdb.amdgpu.Agent.\n\
Return all AMDGPU agents for INFERIOR (defaults to the current inferior)." },
  { "queues", (PyCFunction) amdgpupy_queues, METH_VARARGS | METH_KEYWORDS,
    "queues (inferior=None) -> tuple of gdb.amdgpu.Queue.\n\
Return all AMDGPU queues for INFERIOR (defaults to the current inferior)." },
  { "dispatches", (PyCFunction) amdgpupy_dispatches,
    METH_VARARGS | METH_KEYWORDS,
    "dispatches (inferior=None) -> tuple of gdb.amdgpu.Dispatch.\n\
Return all active AMDGPU dispatches for INFERIOR." },
  { "waves", (PyCFunction) amdgpupy_waves, METH_VARARGS | METH_KEYWORDS,
    "waves (inferior=None) -> tuple of gdb.amdgpu.Wave.\n\
Return all active AMDGPU waves for INFERIOR." },
  { "selected_wave", amdgpupy_selected_wave, METH_NOARGS,
    "selected_wave () -> gdb.amdgpu.Wave or None.\n\
Return the AMDGPU Wave for the currently selected thread, or None." },
  { "wave_for_thread", (PyCFunction) amdgpupy_wave_for_thread,
    METH_VARARGS | METH_KEYWORDS,
    "wave_for_thread (thread) -> gdb.amdgpu.Wave or None.\n\
Return the AMDGPU Wave corresponding to THREAD, or None if not a GPU wave." },
  { "find_queues", (PyCFunction) amdgpupy_find_queues,
    METH_VARARGS | METH_KEYWORDS,
    "find_queues (pattern, inferior=None) -> tuple of gdb.amdgpu.Queue.\n\
Return queues whose target_id matches regular expression PATTERN." },
  { "find_dispatches", (PyCFunction) amdgpupy_find_dispatches,
    METH_VARARGS | METH_KEYWORDS,
    "find_dispatches (pattern, inferior=None) -> tuple of gdb.amdgpu.Dispatch.\n\
Return dispatches whose target_id or kernel_name matches PATTERN." },
  { "get_precise_memory", (PyCFunction) amdgpupy_get_precise_memory,
    METH_VARARGS | METH_KEYWORDS,
    "get_precise_memory (inferior=None) -> dict.\n\
Return {'requested': bool, 'effective': bool} for precise-memory mode." },
  { "set_precise_memory", (PyCFunction) amdgpupy_set_precise_memory,
    METH_VARARGS | METH_KEYWORDS,
    "set_precise_memory (enabled, inferior=None) -> None.\n\
Enable or disable precise-memory mode for INFERIOR." },
  { "get_precise_alu_exceptions",
    (PyCFunction) amdgpupy_get_precise_alu_exceptions,
    METH_VARARGS | METH_KEYWORDS,
    "get_precise_alu_exceptions (inferior=None) -> dict.\n\
Return {'requested': bool, 'effective': bool} for precise-alu-exceptions." },
  { "set_precise_alu_exceptions",
    (PyCFunction) amdgpupy_set_precise_alu_exceptions,
    METH_VARARGS | METH_KEYWORDS,
    "set_precise_alu_exceptions (enabled, inferior=None) -> None.\n\
Enable or disable precise-alu-exceptions mode for INFERIOR." },
  { "get_lds_exception", (PyCFunction) amdgpupy_get_lds_exception,
    METH_VARARGS | METH_KEYWORDS,
    "get_lds_exception (inferior=None) -> dict.\n\
Return {'requested': bool, 'effective': bool} for lds-exception mode." },
  { "set_lds_exception", (PyCFunction) amdgpupy_set_lds_exception,
    METH_VARARGS | METH_KEYWORDS,
    "set_lds_exception (enabled, inferior=None) -> None.\n\
Enable or disable lds-exception mode for INFERIOR." },
  { "dbgapi_version", amdgpupy_dbgapi_version, METH_NOARGS,
    "dbgapi_version () -> dict.\n\
Return ROCdbgapi version and library path metadata." },
  { nullptr }
};

static struct PyModuleDef AmdgpuModuleDef =
{
  PyModuleDef_HEAD_INIT,
  "_gdbamdgpu",
  "AMD GPU debugging bindings for ROCgdb.",
  -1,
  amdgpu_module_methods,
  nullptr,
  nullptr,
  nullptr,
  nullptr
};

PyMODINIT_FUNC
gdbpy_amdgpu_mod_func ()
{
  PyObject *mod = PyModule_Create (&AmdgpuModuleDef);
  if (mod == nullptr)
    return nullptr;

  if (gdbpy_type_ready (&amdgpu_agent_object_type, mod) < 0
      || gdbpy_type_ready (&amdgpu_queue_object_type, mod) < 0
      || gdbpy_type_ready (&amdgpu_dispatch_object_type, mod) < 0
      || gdbpy_type_ready (&amdgpu_wave_object_type, mod) < 0)
    {
      Py_DECREF (mod);
      return nullptr;
    }

  return mod;
}

#endif /* HAVE_AMD_DBGAPI */
