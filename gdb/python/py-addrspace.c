/* Python interface to architecture address spaces.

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

#include "arch-utils.h"
#include "gdbarch.h"
#include "python-internal.h"

struct addrspace_object : public PyObject
{
  /* The gdbarch that defines this address space.  */
  struct gdbarch *gdbarch;

  /* The architecture-defined address-space identifier.  */
  arch_addr_space_id id;
};

/* See python-internal.h.  */

gdbpy_ref<>
arch_addr_space_to_object (struct gdbarch *gdbarch, arch_addr_space_id id)
{
  if (gdbarch == nullptr || !gdbarch_address_spaces_p (gdbarch))
    return py_none ();

  const char *name = gdbarch_address_space_id_to_name (gdbarch, id);
  if (name == nullptr)
    return py_none ();

  gdbpy_ref<addrspace_object> obj
    (PyObject_New (addrspace_object, &addrspace_object_type));
  if (obj == nullptr)
    return nullptr;

  obj->gdbarch = gdbarch;
  obj->id = id;
  return gdbpy_ref<> ((PyObject *) obj.release ());
}

/* See python-internal.h.  */

int
gdbpy_parse_address_space (struct gdbarch *gdbarch, PyObject *obj,
			   arch_addr_space_id *out_id)
{
  if (obj == nullptr || obj == Py_None)
    {
      *out_id = ARCH_ADDR_SPACE_ID_DEFAULT;
      return 0;
    }

  if (PyObject_TypeCheck (obj, &addrspace_object_type))
    {
      addrspace_object *as_obj = (addrspace_object *) obj;
      *out_id = as_obj->id;
      return 0;
    }

  if (PyUnicode_Check (obj))
    {
      gdb::unique_xmalloc_ptr<char> name
	= python_string_to_host_string (obj);
      if (name == nullptr)
	return -1;

      std::optional<arch_addr_space_id> id
	= gdbarch_address_space_name_to_id (gdbarch, name.get ());
      if (!id.has_value ())
	{
	  PyErr_Format (PyExc_ValueError,
			_("Unknown address space '%s'."), name.get ());
	  return -1;
	}
      *out_id = *id;
      return 0;
    }

  if (PyLong_Check (obj))
    {
      ULONGEST val = gdb_py_long_as_ulongest (obj);
      if (PyErr_Occurred ())
	return -1;

      if (gdbarch_address_spaces_p (gdbarch)
	  && gdbarch_address_space_id_to_name (gdbarch, val) == nullptr)
	{
	  PyErr_Format (PyExc_ValueError,
			_("Unknown address space id %s."), pulongest (val));
	  return -1;
	}

      *out_id = val;
      return 0;
    }

  PyErr_SetString (PyExc_TypeError,
		   _("address_space must be a gdb.AddressSpace, str, int, or None."));
  return -1;
}

/* Implementation of AddressSpace.id -> int.  */

static PyObject *
aspy_get_id (PyObject *self, void *ignore)
{
  addrspace_object *obj = (addrspace_object *) self;
  return gdb_py_object_from_ulongest (obj->id).release ();
}

/* Implementation of AddressSpace.name -> str.  */

static PyObject *
aspy_get_name (PyObject *self, void *ignore)
{
  addrspace_object *obj = (addrspace_object *) self;
  const char *name = gdbarch_address_space_id_to_name (obj->gdbarch, obj->id);
  if (name == nullptr)
    return py_none ().release ();
  return host_string_to_python_string (name).release ();
}

/* Implementation of AddressSpace.architecture -> gdb.Architecture.  */

static PyObject *
aspy_get_architecture (PyObject *self, void *ignore)
{
  addrspace_object *obj = (addrspace_object *) self;
  return gdbarch_to_arch_object (obj->gdbarch).release ();
}

/* Implementation of AddressSpace.make_address (offset) -> int.
   Encodes a segment offset in this address space as a GDB CORE_ADDR.  */

static PyObject *
aspy_make_address (PyObject *self, PyObject *args, PyObject *kw)
{
  addrspace_object *obj = (addrspace_object *) self;
  static const char *keywords[] = { "offset", nullptr };
  PyObject *offset_obj = nullptr;

  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "O", keywords, &offset_obj))
    return nullptr;

  CORE_ADDR offset;
  if (get_addr_from_python (offset_obj, &offset) < 0)
    return nullptr;

  try
    {
      CORE_ADDR core_addr
	= gdbarch_segment_address_to_core_address (obj->gdbarch, obj->id,
						   offset);
      return gdb_py_object_from_ulongest (core_addr).release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

/* Implementation of AddressSpace.segment_address (address) -> int.
   Extracts the segment offset from a GDB CORE_ADDR.  */

static PyObject *
aspy_segment_address (PyObject *self, PyObject *args, PyObject *kw)
{
  addrspace_object *obj = (addrspace_object *) self;
  static const char *keywords[] = { "address", nullptr };
  PyObject *addr_obj = nullptr;

  if (!gdb_PyArg_ParseTupleAndKeywords (args, kw, "O", keywords, &addr_obj))
    return nullptr;

  CORE_ADDR addr;
  if (get_addr_from_python (addr_obj, &addr) < 0)
    return nullptr;

  try
    {
      CORE_ADDR seg_addr
	= gdbarch_segment_address_from_core_address (obj->gdbarch, addr);
      return gdb_py_object_from_ulongest (seg_addr).release ();
    }
  catch (const gdb_exception &except)
    {
      return gdbpy_handle_gdb_exception (nullptr, except);
    }
}

static PyObject *
aspy_richcompare (PyObject *self, PyObject *other, int op)
{
  if (!PyObject_TypeCheck (other, &addrspace_object_type))
    {
      Py_INCREF (Py_NotImplemented);
      return Py_NotImplemented;
    }

  addrspace_object *lhs = (addrspace_object *) self;
  addrspace_object *rhs = (addrspace_object *) other;
  bool equal = (lhs->gdbarch == rhs->gdbarch && lhs->id == rhs->id);

  if (op == Py_EQ)
    return PyBool_FromLong (equal);
  if (op == Py_NE)
    return PyBool_FromLong (!equal);

  Py_INCREF (Py_NotImplemented);
  return Py_NotImplemented;
}

static Py_hash_t
aspy_hash (PyObject *self)
{
  addrspace_object *obj = (addrspace_object *) self;
  Py_hash_t h = (Py_hash_t) ((uintptr_t) obj->gdbarch
			     ^ ((uintptr_t) obj->id * 2654435761u));
  return h == -1 ? -2 : h;
}

static PyObject *
aspy_repr (PyObject *self)
{
  addrspace_object *obj = (addrspace_object *) self;
  const char *name = gdbarch_address_space_id_to_name (obj->gdbarch, obj->id);
  return PyUnicode_FromFormat ("<%s id=%llu name='%s'>",
			       Py_TYPE (self)->tp_name,
			       (unsigned long long) obj->id,
			       name != nullptr ? name : "");
}

static int
gdbpy_initialize_addrspace ()
{
  return gdbpy_type_ready (&addrspace_object_type);
}

GDBPY_INITIALIZE_FILE (gdbpy_initialize_addrspace);

static gdb_PyGetSetDef addrspace_object_getset[] =
{
  { "id", aspy_get_id, nullptr,
    "The numeric identifier of this address space.", nullptr },
  { "name", aspy_get_name, nullptr,
    "The name of this address space.", nullptr },
  { "architecture", aspy_get_architecture, nullptr,
    "The gdb.Architecture defining this address space.", nullptr },

  { nullptr }
};

static PyMethodDef addrspace_object_methods[] =
{
  { "make_address", (PyCFunction) aspy_make_address,
    METH_VARARGS | METH_KEYWORDS,
    "make_address (offset) -> int.\n\
Encode segment OFFSET in this address space as a GDB address." },
  { "segment_address", (PyCFunction) aspy_segment_address,
    METH_VARARGS | METH_KEYWORDS,
    "segment_address (address) -> int.\n\
Extract the segment offset from a GDB address." },

  { nullptr }
};

PyTypeObject addrspace_object_type =
{
  PyVarObject_HEAD_INIT (nullptr, 0)
  "gdb.AddressSpace",			/* tp_name */
  sizeof (addrspace_object),		/* tp_basicsize */
  0,					/* tp_itemsize */
  0,					/* tp_dealloc */
  0,					/* tp_print */
  0,					/* tp_getattr */
  0,					/* tp_setattr */
  0,					/* tp_compare */
  aspy_repr,				/* tp_repr */
  0,					/* tp_as_number */
  0,					/* tp_as_sequence */
  0,					/* tp_as_mapping */
  aspy_hash,				/* tp_hash */
  0,					/* tp_call */
  0,					/* tp_str */
  0,					/* tp_getattro */
  0,					/* tp_setattro */
  0,					/* tp_as_buffer */
  Py_TPFLAGS_DEFAULT,			/* tp_flags */
  "GDB architecture address space",	/* tp_doc */
  0,					/* tp_traverse */
  0,					/* tp_clear */
  aspy_richcompare,			/* tp_richcompare */
  0,					/* tp_weaklistoffset */
  0,					/* tp_iter */
  0,					/* tp_iternext */
  addrspace_object_methods,		/* tp_methods */
  0,					/* tp_members */
  addrspace_object_getset,		/* tp_getset */
  0,					/* tp_base */
  0,					/* tp_dict */
  0,					/* tp_descr_get */
  0,					/* tp_descr_set */
  0,					/* tp_dictoffset */
  0,					/* tp_init */
  0,					/* tp_alloc */
};
