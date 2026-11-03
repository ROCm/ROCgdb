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

/* Companion stub for the YAML-authored PDB coverage fixtures.

   The YAML-generated PDBs are attached to a real PE via the CodeView RSDS
   record; GDB validates the PDB GUID/age against this executable before
   using it (gdb/pdb/pdb.c pdb_validate_guid).  This stub is only that PE:
   its debug info is discarded and replaced by the hand-authored PDB, so all
   it needs is a .text section for the fixtures' symbol offsets to resolve
   against (gdb/pdb/pdb.c map_section_offset_to_pc uses the PE's sections).  */

int
main (void)
{
  return 0;
}
