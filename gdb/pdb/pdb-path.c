/* PDB debugging format support for GDB.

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
   along with this program.  If not, see <http://www.gnu.org/licenses/>.

   This file implements PDB file path discovery for PE/COFF executables
   and the conversion of MSYS2 source paths recorded in a PDB.  */

#include "objfiles.h"
#include "pdb/pdb-internal.h"
#include "gdb_bfd.h"
#include "gdbsupport/gdb_vecs.h"

#include "coff/internal.h"
#include "libcoff.h"

#include <string.h>
#include <algorithm>
#include <array>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#include <stdint.h>
#endif
#include "filenames.h"
#include "gdbsupport/filestuff.h"
#include "gdbsupport/pathstuff.h"
#include "gdbsupport/selftest.h"
#include "gdbsupport/scope-exit.h"
#include <unistd.h>
#include <sys/stat.h>

/* <windows.h>, which <winsock2.h> also includes, cannot be included: its
   ISPTR, ISFCN, ISARY and ISTAG macros clash with coff/internal.h's.
   FIXME: Move these declarations into a separate file.  */
#ifdef _WIN32
extern "C"
{
  /* advapi32.dll: registry.  */
  long __stdcall RegOpenKeyExA (void *, const char *, unsigned long,
				unsigned long, void **);
  long __stdcall RegQueryValueExA (void *, const char *, unsigned long *,
				   unsigned long *, unsigned char *,
				   unsigned long *);
  long __stdcall RegCloseKey (void *);
  /* kernel32.dll.  */
  unsigned long __stdcall ExpandEnvironmentStringsA (const char *, char *,
						     unsigned long);
}

#define PDB_HKCU ((void *) (intptr_t) 0x80000001)
#define PDB_HKLM ((void *) (intptr_t) 0x80000002)
#define PDB_KEY_QUERY_VALUE 0x0001

#endif

namespace pdb
{

/* Path conversion debug statements, at "set debug pdb-read 2".  */
#define pdb_cvt_printf(fmt, ...)                                      \
  debug_prefixed_printf_cond (pdb_read_debug >= 2, "pdb cvt", fmt, \
			      ##__VA_ARGS__)

/* Convert a Unix-style path to a Windows path.  GDB has problems with MSVC
   compiled PDBs that may contain paths like /home/rocm/... when built under
   MSYS2.  The conversion is used before the file paths are stored to lineinfo.
   When a path is converted, the converted path is checked for presence, and the
   original path is returned if the converted one does not exist.  These are the
   path issues to solve:
   1. Under MSYS2, the linker prepends the work dir to the file path.  E.g.
      /home/user/test/C:\Program Files\...\include/__msvc_ostream.hpp
      The work dir is stripped, e.g. /<WHATEVER>/<DRIVE>:\ becomes <DRIVE>:\
   2. A pure Unix-style path, e.g. /home/user/test/file.cpp, needs the MSYS2
      Windows root prepended to it, e.g. C:/msys2/home/user/test/file.cpp.
      The MSYS2 root is not derivable, because neither the configure-time gdbdir
      nor the GDB executable directory gives it for every layout.
      For example:
	C:/msys2/mingw64/WHATEVER/gdb -> Root is C:/msys2
	C:/msys2/WHATEVER/gdb -> Root is C:/msys2
      but C:/mypath/share/gdb yields nothing.  The MSYS2_ROOT environment
      variable names the root.  When it is not set, or the file is not
      under it, a drive-letter mount /<DRIVE>/WHATEVER is tried as
      <DRIVE>:/WHATEVER, on a Windows host only.  */

static std::string
pdb_resolve_path (const char *path)
{
  if (path == nullptr || path[0] == '\0')
    return std::string ();

  /* Non-Unix paths are returned as-is.  */
  if (path[0] != '/')
    return std::string (path);

  pdb_cvt_printf ("converting path: '%s'", path);

  /* Case 1: a Windows path is embedded in a Unix prefix, e.g.
     /home/user/test/C:\Program Files\...\include/file.c.  Strip everything
     before the drive letter, which a ':' finds in the pattern /X:\ or /X:/.  */
  std::string spath (path);
  if (size_t pos = spath.find (':'); pos != std::string::npos && pos >= 2)
    {
      if (spath[pos - 2] == '/' && isalpha ((unsigned char) spath[pos - 1])
	  && pos + 1 < spath.size ()
	  && (spath[pos + 1] == '\\' || spath[pos + 1] == '/'))
	{
	  std::string result = spath.substr (pos - 1);
	  if (access (result.c_str (), F_OK) == 0)
	    {
	      pdb_cvt_printf ("Converted: '%s' -> '%s'", path,
			      result.c_str ());
	      return result;
	    }
	}

      /* If the file is not found, return the original string.
	 TODO: decide whether the later schemes should still be tried
	 once a drive letter was found.  */
      return spath;
    }

  /* Case 2: Unix-style path.  */

  /* First, try the MSYS2_ROOT environment variable.  */
  const char *env_root = getenv ("MSYS2_ROOT");
  if (env_root != nullptr && env_root[0] != '\0')
    {
      std::string result = std::string (env_root) + path;
      /* Make all directory separators the same, because the root and the path
	 may use different ones.  It is not clear whether anything else needs
	 replacing.  */
      std::replace (result.begin (), result.end (), '\\', '/');
      if (access (result.c_str (), F_OK) == 0)
	{
	  pdb_cvt_printf ("MSYS2_ROOT convert: '%s' -> '%s'", path,
			  result.c_str ());
	  return result;
	}
    }

#if defined (_WIN32) || defined (__CYGWIN__)
  /* Fallback: map a drive-letter mount such as /c/foo to C:/foo.  */
  if (isalpha ((unsigned char) path[1]) && (path[2] == '/' || path[2] == '\0'))
    {
      std::string result;
      result += (char) toupper ((unsigned char) path[1]);
      result += ':';
      result += (path[2] == '/') ? &path[2] : "/";
      if (access (result.c_str (), F_OK) == 0)
	{
	  pdb_cvt_printf ("fallback drive mount: '%s' -> '%s'", path,
			  result.c_str ());
	  return result;
	}
    }
#endif

  /* Nothing resolved; return the original path unchanged.  */
  return std::string (path);
}

/* See pdb-internal.h.  */

std::string
pdb_convert_path (const char *path)
{
  if (path == nullptr)
    return std::string ();

  /* Every C13 file block names its file again, and an unresolved path
     costs file probes, so convert each path once.  A Unix path that
     names no file yet is not kept, so a file that appears later is
     found.  */
  static std::mutex cache_mutex;
  static std::unordered_map<std::string, std::string> cache;
  {
    std::lock_guard<std::mutex> guard (cache_mutex);
    auto it = cache.find (path);
    if (it != cache.end ())
      return it->second;
  }

  /* Non-DOS hosts do not treat '\' as a separator; Windows takes both.  */
  std::string result = pdb_resolve_path (path);
  std::replace (result.begin (), result.end (), '\\', '/');
  if (path[0] == '/' && result == path)
    return result;

  std::lock_guard<std::mutex> guard (cache_mutex);
  cache.emplace (path, result);
  return result;
}

/* Return whether PATH is a regular file.  A FIFO or a device by the PDB's
   name is passed over, because opening one could block.  A path that
   cannot be examined is not a file either, so the search goes on to the
   next one.  */

static bool
file_present (const std::string &path)
{
  struct stat st;
  return stat (path.c_str (), &st) == 0 && S_ISREG (st.st_mode);
}

/* Return the directory portion of PATH (up to and including the last
   separator).  Returns a view into the input.  */

static std::string_view
pdb_get_dirname (std::string_view path)
{
  size_t pos = path.find_last_of ("/\\");
  if (pos == std::string_view::npos)
    return {};
  return path.substr (0, pos + 1);
}

enum class strip_ext
{
  no,
  yes
};

/* Extract the basename portion of PATH (after last / or \), without its
   extension when STRIP is strip_ext::yes.  Returns a view into the input.  */

static std::string_view
pdb_get_basename (std::string_view path, strip_ext strip = strip_ext::no)
{
  size_t last = path.find_last_of ("/\\");
  if (last != std::string_view::npos)
    path.remove_prefix (last + 1);

  if (strip == strip_ext::yes)
    if (size_t dot = path.find_last_of ('.'); dot != std::string_view::npos)
      path.remove_suffix (path.size () - dot);

  return path;
}

/* The extension of the file PATH names, without its dot ("exe" for
   "dir/prog.exe"), or "" when it has none.  Returns a view into PATH.  */

static std::string_view
pdb_get_extension (std::string_view path)
{
  size_t slash = path.find_last_of ("/\\");
  size_t dot = path.find_last_of ('.');

  if (dot == std::string_view::npos
      || (slash != std::string_view::npos && dot < slash))
    return {};

  return path.substr (dot + 1);
}

/* Return whether DIR, an entry of a symbol path, names a symbol server
   or a symbol server cache rather than a directory.  Such an entry starts
   with SRV*, SYMSRV* or CACHE*, in any case, as Microsoft's symbol
   handler reads them.  */

static bool
pdb_symbol_server_entry (const std::string &dir)
{
  for (const char *prefix : { "SRV*", "SYMSRV*", "CACHE*" })
    if (strncasecmp (dir.c_str (), prefix, strlen (prefix)) == 0)
      return true;
  return false;
}

/* Return DIR and NAME joined by '/', unless DIR is empty or already ends
   in a separator.  Symbol paths are Windows paths, on any host, so '\'
   counts as a separator too.  */

static std::string
pdb_join_path (std::string dir, std::string_view name)
{
  if (!dir.empty () && dir.back () != '/' && dir.back () != '\\')
    dir += '/';
  return dir + std::string (name);
}

/* Look for PDB_NAME in the directories of SEARCH_PATH and return the
   first path PRESENT accepts, or "" when there is none.  SEARCH_PATH is
   a ';'-separated list of directories.  In each directory DIR, try
   DIR/EXE_EXT/PDB_NAME first, where EXE_EXT is the executable's
   extension ("exe", "dll"), and then DIR/PDB_NAME.  Skip empty entries
   and symbol server entries, as GDB does not download PDBs.  */

static std::string
pdb_search_path (const char *search_path, std::string_view pdb_name,
		 std::string_view exe_ext, pdb_file_present_ftype present)
{
  if (search_path == nullptr || pdb_name.empty ())
    return "";

  const char *p = search_path;
  while (*p != '\0')
    {
      const char *semicolon = strchr (p, ';');
      size_t len = semicolon != nullptr ? semicolon - p : strlen (p);
      std::string dir (p, len);
      p += len + (semicolon != nullptr ? 1 : 0);

      if (dir.empty () || pdb_symbol_server_entry (dir))
	continue;

      if (!exe_ext.empty ())
	{
	  std::string path = pdb_join_path (pdb_join_path (dir, exe_ext),
					     pdb_name);
	  if (present (path))
	    return path;
	}

      std::string path = pdb_join_path (dir, pdb_name);
      if (present (path))
	return path;
    }

  return "";
}

#ifdef _WIN32

/* Registry value types.  */
inline constexpr unsigned long PDB_REG_SZ = 1;
inline constexpr unsigned long PDB_REG_EXPAND_SZ = 2;

/* Return the search path that a registry value of type TYPE holding
   VALUE gives.  Strip the terminating NULs the registry may store.  A
   REG_SZ value is the path as it is; a REG_EXPAND_SZ value has its %VAR%
   references expanded.  Any other type gives "".  */

static std::string
pdb_registry_value_path (unsigned long type, std::string value)
{
  while (!value.empty () && value.back () == '\0')
    value.pop_back ();

  if (type == PDB_REG_SZ)
    return value;
  if (type != PDB_REG_EXPAND_SZ || value.empty ())
    return "";

  unsigned long needed = ExpandEnvironmentStringsA (value.c_str (), nullptr,
						    0);
  if (needed == 0)
    return "";
  std::string expanded (needed, '\0');
  unsigned long written = ExpandEnvironmentStringsA (value.c_str (),
						     &expanded[0], needed);
  /* A variable changed between the two calls.  */
  if (written == 0 || written > needed)
    return "";
  expanded.resize (written);
  while (!expanded.empty () && expanded.back () == '\0')
    expanded.pop_back ();
  return expanded;
}

/* Return the search path in the SymbolSearchPath value under ROOT_KEY's
   Software\Microsoft\VisualStudio\MSPDB key, or "" when there is none.
   Microsoft's PDB locator (microsoft-pdb, PDB/dbi/locator.cpp) reads this
   value under HKEY_CURRENT_USER and HKEY_LOCAL_MACHINE.  */

static std::string
pdb_read_win_registry_search_path (void *root_key)
{
  void *hkey;
  if (RegOpenKeyExA (root_key, "Software\\Microsoft\\VisualStudio\\MSPDB",
		     0, PDB_KEY_QUERY_VALUE, &hkey) != 0)
    return "";
  SCOPE_EXIT { RegCloseKey (hkey); };

  unsigned long size = 0;
  if (RegQueryValueExA (hkey, "SymbolSearchPath", nullptr, nullptr, nullptr,
			&size) != 0
      || size == 0)
    return "";

  std::string value (size, '\0');
  unsigned long type;
  if (RegQueryValueExA (hkey, "SymbolSearchPath", nullptr, &type,
			(unsigned char *) &value[0], &size) != 0)
    return "";
  value.resize (std::min<size_t> (size, value.size ()));

  return pdb_registry_value_path (type, std::move (value));
}

#endif /* _WIN32 */

/* Return the registry's SymbolSearchPath, from HKEY_LOCAL_MACHINE when
   MACHINE is true and from HKEY_CURRENT_USER otherwise.  Each value is
   read once per GDB session; a later change to it is not seen.  A host
   other than Windows has no registry, so return "" there.  */

static std::string
pdb_registry_search_path (bool machine)
{
#ifdef _WIN32
  static std::optional<std::string> values[2];
  std::optional<std::string> &value = values[machine];

  if (!value.has_value ())
    value = pdb_read_win_registry_search_path (machine ? PDB_HKLM : PDB_HKCU);
  return *value;
#else
  return "";
#endif
}

/* The function pdb_find_pdb_file reads the registry with.  A selftest
   replaces it to give the registry values it needs.  */

static std::string (*pdb_registry_reader) (bool machine)
  = pdb_registry_search_path;

/* Return the index in IMAGE's sections of the section that contains the
   virtual address range [VA, VA + SIZE), or -1.  */

static int
find_section_for_vma (const pdb_pe_image &image, uint64_t va, uint64_t size)
{
  for (size_t i = 0; i < image.sections.size (); i++)
    {
      /* Compare without sums that can wrap, because VA and SIZE come
	 from the file.  */
      const pdb_pe_image::section &sect = image.sections[i];
      if (va >= sect.vma && va - sect.vma <= sect.size
	  && size <= sect.size - (va - sect.vma))
	return i;
    }

  return -1;
}

/* See pdb-internal.h.  The PE optional header's DataDirectory[PE_DEBUG_DATA]
   gives the RVA and size of an array of IMAGE_DEBUG_DIRECTORY entries.  We
   locate the section containing that RVA, read the directory entries, and
   look for one with Type == PE_IMAGE_DEBUG_TYPE_CODEVIEW.  Its
   AddressOfRawData is an RVA pointing to a CV_INFO_PDB70 record (older
   formats are not supported).
   References:
     https://learn.microsoft.com/en-us/windows/win32/debug/pe-format
     https://github.com/Microsoft/microsoft-pdb/blob/master/include/cvinfo.h
     microsoft-pdb's PDB/dbi/locator.cpp.  */

std::optional<pdb_rsds_info>
pdb_parse_rsds (const pdb_pe_image &image)
{
  uint64_t dbg_dir_sz = image.debug_dir_size;
  if (image.debug_dir_rva == 0 || dbg_dir_sz == 0)
    return std::nullopt;

  /* The sizes come from the image's headers; neither can exceed the file.
     A size of 0 means the file size is unknown.  */
  uint64_t file_size = image.file_size;
  if (file_size != 0 && dbg_dir_sz > file_size)
    return std::nullopt;

  /* Convert the RVA to an address before locating the containing
     section.  A section's address is image_base + RVA.  */
  uint64_t dbg_dir_va = image.debug_dir_rva + image.image_base;
  int dbg_dir_sect = find_section_for_vma (image, dbg_dir_va, dbg_dir_sz);
  if (dbg_dir_sect < 0)
    return std::nullopt;

  /* find_section_for_vma checked that the directory lies within the
     section's contents.  Its entries are read one at a time, so a
     large size in the file allocates nothing.  */
  uint64_t dir_offset = dbg_dir_va - image.sections[dbg_dir_sect].vma;

  /* Walk debug directory entries.  The IMAGE_DEBUG_DIRECTORY structure
     is fixed-layout (28 bytes per entry) per PE spec.  We read fields
     using fixed byte offsets to avoid depending on struct definitions
     that require machine-specific includes.  */
  constexpr size_t entry_sz = 28;
  constexpr size_t DEBUG_DIR_TYPE_OFFS = 12;
  constexpr size_t DEBUG_DIR_SIZE_OFFS = 16;
  constexpr size_t DEBUG_DIR_ADDR_OFFS = 20;
  constexpr size_t DEBUG_DIR_PTR_OFFS = 24;

  /* CV_INFO_PDB70 structure offsets (fixed per CodeView spec).  */
  constexpr size_t CV_PDB70_CVSIG_OFFS = 0;
  constexpr size_t CV_PDB70_SIG_OFFS = 4;
  constexpr size_t CV_PDB70_AGE_OFFS = 20;
  constexpr size_t CV_PDB70_PATH_OFFS = 24;

  /* This is the size of the longest CV_INFO_PDB70 record that is read.
     Its path is a Windows path, which has at most 32767 characters.  */
  constexpr size_t CV_PDB70_MAX_SIZE = CV_PDB70_PATH_OFFS + 32768;

  /* The "RSDS" magic is the PDB 7.0 CodeView signature.  coff/pe.h
     defines it as the macro CVINFO_PDB70_CVSIGNATURE, but including that
     here conflicts with the COFF headers already included above.  */
  constexpr uint32_t rsds_signature = 0x53445352;

  size_t num_entries = dbg_dir_sz / entry_sz;

  for (size_t i = 0; i < num_entries; i++)
    {
      gdb_byte entry[entry_sz];
      if (!image.read (dbg_dir_sect, entry, dir_offset + i * entry_sz,
		       entry_sz))
	return std::nullopt;

      uint32_t type = read_u32 (entry + DEBUG_DIR_TYPE_OFFS);
      uint32_t cv_sz = read_u32 (entry + DEBUG_DIR_SIZE_OFFS);
      uint32_t cv_rva = read_u32 (entry + DEBUG_DIR_ADDR_OFFS);
      uint32_t cv_ptr = read_u32 (entry + DEBUG_DIR_PTR_OFFS);

      /* Need at least header + 1 byte for filename.  */
      if (type != PE_IMAGE_DEBUG_TYPE_CODEVIEW
	  || cv_sz <= CV_PDB70_PATH_OFFS || cv_sz > CV_PDB70_MAX_SIZE
	  || (file_size != 0 && cv_sz > file_size))
	continue;

      /* Read the CodeView record from the section that contains it.  An
	 entry that is not mapped has no address (AddressOfRawData is 0), as
	 BFD notes: its record is then read at PointerToRawData, in the
	 file.  */
      auto cv_data = std::make_unique<gdb_byte[]> (cv_sz);
      bool have_cv = false;
      if (cv_rva != 0)
	{
	  uint64_t cv_va = (uint64_t) cv_rva + image.image_base;
	  int cv_sect = find_section_for_vma (image, cv_va, cv_sz);
	  if (cv_sect >= 0)
	    have_cv = image.read (cv_sect, cv_data.get (),
				  cv_va - image.sections[cv_sect].vma, cv_sz);
	}
      if (!have_cv && cv_ptr != 0
	  && (file_size == 0 || (uint64_t) cv_ptr + cv_sz <= file_size))
	have_cv = image.read_file (cv_ptr, cv_data.get (), cv_sz);
      if (!have_cv)
	continue;

      /* Only RSDS (PDB 7.0) is supported.  An image has one CodeView
	 record, so the PDB it names in another format is not read.  */
      if (read_u32 (cv_data.get () + CV_PDB70_CVSIG_OFFS)
	  != rsds_signature)
	{
	  pdb_warning ("The executable's PDB is not in the PDB 7.0 (RSDS)"
		       " format; it is not read.");
	  return std::nullopt;
	}

      pdb_rsds_info rsds;
      memcpy (rsds.guid.data (), cv_data.get () + CV_PDB70_SIG_OFFS,
	      sizeof (rsds.guid));
      rsds.age = read_u32 (cv_data.get () + CV_PDB70_AGE_OFFS);

      size_t path_max = cv_sz - CV_PDB70_PATH_OFFS;
      auto pdb_path = (const char *) (cv_data.get () + CV_PDB70_PATH_OFFS);
      size_t path_len = strnlen (pdb_path, path_max);

      /* Confirm that the RSDS record actually names a PDB.  lld-link
	 -debug:dwarf writes no PDB, and an RSDS record with an empty path.  */
      if (path_len == 0 || path_len >= path_max)
	{
	  pdb_dbg_printf ("CodeView RSDS present but no PDB filename");
	  return std::nullopt;
	}

      rsds.pdb_path = pdb_path;
      return rsds;
    }

  return std::nullopt;
}

/* See pdb-internal.h.  */

std::optional<pdb_rsds_info>
pdb_read_rsds_info (bfd *abfd)
{
  /* Only a PE file has the PE data read below; other COFF files, such
     as go32 executables, have no debug directory.  */
  const char *target = bfd_get_target (abfd);
  if (!startswith (target, "pe") && !startswith (target, "epoc-pe"))
    return std::nullopt;

  /* pe_data() gives us the parsed PE optional header.  pe_opthdr is an
     embedded struct (not a pointer) so its address is always valid.  If no
     optional header was present the fields are zero-initialized.  */
  const internal_extra_pe_aouthdr *pe_hdr = &pe_data (abfd)->pe_opthdr;

  pdb_pe_image image;
  image.image_base = pe_hdr->ImageBase;
  image.debug_dir_rva = pe_hdr->DataDirectory[PE_DEBUG_DATA].VirtualAddress;
  image.debug_dir_size = pe_hdr->DataDirectory[PE_DEBUG_DATA].Size;
  image.file_size = bfd_get_file_size (abfd);

  /* bfd_section_vma() returns image_base + RVA.  */
  std::vector<asection *> sects;
  for (asection *sect : gdb_bfd_sections (abfd))
    {
      image.sections.push_back ({ bfd_section_vma (sect),
				  bfd_section_size (sect) });
      sects.push_back (sect);
    }
  auto read = [&] (size_t i, gdb_byte *buf, uint64_t offset, uint64_t len)
    {
      return bfd_get_section_contents (abfd, sects[i], buf, offset, len);
    };
  image.read = read;
  auto read_file = [&] (uint64_t offset, gdb_byte *buf, uint64_t len)
    {
      return (bfd_seek (abfd, offset, SEEK_SET) == 0
	      && bfd_read (buf, len, abfd) == len);
    };
  image.read_file = read_file;

  std::optional<pdb_rsds_info> rsds = pdb_parse_rsds (image);
  if (rsds.has_value ())
    pdb_dbg_printf ("Found PDB in RSDS: %s", rsds->pdb_path.c_str ());
  return rsds;
}

/* See pdb-internal.h.  */

std::string
pdb_find_pdb_file (const char *exe_path, const pdb_rsds_info &rsds,
		   bool mainline, pdb_file_present_ftype matches)
{
  std::string first;
  std::string path
    = pdb_find_pdb_file (exe_path, rsds, [&] (const std::string &candidate)
      {
	if (!file_present (candidate))
	  return false;
	if (first.empty ())
	  first = candidate;
	return matches (candidate);
      });
  if (!path.empty ())
    return path;

  if (first.empty () && mainline && info_verbose)
    {
      if (!rsds.pdb_path.empty ())
	gdb_printf ("PDB file not found for RSDS: %s\n",
		    rsds.pdb_path.c_str ());
      else
	gdb_printf ("PDB file not found for EXE: %s\n", exe_path);
    }
  return first;
}

/* See pdb-internal.h.  */

std::string
pdb_find_pdb_file (const char *exe_path, const pdb_rsds_info &rsds,
		   pdb_file_present_ftype present)
{
  pdb_dbg_printf ("RSDS info: guid=%s age=%u path=%s",
		  pdb_format_guid (rsds.guid.data ()).c_str (), rsds.age,
		  rsds.pdb_path.c_str ());

  /* Return whether PATH is a file, and report it with MSG, which says
     how it was found.  */
  auto found = [&] (const std::string &path, const char *msg)
    {
      if (path.empty () || !present (path))
	return false;
      pdb_dbg_printf ("%s: %s", msg, path.c_str ());
      return true;
    };

  std::string_view exe_dir = pdb_get_dirname (exe_path);
  std::string_view exe_name = pdb_get_basename (exe_path, strip_ext::yes);
  std::string_view exe_ext = pdb_get_extension (exe_path);
  std::string path;

  /* Derive the PDB basename from the RSDS record when it is present.  */
  std::string pdb_path;
  std::string_view pdb_basename;

  if (!rsds.pdb_path.empty ())
    {
      pdb_path = rsds.pdb_path;
      std::replace (pdb_path.begin (), pdb_path.end (), '\\', '/');
      pdb_basename = pdb_get_basename (pdb_path);
    }

  /* Try "EXE DIR / PDB BASENAME" path.  */
  if (!pdb_basename.empty ())
    {
      path = std::string (exe_dir) + std::string (pdb_basename);
      if (found (path, "Using PDB basename from RSDS"))
	return path;
    }

  /* Try EXE path with extension replaced by .pdb.  */
  if (exe_path[0] != '\0')
    {
      path = std::string (exe_dir) + std::string (exe_name) + ".pdb";
      if (found (path, "Using PDB path next to EXE"))
	return path;
    }

  /* Choose the name the PDB is looked for under in the directories
     below.  Use the name the RSDS record gives, or the executable's name
     with ".pdb" when the record gives none.  */
  std::string pdb_name (pdb_basename);
  if (pdb_name.empty () && !exe_name.empty ())
    pdb_name = std::string (exe_name) + ".pdb";

  /* Try each entry in debug-file-directory.  */
  if (!debug_file_directory.empty () && !pdb_name.empty ())
    {
      std::vector<gdb::unique_xmalloc_ptr<char>> dirs
	= dirnames_to_char_ptr_vec (debug_file_directory.c_str ());
      for (const auto &dir : dirs)
	{
	  path = pdb_join_path (dir.get (), pdb_name);
	  if (found (path, "Using PDB from debug-file-directory"))
	    return path;
	}
    }

  /* Try the RSDS path as-is, unless it is a network path
     (\\host\share\...) or a device path (\\?\..., \\.\...): opening one
     named by an untrusted executable makes Windows send the user's
     credentials to that host.  Both begin with two separators, which were
     all made '/' above.  Nor is a path that is not absolute on this host
     tried, such as a Windows path on a POSIX host: it would be looked for
     in GDB's working directory.  */
  bool network_path = startswith (pdb_path, "//");
  /* A drive-relative path, "C:foo.pdb", is relative to the drive's
     current directory, so it is not absolute either.  */
  bool absolute = (IS_ABSOLUTE_PATH (pdb_path.c_str ())
		   && !(HAS_DRIVE_SPEC (pdb_path.c_str ())
			&& !IS_DIR_SEPARATOR (pdb_path[2])));
  if (network_path)
    pdb_dbg_printf ("Not opening the network PDB path from RSDS: %s",
		    pdb_path.c_str ());
  else if (!pdb_path.empty () && !absolute)
    pdb_dbg_printf ("Not opening the relative PDB path from RSDS: %s",
		    pdb_path.c_str ());
  else if (!pdb_path.empty ())
    {
      path = pdb_path;
      if (found (path, "Using PDB path from RSDS"))
	return path;
    }

  /* Search the symbol paths, in the order Microsoft's PDB locator reads
     them: _NT_ALT_SYMBOL_PATH, _NT_SYMBOL_PATH, and then the registry's
     SymbolSearchPath, which exists only on a Windows host.  Read each
     path only when the ones before it do not give the PDB.  See
     https://learn.microsoft.com/en-us/windows/win32/debug/symbol-paths
     and microsoft-pdb PDB/dbi/locator.cpp.  */
  auto try_search_path = [&] (const std::string &search_path,
			      const char *msg)
    {
      path = pdb_search_path (search_path.c_str (), pdb_name, exe_ext,
			      present);
      if (path.empty ())
	return false;
      pdb_dbg_printf ("%s: %s", msg, path.c_str ());
      return true;
    };
  const char *alt_path = getenv ("_NT_ALT_SYMBOL_PATH");
  const char *sym_path = getenv ("_NT_SYMBOL_PATH");
  if (try_search_path (alt_path != nullptr ? alt_path : "",
		       "Using PDB path from _NT_ALT_SYMBOL_PATH")
      || try_search_path (sym_path != nullptr ? sym_path : "",
			  "Using PDB path from _NT_SYMBOL_PATH")
      || try_search_path (pdb_registry_reader (false),
			  "Using PDB path from HKCU")
      || try_search_path (pdb_registry_reader (true),
			  "Using PDB path from HKLM"))
    return path;

  return "";
}

/* See pdb-internal.h.  */

bfd_size_type
pdb_section_extent (bfd *abfd, asection *sect)
{
  bfd_size_type size = bfd_section_size (sect);
  if (bfd_get_flavour (abfd) == bfd_target_coff_flavour
      && obj_pe (abfd)
      && coff_section_data (abfd, sect) != nullptr
      && pei_section_data (abfd, sect) != nullptr)
    size = std::max (size, pei_section_data (abfd, sect)->virt_size);
  return size;
}

#if GDB_SELF_TEST

namespace selftests
{

/* A test_image is a PE image of one section, at RVA 0x1000.  The section
   holds a debug directory of one CodeView entry at offset 0, and after
   it, at offset 0x1c, the RSDS record of GUID, AGE and PATH.  The file is
   0x600 bytes.  */

struct test_image
{
  test_image (const std::array<gdb_byte, 16> &guid, uint32_t age,
	      const std::string &path)
  {
    image.image_base = 0x140000000;
    image.debug_dir_rva = 0x1000;
    image.debug_dir_size = 28;
    image.file_size = 0x600;
    image.sections.push_back ({ image.image_base + 0x1000, 0x400 });

    gdb::byte_vector &data = contents;
    data.assign (0x400, 0);
    /* Write the entry's type and the record's size and RVA.  */
    put_u32 (data, 12, PE_IMAGE_DEBUG_TYPE_CODEVIEW);
    put_u32 (data, 16, 24 + path.size () + 1);
    put_u32 (data, 20, 0x1000 + 0x1c);
    memcpy (&data[0x1c], "RSDS", 4);
    memcpy (&data[0x1c + 4], guid.data (), guid.size ());
    put_u32 (data, 0x1c + 20, age);
    memcpy (&data[0x1c + 24], path.c_str (), path.size ());
  }

  /* The RSDS record pdb_parse_rsds finds.  */
  std::optional<pdb_rsds_info> parse () const
  {
    auto read = [&] (size_t i, gdb_byte *buf, uint64_t offset,
		     uint64_t len)
      {
	if (i != 0 || offset > contents.size ()
	    || len > contents.size () - offset)
	  return false;
	memcpy (buf, contents.data () + offset, len);
	return true;
      };
    auto read_file = [&] (uint64_t offset, gdb_byte *buf, uint64_t len)
      {
	if (offset > contents.size () || len > contents.size () - offset)
	  return false;
	memcpy (buf, contents.data () + offset, len);
	return true;
      };
    pdb_pe_image copy = image;
    copy.read = read;
    copy.read_file = read_file;
    return pdb_parse_rsds (copy);
  }

  pdb_pe_image image;
  gdb::byte_vector contents;
};

/* Check that pdb_parse_rsds reads the GUID, age and PDB path of the
   CodeView entry.  It gives nothing for a debug directory or CodeView
   record that lies outside the file or its section, or is too small or
   too large.  */

static void
test_rsds_info ()
{
  std::array<gdb_byte, 16> guid;
  for (int i = 0; i < 16; i++)
    guid[i] = i + 1;
  const std::string path = "C:\\build\\prog.pdb";
  const test_image good (guid, 7, path);

  std::optional<pdb_rsds_info> rsds = good.parse ();
  SELF_CHECK (rsds.has_value ());
  SELF_CHECK (rsds->guid == guid);
  SELF_CHECK (rsds->age == 7);
  SELF_CHECK (rsds->pdb_path == path);

  /* No debug directory, or one of no bytes.  */
  test_image t = good;
  t.image.debug_dir_rva = 0;
  SELF_CHECK (!t.parse ().has_value ());
  t = good;
  t.image.debug_dir_size = 0;
  SELF_CHECK (!t.parse ().has_value ());

  /* Check a debug directory that is larger than the file or its section,
     or that lies outside every section.  */
  for (uint32_t size : { 0xf0000000u, 0x401u })
    {
      t = good;
      t.image.debug_dir_size = size;
      SELF_CHECK (!t.parse ().has_value ());
    }
  t = good;
  t.image.debug_dir_rva = 0x5000;
  SELF_CHECK (!t.parse ().has_value ());

  /* Check that an entry is skipped when it has another type, or when its
     CodeView record is too small for a path, larger than its section or
     the file, or outside every section.  */
  auto patched = [&] (size_t offset, uint32_t v)
    {
      test_image p = good;
      put_u32 (p.contents, offset, v);
      return p.parse ();
    };
  SELF_CHECK (!patched (12, 4).has_value ());
  for (uint32_t size : { 24u, 0x500u, 0x1000u, 0x10000u })
    SELF_CHECK (!patched (16, size).has_value ());
  for (uint32_t rva : { 0u, 0x5000u })
    SELF_CHECK (!patched (20, rva).has_value ());

  /* A CodeView record longer than the longest path needs is skipped even
     when its section holds it and the file size is unknown; one just
     within that length is read.  */
  test_image big = good;
  big.image.file_size = 0;
  big.image.sections[0].size = 0x10000;
  big.contents.resize (0x10000, 0);
  put_u32 (big.contents, 16, 0x9000);
  SELF_CHECK (!big.parse ().has_value ());
  put_u32 (big.contents, 16, 0x8000);
  rsds = big.parse ();
  SELF_CHECK (rsds.has_value () && rsds->pdb_path == path);

  /* A record in no section is read at PointerToRawData, within the file
     only.  */
  auto at_file_offset = [&] (uint32_t ptr)
    {
      test_image p = good;
      put_u32 (p.contents, 20, 0);
      put_u32 (p.contents, 24, ptr);
      return p.parse ();
    };
  rsds = at_file_offset (0x1c);
  SELF_CHECK (rsds.has_value () && rsds->age == 7 && rsds->pdb_path == path);
  SELF_CHECK (!at_file_offset (0x5f0).has_value ());
  SELF_CHECK (!at_file_offset (0).has_value ());

  /* The second of two entries is found when the first is skipped.  The
     RSDS record moves past the second entry, a copy of the first; the
     first becomes another type.  */
  t = good;
  memmove (&t.contents[0x1c + 28], &t.contents[0x1c], 0x100);
  memcpy (&t.contents[28], &t.contents[0], 28);
  put_u32 (t.contents, 28 + 20, 0x1000 + 0x1c + 28);
  put_u32 (t.contents, 12, 4);
  t.image.debug_dir_size = 56;
  rsds = t.parse ();
  SELF_CHECK (rsds.has_value () && rsds->age == 7);

  /* A CodeView record of another format (NB10) is not read, with a
     warning.  An RSDS record with an empty path, or a path without its
     terminator in the record, names no PDB and gives none.  */
  struct test_warnings final : warning_hook_handler_type
  {
    void warn (const char *format, va_list args) override
      ATTRIBUTE_PRINTF (2, 0)
    {
      messages.push_back (string_vprintf (format, args));
    }

    std::vector<std::string> messages;
  };
  test_warnings warnings;
  {
    scoped_restore_warning_hook restore (&warnings);
    SELF_CHECK (!patched (0x1c, 0x3031424e).has_value ());
    SELF_CHECK (warnings.messages.size () == 1
		&& warnings.messages[0].find ("RSDS") != std::string::npos);

    warnings.messages.clear ();
    SELF_CHECK (!test_image (guid, 7, "").parse ().has_value ());
    SELF_CHECK (!patched (16, 24 + path.size ()).has_value ());
    SELF_CHECK (warnings.messages.empty ());
  }

  /* A section that cannot be read.  */
  t = good;
  t.contents.resize (16);
  SELF_CHECK (!t.parse ().has_value ());
}

/* Check where the PDB is looked for.  It is looked for under the RSDS
   record's base name next to the executable, then under the executable's
   own name there, then at the RSDS path itself unless that names a
   network or device path or is not absolute on this host.  A set holds
   the paths of the files that exist.  */

static void
test_find_pdb_file ()
{
  std::set<std::string> files;
  auto present = [&] (const std::string &path)
    {
      return files.count (path) != 0;
    };

  /* Use a path that is absolute on this host, once spelled as the RSDS
     record gives it and once as GDB tries it.  */
#ifdef _WIN32
  const char *abs_rsds = "C:\\build\\out\\linked.pdb";
  const char *abs_path = "C:/build/out/linked.pdb";
#else
  const char *abs_rsds = "/build/out/linked.pdb";
  const char *abs_path = "/build/out/linked.pdb";
#endif

  pdb_rsds_info rsds;
  rsds.pdb_path = abs_rsds;
  auto find = [&] ()
    {
      return pdb_find_pdb_file ("dir/prog.exe", rsds, present);
    };

  SELF_CHECK (find ().empty ());
  files.insert (abs_path);
  SELF_CHECK (find () == abs_path);
  files.insert ("dir/prog.pdb");
  SELF_CHECK (find () == "dir/prog.pdb");
  files.insert ("dir/linked.pdb");
  SELF_CHECK (find () == "dir/linked.pdb");

  /* For an executable named without a directory, the base name from the
     RSDS record is looked for in the current directory.  */
  files.insert ("linked.pdb");
  SELF_CHECK (pdb_find_pdb_file ("prog.exe", rsds, present)
	      == "linked.pdb");
  files.erase ("linked.pdb");

  /* With no RSDS path, the PDB is looked for under the executable's
     name.  For an executable in the current directory, it is looked for
     there.  */
  pdb_rsds_info none;
  SELF_CHECK (pdb_find_pdb_file ("dir/prog.exe", none, present)
	      == "dir/prog.pdb");
  files.insert ("prog.pdb");
  SELF_CHECK (pdb_find_pdb_file ("prog.exe", none, present)
	      == "prog.pdb");

  /* A network or device path, or a relative one, is not opened, but its
     base name is still looked for next to the executable.  */
  files = { "//host/share/linked.pdb", "//?/C:/linked.pdb",
	    "out/linked.pdb" };
  for (const char *not_opened : { "\\\\host\\share\\linked.pdb",
				  "//host/share/linked.pdb",
				  "\\\\?\\C:\\linked.pdb",
				  "out\\linked.pdb" })
    {
      rsds.pdb_path = not_opened;
      SELF_CHECK (find ().empty ());
      files.insert ("dir/linked.pdb");
      SELF_CHECK (find () == "dir/linked.pdb");
      files.erase ("dir/linked.pdb");
    }
}

/* Test the order pdb_find_pdb_file searches in when the PDB is not next
   to the executable.  Check that it tries each directory of
   debug-file-directory in order, then the RSDS path, then
   _NT_ALT_SYMBOL_PATH and _NT_SYMBOL_PATH, and last the registry's
   SymbolSearchPath under HKEY_CURRENT_USER and then HKEY_LOCAL_MACHINE.
   Check that the registry is read only when it is needed.  */

static void
test_find_pdb_file_search ()
{
  const std::string saved_dirs = debug_file_directory;
  const char *alt = getenv ("_NT_ALT_SYMBOL_PATH");
  const char *sym = getenv ("_NT_SYMBOL_PATH");
  const std::string saved_alt = alt != nullptr ? alt : "";
  const std::string saved_sym = sym != nullptr ? sym : "";
  const bool had_alt = alt != nullptr, had_sym = sym != nullptr;
  SCOPE_EXIT
    {
      debug_file_directory = saved_dirs;
      if (had_alt)
	setenv ("_NT_ALT_SYMBOL_PATH", saved_alt.c_str (), 1);
      else
	unsetenv ("_NT_ALT_SYMBOL_PATH");
      if (had_sym)
	setenv ("_NT_SYMBOL_PATH", saved_sym.c_str (), 1);
      else
	unsetenv ("_NT_SYMBOL_PATH");
      pdb_registry_reader = pdb_registry_search_path;
    };

  /* Replace the registry by these two search paths, for
     HKEY_CURRENT_USER and HKEY_LOCAL_MACHINE, and count the reads.  */
  static std::string registry[2];
  static int registry_reads;
  registry[0] = registry[1] = "";
  pdb_registry_reader = [] (bool machine)
    {
      registry_reads++;
      return registry[machine];
    };

  std::set<std::string> files = { "first/linked.pdb", "second/linked.pdb",
				  "env/linked.pdb", "env/exe/linked.pdb" };
  auto present = [&] (const std::string &path)
    {
      return files.count (path) != 0;
    };

  /* Use a path that is absolute on this host, once spelled as the RSDS
     record gives it and once as GDB tries it.  */
#ifdef _WIN32
  const char *abs_rsds = "C:\\nowhere\\linked.pdb";
  const char *abs_path = "C:/nowhere/linked.pdb";
#else
  const char *abs_rsds = "/nowhere/linked.pdb";
  const char *abs_path = "/nowhere/linked.pdb";
#endif

  pdb_rsds_info rsds;
  rsds.pdb_path = abs_rsds;
  auto find = [&] (const std::string &dirs, const char *alt_path,
		   const char *sym_path)
    {
      debug_file_directory = dirs;
      setenv ("_NT_ALT_SYMBOL_PATH", alt_path, 1);
      setenv ("_NT_SYMBOL_PATH", sym_path, 1);
      return pdb_find_pdb_file ("dir/prog.exe", rsds, present);
    };

  const std::string sep (1, DIRNAME_SEPARATOR);

  /* The debug directories in their order, a missing one skipped, and
     before the environment.  */
  SELF_CHECK (find ("first" + sep + "second", "env", "env")
	      == "first/linked.pdb");
  SELF_CHECK (find ("second" + sep + "first", "", "") == "second/linked.pdb");
  SELF_CHECK (find ("none" + sep + "second", "", "") == "second/linked.pdb");

  /* The RSDS path after the debug directories, before the environment.  */
  files.insert (abs_path);
  SELF_CHECK (find ("first", "env", "env") == "first/linked.pdb");
  SELF_CHECK (find ("", "env", "env") == abs_path);
  files.erase (abs_path);

  /* _NT_ALT_SYMBOL_PATH before _NT_SYMBOL_PATH, and in each directory
     the executable's extension subdirectory first.  */
  SELF_CHECK (find ("", "env", "first") == "env/exe/linked.pdb");
  SELF_CHECK (find ("", "", "env") == "env/exe/linked.pdb");
  files.erase ("env/exe/linked.pdb");
  SELF_CHECK (find ("", "", "env") == "env/linked.pdb");
  SELF_CHECK (find ("", "", ";first;;env;") == "first/linked.pdb");

  /* A Windows path in the environment.  */
  files.insert ("C:\\sym\\env/linked.pdb");
  SELF_CHECK (find ("", "C:\\sym\\env", "") == "C:\\sym\\env/linked.pdb");

  /* Check that the registry comes after the environment, and
     HKEY_CURRENT_USER before HKEY_LOCAL_MACHINE.  */
  files = { "env/linked.pdb", "user/linked.pdb", "machine/linked.pdb" };
  registry[0] = "user";
  registry[1] = "machine";
  registry_reads = 0;
  SELF_CHECK (find ("", "", "env") == "env/linked.pdb");
  /* Check that the registry is not read when the environment gives the
     PDB.  */
  SELF_CHECK (registry_reads == 0);
  SELF_CHECK (find ("", "", "") == "user/linked.pdb");
  SELF_CHECK (registry_reads == 1);
  registry[0] = "srv*c:/symbols*https://msdl.example;none";
  SELF_CHECK (find ("", "", "") == "machine/linked.pdb");
  SELF_CHECK (registry_reads == 3);
  registry[0] = registry[1] = "";

  /* Check that, when the RSDS record gives no PDB name, the debug
     directories and the symbol paths are searched for the executable's
     name with ".pdb".  */
  rsds.pdb_path.clear ();
  files = { "first/prog.pdb", "env/exe/prog.pdb" };
  SELF_CHECK (find ("first", "env", "") == "first/prog.pdb");
  SELF_CHECK (find ("", "env", "") == "env/exe/prog.pdb");
  rsds.pdb_path = abs_rsds;

  files.clear ();
  SELF_CHECK (find ("first", "env", "env").empty ());
}

/* Splitting a path into its directory, base name and extension; both
   separators count.  */

static void
test_path_parts ()
{
  SELF_CHECK (pdb_get_dirname ("C:\\a\\b.pdb") == "C:\\a\\");
  SELF_CHECK (pdb_get_dirname ("/a/b/c.pdb") == "/a/b/");
  SELF_CHECK (pdb_get_dirname ("c.pdb").empty ());
  SELF_CHECK (pdb_get_dirname ("a/") == "a/");

  SELF_CHECK (pdb_get_basename ("C:\\a\\b.pdb") == "b.pdb");
  SELF_CHECK (pdb_get_basename ("/a/b.c.pdb", strip_ext::yes) == "b.c");
  SELF_CHECK (pdb_get_basename ("noext", strip_ext::yes) == "noext");
  SELF_CHECK (pdb_get_basename ("a/").empty ());

  SELF_CHECK (pdb_get_extension ("a/b.exe") == "exe");
  SELF_CHECK (pdb_get_extension ("a.b/c").empty ());
  SELF_CHECK (pdb_get_extension ("a\\b.c.dll") == "dll");
  SELF_CHECK (pdb_get_extension ("noext").empty ());
}

/* Test pdb_convert_path.  Check that a path that names no Unix root is kept,
   with '/' separators, that a Unix path that nothing on the host resolves
   is kept, and that one naming a file under MSYS2_ROOT is converted, also
   when the file is created after the path was first converted.  */

static void
test_convert_path ()
{
  SELF_CHECK (pdb_convert_path (nullptr).empty ());
  SELF_CHECK (pdb_convert_path ("").empty ());
  SELF_CHECK (pdb_convert_path ("C:\\src\\a.c") == "C:/src/a.c");
  SELF_CHECK (pdb_convert_path ("rel\\a.c") == "rel/a.c");
  SELF_CHECK (pdb_convert_path ("/pdb-selftest-none/a.c")
	      == "/pdb-selftest-none/a.c");
  SELF_CHECK (pdb_convert_path ("/home/u/C:\\pdb-selftest-none\\a.c")
	      == "/home/u/C:/pdb-selftest-none/a.c");

  /* A Unix path names a file under MSYS2_ROOT.  */
  const char *name = "pdb-selftest-convert.c";
  std::string file = gdb_abspath (name);
  std::string root = file.substr (0, file.size () - strlen (name) - 1);
  gdb_file_up f = gdb_fopen_cloexec (file.c_str (), "w");
  SELF_CHECK (f != nullptr);
  f.reset ();
  const char *old_root = getenv ("MSYS2_ROOT");
  std::string saved_root = old_root != nullptr ? old_root : "";
  SCOPE_EXIT
    {
      unlink (file.c_str ());
      if (old_root != nullptr)
	setenv ("MSYS2_ROOT", saved_root.c_str (), 1);
      else
	unsetenv ("MSYS2_ROOT");
    };
  setenv ("MSYS2_ROOT", root.c_str (), 1);
  std::string expected = root + "/" + name;
  std::replace (expected.begin (), expected.end (), '\\', '/');
  SELF_CHECK (pdb_convert_path ((std::string ("/") + name).c_str ())
	      == expected);

  /* A file created after its path was first converted is found.  */
  const char *late = "pdb-selftest-late.c";
  std::string late_unix = std::string ("/") + late;
  std::string late_file = root + "/" + late;
  SELF_CHECK (pdb_convert_path (late_unix.c_str ()) == late_unix);
  gdb_file_up lf = gdb_fopen_cloexec (late_file.c_str (), "w");
  SELF_CHECK (lf != nullptr);
  lf.reset ();
  std::string late_expected = late_file;
  std::replace (late_expected.begin (), late_expected.end (), '\\', '/');
  std::string late_converted = pdb_convert_path (late_unix.c_str ());
  unlink (late_file.c_str ());
  SELF_CHECK (late_converted == late_expected);

#ifdef _WIN32
  /* Without MSYS2_ROOT, a Unix path is not looked up under the MSYS2
     installation directories of the drives.  */
  const char *probe = "pdb-selftest-noroot.c";
  std::string probe_file = std::string ("C:/msys64/") + probe;
  gdb_file_up p = gdb_fopen_cloexec (probe_file.c_str (), "w");
  if (p != nullptr)
    {
      p.reset ();
      unsetenv ("MSYS2_ROOT");
      std::string unix_path = std::string ("/") + probe;
      std::string converted = pdb_convert_path (unix_path.c_str ());
      unlink (probe_file.c_str ());
      SELF_CHECK (converted == unix_path);
    }
#endif
}

/* Test pdb_search_path.  Check that it tries each ';'-separated
   directory as <dir>/<ext>/<pdb> before <dir>/<pdb>, and that it skips
   empty entries and symbol server entries in any case.  */

static void
test_search_path ()
{
  std::set<std::string> files = { "two/x.pdb", "two/exe/x.pdb",
				  "C:\\sym\\x.pdb" };
  auto present = [&] (const std::string &path)
    {
      return files.count (path) != 0;
    };

  std::string path = "one;two";
  SELF_CHECK (pdb_search_path (path.c_str (), "x.pdb", "exe", present)
	      == "two/exe/x.pdb");
  SELF_CHECK (pdb_search_path (path.c_str (), "x.pdb", "", present)
	      == "two/x.pdb");
  SELF_CHECK (pdb_search_path (path.c_str (), "x.pdb", "dll", present)
	      == "two/x.pdb");

  /* Check that a directory that ends in either separator gets no second
     one.  */
  files.insert ("sym/x.pdb");
  SELF_CHECK (pdb_search_path ("sym/", "x.pdb", "", present)
	      == "sym/x.pdb");
  SELF_CHECK (pdb_search_path ("C:\\sym\\", "x.pdb", "", present)
	      == "C:\\sym\\x.pdb");

  path = ";;SRV*cache*https://msdl.example;SYMSRV*x;CACHE*y;two/";
  SELF_CHECK (pdb_search_path (path.c_str (), "x.pdb", "", present)
	      == "two/x.pdb");
  files.insert ("srv*two/x.pdb");
  files.insert ("Cache*two/x.pdb");
  SELF_CHECK (pdb_search_path ("srv*two;Cache*two", "x.pdb", "", present)
	      .empty ());
  SELF_CHECK (pdb_search_path (path.c_str (), "missing.pdb", "exe",
			       present).empty ());
  SELF_CHECK (pdb_search_path (path.c_str (), "", "", present).empty ());
  SELF_CHECK (pdb_search_path (nullptr, "x.pdb", "", present).empty ());
  SELF_CHECK (pdb_search_path ("", "x.pdb", "", present).empty ());
}

#ifdef _WIN32

/* Test pdb_registry_value_path.  Check that a REG_SZ value is kept as it
   is and a REG_EXPAND_SZ value has its %VAR% references expanded, both
   without the terminating NULs the registry may store.  Check that a
   value of another type gives no search path.  */

static void
test_registry_value_path ()
{
  /* Every Windows process has SystemRoot in its environment.  */
  const char *root = getenv ("SystemRoot");
  SELF_CHECK (root != nullptr);
  if (root == nullptr)
    return;

  using namespace std::string_literals;
  SELF_CHECK (pdb_registry_value_path (PDB_REG_SZ, "a;%SystemRoot%\0"s)
	      == "a;%SystemRoot%");
  SELF_CHECK (pdb_registry_value_path (PDB_REG_EXPAND_SZ,
				       "a;%SystemRoot%\0\0"s)
	      == "a;" + std::string (root));
  SELF_CHECK (pdb_registry_value_path (PDB_REG_EXPAND_SZ, "\0"s).empty ());
  /* REG_DWORD.  */
  SELF_CHECK (pdb_registry_value_path (4, "a").empty ());
}

#endif /* _WIN32 */

} /* namespace selftests */

#endif /* GDB_SELF_TEST */

} /* namespace pdb */

INIT_GDB_FILE (pdb_path)
{
#if GDB_SELF_TEST
  selftests::register_test ("pdb-path-parts", pdb::selftests::test_path_parts);
  selftests::register_test ("pdb-rsds-info", pdb::selftests::test_rsds_info);
  selftests::register_test ("pdb-find-pdb-file",
			    pdb::selftests::test_find_pdb_file);
  selftests::register_test ("pdb-find-pdb-file-search",
			    pdb::selftests::test_find_pdb_file_search);
  selftests::register_test ("pdb-convert-path",
			    pdb::selftests::test_convert_path);
  selftests::register_test ("pdb-search-path",
			    pdb::selftests::test_search_path);
#ifdef _WIN32
  selftests::register_test ("pdb-registry-value-path",
			    pdb::selftests::test_registry_value_path);
#endif
#endif
}
