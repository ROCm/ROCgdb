/* File-I/O functions for GDB, the GNU debugger.

   Copyright (C) 2003-2026 Free Software Foundation, Inc.
   Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.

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

#ifndef GDBSUPPORT_FILEIO_H
#define GDBSUPPORT_FILEIO_H

#include <sys/stat.h>
#include "enum-flags.h"

/* The following flags are defined to be independent of the host
   as well as the target side implementation of these constants.
   All constants are defined with a leading FILEIO_ in the name
   to allow the usage of these constants together with the
   corresponding implementation dependent constants in one module. */

/* open(2) flags */
enum fileio_open_flag : unsigned
{
  FILEIO_O_RDONLY = 0x0,
  FILEIO_O_WRONLY = 0x1,
  FILEIO_O_RDWR = 0x2,
  FILEIO_O_APPEND = 0x8,
  FILEIO_O_CREAT = 0x200,
  FILEIO_O_TRUNC = 0x400,
  FILEIO_O_EXCL = 0x800,
  FILEIO_O_SUPPORTED = (FILEIO_O_RDONLY | FILEIO_O_WRONLY
			| FILEIO_O_RDWR | FILEIO_O_APPEND
			| FILEIO_O_CREAT | FILEIO_O_TRUNC
			| FILEIO_O_EXCL),
};
DEF_ENUM_FLAGS_TYPE (enum fileio_open_flag, fileio_open_flags);

/* mode_t bits */
enum fileio_mode_flag : unsigned
{
  FILEIO_S_IFREG = 0100000,
  FILEIO_S_IFDIR = 040000,
  FILEIO_S_IFCHR = 020000,
  FILEIO_S_IRUSR = 0400,
  FILEIO_S_IWUSR = 0200,
  FILEIO_S_IXUSR = 0100,
  FILEIO_S_IRWXU = 0700,
  FILEIO_S_IRGRP = 040,
  FILEIO_S_IWGRP = 020,
  FILEIO_S_IXGRP = 010,
  FILEIO_S_IRWXG = 070,
  FILEIO_S_IROTH = 04,
  FILEIO_S_IWOTH = 02,
  FILEIO_S_IXOTH = 01,
  FILEIO_S_IRWXO = 07,
  FILEIO_S_SUPPORTED = (FILEIO_S_IFREG | FILEIO_S_IFDIR
			| FILEIO_S_IRWXU | FILEIO_S_IRWXG
			| FILEIO_S_IRWXO),
};
DEF_ENUM_FLAGS_TYPE (enum fileio_mode_flag, fileio_mode_flags);

/* lseek(2) flags */
enum
{
  FILEIO_SEEK_SET = 0,
  FILEIO_SEEK_CUR = 1,
  FILEIO_SEEK_END = 2,
};

/* errno values */
enum fileio_error
{
  FILEIO_SUCCESS      =    0,
  FILEIO_EPERM        =    1,
  FILEIO_ENOENT       =    2,
  FILEIO_EINTR        =    4,
  FILEIO_EIO          =    5,
  FILEIO_EBADF        =    9,
  FILEIO_EACCES       =   13,
  FILEIO_EFAULT       =   14,
  FILEIO_EBUSY        =   16,
  FILEIO_EEXIST       =   17,
  FILEIO_ENODEV       =   19,
  FILEIO_ENOTDIR      =   20,
  FILEIO_EISDIR       =   21,
  FILEIO_EINVAL       =   22,
  FILEIO_ENFILE       =   23,
  FILEIO_EMFILE       =   24,
  FILEIO_EFBIG        =   27,
  FILEIO_ENOSPC       =   28,
  FILEIO_ESPIPE       =   29,
  FILEIO_EROFS        =   30,
  FILEIO_ENOSYS       =   88,
  FILEIO_ENAMETOOLONG =   91,
  FILEIO_EUNKNOWN     = 9999,
};

#define FIO_INT_LEN   4
#define FIO_UINT_LEN  4
#define FIO_MODE_LEN  4
#define FIO_TIME_LEN  4
#define FIO_LONG_LEN  8
#define FIO_ULONG_LEN 8

using fio_int_t = char[FIO_INT_LEN];
using fio_uint_t = char[FIO_UINT_LEN];
using fio_mode_t = char[FIO_MODE_LEN];
using fio_time_t = char[FIO_TIME_LEN];
using fio_long_t = char[FIO_LONG_LEN];
using fio_ulong_t = char[FIO_ULONG_LEN];

/* Struct stat as used in the protocol.  This is the format used by the
   F-packet file-i/o stat and fstat calls, and by the vFile stat packets
   when the stat64 feature has not been negotiated.  Several fields are
   too narrow to hold the corresponding struct stat member on a 64-bit
   host; see struct fio_stat_wide.  */

struct fio_stat
{
  fio_uint_t  fst_dev;
  fio_uint_t  fst_ino;
  fio_mode_t  fst_mode;
  fio_uint_t  fst_nlink;
  fio_uint_t  fst_uid;
  fio_uint_t  fst_gid;
  fio_uint_t  fst_rdev;
  fio_ulong_t fst_size;
  fio_ulong_t fst_blksize;
  fio_ulong_t fst_blocks;
  fio_time_t  fst_atime;
  fio_time_t  fst_mtime;
  fio_time_t  fst_ctime;
};

/* Struct stat as used in the wide form of the protocol.  The fields
   which cannot hold the corresponding struct stat member on a 64-bit
   host are widened to 8 bytes.  This layout is used by the vFile stat
   packets when the stat64 feature has been negotiated with the peer,
   and by the F-packet file-i/o stat64 and fstat64 calls.  */

struct fio_stat_wide
{
  fio_ulong_t fst_dev;
  fio_ulong_t fst_ino;
  fio_mode_t  fst_mode;
  fio_ulong_t fst_nlink;
  fio_uint_t  fst_uid;
  fio_uint_t  fst_gid;
  fio_ulong_t fst_rdev;
  fio_ulong_t fst_size;
  fio_ulong_t fst_blksize;
  fio_ulong_t fst_blocks;
  fio_ulong_t fst_atime;
  fio_ulong_t fst_mtime;
  fio_ulong_t fst_ctime;
};

struct fio_timeval
{
  fio_time_t  ftv_sec;
  fio_long_t  ftv_usec;
};

/* Convert a host-format errno value to a File-I/O error number.  */

extern fileio_error host_to_fileio_error (int error);

/* Convert a File-I/O error number to a host-format errno value.  */

extern int fileio_error_to_host (fileio_error errnum);

/* Convert File-I/O open flags FFLAGS to host format, storing
   the result in *OPEN_FLAGS_P.  Return 0 on success, -1 on error.  */

extern int fileio_to_host_openflags (fileio_open_flags fflags,
				     int *open_flags_p);

/* Convert File-I/O mode FMODE to host format, storing
   the result in *MODE_P.  Return 0 on success, -1 on error.  */

extern int fileio_to_host_mode (fileio_mode_flags fmode, mode_t *mode_p);

/* Return the system error number corresponding to ERRNUM.  */

extern int fileio_errno_to_host (int errnum);

/* Pack a host-format integer into a byte buffer in big-endian
   format.  BYTES specifies the size of the integer to pack in
   bytes.  */

static inline void
host_to_bigendian (LONGEST num, char *buf, int bytes)
{
  int i;

  for (i = 0; i < bytes; ++i)
    buf[i] = (num >> (8 * (bytes - i - 1))) & 0xff;
}

/* Pack a host-format integer into an fio_uint_t, warning if the value
   does not fit.  */

static inline void
host_to_fileio_uint (ULONGEST num, fio_uint_t fnum)
{
  if (num > 0xffffffff)
    warning (_("file-i/o: value %s does not fit in 32 bits and will be "
	       "truncated"), pulongest (num));
  host_to_bigendian ((LONGEST) num, (char *) fnum, 4);
}

/* Pack a host-format time_t into an fio_time_t, warning if the value
   does not fit.  */

static inline void
host_to_fileio_time (time_t num, fio_time_t fnum)
{
  if ((ULONGEST) num > 0xffffffff)
    warning (_("file-i/o: time value %s does not fit in 32 bits and "
	       "will be truncated"), plongest (num));
  host_to_bigendian ((LONGEST) num, (char *) fnum, 4);
}

/* Pack a host-format struct stat into a struct fio_stat.  */

extern void host_to_fileio_stat (struct stat *st, struct fio_stat *fst);

/* Pack a host-format struct stat into a struct fio_stat_wide.  */

extern void host_to_fileio_stat_wide (struct stat *st,
				      struct fio_stat_wide *fst);

#endif /* GDBSUPPORT_FILEIO_H */
