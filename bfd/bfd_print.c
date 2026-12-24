/* BFD fprintf wrapper
   Copyright (C) 2026 Free Software Foundation, Inc.

   This file is part of BFD, the Binary File Descriptor library.

   This program is free software; you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation; either version 3 of the License, or
   (at your option) any later version.

   This program is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with this program; if not, write to the Free Software
   Foundation, Inc., 51 Franklin Street - Fifth Floor, Boston,
   MA 02110-1301, USA.  */

#include "sysdep.h"
#include "bfd.h"
#include "safe-ctype.h"
#include "elf-bfd.h"
#include "coff-bfd.h"

/* Maximum number of bfd_print args.  */
#define MAX_ARGS 9

/* Support for positional parameters.  */

static inline unsigned int
positional_arg (unsigned int arg_no, const char **ptr)
{
  const char *p = *ptr;
  if (*p != '0' && ISDIGIT (*p)
      && (p[1] == '$' || (MAX_ARGS > 9 && ISDIGIT (p[1]) && p[2] == '$')))
    {
      arg_no = *p - '1';
      p += 2;
      if (MAX_ARGS > 9 && p[-1] != '$')
	{
	  arg_no = arg_no * 10 + p[-1] - '1';
	  p++;
	}
      *ptr = p;
    }
  return arg_no;
}

union _bfd_doprnt_args
{
  int i;
  long l;
  long long ll;
  size_t z;
  ptrdiff_t t;
  double d;
  long double ld;
  void *p;
  enum
  {
    Bad,
    Int,
    Long,
    LongLong,
    SizeT,
    PtrDiffT,
    Double,
    LongDouble,
    Ptr
  } type;
};

enum length_mod {
  wInt,
  wLong,
  wLongLong,
  wI64,
  wSizeT,
  wPtrDiffT
};

/* _bfd_doprnt is taken from libiberty _doprnt.c, tidied a little and
   extended to handle '%pA', '%pB' and positional parameters.  */

static int
_bfd_doprnt (bfd_print_callback print, void *stream, const char *format,
	     union _bfd_doprnt_args *args)
{
  const char *ptr = format;
  char specifier[128];
  int total_printed = 0;
  unsigned int arg_count = 0;

  while (*ptr != '\0')
    {
      int result = -1;

      if (*ptr != '%')
	{
	  /* While we have regular characters, print them.  */
	  const char *end = strchr (ptr, '%');
	  if (end != NULL)
	    result = print (stream, "%.*s", (int) (end - ptr), ptr);
	  else
	    result = print (stream, "%s", ptr);
	  ptr += result;
	}
      else if (ptr[1] == '%')
	{
	  print (stream, "%%");
	  result = 1;
	  ptr += 2;
	}
      else
	{
	  /* We have a format specifier!  */
	  char *sptr = specifier;
	  enum length_mod width = wInt;
	  unsigned int arg_no;

	  /* Copy the % and move forward.  */
	  *sptr++ = *ptr++;

	  /* Check for a positional parameter.  */
	  arg_no = positional_arg (-1u, &ptr);

	  /* There is a clash between Microsoft's non-standard I64
	     and I32 integer length modifiers and glibc's
	     non-standard I flag.  */
	  const char *printf_flag_chars
	    = sizeof PRId64 == sizeof "I64d" ? "-+ #0'" : "-+ #0'I";

	  /* Move past flags.  */
	  while (strchr (printf_flag_chars, *ptr))
	    *sptr++ = *ptr++;

	  if (*ptr == '*')
	    {
	      int value;
	      unsigned int arg_index;

	      ptr++;
	      arg_index = positional_arg (arg_count, &ptr);
	      value = abs (args[arg_index].i);
	      arg_count++;
	      sptr += sprintf (sptr, "%d", value);
	    }
	  else
	    /* Handle explicit numeric value.  */
	    while (ISDIGIT (*ptr))
	      *sptr++ = *ptr++;

	  /* Precision.  */
	  if (*ptr == '.')
	    {
	      /* Copy and go past the period.  */
	      *sptr++ = *ptr++;
	      if (*ptr == '*')
		{
		  int value;
		  unsigned int arg_index;

		  ptr++;
		  arg_index = positional_arg (arg_count, &ptr);
		  value = abs (args[arg_index].i);
		  arg_count++;
		  sptr += sprintf (sptr, "%d", value);
		}
	      else
		/* Handle explicit numeric value.  */
		while (ISDIGIT (*ptr))
		  *sptr++ = *ptr++;
	    }

	  /* Length modifier, and type specifier.  */
	  while (1)
	    {
	      switch (*sptr++ = *ptr++)
		{
		case 'h':
		  continue;
		case 'l':
		  width++;
		  continue;
		case 'L':
		  width = wLongLong;
		  continue;
		case 'z':
		  width = wSizeT;
		  continue;
		case 't':
		  width = wPtrDiffT;
		  continue;
		case 'I':
		  if (sizeof PRId64 == sizeof "I64d")
		    {
		      if (ptr[0] == '6' && ptr[1] == '4')
			{
			  width = wI64;
			  *sptr++ = *ptr++;
			  *sptr++ = *ptr++;
			  continue;
			}
		      else if (ptr[0] == '3' && ptr[1] == '2')
			{
			  *sptr++ = *ptr++;
			  *sptr++ = *ptr++;
			  continue;
			}
		    }
		  /* Fall through.  */
		default:
		  break;
		}
	      break;
	    }

	  *sptr = '\0';
	  if ((int) arg_no < 0)
	    arg_no = arg_count;

	  switch (ptr[-1])
	    {
	    case 'd':
	    case 'i':
	    case 'o':
	    case 'u':
	    case 'x':
	    case 'X':
	    case 'c':
	      {
		/* Short and char values are promoted to int, so just
		   copy it as an int and trust the C library printf to
		   cast it to the right width.  */
		switch (width)
		  {
		  case wInt:
		    result = print (stream, specifier, args[arg_no].i);
		    break;
		  case wLong:
		    result = print (stream, specifier, args[arg_no].l);
		    break;
		  case wLongLong:
		    if (sizeof PRId64 == sizeof "I64d")
		      {
			/* Convert any %ll to %I64.  */
			sptr[-3] = 'I';
			sptr[-2] = '6';
			sptr[-1] = '4';
			*sptr++ = ptr[-1];
			*sptr = '\0';
		      }
		    /* Fall through.  */
		  case wI64:
		    result = print (stream, specifier, args[arg_no].ll);
		    break;
		  case wSizeT:
#ifndef HAVE_C99_PRINTF
		    sptr[-2] = 'l';
#endif
		    result = print (stream, specifier, args[arg_no].z);
		    break;
		  case wPtrDiffT:
#ifndef HAVE_C99_PRINTF
		    sptr[-2] = 'l';
#endif
		    result = print (stream, specifier, args[arg_no].t);
		    break;
		  }
	      }
	      break;
	    case 'f':
	    case 'e':
	    case 'E':
	    case 'g':
	    case 'G':
	      if (width == wInt)
		result = print (stream, specifier, args[arg_no].d);
	      else
		result = print (stream, specifier, args[arg_no].ld);
	      break;
	    case 's':
	      result = print (stream, specifier, (char *) args[arg_no].p);
	      break;
	    case 'p':
	      if (*ptr == 'A')
		{
		  asection *sec;
		  bfd *abfd;
		  const char *group = NULL;
		  struct coff_comdat_info *ci;

		  ptr++;
		  sec = (asection *) args[arg_no].p;
		  if (sec == NULL)
		    /* Invoking %pA with a null section pointer is an
		       internal error.  */
		    abort ();
		  abfd = sec->owner;
		  if (abfd != NULL
		      && bfd_get_flavour (abfd) == bfd_target_elf_flavour
		      && elf_next_in_group (sec) != NULL
		      && (sec->flags & SEC_GROUP) == 0)
		    group = elf_group_name (sec);
		  else if (abfd != NULL
			   && bfd_get_flavour (abfd) == bfd_target_coff_flavour
			   && (ci = bfd_coff_get_comdat_section (sec->owner,
								 sec)) != NULL)
		    group = ci->name;
		  if (group != NULL)
		    result = print (stream, "%s[%s]", sec->name, group);
		  else
		    result = print (stream, "%s", sec->name);
		}
	      else if (*ptr == 'B')
		{
		  bfd *abfd;

		  ptr++;
		  abfd = (bfd *) args[arg_no].p;
		  if (abfd == NULL)
		    /* Invoking %pB with a null bfd pointer is an
		       internal error.  */
		    abort ();
		  else if (abfd->my_archive
			   && !bfd_is_thin_archive (abfd->my_archive))
		    result = print (stream, "%s(%s)",
				    bfd_get_filename (abfd->my_archive),
				    bfd_get_filename (abfd));
		  else
		    result = print (stream, "%s", bfd_get_filename (abfd));
		}
	      else
		result = print (stream, specifier, args[arg_no].p);
	      break;
	    default:
	      abort();
	    }
	  arg_count++;
	}
      if (result == -1)
	return -1;
      total_printed += result;
    }

  return total_printed;
}

/* First pass over FORMAT to gather ARGS.  Returns number of args.  */

static unsigned int
_bfd_doprnt_scan (const char *format, va_list ap, union _bfd_doprnt_args *args)
{
  const char *ptr = format;
  unsigned int arg_count = 0;

  for (unsigned int i = 0; i < MAX_ARGS; i++)
    args[i].type = Bad;

  while (*ptr != '\0')
    {
      if (*ptr != '%')
	{
	  ptr = strchr (ptr, '%');
	  if (ptr == NULL)
	    break;
	}
      else if (ptr[1] == '%')
	ptr += 2;
      else
	{
	  enum length_mod width = wInt;
	  unsigned int arg_no;
	  int arg_type;

	  ptr++;

	  /* Check for a positional parameter.  */
	  arg_no = positional_arg (-1u, &ptr);

	  /* There is a clash between Microsoft's non-standard I64
	     and I32 integer length modifiers and glibc's
	     non-standard I flag.  */
	  const char *printf_flag_chars
	    = sizeof PRId64 == sizeof "I64d" ? "-+ #0'" : "-+ #0'I";

	  /* Move past flags.  */
	  while (strchr (printf_flag_chars, *ptr))
	    ptr++;

	  if (*ptr == '*')
	    {
	      unsigned int arg_index;

	      ptr++;
	      arg_index = positional_arg (arg_count, &ptr);
	      if (arg_index >= MAX_ARGS)
		abort ();
	      args[arg_index].type = Int;
	      arg_count++;
	    }
	  else
	    /* Handle explicit numeric value.  */
	    while (ISDIGIT (*ptr))
	      ptr++;

	  /* Precision.  */
	  if (*ptr == '.')
	    {
	      ptr++;
	      if (*ptr == '*')
		{
		  unsigned int arg_index;

		  ptr++;
		  arg_index = positional_arg (arg_count, &ptr);
		  if (arg_index >= MAX_ARGS)
		    abort ();
		  args[arg_index].type = Int;
		  arg_count++;
		}
	      else
		/* Handle explicit numeric value.  */
		while (ISDIGIT (*ptr))
		  ptr++;
	    }

	  while (1)
	    {
	      switch (*ptr++)
		{
		case 'h':
		  continue;
		case 'l':
		  width++;
		  continue;
		case 'L':
		  width = wLongLong;
		  continue;
		case 'z':
		  width = wSizeT;
		  continue;
		case 't':
		  width = wPtrDiffT;
		  continue;
		case 'I':
		  if (sizeof PRId64 == sizeof "I64d")
		    {
		      if (ptr[0] == '6' && ptr[1] == '4')
			{
			  width = wI64;
			  ptr += 2;
			  continue;
			}
		      else if (ptr[0] == '3' && ptr[1] == '2')
			{
			  ptr += 2;
			  continue;
			}
		    }
		  /* Fall through.  */
		default:
		  break;
		}
	      break;
	    }

	  if ((int) arg_no < 0)
	    arg_no = arg_count;

	  arg_type = Bad;
	  switch (ptr[-1])
	    {
	    case 'd':
	    case 'i':
	    case 'o':
	    case 'u':
	    case 'x':
	    case 'X':
	    case 'c':
	      {
		switch (width)
		  {
		  case wInt:
		    arg_type = Int;
		    break;
		  case wLong:
		    arg_type = Long;
		    break;
		  case wLongLong:
		  case wI64:
		    arg_type = LongLong;
		    break;
		  case wSizeT:
		    arg_type = SizeT;
		    break;
		  case wPtrDiffT:
		    arg_type = PtrDiffT;
		    break;
		  }
	      }
	      break;
	    case 'f':
	    case 'e':
	    case 'E':
	    case 'g':
	    case 'G':
	      {
		if (width == wInt)
		  arg_type = Double;
		else
		  arg_type = LongDouble;
	      }
	      break;
	    case 's':
	      arg_type = Ptr;
	      break;
	    case 'p':
	      if (*ptr == 'A' || *ptr == 'B')
		ptr++;
	      arg_type = Ptr;
	      break;
	    default:
	      abort();
	    }

	  if (arg_no >= MAX_ARGS)
	    abort ();
	  args[arg_no].type = arg_type;
	  arg_count++;
	}
    }

  for (unsigned int i = 0; i < arg_count; i++)
    {
      switch (args[i].type)
	{
	case Int:
	  args[i].i = va_arg (ap, int);
	  break;
	case Long:
	  args[i].l = va_arg (ap, long);
	  break;
	case LongLong:
	  args[i].ll = va_arg (ap, long long);
	  break;
	case SizeT:
	  args[i].z = va_arg (ap, size_t);
	  break;
	case PtrDiffT:
	  args[i].t = va_arg (ap, ptrdiff_t);
	  break;
	case Double:
	  args[i].d = va_arg (ap, double);
	  break;
	case LongDouble:
	  args[i].ld = va_arg (ap, long double);
	  break;
	case Ptr:
	  args[i].p = va_arg (ap, void *);
	  break;
	default:
	  abort ();
	}
    }

  return arg_count;
}

/*
FUNCTION
	bfd_print

SYNOPSIS
	int bfd_print (bfd_print_callback print_func, void *stream,
		       const char *fmt, va_list ap) ATTRIBUTE_PRINTF(3, 0);

DESCRIPTION
	Handles special formats for printing bfd file names and bfd
	section names via %pB and %pA, and substitutes other parts of
	the format string that are used by bfd but not recognized by
	the system printf.  Also handles positional parameters %m$
	currently limited to m being a single decimal digit.
*/

int
bfd_print (bfd_print_callback print_func, void *stream,
	   const char *fmt, va_list ap)
{
  union _bfd_doprnt_args args[MAX_ARGS];

  _bfd_doprnt_scan (fmt, ap, args);
  return _bfd_doprnt (print_func, stream, fmt, args);
}

/*
FUNCTION
	bfd_fprintf

SYNOPSIS
	int bfd_fprintf (void *stream, const char *fmt, ...) ATTRIBUTE_PRINTF_2;

DESCRIPTION
	A wrapper for fprintf using bfd_print.
*/

int
bfd_fprintf (void *stream, const char *fmt, ...)
{
  va_list args;
  int nc;

  va_start (args, fmt);
  nc = bfd_print ((bfd_print_callback) fprintf, stream, fmt, args);
  va_end (args);
  return nc;
}

/*
FUNCTION
	bfd_printf

SYNOPSIS
	int bfd_printf (const char *fmt, ...) ATTRIBUTE_PRINTF_1;

DESCRIPTION
	A wrapper for printf using bfd_print.
*/

int
bfd_printf (const char *fmt, ...)
{
  va_list args;
  int nc;

  va_start (args, fmt);
  nc = bfd_print ((bfd_print_callback) fprintf, stdout, fmt, args);
  va_end (args);
  return nc;
}

struct buf_stream
{
  char *ptr;
  size_t left;
};

static int
snprintf_handler (void *stream, const char *fmt, ...)
{
  struct buf_stream *s = stream;
  va_list ap;

  va_start (ap, fmt);
  int nc = vsnprintf (s->ptr, s->left, fmt, ap);
  va_end (ap);
  if (nc > 0)
    {
      unsigned int inc = nc;
      if (inc > s->left)
	inc = s->left;
      s->ptr += inc;
      s->left -= inc;
    }
  return nc;
}

/*
FUNCTION
	bfd_snprintf

SYNOPSIS
	int bfd_snprintf (char *buf, size_t size, const char *fmt, ...)
	   ATTRIBUTE_PRINTF_3;

DESCRIPTION
	A wrapper for snprintf using bfd_print.
*/

int
bfd_snprintf (char *buf, size_t size, const char *fmt, ...)
{
  va_list args;
  int nc;
  struct buf_stream s = {buf, size};

  va_start (args, fmt);
  nc = bfd_print (snprintf_handler, &s, fmt, args);
  va_end (args);
  return nc;
}

/*
FUNCTION
	bfd_vsnprintf

SYNOPSIS
	int bfd_vsnprintf (char *buf, size_t size, const char *fmt, va_list ap)
	   ATTRIBUTE_PRINTF(3, 0);

DESCRIPTION
	A wrapper for vsnprintf using bfd_print.
*/

int
bfd_vsnprintf (char *buf, size_t size, const char *fmt, va_list ap)
{
  struct buf_stream s = {buf, size};

  return bfd_print (snprintf_handler, &s, fmt, ap);
}
