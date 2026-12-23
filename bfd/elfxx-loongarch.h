/* LoongArch-specific backend routines.
   Copyright (C) 2021-2026 Free Software Foundation, Inc.
   Contributed by Loongson Ltd.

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
   along with this program; see the file COPYING3.  If not,
   see <http://www.gnu.org/licenses/>.  */

#include "elf/common.h"
#include "elf/internal.h"

#define LARCH_ALIGNMENT(power) ((bfd_vma) 1 << (power))
#define LARCH_ALIGNMENT_ADDEND(addend) \
  LARCH_ALIGNMENT ((addend) & 0xff)

extern reloc_howto_type *
loongarch_elf_rtype_to_howto (bfd *abfd, unsigned int r_type) ATTRIBUTE_HIDDEN;

extern reloc_howto_type *
loongarch_reloc_type_lookup (bfd *abfd, bfd_reloc_code_real_type code)
  ATTRIBUTE_HIDDEN;

extern reloc_howto_type *
loongarch_reloc_name_lookup (bfd *abfd ATTRIBUTE_UNUSED, const char *r_name)
  ATTRIBUTE_HIDDEN;

extern bfd_reloc_code_real_type
bfd_elf_loongarch_larch_reloc_name_lookup (bfd *abfd, const char *l_r_name);

bool
bfd_elf_loongarch_adjust_reloc_bitsfield (bfd *, reloc_howto_type *, bfd_vma *);
void
bfd_elf32_loongarch_set_data_segment_info (struct bfd_link_info *, int *);
void
bfd_elf64_loongarch_set_data_segment_info (struct bfd_link_info *, int *);

bfd_byte *
loongarch_write_unsigned_leb128 (bfd_byte *, size_t, bfd_vma) ATTRIBUTE_HIDDEN;

extern bool elf64_loongarch_size_aligns
  (bfd *, bfd *, struct bfd_link_info *,
   struct bfd_section * (*) (const char *, struct bfd_section *),
   void (*) (void));

extern bool elf32_loongarch_size_aligns
  (bfd *, bfd *, struct bfd_link_info *,
   struct bfd_section * (*) (const char *, struct bfd_section *),
   void (*) (void));

/* TRUE if this is a PLT reference to a local IFUNC.  */
#define PLT_LOCAL_IFUNC_P(INFO, H) \
  ((H)->dynindx == -1 \
   || ((bfd_link_executable (INFO) \
	|| ELF_ST_VISIBILITY ((H)->other) != STV_DEFAULT) \
	&& (H)->def_regular \
	&& (H)->type == STT_GNU_IFUNC))
