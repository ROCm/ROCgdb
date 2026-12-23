# CASE 1 tests the numeric form of the R_LARCH_ALIGN addend.
# CASE 2 tests the symbol form of the R_LARCH_ALIGN addend.

.section .text,"ax",@progbits
nop
nop
nop
nop

.if CASE == 1
# The 12-byte field at offset 0 is fully inside the section.
.reloc 0, R_LARCH_ALIGN, 12
# The 12-byte field at offset 4 ends exactly at the section end.
.reloc 4, R_LARCH_ALIGN, 12
# The 12-byte field at offset 5 crosses the section end.
.reloc 5, R_LARCH_ALIGN, 12
.elseif CASE == 2
# The symbol-form addend encodes a 12-byte field at offset 0, fully
# inside the section.
.reloc 0, R_LARCH_ALIGN, .text + 0x404
# The symbol-form addend encodes a 12-byte field at offset 4, ending
# exactly at the section end.
.reloc 4, R_LARCH_ALIGN, .text + 0x404
# The symbol-form addend encodes a 12-byte field at offset 5,
# crossing the section end.
.reloc 5, R_LARCH_ALIGN, .text + 0x404
.elseif CASE == 3
# The symbol-form addend has alignment exponent 0.
.reloc 0, R_LARCH_ALIGN, .text + 0
.elseif CASE == 4
# The symbol-form addend has an alignment exponent wider than bfd_vma.
.reloc 0, R_LARCH_ALIGN, .text + 64
.endif
