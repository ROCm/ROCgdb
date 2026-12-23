# CASE selects the relocation type and ELF class used by each test.

.macro dynamic_test type, end_offset, bad_offset
.section .data,"aw",@progbits
.byte 0, 0, 0, 0, 0, 0, 0, 0
.byte 0, 0, 0, 0, 0, 0, 0, 0
# The field at offset 0 is fully inside the section.
.reloc 0, \type, foo
# The field at offset \end_offset ends exactly at the section end.
.reloc \end_offset, \type, foo
# The field at offset \bad_offset crosses the section end.
.reloc \bad_offset, \type, foo
.endm

.if CASE == 1
  dynamic_test R_LARCH_RELATIVE, 12, 13
.elseif CASE == 2
  dynamic_test R_LARCH_JUMP_SLOT, 12, 13
.elseif CASE == 3
  dynamic_test R_LARCH_IRELATIVE, 12, 13
.elseif CASE == 4
  dynamic_test R_LARCH_RELATIVE, 8, 9
.elseif CASE == 5
  dynamic_test R_LARCH_JUMP_SLOT, 8, 9
.elseif CASE == 6
  dynamic_test R_LARCH_IRELATIVE, 8, 9
.endif

.section .text,"ax",@progbits
.globl foo
foo:
  nop
