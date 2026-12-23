.section .text,"ax",@progbits
.L1:
  nop
  .space 128
.L2:
  nop

.section .data.valid,"aw",@progbits
.byte 0x80, 0, 0, 0, 0, 0, 0x80, 0x01
# The two-byte ULEB128 at offset 0 is fully inside the section.
.reloc 0, R_LARCH_ADD_ULEB128, .L2
.reloc 0, R_LARCH_SUB_ULEB128, .L1
# The two-byte ULEB128 at offset 6 ends exactly at the section end.
.reloc 6, R_LARCH_ADD_ULEB128, .L2
.reloc 6, R_LARCH_SUB_ULEB128, .L1

.section .data.cross,"aw",@progbits
.byte 0, 0, 0, 0, 0, 0, 0, 0x80
# The ULEB128 at offset 7 crosses the section end because its final
# byte still has the continuation bit set.
.reloc 7, R_LARCH_ADD_ULEB128, .L2
.reloc 7, R_LARCH_SUB_ULEB128, .L1
