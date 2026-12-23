# A ULEB128 relocation in a kept FDE must be read from the original input
# section buffer after --gc-sections compacts .eh_frame, and its result must
# remain in the compacted output.
.section .text.keep,"ax",@progbits
.globl keep
.type keep,@function
keep:
  nop

.section .text.dead,"ax",@progbits
.globl dead
.type dead,@function
dead:
  nop

.section .eh_frame,"a",@progbits
.Lcie:
.long 0x14
.long 0
.byte 1
.asciz "zR"
.uleb128 1
.uleb128 0x78
.uleb128 1
.uleb128 1
.byte 0x1b
.byte 0x0d, 0x03
.byte 0x0c, 0x16
.byte 0, 0, 0
.Lfde_dead:
.long 0x10
.long .Lfde_dead + 4 - .Lcie
.long 0
.reloc . - 4, R_LARCH_32_PCREL, dead
.long 4
.byte 0, 0, 0, 0
.Lfde_keep:
.long 0x10
.long .Lfde_keep + 4 - .Lcie
.long 0
.reloc . - 4, R_LARCH_32_PCREL, keep
.long 4
.byte 0
.Lcfa_offset:
# DW_CFA_def_cfa_offset with a two-byte ULEB128 operand initially encoding 0.
.byte 0x0e, 0x80, 0x00
.set uleb_value, 0x78
.reloc .Lcfa_offset + 1, R_LARCH_ADD_ULEB128, uleb_value
