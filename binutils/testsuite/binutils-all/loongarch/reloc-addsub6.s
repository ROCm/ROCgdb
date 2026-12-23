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

.Lfde:
.long 0x14
.long .Lfde + 4 - .Lcie
.long 0
.long 8
.byte 0
.Ladvance_add:
.byte 0x44
.byte 0xd6
.Ladvance_sub:
.byte 0x48
.byte 0, 0, 0, 0

.set foo, 0x40
.reloc .Ladvance_add, R_LARCH_ADD6, foo
.reloc .Ladvance_sub, R_LARCH_SUB6, foo
