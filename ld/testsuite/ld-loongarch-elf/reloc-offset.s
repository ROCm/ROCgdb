.section .tdata,"awT",@progbits
.globl foo
foo:
.byte 0, 0, 0, 0

.section .data,"aw",@progbits
.byte 0, 0, 0, 0, 0, 0, 0, 0
# The 4-byte field at offset 0 is fully inside the section.
.reloc 0, R_LARCH_TLS_LE_ADD_R, foo
# The 4-byte field at offset 4 ends exactly at the section end.
.reloc 4, R_LARCH_TLS_LE_ADD_R, foo
# The 4-byte field at offset 5 crosses the section end.
.reloc 5, R_LARCH_TLS_LE_ADD_R, foo
