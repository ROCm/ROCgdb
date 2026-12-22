#source: discard.s
#as: -m64
#ld: -shared -melf64_s390 -T discard.ld
#readelf: -rW

# FIXME: Superfluous GOT entries and dynamic relocations (R_390_NONE and
# R_390_GLOB_DAT) for references in discarded sections.  See discard-pie.

Relocation section '\.rela\.dyn' at offset 0x[0-9a-f]+ contains 6 entries:
    Offset             Info             Type               Symbol's Value  Symbol's Name \+ Addend
0000000000000000  0000000000000000 R_390_NONE                                0
0000000000000000  0000000000000000 R_390_NONE                                0
0000000000000000  0000000000000000 R_390_NONE                                0
0000000000000000  0000000000000000 R_390_NONE                                0
0000000000000000  0000000000000000 R_390_NONE                                0
0000000000020020  000000030000000a R_390_GLOB_DAT         000000000001000c sym_global \+ 0
