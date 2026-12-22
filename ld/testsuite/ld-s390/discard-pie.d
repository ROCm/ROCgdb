#source: discard.s
#as: -m64
#ld: -pie -melf64_s390 -T discard.ld
#readelf: -rW

# FIXME: Superfluous GOT entries and dynamic relocations (R_390_NONE)
# for references in discarded sections.  The GOT entry of a symbol
# referenced only from a discarded section is accounted by check_relocs,
# but never initialized by relocate_section.
# The proper fix is to split check_relocs into a pre- and post-/DISCARD/
# phase as x86-64 does with check_relocs and scan_relocs.

Relocation section '\.rela\.dyn' at offset 0x[0-9a-f]+ contains 6 entries:
    Offset             Info             Type               Symbol's Value  Symbol's Name \+ Addend
0000000000000000  0000000000000000 R_390_NONE                                0
0000000000000000  0000000000000000 R_390_NONE                                0
0000000000000000  0000000000000000 R_390_NONE                                0
0000000000000000  0000000000000000 R_390_NONE                                0
0000000000000000  0000000000000000 R_390_NONE                                0
0000000000000000  0000000000000000 R_390_NONE                                0
