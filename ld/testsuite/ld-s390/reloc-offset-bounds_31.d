#name: s390 relocation field outside the section is rejected (31-bit)
#source: reloc-offset-bounds.s
#as: -m31
#ld: -melf_s390
#error: .*bad reloc offset \(0x2 \+ 0x4 > 0x4\) for R_390_32 in section `\.data'
