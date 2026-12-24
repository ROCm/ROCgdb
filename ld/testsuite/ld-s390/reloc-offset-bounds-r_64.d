#name: s390 relocation field outside the section is rejected by ld -r
#source: reloc-offset-bounds.s
#as: -m64
#ld: -r -melf64_s390
#error: .*bad reloc offset \(0x2 \+ 0x4 > 0x4\) for R_390_32 in section `\.data'
