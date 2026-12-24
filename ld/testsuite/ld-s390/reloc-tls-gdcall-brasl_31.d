#name: s390 TLS_GDCALL brasl outside the section is rejected (31-bit)
#source: reloc-tls-gdcall-brasl_31.s
#as: -m31
#ld: -melf_s390
#error: .*bad reloc offset \(0 \+ 0x6 > 0x4\) for R_390_TLS_GDCALL in section `\.text'
