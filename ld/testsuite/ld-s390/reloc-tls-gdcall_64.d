#name: s390 TLS_GDCALL instruction outside the section is rejected
#source: reloc-tls-gdcall_64.s
#as: -m64
#ld: -melf64_s390
#error: .*bad reloc offset \(0 \+ 0x6 > 0x4\) for R_390_TLS_GDCALL in section `\.text'
