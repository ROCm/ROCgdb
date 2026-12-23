#name: reloc offset final link
#source: reloc-offset.s
#ld: -e 0
#error: .*bad reloc offset \(0x5 \+ 0x4 > 0x8\).*R_LARCH_TLS_LE_ADD_R.*\.data
