#name: reloc offset uleb128 final link
#source: reloc-offset-leb.s
#ld: -e 0
#error: .*bad reloc offset \(0x7 \+ 0x2 > 0x8\) for R_LARCH_ADD_ULEB128 in section `\.data\.cross'
#error: .*can't relax section: bad value
