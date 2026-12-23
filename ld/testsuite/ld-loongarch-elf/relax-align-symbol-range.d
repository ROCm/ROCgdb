#name: relax align symbol out of range
#source: relax-align-range.s
#as: --defsym CASE=2
#ld: -e 0
#error: .*bad reloc offset \(0x5 \+ 0xc > 0x10\) for R_LARCH_ALIGN in section `\.text'
#error: .*can't relax section: bad value
