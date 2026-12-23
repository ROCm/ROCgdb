#name: relax align symbol out of range with ld -r
#source: relax-align-range.s
#as: --defsym CASE=2
#ld: -r
#error: .*bad reloc offset \(0x5 \+ 0xc > 0x10\) for R_LARCH_ALIGN in section `\.text'
#error: .*final link failed: bad value
