#name: dynamic reloc offset relative la64
#source: reloc-offset-dynamic.s
#as: -mabi=lp64d --defsym CASE=4
#ld: -r -melf64loongarch
#error: .*bad reloc offset \(0x9 \+ 0x8 > 0x10\) for R_LARCH_RELATIVE in section `\.data'
