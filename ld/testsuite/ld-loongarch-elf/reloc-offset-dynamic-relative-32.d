#name: dynamic reloc offset relative la32
#source: reloc-offset-dynamic.s
#as: -mabi=ilp32d --defsym CASE=1
#ld: -r -melf32loongarch
#error: .*bad reloc offset \(0xd \+ 0x4 > 0x10\) for R_LARCH_RELATIVE in section `\.data'
