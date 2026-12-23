#name: dynamic reloc offset irelative la64
#source: reloc-offset-dynamic.s
#as: -mabi=lp64d --defsym CASE=6
#ld: -r -melf64loongarch
#error: .*bad reloc offset \(0x9 \+ 0x8 > 0x10\) for R_LARCH_IRELATIVE in section `\.data'
