#name: dynamic reloc offset jump-slot la64
#source: reloc-offset-dynamic.s
#as: -mabi=lp64d --defsym CASE=5
#ld: -r -melf64loongarch
#error: .*bad reloc offset \(0x9 \+ 0x8 > 0x10\) for R_LARCH_JUMP_SLOT in section `\.data'
