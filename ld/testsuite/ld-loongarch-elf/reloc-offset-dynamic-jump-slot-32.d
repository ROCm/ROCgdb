#name: dynamic reloc offset jump-slot la32
#source: reloc-offset-dynamic.s
#as: -mabi=ilp32d --defsym CASE=2
#ld: -r -melf32loongarch
#error: .*bad reloc offset \(0xd \+ 0x4 > 0x10\) for R_LARCH_JUMP_SLOT in section `\.data'
