#as: -march=rv32i --defsym mode=1
#source: attribute-atomic-abi.s
#readelf: -A

#...
  Tag_RISCV_atomic_abi: A6C
#pass
