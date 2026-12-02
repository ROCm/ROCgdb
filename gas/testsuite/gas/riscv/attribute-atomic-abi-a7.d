#as: -march=rv64i --defsym mode=3
#source: attribute-atomic-abi.s
#readelf: -A

#...
  Tag_RISCV_atomic_abi: A7
#pass
