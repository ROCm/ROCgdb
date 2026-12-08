#as: -march=rv64i --defsym mode=2
#source: attribute-atomic-abi.s
#readelf: -A

#...
  Tag_RISCV_atomic_abi: A6S
#pass
