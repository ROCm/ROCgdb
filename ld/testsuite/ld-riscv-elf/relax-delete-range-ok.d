#source: relax-delete-range.s
#as: -march=rv32i -mlittle-endian --defsym OFF=8
#ld: -melf32lriscv --relax -Ttext=0x10000
#readelf: -SW

#...
 +\[ *[0-9]+\] \.text +PROGBITS +0+10000 [0-9a-f]+ 0+12 .*
#pass
