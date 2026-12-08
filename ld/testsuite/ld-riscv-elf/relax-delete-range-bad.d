#source: relax-delete-range.s
#as: -march=rv32i -mlittle-endian --defsym OFF=22
#ld: -melf32lriscv --relax -Ttext=0x10000
#error: .*relax: cannot delete 4 bytes at 0x18 \(limit 0x18\) in section `\.text' of size 0x18
