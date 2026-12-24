#name: local IFUNC symbol with a PLT slot referenced from a debugging section (31-bit)
#as: -m31
#ld: -Ttext=0x10000 -melf_s390
#objdump: -s -j .debug_info
#...
Contents of section .debug_info:
 0000 00010000 +.*
#pass
