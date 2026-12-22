#name: local IFUNC symbol with a PLT slot referenced from a debugging section
#as: -m64
#ld: -Ttext=0x10000 -melf64_s390
#objdump: -s -j .debug_info
#...
Contents of section .debug_info:
 0000 00000000 00010000 +.*
#pass
