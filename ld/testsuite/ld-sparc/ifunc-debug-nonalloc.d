#name: local IFUNC symbol referenced only from a debugging section
#as: -64 -Av9
#target: [check_shared_lib_support]
#ld: -Ttext=0x10000 -melf64_sparc
#objdump: -s -j .debug_info
#...
Contents of section .debug_info:
 0000 00000000 00010000 +.*
#pass
