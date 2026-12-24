#name: local IFUNC symbol referenced from .data and a plain non-alloc section
#as: -64 -Av9
#target: [check_shared_lib_support]
#ld: -Ttext=0x10000 -shared -melf64_sparc
#objdump: -s -j .probe
#...
Contents of section .probe:
 0000 00000000 00010000 +.*
#pass
