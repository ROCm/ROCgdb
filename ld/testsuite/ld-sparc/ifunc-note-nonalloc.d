#name: local IFUNC symbol referenced only from a non-alloc note section
#as: -64 -Av9
#target: [check_shared_lib_support]
#ld: -Ttext=0x10000 -melf64_sparc
#objdump: -s -j .note.probe
#...
Contents of section .note.probe:
 0000 00000000 00010000 +.*
#pass
