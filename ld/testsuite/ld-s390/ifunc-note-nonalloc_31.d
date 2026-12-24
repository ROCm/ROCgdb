#name: local IFUNC symbol referenced only from a non-alloc note section (31-bit)
#as: -m31
#ld: -Ttext=0x10000 -melf_s390
#objdump: -s -j .note.probe
#...
Contents of section .note.probe:
 0000 00010000 +.*
#pass
