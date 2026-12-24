#as: -march=rv32i_xmipslsp
#objdump: -d

.*: +file format elf32-.*riscv


Disassembly of section .text:

0+ <.text>:
[ 	]+0:[ 	]+5956450b[ 	]+mips.lwp[ 	]+a0,a1,20\(a2\)
[ 	]+4:[ 	]+58a6528b[ 	]+mips.swp[ 	]+a0,a1,4\(a2\)
[ 	]+8:[ 	]+9081448b[ 	]+\.insn[ 	]+4, 0x9081448b
[ 	]+c:[ 	]+b15bd80b[ 	]+\.insn[ 	]+4, 0xb15bd80b
