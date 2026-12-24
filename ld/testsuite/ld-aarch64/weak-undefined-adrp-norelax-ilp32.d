#source: weak-undefined-adrp.s
#as: -mabi=ilp32
#ld: -m [aarch64_choose_ilp32_emul] -Ttext 0xF0000000 -e _start --no-relax
#objdump: -d

.*: +file format .*

Disassembly of section .text:

[0-9a-f]+ <_start>:
 *[0-9a-f]+:	90000000 	adrp	x0, .*
 *[0-9a-f]+:	90000007 	adrp	x7, .*
 *[0-9a-f]+:	b0000004 	adrp	x4, .*
 *[0-9a-f]+:	90000003 	adrp	x3, .*

[0-9a-f]+ <defined_sym>:
 *[0-9a-f]+:	d503201f 	nop
