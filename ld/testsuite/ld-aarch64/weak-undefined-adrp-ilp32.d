#source: weak-undefined-adrp.s
#as: -mabi=ilp32
#ld: -m [aarch64_choose_ilp32_emul] -Ttext 0xF0000000 -e _start
#objdump: -d

.*: +file format .*

Disassembly of section .text:

[0-9a-f]+ <_start>:
 *[0-9a-f]+:	d2800000 	mov	x0, #0x0.*
 *[0-9a-f]+:	d2800007 	mov	x7, #0x0.*
 *[0-9a-f]+:	b0000004 	adrp	x4, .*
 *[0-9a-f]+:	90000003 	adrp	x3, .*

[0-9a-f]+ <defined_sym>:
 *[0-9a-f]+:	d503201f 	nop
