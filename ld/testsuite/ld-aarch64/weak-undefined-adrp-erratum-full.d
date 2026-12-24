#source: weak-undefined-adrp-erratum.s
#ld: -Ttext=0x400000 --fix-cortex-a53-843419=full
#objdump: -dr
#...

Disassembly of section \.text:

0*400000 <_start>:
	...
  400ffc:	d2800000 	mov	x0, #0x0.*
  401000:	f9000042 	str	x2, \[x2\]
  401004:	d2800002 	mov	x2, #0x0.*
  401008:	f9402001 	ldr	x1, \[x0, #64\]
  40100c:	d503201f 	nop
#...
