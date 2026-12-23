	.balign	0x1000
	.weak	weak_sym
	.globl	_start
_start:
	.skip	0xffc
	adrp	x0, weak_sym
	str	x2, [x2]
	mov	x2, #0
	ldr	x1, [x0, #0x40]
	nop
