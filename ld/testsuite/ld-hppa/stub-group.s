	.LEVEL 2.0w
	.text
	.align 4
	.globl _start
	.type _start, @function
_start:
	b,l far_target,%rp
	nop
	bv,n %r0(%rp)
	.size _start, .-_start

	.section .text.far,"ax",%progbits
	.align 4
	.space 0x800000
	.globl far_target
	.type far_target, @function
far_target:
	bv,n %r0(%rp)
	.size far_target, .-far_target
