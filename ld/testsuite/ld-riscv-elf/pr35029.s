	.section .text.a, "ax", @progbits
	.globl _start
_start:
	call	near
	.section .text.b, "ax", @progbits
	call	far
	ret
near:
	ret

	.section .text.far, "ax", @progbits
far:
	ret
