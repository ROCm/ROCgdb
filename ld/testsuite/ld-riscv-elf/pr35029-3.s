	.section .text.far, "ax", @progbits
far:
	ret

	.text
	.globl _start
_start:
	call	far - 8
	ret
