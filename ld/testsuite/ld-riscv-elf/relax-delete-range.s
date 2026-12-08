	.text
	.globl _start
_start:
	.rept 6
	nop
	.endr
	.reloc _start + OFF, R_RISCV_ALIGN, 6
