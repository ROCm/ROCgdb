	.text
	.weak	weak_sym
	.global	_start
_start:
	adrp	x0, weak_sym
	adrp	x7, weak_sym
	adrp	x4, weak_sym + 0x1000
	adrp	x3, defined_sym
defined_sym:
	nop
