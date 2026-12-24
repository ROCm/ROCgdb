	.text
	.globl	_start
_start:
	lui	a0, %hi(sym)
	addi	a0, a0, %lo(sym)

	# gas folds a local absolute symbol into the addend, so define a
	# global one here and make it local with objcopy.
	.globl	sym
	.set	sym, 0x123
