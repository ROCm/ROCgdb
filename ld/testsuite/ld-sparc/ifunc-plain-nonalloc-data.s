	.text
	.type	resolver, #function
resolver:
	retl
	 nop
	.type	ifn, #gnu_indirect_function
	.set	ifn, resolver
	.globl	_start
_start:
	retl
	 nop
	.data
	.xword	ifn
	.section .probe,"",@progbits
	.xword	ifn
