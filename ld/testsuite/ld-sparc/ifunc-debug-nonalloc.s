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
	.section .debug_info,"",@progbits
	.xword	ifn
