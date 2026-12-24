	.text
	.type	resolver, #function
resolver:
	retl
	 nop
	.globl	ifn
	.type	ifn, #gnu_indirect_function
	.set	ifn, resolver
	.globl	_start
_start:
	call	ifn
	 nop
	retl
	 nop
	.section .debug_info,"",@progbits
	.xword	ifn
