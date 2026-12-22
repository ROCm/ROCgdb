	.text
	.type	resolver, @function
resolver:
	br	%r14
	.type	ifn, @gnu_indirect_function
	.set	ifn, resolver
	.globl	_start
_start:
	br	%r14
	.data
	.long	ifn
	.section .debug_info,"",@progbits
	.long	ifn
