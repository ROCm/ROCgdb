	.text
	.type	resolver, @function
resolver:
	br	%r14
	.type	ifn, @gnu_indirect_function
	.set	ifn, resolver
	.globl	_start
_start:
	brasl	%r14, ifn@PLT
	br	%r14
	.data
	.quad	ifn
