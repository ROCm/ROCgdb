	.text
	.globl	_start
_start:
	br	%r14
	.data
	.long	0
	/* A 4-byte R_390_32 field at offset 2 of a 4-byte section runs two
	   octets past the end.  */
	.reloc	2, R_390_32, _start
