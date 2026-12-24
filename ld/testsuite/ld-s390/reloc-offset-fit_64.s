	.text
	.globl	_start
_start:
	br	%r14
	.data
	/* An 8-byte R_390_64 field that ends exactly at the end of this
	   8-byte section is valid and must link.  */
	.quad	_start
