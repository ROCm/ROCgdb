.text
	.globl	foo2
foo2:
	lgrl	%r1,hidden_sym@GOTENT
	lg	%r1,hidden_sym@GOT(%r12)

.data
	.globl	hidden_sym
	.hidden	hidden_sym
hidden_sym:
	.quad	0x456
