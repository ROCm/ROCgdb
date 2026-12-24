	.text
	.option arch, rv64if
	fadd.s fa0,fa1,fa2
	.option arch, rv64i_zfinx
	fadd.s a0,a1,a2
	.option arch, rv64if
	fadd.s fa0,fa1,fa2
$x:
	# The same fadd.s, this time under the default ISA.
	.insn 4, 0x00c5f553
