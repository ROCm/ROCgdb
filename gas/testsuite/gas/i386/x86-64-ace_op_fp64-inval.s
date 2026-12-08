# Check 64bit ACE_OP_FP64 invalid instructions

	.text
_start:
	top1pd	%zmm3, %zmm1, %tmm6
