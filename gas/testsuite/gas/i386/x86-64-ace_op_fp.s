# Check 64bit ACE_OP_FP16/32/64 instructions

	.text
_start:
	top2phps	%zmm28, %zmm29, %tmm6
	top1ps	%zmm28, %zmm29, %tmm6
	top1ps	{rn-sae}, %zmm28, %zmm29, %tmm3
	top1pd	%zmm28, %zmm26, %tmm6
	top1pd	{rn-sae}, %zmm28, %zmm26, %tmm3

_intel:
	.intel_syntax noprefix
	top2phps	tmm6, zmm29, zmm28
	top1ps	tmm6, zmm29, zmm28
	top1ps	tmm3, zmm29, zmm28{rn-sae}
	top1pd	tmm6, zmm26, zmm28
	top1pd	tmm3, zmm26, zmm28{rn-sae}
