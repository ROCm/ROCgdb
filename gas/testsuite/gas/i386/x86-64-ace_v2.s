# Check 64bit ACEv2 instructions

	.text
_start:
	top4mxbsups	$123, %zmm28, %zmm29, %tmm6
	top4mxbusps	$123, %zmm28, %zmm29, %tmm3
	top4mxbuups	$123, %zmm28, %zmm29, %tmm6
	top8fmxbf4ps	$123, %zmm28, %zmm29, %tmm3
	top8fmxnssps	$123, %zmm28, %zmm29, %tmm6
	top8fmxnsups	$123, %zmm28, %zmm29, %tmm3
	top8fmxnusps	$123, %zmm28, %zmm29, %tmm6
	top8fmxnuups	$123, %zmm28, %zmm29, %tmm3

_intel:
	.intel_syntax noprefix
	top4mxbsups	tmm6, zmm29, zmm28, 123
	top4mxbusps	tmm3, zmm29, zmm28, 123
	top4mxbuups	tmm6, zmm29, zmm28, 123
	top8fmxbf4ps	tmm3, zmm29, zmm28, 123
	top8fmxnssps	tmm6, zmm29, zmm28, 123
	top8fmxnsups	tmm3, zmm29, zmm28, 123
	top8fmxnusps	tmm6, zmm29, zmm28, 123
	top8fmxnuups	tmm3, zmm29, zmm28, 123
