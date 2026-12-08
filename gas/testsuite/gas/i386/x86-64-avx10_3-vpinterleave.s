# Check 64bit AVX10_VPINTERLEAVE instructions

	.text
_start:
	.irp m, hb, hw, lb, lw
	vpinterleave\m	%xmm28, %xmm29, %xmm30
	vpinterleave\m	%ymm28, %ymm29, %ymm30
	vpinterleave\m	%zmm28, %zmm29, %zmm30
	vpinterleave\m	0x10000000(%rbp, %r14, 8), %xmm29, %xmm30{%k7}
	vpinterleave\m	(%r9), %xmm29, %xmm30
	vpinterleave\m	2032(%rcx), %xmm29, %xmm30
	vpinterleave\m	-2048(%rdx), %xmm29, %xmm30{%k7}{z}
	vpinterleave\m	0x10000000(%rbp, %r14, 8), %ymm29, %ymm30{%k7}
	vpinterleave\m	(%r9), %ymm29, %ymm30
	vpinterleave\m	4064(%rcx), %ymm29, %ymm30
	vpinterleave\m	-4096(%rdx), %ymm29, %ymm30{%k7}{z}
	vpinterleave\m	0x10000000(%rbp, %r14, 8), %zmm29, %zmm30{%k7}
	vpinterleave\m	(%r9), %zmm29, %zmm30
	vpinterleave\m	8128(%rcx), %zmm29, %zmm30
	vpinterleave\m	-8192(%rdx), %zmm29, %zmm30{%k7}{z}
	.endr

_intel:
	.intel_syntax noprefix
	.irp m, hb, hw, lb, lw
	vpinterleave\m	xmm30, xmm29, xmm28
	vpinterleave\m	ymm30, ymm29, ymm28
	vpinterleave\m	zmm30, zmm29, zmm28
	vpinterleave\m	xmm30{k7}, xmm29, [rbp+r14*8+0x10000000]
	vpinterleave\m	xmm30, xmm29, [r9]
	vpinterleave\m	xmm30, xmm29, XMMWORD PTR [rcx+2032]
	vpinterleave\m	xmm30{k7}{z}, xmm29, XMMWORD PTR [rdx-2048]
	vpinterleave\m	ymm30{k7}, ymm29, YMMWORD PTR [rbp+r14*8+0x10000000]
	vpinterleave\m	ymm30, ymm29, YMMWORD PTR [r9]
	vpinterleave\m	ymm30, ymm29, [rcx+4064]
	vpinterleave\m	ymm30{k7}{z}, ymm29, [rdx-4096]
	vpinterleave\m	zmm30{k7}, zmm29, [rbp+r14*8+0x10000000]
	vpinterleave\m	zmm30, zmm29, ZMMWORD PTR [r9]
	vpinterleave\m	zmm30, zmm29, [rcx+8128]
	vpinterleave\m	zmm30{k7}{z}, zmm29, ZMMWORD PTR [rdx-8192]
	.endr
