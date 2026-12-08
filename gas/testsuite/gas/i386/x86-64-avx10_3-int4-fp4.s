# Check 64bit AVX10-INT4-FP4 instructions

	.text
_start:
	.irp f, bf16, ph
	.irp m, bf4, sn, un
	vcvt2\f\()2\m\(\())s	%xmm28, %xmm29, %xmm30
	vcvt2\f\()2\m\(\())s	%ymm28, %ymm29, %xmm30
	vcvt2\f\()2\m\(\())s	%zmm28, %zmm29, %ymm30
	vcvt2\f\()2\m\(\())s	0x10000000(%rbp, %r14, 8), %xmm29, %xmm30
	vcvt2\f\()2\m\(\())s	(%r9){1to8}, %xmm29, %xmm30
	vcvt2\f\()2\m\(\())s	2032(%rcx), %xmm29, %xmm30
	vcvt2\f\()2\m\(\())s	-256(%rdx){1to8}, %xmm29, %xmm30
	vcvt2\f\()2\m\(\())s	0x10000000(%rbp, %r14, 8), %ymm29, %xmm30
	vcvt2\f\()2\m\(\())s	(%r9){1to16}, %ymm29, %xmm30
	vcvt2\f\()2\m\(\())s	4064(%rcx), %ymm29, %xmm30
	vcvt2\f\()2\m\(\())s	-256(%rdx){1to16}, %ymm29, %xmm30
	vcvt2\f\()2\m\(\())s	0x10000000(%rbp, %r14, 8), %zmm29, %ymm30
	vcvt2\f\()2\m\(\())s	(%r9){1to32}, %zmm29, %ymm30
	vcvt2\f\()2\m\(\())s	8128(%rcx), %zmm29, %ymm30
	vcvt2\f\()2\m\(\())s	-256(%rdx){1to32}, %zmm29, %ymm30
	vcvt\f\()2\m\(\())s	%xmm29, %xmm30
	vcvt\f\()2\m\(\())s	%ymm29, %xmm30
	vcvt\f\()2\m\(\())s	%zmm29, %xmm30
	vcvt\f\()2\m\(\())sx	0x10000000(%rbp, %r14, 8), %xmm30
	vcvt\f\()2\m\(\())s	(%r9){1to8}, %xmm30
	vcvt\f\()2\m\(\())sx	2032(%rcx), %xmm30
	vcvt\f\()2\m\(\())s	-256(%rdx){1to8}, %xmm30
	vcvt\f\()2\m\(\())s	(%r9){1to16}, %xmm30
	vcvt\f\()2\m\(\())sy	4064(%rcx), %xmm30
	vcvt\f\()2\m\(\())s	-256(%rdx){1to16}, %xmm30
	vcvt\f\()2\m\(\())s	(%r9){1to32}, %xmm30
	vcvt\f\()2\m\(\())sz	8128(%rcx), %xmm30
	vcvt\f\()2\m\(\())s	-256(%rdx){1to32}, %xmm30
	.endr

	vcvtbias\f\()2bf4s	%xmm28, %xmm29, %xmm30
	vcvtbias\f\()2bf4s	%ymm28, %ymm29, %xmm30
	vcvtbias\f\()2bf4s	%zmm28, %zmm29, %xmm30
	vcvtbias\f\()2bf4s	0x10000000(%rbp, %r14, 8), %xmm29, %xmm30
	vcvtbias\f\()2bf4s	(%r9){1to8}, %xmm29, %xmm30
	vcvtbias\f\()2bf4s	2032(%rcx), %xmm29, %xmm30
	vcvtbias\f\()2bf4s	-256(%rdx){1to8}, %xmm29, %xmm30
	vcvtbias\f\()2bf4s	0x10000000(%rbp, %r14, 8), %ymm29, %xmm30
	vcvtbias\f\()2bf4s	(%r9){1to16}, %ymm29, %xmm30
	vcvtbias\f\()2bf4s	4064(%rcx), %ymm29, %xmm30
	vcvtbias\f\()2bf4s	-256(%rdx){1to16}, %ymm29, %xmm30
	vcvtbias\f\()2bf4s	0x10000000(%rbp, %r14, 8), %zmm29, %xmm30
	vcvtbias\f\()2bf4s	(%r9){1to32}, %zmm29, %xmm30
	vcvtbias\f\()2bf4s	8128(%rcx), %zmm29, %xmm30
	vcvtbias\f\()2bf4s	-256(%rdx){1to32}, %zmm29, %xmm30
	.endr

_intel:
	.intel_syntax noprefix
	.irp f, bf16, ph
	.irp m, bf4, sn, un
	vcvt2\f\()2\m\(\())s	xmm30, xmm29, xmm28
	vcvt2\f\()2\m\(\())s	xmm30, ymm29, ymm28
	vcvt2\f\()2\m\(\())s	ymm30, zmm29, zmm28
	vcvt2\f\()2\m\(\())s	xmm30, xmm29, XMMWORD PTR [rbp+r14*8+0x10000000]
	vcvt2\f\()2\m\(\())s	xmm30, xmm29, [r9]{1to8}
	vcvt2\f\()2\m\(\())s	xmm30, xmm29, [rcx+2032]
	vcvt2\f\()2\m\(\())s	xmm30, xmm29, WORD PTR [rdx-256]{1to8}
	vcvt2\f\()2\m\(\())s	xmm30, ymm29, [rbp+r14*8+0x10000000]
	vcvt2\f\()2\m\(\())s	xmm30, ymm29, WORD PTR [r9]{1to16}
	vcvt2\f\()2\m\(\())s	xmm30, ymm29, YMMWORD PTR [rcx+4064]
	vcvt2\f\()2\m\(\())s	xmm30, ymm29, [rdx-256]{1to16}
	vcvt2\f\()2\m\(\())s	ymm30, zmm29, [rbp+r14*8+0x10000000]
	vcvt2\f\()2\m\(\())s	ymm30, zmm29, [r9]{1to32}
	vcvt2\f\()2\m\(\())s	ymm30, zmm29, ZMMWORD PTR [rcx+8128]
	vcvt2\f\()2\m\(\())s	ymm30, zmm29, WORD PTR [rdx-256]{1to32}
	vcvt\f\()2\m\(\())s	xmm30, xmm29
	vcvt\f\()2\m\(\())s	xmm30, ymm29
	vcvt\f\()2\m\(\())s	xmm30, zmm29
	vcvt\f\()2\m\(\())s	xmm30, XMMWORD PTR [rbp+r14*8+0x10000000]
	vcvt\f\()2\m\(\())s	xmm30, [r9]{1to8}
	vcvt\f\()2\m\(\())s	xmm30, XMMWORD PTR [rcx+2032]
	vcvt\f\()2\m\(\())s	xmm30, WORD PTR [rdx-256]{1to8}
	vcvt\f\()2\m\(\())s	xmm30, WORD PTR [r9]{1to16}
	vcvt\f\()2\m\(\())s	xmm30, YMMWORD PTR [rcx+4064]
	vcvt\f\()2\m\(\())s	xmm30, [rdx-256]{1to16}
	vcvt\f\()2\m\(\())s	xmm30, WORD PTR [r9]{1to32}
	vcvt\f\()2\m\(\())s	xmm30, ZMMWORD PTR [rcx+8128]
	vcvt\f\()2\m\(\())s	xmm30, [rdx-256]{1to32}
	.endr

	vcvtbias\f\()2bf4s	xmm30, xmm29, xmm28
	vcvtbias\f\()2bf4s	xmm30, ymm29, ymm28
	vcvtbias\f\()2bf4s	xmm30, zmm29, zmm28
	vcvtbias\f\()2bf4s	xmm30, xmm29, [rbp+r14*8+0x10000000]
	vcvtbias\f\()2bf4s	xmm30, xmm29, WORD PTR [r9]{1to8}
	vcvtbias\f\()2bf4s	xmm30, xmm29, XMMWORD PTR [rcx+2032]
	vcvtbias\f\()2bf4s	xmm30, xmm29, [rdx-256]{1to8}
	vcvtbias\f\()2bf4s	xmm30, ymm29, YMMWORD PTR [rbp+r14*8+0x10000000]
	vcvtbias\f\()2bf4s	xmm30, ymm29, [r9]{1to16}
	vcvtbias\f\()2bf4s	xmm30, ymm29, [rcx+4064]
	vcvtbias\f\()2bf4s	xmm30, ymm29, WORD PTR [rdx-256]{1to16}
	vcvtbias\f\()2bf4s	xmm30, zmm29, [rbp+r14*8+0x10000000]
	vcvtbias\f\()2bf4s	xmm30, zmm29, [r9]{1to32}
	vcvtbias\f\()2bf4s	xmm30, zmm29, ZMMWORD PTR [rcx+8128]
	vcvtbias\f\()2bf4s	xmm30, zmm29, WORD PTR [rdx-256]{1to32}
	.endr
