# Check 64bit AVX10_CVT_BF16 instructions

	.text
_start:
	.irp m, bf8, bf8s, hf8, hf8s, uf8, uf8s
	vcvt2bf162\m	%xmm28, %xmm29, %xmm30
	vcvt2bf162\m	%ymm28, %ymm29, %ymm30
	vcvt2bf162\m	%zmm28, %zmm29, %zmm30
	vcvt2bf162\m	0x10000000(%rbp, %r14, 8), %xmm29, %xmm30{%k7}
	vcvt2bf162\m	(%r9){1to8}, %xmm29, %xmm30
	vcvt2bf162\m	2032(%rcx), %xmm29, %xmm30
	vcvt2bf162\m	-256(%rdx){1to8}, %xmm29, %xmm30{%k7}{z}
	vcvt2bf162\m	0x10000000(%rbp, %r14, 8), %ymm29, %ymm30{%k7}
	vcvt2bf162\m	(%r9){1to16}, %ymm29, %ymm30
	vcvt2bf162\m	4064(%rcx), %ymm29, %ymm30
	vcvt2bf162\m	-256(%rdx){1to16}, %ymm29, %ymm30{%k7}{z}
	vcvt2bf162\m	0x10000000(%rbp, %r14, 8), %zmm29, %zmm30{%k7}
	vcvt2bf162\m	(%r9){1to32}, %zmm29, %zmm30
	vcvt2bf162\m	8128(%rcx), %zmm29, %zmm30
	vcvt2bf162\m	-256(%rdx){1to32}, %zmm29, %zmm30{%k7}{z}
	vcvtbf162\m	%xmm29, %xmm30
	vcvtbf162\m	%ymm29, %xmm30
	vcvtbf162\m	%zmm29, %ymm30
	vcvtbf162\m\()x	0x10000000(%rbp, %r14, 8), %xmm30{%k7}
	vcvtbf162\m	(%r9){1to8}, %xmm30
	vcvtbf162\m\()x	2032(%rcx), %xmm30
	vcvtbf162\m	-256(%rdx){1to8}, %xmm30{%k7}{z}
	vcvtbf162\m	(%r9){1to16}, %xmm30
	vcvtbf162\m\()y	4064(%rcx), %xmm30
	vcvtbf162\m	-256(%rdx){1to16}, %xmm30{%k7}{z}
	vcvtbf162\m	0x10000000(%rbp, %r14, 8), %ymm30{%k7}
	vcvtbf162\m	(%r9){1to32}, %ymm30
	vcvtbf162\m	8128(%rcx), %ymm30
	vcvtbf162\m	-256(%rdx){1to32}, %ymm30{%k7}{z}
	.endr

	.irp m, bf8, bf8s, hf8, hf8s
	vcvtbiasbf162\m	%xmm28, %xmm29, %xmm30
	vcvtbiasbf162\m	%ymm28, %ymm29, %xmm30
	vcvtbiasbf162\m	%zmm28, %zmm29, %ymm30
	vcvtbiasbf162\m	0x10000000(%rbp, %r14, 8), %xmm29, %xmm30{%k7}
	vcvtbiasbf162\m	(%r9){1to8}, %xmm29, %xmm30
	vcvtbiasbf162\m	2032(%rcx), %xmm29, %xmm30
	vcvtbiasbf162\m	-256(%rdx){1to8}, %xmm29, %xmm30{%k7}{z}
	vcvtbiasbf162\m	0x10000000(%rbp, %r14, 8), %ymm29, %xmm30{%k7}
	vcvtbiasbf162\m	(%r9){1to16}, %ymm29, %xmm30
	vcvtbiasbf162\m	4064(%rcx), %ymm29, %xmm30
	vcvtbiasbf162\m	-256(%rdx){1to16}, %ymm29, %xmm30{%k7}{z}
	vcvtbiasbf162\m	0x10000000(%rbp, %r14, 8), %zmm29, %ymm30{%k7}
	vcvtbiasbf162\m	(%r9){1to32}, %zmm29, %ymm30
	vcvtbiasbf162\m	8128(%rcx), %zmm29, %ymm30
	vcvtbiasbf162\m	-256(%rdx){1to32}, %zmm29, %ymm30{%k7}{z}
	.endr

	.irp m, bf8, hf8
	vcvt\m\()2bf16	%xmm29, %xmm30
	vcvt\m\()2bf16	%xmm29, %ymm30
	vcvt\m\()2bf16	%ymm29, %zmm30
	vcvt\m\()2bf16	0x10000000(%rbp, %r14, 8), %xmm30{%k7}
	vcvt\m\()2bf16	(%r9), %xmm30
	vcvt\m\()2bf16	1016(%rcx), %xmm30
	vcvt\m\()2bf16	-1024(%rdx), %xmm30{%k7}{z}
	vcvt\m\()2bf16	0x10000000(%rbp, %r14, 8), %ymm30{%k7}
	vcvt\m\()2bf16	(%r9), %ymm30
	vcvt\m\()2bf16	2032(%rcx), %ymm30
	vcvt\m\()2bf16	-2048(%rdx), %ymm30{%k7}{z}
	vcvt\m\()2bf16	0x10000000(%rbp, %r14, 8), %zmm30{%k7}
	vcvt\m\()2bf16	(%r9), %zmm30
	vcvt\m\()2bf16	4064(%rcx), %zmm30
	vcvt\m\()2bf16	-4096(%rdx), %zmm30{%k7}{z}
	.endr

_intel:
	.intel_syntax noprefix
	.irp m, bf8, bf8s, hf8, hf8s, uf8, uf8s
	vcvt2bf162\m	xmm30, xmm29, xmm28
	vcvt2bf162\m	ymm30, ymm29, ymm28
	vcvt2bf162\m	zmm30, zmm29, zmm28
	vcvt2bf162\m	xmm30{k7}, xmm29, XMMWORD PTR [rbp+r14*8+0x10000000]
	vcvt2bf162\m	xmm30, xmm29, WORD PTR [r9]{1to8}
	vcvt2bf162\m	xmm30, xmm29, [rcx+2032]
	vcvt2bf162\m	xmm30{k7}{z}, xmm29, WORD PTR [rdx-256]{1to8}
	vcvt2bf162\m	ymm30{k7}, ymm29, [rbp+r14*8+0x10000000]
	vcvt2bf162\m	ymm30, ymm29, WORD PTR [r9]{1to16}
	vcvt2bf162\m	ymm30, ymm29, YMMWORD PTR [rcx+4064]
	vcvt2bf162\m	ymm30{k7}{z}, ymm29, WORD PTR [rdx-256]{1to16}
	vcvt2bf162\m	zmm30{k7}, zmm29, ZMMWORD PTR [rbp+r14*8+0x10000000]
	vcvt2bf162\m	zmm30, zmm29, WORD PTR [r9]{1to32}
	vcvt2bf162\m	zmm30, zmm29, [rcx+8128]
	vcvt2bf162\m	zmm30{k7}{z}, zmm29, WORD PTR [rdx-256]{1to32}
	vcvtbf162\m	xmm30, xmm29
	vcvtbf162\m	xmm30, ymm29
	vcvtbf162\m	ymm30, zmm29
	vcvtbf162\m	xmm30{k7}, XMMWORD PTR [rbp+r14*8+0x10000000]
	vcvtbf162\m	xmm30, [r9]{1to8}
	vcvtbf162\m	xmm30, XMMWORD PTR [rcx+2032]
	vcvtbf162\m	xmm30{k7}{z}, WORD PTR [rdx-256]{1to8}
	vcvtbf162\m	xmm30, WORD PTR [r9]{1to16}
	vcvtbf162\m	xmm30, YMMWORD PTR [rcx+4064]
	vcvtbf162\m	xmm30{k7}{z}, [rdx-256]{1to16}
	vcvtbf162\m	ymm30{k7}, [rbp+r14*8+0x10000000]
	vcvtbf162\m	ymm30, [r9]{1to32}
	vcvtbf162\m	ymm30, ZMMWORD PTR [rcx+8128]
	vcvtbf162\m	ymm30{k7}{z}, WORD PTR [rdx-256]{1to32}
	.endr

	.irp m, bf8, bf8s, hf8, hf8s
	vcvtbiasbf162\m	xmm30, xmm29, xmm28
	vcvtbiasbf162\m	xmm30, ymm29, ymm28
	vcvtbiasbf162\m	ymm30, zmm29, zmm28
	vcvtbiasbf162\m	xmm30{k7}, xmm29, XMMWORD PTR [rbp+r14*8+0x10000000]
	vcvtbiasbf162\m	xmm30, xmm29, WORD PTR [r9]{1to8}
	vcvtbiasbf162\m	xmm30, xmm29, [rcx+2032]
	vcvtbiasbf162\m	xmm30{k7}{z}, xmm29, [rdx-256]{1to8}
	vcvtbiasbf162\m	xmm30{k7}, ymm29, [rbp+r14*8+0x10000000]
	vcvtbiasbf162\m	xmm30, ymm29, [r9]{1to16}
	vcvtbiasbf162\m	xmm30, ymm29, YMMWORD PTR [rcx+4064]
	vcvtbiasbf162\m	xmm30{k7}{z}, ymm29, WORD PTR [rdx-256]{1to16}
	vcvtbiasbf162\m	ymm30{k7}, zmm29, [rbp+r14*8+0x10000000]
	vcvtbiasbf162\m	ymm30, zmm29, WORD PTR [r9]{1to32}
	vcvtbiasbf162\m	ymm30, zmm29, ZMMWORD PTR [rcx+8128]
	vcvtbiasbf162\m	ymm30{k7}{z}, zmm29, [rdx-256]{1to32}
	.endr

	.irp m, bf8, hf8
	vcvt\m\()2bf16	xmm30, xmm29
	vcvt\m\()2bf16	ymm30, xmm29
	vcvt\m\()2bf16	zmm30, ymm29
	vcvt\m\()2bf16	xmm30{k7}, QWORD PTR [rbp+r14*8+0x10000000]
	vcvt\m\()2bf16	xmm30, [r9]
	vcvt\m\()2bf16	xmm30, [rcx+1016]
	vcvt\m\()2bf16	xmm30{k7}{z}, QWORD PTR [rdx-1024]
	vcvt\m\()2bf16	ymm30{k7}, [rbp+r14*8+0x10000000]
	vcvt\m\()2bf16	ymm30, XMMWORD PTR [r9]
	vcvt\m\()2bf16	ymm30, XMMWORD PTR [rcx+2032]
	vcvt\m\()2bf16	ymm30{k7}{z}, [rdx-2048]
	vcvt\m\()2bf16	zmm30{k7}, [rbp+r14*8+0x10000000]
	vcvt\m\()2bf16	zmm30, YMMWORD PTR [r9]
	vcvt\m\()2bf16	zmm30, [rcx+4064]
	vcvt\m\()2bf16	zmm30{k7}{z}, YMMWORD PTR [rdx-4096]
	.endr
