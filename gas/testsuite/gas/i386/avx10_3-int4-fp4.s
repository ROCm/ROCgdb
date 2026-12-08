# Check 32bit AVX10-INT4-FP4 instructions

	.text
_start:
	.irp f, bf16, ph
	.irp m, bf4, sn, un
	vcvt2\f\(2\m\())s	%xmm4, %xmm5, %xmm6
	vcvt2\f\(2\m\())s	%ymm4, %ymm5, %xmm6
	vcvt2\f\(2\m\())s	%zmm4, %zmm5, %ymm6
	vcvt2\f\(2\m\())s	0x10000000(%esp, %esi, 8), %xmm5, %xmm6
	vcvt2\f\(2\m\())s	(%ecx){1to8}, %xmm5, %xmm6
	vcvt2\f\(2\m\())s	2032(%ecx), %xmm5, %xmm6
	vcvt2\f\(2\m\())s	-256(%edx){1to8}, %xmm5, %xmm6
	vcvt2\f\(2\m\())s	0x10000000(%esp, %esi, 8), %ymm5, %xmm6
	vcvt2\f\(2\m\())s	(%ecx){1to16}, %ymm5, %xmm6
	vcvt2\f\(2\m\())s	4064(%ecx), %ymm5, %xmm6
	vcvt2\f\(2\m\())s	-256(%edx){1to16}, %ymm5, %xmm6
	vcvt2\f\(2\m\())s	0x10000000(%esp, %esi, 8), %zmm5, %ymm6
	vcvt2\f\(2\m\())s	(%ecx){1to32}, %zmm5, %ymm6
	vcvt2\f\(2\m\())s	8128(%ecx), %zmm5, %ymm6
	vcvt2\f\(2\m\())s	-256(%edx){1to32}, %zmm5, %ymm6
	vcvt\f\(2\m\())s	%xmm5, %xmm6
	vcvt\f\(2\m\())s	%ymm5, %xmm6
	vcvt\f\(2\m\())s	%zmm5, %xmm6
	vcvt\f\(2\m\())sx	0x10000000(%esp, %esi, 8), %xmm6
	vcvt\f\(2\m\())s	(%ecx){1to8}, %xmm6
	vcvt\f\(2\m\())sx	2032(%ecx), %xmm6
	vcvt\f\(2\m\())s	-256(%edx){1to8}, %xmm6
	vcvt\f\(2\m\())s	(%ecx){1to16}, %xmm6
	vcvt\f\(2\m\())sy	4064(%ecx), %xmm6
	vcvt\f\(2\m\())s	-256(%edx){1to16}, %xmm6
	vcvt\f\(2\m\())s	(%ecx){1to32}, %xmm6
	vcvt\f\(2\m\())sz	8128(%ecx), %xmm6
	vcvt\f\(2\m\())s	-256(%edx){1to32}, %xmm6
	.endr

	vcvtbias\f\()2bf4s	%xmm4, %xmm5, %xmm6
	vcvtbias\f\()2bf4s	%ymm4, %ymm5, %xmm6
	vcvtbias\f\()2bf4s	%zmm4, %zmm5, %xmm6
	vcvtbias\f\()2bf4s	0x10000000(%esp, %esi, 8), %xmm5, %xmm6
	vcvtbias\f\()2bf4s	(%ecx){1to8}, %xmm5, %xmm6
	vcvtbias\f\()2bf4s	2032(%ecx), %xmm5, %xmm6
	vcvtbias\f\()2bf4s	-256(%edx){1to8}, %xmm5, %xmm6
	vcvtbias\f\()2bf4s	0x10000000(%esp, %esi, 8), %ymm5, %xmm6
	vcvtbias\f\()2bf4s	(%ecx){1to16}, %ymm5, %xmm6
	vcvtbias\f\()2bf4s	4064(%ecx), %ymm5, %xmm6
	vcvtbias\f\()2bf4s	-256(%edx){1to16}, %ymm5, %xmm6
	vcvtbias\f\()2bf4s	0x10000000(%esp, %esi, 8), %zmm5, %xmm6
	vcvtbias\f\()2bf4s	(%ecx){1to32}, %zmm5, %xmm6
	vcvtbias\f\()2bf4s	8128(%ecx), %zmm5, %xmm6
	vcvtbias\f\()2bf4s	-256(%edx){1to32}, %zmm5, %xmm6
	.endr

_intel:
	.intel_syntax noprefix
	.irp f, bf16, ph
	.irp m, bf4, sn, un
	vcvt2\f\(2\m\())s	xmm6, xmm5, xmm4
	vcvt2\f\(2\m\())s	xmm6, ymm5, ymm4
	vcvt2\f\(2\m\())s	ymm6, zmm5, zmm4
	vcvt2\f\(2\m\())s	xmm6, xmm5, [esp+esi*8+0x10000000]
	vcvt2\f\(2\m\())s	xmm6, xmm5, WORD PTR [ecx]{1to8}
	vcvt2\f\(2\m\())s	xmm6, xmm5, XMMWORD PTR [ecx+2032]
	vcvt2\f\(2\m\())s	xmm6, xmm5, [edx-256]{1to8}
	vcvt2\f\(2\m\())s	xmm6, ymm5, YMMWORD PTR [esp+esi*8+0x10000000]
	vcvt2\f\(2\m\())s	xmm6, ymm5, [ecx]{1to16}
	vcvt2\f\(2\m\())s	xmm6, ymm5, [ecx+4064]
	vcvt2\f\(2\m\())s	xmm6, ymm5, WORD PTR [edx-256]{1to16}
	vcvt2\f\(2\m\())s	ymm6, zmm5, [esp+esi*8+0x10000000]
	vcvt2\f\(2\m\())s	ymm6, zmm5, [ecx]{1to32}
	vcvt2\f\(2\m\())s	ymm6, zmm5, ZMMWORD PTR [ecx+8128]
	vcvt2\f\(2\m\())s	ymm6, zmm5, WORD PTR [edx-256]{1to32}
	vcvt\f\(2\m\())s	xmm6, xmm5
	vcvt\f\(2\m\())s	xmm6, ymm5
	vcvt\f\(2\m\())s	xmm6, zmm5
	vcvt\f\(2\m\())s	xmm6, XMMWORD PTR [esp+esi*8+0x10000000]
	vcvt\f\(2\m\())s	xmm6, WORD PTR [ecx]{1to8}
	vcvt\f\(2\m\())s	xmm6, XMMWORD PTR [ecx+2032]
	vcvt\f\(2\m\())s	xmm6, [edx-256]{1to8}
	vcvt\f\(2\m\())s	xmm6, [ecx]{1to16}
	vcvt\f\(2\m\())s	xmm6, YMMWORD PTR [ecx+4064]
	vcvt\f\(2\m\())s	xmm6, WORD PTR [edx-256]{1to16}
	vcvt\f\(2\m\())s	xmm6, WORD PTR [ecx]{1to32}
	vcvt\f\(2\m\())s	xmm6, ZMMWORD PTR [ecx+8128]
	vcvt\f\(2\m\())s	xmm6, [edx-256]{1to32}
	.endr

	vcvtbias\f\()2bf4s	xmm6, xmm5, xmm4
	vcvtbias\f\()2bf4s	xmm6, ymm5, ymm4
	vcvtbias\f\()2bf4s	xmm6, zmm5, zmm4
	vcvtbias\f\()2bf4s	xmm6, xmm5, XMMWORD PTR [esp+esi*8+0x10000000]
	vcvtbias\f\()2bf4s	xmm6, xmm5, [ecx]{1to8}
	vcvtbias\f\()2bf4s	xmm6, xmm5, [ecx+2032]
	vcvtbias\f\()2bf4s	xmm6, xmm5, WORD PTR [edx-256]{1to8}
	vcvtbias\f\()2bf4s	xmm6, ymm5, [esp+esi*8+0x10000000]
	vcvtbias\f\()2bf4s	xmm6, ymm5, WORD PTR [ecx]{1to16}
	vcvtbias\f\()2bf4s	xmm6, ymm5, YMMWORD PTR [ecx+4064]
	vcvtbias\f\()2bf4s	xmm6, ymm5, [edx-256]{1to16}
	vcvtbias\f\()2bf4s	xmm6, zmm5, [esp+esi*8+0x10000000]
	vcvtbias\f\()2bf4s	xmm6, zmm5, [ecx]{1to32}
	vcvtbias\f\()2bf4s	xmm6, zmm5, ZMMWORD PTR [ecx+8128]
	vcvtbias\f\()2bf4s	xmm6, zmm5, WORD PTR [edx-256]{1to32}
	.endr
