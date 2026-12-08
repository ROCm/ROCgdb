# Check 32bit AVX10_CVT_BF16 instructions

	.text
_start:
	.irp m, bf8, bf8s, hf8, hf8s, uf8, uf8s
	vcvt2bf162\m	%xmm4, %xmm5, %xmm6
	vcvt2bf162\m	%ymm4, %ymm5, %ymm6
	vcvt2bf162\m	%zmm4, %zmm5, %zmm6
	vcvt2bf162\m	0x10000000(%esp, %esi, 8), %xmm5, %xmm6{%k7}
	vcvt2bf162\m	(%ecx){1to8}, %xmm5, %xmm6
	vcvt2bf162\m	2032(%ecx), %xmm5, %xmm6
	vcvt2bf162\m	-256(%edx){1to8}, %xmm5, %xmm6{%k7}{z}
	vcvt2bf162\m	0x10000000(%esp, %esi, 8), %ymm5, %ymm6{%k7}
	vcvt2bf162\m	(%ecx){1to16}, %ymm5, %ymm6
	vcvt2bf162\m	4064(%ecx), %ymm5, %ymm6
	vcvt2bf162\m	-256(%edx){1to16}, %ymm5, %ymm6{%k7}{z}
	vcvt2bf162\m	0x10000000(%esp, %esi, 8), %zmm5, %zmm6{%k7}
	vcvt2bf162\m	(%ecx){1to32}, %zmm5, %zmm6
	vcvt2bf162\m	8128(%ecx), %zmm5, %zmm6
	vcvt2bf162\m	-256(%edx){1to32}, %zmm5, %zmm6{%k7}{z}
	vcvtbf162\m	%xmm5, %xmm6
	vcvtbf162\m	%ymm5, %xmm6
	vcvtbf162\m	%zmm5, %ymm6
	vcvtbf162\m\()x	0x10000000(%esp, %esi, 8), %xmm6{%k7}
	vcvtbf162\m	(%ecx){1to8}, %xmm6
	vcvtbf162\m\()x	2032(%ecx), %xmm6
	vcvtbf162\m	-256(%edx){1to8}, %xmm6{%k7}{z}
	vcvtbf162\m	(%ecx){1to16}, %xmm6
	vcvtbf162\m\()y	4064(%ecx), %xmm6
	vcvtbf162\m	-256(%edx){1to16}, %xmm6{%k7}{z}
	vcvtbf162\m	0x10000000(%esp, %esi, 8), %ymm6{%k7}
	vcvtbf162\m	(%ecx){1to32}, %ymm6
	vcvtbf162\m	8128(%ecx), %ymm6
	vcvtbf162\m	-256(%edx){1to32}, %ymm6{%k7}{z}
	.endr

	.irp m, bf8, bf8s, hf8, hf8s
	vcvtbiasbf162\m	%xmm4, %xmm5, %xmm6
	vcvtbiasbf162\m	%ymm4, %ymm5, %xmm6
	vcvtbiasbf162\m	%zmm4, %zmm5, %ymm6
	vcvtbiasbf162\m	0x10000000(%esp, %esi, 8), %xmm5, %xmm6{%k7}
	vcvtbiasbf162\m	(%ecx){1to8}, %xmm5, %xmm6
	vcvtbiasbf162\m	2032(%ecx), %xmm5, %xmm6
	vcvtbiasbf162\m	-256(%edx){1to8}, %xmm5, %xmm6{%k7}{z}
	vcvtbiasbf162\m	0x10000000(%esp, %esi, 8), %ymm5, %xmm6{%k7}
	vcvtbiasbf162\m	(%ecx){1to16}, %ymm5, %xmm6
	vcvtbiasbf162\m	4064(%ecx), %ymm5, %xmm6
	vcvtbiasbf162\m	-256(%edx){1to16}, %ymm5, %xmm6{%k7}{z}
	vcvtbiasbf162\m	0x10000000(%esp, %esi, 8), %zmm5, %ymm6{%k7}
	vcvtbiasbf162\m	(%ecx){1to32}, %zmm5, %ymm6
	vcvtbiasbf162\m	8128(%ecx), %zmm5, %ymm6
	vcvtbiasbf162\m	-256(%edx){1to32}, %zmm5, %ymm6{%k7}{z}
	.endr

	.irp m, bf8, hf8
	vcvt\m\()2bf16	%xmm5, %xmm6
	vcvt\m\()2bf16	%xmm5, %ymm6
	vcvt\m\()2bf16	%ymm5, %zmm6
	vcvt\m\()2bf16	0x10000000(%esp, %esi, 8), %xmm6{%k7}
	vcvt\m\()2bf16	(%ecx), %xmm6
	vcvt\m\()2bf16	1016(%ecx), %xmm6
	vcvt\m\()2bf16	-1024(%edx), %xmm6{%k7}{z}
	vcvt\m\()2bf16	0x10000000(%esp, %esi, 8), %ymm6{%k7}
	vcvt\m\()2bf16	(%ecx), %ymm6
	vcvt\m\()2bf16	2032(%ecx), %ymm6
	vcvt\m\()2bf16	-2048(%edx), %ymm6{%k7}{z}
	vcvt\m\()2bf16	0x10000000(%esp, %esi, 8), %zmm6{%k7}
	vcvt\m\()2bf16	(%ecx), %zmm6
	vcvt\m\()2bf16	4064(%ecx), %zmm6
	vcvt\m\()2bf16	-4096(%edx), %zmm6{%k7}{z}
	.endr

_intel:
	.intel_syntax noprefix
	.irp m, bf8, bf8s, hf8, hf8s, uf8, uf8s
	vcvt2bf162\m	xmm6, xmm5, xmm4
	vcvt2bf162\m	ymm6, ymm5, ymm4
	vcvt2bf162\m	zmm6, zmm5, zmm4
	vcvt2bf162\m	xmm6{k7}, xmm5, XMMWORD PTR [esp+esi*8+0x10000000]
	vcvt2bf162\m	xmm6, xmm5, [ecx]{1to8}
	vcvt2bf162\m	xmm6, xmm5, [ecx+2032]
	vcvt2bf162\m	xmm6{k7}{z}, xmm5, WORD PTR [edx-256]{1to8}
	vcvt2bf162\m	ymm6{k7}, ymm5, [esp+esi*8+0x10000000]
	vcvt2bf162\m	ymm6, ymm5, [ecx]{1to16}
	vcvt2bf162\m	ymm6, ymm5, YMMWORD PTR [ecx+4064]
	vcvt2bf162\m	ymm6{k7}{z}, ymm5, WORD PTR [edx-256]{1to16}
	vcvt2bf162\m	zmm6{k7}, zmm5, ZMMWORD PTR [esp+esi*8+0x10000000]
	vcvt2bf162\m	zmm6, zmm5, [ecx]{1to32}
	vcvt2bf162\m	zmm6, zmm5, [ecx+8128]
	vcvt2bf162\m	zmm6{k7}{z}, zmm5, WORD PTR [edx-256]{1to32}
	vcvtbf162\m	xmm6, xmm5
	vcvtbf162\m	xmm6, ymm5
	vcvtbf162\m	ymm6, zmm5
	vcvtbf162\m	xmm6{k7}, XMMWORD PTR [esp+esi*8+0x10000000]
	vcvtbf162\m	xmm6, WORD PTR [ecx]{1to8}
	vcvtbf162\m	xmm6, XMMWORD PTR [ecx+2032]
	vcvtbf162\m	xmm6{k7}{z}, [edx-256]{1to8}
	vcvtbf162\m	xmm6, WORD PTR [ecx]{1to16}
	vcvtbf162\m	xmm6, YMMWORD PTR [ecx+4064]
	vcvtbf162\m	xmm6{k7}{z}, [edx-256]{1to16}
	vcvtbf162\m	ymm6{k7}, [esp+esi*8+0x10000000]
	vcvtbf162\m	ymm6, [ecx]{1to32}
	vcvtbf162\m	ymm6, ZMMWORD PTR [ecx+8128]
	vcvtbf162\m	ymm6{k7}{z}, WORD PTR [edx-256]{1to32}
	.endr

	.irp m, bf8, bf8s, hf8, hf8s
	vcvtbiasbf162\m	xmm6, xmm5, xmm4
	vcvtbiasbf162\m	xmm6, ymm5, ymm4
	vcvtbiasbf162\m	ymm6, zmm5, zmm4
	vcvtbiasbf162\m	xmm6{k7}, xmm5, XMMWORD PTR [esp+esi*8+0x10000000]
	vcvtbiasbf162\m	xmm6, xmm5, [ecx]{1to8}
	vcvtbiasbf162\m	xmm6, xmm5, [ecx+2032]
	vcvtbiasbf162\m	xmm6{k7}{z}, xmm5, WORD PTR [edx-256]{1to8}
	vcvtbiasbf162\m	xmm6{k7}, ymm5, [esp+esi*8+0x10000000]
	vcvtbiasbf162\m	xmm6, ymm5, [ecx]{1to16}
	vcvtbiasbf162\m	xmm6, ymm5, YMMWORD PTR [ecx+4064]
	vcvtbiasbf162\m	xmm6{k7}{z}, ymm5, WORD PTR [edx-256]{1to16}
	vcvtbiasbf162\m	ymm6{k7}, zmm5, ZMMWORD PTR [esp+esi*8+0x10000000]
	vcvtbiasbf162\m	ymm6, zmm5, WORD PTR [ecx]{1to32}
	vcvtbiasbf162\m	ymm6, zmm5, [ecx+8128]
	vcvtbiasbf162\m	ymm6{k7}{z}, zmm5, [edx-256]{1to32}
	.endr

	.irp m, bf8, hf8
	vcvt\m\()2bf16	xmm6, xmm5
	vcvt\m\()2bf16	ymm6, xmm5
	vcvt\m\()2bf16	zmm6, ymm5
	vcvt\m\()2bf16	xmm6{k7}, [esp+esi*8+0x10000000]
	vcvt\m\()2bf16	xmm6, QWORD PTR [ecx]
	vcvt\m\()2bf16	xmm6, [ecx+1016]
	vcvt\m\()2bf16	xmm6{k7}{z}, QWORD PTR [edx-1024]
	vcvt\m\()2bf16	ymm6{k7}, XMMWORD PTR [esp+esi*8+0x10000000]
	vcvt\m\()2bf16	ymm6, [ecx]
	vcvt\m\()2bf16	ymm6, XMMWORD PTR [ecx+2032]
	vcvt\m\()2bf16	ymm6{k7}{z}, [edx-2048]
	vcvt\m\()2bf16	zmm6{k7}, [esp+esi*8+0x10000000]
	vcvt\m\()2bf16	zmm6, YMMWORD PTR [ecx]
	vcvt\m\()2bf16	zmm6, [ecx+4064]
	vcvt\m\()2bf16	zmm6{k7}{z}, YMMWORD PTR [edx-4096]
	.endr
