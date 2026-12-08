# Check 32bit AVX10_VPINTERLEAVE instructions

	.text
_start:
	.irp m, hb, hw, lb, lw
	vpinterleave\m	%xmm4, %xmm5, %xmm6
	vpinterleave\m	%ymm4, %ymm5, %ymm6
	vpinterleave\m	%zmm4, %zmm5, %zmm6
	vpinterleave\m	0x10000000(%esp, %esi, 8), %xmm5, %xmm6{%k7}
	vpinterleave\m	(%ecx), %xmm5, %xmm6
	vpinterleave\m	2032(%ecx), %xmm5, %xmm6
	vpinterleave\m	-2048(%edx), %xmm5, %xmm6{%k7}{z}
	vpinterleave\m	0x10000000(%esp, %esi, 8), %ymm5, %ymm6{%k7}
	vpinterleave\m	(%ecx), %ymm5, %ymm6
	vpinterleave\m	4064(%ecx), %ymm5, %ymm6
	vpinterleave\m	-4096(%edx), %ymm5, %ymm6{%k7}{z}
	vpinterleave\m	0x10000000(%esp, %esi, 8), %zmm5, %zmm6{%k7}
	vpinterleave\m	(%ecx), %zmm5, %zmm6
	vpinterleave\m	8128(%ecx), %zmm5, %zmm6
	vpinterleave\m	-8192(%edx), %zmm5, %zmm6{%k7}{z}
	.endr

_intel:
	.intel_syntax noprefix
	.irp m, hb, hw, lb, lw
	vpinterleave\m	xmm6, xmm5, xmm4
	vpinterleave\m	ymm6, ymm5, ymm4
	vpinterleave\m	zmm6, zmm5, zmm4
	vpinterleave\m	xmm6{k7}, xmm5, [esp+esi*8+0x10000000]
	vpinterleave\m	xmm6, xmm5, [ecx]
	vpinterleave\m	xmm6, xmm5, XMMWORD PTR [ecx+2032]
	vpinterleave\m	xmm6{k7}{z}, xmm5, XMMWORD PTR [edx-2048]
	vpinterleave\m	ymm6{k7}, ymm5, YMMWORD PTR [esp+esi*8+0x10000000]
	vpinterleave\m	ymm6, ymm5, YMMWORD PTR [ecx]
	vpinterleave\m	ymm6, ymm5, [ecx+4064]
	vpinterleave\m	ymm6{k7}{z}, ymm5, [edx-4096]
	vpinterleave\m	zmm6{k7}, zmm5, [esp+esi*8+0x10000000]
	vpinterleave\m	zmm6, zmm5, ZMMWORD PTR [ecx]
	vpinterleave\m	zmm6, zmm5, [ecx+8128]
	vpinterleave\m	zmm6{k7}{z}, zmm5, ZMMWORD PTR [edx-8192]
	.endr
