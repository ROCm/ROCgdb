# Check AVX10_VPINTERLEAVE Optimization instructions

	.text
_start:
	.irp m, hb, hw, lb, lw
	vpinterleave\m	%xmm4, %xmm5, %xmm6
	vpinterleave\m	(%rcx), %xmm5, %xmm6
	vpinterleave\m	0x10000000(%rsp, %rsi, 8), %xmm5, %xmm6
	vpinterleave\m	-128(%rcx), %xmm5, %xmm6
	vpinterleave\m	%xmm4, %xmm5, %xmm16
	vpinterleave\m	(%r17), %xmm5, %xmm6
	vpinterleave\m	0x10000000(%rsp, %rsi, 8), %xmm5, %xmm6{%k7}
	vpinterleave\m	2032(%rcx), %xmm5, %xmm6
	.endr
