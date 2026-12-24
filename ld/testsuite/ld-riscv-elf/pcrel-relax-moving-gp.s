	.option norvc
	.option relax
	.text
	.globl _start
	.weak weak_sym
	.ifdef align_text
	# The target is fixed, but GP follows SIZEOF (.text).  Removing HI and
	# the alignment NOPs changes the GP displacement from 0 to 2048.
	.p2align 11
_start:
	auipc a0, %pcrel_hi(weak_sym + 0x90001000)
	addi a0, a0, %pcrel_lo(_start)
	.else
	.p2align 2
_start:
	# GP follows .text.  Removing HI and shortening the call would move
	# GP back by 8 bytes, changing the displacement from 2040 to 2048.
.Lhi:
	auipc t0, %pcrel_hi(weak_sym + 0x1080c)
	addi a0, t0, %pcrel_lo(.Lhi)
	call callee
callee:
	ret

	.section .sdata, "aw", @progbits
	.p2align 2
	.globl __global_pointer$
__global_pointer$:
	.word 0
	.endif
