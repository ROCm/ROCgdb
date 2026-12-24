	.section .tdata,"awT",@progbits
	.align 3
tvar:	.dword 7
tvar2:	.dword 9

	.text
	.globl _start
_start:
	ret

	# LO12 consumer is not relaxable: lui/add must be kept.
	.option push
	.option relax
partial:
	lui	a0, %tprel_hi(tvar)
	add	a0, a0, tp, %tprel_add(tvar)
	.option norelax
	ld	a0, %tprel_lo(tvar)(a0)
	.option pop
	ret

	# Fully marked group: still relaxed to a tp-relative load.
	.option push
	.option relax
full:
	lui	a1, %tprel_hi(tvar2)
	add	a1, a1, tp, %tprel_add(tvar2)
	ld	a1, %tprel_lo(tvar2)(a1)
	.option pop
	ret
