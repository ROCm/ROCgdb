	.if mode == 1
	.attribute Tag_RISCV_atomic_abi, 1
	.elseif mode == 2
	.attribute atomic_abi, 2
	.else
	.attribute 14, 3
	.endif
