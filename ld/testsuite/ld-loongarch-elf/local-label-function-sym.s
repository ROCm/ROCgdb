	.text
	.globl	main
	.type	main, @function
main:
	.cfi_startproc
	addi.d	$sp, $sp, -16
	.cfi_def_cfa_offset 16
	st.d	$ra, $sp, 8
	.cfi_offset 1, -8
	pcaddu18i $ra, %call36(bar)
	jirl	$ra, $ra, 0
	ld.d	$ra, $sp, 8
	.cfi_restore 1
	addi.d	$sp, $sp, 16
	.cfi_def_cfa_offset 0
	jr	$ra
	.cfi_endproc
	.size	main, .-main
