# Older assemblers could emit this combination in Tag_RISCV_arch.
	.section .riscv.attributes, "", %0x70000003
	.byte	0x41
.Lvendor:
	.4byte	.Lend - .Lvendor
	.asciz	"riscv"
.Lfile:
	.byte	1
	.4byte	.Lend - .Lfile
	.byte	5
	.asciz	"rv64i2p1_f2p2_d2p2_zicsr2p0_zca1p0_zcd1p0_zcmt1p0"
.Lend:

	.text
	.globl	_start
_start:
	nop
