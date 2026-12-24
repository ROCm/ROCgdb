.text
.option push
.option arch, +xwchc
xwchc_code:
	qk.c.sh	s0, 0(s0)
.option pop

jvt_fallback:
	.insn 2, 0xa002

jvt_target:
	ret

.section .riscv.jvt, "ax"
.globl __jvt_base$
__jvt_base$:
	.word 0x4
