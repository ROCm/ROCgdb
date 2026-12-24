# Test references in discarded sections.

.text
.align 8
.global _start
_start:
	nop

sym_local:
	nop

.global sym_hidden
.hidden sym_hidden
sym_hidden:
	nop

.global sym_global
sym_global:
	nop

.global sym_global_abs
.set sym_global_abs, 42

.global sym_weak_undef
.weak sym_weak_undef

.section .discard.got_local,"ax"
	lgrl	%r0, sym_local@GOTENT

.section .discard.got_global,"ax"
	lgrl	%r0, sym_global@GOTENT

.section .discard.local,"a"
.align 8
discard_local:
	.quad	sym_local

.section .discard.hidden,"a"
.align 8
discard_hidden:
	.quad	sym_hidden

.section .discard.global,"a"
.align 8
discard_global:
	.quad	sym_global

.section .discard.global_abs,"a"
.align 8
discard_global_abs:
	.quad	sym_global_abs

.section .discard.weak_undef,"a"
.align 8
discard_weak_undef:
	.quad	sym_weak_undef

.section .discard._DYNAMIC,"a"
.align 8
discard_DYNAMIC:
	.quad	_DYNAMIC
