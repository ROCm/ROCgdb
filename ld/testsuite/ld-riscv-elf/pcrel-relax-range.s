	.option norvc
	.option relax
	.text
	# Use at least 4-byte alignment to expose negative x0 range errors.
	.p2align 2
	.globl _start
_start:
	# Undefined weak symbols are zero.  Zero and small nonzero targets
	# must still relax after combining the HI and LO addends.
	.weak weak_sym
	.globl weak_in_range
weak_in_range:
.Lweak_good:
	auipc t0, %pcrel_hi(weak_sym + 4)
	lw a0, %pcrel_lo(.Lweak_good - 4)(t0)
	lw a1, %pcrel_lo(.Lweak_good)(t0)
	sw a1, %pcrel_lo(.Lweak_good + 4)(t0)
	ret

	# A HI addend can also put an undefined weak reference out of range.
	.globl weak_hi_addend
weak_hi_addend:
.Lweak_hi:
	auipc t0, %pcrel_hi(weak_sym + 0x800)
	lw a0, %pcrel_lo(.Lweak_hi)(t0)
	ret

	# Check the same negative limit when the HI target is out of range.
	.globl weak_negative_hi_addend
weak_negative_hi_addend:
.Lweak_negative_hi:
	auipc t0, %pcrel_hi(weak_sym - 0x804)
	lw a0, %pcrel_lo(.Lweak_negative_hi)(t0)
	ret

	# Both ends of the x0 range must still relax when GP cannot be used.
	.globl weak_x0_boundaries
weak_x0_boundaries:
.Lweak_lower:
	auipc t0, %pcrel_hi(weak_sym - 0x800)
	lw a0, %pcrel_lo(.Lweak_lower)(t0)
	sw a0, %pcrel_lo(.Lweak_lower + 4)(t0)
.Lweak_upper:
	auipc t1, %pcrel_hi(weak_sym + 0x7ff)
	addi a1, t1, %pcrel_lo(.Lweak_upper)
	ret

	.section .sdata, "aw", @progbits
	.globl __global_pointer$
__global_pointer$:
	.word 0
