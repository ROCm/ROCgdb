	.option norvc
	.option relax
	.ifndef gp_value
	.set gp_value, 0x90000000
	.endif

	.ifdef symbols_only
	# Assemble separately so GAS keeps the absolute symbol references.
	.globl absolute_sym
	.set absolute_sym, gp_value

	.section .sdata, "aw", @progbits
	.p2align 2
	.globl section_sym
section_sym:
	.word 0
	.else
	.globl __global_pointer$
	.set __global_pointer$, gp_value

	.text
	.p2align 12
	.globl _start
	.weak weak_sym
_start:
	# Fixed GP and targets need no alignment margin, even with 4K alignment.
.Lzero:
	auipc t0, %pcrel_hi(weak_sym + gp_value)
	addi a0, t0, %pcrel_lo(.Lzero)
.Lupper:
	auipc t1, %pcrel_hi(weak_sym + gp_value + 2047)
	addi a1, t1, %pcrel_lo(.Lupper)
.Llower:
	auipc t2, %pcrel_hi(weak_sym + gp_value - 2048)
	addi a2, t2, %pcrel_lo(.Llower)
	ret

	# The LO label's size must not count towards the target's GP range.
	.globl weak_sized_label
weak_sized_label:
	.type .Lsized, @function
.Lsized:
	auipc t0, %pcrel_hi(weak_sym + gp_value + 2040)
	addi a0, t0, %pcrel_lo(.Lsized)
	ret
	.size .Lsized, .-.Lsized

	# An absolute target from another object is fixed, just like weak_sym
	# plus its addend.  Check both I-type and S-type LOs.
	.globl absolute_in_range
absolute_in_range:
.Labs_zero:
	auipc t0, %pcrel_hi(absolute_sym)
	lw a0, %pcrel_lo(.Labs_zero)(t0)
.Labs_upper:
	auipc t1, %pcrel_hi(absolute_sym + 2047)
	addi a1, t1, %pcrel_lo(.Labs_upper)
.Labs_lower:
	auipc t2, %pcrel_hi(absolute_sym - 2048)
	sw a2, %pcrel_lo(.Labs_lower)(t2)
	ret

	# A section-relative target still needs an alignment margin.
	.globl section_target
section_target:
.Lsection:
	auipc t0, %pcrel_hi(section_sym + 2047)
	addi a0, t0, %pcrel_lo(.Lsection)
	ret

	# An absolute symbol defined by the script may still move.
	.globl script_target
script_target:
.Lscript:
	auipc t0, %pcrel_hi(script_sym + 2047)
	addi a0, t0, %pcrel_lo(.Lscript)
	ret

	.ifdef range_check
	# Fixed addresses still need a signed 12-bit GP displacement.
	.globl fixed_out_of_range
fixed_out_of_range:
.Ltoo_high:
	auipc t0, %pcrel_hi(weak_sym + gp_value + 2048)
	addi a0, t0, %pcrel_lo(.Ltoo_high)
.Ltoo_low:
	auipc t1, %pcrel_hi(weak_sym + gp_value - 2049)
	addi a1, t1, %pcrel_lo(.Ltoo_low)
	ret

	.globl absolute_out_of_range
absolute_out_of_range:
.Labs_too_high:
	auipc t0, %pcrel_hi(absolute_sym + 2048)
	lw a0, %pcrel_lo(.Labs_too_high)(t0)
.Labs_too_low:
	.type .Labs_too_low, @function
	auipc t1, %pcrel_hi(absolute_sym - 2049)
	sw a1, %pcrel_lo(.Labs_too_low)(t1)
	ret
	.size .Labs_too_low, .-.Labs_too_low

	# The previous LO leaves reserve_size = 12.  A function symbol skips
	# the next size assignment, so clear it for this undefined weak HI.
	.weak weak_func
	.type weak_func, @function
	.globl weak_function_reserve
weak_function_reserve:
.Lweak_func:
	auipc t0, %pcrel_hi(weak_func + gp_value + 2040)
	addi a0, t0, %pcrel_lo(.Lweak_func)
	ret
	.endif
	.endif
