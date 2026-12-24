#name: relax against a local absolute symbol
#source: relax-local-abs.s RUN_OBJCOPY
#as: -march=rv32i
#objcopy_objects: --localize-symbol=sym
#ld: -m[riscv_choose_ilp32_emul]
#objdump: -d -M no-aliases,numeric

.*:     file format .*


Disassembly of section \.text:

.* <_start>:
.*:	12300513          	addi	x10,x0,291
#pass
