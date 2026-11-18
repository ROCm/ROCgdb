# The dead function is removed by --gc-sections.  Its FDE must also be
# removed by ld -r, otherwise relocations in .eh_frame can point beyond the
# end of the section.
.section .text.keep,"ax",@progbits
.globl main
.type main,@function
main:
.cfi_startproc
  bl foo
  jr $ra
.cfi_endproc
.size main, .-main

.section .text.dead,"ax",@progbits
.globl dead
.type dead,@function
dead:
.cfi_startproc
  jr $ra
.cfi_endproc
.size dead, .-dead

.section .text.foo,"ax",@progbits
.globl foo
.type foo,@function
foo:
.cfi_startproc
  jr $ra
.cfi_endproc
.size foo, .-foo
