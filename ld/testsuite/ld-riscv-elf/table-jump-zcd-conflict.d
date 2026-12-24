#source: table-jump-zcd-conflict.s
#as: -march=rv64i -mno-arch-attr
#ld: -m[riscv_choose_lp64_emul] -Ttable-jump.ld --relax-tbljal
#error_output: attr-merge-arch-failed-05.l
