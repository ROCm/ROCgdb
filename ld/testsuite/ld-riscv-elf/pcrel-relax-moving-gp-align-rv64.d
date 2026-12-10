#source: pcrel-relax-moving-gp.s
#as: -march=rv64i -mabi=lp64 --defsym align_text=1
#ld: -melf64lriscv --relax --relax-gp -Tpcrel-relax-moving-gp.ld --defsym '__global_pointer$=0x90000000+SIZEOF(.text)'
#error: .*relocation truncated to fit: R_RISCV_PCREL_HI20 against undefined symbol `weak_sym'

# Keep HI and report the original PC-relative overflow.
