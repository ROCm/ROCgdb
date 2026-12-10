#source: pcrel-relax-fixed-gp.s
#source: pcrel-relax-fixed-gp.s --defsym symbols_only=1
#as: -march=rv64i -mabi=lp64
#ld: -melf64lriscv --relax --relax-gp -Tpcrel-relax-range.ld
#objdump: -d -Mno-aliases

# RV64 needs GP relaxation to reach 0x90000000 from .text.
#...
[0-9a-f]+ <_start>:
.*[ \t]addi[ \t]+a0,gp,0 # 90000000 .*
#pass
