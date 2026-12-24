#source: pcrel-relax-fixed-gp.s
#source: pcrel-relax-fixed-gp.s --defsym symbols_only=1
#as: --defsym gp_value=0x20000
#ld: --relax --relax-gp -Tpcrel-relax-range.ld --defsym '__global_pointer$=ADDR(.text)+0x10000'
#objdump: -d -Mno-aliases

# A script can define an absolute GP whose value depends on the layout.
#...
[0-9a-f]+ <_start>:
.*[ \t]auipc[ \t]+t0,0x[0-9a-f]+
.*[ \t]addi[ \t]+a0,t0,-?[0-9]+.*
#...
[0-9a-f]+ <absolute_in_range>:
.*[ \t]auipc[ \t]+t0,0x[0-9a-f]+
.*[ \t]lw[ \t]+a0,-?[0-9]+\(t0\).*
#pass
