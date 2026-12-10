#source: pcrel-relax-fixed-gp.s
#source: pcrel-relax-fixed-gp.s --defsym symbols_only=1
#as: --defsym gp_value=0x20000 --defsym range_check=1
#ld: --relax --relax-gp -Tpcrel-relax-range.ld
#objdump: -d -Mno-aliases

#...
[0-9a-f]+ <_start>:
.*[ \t]addi[ \t]+a0,gp,0 # 20000 .*
.*[ \t]addi[ \t]+a1,gp,2047 # 207ff .*
.*[ \t]addi[ \t]+a2,gp,-2048 # 1f800 .*
.*[ \t]jalr[ \t]+zero,0\(ra\)

[0-9a-f]+ <weak_sized_label>:
.*[ \t]addi[ \t]+a0,gp,2040 # 207f8 .*
.*[ \t]jalr[ \t]+zero,0\(ra\)

[0-9a-f]+ <absolute_in_range>:
.*[ \t]lw[ \t]+a0,0\(gp\) # 20000 .*
.*[ \t]addi[ \t]+a1,gp,2047 # 207ff .*
.*[ \t]sw[ \t]+a2,-2048\(gp\) # 1f800 .*
.*[ \t]jalr[ \t]+zero,0\(ra\)

[0-9a-f]+ <section_target>:
.*[ \t]auipc[ \t]+t0,0x[0-9a-f]+
.*[ \t]addi[ \t]+a0,t0,-?[0-9]+.*
.*[ \t]jalr[ \t]+zero,0\(ra\)

[0-9a-f]+ <script_target>:
.*[ \t]auipc[ \t]+t0,0x[0-9a-f]+
.*[ \t]addi[ \t]+a0,t0,-?[0-9]+.*
.*[ \t]jalr[ \t]+zero,0\(ra\)

[0-9a-f]+ <fixed_out_of_range>:
.*[ \t]auipc[ \t]+t0,0x[0-9a-f]+
.*[ \t]addi[ \t]+a0,t0,-?[0-9]+.*
.*[ \t]auipc[ \t]+t1,0x[0-9a-f]+
.*[ \t]addi[ \t]+a1,t1,-?[0-9]+.*
.*[ \t]jalr[ \t]+zero,0\(ra\)

[0-9a-f]+ <absolute_out_of_range>:
.*[ \t]auipc[ \t]+t0,0x[0-9a-f]+
.*[ \t]lw[ \t]+a0,-?[0-9]+\(t0\).*
.*[ \t]auipc[ \t]+t1,0x[0-9a-f]+
.*[ \t]sw[ \t]+a1,-?[0-9]+\(t1\).*
.*[ \t]jalr[ \t]+zero,0\(ra\)

[0-9a-f]+ <weak_function_reserve>:
.*[ \t]addi[ \t]+a0,gp,2040 # 207f8 .*
.*[ \t]jalr[ \t]+zero,0\(ra\)
#pass
