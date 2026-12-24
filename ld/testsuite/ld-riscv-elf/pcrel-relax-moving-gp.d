#source: pcrel-relax-moving-gp.s
#as:
#ld: --relax --relax-gp --no-warn-rwx-segments -Tpcrel-relax-moving-gp.ld
#objdump: -d -Mno-aliases

#...
[0-9a-f]+ <_start>:
.*[ \t]auipc[ \t]+t0,0x1
.*[ \t]addi[ \t]+a0,t0,-2036 # 1080c .*
.*[ \t]jal[ \t]+ra,1000c <callee>

[0-9a-f]+ <callee>:
.*[ \t]jalr[ \t]+zero,0\(ra\)
#pass
