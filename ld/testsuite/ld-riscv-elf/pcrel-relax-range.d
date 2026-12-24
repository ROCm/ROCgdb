#name: RISC-V PC-relative relaxation range checks
#source: pcrel-relax-range.s
#as:
#ld: --relax --relax-gp -Tpcrel-relax-range.ld
#objdump: -d -Mno-aliases

#...
[0-9a-f]+ <_start>:
.*[ \t]lw[ \t]+a0,0\(zero\).*
.*[ \t]lw[ \t]+a1,4\(zero\).*
.*[ \t]sw[ \t]+a1,8\(zero\).*
.*[ \t]jalr[ \t]+zero,0\(ra\)

[0-9a-f]+ <weak_hi_addend>:
.*[ \t]auipc[ \t]+t0,0x[0-9a-f]+
.*[ \t]lw[ \t]+a0,-?[0-9]+\(t0\).*
.*[ \t]jalr[ \t]+zero,0\(ra\)

[0-9a-f]+ <weak_negative_hi_addend>:
.*[ \t]auipc[ \t]+t0,0x[0-9a-f]+
.*[ \t]lw[ \t]+a0,-?[0-9]+\(t0\).*
.*[ \t]jalr[ \t]+zero,0\(ra\)

[0-9a-f]+ <weak_x0_boundaries>:
.*[ \t]lw[ \t]+a0,-2048\(zero\).*
.*[ \t]sw[ \t]+a0,-2044\(zero\).*
.*[ \t]addi[ \t]+a1,zero,2047
.*[ \t]jalr[ \t]+zero,0\(ra\)
#pass
