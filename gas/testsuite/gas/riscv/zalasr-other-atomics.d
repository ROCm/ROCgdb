#as: -march=rv64i_zaamo_zabha_zalasr_zalrsc
#source: zalasr-no-other-atomics.s
#objdump: -d

.*:[ \t]+file format .*

Disassembly of section .text:

0+ <.*>:
[ \t]+[0-9a-f]+:[ \t]+[0-9a-f]+[ \t]+amoadd.w[ \t]+a0,a1,\(a2\)
[ \t]+[0-9a-f]+:[ \t]+[0-9a-f]+[ \t]+lr.w[ \t]+a0,\(a2\)
[ \t]+[0-9a-f]+:[ \t]+[0-9a-f]+[ \t]+amoadd.b[ \t]+a0,a1,\(a2\)
