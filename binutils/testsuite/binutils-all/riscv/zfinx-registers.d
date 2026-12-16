#as: -march=rv64if -mabi=lp64
#objdump: -d

.*: +file format .*

Disassembly of section \.text:

0+ <\.text>:
[ \t]+0:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+fa0,fa1,fa2
[ \t]+4:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+a0,a1,a2
[ \t]+8:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+fa0,fa1,fa2
[ \t]+c:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+fa0,fa1,fa2
