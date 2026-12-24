#source: zfinx-registers.s
#as: -march=rv64if -mabi=lp64
#objdump: -d -M numeric,arch=rv64i_zfinx

.*: +file format .*

Disassembly of section \.text:

0+ <\.text>:
[ \t]+0:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+f10,f11,f12
[ \t]+4:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+x10,x11,x12
[ \t]+8:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+f10,f11,f12
[ \t]+c:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+x10,x11,x12
