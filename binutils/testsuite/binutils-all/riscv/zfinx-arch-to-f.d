#as: -march=rv64i_zfinx -mabi=lp64 -march-attr
#source: zfinx-file.s RUN_OBJCOPY
#objcopy_objects: --strip-all
#objdump: -d -M arch=rv64if

.*: +file format .*

Disassembly of section \.text:

0+ <\.text>:
[ \t]+0:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+fa0,fa1,fa2
