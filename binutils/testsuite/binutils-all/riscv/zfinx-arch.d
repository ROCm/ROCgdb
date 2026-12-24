#as: -march=rv64if -mabi=lp64 -march-attr
#source: zfinx-file.s RUN_OBJCOPY
#objcopy_objects: --strip-all
#objdump: -d -M arch=rv64i_zfinx
# With the mapping symbols stripped, arch= overrides the file ISA.

.*: +file format .*

Disassembly of section \.text:

0+ <\.text>:
[ \t]+0:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+a0,a1,a2
