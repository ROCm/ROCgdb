#as: -mabi=lp64 -march-attr
#source: zfinx-registers.s -march=rv64if RUN_OBJCOPY
#source: zfinx-file.s -march=rv64i_zfinx RUN_OBJCOPY
#objcopy_objects: --strip-all
# run_dump_test appends the first object.  Put the Zfinx object before it.
#objdump: -d --stop-address=4 tmpdir/zfinx-file.o

.*zfinx-file\.o: +file format .*

Disassembly of section \.text:

0+ <\.text>:
[ \t]+0:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+a0,a1,a2

.*zfinx-registers\.o: +file format .*

Disassembly of section \.text:

0+ <\.text>:
[ \t]+0:[ \t]+00c5f553[ \t]+fadd\.s[ \t]+fa0,fa1,fa2
