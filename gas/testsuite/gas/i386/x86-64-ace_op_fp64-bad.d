#objdump: -drw
#name: x86_64 Illegal ACE_OP_FP64 insns

.*: +file format .*


Disassembly of section \.text:

0+ <\.text>:
[ 	]*[a-f0-9]+:[ 	]*62 f2 ef 48 48 c9[ 	]*top1pd %zmm2,\(bad\),%tmm1
#pass
