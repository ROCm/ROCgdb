#objdump: -dw -Mintel
#name: x86_64 ACE_OP_FP16/32/64 insns (Intel disassembly)
#source: x86-64-ace_op_fp.s

.*: +file format .*

Disassembly of section \.text:

#...
[a-f0-9]+ <_intel>:
[ 	]*[a-f0-9]+:[ 	]*62 92 1f 40 5c f5[ 	]*top2phps tmm6,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 92 1c 40 48 f5[ 	]*top1ps tmm6,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 92 1c 10 48 dd[ 	]*top1ps tmm3,zmm29,zmm28\{rn-sae\}
[ 	]*[a-f0-9]+:[ 	]*62 92 9f 40 48 f2[ 	]*top1pd tmm6,zmm26,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 92 9f 10 48 da[ 	]*top1pd tmm3,zmm26,zmm28\{rn-sae\}
#pass
