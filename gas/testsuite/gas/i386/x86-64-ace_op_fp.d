#objdump: -dw
#name: x86_64 ACE_OP_FP16/32/64 insns

.*: +file format .*

Disassembly of section \.text:

0+ <_start>:
[ 	]*[a-f0-9]+:[ 	]*62 92 1f 40 5c f5[ 	]*top2phps %zmm28,%zmm29,%tmm6
[ 	]*[a-f0-9]+:[ 	]*62 92 1c 40 48 f5[ 	]*top1ps %zmm28,%zmm29,%tmm6
[ 	]*[a-f0-9]+:[ 	]*62 92 1c 10 48 dd[ 	]*top1ps \{rn-sae\},%zmm28,%zmm29,%tmm3
[ 	]*[a-f0-9]+:[ 	]*62 92 9f 40 48 f2[ 	]*top1pd %zmm28,%zmm26,%tmm6
[ 	]*[a-f0-9]+:[ 	]*62 92 9f 10 48 da[ 	]*top1pd \{rn-sae\},%zmm28,%zmm26,%tmm3
#pass
