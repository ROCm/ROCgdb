#objdump: -dw -Mintel
#name: x86_64 ACEv2 insns (Intel disassembly)
#source: x86-64-ace_v2.s

.*: +file format .*

Disassembly of section \.text:

#...
[a-f0-9]+ <_intel>:
[ 	]*[a-f0-9]+:[ 	]*62 93 1e 40 8f f5 7b[ 	]*top4mxbsups tmm6,zmm29,zmm28,0x7b
[ 	]*[a-f0-9]+:[ 	]*62 93 1d 40 8f dd 7b[ 	]*top4mxbusps tmm3,zmm29,zmm28,0x7b
[ 	]*[a-f0-9]+:[ 	]*62 93 1c 40 8f f5 7b[ 	]*top4mxbuups tmm6,zmm29,zmm28,0x7b
[ 	]*[a-f0-9]+:[ 	]*62 93 1e 40 8c dd 7b[ 	]*top8fmxbf4ps tmm3,zmm29,zmm28,0x7b
[ 	]*[a-f0-9]+:[ 	]*62 93 1f 40 8e f5 7b[ 	]*top8fmxnssps tmm6,zmm29,zmm28,0x7b
[ 	]*[a-f0-9]+:[ 	]*62 93 1e 40 8e dd 7b[ 	]*top8fmxnsups tmm3,zmm29,zmm28,0x7b
[ 	]*[a-f0-9]+:[ 	]*62 93 1d 40 8e f5 7b[ 	]*top8fmxnusps tmm6,zmm29,zmm28,0x7b
[ 	]*[a-f0-9]+:[ 	]*62 93 1c 40 8e dd 7b[ 	]*top8fmxnuups tmm3,zmm29,zmm28,0x7b
#pass
