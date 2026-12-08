#objdump: -dw
#name: x86_64 ACEv2 insns

.*: +file format .*

Disassembly of section \.text:

0+ <_start>:
[ 	]*[a-f0-9]+:[ 	]*62 93 1e 40 8f f5 7b[ 	]*top4mxbsups \$0x7b,%zmm28,%zmm29,%tmm6
[ 	]*[a-f0-9]+:[ 	]*62 93 1d 40 8f dd 7b[ 	]*top4mxbusps \$0x7b,%zmm28,%zmm29,%tmm3
[ 	]*[a-f0-9]+:[ 	]*62 93 1c 40 8f f5 7b[ 	]*top4mxbuups \$0x7b,%zmm28,%zmm29,%tmm6
[ 	]*[a-f0-9]+:[ 	]*62 93 1e 40 8c dd 7b[ 	]*top8fmxbf4ps \$0x7b,%zmm28,%zmm29,%tmm3
[ 	]*[a-f0-9]+:[ 	]*62 93 1f 40 8e f5 7b[ 	]*top8fmxnssps \$0x7b,%zmm28,%zmm29,%tmm6
[ 	]*[a-f0-9]+:[ 	]*62 93 1e 40 8e dd 7b[ 	]*top8fmxnsups \$0x7b,%zmm28,%zmm29,%tmm3
[ 	]*[a-f0-9]+:[ 	]*62 93 1d 40 8e f5 7b[ 	]*top8fmxnusps \$0x7b,%zmm28,%zmm29,%tmm6
[ 	]*[a-f0-9]+:[ 	]*62 93 1c 40 8e dd 7b[ 	]*top8fmxnuups \$0x7b,%zmm28,%zmm29,%tmm3
#pass
