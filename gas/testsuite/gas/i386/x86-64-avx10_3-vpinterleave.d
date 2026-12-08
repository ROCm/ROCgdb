#objdump: -dw
#name: x86_64 AVX10.3 VPINTERLEAVE insns

.*: +file format .*

Disassembly of section \.text:

0+ <_start>:
[ 	]*[a-f0-9]+:[ 	]*62 06 15 00 68 f4[ 	]*vpinterleavehb %xmm28,%xmm29,%xmm30
[ 	]*[a-f0-9]+:[ 	]*62 06 15 20 68 f4[ 	]*vpinterleavehb %ymm28,%ymm29,%ymm30
[ 	]*[a-f0-9]+:[ 	]*62 06 15 40 68 f4[ 	]*vpinterleavehb %zmm28,%zmm29,%zmm30
[ 	]*[a-f0-9]+:[ 	]*62 26 15 07 68 b4 f5 00 00 00 10[ 	]*vpinterleavehb 0x10000000\(%rbp,%r14,8\),%xmm29,%xmm30\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 46 15 00 68 31[ 	]*vpinterleavehb \(%r9\),%xmm29,%xmm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 00 68 71 7f[ 	]*vpinterleavehb 0x7f0\(%rcx\),%xmm29,%xmm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 87 68 72 80[ 	]*vpinterleavehb -0x800\(%rdx\),%xmm29,%xmm30\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 26 15 27 68 b4 f5 00 00 00 10[ 	]*vpinterleavehb 0x10000000\(%rbp,%r14,8\),%ymm29,%ymm30\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 46 15 20 68 31[ 	]*vpinterleavehb \(%r9\),%ymm29,%ymm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 20 68 71 7f[ 	]*vpinterleavehb 0xfe0\(%rcx\),%ymm29,%ymm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 a7 68 72 80[ 	]*vpinterleavehb -0x1000\(%rdx\),%ymm29,%ymm30\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 26 15 47 68 b4 f5 00 00 00 10[ 	]*vpinterleavehb 0x10000000\(%rbp,%r14,8\),%zmm29,%zmm30\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 46 15 40 68 31[ 	]*vpinterleavehb \(%r9\),%zmm29,%zmm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 40 68 71 7f[ 	]*vpinterleavehb 0x1fc0\(%rcx\),%zmm29,%zmm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 c7 68 72 80[ 	]*vpinterleavehb -0x2000\(%rdx\),%zmm29,%zmm30\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 06 15 00 69 f4[ 	]*vpinterleavehw %xmm28,%xmm29,%xmm30
[ 	]*[a-f0-9]+:[ 	]*62 06 15 20 69 f4[ 	]*vpinterleavehw %ymm28,%ymm29,%ymm30
[ 	]*[a-f0-9]+:[ 	]*62 06 15 40 69 f4[ 	]*vpinterleavehw %zmm28,%zmm29,%zmm30
[ 	]*[a-f0-9]+:[ 	]*62 26 15 07 69 b4 f5 00 00 00 10[ 	]*vpinterleavehw 0x10000000\(%rbp,%r14,8\),%xmm29,%xmm30\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 46 15 00 69 31[ 	]*vpinterleavehw \(%r9\),%xmm29,%xmm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 00 69 71 7f[ 	]*vpinterleavehw 0x7f0\(%rcx\),%xmm29,%xmm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 87 69 72 80[ 	]*vpinterleavehw -0x800\(%rdx\),%xmm29,%xmm30\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 26 15 27 69 b4 f5 00 00 00 10[ 	]*vpinterleavehw 0x10000000\(%rbp,%r14,8\),%ymm29,%ymm30\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 46 15 20 69 31[ 	]*vpinterleavehw \(%r9\),%ymm29,%ymm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 20 69 71 7f[ 	]*vpinterleavehw 0xfe0\(%rcx\),%ymm29,%ymm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 a7 69 72 80[ 	]*vpinterleavehw -0x1000\(%rdx\),%ymm29,%ymm30\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 26 15 47 69 b4 f5 00 00 00 10[ 	]*vpinterleavehw 0x10000000\(%rbp,%r14,8\),%zmm29,%zmm30\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 46 15 40 69 31[ 	]*vpinterleavehw \(%r9\),%zmm29,%zmm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 40 69 71 7f[ 	]*vpinterleavehw 0x1fc0\(%rcx\),%zmm29,%zmm30
[ 	]*[a-f0-9]+:[ 	]*62 66 15 c7 69 72 80[ 	]*vpinterleavehw -0x2000\(%rdx\),%zmm29,%zmm30\{%k7\}\{z\}
#pass
