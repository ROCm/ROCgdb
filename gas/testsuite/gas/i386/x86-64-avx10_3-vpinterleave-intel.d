#objdump: -dw -Mintel
#name: x86_64 AVX10.3 VPINTERLEAVE insns (Intel disassembly)
#source: x86-64-avx10_3-vpinterleave.s

.*: +file format .*

Disassembly of section \.text:

#...
[a-f0-9]+ <_intel>:
[ 	]*[a-f0-9]+:[ 	]*62 06 15 00 68 f4[ 	]*vpinterleavehb xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 06 15 20 68 f4[ 	]*vpinterleavehb ymm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 06 15 40 68 f4[ 	]*vpinterleavehb zmm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 26 15 07 68 b4 f5 00 00 00 10[ 	]*vpinterleavehb xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 46 15 00 68 31[ 	]*vpinterleavehb xmm30,xmm29,XMMWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 00 68 71 7f[ 	]*vpinterleavehb xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 87 68 72 80[ 	]*vpinterleavehb xmm30\{k7\}\{z\},xmm29,XMMWORD PTR \[rdx-0x800\]
[ 	]*[a-f0-9]+:[ 	]*62 26 15 27 68 b4 f5 00 00 00 10[ 	]*vpinterleavehb ymm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 46 15 20 68 31[ 	]*vpinterleavehb ymm30,ymm29,YMMWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 20 68 71 7f[ 	]*vpinterleavehb ymm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 a7 68 72 80[ 	]*vpinterleavehb ymm30\{k7\}\{z\},ymm29,YMMWORD PTR \[rdx-0x1000\]
[ 	]*[a-f0-9]+:[ 	]*62 26 15 47 68 b4 f5 00 00 00 10[ 	]*vpinterleavehb zmm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 46 15 40 68 31[ 	]*vpinterleavehb zmm30,zmm29,ZMMWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 40 68 71 7f[ 	]*vpinterleavehb zmm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 c7 68 72 80[ 	]*vpinterleavehb zmm30\{k7\}\{z\},zmm29,ZMMWORD PTR \[rdx-0x2000\]
[ 	]*[a-f0-9]+:[ 	]*62 06 15 00 69 f4[ 	]*vpinterleavehw xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 06 15 20 69 f4[ 	]*vpinterleavehw ymm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 06 15 40 69 f4[ 	]*vpinterleavehw zmm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 26 15 07 69 b4 f5 00 00 00 10[ 	]*vpinterleavehw xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 46 15 00 69 31[ 	]*vpinterleavehw xmm30,xmm29,XMMWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 00 69 71 7f[ 	]*vpinterleavehw xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 87 69 72 80[ 	]*vpinterleavehw xmm30\{k7\}\{z\},xmm29,XMMWORD PTR \[rdx-0x800\]
[ 	]*[a-f0-9]+:[ 	]*62 26 15 27 69 b4 f5 00 00 00 10[ 	]*vpinterleavehw ymm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 46 15 20 69 31[ 	]*vpinterleavehw ymm30,ymm29,YMMWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 20 69 71 7f[ 	]*vpinterleavehw ymm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 a7 69 72 80[ 	]*vpinterleavehw ymm30\{k7\}\{z\},ymm29,YMMWORD PTR \[rdx-0x1000\]
[ 	]*[a-f0-9]+:[ 	]*62 26 15 47 69 b4 f5 00 00 00 10[ 	]*vpinterleavehw zmm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 46 15 40 69 31[ 	]*vpinterleavehw zmm30,zmm29,ZMMWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 40 69 71 7f[ 	]*vpinterleavehw zmm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 66 15 c7 69 72 80[ 	]*vpinterleavehw zmm30\{k7\}\{z\},zmm29,ZMMWORD PTR \[rdx-0x2000\]
#pass
