#objdump: -dw -Mintel
#name: i386 AVX10.3 VPINTERLEAVE insns (Intel disassembly)
#source: avx10_3-vpinterleave.s

.*: +file format .*

Disassembly of section \.text:

#...
[a-f0-9]+ <_intel>:
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 68 f4[ 	]*vpinterleavehb xmm6,xmm5,xmm4
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 68 f4[ 	]*vpinterleavehb ymm6,ymm5,ymm4
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 68 f4[ 	]*vpinterleavehb zmm6,zmm5,zmm4
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 0f 68 b4 f4 00 00 00 10[ 	]*vpinterleavehb xmm6\{k7\},xmm5,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 68 31[ 	]*vpinterleavehb xmm6,xmm5,XMMWORD PTR \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 68 71 7f[ 	]*vpinterleavehb xmm6,xmm5,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 8f 68 72 80[ 	]*vpinterleavehb xmm6\{k7\}\{z\},xmm5,XMMWORD PTR \[edx-0x800\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 2f 68 b4 f4 00 00 00 10[ 	]*vpinterleavehb ymm6\{k7\},ymm5,YMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 68 31[ 	]*vpinterleavehb ymm6,ymm5,YMMWORD PTR \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 68 71 7f[ 	]*vpinterleavehb ymm6,ymm5,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 af 68 72 80[ 	]*vpinterleavehb ymm6\{k7\}\{z\},ymm5,YMMWORD PTR \[edx-0x1000\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 4f 68 b4 f4 00 00 00 10[ 	]*vpinterleavehb zmm6\{k7\},zmm5,ZMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 68 31[ 	]*vpinterleavehb zmm6,zmm5,ZMMWORD PTR \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 68 71 7f[ 	]*vpinterleavehb zmm6,zmm5,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 cf 68 72 80[ 	]*vpinterleavehb zmm6\{k7\}\{z\},zmm5,ZMMWORD PTR \[edx-0x2000\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 69 f4[ 	]*vpinterleavehw xmm6,xmm5,xmm4
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 69 f4[ 	]*vpinterleavehw ymm6,ymm5,ymm4
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 69 f4[ 	]*vpinterleavehw zmm6,zmm5,zmm4
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 0f 69 b4 f4 00 00 00 10[ 	]*vpinterleavehw xmm6\{k7\},xmm5,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 69 31[ 	]*vpinterleavehw xmm6,xmm5,XMMWORD PTR \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 69 71 7f[ 	]*vpinterleavehw xmm6,xmm5,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 8f 69 72 80[ 	]*vpinterleavehw xmm6\{k7\}\{z\},xmm5,XMMWORD PTR \[edx-0x800\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 2f 69 b4 f4 00 00 00 10[ 	]*vpinterleavehw ymm6\{k7\},ymm5,YMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 69 31[ 	]*vpinterleavehw ymm6,ymm5,YMMWORD PTR \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 69 71 7f[ 	]*vpinterleavehw ymm6,ymm5,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 af 69 72 80[ 	]*vpinterleavehw ymm6\{k7\}\{z\},ymm5,YMMWORD PTR \[edx-0x1000\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 4f 69 b4 f4 00 00 00 10[ 	]*vpinterleavehw zmm6\{k7\},zmm5,ZMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 69 31[ 	]*vpinterleavehw zmm6,zmm5,ZMMWORD PTR \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 69 71 7f[ 	]*vpinterleavehw zmm6,zmm5,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 cf 69 72 80[ 	]*vpinterleavehw zmm6\{k7\}\{z\},zmm5,ZMMWORD PTR \[edx-0x2000\]
#pass
