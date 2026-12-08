#objdump: -dw -Mintel
#name: x86_64 AVX10.3 INT4-FP4 insns (Intel disassembly)
#source: x86-64-avx10_3-int4-fp4.s

.*: +file format .*

Disassembly of section \.text:

#...
[a-f0-9]+ <_intel>:
[ 	]*[a-f0-9]+:[ 	]*62 05 97 00 76 f4[ 	]*vcvt2bf162bf4s xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 20 76 f4[ 	]*vcvt2bf162bf4s xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 40 76 f4[ 	]*vcvt2bf162bf4s ymm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 97 00 76 b4 f5 00 00 00 10[ 	]*vcvt2bf162bf4s xmm30,xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 10 76 31[ 	]*vcvt2bf162bf4s xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 00 76 71 7f[ 	]*vcvt2bf162bf4s xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 10 76 72 80[ 	]*vcvt2bf162bf4s xmm30,xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 20 76 b4 f5 00 00 00 10[ 	]*vcvt2bf162bf4s xmm30,ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 30 76 31[ 	]*vcvt2bf162bf4s xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 20 76 71 7f[ 	]*vcvt2bf162bf4s xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 30 76 72 80[ 	]*vcvt2bf162bf4s xmm30,ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 40 76 b4 f5 00 00 00 10[ 	]*vcvt2bf162bf4s ymm30,zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 50 76 31[ 	]*vcvt2bf162bf4s ymm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 40 76 71 7f[ 	]*vcvt2bf162bf4s ymm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 50 76 72 80[ 	]*vcvt2bf162bf4s ymm30,zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 08 76 f5[ 	]*vcvtbf162bf4s xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 28 76 f5[ 	]*vcvtbf162bf4s xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 48 76 f5[ 	]*vcvtbf162bf4s xmm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 08 76 b4 f5 00 00 00 10[ 	]*vcvtbf162bf4s xmm30,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 18 76 31[ 	]*vcvtbf162bf4s xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 08 76 71 7f[ 	]*vcvtbf162bf4s xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 18 76 72 80[ 	]*vcvtbf162bf4s xmm30,WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 38 76 31[ 	]*vcvtbf162bf4s xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 28 76 71 7f[ 	]*vcvtbf162bf4s xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 38 76 72 80[ 	]*vcvtbf162bf4s xmm30,WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 58 76 31[ 	]*vcvtbf162bf4s xmm30,WORD BCST \[r9\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 48 76 71 7f[ 	]*vcvtbf162bf4s xmm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 58 76 72 80[ 	]*vcvtbf162bf4s xmm30,WORD BCST \[rdx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 05 97 00 77 f4[ 	]*vcvt2bf162sns xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 20 77 f4[ 	]*vcvt2bf162sns xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 40 77 f4[ 	]*vcvt2bf162sns ymm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 97 00 77 b4 f5 00 00 00 10[ 	]*vcvt2bf162sns xmm30,xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 10 77 31[ 	]*vcvt2bf162sns xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 00 77 71 7f[ 	]*vcvt2bf162sns xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 10 77 72 80[ 	]*vcvt2bf162sns xmm30,xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 20 77 b4 f5 00 00 00 10[ 	]*vcvt2bf162sns xmm30,ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 30 77 31[ 	]*vcvt2bf162sns xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 20 77 71 7f[ 	]*vcvt2bf162sns xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 30 77 72 80[ 	]*vcvt2bf162sns xmm30,ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 40 77 b4 f5 00 00 00 10[ 	]*vcvt2bf162sns ymm30,zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 50 77 31[ 	]*vcvt2bf162sns ymm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 40 77 71 7f[ 	]*vcvt2bf162sns ymm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 50 77 72 80[ 	]*vcvt2bf162sns ymm30,zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 08 77 f5[ 	]*vcvtbf162sns xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 28 77 f5[ 	]*vcvtbf162sns xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 48 77 f5[ 	]*vcvtbf162sns xmm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 08 77 b4 f5 00 00 00 10[ 	]*vcvtbf162sns xmm30,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 18 77 31[ 	]*vcvtbf162sns xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 08 77 71 7f[ 	]*vcvtbf162sns xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 18 77 72 80[ 	]*vcvtbf162sns xmm30,WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 38 77 31[ 	]*vcvtbf162sns xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 28 77 71 7f[ 	]*vcvtbf162sns xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 38 77 72 80[ 	]*vcvtbf162sns xmm30,WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 58 77 31[ 	]*vcvtbf162sns xmm30,WORD BCST \[r9\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 48 77 71 7f[ 	]*vcvtbf162sns xmm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 58 77 72 80[ 	]*vcvtbf162sns xmm30,WORD BCST \[rdx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 05 97 00 75 f4[ 	]*vcvt2bf162uns xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 20 75 f4[ 	]*vcvt2bf162uns xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 40 75 f4[ 	]*vcvt2bf162uns ymm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 97 00 75 b4 f5 00 00 00 10[ 	]*vcvt2bf162uns xmm30,xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 10 75 31[ 	]*vcvt2bf162uns xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 00 75 71 7f[ 	]*vcvt2bf162uns xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 10 75 72 80[ 	]*vcvt2bf162uns xmm30,xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 20 75 b4 f5 00 00 00 10[ 	]*vcvt2bf162uns xmm30,ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 30 75 31[ 	]*vcvt2bf162uns xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 20 75 71 7f[ 	]*vcvt2bf162uns xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 30 75 72 80[ 	]*vcvt2bf162uns xmm30,ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 40 75 b4 f5 00 00 00 10[ 	]*vcvt2bf162uns ymm30,zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 50 75 31[ 	]*vcvt2bf162uns ymm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 40 75 71 7f[ 	]*vcvt2bf162uns ymm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 50 75 72 80[ 	]*vcvt2bf162uns ymm30,zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 08 75 f5[ 	]*vcvtbf162uns xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 28 75 f5[ 	]*vcvtbf162uns xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 48 75 f5[ 	]*vcvtbf162uns xmm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 08 75 b4 f5 00 00 00 10[ 	]*vcvtbf162uns xmm30,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 18 75 31[ 	]*vcvtbf162uns xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 08 75 71 7f[ 	]*vcvtbf162uns xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 18 75 72 80[ 	]*vcvtbf162uns xmm30,WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 38 75 31[ 	]*vcvtbf162uns xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 28 75 71 7f[ 	]*vcvtbf162uns xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 38 75 72 80[ 	]*vcvtbf162uns xmm30,WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 58 75 31[ 	]*vcvtbf162uns xmm30,WORD BCST \[r9\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 48 75 71 7f[ 	]*vcvtbf162uns xmm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 58 75 72 80[ 	]*vcvtbf162uns xmm30,WORD BCST \[rdx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 05 94 00 76 f4[ 	]*vcvtbiasbf162bf4s xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 94 20 76 f4[ 	]*vcvtbiasbf162bf4s xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 94 40 76 f4[ 	]*vcvtbiasbf162bf4s xmm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 94 00 76 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162bf4s xmm30,xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 10 76 31[ 	]*vcvtbiasbf162bf4s xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 00 76 71 7f[ 	]*vcvtbiasbf162bf4s xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 10 76 72 80[ 	]*vcvtbiasbf162bf4s xmm30,xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 94 20 76 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162bf4s xmm30,ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 30 76 31[ 	]*vcvtbiasbf162bf4s xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 20 76 71 7f[ 	]*vcvtbiasbf162bf4s xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 30 76 72 80[ 	]*vcvtbiasbf162bf4s xmm30,ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 94 40 76 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162bf4s xmm30,zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 50 76 31[ 	]*vcvtbiasbf162bf4s xmm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 40 76 71 7f[ 	]*vcvtbiasbf162bf4s xmm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 50 76 72 80[ 	]*vcvtbiasbf162bf4s xmm30,zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 17 00 76 f4[ 	]*vcvt2ph2bf4s xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 17 20 76 f4[ 	]*vcvt2ph2bf4s xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 17 40 76 f4[ 	]*vcvt2ph2bf4s ymm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 17 00 76 b4 f5 00 00 00 10[ 	]*vcvt2ph2bf4s xmm30,xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 17 10 76 31[ 	]*vcvt2ph2bf4s xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 00 76 71 7f[ 	]*vcvt2ph2bf4s xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 10 76 72 80[ 	]*vcvt2ph2bf4s xmm30,xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 17 20 76 b4 f5 00 00 00 10[ 	]*vcvt2ph2bf4s xmm30,ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 17 30 76 31[ 	]*vcvt2ph2bf4s xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 20 76 71 7f[ 	]*vcvt2ph2bf4s xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 30 76 72 80[ 	]*vcvt2ph2bf4s xmm30,ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 17 40 76 b4 f5 00 00 00 10[ 	]*vcvt2ph2bf4s ymm30,zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 17 50 76 31[ 	]*vcvt2ph2bf4s ymm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 40 76 71 7f[ 	]*vcvt2ph2bf4s ymm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 50 76 72 80[ 	]*vcvt2ph2bf4s ymm30,zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 7e 08 76 f5[ 	]*vcvtph2bf4s xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 7e 28 76 f5[ 	]*vcvtph2bf4s xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 7e 48 76 f5[ 	]*vcvtph2bf4s xmm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 7e 08 76 b4 f5 00 00 00 10[ 	]*vcvtph2bf4s xmm30,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 7e 18 76 31[ 	]*vcvtph2bf4s xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 08 76 71 7f[ 	]*vcvtph2bf4s xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 18 76 72 80[ 	]*vcvtph2bf4s xmm30,WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 7e 38 76 31[ 	]*vcvtph2bf4s xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 28 76 71 7f[ 	]*vcvtph2bf4s xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 38 76 72 80[ 	]*vcvtph2bf4s xmm30,WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 45 7e 58 76 31[ 	]*vcvtph2bf4s xmm30,WORD BCST \[r9\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 48 76 71 7f[ 	]*vcvtph2bf4s xmm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 58 76 72 80[ 	]*vcvtph2bf4s xmm30,WORD BCST \[rdx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 05 17 00 77 f4[ 	]*vcvt2ph2sns xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 17 20 77 f4[ 	]*vcvt2ph2sns xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 17 40 77 f4[ 	]*vcvt2ph2sns ymm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 17 00 77 b4 f5 00 00 00 10[ 	]*vcvt2ph2sns xmm30,xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 17 10 77 31[ 	]*vcvt2ph2sns xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 00 77 71 7f[ 	]*vcvt2ph2sns xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 10 77 72 80[ 	]*vcvt2ph2sns xmm30,xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 17 20 77 b4 f5 00 00 00 10[ 	]*vcvt2ph2sns xmm30,ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 17 30 77 31[ 	]*vcvt2ph2sns xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 20 77 71 7f[ 	]*vcvt2ph2sns xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 30 77 72 80[ 	]*vcvt2ph2sns xmm30,ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 17 40 77 b4 f5 00 00 00 10[ 	]*vcvt2ph2sns ymm30,zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 17 50 77 31[ 	]*vcvt2ph2sns ymm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 40 77 71 7f[ 	]*vcvt2ph2sns ymm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 50 77 72 80[ 	]*vcvt2ph2sns ymm30,zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 7e 08 77 f5[ 	]*vcvtph2sns xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 7e 28 77 f5[ 	]*vcvtph2sns xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 7e 48 77 f5[ 	]*vcvtph2sns xmm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 7e 08 77 b4 f5 00 00 00 10[ 	]*vcvtph2sns xmm30,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 7e 18 77 31[ 	]*vcvtph2sns xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 08 77 71 7f[ 	]*vcvtph2sns xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 18 77 72 80[ 	]*vcvtph2sns xmm30,WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 7e 38 77 31[ 	]*vcvtph2sns xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 28 77 71 7f[ 	]*vcvtph2sns xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 38 77 72 80[ 	]*vcvtph2sns xmm30,WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 45 7e 58 77 31[ 	]*vcvtph2sns xmm30,WORD BCST \[r9\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 48 77 71 7f[ 	]*vcvtph2sns xmm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 58 77 72 80[ 	]*vcvtph2sns xmm30,WORD BCST \[rdx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 05 17 00 75 f4[ 	]*vcvt2ph2uns xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 17 20 75 f4[ 	]*vcvt2ph2uns xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 17 40 75 f4[ 	]*vcvt2ph2uns ymm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 17 00 75 b4 f5 00 00 00 10[ 	]*vcvt2ph2uns xmm30,xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 17 10 75 31[ 	]*vcvt2ph2uns xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 00 75 71 7f[ 	]*vcvt2ph2uns xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 10 75 72 80[ 	]*vcvt2ph2uns xmm30,xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 17 20 75 b4 f5 00 00 00 10[ 	]*vcvt2ph2uns xmm30,ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 17 30 75 31[ 	]*vcvt2ph2uns xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 20 75 71 7f[ 	]*vcvt2ph2uns xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 30 75 72 80[ 	]*vcvt2ph2uns xmm30,ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 17 40 75 b4 f5 00 00 00 10[ 	]*vcvt2ph2uns ymm30,zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 17 50 75 31[ 	]*vcvt2ph2uns ymm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 40 75 71 7f[ 	]*vcvt2ph2uns ymm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 17 50 75 72 80[ 	]*vcvt2ph2uns ymm30,zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 7e 08 75 f5[ 	]*vcvtph2uns xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 7e 28 75 f5[ 	]*vcvtph2uns xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 7e 48 75 f5[ 	]*vcvtph2uns xmm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 7e 08 75 b4 f5 00 00 00 10[ 	]*vcvtph2uns xmm30,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 7e 18 75 31[ 	]*vcvtph2uns xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 08 75 71 7f[ 	]*vcvtph2uns xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 18 75 72 80[ 	]*vcvtph2uns xmm30,WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 7e 38 75 31[ 	]*vcvtph2uns xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 28 75 71 7f[ 	]*vcvtph2uns xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 38 75 72 80[ 	]*vcvtph2uns xmm30,WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 45 7e 58 75 31[ 	]*vcvtph2uns xmm30,WORD BCST \[r9\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 48 75 71 7f[ 	]*vcvtph2uns xmm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7e 58 75 72 80[ 	]*vcvtph2uns xmm30,WORD BCST \[rdx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 05 14 00 76 f4[ 	]*vcvtbiasph2bf4s xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 14 20 76 f4[ 	]*vcvtbiasph2bf4s xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 14 40 76 f4[ 	]*vcvtbiasph2bf4s xmm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 14 00 76 b4 f5 00 00 00 10[ 	]*vcvtbiasph2bf4s xmm30,xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 14 10 76 31[ 	]*vcvtbiasph2bf4s xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 14 00 76 71 7f[ 	]*vcvtbiasph2bf4s xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 14 10 76 72 80[ 	]*vcvtbiasph2bf4s xmm30,xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 14 20 76 b4 f5 00 00 00 10[ 	]*vcvtbiasph2bf4s xmm30,ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 14 30 76 31[ 	]*vcvtbiasph2bf4s xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 14 20 76 71 7f[ 	]*vcvtbiasph2bf4s xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 14 30 76 72 80[ 	]*vcvtbiasph2bf4s xmm30,ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 14 40 76 b4 f5 00 00 00 10[ 	]*vcvtbiasph2bf4s xmm30,zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 14 50 76 31[ 	]*vcvtbiasph2bf4s xmm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 14 40 76 71 7f[ 	]*vcvtbiasph2bf4s xmm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 14 50 76 72 80[ 	]*vcvtbiasph2bf4s xmm30,zmm29,WORD BCST \[rdx-0x100\]
#pass
