#objdump: -dw -Mintel
#name: i386 AVX10.3 INT4-FP4 insns (Intel disassembly)
#source: avx10_3-int4-fp4.s

.*: +file format .*

Disassembly of section \.text:

#...
[a-f0-9]+ <_intel>:
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 76 f4[ 	]*vcvt2bf162bf4s xmm6,xmm5,xmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 76 f4[ 	]*vcvt2bf162bf4s xmm6,ymm5,ymm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 76 f4[ 	]*vcvt2bf162bf4s ymm6,zmm5,zmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 76 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf4s xmm6,xmm5,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 76 31[ 	]*vcvt2bf162bf4s xmm6,xmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 76 71 7f[ 	]*vcvt2bf162bf4s xmm6,xmm5,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 76 72 80[ 	]*vcvt2bf162bf4s xmm6,xmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 76 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf4s xmm6,ymm5,YMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 76 31[ 	]*vcvt2bf162bf4s xmm6,ymm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 76 71 7f[ 	]*vcvt2bf162bf4s xmm6,ymm5,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 76 72 80[ 	]*vcvt2bf162bf4s xmm6,ymm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 76 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf4s ymm6,zmm5,ZMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 76 31[ 	]*vcvt2bf162bf4s ymm6,zmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 76 71 7f[ 	]*vcvt2bf162bf4s ymm6,zmm5,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 76 72 80[ 	]*vcvt2bf162bf4s ymm6,zmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 76 f5[ 	]*vcvtbf162bf4s xmm6,xmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 76 f5[ 	]*vcvtbf162bf4s xmm6,ymm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 76 f5[ 	]*vcvtbf162bf4s xmm6,zmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 76 b4 f4 00 00 00 10[ 	]*vcvtbf162bf4s xmm6,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 76 31[ 	]*vcvtbf162bf4s xmm6,WORD BCST \[ecx\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 76 71 7f[ 	]*vcvtbf162bf4s xmm6,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 76 72 80[ 	]*vcvtbf162bf4s xmm6,WORD BCST \[edx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 76 31[ 	]*vcvtbf162bf4s xmm6,WORD BCST \[ecx\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 76 71 7f[ 	]*vcvtbf162bf4s xmm6,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 76 72 80[ 	]*vcvtbf162bf4s xmm6,WORD BCST \[edx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 76 31[ 	]*vcvtbf162bf4s xmm6,WORD BCST \[ecx\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 76 71 7f[ 	]*vcvtbf162bf4s xmm6,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 76 72 80[ 	]*vcvtbf162bf4s xmm6,WORD BCST \[edx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 77 f4[ 	]*vcvt2bf162sns xmm6,xmm5,xmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 77 f4[ 	]*vcvt2bf162sns xmm6,ymm5,ymm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 77 f4[ 	]*vcvt2bf162sns ymm6,zmm5,zmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 77 b4 f4 00 00 00 10[ 	]*vcvt2bf162sns xmm6,xmm5,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 77 31[ 	]*vcvt2bf162sns xmm6,xmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 77 71 7f[ 	]*vcvt2bf162sns xmm6,xmm5,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 77 72 80[ 	]*vcvt2bf162sns xmm6,xmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 77 b4 f4 00 00 00 10[ 	]*vcvt2bf162sns xmm6,ymm5,YMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 77 31[ 	]*vcvt2bf162sns xmm6,ymm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 77 71 7f[ 	]*vcvt2bf162sns xmm6,ymm5,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 77 72 80[ 	]*vcvt2bf162sns xmm6,ymm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 77 b4 f4 00 00 00 10[ 	]*vcvt2bf162sns ymm6,zmm5,ZMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 77 31[ 	]*vcvt2bf162sns ymm6,zmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 77 71 7f[ 	]*vcvt2bf162sns ymm6,zmm5,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 77 72 80[ 	]*vcvt2bf162sns ymm6,zmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 77 f5[ 	]*vcvtbf162sns xmm6,xmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 77 f5[ 	]*vcvtbf162sns xmm6,ymm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 77 f5[ 	]*vcvtbf162sns xmm6,zmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 77 b4 f4 00 00 00 10[ 	]*vcvtbf162sns xmm6,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 77 31[ 	]*vcvtbf162sns xmm6,WORD BCST \[ecx\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 77 71 7f[ 	]*vcvtbf162sns xmm6,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 77 72 80[ 	]*vcvtbf162sns xmm6,WORD BCST \[edx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 77 31[ 	]*vcvtbf162sns xmm6,WORD BCST \[ecx\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 77 71 7f[ 	]*vcvtbf162sns xmm6,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 77 72 80[ 	]*vcvtbf162sns xmm6,WORD BCST \[edx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 77 31[ 	]*vcvtbf162sns xmm6,WORD BCST \[ecx\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 77 71 7f[ 	]*vcvtbf162sns xmm6,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 77 72 80[ 	]*vcvtbf162sns xmm6,WORD BCST \[edx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 75 f4[ 	]*vcvt2bf162uns xmm6,xmm5,xmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 75 f4[ 	]*vcvt2bf162uns xmm6,ymm5,ymm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 75 f4[ 	]*vcvt2bf162uns ymm6,zmm5,zmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 75 b4 f4 00 00 00 10[ 	]*vcvt2bf162uns xmm6,xmm5,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 75 31[ 	]*vcvt2bf162uns xmm6,xmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 75 71 7f[ 	]*vcvt2bf162uns xmm6,xmm5,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 75 72 80[ 	]*vcvt2bf162uns xmm6,xmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 75 b4 f4 00 00 00 10[ 	]*vcvt2bf162uns xmm6,ymm5,YMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 75 31[ 	]*vcvt2bf162uns xmm6,ymm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 75 71 7f[ 	]*vcvt2bf162uns xmm6,ymm5,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 75 72 80[ 	]*vcvt2bf162uns xmm6,ymm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 75 b4 f4 00 00 00 10[ 	]*vcvt2bf162uns ymm6,zmm5,ZMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 75 31[ 	]*vcvt2bf162uns ymm6,zmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 75 71 7f[ 	]*vcvt2bf162uns ymm6,zmm5,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 75 72 80[ 	]*vcvt2bf162uns ymm6,zmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 75 f5[ 	]*vcvtbf162uns xmm6,xmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 75 f5[ 	]*vcvtbf162uns xmm6,ymm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 75 f5[ 	]*vcvtbf162uns xmm6,zmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 75 b4 f4 00 00 00 10[ 	]*vcvtbf162uns xmm6,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 75 31[ 	]*vcvtbf162uns xmm6,WORD BCST \[ecx\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 75 71 7f[ 	]*vcvtbf162uns xmm6,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 75 72 80[ 	]*vcvtbf162uns xmm6,WORD BCST \[edx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 75 31[ 	]*vcvtbf162uns xmm6,WORD BCST \[ecx\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 75 71 7f[ 	]*vcvtbf162uns xmm6,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 75 72 80[ 	]*vcvtbf162uns xmm6,WORD BCST \[edx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 75 31[ 	]*vcvtbf162uns xmm6,WORD BCST \[ecx\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 75 71 7f[ 	]*vcvtbf162uns xmm6,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 75 72 80[ 	]*vcvtbf162uns xmm6,WORD BCST \[edx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 76 f4[ 	]*vcvtbiasbf162bf4s xmm6,xmm5,xmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 76 f4[ 	]*vcvtbiasbf162bf4s xmm6,ymm5,ymm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 76 f4[ 	]*vcvtbiasbf162bf4s xmm6,zmm5,zmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 76 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf4s xmm6,xmm5,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 18 76 31[ 	]*vcvtbiasbf162bf4s xmm6,xmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 76 71 7f[ 	]*vcvtbiasbf162bf4s xmm6,xmm5,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 18 76 72 80[ 	]*vcvtbiasbf162bf4s xmm6,xmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 76 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf4s xmm6,ymm5,YMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 38 76 31[ 	]*vcvtbiasbf162bf4s xmm6,ymm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 76 71 7f[ 	]*vcvtbiasbf162bf4s xmm6,ymm5,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 38 76 72 80[ 	]*vcvtbiasbf162bf4s xmm6,ymm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 76 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf4s xmm6,zmm5,ZMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 58 76 31[ 	]*vcvtbiasbf162bf4s xmm6,zmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 76 71 7f[ 	]*vcvtbiasbf162bf4s xmm6,zmm5,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 58 76 72 80[ 	]*vcvtbiasbf162bf4s xmm6,zmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 76 f4[ 	]*vcvt2ph2bf4s xmm6,xmm5,xmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 76 f4[ 	]*vcvt2ph2bf4s xmm6,ymm5,ymm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 76 f4[ 	]*vcvt2ph2bf4s ymm6,zmm5,zmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 76 b4 f4 00 00 00 10[ 	]*vcvt2ph2bf4s xmm6,xmm5,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 76 31[ 	]*vcvt2ph2bf4s xmm6,xmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 76 71 7f[ 	]*vcvt2ph2bf4s xmm6,xmm5,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 76 72 80[ 	]*vcvt2ph2bf4s xmm6,xmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 76 b4 f4 00 00 00 10[ 	]*vcvt2ph2bf4s xmm6,ymm5,YMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 76 31[ 	]*vcvt2ph2bf4s xmm6,ymm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 76 71 7f[ 	]*vcvt2ph2bf4s xmm6,ymm5,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 76 72 80[ 	]*vcvt2ph2bf4s xmm6,ymm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 76 b4 f4 00 00 00 10[ 	]*vcvt2ph2bf4s ymm6,zmm5,ZMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 76 31[ 	]*vcvt2ph2bf4s ymm6,zmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 76 71 7f[ 	]*vcvt2ph2bf4s ymm6,zmm5,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 76 72 80[ 	]*vcvt2ph2bf4s ymm6,zmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 76 f5[ 	]*vcvtph2bf4s xmm6,xmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 76 f5[ 	]*vcvtph2bf4s xmm6,ymm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 76 f5[ 	]*vcvtph2bf4s xmm6,zmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 76 b4 f4 00 00 00 10[ 	]*vcvtph2bf4s xmm6,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 76 31[ 	]*vcvtph2bf4s xmm6,WORD BCST \[ecx\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 76 71 7f[ 	]*vcvtph2bf4s xmm6,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 76 72 80[ 	]*vcvtph2bf4s xmm6,WORD BCST \[edx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 76 31[ 	]*vcvtph2bf4s xmm6,WORD BCST \[ecx\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 76 71 7f[ 	]*vcvtph2bf4s xmm6,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 76 72 80[ 	]*vcvtph2bf4s xmm6,WORD BCST \[edx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 76 31[ 	]*vcvtph2bf4s xmm6,WORD BCST \[ecx\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 76 71 7f[ 	]*vcvtph2bf4s xmm6,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 76 72 80[ 	]*vcvtph2bf4s xmm6,WORD BCST \[edx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 77 f4[ 	]*vcvt2ph2sns xmm6,xmm5,xmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 77 f4[ 	]*vcvt2ph2sns xmm6,ymm5,ymm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 77 f4[ 	]*vcvt2ph2sns ymm6,zmm5,zmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 77 b4 f4 00 00 00 10[ 	]*vcvt2ph2sns xmm6,xmm5,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 77 31[ 	]*vcvt2ph2sns xmm6,xmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 77 71 7f[ 	]*vcvt2ph2sns xmm6,xmm5,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 77 72 80[ 	]*vcvt2ph2sns xmm6,xmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 77 b4 f4 00 00 00 10[ 	]*vcvt2ph2sns xmm6,ymm5,YMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 77 31[ 	]*vcvt2ph2sns xmm6,ymm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 77 71 7f[ 	]*vcvt2ph2sns xmm6,ymm5,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 77 72 80[ 	]*vcvt2ph2sns xmm6,ymm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 77 b4 f4 00 00 00 10[ 	]*vcvt2ph2sns ymm6,zmm5,ZMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 77 31[ 	]*vcvt2ph2sns ymm6,zmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 77 71 7f[ 	]*vcvt2ph2sns ymm6,zmm5,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 77 72 80[ 	]*vcvt2ph2sns ymm6,zmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 77 f5[ 	]*vcvtph2sns xmm6,xmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 77 f5[ 	]*vcvtph2sns xmm6,ymm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 77 f5[ 	]*vcvtph2sns xmm6,zmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 77 b4 f4 00 00 00 10[ 	]*vcvtph2sns xmm6,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 77 31[ 	]*vcvtph2sns xmm6,WORD BCST \[ecx\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 77 71 7f[ 	]*vcvtph2sns xmm6,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 77 72 80[ 	]*vcvtph2sns xmm6,WORD BCST \[edx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 77 31[ 	]*vcvtph2sns xmm6,WORD BCST \[ecx\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 77 71 7f[ 	]*vcvtph2sns xmm6,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 77 72 80[ 	]*vcvtph2sns xmm6,WORD BCST \[edx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 77 31[ 	]*vcvtph2sns xmm6,WORD BCST \[ecx\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 77 71 7f[ 	]*vcvtph2sns xmm6,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 77 72 80[ 	]*vcvtph2sns xmm6,WORD BCST \[edx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 75 f4[ 	]*vcvt2ph2uns xmm6,xmm5,xmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 75 f4[ 	]*vcvt2ph2uns xmm6,ymm5,ymm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 75 f4[ 	]*vcvt2ph2uns ymm6,zmm5,zmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 75 b4 f4 00 00 00 10[ 	]*vcvt2ph2uns xmm6,xmm5,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 75 31[ 	]*vcvt2ph2uns xmm6,xmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 75 71 7f[ 	]*vcvt2ph2uns xmm6,xmm5,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 75 72 80[ 	]*vcvt2ph2uns xmm6,xmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 75 b4 f4 00 00 00 10[ 	]*vcvt2ph2uns xmm6,ymm5,YMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 75 31[ 	]*vcvt2ph2uns xmm6,ymm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 75 71 7f[ 	]*vcvt2ph2uns xmm6,ymm5,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 75 72 80[ 	]*vcvt2ph2uns xmm6,ymm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 75 b4 f4 00 00 00 10[ 	]*vcvt2ph2uns ymm6,zmm5,ZMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 75 31[ 	]*vcvt2ph2uns ymm6,zmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 75 71 7f[ 	]*vcvt2ph2uns ymm6,zmm5,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 75 72 80[ 	]*vcvt2ph2uns ymm6,zmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 75 f5[ 	]*vcvtph2uns xmm6,xmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 75 f5[ 	]*vcvtph2uns xmm6,ymm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 75 f5[ 	]*vcvtph2uns xmm6,zmm5
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 75 b4 f4 00 00 00 10[ 	]*vcvtph2uns xmm6,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 75 31[ 	]*vcvtph2uns xmm6,WORD BCST \[ecx\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 75 71 7f[ 	]*vcvtph2uns xmm6,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 75 72 80[ 	]*vcvtph2uns xmm6,WORD BCST \[edx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 75 31[ 	]*vcvtph2uns xmm6,WORD BCST \[ecx\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 75 71 7f[ 	]*vcvtph2uns xmm6,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 75 72 80[ 	]*vcvtph2uns xmm6,WORD BCST \[edx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 75 31[ 	]*vcvtph2uns xmm6,WORD BCST \[ecx\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 75 71 7f[ 	]*vcvtph2uns xmm6,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 75 72 80[ 	]*vcvtph2uns xmm6,WORD BCST \[edx-0x100\]\{1to32\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 08 76 f4[ 	]*vcvtbiasph2bf4s xmm6,xmm5,xmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 28 76 f4[ 	]*vcvtbiasph2bf4s xmm6,ymm5,ymm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 48 76 f4[ 	]*vcvtbiasph2bf4s xmm6,zmm5,zmm4
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 08 76 b4 f4 00 00 00 10[ 	]*vcvtbiasph2bf4s xmm6,xmm5,XMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 18 76 31[ 	]*vcvtbiasph2bf4s xmm6,xmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 08 76 71 7f[ 	]*vcvtbiasph2bf4s xmm6,xmm5,XMMWORD PTR \[ecx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 18 76 72 80[ 	]*vcvtbiasph2bf4s xmm6,xmm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 28 76 b4 f4 00 00 00 10[ 	]*vcvtbiasph2bf4s xmm6,ymm5,YMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 38 76 31[ 	]*vcvtbiasph2bf4s xmm6,ymm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 28 76 71 7f[ 	]*vcvtbiasph2bf4s xmm6,ymm5,YMMWORD PTR \[ecx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 38 76 72 80[ 	]*vcvtbiasph2bf4s xmm6,ymm5,WORD BCST \[edx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 48 76 b4 f4 00 00 00 10[ 	]*vcvtbiasph2bf4s xmm6,zmm5,ZMMWORD PTR \[esp\+esi\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 58 76 31[ 	]*vcvtbiasph2bf4s xmm6,zmm5,WORD BCST \[ecx\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 48 76 71 7f[ 	]*vcvtbiasph2bf4s xmm6,zmm5,ZMMWORD PTR \[ecx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 58 76 72 80[ 	]*vcvtbiasph2bf4s xmm6,zmm5,WORD BCST \[edx-0x100\]
#pass
