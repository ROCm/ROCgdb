#objdump: -dw -Mintel
#name: x86_64 AVX10.3 CVT_BF16 insns (Intel disassembly)
#source: x86-64-avx10_3-cvt-bf16.s

.*: +file format .*

Disassembly of section \.text:

#...
[a-f0-9]+ <_intel>:
[ 	]*[a-f0-9]+:[ 	]*62 02 97 00 74 f4[ 	]*vcvt2bf162bf8 xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 02 97 20 74 f4[ 	]*vcvt2bf162bf8 ymm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 02 97 40 74 f4[ 	]*vcvt2bf162bf8 zmm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 22 97 07 74 b4 f5 00 00 00 10[ 	]*vcvt2bf162bf8 xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 42 97 10 74 31[ 	]*vcvt2bf162bf8 xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 62 97 00 74 71 7f[ 	]*vcvt2bf162bf8 xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 62 97 97 74 72 80[ 	]*vcvt2bf162bf8 xmm30\{k7\}\{z\},xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 22 97 27 74 b4 f5 00 00 00 10[ 	]*vcvt2bf162bf8 ymm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 42 97 30 74 31[ 	]*vcvt2bf162bf8 ymm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 62 97 20 74 71 7f[ 	]*vcvt2bf162bf8 ymm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 62 97 b7 74 72 80[ 	]*vcvt2bf162bf8 ymm30\{k7\}\{z\},ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 22 97 47 74 b4 f5 00 00 00 10[ 	]*vcvt2bf162bf8 zmm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 42 97 50 74 31[ 	]*vcvt2bf162bf8 zmm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 62 97 40 74 71 7f[ 	]*vcvt2bf162bf8 zmm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 62 97 d7 74 72 80[ 	]*vcvt2bf162bf8 zmm30\{k7\}\{z\},zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 02 fe 08 74 f5[ 	]*vcvtbf162bf8 xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 02 fe 28 74 f5[ 	]*vcvtbf162bf8 xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 02 fe 48 74 f5[ 	]*vcvtbf162bf8 ymm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 22 fe 0f 74 b4 f5 00 00 00 10[ 	]*vcvtbf162bf8 xmm30\{k7\},XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 42 fe 18 74 31[ 	]*vcvtbf162bf8 xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 62 fe 08 74 71 7f[ 	]*vcvtbf162bf8 xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 62 fe 9f 74 72 80[ 	]*vcvtbf162bf8 xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 42 fe 38 74 31[ 	]*vcvtbf162bf8 xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 62 fe 28 74 71 7f[ 	]*vcvtbf162bf8 xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 62 fe bf 74 72 80[ 	]*vcvtbf162bf8 xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 22 fe 4f 74 b4 f5 00 00 00 10[ 	]*vcvtbf162bf8 ymm30\{k7\},ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 42 fe 58 74 31[ 	]*vcvtbf162bf8 ymm30,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 62 fe 48 74 71 7f[ 	]*vcvtbf162bf8 ymm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 62 fe df 74 72 80[ 	]*vcvtbf162bf8 ymm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 97 00 74 f4[ 	]*vcvt2bf162bf8s xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 20 74 f4[ 	]*vcvt2bf162bf8s ymm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 40 74 f4[ 	]*vcvt2bf162bf8s zmm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 97 07 74 b4 f5 00 00 00 10[ 	]*vcvt2bf162bf8s xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 10 74 31[ 	]*vcvt2bf162bf8s xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 00 74 71 7f[ 	]*vcvt2bf162bf8s xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 97 74 72 80[ 	]*vcvt2bf162bf8s xmm30\{k7\}\{z\},xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 27 74 b4 f5 00 00 00 10[ 	]*vcvt2bf162bf8s ymm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 30 74 31[ 	]*vcvt2bf162bf8s ymm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 20 74 71 7f[ 	]*vcvt2bf162bf8s ymm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 b7 74 72 80[ 	]*vcvt2bf162bf8s ymm30\{k7\}\{z\},ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 47 74 b4 f5 00 00 00 10[ 	]*vcvt2bf162bf8s zmm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 50 74 31[ 	]*vcvt2bf162bf8s zmm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 40 74 71 7f[ 	]*vcvt2bf162bf8s zmm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 d7 74 72 80[ 	]*vcvt2bf162bf8s zmm30\{k7\}\{z\},zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 08 74 f5[ 	]*vcvtbf162bf8s xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 28 74 f5[ 	]*vcvtbf162bf8s xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 48 74 f5[ 	]*vcvtbf162bf8s ymm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 0f 74 b4 f5 00 00 00 10[ 	]*vcvtbf162bf8s xmm30\{k7\},XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 18 74 31[ 	]*vcvtbf162bf8s xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 08 74 71 7f[ 	]*vcvtbf162bf8s xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 9f 74 72 80[ 	]*vcvtbf162bf8s xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 38 74 31[ 	]*vcvtbf162bf8s xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 28 74 71 7f[ 	]*vcvtbf162bf8s xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe bf 74 72 80[ 	]*vcvtbf162bf8s xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 4f 74 b4 f5 00 00 00 10[ 	]*vcvtbf162bf8s ymm30\{k7\},ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 58 74 31[ 	]*vcvtbf162bf8s ymm30,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 48 74 71 7f[ 	]*vcvtbf162bf8s ymm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe df 74 72 80[ 	]*vcvtbf162bf8s ymm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 97 00 18 f4[ 	]*vcvt2bf162hf8 xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 20 18 f4[ 	]*vcvt2bf162hf8 ymm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 40 18 f4[ 	]*vcvt2bf162hf8 zmm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 97 07 18 b4 f5 00 00 00 10[ 	]*vcvt2bf162hf8 xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 10 18 31[ 	]*vcvt2bf162hf8 xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 00 18 71 7f[ 	]*vcvt2bf162hf8 xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 97 18 72 80[ 	]*vcvt2bf162hf8 xmm30\{k7\}\{z\},xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 27 18 b4 f5 00 00 00 10[ 	]*vcvt2bf162hf8 ymm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 30 18 31[ 	]*vcvt2bf162hf8 ymm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 20 18 71 7f[ 	]*vcvt2bf162hf8 ymm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 b7 18 72 80[ 	]*vcvt2bf162hf8 ymm30\{k7\}\{z\},ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 47 18 b4 f5 00 00 00 10[ 	]*vcvt2bf162hf8 zmm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 50 18 31[ 	]*vcvt2bf162hf8 zmm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 40 18 71 7f[ 	]*vcvt2bf162hf8 zmm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 d7 18 72 80[ 	]*vcvt2bf162hf8 zmm30\{k7\}\{z\},zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 08 18 f5[ 	]*vcvtbf162hf8 xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 28 18 f5[ 	]*vcvtbf162hf8 xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 48 18 f5[ 	]*vcvtbf162hf8 ymm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 0f 18 b4 f5 00 00 00 10[ 	]*vcvtbf162hf8 xmm30\{k7\},XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 18 18 31[ 	]*vcvtbf162hf8 xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 08 18 71 7f[ 	]*vcvtbf162hf8 xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 9f 18 72 80[ 	]*vcvtbf162hf8 xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 38 18 31[ 	]*vcvtbf162hf8 xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 28 18 71 7f[ 	]*vcvtbf162hf8 xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe bf 18 72 80[ 	]*vcvtbf162hf8 xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 4f 18 b4 f5 00 00 00 10[ 	]*vcvtbf162hf8 ymm30\{k7\},ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 58 18 31[ 	]*vcvtbf162hf8 ymm30,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 48 18 71 7f[ 	]*vcvtbf162hf8 ymm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe df 18 72 80[ 	]*vcvtbf162hf8 ymm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 97 00 1b f4[ 	]*vcvt2bf162hf8s xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 20 1b f4[ 	]*vcvt2bf162hf8s ymm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 40 1b f4[ 	]*vcvt2bf162hf8s zmm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 97 07 1b b4 f5 00 00 00 10[ 	]*vcvt2bf162hf8s xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 10 1b 31[ 	]*vcvt2bf162hf8s xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 00 1b 71 7f[ 	]*vcvt2bf162hf8s xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 97 1b 72 80[ 	]*vcvt2bf162hf8s xmm30\{k7\}\{z\},xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 27 1b b4 f5 00 00 00 10[ 	]*vcvt2bf162hf8s ymm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 30 1b 31[ 	]*vcvt2bf162hf8s ymm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 20 1b 71 7f[ 	]*vcvt2bf162hf8s ymm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 b7 1b 72 80[ 	]*vcvt2bf162hf8s ymm30\{k7\}\{z\},ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 47 1b b4 f5 00 00 00 10[ 	]*vcvt2bf162hf8s zmm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 50 1b 31[ 	]*vcvt2bf162hf8s zmm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 40 1b 71 7f[ 	]*vcvt2bf162hf8s zmm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 d7 1b 72 80[ 	]*vcvt2bf162hf8s zmm30\{k7\}\{z\},zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 08 1b f5[ 	]*vcvtbf162hf8s xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 28 1b f5[ 	]*vcvtbf162hf8s xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 48 1b f5[ 	]*vcvtbf162hf8s ymm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 0f 1b b4 f5 00 00 00 10[ 	]*vcvtbf162hf8s xmm30\{k7\},XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 18 1b 31[ 	]*vcvtbf162hf8s xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 08 1b 71 7f[ 	]*vcvtbf162hf8s xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 9f 1b 72 80[ 	]*vcvtbf162hf8s xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 38 1b 31[ 	]*vcvtbf162hf8s xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 28 1b 71 7f[ 	]*vcvtbf162hf8s xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe bf 1b 72 80[ 	]*vcvtbf162hf8s xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 4f 1b b4 f5 00 00 00 10[ 	]*vcvtbf162hf8s ymm30\{k7\},ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 58 1b 31[ 	]*vcvtbf162hf8s ymm30,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 48 1b 71 7f[ 	]*vcvtbf162hf8s ymm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe df 1b 72 80[ 	]*vcvtbf162hf8s ymm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 97 00 16 f4[ 	]*vcvt2bf162uf8 xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 20 16 f4[ 	]*vcvt2bf162uf8 ymm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 40 16 f4[ 	]*vcvt2bf162uf8 zmm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 97 07 16 b4 f5 00 00 00 10[ 	]*vcvt2bf162uf8 xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 10 16 31[ 	]*vcvt2bf162uf8 xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 00 16 71 7f[ 	]*vcvt2bf162uf8 xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 97 16 72 80[ 	]*vcvt2bf162uf8 xmm30\{k7\}\{z\},xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 27 16 b4 f5 00 00 00 10[ 	]*vcvt2bf162uf8 ymm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 30 16 31[ 	]*vcvt2bf162uf8 ymm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 20 16 71 7f[ 	]*vcvt2bf162uf8 ymm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 b7 16 72 80[ 	]*vcvt2bf162uf8 ymm30\{k7\}\{z\},ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 47 16 b4 f5 00 00 00 10[ 	]*vcvt2bf162uf8 zmm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 50 16 31[ 	]*vcvt2bf162uf8 zmm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 40 16 71 7f[ 	]*vcvt2bf162uf8 zmm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 d7 16 72 80[ 	]*vcvt2bf162uf8 zmm30\{k7\}\{z\},zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 08 16 f5[ 	]*vcvtbf162uf8 xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 28 16 f5[ 	]*vcvtbf162uf8 xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 48 16 f5[ 	]*vcvtbf162uf8 ymm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 0f 16 b4 f5 00 00 00 10[ 	]*vcvtbf162uf8 xmm30\{k7\},XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 18 16 31[ 	]*vcvtbf162uf8 xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 08 16 71 7f[ 	]*vcvtbf162uf8 xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 9f 16 72 80[ 	]*vcvtbf162uf8 xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 38 16 31[ 	]*vcvtbf162uf8 xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 28 16 71 7f[ 	]*vcvtbf162uf8 xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe bf 16 72 80[ 	]*vcvtbf162uf8 xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 4f 16 b4 f5 00 00 00 10[ 	]*vcvtbf162uf8 ymm30\{k7\},ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 58 16 31[ 	]*vcvtbf162uf8 ymm30,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 48 16 71 7f[ 	]*vcvtbf162uf8 ymm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe df 16 72 80[ 	]*vcvtbf162uf8 ymm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 97 00 17 f4[ 	]*vcvt2bf162uf8s xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 20 17 f4[ 	]*vcvt2bf162uf8s ymm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 97 40 17 f4[ 	]*vcvt2bf162uf8s zmm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 97 07 17 b4 f5 00 00 00 10[ 	]*vcvt2bf162uf8s xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 10 17 31[ 	]*vcvt2bf162uf8s xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 00 17 71 7f[ 	]*vcvt2bf162uf8s xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 97 17 72 80[ 	]*vcvt2bf162uf8s xmm30\{k7\}\{z\},xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 27 17 b4 f5 00 00 00 10[ 	]*vcvt2bf162uf8s ymm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 30 17 31[ 	]*vcvt2bf162uf8s ymm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 20 17 71 7f[ 	]*vcvt2bf162uf8s ymm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 b7 17 72 80[ 	]*vcvt2bf162uf8s ymm30\{k7\}\{z\},ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 97 47 17 b4 f5 00 00 00 10[ 	]*vcvt2bf162uf8s zmm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 97 50 17 31[ 	]*vcvt2bf162uf8s zmm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 40 17 71 7f[ 	]*vcvt2bf162uf8s zmm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 97 d7 17 72 80[ 	]*vcvt2bf162uf8s zmm30\{k7\}\{z\},zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 08 17 f5[ 	]*vcvtbf162uf8s xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 28 17 f5[ 	]*vcvtbf162uf8s xmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 05 fe 48 17 f5[ 	]*vcvtbf162uf8s ymm30,zmm29
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 0f 17 b4 f5 00 00 00 10[ 	]*vcvtbf162uf8s xmm30\{k7\},XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 18 17 31[ 	]*vcvtbf162uf8s xmm30,WORD BCST \[r9\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 08 17 71 7f[ 	]*vcvtbf162uf8s xmm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 9f 17 72 80[ 	]*vcvtbf162uf8s xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to8\}
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 38 17 31[ 	]*vcvtbf162uf8s xmm30,WORD BCST \[r9\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 28 17 71 7f[ 	]*vcvtbf162uf8s xmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe bf 17 72 80[ 	]*vcvtbf162uf8s xmm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]\{1to16\}
[ 	]*[a-f0-9]+:[ 	]*62 25 fe 4f 17 b4 f5 00 00 00 10[ 	]*vcvtbf162uf8s ymm30\{k7\},ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 fe 58 17 31[ 	]*vcvtbf162uf8s ymm30,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe 48 17 71 7f[ 	]*vcvtbf162uf8s ymm30,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 fe df 17 72 80[ 	]*vcvtbf162uf8s ymm30\{k7\}\{z\},WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 02 94 00 74 f4[ 	]*vcvtbiasbf162bf8 xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 02 94 20 74 f4[ 	]*vcvtbiasbf162bf8 xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 02 94 40 74 f4[ 	]*vcvtbiasbf162bf8 ymm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 22 94 07 74 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162bf8 xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 42 94 10 74 31[ 	]*vcvtbiasbf162bf8 xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 62 94 00 74 71 7f[ 	]*vcvtbiasbf162bf8 xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 62 94 97 74 72 80[ 	]*vcvtbiasbf162bf8 xmm30\{k7\}\{z\},xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 22 94 27 74 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162bf8 xmm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 42 94 30 74 31[ 	]*vcvtbiasbf162bf8 xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 62 94 20 74 71 7f[ 	]*vcvtbiasbf162bf8 xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 62 94 b7 74 72 80[ 	]*vcvtbiasbf162bf8 xmm30\{k7\}\{z\},ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 22 94 47 74 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162bf8 ymm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 42 94 50 74 31[ 	]*vcvtbiasbf162bf8 ymm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 62 94 40 74 71 7f[ 	]*vcvtbiasbf162bf8 ymm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 62 94 d7 74 72 80[ 	]*vcvtbiasbf162bf8 ymm30\{k7\}\{z\},zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 94 00 74 f4[ 	]*vcvtbiasbf162bf8s xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 94 20 74 f4[ 	]*vcvtbiasbf162bf8s xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 94 40 74 f4[ 	]*vcvtbiasbf162bf8s ymm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 94 07 74 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162bf8s xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 10 74 31[ 	]*vcvtbiasbf162bf8s xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 00 74 71 7f[ 	]*vcvtbiasbf162bf8s xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 97 74 72 80[ 	]*vcvtbiasbf162bf8s xmm30\{k7\}\{z\},xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 94 27 74 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162bf8s xmm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 30 74 31[ 	]*vcvtbiasbf162bf8s xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 20 74 71 7f[ 	]*vcvtbiasbf162bf8s xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 b7 74 72 80[ 	]*vcvtbiasbf162bf8s xmm30\{k7\}\{z\},ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 94 47 74 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162bf8s ymm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 50 74 31[ 	]*vcvtbiasbf162bf8s ymm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 40 74 71 7f[ 	]*vcvtbiasbf162bf8s ymm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 d7 74 72 80[ 	]*vcvtbiasbf162bf8s ymm30\{k7\}\{z\},zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 94 00 18 f4[ 	]*vcvtbiasbf162hf8 xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 94 20 18 f4[ 	]*vcvtbiasbf162hf8 xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 94 40 18 f4[ 	]*vcvtbiasbf162hf8 ymm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 94 07 18 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162hf8 xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 10 18 31[ 	]*vcvtbiasbf162hf8 xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 00 18 71 7f[ 	]*vcvtbiasbf162hf8 xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 97 18 72 80[ 	]*vcvtbiasbf162hf8 xmm30\{k7\}\{z\},xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 94 27 18 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162hf8 xmm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 30 18 31[ 	]*vcvtbiasbf162hf8 xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 20 18 71 7f[ 	]*vcvtbiasbf162hf8 xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 b7 18 72 80[ 	]*vcvtbiasbf162hf8 xmm30\{k7\}\{z\},ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 94 47 18 b4 f5 00 00 00 10[ 	]*vcvtbiasbf162hf8 ymm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 50 18 31[ 	]*vcvtbiasbf162hf8 ymm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 40 18 71 7f[ 	]*vcvtbiasbf162hf8 ymm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 d7 18 72 80[ 	]*vcvtbiasbf162hf8 ymm30\{k7\}\{z\},zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 94 00 1b f4[ 	]*vcvtbiasbf162hf8s xmm30,xmm29,xmm28
[ 	]*[a-f0-9]+:[ 	]*62 05 94 20 1b f4[ 	]*vcvtbiasbf162hf8s xmm30,ymm29,ymm28
[ 	]*[a-f0-9]+:[ 	]*62 05 94 40 1b f4[ 	]*vcvtbiasbf162hf8s ymm30,zmm29,zmm28
[ 	]*[a-f0-9]+:[ 	]*62 25 94 07 1b b4 f5 00 00 00 10[ 	]*vcvtbiasbf162hf8s xmm30\{k7\},xmm29,XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 10 1b 31[ 	]*vcvtbiasbf162hf8s xmm30,xmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 00 1b 71 7f[ 	]*vcvtbiasbf162hf8s xmm30,xmm29,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 97 1b 72 80[ 	]*vcvtbiasbf162hf8s xmm30\{k7\}\{z\},xmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 94 27 1b b4 f5 00 00 00 10[ 	]*vcvtbiasbf162hf8s xmm30\{k7\},ymm29,YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 30 1b 31[ 	]*vcvtbiasbf162hf8s xmm30,ymm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 20 1b 71 7f[ 	]*vcvtbiasbf162hf8s xmm30,ymm29,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 b7 1b 72 80[ 	]*vcvtbiasbf162hf8s xmm30\{k7\}\{z\},ymm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 25 94 47 1b b4 f5 00 00 00 10[ 	]*vcvtbiasbf162hf8s ymm30\{k7\},zmm29,ZMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 94 50 1b 31[ 	]*vcvtbiasbf162hf8s ymm30,zmm29,WORD BCST \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 40 1b 71 7f[ 	]*vcvtbiasbf162hf8s ymm30,zmm29,ZMMWORD PTR \[rcx\+0x1fc0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 94 d7 1b 72 80[ 	]*vcvtbiasbf162hf8s ymm30\{k7\}\{z\},zmm29,WORD BCST \[rdx-0x100\]
[ 	]*[a-f0-9]+:[ 	]*62 05 ff 08 1f f5[ 	]*vcvtbf82bf16 xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 ff 28 1f f5[ 	]*vcvtbf82bf16 ymm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 ff 48 1f f5[ 	]*vcvtbf82bf16 zmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 25 ff 0f 1f b4 f5 00 00 00 10[ 	]*vcvtbf82bf16 xmm30\{k7\},QWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 ff 08 1f 31[ 	]*vcvtbf82bf16 xmm30,QWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 ff 08 1f 71 7f[ 	]*vcvtbf82bf16 xmm30,QWORD PTR \[rcx\+0x3f8\]
[ 	]*[a-f0-9]+:[ 	]*62 65 ff 8f 1f 72 80[ 	]*vcvtbf82bf16 xmm30\{k7\}\{z\},QWORD PTR \[rdx-0x400\]
[ 	]*[a-f0-9]+:[ 	]*62 25 ff 2f 1f b4 f5 00 00 00 10[ 	]*vcvtbf82bf16 ymm30\{k7\},XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 ff 28 1f 31[ 	]*vcvtbf82bf16 ymm30,XMMWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 ff 28 1f 71 7f[ 	]*vcvtbf82bf16 ymm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 ff af 1f 72 80[ 	]*vcvtbf82bf16 ymm30\{k7\}\{z\},XMMWORD PTR \[rdx-0x800\]
[ 	]*[a-f0-9]+:[ 	]*62 25 ff 4f 1f b4 f5 00 00 00 10[ 	]*vcvtbf82bf16 zmm30\{k7\},YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 ff 48 1f 31[ 	]*vcvtbf82bf16 zmm30,YMMWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 ff 48 1f 71 7f[ 	]*vcvtbf82bf16 zmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 ff cf 1f 72 80[ 	]*vcvtbf82bf16 zmm30\{k7\}\{z\},YMMWORD PTR \[rdx-0x1000\]
[ 	]*[a-f0-9]+:[ 	]*62 05 7f 08 1f f5[ 	]*vcvthf82bf16 xmm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 7f 28 1f f5[ 	]*vcvthf82bf16 ymm30,xmm29
[ 	]*[a-f0-9]+:[ 	]*62 05 7f 48 1f f5[ 	]*vcvthf82bf16 zmm30,ymm29
[ 	]*[a-f0-9]+:[ 	]*62 25 7f 0f 1f b4 f5 00 00 00 10[ 	]*vcvthf82bf16 xmm30\{k7\},QWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 7f 08 1f 31[ 	]*vcvthf82bf16 xmm30,QWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7f 08 1f 71 7f[ 	]*vcvthf82bf16 xmm30,QWORD PTR \[rcx\+0x3f8\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7f 8f 1f 72 80[ 	]*vcvthf82bf16 xmm30\{k7\}\{z\},QWORD PTR \[rdx-0x400\]
[ 	]*[a-f0-9]+:[ 	]*62 25 7f 2f 1f b4 f5 00 00 00 10[ 	]*vcvthf82bf16 ymm30\{k7\},XMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 7f 28 1f 31[ 	]*vcvthf82bf16 ymm30,XMMWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7f 28 1f 71 7f[ 	]*vcvthf82bf16 ymm30,XMMWORD PTR \[rcx\+0x7f0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7f af 1f 72 80[ 	]*vcvthf82bf16 ymm30\{k7\}\{z\},XMMWORD PTR \[rdx-0x800\]
[ 	]*[a-f0-9]+:[ 	]*62 25 7f 4f 1f b4 f5 00 00 00 10[ 	]*vcvthf82bf16 zmm30\{k7\},YMMWORD PTR \[rbp\+r14\*8\+0x10000000\]
[ 	]*[a-f0-9]+:[ 	]*62 45 7f 48 1f 31[ 	]*vcvthf82bf16 zmm30,YMMWORD PTR \[r9\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7f 48 1f 71 7f[ 	]*vcvthf82bf16 zmm30,YMMWORD PTR \[rcx\+0xfe0\]
[ 	]*[a-f0-9]+:[ 	]*62 65 7f cf 1f 72 80[ 	]*vcvthf82bf16 zmm30\{k7\}\{z\},YMMWORD PTR \[rdx-0x1000\]
#pass
