#objdump: -dw
#name: i386 AVX10.3 CVT_BF16 insns

.*: +file format .*

Disassembly of section \.text:

0+ <_start>:
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 08 74 f4[ 	]*vcvt2bf162bf8 %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 28 74 f4[ 	]*vcvt2bf162bf8 %ymm4,%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 48 74 f4[ 	]*vcvt2bf162bf8 %zmm4,%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 0f 74 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf8 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 18 74 31[ 	]*vcvt2bf162bf8 \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 08 74 71 7f[ 	]*vcvt2bf162bf8 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 9f 74 72 80[ 	]*vcvt2bf162bf8 -0x100\(%edx\)\{1to8\},%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 2f 74 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf8 0x10000000\(%esp,%esi,8\),%ymm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 38 74 31[ 	]*vcvt2bf162bf8 \(%ecx\)\{1to16\},%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 28 74 71 7f[ 	]*vcvt2bf162bf8 0xfe0\(%ecx\),%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 bf 74 72 80[ 	]*vcvt2bf162bf8 -0x100\(%edx\)\{1to16\},%ymm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 4f 74 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf8 0x10000000\(%esp,%esi,8\),%zmm5,%zmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 58 74 31[ 	]*vcvt2bf162bf8 \(%ecx\)\{1to32\},%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 48 74 71 7f[ 	]*vcvt2bf162bf8 0x1fc0\(%ecx\),%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d7 df 74 72 80[ 	]*vcvt2bf162bf8 -0x100\(%edx\)\{1to32\},%zmm5,%zmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 08 74 f5[ 	]*vcvtbf162bf8 %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 28 74 f5[ 	]*vcvtbf162bf8 %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 48 74 f5[ 	]*vcvtbf162bf8 %zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 0f 74 b4 f4 00 00 00 10[ 	]*vcvtbf162bf8x 0x10000000\(%esp,%esi,8\),%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 18 74 31[ 	]*vcvtbf162bf8 \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 08 74 71 7f[ 	]*vcvtbf162bf8x 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 9f 74 72 80[ 	]*vcvtbf162bf8 -0x100\(%edx\)\{1to8\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 38 74 31[ 	]*vcvtbf162bf8 \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 28 74 71 7f[ 	]*vcvtbf162bf8y 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe bf 74 72 80[ 	]*vcvtbf162bf8 -0x100\(%edx\)\{1to16\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 4f 74 b4 f4 00 00 00 10[ 	]*vcvtbf162bf8 0x10000000\(%esp,%esi,8\),%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 58 74 31[ 	]*vcvtbf162bf8 \(%ecx\)\{1to32\},%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe 48 74 71 7f[ 	]*vcvtbf162bf8 0x1fc0\(%ecx\),%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 fe df 74 72 80[ 	]*vcvtbf162bf8 -0x100\(%edx\)\{1to32\},%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 74 f4[ 	]*vcvt2bf162bf8s %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 74 f4[ 	]*vcvt2bf162bf8s %ymm4,%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 74 f4[ 	]*vcvt2bf162bf8s %zmm4,%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 0f 74 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf8s 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 74 31[ 	]*vcvt2bf162bf8s \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 74 71 7f[ 	]*vcvt2bf162bf8s 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 9f 74 72 80[ 	]*vcvt2bf162bf8s -0x100\(%edx\)\{1to8\},%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 2f 74 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf8s 0x10000000\(%esp,%esi,8\),%ymm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 74 31[ 	]*vcvt2bf162bf8s \(%ecx\)\{1to16\},%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 74 71 7f[ 	]*vcvt2bf162bf8s 0xfe0\(%ecx\),%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 bf 74 72 80[ 	]*vcvt2bf162bf8s -0x100\(%edx\)\{1to16\},%ymm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 4f 74 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf8s 0x10000000\(%esp,%esi,8\),%zmm5,%zmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 74 31[ 	]*vcvt2bf162bf8s \(%ecx\)\{1to32\},%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 74 71 7f[ 	]*vcvt2bf162bf8s 0x1fc0\(%ecx\),%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 df 74 72 80[ 	]*vcvt2bf162bf8s -0x100\(%edx\)\{1to32\},%zmm5,%zmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 74 f5[ 	]*vcvtbf162bf8s %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 74 f5[ 	]*vcvtbf162bf8s %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 74 f5[ 	]*vcvtbf162bf8s %zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 0f 74 b4 f4 00 00 00 10[ 	]*vcvtbf162bf8sx 0x10000000\(%esp,%esi,8\),%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 74 31[ 	]*vcvtbf162bf8s \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 74 71 7f[ 	]*vcvtbf162bf8sx 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 9f 74 72 80[ 	]*vcvtbf162bf8s -0x100\(%edx\)\{1to8\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 74 31[ 	]*vcvtbf162bf8s \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 74 71 7f[ 	]*vcvtbf162bf8sy 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe bf 74 72 80[ 	]*vcvtbf162bf8s -0x100\(%edx\)\{1to16\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 4f 74 b4 f4 00 00 00 10[ 	]*vcvtbf162bf8s 0x10000000\(%esp,%esi,8\),%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 74 31[ 	]*vcvtbf162bf8s \(%ecx\)\{1to32\},%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 74 71 7f[ 	]*vcvtbf162bf8s 0x1fc0\(%ecx\),%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe df 74 72 80[ 	]*vcvtbf162bf8s -0x100\(%edx\)\{1to32\},%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 18 f4[ 	]*vcvt2bf162hf8 %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 18 f4[ 	]*vcvt2bf162hf8 %ymm4,%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 18 f4[ 	]*vcvt2bf162hf8 %zmm4,%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 0f 18 b4 f4 00 00 00 10[ 	]*vcvt2bf162hf8 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 18 31[ 	]*vcvt2bf162hf8 \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 18 71 7f[ 	]*vcvt2bf162hf8 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 9f 18 72 80[ 	]*vcvt2bf162hf8 -0x100\(%edx\)\{1to8\},%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 2f 18 b4 f4 00 00 00 10[ 	]*vcvt2bf162hf8 0x10000000\(%esp,%esi,8\),%ymm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 18 31[ 	]*vcvt2bf162hf8 \(%ecx\)\{1to16\},%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 18 71 7f[ 	]*vcvt2bf162hf8 0xfe0\(%ecx\),%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 bf 18 72 80[ 	]*vcvt2bf162hf8 -0x100\(%edx\)\{1to16\},%ymm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 4f 18 b4 f4 00 00 00 10[ 	]*vcvt2bf162hf8 0x10000000\(%esp,%esi,8\),%zmm5,%zmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 18 31[ 	]*vcvt2bf162hf8 \(%ecx\)\{1to32\},%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 18 71 7f[ 	]*vcvt2bf162hf8 0x1fc0\(%ecx\),%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 df 18 72 80[ 	]*vcvt2bf162hf8 -0x100\(%edx\)\{1to32\},%zmm5,%zmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 18 f5[ 	]*vcvtbf162hf8 %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 18 f5[ 	]*vcvtbf162hf8 %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 18 f5[ 	]*vcvtbf162hf8 %zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 0f 18 b4 f4 00 00 00 10[ 	]*vcvtbf162hf8x 0x10000000\(%esp,%esi,8\),%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 18 31[ 	]*vcvtbf162hf8 \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 18 71 7f[ 	]*vcvtbf162hf8x 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 9f 18 72 80[ 	]*vcvtbf162hf8 -0x100\(%edx\)\{1to8\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 18 31[ 	]*vcvtbf162hf8 \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 18 71 7f[ 	]*vcvtbf162hf8y 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe bf 18 72 80[ 	]*vcvtbf162hf8 -0x100\(%edx\)\{1to16\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 4f 18 b4 f4 00 00 00 10[ 	]*vcvtbf162hf8 0x10000000\(%esp,%esi,8\),%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 18 31[ 	]*vcvtbf162hf8 \(%ecx\)\{1to32\},%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 18 71 7f[ 	]*vcvtbf162hf8 0x1fc0\(%ecx\),%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe df 18 72 80[ 	]*vcvtbf162hf8 -0x100\(%edx\)\{1to32\},%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 1b f4[ 	]*vcvt2bf162hf8s %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 1b f4[ 	]*vcvt2bf162hf8s %ymm4,%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 1b f4[ 	]*vcvt2bf162hf8s %zmm4,%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 0f 1b b4 f4 00 00 00 10[ 	]*vcvt2bf162hf8s 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 1b 31[ 	]*vcvt2bf162hf8s \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 1b 71 7f[ 	]*vcvt2bf162hf8s 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 9f 1b 72 80[ 	]*vcvt2bf162hf8s -0x100\(%edx\)\{1to8\},%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 2f 1b b4 f4 00 00 00 10[ 	]*vcvt2bf162hf8s 0x10000000\(%esp,%esi,8\),%ymm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 1b 31[ 	]*vcvt2bf162hf8s \(%ecx\)\{1to16\},%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 1b 71 7f[ 	]*vcvt2bf162hf8s 0xfe0\(%ecx\),%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 bf 1b 72 80[ 	]*vcvt2bf162hf8s -0x100\(%edx\)\{1to16\},%ymm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 4f 1b b4 f4 00 00 00 10[ 	]*vcvt2bf162hf8s 0x10000000\(%esp,%esi,8\),%zmm5,%zmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 1b 31[ 	]*vcvt2bf162hf8s \(%ecx\)\{1to32\},%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 1b 71 7f[ 	]*vcvt2bf162hf8s 0x1fc0\(%ecx\),%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 df 1b 72 80[ 	]*vcvt2bf162hf8s -0x100\(%edx\)\{1to32\},%zmm5,%zmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 1b f5[ 	]*vcvtbf162hf8s %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 1b f5[ 	]*vcvtbf162hf8s %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 1b f5[ 	]*vcvtbf162hf8s %zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 0f 1b b4 f4 00 00 00 10[ 	]*vcvtbf162hf8sx 0x10000000\(%esp,%esi,8\),%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 1b 31[ 	]*vcvtbf162hf8s \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 1b 71 7f[ 	]*vcvtbf162hf8sx 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 9f 1b 72 80[ 	]*vcvtbf162hf8s -0x100\(%edx\)\{1to8\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 1b 31[ 	]*vcvtbf162hf8s \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 1b 71 7f[ 	]*vcvtbf162hf8sy 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe bf 1b 72 80[ 	]*vcvtbf162hf8s -0x100\(%edx\)\{1to16\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 4f 1b b4 f4 00 00 00 10[ 	]*vcvtbf162hf8s 0x10000000\(%esp,%esi,8\),%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 1b 31[ 	]*vcvtbf162hf8s \(%ecx\)\{1to32\},%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 1b 71 7f[ 	]*vcvtbf162hf8s 0x1fc0\(%ecx\),%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe df 1b 72 80[ 	]*vcvtbf162hf8s -0x100\(%edx\)\{1to32\},%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 16 f4[ 	]*vcvt2bf162uf8 %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 16 f4[ 	]*vcvt2bf162uf8 %ymm4,%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 16 f4[ 	]*vcvt2bf162uf8 %zmm4,%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 0f 16 b4 f4 00 00 00 10[ 	]*vcvt2bf162uf8 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 16 31[ 	]*vcvt2bf162uf8 \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 16 71 7f[ 	]*vcvt2bf162uf8 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 9f 16 72 80[ 	]*vcvt2bf162uf8 -0x100\(%edx\)\{1to8\},%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 2f 16 b4 f4 00 00 00 10[ 	]*vcvt2bf162uf8 0x10000000\(%esp,%esi,8\),%ymm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 16 31[ 	]*vcvt2bf162uf8 \(%ecx\)\{1to16\},%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 16 71 7f[ 	]*vcvt2bf162uf8 0xfe0\(%ecx\),%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 bf 16 72 80[ 	]*vcvt2bf162uf8 -0x100\(%edx\)\{1to16\},%ymm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 4f 16 b4 f4 00 00 00 10[ 	]*vcvt2bf162uf8 0x10000000\(%esp,%esi,8\),%zmm5,%zmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 16 31[ 	]*vcvt2bf162uf8 \(%ecx\)\{1to32\},%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 16 71 7f[ 	]*vcvt2bf162uf8 0x1fc0\(%ecx\),%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 df 16 72 80[ 	]*vcvt2bf162uf8 -0x100\(%edx\)\{1to32\},%zmm5,%zmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 16 f5[ 	]*vcvtbf162uf8 %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 16 f5[ 	]*vcvtbf162uf8 %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 16 f5[ 	]*vcvtbf162uf8 %zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 0f 16 b4 f4 00 00 00 10[ 	]*vcvtbf162uf8x 0x10000000\(%esp,%esi,8\),%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 16 31[ 	]*vcvtbf162uf8 \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 16 71 7f[ 	]*vcvtbf162uf8x 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 9f 16 72 80[ 	]*vcvtbf162uf8 -0x100\(%edx\)\{1to8\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 16 31[ 	]*vcvtbf162uf8 \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 16 71 7f[ 	]*vcvtbf162uf8y 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe bf 16 72 80[ 	]*vcvtbf162uf8 -0x100\(%edx\)\{1to16\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 4f 16 b4 f4 00 00 00 10[ 	]*vcvtbf162uf8 0x10000000\(%esp,%esi,8\),%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 16 31[ 	]*vcvtbf162uf8 \(%ecx\)\{1to32\},%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 16 71 7f[ 	]*vcvtbf162uf8 0x1fc0\(%ecx\),%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe df 16 72 80[ 	]*vcvtbf162uf8 -0x100\(%edx\)\{1to32\},%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 17 f4[ 	]*vcvt2bf162uf8s %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 17 f4[ 	]*vcvt2bf162uf8s %ymm4,%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 17 f4[ 	]*vcvt2bf162uf8s %zmm4,%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 0f 17 b4 f4 00 00 00 10[ 	]*vcvt2bf162uf8s 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 17 31[ 	]*vcvt2bf162uf8s \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 17 71 7f[ 	]*vcvt2bf162uf8s 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 9f 17 72 80[ 	]*vcvt2bf162uf8s -0x100\(%edx\)\{1to8\},%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 2f 17 b4 f4 00 00 00 10[ 	]*vcvt2bf162uf8s 0x10000000\(%esp,%esi,8\),%ymm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 17 31[ 	]*vcvt2bf162uf8s \(%ecx\)\{1to16\},%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 17 71 7f[ 	]*vcvt2bf162uf8s 0xfe0\(%ecx\),%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 bf 17 72 80[ 	]*vcvt2bf162uf8s -0x100\(%edx\)\{1to16\},%ymm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 4f 17 b4 f4 00 00 00 10[ 	]*vcvt2bf162uf8s 0x10000000\(%esp,%esi,8\),%zmm5,%zmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 17 31[ 	]*vcvt2bf162uf8s \(%ecx\)\{1to32\},%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 17 71 7f[ 	]*vcvt2bf162uf8s 0x1fc0\(%ecx\),%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 df 17 72 80[ 	]*vcvt2bf162uf8s -0x100\(%edx\)\{1to32\},%zmm5,%zmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 17 f5[ 	]*vcvtbf162uf8s %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 17 f5[ 	]*vcvtbf162uf8s %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 17 f5[ 	]*vcvtbf162uf8s %zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 0f 17 b4 f4 00 00 00 10[ 	]*vcvtbf162uf8sx 0x10000000\(%esp,%esi,8\),%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 17 31[ 	]*vcvtbf162uf8s \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 17 71 7f[ 	]*vcvtbf162uf8sx 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 9f 17 72 80[ 	]*vcvtbf162uf8s -0x100\(%edx\)\{1to8\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 17 31[ 	]*vcvtbf162uf8s \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 17 71 7f[ 	]*vcvtbf162uf8sy 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe bf 17 72 80[ 	]*vcvtbf162uf8s -0x100\(%edx\)\{1to16\},%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 4f 17 b4 f4 00 00 00 10[ 	]*vcvtbf162uf8s 0x10000000\(%esp,%esi,8\),%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 17 31[ 	]*vcvtbf162uf8s \(%ecx\)\{1to32\},%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 17 71 7f[ 	]*vcvtbf162uf8s 0x1fc0\(%ecx\),%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe df 17 72 80[ 	]*vcvtbf162uf8s -0x100\(%edx\)\{1to32\},%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 08 74 f4[ 	]*vcvtbiasbf162bf8 %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 28 74 f4[ 	]*vcvtbiasbf162bf8 %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 48 74 f4[ 	]*vcvtbiasbf162bf8 %zmm4,%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 0f 74 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf8 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 18 74 31[ 	]*vcvtbiasbf162bf8 \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 08 74 71 7f[ 	]*vcvtbiasbf162bf8 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 9f 74 72 80[ 	]*vcvtbiasbf162bf8 -0x100\(%edx\)\{1to8\},%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 2f 74 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf8 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 38 74 31[ 	]*vcvtbiasbf162bf8 \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 28 74 71 7f[ 	]*vcvtbiasbf162bf8 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 bf 74 72 80[ 	]*vcvtbiasbf162bf8 -0x100\(%edx\)\{1to16\},%ymm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 4f 74 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf8 0x10000000\(%esp,%esi,8\),%zmm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 58 74 31[ 	]*vcvtbiasbf162bf8 \(%ecx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 48 74 71 7f[ 	]*vcvtbiasbf162bf8 0x1fc0\(%ecx\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f2 d4 df 74 72 80[ 	]*vcvtbiasbf162bf8 -0x100\(%edx\)\{1to32\},%zmm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 74 f4[ 	]*vcvtbiasbf162bf8s %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 74 f4[ 	]*vcvtbiasbf162bf8s %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 74 f4[ 	]*vcvtbiasbf162bf8s %zmm4,%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 0f 74 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf8s 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 18 74 31[ 	]*vcvtbiasbf162bf8s \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 74 71 7f[ 	]*vcvtbiasbf162bf8s 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 9f 74 72 80[ 	]*vcvtbiasbf162bf8s -0x100\(%edx\)\{1to8\},%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 2f 74 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf8s 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 38 74 31[ 	]*vcvtbiasbf162bf8s \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 74 71 7f[ 	]*vcvtbiasbf162bf8s 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 bf 74 72 80[ 	]*vcvtbiasbf162bf8s -0x100\(%edx\)\{1to16\},%ymm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 4f 74 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf8s 0x10000000\(%esp,%esi,8\),%zmm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 58 74 31[ 	]*vcvtbiasbf162bf8s \(%ecx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 74 71 7f[ 	]*vcvtbiasbf162bf8s 0x1fc0\(%ecx\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 df 74 72 80[ 	]*vcvtbiasbf162bf8s -0x100\(%edx\)\{1to32\},%zmm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 18 f4[ 	]*vcvtbiasbf162hf8 %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 18 f4[ 	]*vcvtbiasbf162hf8 %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 18 f4[ 	]*vcvtbiasbf162hf8 %zmm4,%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 0f 18 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162hf8 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 18 18 31[ 	]*vcvtbiasbf162hf8 \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 18 71 7f[ 	]*vcvtbiasbf162hf8 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 9f 18 72 80[ 	]*vcvtbiasbf162hf8 -0x100\(%edx\)\{1to8\},%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 2f 18 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162hf8 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 38 18 31[ 	]*vcvtbiasbf162hf8 \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 18 71 7f[ 	]*vcvtbiasbf162hf8 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 bf 18 72 80[ 	]*vcvtbiasbf162hf8 -0x100\(%edx\)\{1to16\},%ymm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 4f 18 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162hf8 0x10000000\(%esp,%esi,8\),%zmm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 58 18 31[ 	]*vcvtbiasbf162hf8 \(%ecx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 18 71 7f[ 	]*vcvtbiasbf162hf8 0x1fc0\(%ecx\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 df 18 72 80[ 	]*vcvtbiasbf162hf8 -0x100\(%edx\)\{1to32\},%zmm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 1b f4[ 	]*vcvtbiasbf162hf8s %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 1b f4[ 	]*vcvtbiasbf162hf8s %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 1b f4[ 	]*vcvtbiasbf162hf8s %zmm4,%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 0f 1b b4 f4 00 00 00 10[ 	]*vcvtbiasbf162hf8s 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 18 1b 31[ 	]*vcvtbiasbf162hf8s \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 1b 71 7f[ 	]*vcvtbiasbf162hf8s 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 9f 1b 72 80[ 	]*vcvtbiasbf162hf8s -0x100\(%edx\)\{1to8\},%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 2f 1b b4 f4 00 00 00 10[ 	]*vcvtbiasbf162hf8s 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 38 1b 31[ 	]*vcvtbiasbf162hf8s \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 1b 71 7f[ 	]*vcvtbiasbf162hf8s 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 bf 1b 72 80[ 	]*vcvtbiasbf162hf8s -0x100\(%edx\)\{1to16\},%ymm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 4f 1b b4 f4 00 00 00 10[ 	]*vcvtbiasbf162hf8s 0x10000000\(%esp,%esi,8\),%zmm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 58 1b 31[ 	]*vcvtbiasbf162hf8s \(%ecx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 1b 71 7f[ 	]*vcvtbiasbf162hf8s 0x1fc0\(%ecx\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 df 1b 72 80[ 	]*vcvtbiasbf162hf8s -0x100\(%edx\)\{1to32\},%zmm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 08 1f f5[ 	]*vcvtbf82bf16 %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 28 1f f5[ 	]*vcvtbf82bf16 %xmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 48 1f f5[ 	]*vcvtbf82bf16 %ymm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 0f 1f b4 f4 00 00 00 10[ 	]*vcvtbf82bf16 0x10000000\(%esp,%esi,8\),%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 08 1f 31[ 	]*vcvtbf82bf16 \(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 08 1f 71 7f[ 	]*vcvtbf82bf16 0x3f8\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 8f 1f 72 80[ 	]*vcvtbf82bf16 -0x400\(%edx\),%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 2f 1f b4 f4 00 00 00 10[ 	]*vcvtbf82bf16 0x10000000\(%esp,%esi,8\),%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 28 1f 31[ 	]*vcvtbf82bf16 \(%ecx\),%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 28 1f 71 7f[ 	]*vcvtbf82bf16 0x7f0\(%ecx\),%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff af 1f 72 80[ 	]*vcvtbf82bf16 -0x800\(%edx\),%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 4f 1f b4 f4 00 00 00 10[ 	]*vcvtbf82bf16 0x10000000\(%esp,%esi,8\),%zmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 48 1f 31[ 	]*vcvtbf82bf16 \(%ecx\),%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff 48 1f 71 7f[ 	]*vcvtbf82bf16 0xfe0\(%ecx\),%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 ff cf 1f 72 80[ 	]*vcvtbf82bf16 -0x1000\(%edx\),%zmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 08 1f f5[ 	]*vcvthf82bf16 %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 28 1f f5[ 	]*vcvthf82bf16 %xmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 48 1f f5[ 	]*vcvthf82bf16 %ymm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 0f 1f b4 f4 00 00 00 10[ 	]*vcvthf82bf16 0x10000000\(%esp,%esi,8\),%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 08 1f 31[ 	]*vcvthf82bf16 \(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 08 1f 71 7f[ 	]*vcvthf82bf16 0x3f8\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 8f 1f 72 80[ 	]*vcvthf82bf16 -0x400\(%edx\),%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 2f 1f b4 f4 00 00 00 10[ 	]*vcvthf82bf16 0x10000000\(%esp,%esi,8\),%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 28 1f 31[ 	]*vcvthf82bf16 \(%ecx\),%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 28 1f 71 7f[ 	]*vcvthf82bf16 0x7f0\(%ecx\),%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f af 1f 72 80[ 	]*vcvthf82bf16 -0x800\(%edx\),%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 4f 1f b4 f4 00 00 00 10[ 	]*vcvthf82bf16 0x10000000\(%esp,%esi,8\),%zmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 48 1f 31[ 	]*vcvthf82bf16 \(%ecx\),%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f 48 1f 71 7f[ 	]*vcvthf82bf16 0xfe0\(%ecx\),%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7f cf 1f 72 80[ 	]*vcvthf82bf16 -0x1000\(%edx\),%zmm6\{%k7\}\{z\}
#pass
