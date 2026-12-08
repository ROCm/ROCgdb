#objdump: -dw
#name: i386 AVX10.3 INT4-FP4 insns

.*: +file format .*

Disassembly of section \.text:

0+ <_start>:
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 76 f4[ 	]*vcvt2bf162bf4s %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 76 f4[ 	]*vcvt2bf162bf4s %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 76 f4[ 	]*vcvt2bf162bf4s %zmm4,%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 76 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf4s 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 76 31[ 	]*vcvt2bf162bf4s \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 76 71 7f[ 	]*vcvt2bf162bf4s 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 76 72 80[ 	]*vcvt2bf162bf4s -0x100\(%edx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 76 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf4s 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 76 31[ 	]*vcvt2bf162bf4s \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 76 71 7f[ 	]*vcvt2bf162bf4s 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 76 72 80[ 	]*vcvt2bf162bf4s -0x100\(%edx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 76 b4 f4 00 00 00 10[ 	]*vcvt2bf162bf4s 0x10000000\(%esp,%esi,8\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 76 31[ 	]*vcvt2bf162bf4s \(%ecx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 76 71 7f[ 	]*vcvt2bf162bf4s 0x1fc0\(%ecx\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 76 72 80[ 	]*vcvt2bf162bf4s -0x100\(%edx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 76 f5[ 	]*vcvtbf162bf4s %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 76 f5[ 	]*vcvtbf162bf4s %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 76 f5[ 	]*vcvtbf162bf4s %zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 76 b4 f4 00 00 00 10[ 	]*vcvtbf162bf4sx 0x10000000\(%esp,%esi,8\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 76 31[ 	]*vcvtbf162bf4s \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 76 71 7f[ 	]*vcvtbf162bf4sx 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 76 72 80[ 	]*vcvtbf162bf4s -0x100\(%edx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 76 31[ 	]*vcvtbf162bf4s \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 76 71 7f[ 	]*vcvtbf162bf4sy 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 76 72 80[ 	]*vcvtbf162bf4s -0x100\(%edx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 76 31[ 	]*vcvtbf162bf4s \(%ecx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 76 71 7f[ 	]*vcvtbf162bf4sz 0x1fc0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 76 72 80[ 	]*vcvtbf162bf4s -0x100\(%edx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 77 f4[ 	]*vcvt2bf162sns %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 77 f4[ 	]*vcvt2bf162sns %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 77 f4[ 	]*vcvt2bf162sns %zmm4,%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 77 b4 f4 00 00 00 10[ 	]*vcvt2bf162sns 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 77 31[ 	]*vcvt2bf162sns \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 77 71 7f[ 	]*vcvt2bf162sns 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 77 72 80[ 	]*vcvt2bf162sns -0x100\(%edx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 77 b4 f4 00 00 00 10[ 	]*vcvt2bf162sns 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 77 31[ 	]*vcvt2bf162sns \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 77 71 7f[ 	]*vcvt2bf162sns 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 77 72 80[ 	]*vcvt2bf162sns -0x100\(%edx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 77 b4 f4 00 00 00 10[ 	]*vcvt2bf162sns 0x10000000\(%esp,%esi,8\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 77 31[ 	]*vcvt2bf162sns \(%ecx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 77 71 7f[ 	]*vcvt2bf162sns 0x1fc0\(%ecx\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 77 72 80[ 	]*vcvt2bf162sns -0x100\(%edx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 77 f5[ 	]*vcvtbf162sns %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 77 f5[ 	]*vcvtbf162sns %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 77 f5[ 	]*vcvtbf162sns %zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 77 b4 f4 00 00 00 10[ 	]*vcvtbf162snsx 0x10000000\(%esp,%esi,8\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 77 31[ 	]*vcvtbf162sns \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 77 71 7f[ 	]*vcvtbf162snsx 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 77 72 80[ 	]*vcvtbf162sns -0x100\(%edx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 77 31[ 	]*vcvtbf162sns \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 77 71 7f[ 	]*vcvtbf162snsy 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 77 72 80[ 	]*vcvtbf162sns -0x100\(%edx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 77 31[ 	]*vcvtbf162sns \(%ecx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 77 71 7f[ 	]*vcvtbf162snsz 0x1fc0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 77 72 80[ 	]*vcvtbf162sns -0x100\(%edx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 75 f4[ 	]*vcvt2bf162uns %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 75 f4[ 	]*vcvt2bf162uns %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 75 f4[ 	]*vcvt2bf162uns %zmm4,%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 75 b4 f4 00 00 00 10[ 	]*vcvt2bf162uns 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 75 31[ 	]*vcvt2bf162uns \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 08 75 71 7f[ 	]*vcvt2bf162uns 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 18 75 72 80[ 	]*vcvt2bf162uns -0x100\(%edx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 75 b4 f4 00 00 00 10[ 	]*vcvt2bf162uns 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 75 31[ 	]*vcvt2bf162uns \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 28 75 71 7f[ 	]*vcvt2bf162uns 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 38 75 72 80[ 	]*vcvt2bf162uns -0x100\(%edx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 75 b4 f4 00 00 00 10[ 	]*vcvt2bf162uns 0x10000000\(%esp,%esi,8\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 75 31[ 	]*vcvt2bf162uns \(%ecx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 48 75 71 7f[ 	]*vcvt2bf162uns 0x1fc0\(%ecx\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d7 58 75 72 80[ 	]*vcvt2bf162uns -0x100\(%edx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 75 f5[ 	]*vcvtbf162uns %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 75 f5[ 	]*vcvtbf162uns %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 75 f5[ 	]*vcvtbf162uns %zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 75 b4 f4 00 00 00 10[ 	]*vcvtbf162unsx 0x10000000\(%esp,%esi,8\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 75 31[ 	]*vcvtbf162uns \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 08 75 71 7f[ 	]*vcvtbf162unsx 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 18 75 72 80[ 	]*vcvtbf162uns -0x100\(%edx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 75 31[ 	]*vcvtbf162uns \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 28 75 71 7f[ 	]*vcvtbf162unsy 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 38 75 72 80[ 	]*vcvtbf162uns -0x100\(%edx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 75 31[ 	]*vcvtbf162uns \(%ecx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 48 75 71 7f[ 	]*vcvtbf162unsz 0x1fc0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 fe 58 75 72 80[ 	]*vcvtbf162uns -0x100\(%edx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 76 f4[ 	]*vcvtbiasbf162bf4s %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 76 f4[ 	]*vcvtbiasbf162bf4s %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 76 f4[ 	]*vcvtbiasbf162bf4s %zmm4,%zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 76 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf4s 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 18 76 31[ 	]*vcvtbiasbf162bf4s \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 08 76 71 7f[ 	]*vcvtbiasbf162bf4s 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 18 76 72 80[ 	]*vcvtbiasbf162bf4s -0x100\(%edx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 76 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf4s 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 38 76 31[ 	]*vcvtbiasbf162bf4s \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 28 76 71 7f[ 	]*vcvtbiasbf162bf4s 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 38 76 72 80[ 	]*vcvtbiasbf162bf4s -0x100\(%edx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 76 b4 f4 00 00 00 10[ 	]*vcvtbiasbf162bf4s 0x10000000\(%esp,%esi,8\),%zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 58 76 31[ 	]*vcvtbiasbf162bf4s \(%ecx\)\{1to32\},%zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 48 76 71 7f[ 	]*vcvtbiasbf162bf4s 0x1fc0\(%ecx\),%zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 d4 58 76 72 80[ 	]*vcvtbiasbf162bf4s -0x100\(%edx\)\{1to32\},%zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 76 f4[ 	]*vcvt2ph2bf4s %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 76 f4[ 	]*vcvt2ph2bf4s %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 76 f4[ 	]*vcvt2ph2bf4s %zmm4,%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 76 b4 f4 00 00 00 10[ 	]*vcvt2ph2bf4s 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 76 31[ 	]*vcvt2ph2bf4s \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 76 71 7f[ 	]*vcvt2ph2bf4s 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 76 72 80[ 	]*vcvt2ph2bf4s -0x100\(%edx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 76 b4 f4 00 00 00 10[ 	]*vcvt2ph2bf4s 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 76 31[ 	]*vcvt2ph2bf4s \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 76 71 7f[ 	]*vcvt2ph2bf4s 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 76 72 80[ 	]*vcvt2ph2bf4s -0x100\(%edx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 76 b4 f4 00 00 00 10[ 	]*vcvt2ph2bf4s 0x10000000\(%esp,%esi,8\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 76 31[ 	]*vcvt2ph2bf4s \(%ecx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 76 71 7f[ 	]*vcvt2ph2bf4s 0x1fc0\(%ecx\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 76 72 80[ 	]*vcvt2ph2bf4s -0x100\(%edx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 76 f5[ 	]*vcvtph2bf4s %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 76 f5[ 	]*vcvtph2bf4s %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 76 f5[ 	]*vcvtph2bf4s %zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 76 b4 f4 00 00 00 10[ 	]*vcvtph2bf4sx 0x10000000\(%esp,%esi,8\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 76 31[ 	]*vcvtph2bf4s \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 76 71 7f[ 	]*vcvtph2bf4sx 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 76 72 80[ 	]*vcvtph2bf4s -0x100\(%edx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 76 31[ 	]*vcvtph2bf4s \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 76 71 7f[ 	]*vcvtph2bf4sy 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 76 72 80[ 	]*vcvtph2bf4s -0x100\(%edx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 76 31[ 	]*vcvtph2bf4s \(%ecx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 76 71 7f[ 	]*vcvtph2bf4sz 0x1fc0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 76 72 80[ 	]*vcvtph2bf4s -0x100\(%edx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 77 f4[ 	]*vcvt2ph2sns %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 77 f4[ 	]*vcvt2ph2sns %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 77 f4[ 	]*vcvt2ph2sns %zmm4,%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 77 b4 f4 00 00 00 10[ 	]*vcvt2ph2sns 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 77 31[ 	]*vcvt2ph2sns \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 77 71 7f[ 	]*vcvt2ph2sns 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 77 72 80[ 	]*vcvt2ph2sns -0x100\(%edx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 77 b4 f4 00 00 00 10[ 	]*vcvt2ph2sns 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 77 31[ 	]*vcvt2ph2sns \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 77 71 7f[ 	]*vcvt2ph2sns 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 77 72 80[ 	]*vcvt2ph2sns -0x100\(%edx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 77 b4 f4 00 00 00 10[ 	]*vcvt2ph2sns 0x10000000\(%esp,%esi,8\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 77 31[ 	]*vcvt2ph2sns \(%ecx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 77 71 7f[ 	]*vcvt2ph2sns 0x1fc0\(%ecx\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 77 72 80[ 	]*vcvt2ph2sns -0x100\(%edx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 77 f5[ 	]*vcvtph2sns %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 77 f5[ 	]*vcvtph2sns %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 77 f5[ 	]*vcvtph2sns %zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 77 b4 f4 00 00 00 10[ 	]*vcvtph2snsx 0x10000000\(%esp,%esi,8\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 77 31[ 	]*vcvtph2sns \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 77 71 7f[ 	]*vcvtph2snsx 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 77 72 80[ 	]*vcvtph2sns -0x100\(%edx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 77 31[ 	]*vcvtph2sns \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 77 71 7f[ 	]*vcvtph2snsy 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 77 72 80[ 	]*vcvtph2sns -0x100\(%edx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 77 31[ 	]*vcvtph2sns \(%ecx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 77 71 7f[ 	]*vcvtph2snsz 0x1fc0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 77 72 80[ 	]*vcvtph2sns -0x100\(%edx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 75 f4[ 	]*vcvt2ph2uns %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 75 f4[ 	]*vcvt2ph2uns %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 75 f4[ 	]*vcvt2ph2uns %zmm4,%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 75 b4 f4 00 00 00 10[ 	]*vcvt2ph2uns 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 75 31[ 	]*vcvt2ph2uns \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 08 75 71 7f[ 	]*vcvt2ph2uns 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 18 75 72 80[ 	]*vcvt2ph2uns -0x100\(%edx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 75 b4 f4 00 00 00 10[ 	]*vcvt2ph2uns 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 75 31[ 	]*vcvt2ph2uns \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 28 75 71 7f[ 	]*vcvt2ph2uns 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 38 75 72 80[ 	]*vcvt2ph2uns -0x100\(%edx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 75 b4 f4 00 00 00 10[ 	]*vcvt2ph2uns 0x10000000\(%esp,%esi,8\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 75 31[ 	]*vcvt2ph2uns \(%ecx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 48 75 71 7f[ 	]*vcvt2ph2uns 0x1fc0\(%ecx\),%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 57 58 75 72 80[ 	]*vcvt2ph2uns -0x100\(%edx\)\{1to32\},%zmm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 75 f5[ 	]*vcvtph2uns %xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 75 f5[ 	]*vcvtph2uns %ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 75 f5[ 	]*vcvtph2uns %zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 75 b4 f4 00 00 00 10[ 	]*vcvtph2unsx 0x10000000\(%esp,%esi,8\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 75 31[ 	]*vcvtph2uns \(%ecx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 08 75 71 7f[ 	]*vcvtph2unsx 0x7f0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 18 75 72 80[ 	]*vcvtph2uns -0x100\(%edx\)\{1to8\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 75 31[ 	]*vcvtph2uns \(%ecx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 28 75 71 7f[ 	]*vcvtph2unsy 0xfe0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 38 75 72 80[ 	]*vcvtph2uns -0x100\(%edx\)\{1to16\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 75 31[ 	]*vcvtph2uns \(%ecx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 48 75 71 7f[ 	]*vcvtph2unsz 0x1fc0\(%ecx\),%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 7e 58 75 72 80[ 	]*vcvtph2uns -0x100\(%edx\)\{1to32\},%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 08 76 f4[ 	]*vcvtbiasph2bf4s %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 28 76 f4[ 	]*vcvtbiasph2bf4s %ymm4,%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 48 76 f4[ 	]*vcvtbiasph2bf4s %zmm4,%zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 08 76 b4 f4 00 00 00 10[ 	]*vcvtbiasph2bf4s 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 18 76 31[ 	]*vcvtbiasph2bf4s \(%ecx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 08 76 71 7f[ 	]*vcvtbiasph2bf4s 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 18 76 72 80[ 	]*vcvtbiasph2bf4s -0x100\(%edx\)\{1to8\},%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 28 76 b4 f4 00 00 00 10[ 	]*vcvtbiasph2bf4s 0x10000000\(%esp,%esi,8\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 38 76 31[ 	]*vcvtbiasph2bf4s \(%ecx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 28 76 71 7f[ 	]*vcvtbiasph2bf4s 0xfe0\(%ecx\),%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 38 76 72 80[ 	]*vcvtbiasph2bf4s -0x100\(%edx\)\{1to16\},%ymm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 48 76 b4 f4 00 00 00 10[ 	]*vcvtbiasph2bf4s 0x10000000\(%esp,%esi,8\),%zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 58 76 31[ 	]*vcvtbiasph2bf4s \(%ecx\)\{1to32\},%zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 48 76 71 7f[ 	]*vcvtbiasph2bf4s 0x1fc0\(%ecx\),%zmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f5 54 58 76 72 80[ 	]*vcvtbiasph2bf4s -0x100\(%edx\)\{1to32\},%zmm5,%xmm6
#pass
