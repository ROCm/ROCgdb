#objdump: -dw
#name: i386 AVX10.3 VPINTERLEAVE insns

.*: +file format .*

Disassembly of section \.text:

0+ <_start>:
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 68 f4[ 	]*vpinterleavehb %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 68 f4[ 	]*vpinterleavehb %ymm4,%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 68 f4[ 	]*vpinterleavehb %zmm4,%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 0f 68 b4 f4 00 00 00 10[ 	]*vpinterleavehb 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 68 31[ 	]*vpinterleavehb \(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 68 71 7f[ 	]*vpinterleavehb 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 8f 68 72 80[ 	]*vpinterleavehb -0x800\(%edx\),%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 2f 68 b4 f4 00 00 00 10[ 	]*vpinterleavehb 0x10000000\(%esp,%esi,8\),%ymm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 68 31[ 	]*vpinterleavehb \(%ecx\),%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 68 71 7f[ 	]*vpinterleavehb 0xfe0\(%ecx\),%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 af 68 72 80[ 	]*vpinterleavehb -0x1000\(%edx\),%ymm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 4f 68 b4 f4 00 00 00 10[ 	]*vpinterleavehb 0x10000000\(%esp,%esi,8\),%zmm5,%zmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 68 31[ 	]*vpinterleavehb \(%ecx\),%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 68 71 7f[ 	]*vpinterleavehb 0x1fc0\(%ecx\),%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 cf 68 72 80[ 	]*vpinterleavehb -0x2000\(%edx\),%zmm5,%zmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 69 f4[ 	]*vpinterleavehw %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 69 f4[ 	]*vpinterleavehw %ymm4,%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 69 f4[ 	]*vpinterleavehw %zmm4,%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 0f 69 b4 f4 00 00 00 10[ 	]*vpinterleavehw 0x10000000\(%esp,%esi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 69 31[ 	]*vpinterleavehw \(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 69 71 7f[ 	]*vpinterleavehw 0x7f0\(%ecx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 8f 69 72 80[ 	]*vpinterleavehw -0x800\(%edx\),%xmm5,%xmm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 2f 69 b4 f4 00 00 00 10[ 	]*vpinterleavehw 0x10000000\(%esp,%esi,8\),%ymm5,%ymm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 69 31[ 	]*vpinterleavehw \(%ecx\),%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 28 69 71 7f[ 	]*vpinterleavehw 0xfe0\(%ecx\),%ymm5,%ymm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 af 69 72 80[ 	]*vpinterleavehw -0x1000\(%edx\),%ymm5,%ymm6\{%k7\}\{z\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 4f 69 b4 f4 00 00 00 10[ 	]*vpinterleavehw 0x10000000\(%esp,%esi,8\),%zmm5,%zmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 69 31[ 	]*vpinterleavehw \(%ecx\),%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 48 69 71 7f[ 	]*vpinterleavehw 0x1fc0\(%ecx\),%zmm5,%zmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 cf 69 72 80[ 	]*vpinterleavehw -0x2000\(%edx\),%zmm5,%zmm6\{%k7\}\{z\}
#pass
