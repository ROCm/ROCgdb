#as: -O
#objdump: -dw
#name: x86_64 AVX10.3 VPINTERLEAVE optimized encoding with -O

.*: +file format .*

Disassembly of section \.text:

0+ <_start>:
[ 	]*[a-f0-9]+:[ 	]*c5 d1 68 f4[ 	]*vpunpckhbw %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 68 31[ 	]*vpunpckhbw \(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 68 b4 f4 00 00 00 10[ 	]*vpunpckhbw 0x10000000\(%rsp,%rsi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 68 71 80[ 	]*vpunpckhbw -0x80\(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 e6 55 08 68 c4[ 	]*vpinterleavehb %xmm4,%xmm5,%xmm16
[ 	]*[a-f0-9]+:[ 	]*62 fe 55 08 68 31[ 	]*vpinterleavehb \(%r17\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 0f 68 b4 f4 00 00 00 10[ 	]*vpinterleavehb 0x10000000\(%rsp,%rsi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 68 71 7f[ 	]*vpinterleavehb 0x7f0\(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 69 f4[ 	]*vpunpckhwd %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 69 31[ 	]*vpunpckhwd \(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 69 b4 f4 00 00 00 10[ 	]*vpunpckhwd 0x10000000\(%rsp,%rsi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 69 71 80[ 	]*vpunpckhwd -0x80\(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 e6 55 08 69 c4[ 	]*vpinterleavehw %xmm4,%xmm5,%xmm16
[ 	]*[a-f0-9]+:[ 	]*62 fe 55 08 69 31[ 	]*vpinterleavehw \(%r17\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 0f 69 b4 f4 00 00 00 10[ 	]*vpinterleavehw 0x10000000\(%rsp,%rsi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 69 71 7f[ 	]*vpinterleavehw 0x7f0\(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 60 f4[ 	]*vpunpcklbw %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 60 31[ 	]*vpunpcklbw \(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 60 b4 f4 00 00 00 10[ 	]*vpunpcklbw 0x10000000\(%rsp,%rsi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 60 71 80[ 	]*vpunpcklbw -0x80\(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 e6 55 08 60 c4[ 	]*vpinterleavelb %xmm4,%xmm5,%xmm16
[ 	]*[a-f0-9]+:[ 	]*62 fe 55 08 60 31[ 	]*vpinterleavelb \(%r17\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 0f 60 b4 f4 00 00 00 10[ 	]*vpinterleavelb 0x10000000\(%rsp,%rsi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 60 71 7f[ 	]*vpinterleavelb 0x7f0\(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 61 f4[ 	]*vpunpcklwd %xmm4,%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 61 31[ 	]*vpunpcklwd \(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 61 b4 f4 00 00 00 10[ 	]*vpunpcklwd 0x10000000\(%rsp,%rsi,8\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*c5 d1 61 71 80[ 	]*vpunpcklwd -0x80\(%rcx\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 e6 55 08 61 c4[ 	]*vpinterleavelw %xmm4,%xmm5,%xmm16
[ 	]*[a-f0-9]+:[ 	]*62 fe 55 08 61 31[ 	]*vpinterleavelw \(%r17\),%xmm5,%xmm6
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 0f 61 b4 f4 00 00 00 10[ 	]*vpinterleavelw 0x10000000\(%rsp,%rsi,8\),%xmm5,%xmm6\{%k7\}
[ 	]*[a-f0-9]+:[ 	]*62 f6 55 08 61 71 7f[ 	]*vpinterleavelw 0x7f0\(%rcx\),%xmm5,%xmm6
#pass
