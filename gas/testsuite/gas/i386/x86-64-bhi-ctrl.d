#objdump: -dw
#name: x86_64 BHI_CTRL insns

.*: +file format .*

Disassembly of section \.text:

0+ <_start>:
[ 	]*[a-f0-9]+:[ 	]*f3 48 0f 1e f8[ 	]*ibhf
[ 	]*[a-f0-9]+:[ 	]*f3 d5 88 1e f8[ 	]*\{rex2\} ibhf
#pass
