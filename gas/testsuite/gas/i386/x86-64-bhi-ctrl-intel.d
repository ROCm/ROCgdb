#objdump: -dw -Mintel
#name: x86_64 BHI_CTRL insns (Intel disassembly)
#source: x86-64-bhi-ctrl.s

.*: +file format .*

Disassembly of section \.text:

#...
[a-f0-9]+ <_intel>:
[ 	]*[a-f0-9]+:[ 	]*f3 48 0f 1e f8[ 	]*ibhf
[ 	]*[a-f0-9]+:[ 	]*f3 d5 88 1e f8[ 	]*\{rex2\} ibhf
#pass
