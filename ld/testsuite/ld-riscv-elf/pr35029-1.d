#source: pr35029.s
#as: -march=rv32ic -mabi=ilp32
#ld: -melf32lriscv -Tpr35029-1.ld
#objdump: -d -Mno-aliases

.*:[ 	]+file format .*


Disassembly of section \.text:

0+1000 <_start>:
[ 	]+1000:[ 	]+[0-9a-f]+[ 	]+c\.jal[ 	]+1008 <near>
[ 	]+1002:[ 	]+[0-9a-f]+[ 	]+jal[ 	]+ra,1804 <far>
#...
