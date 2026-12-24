#source: pr35029-3.s
#as: -march=rv32ic -mabi=ilp32
#ld: -melf32lriscv -Tpr35029-3.ld
#objdump: -d -Mno-aliases

.*:[ 	]+file format .*

#...
0+17fa <_start>:
[ 	]+17fa:[ 	]+[0-9a-f]+[ 	]+jal[ 	]+ra,ff8 <far-0x8>
#...
