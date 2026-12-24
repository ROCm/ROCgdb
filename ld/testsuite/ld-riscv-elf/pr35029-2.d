#source: pr35029.s
#as: -march=rv32ic -mabi=ilp32
#ld: -melf32lriscv -Tpr35029-2.ld
#objdump: -d -Mno-aliases

.*:[ 	]+file format .*


Disassembly of section \.text:

0+1000 <_start>:
[ 	]+1000:[ 	]+[0-9a-f]+[ 	]+c\.jal[ 	]+100c <near>
[ 	]+1002:[ 	]+[0-9a-f]+[ 	]+auipc[ 	]+ra,0x100
[ 	]+1006:[ 	]+[0-9a-f]+[ 	]+jalr[ 	]+ra,2\(ra\) # 101004 <far>
#...
