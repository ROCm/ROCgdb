#as: -march=rv32ih_svinval
#source: svinval-h.s
#objdump: -d

.*:[ 	]+file format .*


Disassembly of section .text:

0+000 <.text>:
[ 	]+0:[ 	]+26b50073[ 	]+hinval.vvma[ 	]+a0,a1
[ 	]+4:[ 	]+66b50073[ 	]+hinval.gvma[ 	]+a0,a1
