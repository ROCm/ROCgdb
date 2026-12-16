#as: -march=rv32e_zcmp
#source: zcmp-mv-dis.s
#objdump: -d

.*:[	 ]+file format .*


Disassembly of section .text:

0+ <target>:
[	 ]*[0-9a-f]+:[	 ]+ad26[	 ]+\.insn[	 ]+2, 0xad26
[	 ]*[0-9a-f]+:[	 ]+acaa[	 ]+\.insn[	 ]+2, 0xacaa
[	 ]*[0-9a-f]+:[	 ]+ad66[	 ]+\.insn[	 ]+2, 0xad66
[	 ]*[0-9a-f]+:[	 ]+acea[	 ]+\.insn[	 ]+2, 0xacea
[	 ]*[0-9a-f]+:[	 ]+ac22[	 ]+\.insn[	 ]+2, 0xac22
[	 ]*[0-9a-f]+:[	 ]+ace6[	 ]+cm\.mva01s[	 ]+s1,s1
[	 ]*[0-9a-f]+:[	 ]+aca2[	 ]+cm\.mvsa01[	 ]+s1,s0
