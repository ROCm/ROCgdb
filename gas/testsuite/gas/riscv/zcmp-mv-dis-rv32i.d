#as: -march=rv32i_zcmp
#source: zcmp-mv-dis.s
#objdump: -d

.*:[	 ]+file format .*


Disassembly of section .text:

0+ <target>:
[	 ]*[0-9a-f]+:[	 ]+ad26[	 ]+cm\.mvsa01[	 ]+s2,s1
[	 ]*[0-9a-f]+:[	 ]+acaa[	 ]+cm\.mvsa01[	 ]+s1,s2
[	 ]*[0-9a-f]+:[	 ]+ad66[	 ]+cm\.mva01s[	 ]+s2,s1
[	 ]*[0-9a-f]+:[	 ]+acea[	 ]+cm\.mva01s[	 ]+s1,s2
[	 ]*[0-9a-f]+:[	 ]+ac22[	 ]+\.insn[	 ]+2, 0xac22
[	 ]*[0-9a-f]+:[	 ]+ace6[	 ]+cm\.mva01s[	 ]+s1,s1
[	 ]*[0-9a-f]+:[	 ]+aca2[	 ]+cm\.mvsa01[	 ]+s1,s0
