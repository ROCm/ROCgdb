#as: -march=rv32ic
#objdump: -d -j .text -j .riscv.jvt -Mno-aliases

.*:[ 	]+file format .*

Disassembly of section \.text:

0+000 <xwchc_code>:
[ 	]+0:[ 	]+a002[ 	]+qk\.c\.sh[ 	]+s0,0\(s0\)

0+002 <jvt_fallback>:
[ 	]+2:[ 	]+a002[ 	]+cm\.jt[ 	]+0 # 4 <jvt_target>

0+004 <jvt_target>:
[ 	]+4:[ 	]+8082[ 	]+c\.jr[ 	]+ra

Disassembly of section \.riscv\.jvt:

0+000 <__jvt_base\$>:
[ 	]+0:[ 	]+00000004[ 	]+jvt\.jt\[0\]:[ 	]+jvt_target
