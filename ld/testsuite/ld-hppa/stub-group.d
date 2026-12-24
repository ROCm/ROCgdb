#name: hppa64 long branch stub
#source: stub-group.s
#ld: -e _start
#objdump: -d

.*:     file format .*

#...
.*:	e8 20 00 00 	b,l .*,r1
.*:	28 20 .* 	addil L%.*,r1,r1
.*:	34 21 .* 	ldo .*\(r1\),r1
.*:	e8 20 d0 02 	bve,n \(r1\)
#pass
