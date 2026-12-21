#source: tlsle-partial-relax.s
#as: -march=rv64i
#ld: -melf64lriscv
#objdump: -d

#...
0+[0-9a-f]+ <partial>:
.*:[ 	]+[0-9a-f]+[ 	]+lui[ 	]+a0,0x0
.*:[ 	]+[0-9a-f]+[ 	]+add[ 	]+a0,a0,tp
.*:[ 	]+[0-9a-f]+[ 	]+ld[ 	]+a0,0\(a0\).*
.*:[ 	]+[0-9a-f]+[ 	]+ret

0+[0-9a-f]+ <full>:
.*:[ 	]+[0-9a-f]+[ 	]+ld[ 	]+a1,8\(tp\).*
.*:[ 	]+[0-9a-f]+[ 	]+ret
#pass
