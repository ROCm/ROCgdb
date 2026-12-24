#as: -Aleon
#objdump: -dr -m sparc
#name: LEON instructions

.*: +file format .*

Disassembly of section .text:

0+ <foo>:
   0:	83 88 00 10 	pwr  %l0, %psr
   4:	83 88 00 00 	pwr  %g0, %psr
   8:	83 88 20 00 	pwr  %g0, %psr
   c:	83 88 3f ff 	pwr  -1, %psr

0+10 <stbar_test>:
  10:	81 43 c0 00 	stbar *
  14:	81 43 c0 00 	stbar *
  18:	81 43 c1 7f 	stbar  #WriteCombine|#Sync|#MemIssue|#Lookaside|#StoreStore|#LoadStore|#StoreLoad|#LoadLoad
  1c:	81 43 c1 7f 	stbar  #WriteCombine|#Sync|#MemIssue|#Lookaside|#StoreStore|#LoadStore|#StoreLoad|#LoadLoad
  20:	81 43 c0 40 	stbar  #Sync
  24:	81 43 c0 20 	stbar  #MemIssue
  28:	81 43 c0 10 	stbar  #Lookaside
  2c:	81 43 c0 08 	stbar  #StoreStore
  30:	81 43 c0 04 	stbar  #LoadStore
  34:	81 43 c0 02 	stbar  #StoreLoad
  38:	81 43 c0 01 	stbar  #LoadLoad
  3c:	81 43 c1 00 	stbar  #WriteCombine
