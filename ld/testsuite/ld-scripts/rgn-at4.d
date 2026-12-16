# name: rgn-at4
# source: rgn-at.s
# ld: -T rgn-at4.t --no-error-rwx-segments
# objdump: -w -h
# xfail: hppa*64*-*-hpux* rx-*-*
#   FAILS on the RX because the linker has to set LMA == VMA for the
#   Renesas loader.
#   FAILS on hppa64-hpux because elf64_hppa_modify_segment_map sets
#   p_paddr to 0.

.*:     file format .*

Sections:
Idx +Name +Size +VMA +LMA +File off +Algn +Flags
  0 .text +0+[0-9a-f][0-9a-f] +0+0010000 +0+0020000 +.*
  1 .data +0+[0-9a-f][0-9a-f] +0+00100[0-9a-f]+ +0+00200[0-9a-f]+ +.*
  2 .bss +0+[0-9a-f][0-9a-f] +0+00100[0-9a-f]+ +0+00200[0-9a-f]+ +.*
  3 .trail +0+[0-9a-f][0-9a-f] +0+00100[0-9a-f]+ +0+00200[0-9a-f]+ +.*
