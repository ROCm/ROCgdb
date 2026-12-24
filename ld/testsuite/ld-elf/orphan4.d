#source: orphan4.s
#ld: -T orphan4.ld
#objdump: -h
#xfail: hppa*64*-*-hpux*
# hppa64-hpux fails since elf64_hppa_modify_segment_map sets p_paddr to 0.

#...
  . \.foo          0+1  0+1000  0+1000  .*  2\*\*0
#pass
