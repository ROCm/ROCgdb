#source: orphan-9.s
#ld: -N -T orphan-9.ld --no-warn-rwx-segments
#objdump: -h
#xfail: [uses_genelf] hppa*64*-*-hpux*
# hppa64-hpux fails since elf64_hppa_modify_segment_map sets p_paddr to 0.

#...
  . \.text         0+(08|10)  [0-9a-f]+  0+200 .*
#...
  . \.data         0+(08|10)  [0-9a-f]+  0+300 .*
#...
  . \.data\.1       0+8  [0-9a-f]+  0+3(0|1)[0-9a-f] .*
#pass
