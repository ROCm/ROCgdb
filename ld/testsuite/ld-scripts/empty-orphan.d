#source: empty-orphan.s
#ld: -T empty-orphan.t
#readelf: -l --wide
#xfail: hppa*64*-*-hpux*
# hppa64-hpux fails since elf64_hppa_modify_segment_map alters PHDR layout.
#...
 +LOAD +[x0-9a-f]+ [x0]+70000000 [x0]+70000000 [x0]+(2|4|8|10|20|40|80) .*
#pass
