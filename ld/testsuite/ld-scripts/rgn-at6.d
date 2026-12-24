#source: rgn-at6.s
#ld: -T rgn-at6.t --no-error-rwx-segments
#objdump: -h --wide
#xfail: hppa*64*-*-hpux*
# Test that lma is aligned as for vma when lma_region==region.
# FAILS on hppa64-hpux because elf64_hppa_modify_segment_map sets p_paddr to 0.

#...
.* 0+10000 +0+10000 .*
.* 0+10100 +0+10100 .*
