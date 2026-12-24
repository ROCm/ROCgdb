#source: rgn-at6.s
#ld: -T rgn-at9.t --no-error-rwx-segments
#objdump: -h --wide
#xfail: hppa*64*-*-hpux* rx-*-*
# Test that lma is adjusted in case the section start vma is aligned and
# lma_region != region if requested by script.
# FAILS on hppa64-hpux because elf64_hppa_modify_segment_map sets p_paddr to 0.

#...
.* 0+10000 +0+20080 .*
.* 0+10100 +0+20180 .*
