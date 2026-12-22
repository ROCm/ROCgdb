#name: s390 relocation field ending at the section end still links
#source: reloc-offset-fit_64.s
#as: -m64
#ld: -melf64_s390
#objdump: -s -j .data
#...
Contents of section \.data:
 [0-9a-f]+ [0-9a-f]{8} [0-9a-f]{8} .*
#pass
