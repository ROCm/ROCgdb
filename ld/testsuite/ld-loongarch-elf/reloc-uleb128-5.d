#name: five-byte ULEB128 relocation
#source: reloc-uleb128-5.s
#ld: -e 0
#objdump: -s -j .data

.*:     file format .*

Contents of section \.data:
 [0-9a-f]+ 80828080 00 +.*
