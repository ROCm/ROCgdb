# Check that ADD6 and SUB6 preserve the high two DW_CFA_advance_loc
# opcode bits in a relocatable .eh_frame section.
#
# Before fix, full-byte arithmetic includes 0x40 and changes bits 7:6.
# After fix, only bits 5:0 are used (0x40 & 0x3f is 0); bits 7:6 come
# from the original byte.
#
#   ADD6 before  0x44 + (0x40 & 0xff) = 0x84  (DW_CFA_offset r4)
#   ADD6 after   0x44 + (0x40 & 0x3f) = 0x44  (DW_CFA_advance_loc 4)
#   SUB6 before  0x48 - (0x40 & 0xff) = 0x08  (DW_CFA_same_value)
#   SUB6 after   0x48 - (0x40 & 0x3f) = 0x48  (DW_CFA_advance_loc 8)
#objdump: --dwarf=frames
#name: LoongArch ADD6 and SUB6 relocations in .eh_frame
#source: reloc-addsub6.s

.*:     file format .*

Contents of the \.eh_frame section:

#...
[0-9a-f]+ [0-9a-f]+ [0-9a-f]+ FDE cie=0+ pc=.*
  DW_CFA_advance_loc: 4 to [0-9a-f]+
  DW_CFA_restore: r22 \(\$fp\)
  DW_CFA_advance_loc: 8 to [0-9a-f]+
  DW_CFA_nop
  DW_CFA_nop
  DW_CFA_nop
  DW_CFA_nop
#...
