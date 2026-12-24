#name: AArch64 ILP32 GOT-entry relocations require zero addends
#as: -mabi=ilp32
#error_output: reloc-got-addend-ilp32.l
# This test is only valid on ELF based ports.
#notarget: *-*-*coff *-*-pe *-*-wince *-*-*aout* *-*-netbsd
