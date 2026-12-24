#name: AArch64 GOT-entry relocations require zero addends
#as: -mabi=lp64
#error_output: reloc-got-addend.l
# This test is only valid on ELF based ports.
#notarget: *-*-*coff *-*-pe *-*-wince *-*-*aout* *-*-netbsd
