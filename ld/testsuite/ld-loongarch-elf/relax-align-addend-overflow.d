#name: relax align addend overflow
#source: relax-align-range.s
#as: --defsym CASE=4
#ld: -e 0
#error: .*R_LARCH_ALIGN addend 0x40 has invalid alignment exponent 64
#error: .*can't relax section: bad value
