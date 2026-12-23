#name: relax align addend underflow
#source: relax-align-range.s
#as: --defsym CASE=3
#ld: -e 0
#error: .*R_LARCH_ALIGN addend 0 has invalid alignment exponent 0
#error: .*can't relax section: bad value
