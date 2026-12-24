# Check that assembler-generated local labels are not reported as functions.
#name: local label is not a function symbol
#ld: -e main
#error_output: local-label-function-sym.l
