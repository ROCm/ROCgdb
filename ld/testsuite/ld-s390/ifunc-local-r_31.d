#name: ld -r keeps relocations against a local IFUNC symbol (31-bit)
#as: -m31
#ld: -r -melf_s390
#readelf: -rW

Relocation section '\.rela\.text' at .*
 +Offset +Info +Type +.*
[0-9a-f]+ +[0-9a-f]+ +R_390_PLT16DBL +[0-9a-f]*ifn\(\) +ifn \+ 2

Relocation section '\.rela\.data' at .*
 +Offset +Info +Type +.*
[0-9a-f]+ +[0-9a-f]+ +R_390_32 +[0-9a-f]*ifn\(\) +ifn \+ 0
