#name: ld -r keeps relocations against a local IFUNC symbol
#as: -m64
#ld: -r -melf64_s390
#readelf: -rW

Relocation section '\.rela\.text' at .*
 +Offset +Info +Type +.*
[0-9a-f]+ +[0-9a-f]+ +R_390_PLT32DBL +[0-9a-f]*ifn\(\) +ifn \+ 2

Relocation section '\.rela\.data' at .*
 +Offset +Info +Type +.*
[0-9a-f]+ +[0-9a-f]+ +R_390_64 +[0-9a-f]*ifn\(\) +ifn \+ 0
