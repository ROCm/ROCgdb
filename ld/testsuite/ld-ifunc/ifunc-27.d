#source: ifunc-27a.s
#source: ifunc-27b.s
#ld: -r
#readelf: -sW

#...
 +[0-9]+: +[0-9a-f]+ +[0-9]+ +IFUNC +GLOBAL +DEFAULT +[0-9]+ +do_it
#pass
