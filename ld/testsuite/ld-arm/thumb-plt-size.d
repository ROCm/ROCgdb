#source: blank.s RUN_OBJCOPY
#source: thumb-plt-size.s
#objcopy_objects: -R .ARM.attributes
#name: Thumb PLT size after attribute merging
#ld: -shared --section-start=.plt=0x1000 --section-start=.text=0x2000 --section-start=.got=0x8000
#objdump: -h -d -j .plt
#skip: *-*-pe *-*-wince *-*-vxworks armeb-*-* *-*-gnueabihf *-*-musleabihf

# The first input has no .ARM.attributes; the second specifies a
# Thumb-only architecture with Thumb-2 support.  PLT sizing must use
# the merged output attributes, reserving a 16-byte header and three
# 16-byte entries rather than a 20-byte ARM header and three 12-byte
# entries.

.*: +file format .*arm.*

Sections:
Idx Name +Size +VMA +LMA +File off +Algn
 +0 .plt +00000040 +00001000 +00001000 +[0-9a-f]+ +2\*\*2
 +CONTENTS, ALLOC, LOAD, READONLY, CODE

Disassembly of section \.plt:

00001000 <\.plt>:
 +1000:	b500      	push	{lr}
 +1002:	f8df e008 	ldr.w	lr, \[pc, #8\]	@ 100c <\.plt\+0xc>
 +1006:	44fe      	add	lr, pc
 +1008:	f85e ff08 	ldr.w	pc, \[lr, #8\]!
 +100c:	00006ff4 	\.word	0x00006ff4

00001010 <baz@plt>:
 +1010:	f646 7cf0 	movw	ip, #28656	@ 0x6ff0
 +1014:	f2c0 0c00 	movt	ip, #0
 +1018:	44fc      	add	ip, pc
 +101a:	f8dc f000 	ldr.w	pc, \[ip\]
 +101e:	e7fc      	b.n	101a <baz@plt\+0xa>

00001020 <foo@plt>:
 +1020:	f646 7ce4 	movw	ip, #28644	@ 0x6fe4
 +1024:	f2c0 0c00 	movt	ip, #0
 +1028:	44fc      	add	ip, pc
 +102a:	f8dc f000 	ldr.w	pc, \[ip\]
 +102e:	e7fc      	b.n	102a <foo@plt\+0xa>

00001030 <bar@plt>:
 +1030:	f646 7cd8 	movw	ip, #28632	@ 0x6fd8
 +1034:	f2c0 0c00 	movt	ip, #0
 +1038:	44fc      	add	ip, pc
 +103a:	f8dc f000 	ldr.w	pc, \[ip\]
 +103e:	e7fc      	b.n	103a <bar@plt\+0xa>
