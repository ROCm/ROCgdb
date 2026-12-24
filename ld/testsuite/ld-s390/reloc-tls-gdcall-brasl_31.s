	.text
	.globl	_start
_start:
	/* The first four octets of a brasl, marked as a TLS call: the
	   GD->LE transition rewrites all six octets of it, which run past
	   this 4-octet section.  */
	.long	0xc0e50000
	.reloc	0, R_390_TLS_GDCALL, tv
	.section .tbss,"awT",@nobits
tv:	.zero	4
