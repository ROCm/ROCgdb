	.text
	.globl	_start
_start:
	/* R_390_TLS_GDCALL marks a 6-octet brasl, which runs past this
	   4-octet section.  */
	.long	0
	.reloc	0, R_390_TLS_GDCALL, tv
	.section .tbss,"awT",@nobits
tv:	.zero	4
