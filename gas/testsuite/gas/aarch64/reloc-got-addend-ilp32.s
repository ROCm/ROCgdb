	.text

	/* GDAT relocations.  */
	ldr	x0, :got:data+1
	ldr	x0, :got:data-1
	ldr	x0, :got:data+0
	ldr	x0, :got:data-0
	adrp	x0, :got:data+1
	adrp	x0, :got:data-1
	adrp	x0, :got:data+0
	adrp	x0, :got:data-0
	ldr	x0, [x0, #:got_lo12:data+1]
	ldr	x0, [x0, #:got_lo12:data-1]
	ldr	x0, [x0, #:got_lo12:data+0]
	ldr	x0, [x0, #:got_lo12:data-0]
	ldr	x0, [x0, #:gotpage_lo14:data+1]
	ldr	x0, [x0, #:gotpage_lo14:data-1]
	ldr	x0, [x0, #:gotpage_lo14:data+0]
	ldr	x0, [x0, #:gotpage_lo14:data-0]

	/* GTLSIDX relocations.  */
	adr	x0, :tlsgd:tls+1
	adr	x0, :tlsgd:tls-1
	adr	x0, :tlsgd:tls+0
	adr	x0, :tlsgd:tls-0
	adrp	x0, :tlsgd:tls+1
	adrp	x0, :tlsgd:tls-1
	adrp	x0, :tlsgd:tls+0
	adrp	x0, :tlsgd:tls-0
	add	x0, x0, #:tlsgd_lo12:tls+1
	add	x0, x0, #:tlsgd_lo12:tls-1
	add	x0, x0, #:tlsgd_lo12:tls+0
	add	x0, x0, #:tlsgd_lo12:tls-0

	/* GTPREL relocations.  */
	ldr	x0, :gottprel:tls+1
	ldr	x0, :gottprel:tls-1
	ldr	x0, :gottprel:tls+0
	ldr	x0, :gottprel:tls-0
	adrp	x0, :gottprel:tls+1
	adrp	x0, :gottprel:tls-1
	adrp	x0, :gottprel:tls+0
	adrp	x0, :gottprel:tls-0
	ldr	x0, [x0, #:gottprel_lo12:tls+1]
	ldr	x0, [x0, #:gottprel_lo12:tls-1]
	ldr	x0, [x0, #:gottprel_lo12:tls+0]
	ldr	x0, [x0, #:gottprel_lo12:tls-0]

	/* GTLSDESC relocations.  */
	ldr	x0, :tlsdesc:tls+1
	ldr	x0, :tlsdesc:tls-1
	ldr	x0, :tlsdesc:tls+0
	ldr	x0, :tlsdesc:tls-0
	adr	x0, :tlsdesc:tls+1
	adr	x0, :tlsdesc:tls-1
	adr	x0, :tlsdesc:tls+0
	adr	x0, :tlsdesc:tls-0
	adrp	x0, :tlsdesc:tls+1
	adrp	x0, :tlsdesc:tls-1
	adrp	x0, :tlsdesc:tls+0
	adrp	x0, :tlsdesc:tls-0
	ldr	x0, [x0, #:tlsdesc_lo12:tls+1]
	ldr	x0, [x0, #:tlsdesc_lo12:tls-1]
	ldr	x0, [x0, #:tlsdesc_lo12:tls+0]
	ldr	x0, [x0, #:tlsdesc_lo12:tls-0]
	add	x0, x0, #:tlsdesc_lo12:tls+1
	add	x0, x0, #:tlsdesc_lo12:tls-1
	add	x0, x0, #:tlsdesc_lo12:tls+0
	add	x0, x0, #:tlsdesc_lo12:tls-0

	.data
	.space	4
data:
	.word	0

	.section .tdata, "awT", @progbits
	.space	4
tls:
	.word	0
