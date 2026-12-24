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
	movk	x0, #:gotoff_g0_nc:data+1
	movk	x0, #:gotoff_g0_nc:data-1
	movk	x0, #:gotoff_g0_nc:data+0
	movk	x0, #:gotoff_g0_nc:data-0
	movz	x0, #:gotoff_g1:data+1
	movz	x0, #:gotoff_g1:data-1
	movz	x0, #:gotoff_g1:data+0
	movz	x0, #:gotoff_g1:data-0
	ldr	x0, [x0, #:gotoff_lo15:data+1]
	ldr	x0, [x0, #:gotoff_lo15:data-1]
	ldr	x0, [x0, #:gotoff_lo15:data+0]
	ldr	x0, [x0, #:gotoff_lo15:data-0]
	ldr	x0, [x0, #:gotpage_lo15:data+1]
	ldr	x0, [x0, #:gotpage_lo15:data-1]
	ldr	x0, [x0, #:gotpage_lo15:data+0]
	ldr	x0, [x0, #:gotpage_lo15:data-0]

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
	movk	x0, #:tlsgd_g0_nc:tls+1
	movk	x0, #:tlsgd_g0_nc:tls-1
	movk	x0, #:tlsgd_g0_nc:tls+0
	movk	x0, #:tlsgd_g0_nc:tls-0
	movz	x0, #:tlsgd_g1:tls+1
	movz	x0, #:tlsgd_g1:tls-1
	movz	x0, #:tlsgd_g1:tls+0
	movz	x0, #:tlsgd_g1:tls-0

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
	movk	x0, #:gottprel_g0_nc:tls+1
	movk	x0, #:gottprel_g0_nc:tls-1
	movk	x0, #:gottprel_g0_nc:tls+0
	movk	x0, #:gottprel_g0_nc:tls-0
	movz	x0, #:gottprel_g1:tls+1
	movz	x0, #:gottprel_g1:tls-1
	movz	x0, #:gottprel_g1:tls+0
	movz	x0, #:gottprel_g1:tls-0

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
	movk	x0, #:tlsdesc_off_g0_nc:tls+1
	movk	x0, #:tlsdesc_off_g0_nc:tls-1
	movk	x0, #:tlsdesc_off_g0_nc:tls+0
	movk	x0, #:tlsdesc_off_g0_nc:tls-0
	movz	x0, #:tlsdesc_off_g1:tls+1
	movz	x0, #:tlsdesc_off_g1:tls-1
	movz	x0, #:tlsdesc_off_g1:tls+0
	movz	x0, #:tlsdesc_off_g1:tls-0

	.data
	.space	8
data:
	.xword	0

	.section .tdata, "awT", @progbits
	.space	8
tls:
	.xword	0
