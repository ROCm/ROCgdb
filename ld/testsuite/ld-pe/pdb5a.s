/* Test source for malformed .debug$S symbol record.  The symbol record's
   length field is 0xFFFE, so that bfd_getl16() + sizeof(uint16_t) produces
   0x10000, which wraps to 0 when stored in a uint16_t.  The linker should
   reject this input rather than entering an infinite loop or reading out
   of bounds.  */

	.equ CV_SIGNATURE_C13, 4
	.equ DEBUG_S_SYMBOLS, 0xf1

	.text

	.global foo
foo:
	.secrel32 bar

	.data

	.global bar
bar:
	.long 0x9abcdef0

	.section ".debug$S", "rn"
	.long CV_SIGNATURE_C13
	.long DEBUG_S_SYMBOLS
	.long .syms_end - .syms_start

.syms_start:
	.short 0xFFFE
	.short 0x0006
.syms_end:
