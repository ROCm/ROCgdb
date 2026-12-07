/* Test for parse_symbols: a valid S_LABEL32 record (6 bytes) followed
   by 2 trailing bytes (0xFFFE).  calculate_symbols_size exits its loop
   (size=2 < sizeof(uint32_t)=4) and returns true, so parse_symbols is
   called.  In the unfixed code, parse_symbols uses
   while (size >= sizeof(uint16_t)) which enters the loop with 2 bytes
   remaining, then reads past the buffer (heap-buffer-overflow).
   With the fix (while (size >= sizeof(uint32_t))), the loop exits
   before processing the trailing bytes.  */

	.equ CV_SIGNATURE_C13, 4
	.equ DEBUG_S_SYMBOLS, 0xf1
	.equ S_LABEL32, 0x1105

	.section ".debug$S", "rn"
	.long CV_SIGNATURE_C13
	.long DEBUG_S_SYMBOLS
	.long .syms_end - .syms_start

.syms_start:
	.short 4
	.short S_LABEL32
	.short 0
	.short 0xFFFE
.syms_end:
