OUTPUT_ARCH(s390:64-bit)
ENTRY(_start)
SECTIONS
{
  /DISCARD/ : { *(.discard.*) }

  . = 0x10000;
  .text : { *(.text) }
  . = 0x20000;
  .got     : { *(.got) }
  .got.plt : { *(.got.plt) }
  . = 0x30000;
  .data : { *(.data) *(.data.*) }
}
