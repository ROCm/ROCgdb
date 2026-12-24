MEMORY
{
  A (rx) : ORIGIN = 0x1000, LENGTH = 4K
  B (rx) : ORIGIN = 0x1804, LENGTH = 4K
}
SECTIONS
{
  /* End .text exactly at ORIGIN (B), so .far looks like it follows.  */
  .text : { *(.text.a) *(.text.b) . += 0x7f0; } > A
  .far : { *(.text.far) } > B
}
