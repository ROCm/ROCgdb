MEMORY
{
  A (rx) : ORIGIN = 0x1000, LENGTH = 4K
  B (rx) : ORIGIN = 0x101004, LENGTH = 4K
}
SECTIONS
{
  .text : { *(.text.a) *(.text.b) } > A
  .far : { *(.text.far) } > B
}
