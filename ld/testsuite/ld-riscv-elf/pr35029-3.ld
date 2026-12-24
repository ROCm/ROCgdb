MEMORY
{
  B (rx) : ORIGIN = 0x1000, LENGTH = 4K
  A (rx) : ORIGIN = 0x17fa, LENGTH = 4K
}
SECTIONS
{
  .far : { *(.text.far) } > B
  .text : { *(.text) } > A
}
