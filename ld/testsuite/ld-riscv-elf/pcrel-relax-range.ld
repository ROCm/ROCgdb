ENTRY (_start)
SECTIONS
{
  .text 0x10000 : ALIGN (0x1000) { *(.text .text.*) }
  .sdata 0x20000 : { *(.sdata) }
  script_sym = ADDR (.text) + 0x10000;
}
