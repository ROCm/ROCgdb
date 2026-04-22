# Check 64bit BHI_CTRL instructions

	.text
_start:
	ibhf
	{rex2} ibhf

_intel:
	.intel_syntax noprefix
	ibhf
	{rex2} ibhf
