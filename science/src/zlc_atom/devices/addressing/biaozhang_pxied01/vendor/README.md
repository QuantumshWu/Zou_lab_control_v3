# Biaozhang addressing card vendor files

A hardware scan for addressing cards (`addressing.biaozhang_pxied01`) calls
`Card_Find` in the addressing build's 64-bit `pxie.dll`: copy that DLL (the
vendor's `mult_atom_ra_xz_v2_1_1_a\pxie.dll`) into THIS folder, or create
`vendor.json` here with `{"pxie.dll": "C:/absolute/path/to/pxie.dll"}`.
A device row names its DLL itself (Init's "pxie.dll" field); a row found by the
scan is given the path the scan used.  The PCIe driver (Jungo WinDriver,
`WDAPI1020.dll`) is installed by the vendor's setup, not from here:
docs/devices/BIAOZHANG_ADDRESSING.md.

Vendor binaries are per-machine and never committed; git ignores everything
here except this README.
