# C2 QA normalization

K14 runs 80 blocks with four PEs each. Rank `r` runs on physical core
`30 * (r % 4) + r // 4`. Each Block reads the 2560-byte BF16 row
at rank divided by ten (rounded down) from the local 20,480-byte HC QA result and the first 256 bytes of the Window model record as BF16
gamma lane `r % 10`. The two scalar arguments are rank and the disabled
BF16 publication flag. The Flash normalization epsilon is 1e-20.

Entry slots 481–560 hold 132-byte packets in rank order. K14 writes 128
code bytes followed by four scale bytes. K226 consumes those packets.
The packet has no gamma prefix or writable padding.

## Independent and token-zero entries

For one to eight tokens, N is ten times the number of tokens. The three
N-element columns are outputs, local QA inputs and read-only 256-byte
gamma records. The scalar words always give the publication switch,
token count and N physical core IDs packed eight per word. Rank r takes
row r / 10 and channels 128 × (r % 10) through 128 × (r % 10) + 127.
The standalone build uses epsilon 1e-6.

With BF16 publication, K14 owns 388 bytes. It writes the 256 BF16
bytes first, then the 128 codes and four scale bytes. Without BF16
publication its only output is the 132-byte packet. Gamma has a separate
allocation identity. Token-zero Q consumers use only the packet slices
and wait for the ten producer blocks through their declared inputs.
