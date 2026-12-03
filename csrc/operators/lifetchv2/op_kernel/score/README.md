# LIv2 score source

These arch35 files are extracted from the checked-in native LI experiment at
`70682b3b`, based on CANN ops-transformer v9.2.0
(`dff221330eecd2132233b1e73ed1072cd8925140`).

The Cube and vector tile operations come from that implementation. V2 supplies
one history range at a time, drains the credits at range end, and writes score
tiles directly to the full batch's row/query score matrix. This score kernel
does not run TopK.
