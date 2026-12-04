# Mei 0.22.0

Buffered chat now preserves the model's leading and trailing whitespace.
This keeps code indentation intact and brings buffered chat into line with
streaming when a stop string ends the response.

Pass `--kv-spill-dir DIR` to put active attention pages in an existing
writable directory on an SSD. Mei checks capacity on that volume and reports
the resolved directory under `activeKVSpill.directory` in
`/v1/mei/status`. The default is the system temporary directory.
`--kv-cache-dir` still configures the reusable disk prefix cache.

On a 32 GiB M1 Max, the packaged build preserved leading newlines and
reasoning in buffered and streamed Ornith replies, with and without a
stop string. An Ornith request with 28,671 prompt tokens and one output
token used the selected spill directory and released its reservation.
Mei rejected the same request with one more prompt token.
