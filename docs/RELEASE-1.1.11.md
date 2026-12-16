# Mei 1.1.11

If your app repeatedly sends Majorana 1 the same long reference document,
follow-up questions can start answering sooner. Keep your existing setup and
model. This change is automatic on an M1 Max with at least 32 GiB of memory
and the 8,192-token window. The 16 GB setup and other models are unchanged.

## What Mei keeps

For eligible chat prompts longer than 2,308 tokens, the helper remembers the
first 2,048 token IDs. After a second consecutive match it saves one snapshot
in memory. A third matching request can reuse it and process the rest of the
prompt normally. A different prefix, an explicit cache override or an
interrupted request breaks the sequence.

The snapshot needs about 268 MiB in our tests. It expires after five minutes
idle. The helper checks for normal memory pressure and at least 4 GiB of
available memory. It skips short prompts and prompts with a detected user
message starting inside the prefix. Nothing is written to disk.

## Measurements

On a 32 GiB M1 Max we asked ten questions about two synthetic lists of 260
records. One value changed near the end of each list. The 1.1.10 helper took
597 seconds and the candidate took 360 seconds. Six requests reused a prefix.
Both returned all ten correct codes with identical replies and reasoning.
Shorter lists of 184 records saw no hits and took 466 and 470 seconds.
Each timing covers one run, excluding startup, at temperature zero with a
512-token reply limit.

The [lookup probe](https://github.com/tijs/mei/blob/v1.1.11/tools/probe_majorana_prefix.py)
reproduces the longer test on an isolated server. The [benchmark comparison](https://mei.computer/#benchmarks)
uses the earlier 1.1.10 release for Majorana. This update does not expand the
[API scope](https://github.com/tijs/mei/blob/v1.1.11/docs/OPENAI-COMPATIBILITY.md).
