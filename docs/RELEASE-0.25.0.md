# Mei 0.25.0 — generation lifecycle and persistent cache isolation

A successful stream can finish before GPU cleanup does. Mei now explicitly keeps
its scheduler slot and reservation until the backend producer drains, without
making the HTTP client wait for cache persistence. Buffered chat, streamed chat
and raw completions share the same execution and terminal-error handling.
There is no backend re-pin, kernel change or concurrency-default change.

## Client and operator changes

- Malformed tool envelopes are errors, even when decoding reached EOS. Before
  any visible frame Mei sends an HTTP error; after a visible frame it sends an
  in-band error without a successful `[DONE]`.
- HTTP/1 connections serve one request and advertise `Connection: close`.
  A slow reader that would exceed 4 MiB of outstanding SSE writes is disconnected
  rather than silently losing deltas. Reading clients may receive more than
  4 MiB in total; the limit is on unflushed data.
- Expect a cold disk prefix cache on upgrade. On local APFS, unchanged flat
  checkpoint installations can restore KV across launches. A replaced checkpoint
  under the same served name must miss. Copies may conservatively miss even
  when byte-identical; unsupported layouts and volumes use instance-only keys.
  Do not modify a bundle while loaded. Mei does not reread weight payloads to
  determine this identity.
- `/v1/mei/status` no longer advances the swap detector used for admission.
  `--request-log PATH` adds `PATH.lifecycle.jsonl`; join on `request_id` to
  distinguish request receipt, preparation, response flush and slot release.
  A flush is a server-side observation, not a client acknowledgement.
- Structured requests reuse their validated format. Inkling tool-argument
  deltas are parsed incrementally and still checked against the completed call.

## Qualification

Measured against packaged 0.24.0 on a 32 GiB M1 Max. These are scoped parity
checks, **not** a general speedup claim.

- Qwen 3-bit, explicit disk cache: all 12 paired buffered, streamed and raw
  outputs and finishes matched. Peak footprint was 15.08 GiB for both, with no
  swap growth. Warm buffered decode was 66.43 vs 66.24 tok/s (three timed trials
  per mode). Both packages restored 400/407 tokens on a first request after
  restart. Changing one payload bit in a valid same-shape checkpoint under the
  same served ID gave the candidate zero restored tokens.
- Qwen passed 10 live acceptance tests and 13 API probes. A local vision model
  answered all four buffered/streamed color probes correctly. A stalled reader
  saw no `[DONE]`; a reading client received all 160 frames and one `[DONE]`.
- Named vocabulary-Q4 Inkling retained its qualified 24-page selective SSD
  default. All 11 paired long-context streams matched; median warm time to the
  first **streamed token** was 5.282 vs 5.294 s. The fixture generated reasoning,
  not visible answer text. Tool calls, disconnect recovery and scratch-failure
  recovery passed. Inkling still rejects unsupported schema requests explicitly.
- Offline: 568 passed, four external-fixture cases skipped, no failures.
  The full Inkling quality sweep, quota injection, cross-version cache migration
  and image-conditioned tools/schemas were not rerun. No claim is made for
  untested hosts or model configurations.
