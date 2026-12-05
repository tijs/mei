# Generation lifecycle: handoff and release gates

Integrated base: `62c7a78` (0.24.0). No backend revision, kernel default,
concurrency default, or package version change. `ba6104b` passed offline tests
but failed guarded persistent-cache startup twice before readiness. The metadata-only namespace in `df0b1f4` passed the matched startup and
serving gates. See the [0.25.0 release evidence and exclusions](RELEASE-0.25.0.md).

1. Wait for explicit handoff from the active qualification owner. Reconcile
   that session’s final main revision with this branch in this worktree only.
   Inspect changes to admission, spill and the vMLX pin before integrating.
   Record the exact integrated commits and build/Metal provenance. Use a fresh
   scratch directory, private port, logs and disposable cache roots.
2. Run the offline suite per `RELEASE-RUNBOOK.md`, including
   `GenerationBoundaryTests`, `EngineRuntimeFailureTests`, context admission,
   scheduler replay, grammar/schema, streamed tool arguments and runtime policy.
   Do not substitute syntax checks or historical results for a successful build.
3. Run real server acceptance and tool/JSON probes on the packaged candidate.
   Compare the same-pin control with matched prompts for buffered and streaming
   chat, raw completion, prefix reuse, image input, cancellation and recovery.
   Check natural stop, length, whitespace, token counts, malformed tool envelopes
   before/after first frame, and no success frame on failure.
4. Exercise a stalled reader and disconnect during prefill/decode. Verify
   bounded outstanding bytes, one slot release and recovery of reservations.
   A normally finished stream must close promptly even while cleanup continues.
   Repeat admission with and without a polling dashboard. Exercise warm restart
   under the same checkpoint and a cold miss under changed same-shape weights
   with the same alias, token prefix and explicit disk directory.
5. Measure **before deciding to ship**: persistent-cache startup (including the
   namespace checks), cold/warm TTFT, decode rate, post-answer tail, peak footprint,
   structured generation and long streamed tool arguments. Use matched control
   and candidate runs with logging both off and on. Review resident and spill
   behavior with the other session's selected configuration. Do not promote a
   regression or infer model speedups from a parser change alone.
6. Only after these gates pass, pick the next version relative to integrated
   main and follow the release runbook, including package and installation checks.
