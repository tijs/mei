# Mei 1.1.3

Mei now recognizes the same model after a restart when its folder is a symbolic link. If you already keep your weights on a local APFS drive and use `--kv-cache-dir`, keep your launch command. Previously, restarting could leave a second copy of the same cache entries on disk.

Mei checks the actual model directory and file identities before and after loading. It declines persistent reuse if the link changes during those checks or the files cannot be identified reliably. Replacing the bundle with a separate copy starts a fresh cache identity. Older entries stay subject to the existing disk budget. Temporary caches and the model weights are unchanged.

## Restart test

We replayed 12 requests after restarting each server with a copy of its own cache. This is a repeat-workload test. A new conversation will generally reuse less. Times exclude model loading and a warm-up.

| Model | Previous behavior | Linked directory fix | Duplicate cache data avoided |
| --- | ---: | ---: | ---: |
| Qwen4 35B-A3B | 67.2 s | 26.2 s | 2.09 GB |
| Gemma 4 E4B | 38.4 s | 19.6 s | 2.34 GB |
| Groot 19B-A3B with thinking off | 36.4 s | 22.5 s | 2.90 GB |

Each row compares one restart per build on a 32 GiB M1 Max, macOS 27.2.1, with the same external APFS drive, pinned model files and explicit cache settings. We rebuilt the 1.1.2 source and the fix with Xcode 27.3 and identical Metal libraries. The last column counts indexed payload bytes, in decimal gigabytes. The fix kept one set of entries in each case.

We used temperature zero and compared the full response choices and token counts on each request. The two builds matched on the original and restarted runs. With a separate copy of the Gemma weights, the first request correctly reused zero tokens. A second Groot check with thinking on also matched between builds, but its 40-token reply cap left 10 of 12 answers empty. A cache hit does not guarantee a complete answer.

For directory permissions and supported layouts see [runtime policies](RUNTIME-POLICIES.md).
