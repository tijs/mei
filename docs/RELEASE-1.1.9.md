# Mei 1.1.9

Majorana 1 uses less CPU between questions. The model stays loaded, and you can keep your existing setup and download. Other models are unchanged.

The bundled Metal helper periodically asks macOS to keep GPU memory ready. Mei now shortens the period when the helper repeats those requests after GPU work ends. New GPU work renews the period automatically. The helper uses a countdown, so the exact timing depends on the Mac.

## Idle CPU measurements

On a 32 GiB M1 Max we launched each version, asked for a short reply, waited five minutes without sending any requests and asked the same question again. The helper binary was identical. We measured CPU time used by the server process.

| Measurement | 1.1.8 | 1.1.9 |
| --- | ---: | ---: |
| CPU time during five idle minutes | 15.16 s | 0.98 s |
| Time for the next reply | 5.00 s | 5.20 s |

The idle interval used about 94% less CPU time in this test. The next reply took 0.20 seconds longer in this single comparison. Both versions returned the same answer, reasoning and token counts. Resident memory was similar. We did not measure battery life or test on a physical 16 GB Mac.

## Mixed use

We also tested the two residency settings directly with the signed helper. Each run included 12 requests, six streamed, with five pauses totaling 88 seconds. We repeated the comparison in reverse order. The pauses used an average of 4.67 CPU seconds with the previous setting and 2.22 with the new setting.

Total time answering requests varied by run, with no consistent speed change. Content, reasoning, finish reasons and token counts matched throughout. Three requests still exhausted their 384-token reply limit during reasoning in each run.
