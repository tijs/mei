# Mei 1.1.12

Mei uses less temporary memory when it checks Majorana 1 at startup.
Keep your existing model and setup. No download of the model is needed.

Mei checks the full SHA-256 digest before starting the model. The previous
verification loop read 4 MiB at a time, but the system could keep all those
chunks in memory until the loop finished. Mei now releases each chunk before
reading the next one.

## Measurements

On a 32 GiB M1 Max, we ran the verification loop in isolation twice per
version, reversing the order. Both versions read all 5,708,831,072 bytes
and produced the expected digest every time.

| Verification loop | Process footprint at end of read | Time |
| --- | ---: | ---: |
| 1.1.11 | 5.34 GiB | 2.91–2.94 s |
| 1.1.12 | 6.2 MiB | 2.60 s |

We also launched both release builds with a saved Majorana setup. At about
2.6 seconds into startup, the sampled process footprint was 4,768 MiB with
1.1.11 and 7 MiB with 1.1.12. Both runs returned the expected answer from
a 6,536-token prompt and rejected a 9,116-token prompt.

The savings apply during verification. The memory needed to run
the model and its context limit are unchanged. We have yet to test on a
physical 16 GB Mac.
