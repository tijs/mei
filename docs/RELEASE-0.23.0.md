# Mei 0.23.0

Inkling can use query-selected SSD reads during generation. Mei summarizes cold
KV pages as it writes them and reads the pages that score highest for the
current query. The first page, recent position-bias window and resident tail
remain visible.

On the vocabulary-Q4 bundle and a 32 GiB M1 Max, enable the tested eight-page
cold budget with:

```sh
VMLX_INKLING_SPILL_COLD_PAGES=8 mei --model inkling-2-mini-mei-q4 --cache-mode memory
```

Full-history attention remains the default. The opt-in can change generated
text and can omit evidence on a page that ranks too low. It works on fresh
requests and uses the existing context ceilings.

| Prompt tokens | Full-history decode | Selective decode | SSD bytes per output token |
| ---: | ---: | ---: | ---: |
| 28,500 | 2.55 tok/s | 4.72 tok/s | 906 MB to 336 MB |
| 49,088 | 1.58 tok/s | 4.73 tok/s | 1,578 MB to 336 MB |

Each matched comparison generated 64 tokens and recovered the required
two-part lookup. The explanatory wording changed. At 49,088 prompt tokens,
both modes used the full 49,152-token budget and returned the same correct first
line. Prefill remained about 567 seconds and swap stayed flat. Values are from
one fresh request per arm on each fixture.

Eriskii's Inkling research showed how selective cold-page reads can reduce SSD
traffic during generation. Mei's implementation uses per-head key bounds.
[Inkling research](https://eriskii.net/research/inkling-ikv)
