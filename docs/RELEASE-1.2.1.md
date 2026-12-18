# Mei 1.2.1

Majorana 1 processes longer prompts faster. The improvement is automatic
and works with your existing download and saved setup.

For dense projections, Mei now launches one Metal SIMD group for each
eight rows of a complete batch. Previously it launched eight and seven
returned immediately. Partial batches and routed experts keep the existing
path. The model weights, context limit and sampling defaults are unchanged.

## Measurements

On a 32 GiB M1 Max we ran the same four inventory requests on 1.2.0
and the optimized release build, twice each in reverse order. Prompts
contained 251, 671, 1,315 and 1,315 tokens. The last request reused a
512-token prefix. We used greedy decoding after a short warm-up.

- Prompt processing across the four requests fell from 93.2 to 87.7 seconds
  on average, about 6% less time. Generation speed was essentially unchanged.
- At a 128-token reply limit, total wall time fell from 140.3 to 134.9
  seconds. Three replies reached that limit during reasoning on both builds.
- A separate 512-token run took 221.5 and 215.9 seconds respectively.
  Three of the four requests produced the correct answer on both builds.
  The longest uncached request exhausted the reply budget on both.

Generated text and reasoning matched at each reply limit. We also compared
six full next-token score vectors and 1,368 dense projection cases across
24 layers. All matched bit for bit. These measurements cover one Mac and
one model. We have no physical 16 GB result.
