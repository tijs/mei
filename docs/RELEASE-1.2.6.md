# Mei 1.2.6

Majorana 1 generates replies about 15% faster in our local test. Existing installations use the faster path automatically with the same model file.

On a 32 GiB M1 Max we started two fresh servers per version. Each handled seven 64-token completions at prompt lengths from 8 to 255 tokens and three short chat questions. Across 572 generated tokens per run, Mei reported 10.77 and 10.80 tokens per second on 1.2.5, then 12.46 and 12.40 on 1.2.6. All response text, reasoning and token counts matched at temperature zero.

Total time for the ten requests averaged 75.7 seconds on 1.2.5 and 69.2 seconds on 1.2.6. This includes a slow first request on one of the new servers. Prompt processing time varied between runs.

Mei reads packed weights with fewer integer divisions, combines four convolution taps into a single Metal operation during generation, and computes only the four expert outputs needed by the last layer at the end of a prompt. Routing still selects all eight experts. The checkpoint, context limit and cache policy are unchanged.
