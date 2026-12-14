import snapshot from "../../docs/benchmarks/mei-1.0.0-omlx-0.8.5.json";

type Sample = { seconds: number; count_complete: boolean; output_tokens: number };
const inputs = [512, 2048, 7168];
const outputs = [128, 512, 1024];

function summarize(samples: Sample[]) {
  if (!samples.length) return null;
  if (samples.length !== 6) throw new Error("Incomplete engine benchmark");
  const times = samples.map(({ seconds }) => seconds).sort((a, b) => a - b);
  return {
    median: (times[2] + times[3]) / 2,
    correct: samples.filter(({ count_complete }) => count_complete).length,
    shortest: Math.min(...samples.map(({ output_tokens }) => output_tokens)),
    longest: Math.max(...samples.map(({ output_tokens }) => output_tokens)),
  };
}

function Selector({ kind, options, initial }: { kind: "prompt" | "output"; options: number[]; initial: number }) {
  return (
    <fieldset>
      <legend>{kind === "prompt" ? "Prompt tokens" : "Output limit"}</legend>
      <div class="token-options">
        {options.map((value) => (
          <label>
            <input type="radio" name={`engine-${kind}`} value={value} checked={value === initial} />
            <span>{kind === "prompt" && value > 512 ? `${value / 1024}K` : value.toLocaleString("en")}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function Plot({ prompt, limit }: { prompt: number; limit: number }) {
  const rows = snapshot.measurements
    .filter((row) => row.prompt === prompt && row.limit === limit)
    .map((row) => ({ ...row, mei: summarize(row.mei), omlx: summarize(row.omlx) }));
  if (rows.length !== 4) throw new Error("Missing model in engine benchmark");
  const max = Math.max(...rows.flatMap(({ mei, omlx }) => [mei?.median ?? 0, omlx?.median ?? 0]));
  const step = Math.max(1, Math.ceil(max / 4));
  const key = `${prompt}-${limit}`;
  return (
    <div class="engine-plot" data-prompt={prompt} data-output={limit}>
      <div class="engine-chart-scale" aria-hidden="true">
        {[0, 1, 2, 3, 4].map((i) => <span>{i * step}{i === 4 ? " s" : ""}</span>)}
      </div>
      {rows.map(({ model, name, mei, omlx, omlx_error }) => (
        <div class="engine-chart-model" role="group" aria-labelledby={`engine-${key}-${model}`}>
          <h4 id={`engine-${key}-${model}`}>{name}</h4>
          {([["Mei", mei], ["oMLX", omlx]] as const).map(([engine, result]) => (
            <div class={`bar-row${engine === "oMLX" ? " secondary" : ""}`}>
              <span class="bar-name">{engine}</span>
              {result ? (
                <>
                  <span class="bar-track" aria-hidden="true">
                    <span class="bar-fill" style={{ width: `${result.median / (step * 4) * 100}%` }} />
                  </span>
                  <span class="bar-value">{result.median.toFixed(2)} s</span>
                </>
              ) : (
                <span class="engine-unavailable">{omlx_error}</span>
              )}
            </div>
          ))}
          {limit > 128 && (
            <p class="engine-count">
              Complete counts · Mei {mei?.correct}/6{omlx ? ` · oMLX ${omlx.correct}/6` : ""}
            </p>
          )}
          {([["Mei", mei], ["oMLX", omlx]] as const).map(([engine, result]) =>
            result && result.shortest < limit && (
              <p class="engine-count">{engine} returned {result.shortest}{result.shortest !== result.longest && `–${result.longest}`} tokens.</p>
            )
          )}
        </div>
      ))}
      {limit === 128 && <p class="engine-count">128 tokens is too short for the full count. Only time is shown.</p>}
    </div>
  );
}

export function EngineComparison() {
  return (
    <section class="results engine-timing" id="engine-comparison" aria-labelledby="engine-timing-title">
      <div class="wrap">
        <div class="results-intro">
          <h2 id="engine-timing-title">oMLX vs Mei</h2>
          <p>How long does each engine take to answer on a 32 GiB M1 Max? Try a longer prompt or change the output limit.</p>
        </div>
        <figure class="results-panel" aria-labelledby="engine-chart-title">
          <figcaption class="chart-heading">
            <h3 id="engine-chart-title">Full response time</h3>
            <p>Median of six requests per measurement. Lower is faster. Prompt lengths are approximate.</p>
          </figcaption>
          <p class="engine-fallback">2K prompt tokens · 512-token output limit</p>
          <div class="engine-selectors">
            <Selector kind="prompt" options={inputs} initial={2048} />
            <Selector kind="output" options={outputs} initial={512} />
          </div>
          {inputs.flatMap((prompt) => outputs.map((limit) => <Plot prompt={prompt} limit={limit} />))}
        </figure>
        <p class="chart-method">
          Mei {snapshot.mei} and oMLX {snapshot.omlx}. We asked each model to count from 1 to 100 using a raw prompt without a chat template.
          Times include incorrect replies and exclude model loading. We ran one request at a time with prompt caching off.
          Gemma repeated the raw instruction on both engines. In a separate check using Mei’s chat endpoint, it counted correctly on all four prompts.
          oMLX used its DSpark drafter for Inkling vocabulary Q4.
        </p>
        <a class="text-link" href="https://github.com/tijs/mei/blob/main/docs/MEI-OMLX-COMPARISON.md">See the tested builds and method on GitHub ↗</a>
      </div>
    </section>
  );
}
