export const engineTimings = [
  { id: "groot", model: "Groot 19B-A3B", mei: 12.42, omlx: 22.63 },
  { id: "qwen4", model: "Qwen3.6 35B-A3B, 4-bit text", mei: 9.52, omlx: 10.10 },
  { id: "qwen3", model: "Qwen3.6 35B-A3B, 3-bit text", mei: 9.71, omlx: 10.30 },
  { id: "ornith", model: "Ornith 1.5 35B-A3B", mei: 9.49, omlx: 10.09 },
  { id: "inkling", model: "Inkling 2 Mini, original", mei: 24.94, omlx: 15.08 },
  { id: "inkling-vocab", model: "Inkling 2 Mini, vocabulary Q4", mei: 20.21, omlx: 14.36 },
] as const;

const scale = 30;

export function EngineComparison() {
  return (
    <section class="results engine-timing" id="engine-comparison" aria-labelledby="engine-timing-title">
      <div class="wrap">
        <div class="results-intro">
          <h2 id="engine-timing-title">oMLX vs Mei</h2>
          <p>How long each engine took to return 512 tokens on a 32 GiB M1 Max.</p>
        </div>
        <figure class="results-panel" aria-labelledby="engine-chart-title">
          <figcaption class="chart-heading">
            <h3 id="engine-chart-title">Full response time</h3>
            <p>About 2,048 input tokens. Median of six requests per engine and model. Lower is faster.</p>
          </figcaption>
          <div class="engine-chart-scale" aria-hidden="true">
            <span>0</span><span>10</span><span>20</span><span>30 s</span>
          </div>
          {engineTimings.map(({ id, model, mei, omlx }) => (
            <div class="engine-chart-model" role="group" aria-labelledby={`engine-${id}`}>
              <h4 id={`engine-${id}`}>{model}</h4>
              {([["Mei", mei], ["oMLX", omlx]] as const).map(([engine, seconds]) => (
                <div class={`bar-row${engine === "oMLX" ? " secondary" : ""}`}>
                  <span class="bar-name">{engine}</span>
                  <span class="bar-track" aria-hidden="true">
                    <span class="bar-fill" style={{ width: `${seconds / scale * 100}%` }} />
                  </span>
                  <span class="bar-value">{seconds.toFixed(2)} s</span>
                </div>
              ))}
            </div>
          ))}
        </figure>
        <p class="chart-method">
          December 2026 snapshot of local Mei builds and oMLX 0.8.4.
          One request at a time, with the model already loaded and prompt caching off.
          Both engines completed the requested count from 1 to 100. Some replies differed after the list.
        </p>
        <a class="text-link" href="https://github.com/tijs/mei/blob/main/docs/MEI-OMLX-COMPARISON.md">See the tested builds and method on GitHub ↗</a>
      </div>
    </section>
  );
}
