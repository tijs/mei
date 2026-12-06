import snapshot from "../../docs/benchmarks/mei-0.27.0-omlx-0.8.5.json";

// Three measured requests per launch, two launches per engine.
function median(samples: { seconds: number }[]) {
  const times = samples.map(({ seconds }) => seconds).sort((a, b) => a - b);
  return (times[2] + times[3]) / 2;
}

export const engineTimings = snapshot.measurements.map((row) => ({
  id: row.model, model: row.name, mei: median(row.mei), omlx: median(row.omlx),
}));

const scale = 10 * Math.ceil(Math.max(...engineTimings.flatMap(({ mei, omlx }) => [mei, omlx])) / 10);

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
            {Array.from({ length: scale / 10 + 1 }, (_, i) => (
              <span>{i * 10}{i * 10 === scale ? " s" : ""}</span>
            ))}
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
          December 6, 2026: Mei {snapshot.mei} and oMLX {snapshot.omlx}.
          One request at a time, with the model already loaded and prompt caching off.
          Both engines completed the requested count from 1 to 100. Some replies differed after the list.
        </p>
        <a class="text-link" href="https://github.com/tijs/mei/blob/main/docs/MEI-OMLX-COMPARISON.md">See the tested builds and method on GitHub ↗</a>
      </div>
    </section>
  );
}
