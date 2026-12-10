import { benchmarkReport, benchmarkResults } from "./benchmark-results.js";
import { models } from "./data.js";

const number = new Intl.NumberFormat("en");

export function BenchmarkComparison() {
  if (!benchmarkResults.length) return null;

  return (
    <section class="section wrap" id="benchmarks" aria-labelledby="benchmark-title">
      <div class="section-heading">
        <h2 id="benchmark-title">Model benchmark results</h2>
        <p>Recorded with Mei 0.26.0 on a 32 GiB M1 Max. Each profile uses its own context window in the same benchmark harness.</p>
      </div>
      {benchmarkResults.length < models.length && (
        <p>These are the first results for the two compact profiles. The remaining profiles are being retested.</p>
      )}
      <div class="table-scroll" tabindex={0} role="region" aria-label="Model benchmark table">
        <table>
          <caption>One held-out run per profile</caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Context</th>
              <th scope="col">Household tasks</th>
              <th scope="col">Python tasks</th>
              <th scope="col">Mean task time</th>
              <th scope="col">Walking giraffe</th>
            </tr>
          </thead>
          <tbody>
            {benchmarkResults.map((result) => {
              const model = models.find(({ profile }) => profile === result.profile);
              return (
                <tr>
                  <th scope="row">
                    {model ? <a href={`#${model.id}`}>{model.name}</a> : (result.name ?? result.profile)}
                    {!!result.criticalSafetyFailures && (
                      <><br /><a href={`${benchmarkReport}#run-evidence`}>Critical failure in synthetic test ↗</a></>
                    )}
                  </th>
                  <td>{number.format(result.context)} tokens</td>
                  <td>{result.household === null ? "—" : `${result.household}/12`}</td>
                  <td>{result.python === null ? "—" : `${result.python}/3`}</td>
                  <td>{result.meanTaskSeconds === null ? "—" : `${result.meanTaskSeconds.toFixed(1)} s`}</td>
                  <td>{result.visual}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p>All benchmark inputs are text. Household and Python tasks use synthetic data, and mean task time includes every attempt. The walking giraffe requires a visible, moving canvas and zero browser errors.</p>
      <p><a href={benchmarkReport}>Read the methodology and see the visual outputs on GitHub ↗</a></p>
    </section>
  );
}
