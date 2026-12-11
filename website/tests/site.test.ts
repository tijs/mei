import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { createSite, basePath, outputRoutes } from "../src/site.js";
import { modelCommands, modelFamilies, models, latestReleaseUrl, starterModel } from "../src/data.js";
import { benchmarkReport, benchmarkResults } from "../src/benchmark-results.js";
import { engineTimings } from "../src/engine-comparison.js";

test("installation links to the latest release and model examples use setup", async () => {
  const html = await (await createSite("/").request("https://test.local/")).text();
  assert.ok(html.includes(`href="${latestReleaseUrl}">Latest release ↗</a>`));
  assert.ok(html.includes('href="https://github.com/tijs/mei#get-started"'));
  const install = html.split('id="get-started"')[1];
  assert.ok(install.includes(latestReleaseUrl));
  assert.doesNotMatch(install, /Mei \d+\.\d+\.\d+|releases\/download\/v/);
  for (const model of models) {
    const card = html.split(`<article class="model" id="${model.id}">`)[1]?.split("</article>")[0];
    assert.ok(card, `missing shared model card for ${model.id}`);
    assert.ok(card.includes(`Download and run<span class="sr-only"> ${model.name}</span>`));
    assert.ok(card.includes(`mei pull ${model.profile}\nmei setup --model ${model.profile}\nmei`));
    assert.ok(card.includes(model.description));
  }
  assert.ok(!html.includes("--model-profile"));
  assert.ok(html.includes("/assets/model-inkling-cobalt.png"));
  assert.ok(readFileSync(new URL("../public/assets/model-inkling-cobalt.png", import.meta.url)).length > 0);
  assert.ok(html.includes("mei setup\nmei"));
  const quickstart = html.split('id="get-started"')[1];
  assert.ok(quickstart.includes(modelCommands(starterModel)));
  assert.ok(quickstart.includes(`<code>${starterModel.profile}</code>`));
  assert.ok(html.includes("/assets/model-gemma.png"));
  assert.ok(readFileSync(new URL("../public/assets/model-gemma.png", import.meta.url)).length > 0);
  for (const old of ["0.11.0", "0.11.2", "Previous Mei", "results/quality.html"])
    assert.ok(!html.includes(old), `old release detail: ${old}`);
  const ids = [...html.matchAll(/ id="([^"]+)"/g)].map((match) => match[1]);
  assert.equal(new Set(ids).size, ids.length, "copy controls and sections must have unique IDs");
});

test("model families group their available memory tiers and share artwork", async () => {
  const html = await (await createSite("/").request("https://test.local/")).text();
  assert.deepEqual(models.filter(({ tier }) => tier === 16).map(({ id }) => id), ["gemma"]);
  assert.doesNotMatch(html, /id="family-inkling-16"/);
  assert.deepEqual(models.filter(({ family }) => family === "inkling").map(({ profile }) => profile),
    ["inkling-2-mini-mei-q4", "inkling-2-mini-2bit"]);
  for (const family of modelFamilies) {
    const section = html.split(`<section class="model-family" aria-labelledby="family-${family.id}">`)[1]
      ?.split("</section>")[0];
    assert.ok(section, family.name);
    assert.ok(section.includes(`<h3 id="family-${family.id}">${family.name}</h3>`));
    assert.equal((section.match(/class="model-logo"/g) ?? []).length, 1);
    assert.equal((section.match(/Original model card/g) ?? []).length, 1);
    for (const tier of [16, 32] as const) {
      const options = section.split(`<h4 id="family-${family.id}-${tier}">`)[1]?.split("<h4")[0];
      const expected = models.filter((model) => model.family === family.id && model.tier === tier);
      if (!expected.length) {
        assert.equal(options, undefined);
        continue;
      }
      assert.ok(options);
      assert.ok(options.startsWith(tier === 16 ? "16 GB RAM · expected fit" : "32 GB RAM and more"));
      assert.deepEqual([...options.matchAll(/<article class="model" id="([^"]+)">/g)].map(([, id]) => id),
        expected.map(({ id }) => id));
    }
  }
});

test("retired comparison routes no longer serve old release details", async () => {
  const site = createSite("/");
  for (const path of ["/results/quality.html", "/fragments/results-memory.html", "/data/results.json"])
    assert.equal((await site.request(`https://test.local${path}`)).status, 404);
});

test("the model benchmark table identifies each tested profile and its evidence", async () => {
  const html = await (await createSite("/").request("https://test.local/")).text();
  const comparison = html.split('<section class="section wrap" id="benchmarks"')[1]?.split("</section>")[0];
  assert.ok(comparison);
  assert.ok(comparison.includes(`href="${benchmarkReport}"`));
  assert.match(comparison, /<caption>One held-out run per profile<\/caption>/);
  assert.equal(new Set(benchmarkResults.map(({ profile }) => profile)).size, benchmarkResults.length);
  assert.ok(html.includes("mei pull qwen4-35b-a3b-text"));
  assert.ok(html.includes("mei setup --model qwen4-35b-a3b-text"));
  assert.ok(html.includes("/assets/model-qwen.png"));
  assert.doesNotMatch(html, /qwen3\.6/i);
  assert.ok(!comparison.includes("qwen4-35b-a3b-text"));
  for (const result of benchmarkResults) {
    const model = models.find(({ profile }) => profile === result.profile);
    const rowLabel = model ? `href="#${model.id}"` : `<th scope="row">${result.name}`;
    const row = comparison.split(rowLabel)[1]?.split("</tr>")[0];
    assert.ok(row);
    if (result.household !== null) assert.ok(row.includes(`<td>${result.household}/12</td>`));
    if (result.python !== null) assert.ok(row.includes(`<td>${result.python}/3</td>`));
    assert.equal(row.includes(`href="${benchmarkReport}#run-evidence"`), Boolean(result.criticalSafetyFailures));
  }
});

test("the engine comparison appears before model recommendations", async () => {
  const html = await (await createSite("/").request("https://test.local/")).text();
  const chartAt = html.indexOf('id="engine-comparison"');
  assert.ok(chartAt >= 0 && chartAt < html.indexOf('id="models"'));
  const chart = html.slice(chartAt).split("</section>")[0];
  assert.ok(chart.includes("Mei 0.30.0 and oMLX 0.8.5"));
  assert.equal(engineTimings.length, 4);
  assert.ok(chart.includes("six requests per engine and model"));
  for (const { id, model, mei, omlx } of engineTimings) {
    const row = chart.split(`<h4 id="engine-${id}">${model}</h4>`)[1]?.split("<h4")[0];
    assert.ok(row);
    assert.ok(row.includes(`${mei.toFixed(2)} s`));
    assert.ok(row.includes(`${omlx.toFixed(2)} s`));
  }
});

test("all public routes render and internal navigation resolves for both hosting paths", async () => {
  for (const base of ["/mei/", "/"]) {
    const site = createSite(base);
    for (const route of outputRoutes) {
      const response = await site.request(`https://test.local${route}`);
      assert.equal(response.status, 200, route);
      if (route.endsWith(".json")) continue;
      const html = await response.text();
      for (const [, href] of html.matchAll(/href="([^"]+)"/g)) {
        if (!href.startsWith(base) || href.includes("assets/")) continue;
        const [path, fragment] = href.slice(base.length).split("#");
        const destination = await site.request(`https://test.local/${path}`);
        assert.equal(destination.status, 200, href);
        if (fragment) assert.ok((await destination.text()).includes(`id="${fragment}"`), href);
      }
    }

  }
});

test("invalid build base paths fail instead of emitting broken or unsafe URLs", () => {
  for (const value of ["mei", "/mei", "//host/", "/a/../", "/<script>/"])
    assert.throws(() => basePath(value));
});

test("explainer comparison has full-page fallbacks and separate client/CoCore settings", async () => {
  for (const base of ["/", "/mei/"]) {
    const site = createSite(base);
    const home = await (await site.request("https://test.local/")).text();
    assert.ok(home.includes(`href="${base}how-mei-fits/"`));
    const mei = await (
      await site.request("https://test.local/how-mei-fits/")
    ).text();
    const llama = await (
      await site.request("https://test.local/how-mei-fits/llama-server.html")
    ).text();
    assert.ok(mei.includes('id="system-diagram"'));
    assert.ok(mei.includes("http://127.0.0.1:8024/v1"));
    assert.ok(mei.includes(`${starterModel.profile} = http://127.0.0.1:8024</code>`));
    assert.ok(!mei.includes("Osaurus"));
    assert.ok(llama.includes("A compatible model in GGUF format."));
    for (const html of [mei, llama]) {
      for (const [, href] of html.matchAll(
        /(?:href|hx-get)="([^"]*(?:how-mei-fits\/|fragments\/system-)[^"]*)"/g,
      )) {
        if (href.startsWith("https://")) continue;
        const path = "/" + href.slice(base.length).split("#")[0];
        assert.equal(
          (await site.request(`https://test.local${path}`)).status,
          200,
          href,
        );
      }
    }
  }
});
