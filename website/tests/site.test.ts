import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { createSite, basePath, outputRoutes } from "../src/site.js";
import { modelCommands, modelFamilies, models, latestReleaseUrl, starterModel } from "../src/data.js";
import { benchmarkResults } from "../src/benchmark-results.js";
import timingData from "../../docs/benchmarks/mei-1.0.0-omlx-0.8.5.json";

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
    ["inkling-2-mini-mei-q4"]);
  assert.deepEqual(models.filter(({ tier }) => tier === 32).map(({ id }) => id), ["inkling-vocab-q4", "groot", "qwen4"]);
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

test("benchmark charts, task times, caveats, and visual media cover the four supported models", async () => {
  const html = await (await createSite("/").request("https://test.local/")).text();
  const comparison = html.split('<section class="section wrap" id="benchmarks"')[1]?.split("</section>")[0];
  assert.ok(comparison);
  assert.ok(comparison.includes("Mei 0.32.0 on a 32 GiB M1 Max"));
  assert.ok(comparison.includes('aria-labelledby="household-chart-title"'));
  assert.ok(comparison.includes('aria-labelledby="python-chart-title"'));
  assert.ok(comparison.includes("Household tasks · out of 12"));
  assert.ok(comparison.includes("Python tasks · out of 3"));
  assert.ok(comparison.includes("Qwen4 used greedy decoding"));
  assert.ok(comparison.includes("local-model-bench"));
  assert.ok(comparison.includes("temperature-1 run timed out"));
  assert.equal(new Set(benchmarkResults.map(({ profile }) => profile)).size, benchmarkResults.length);
  assert.deepEqual(benchmarkResults.map(({ profile, household, python, meanTaskSeconds }) =>
    [profile, household, python, meanTaskSeconds]), [
    ["gemma-4-e4b-4bit", 7, 1, 44.2],
    ["inkling-2-mini-mei-q4", 11, 3, 115.8],
    ["groot-19b-a3b-text", 12, 3, 49.5],
    ["qwen4-35b-a3b-text", 11, 3, 72.4],
  ]);
  assert.deepEqual(benchmarkResults.map(({ profile }) => profile), models.map(({ profile }) => profile));
  assert.equal(models.length, 4);
  assert.equal((comparison.match(/<video\b/g) ?? []).length, 4);
  assert.doesNotMatch(comparison, /<video[^>]*autoplay/i);
  for (const [stem, modelName] of [["gemma", "Gemma 4 E4B"], ["inkling", "Inkling 2 Mini Mei vocabulary Q4"], ["groot", "Groot"], ["qwen4", "Qwen4 35B-A3B"]]) {
    assert.ok(comparison.includes(`/bench/${stem}.mp4`));
    assert.ok(comparison.includes(`/bench/${stem}.png`));
    assert.ok(comparison.includes(modelName));
    for (const extension of ["mp4", "png"]) {
      assert.ok(readFileSync(new URL(`../public/bench/${stem}.${extension}`, import.meta.url)).length > 0);
    }
  }
  assert.ok(comparison.includes("Complete spotted giraffe"));
  assert.ok(comparison.includes("THREE.Renderer"));
  assert.ok(comparison.includes("10 frames"));
  assert.doesNotMatch(comparison, /Ornith|2-bit|inkling-2-mini-original|qwen3\.6/i);
});

test("the engine comparison appears before model recommendations", async () => {
  const html = await (await createSite("/").request("https://test.local/")).text();
  const chartAt = html.indexOf('id="engine-comparison"');
  assert.ok(chartAt >= 0 && chartAt < html.indexOf('id="models"'));
  const chart = html.slice(chartAt).split("</section>")[0];
  assert.ok(chart.includes("Mei 1.0.0 and oMLX 0.8.5"));
  assert.doesNotMatch(chart, /Ornith|Qwen3\.6|NaN|undefined|Infinity/);
  assert.equal((chart.match(/type="radio"/g) ?? []).length, 6);
  assert.equal((chart.match(/class="engine-plot"/g) ?? []).length, 9);
  assert.ok(chart.includes("2K prompt tokens · 512-token output limit"));
  assert.equal(timingData.measurements.length, 36);
  for (const prompt of [512, 2048, 7168]) {
    for (const limit of [128, 512, 1024]) {
      const rows = timingData.measurements.filter((r) => r.prompt === prompt && r.limit === limit);
      assert.deepEqual(rows.map(({ model }) => model), ["gemma", "groot", "inkling-vocab", "qwen4"]);
      for (const raw of rows) {
        const heading = `<h4 id="engine-${prompt}-${limit}-${raw.model}">${raw.name}</h4>`;
        const row = chart.split(heading)[1]?.split(/<h4|<div class="engine-plot"/)[0];
        assert.ok(row);
        for (const [engine, label] of [["mei", "Mei"], ["omlx", "oMLX"]] as const) {
          const samples = raw[engine];
          if (!samples.length) {
            assert.equal(raw.model, "qwen4");
            assert.equal(engine, "omlx");
            assert.ok(raw.omlx_error && row.includes(raw.omlx_error));
            assert.equal(row.split('class="bar-fill"').length, 2);
            continue;
          }
          assert.equal(samples.length, 6);
          const times: number[] = [];
          let correct = 0;
          for (const sample of samples) {
            assert.equal(sample.cached_prompt_tokens, 0);
            assert.ok(Math.abs(sample.prompt_tokens - prompt) <= 3);
            assert.ok(sample.output_tokens > 0 && sample.output_tokens <= limit);
            if (sample.output_tokens < limit) assert.equal(sample.finish, "stop");
            assert.ok(sample.seconds > 0);
            assert.equal(typeof sample.count_complete, "boolean");
            correct += Number(sample.count_complete);
            times.push(sample.seconds);
          }
          times.sort((a, b) => a - b);
          const bar = row.split(`<span class="bar-name">${label}</span>`)[1]?.split('</div>')[0];
          assert.ok(bar?.includes(`${((times[2] + times[3]) / 2).toFixed(2)} s`));
          if (limit > 128) assert.ok(row.includes(`${label} ${correct}/6`));
          else assert.ok(!row.includes("Complete counts"));
        }
      }
    }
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

test("site model pins match the current lineup", () => {
  const manifest = JSON.parse(readFileSync(new URL("../../configs/model-lineup.json", import.meta.url), "utf8"));
  assert.equal(manifest.models.length, models.length);
  for (const model of models) {
    const pin = manifest.models.find((m: { id: string }) => m.id === model.profile);
    assert.equal(pin?.hf_repository, model.repo);
    assert.equal(pin?.hf_revision, model.revision);
  }
});
