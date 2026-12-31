import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { createSite, basePath, outputRoutes } from "../src/site.js";
import { modelCommands, modelFamilies, models, latestReleaseUrl, starterModel } from "../src/data.js";
import { benchmarkResults } from "../src/benchmark-results.js";

test("installation links to the latest release and model examples use setup", async () => {
  const html = await (await createSite("/").request("https://test.local/")).text();
  assert.ok(html.includes(`href="${latestReleaseUrl}">Latest release ↗</a>`));
  assert.ok(html.includes('href="https://github.com/tijs/mei#get-started"'));
  const install = html.split('id="get-started"')[1];
  assert.ok(install.includes(latestReleaseUrl));
  assert.ok(install.includes("signed macOS installer"));
  assert.doesNotMatch(install, /--gemma-thinking-limit|limit its thinking tokens/);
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
    ["majorana-1", "inkling-2-mini-mei-q4"]);
  assert.deepEqual(models.filter(({ tier }) => tier === 32).map(({ id }) => id), ["majorana", "inkling-vocab-q4", "groot", "qwen4"]);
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

test("benchmark charts, task times, caveats, and visual media cover the signed Mei 1.1.15 runs", async () => {
  const html = await (await createSite("/").request("https://test.local/")).text();
  const comparison = html.split('<section class="section wrap" id="benchmarks"')[1]?.split("</section>")[0];
  assert.ok(comparison);
  assert.ok(comparison.includes("all five models on Mei 1.1.15 on a 32 GiB M1 Max"));
  assert.ok(comparison.includes("December 17, 2026"));
  assert.ok(comparison.includes("The timeout counts as a failure"));
  assert.ok(comparison.includes("Reminder repair also timed out in a separate run"));
  assert.match(comparison, /Majorana 1<\/span><strong>11\/12<\/strong>/);
  assert.match(comparison, /Majorana 1<\/span><strong>1 passed · 2 attempted<\/strong>/);
  const python = comparison.split('id="python-chart-title"')[1]?.split("</figure>")[0];
  assert.ok(python);
  assert.match(python, /Majorana 1<\/span><strong>1 passed · 2 attempted<\/strong><\/div><div class="score-track" aria-hidden="true"><span style="width: 33\.33[0-9]+%"/);
  assert.doesNotMatch(python, /Majorana 1<\/span><strong>\d\/3/);
  assert.ok(comparison.includes("231.6 s (household only)"));
  assert.ok(comparison.includes("Majorana passed the CSV task"));
  assert.ok(comparison.includes("stopped the Python suite"));
  assert.doesNotMatch(comparison, /null\/3|NaN|undefined/);
  assert.ok(comparison.includes("8,141 available reply tokens"));
  assert.ok(comparison.includes("Rendering and motion were untested"));
  assert.equal((comparison.match(/bench\/inkling\.mp4/g) ?? []).length, 1);
  assert.doesNotMatch(comparison, /bench\/majorana\.|animation generated by Majorana/);
  assert.ok(comparison.includes('aria-labelledby="household-chart-title"'));
  assert.ok(comparison.includes('aria-labelledby="python-chart-title"'));
  assert.ok(comparison.includes("Household tasks · out of 12"));
  assert.ok(comparison.includes("Python tasks · out of 3"));
  assert.ok(comparison.includes("Qwen4 used greedy decoding"));
  assert.ok(comparison.includes("local-model-bench"));
  assert.ok(comparison.includes("three remaining household tasks"));
  assert.equal(new Set(benchmarkResults.map(({ profile }) => profile)).size, benchmarkResults.length);
  assert.deepEqual(benchmarkResults.map(({ profile, household, python, meanTaskSeconds }) =>
    [profile, household, python, meanTaskSeconds]), [
    ["gemma-4-e4b-4bit", 7, 1, 45.1],
    ["majorana-1", 11, { passed: 1, attempted: 2 }, null],
    ["inkling-2-mini-mei-q4", 11, 3, 118.8],
    ["groot-19b-a3b-text", 12, 3, 49.5],
    ["qwen4-35b-a3b-text", 11, 3, 95.2],
  ]);
  assert.deepEqual(benchmarkResults.map(({ profile }) => profile), models.map(({ profile }) => profile));
  assert.ok(comparison.includes("The table uses a fixed 16K context"));
  assert.ok(comparison.includes("117.0 s per task on Mei 1.1.15 and 117.2 s on 1.2.0"));
  assert.ok(comparison.includes("28.9 tokens/s"));
  assert.ok(comparison.includes("5,988 tokens"));
  assert.ok(comparison.includes("docs/BENCHMARKING.md"));
  assert.deepEqual(benchmarkResults.map(r => [r.completionTokens, r.maxTokens, r.wallSeconds, r.visualPass]), [
    [2427, 16334, 53.488, false],
    [8141, 8141, 956.689, null],
    [13483, 49101, 2342.665, true],
    [13335, 67541, 1246.911, false],
    [5088, 32712, 324.257, true],
  ]);
  assert.equal(models.length, 5);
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

test("all public routes render and internal navigation resolves for both hosting paths", async () => {
  for (const base of ["/mei/", "/"]) {
    const site = createSite(base);
    for (const route of outputRoutes) {
      const response = await site.request(`https://test.local${route}`);
      assert.equal(response.status, 200, route);
      if (route.endsWith(".json")) continue;
      const html = await response.text();
      assert.doesNotMatch(html, /oMLX|engine-comparison|engine-prompt|engine-output/i);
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
      assert.doesNotMatch(html, /oMLX|engine-comparison|engine-prompt|engine-output/i);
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
  const advertised = manifest.models.filter((pin: { website?: boolean }) => pin.website !== false);
  assert.equal(advertised.length, models.length);
  for (const model of models) {
    const pin = advertised.find((m: { id: string }) => m.id === model.profile);
    assert.equal(pin?.hf_repository, model.repo);
    assert.equal(pin?.hf_revision, model.revision);
  }
});

test("project tabs link the two static pages and identify the current project", async () => {
  for (const base of ["/", "/mei/"]) {
    const site = createSite(base);
    for (const route of ["/", "/juni/", "/how-mei-fits/"]) {
      const html = await (await site.request(route)).text();
      const tabs = html.match(/<\/header><nav class="project-tabs wrap"[^>]*>(.*?)<\/nav>/)?.[1];
      assert.ok(tabs);
      assert.ok(tabs.includes(`href="${base}"`));
      assert.ok(tabs.includes(`href="${base}juni/"`));
      assert.equal(tabs.match(/aria-current/g)?.length, 1);
      if (route === "/juni/") {
        assert.match(tabs, /aria-current="page">Juni/);
        assert.doesNotMatch(html, /class="hero-art"|mei-logo.png|mei-coast.jpg/);
        assert.ok(html.includes(`rel="icon" href="${base}assets/juni-logo.png"`));
        assert.equal(html.split(`src="${base}assets/juni-logo.png"`).length - 1, 2);
        assert.ok(html.includes('class="button" href="https://github.com/tijs/juni/releases/latest"'));
        assert.match(html, /<strong>Juni 0\.6\.0 is pre-alpha\.<\/strong>[^<]*<\/p>\s*<a class="button"/);
        assert.ok(html.includes("https://github.com/tijs/juni/releases/tag/v0.6.0"));
        assert.ok(html.includes("<code>/juni save kitchen</code>"));
        assert.ok(html.includes("<code>/juni resume kitchen</code>"));
        assert.ok(html.includes("https://github.com/tijs/juni/blob/main/docs/TOOLS.md"));
        assert.ok(html.includes("https://github.com/tijs/juni/blob/main/docs/DOCUMENTS.md"));
        assert.match(html, /github.com\/tijs\/juni\/blob\/main\/docs\/USAGE.md/);
        assert.match(html, /tangled.org\/tijs.org\/juni/);
      } else {
        assert.match(tabs, /aria-current="(page|true)">Mei/);
        assert.doesNotMatch(html, /juni-logo.png/);
      }
    }
  }
});
