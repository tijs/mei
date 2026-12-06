import { Hono } from "hono";
import { modelFamilies, models, modelCommands, release, starterModel } from "./data.js";
import { Code, SiteFooter, SiteHead, SiteHeader } from "./components.js";
import { ExplainerPage, SystemDiagram } from "./explainer.js";
import { BenchmarkComparison } from "./benchmark-comparison.js";
import { EngineComparison } from "./engine-comparison.js";

export function basePath(value = process.env.BASE_PATH ?? "/mei/") {
  if (!/^\/(?:[a-zA-Z0-9_-]+\/)*$/.test(value))
    throw new Error(
      "BASE_PATH must be / or a slash-delimited path such as /mei/",
    );
  return value;
}

const github = "https://github.com/tijs/mei";

function Icon({ name }: { name: "tools" | "chat" | "code" | "arrow" }) {
  const paths = {
    tools:
      "M14.7 6.3a5.5 5.5 0 0 0-7 7L2.5 18.5a2.1 2.1 0 0 0 3 3l5.2-5.2a5.5 5.5 0 0 0 7-7l-3.8 3.8-3-3 3.8-3.8Z",
    chat: "M20 11.5a8 8 0 0 1-8 8c-1.5 0-3-.4-4.2-1.1L3 20l1.4-4.6A8 8 0 1 1 20 11.5ZM8 11h.01M12 11h.01M16 11h.01",
    code: "m8 5-6 7 6 7m8-14 6 7-6 7M14 3l-4 18",
    arrow: "M4 12h16m-6-6 6 6-6 6",
  };
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      stroke-width="1.7"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
    >
      <path d={paths[name]} />
    </svg>
  );
}

function ModelOption({ model }: { model: (typeof models)[number] }) {
  return (
    <article class="model" id={model.id}>
      <h5>{model.variant}</h5>
      <p class="model-size">{model.fullName}</p>
      <p class="model-description">{model.description}</p>
      <p class="model-preparation">{model.preparation}</p>
      <div class="model-links">
        <a href={`https://huggingface.co/${model.repo}`}>Preparation notes ↗</a>
        <a href={`https://huggingface.co/${model.repo}/tree/${model.revision}`}>Files used by Mei ↗</a>
      </div>
      <details class="profile">
        <summary>Download and run<span class="sr-only"> {model.name}</span></summary>
        <p>{model.automaticSettings}</p>
        <Code label={`${model.name} model commands`}>{modelCommands(model)}</Code>
      </details>
    </article>
  );
}

function Page({ base }: { base: string }) {
  return (
    <html lang="en">
      <SiteHead
        base={base}
        title="Mei — Run language models on your Mac"
        description="Mei is a native Swift model server for Apple Silicon, powered by MLX. Connect your apps through an OpenAI-compatible API. No Python environment required."
      />
      <body id="top">
        <a class="skip-link" href="#main">
          Skip to content
        </a>
        <SiteHeader base={base} />
        <main id="main">
          <section class="hero wrap" aria-labelledby="hero-title">
            <img
              class="hero-art"
              src={`${base}assets/mei-coast.jpg`}
              width="1536"
              height="1024"
              alt="A hand lifting a small, friendly Mac toward a blue seaside sky, printed in cobalt and pink."
              fetchpriority="high"
            />
            <div class="hero-copy">
              <h1 id="hero-title">
                Run language models
                <br />
                on your Mac.
              </h1>
              <p class="hero-description">
                Mei runs language models on Apple Silicon and makes them
                available to your apps through an OpenAI-compatible API.
              </p>
              <p class="hero-detail">
                Native Swift, powered by MLX. No Python environment required.
                Tested on an M1 Max with 32 GB of memory.
              </p>
              <a class="button" href="#get-started">
                Get started <Icon name="arrow" />
              </a>
              <span class="hero-footnote">
                <a href={release.url}>Mei {release.version}</a> · Apple Silicon · macOS 15+ · MIT licensed
              </span>
            </div>
          </section>
          <section class="section wrap work" aria-labelledby="work-title">
            <div class="section-intro">
              <h2 id="work-title">What you can use it for</h2>
              <p>
                Mei runs the model on your Mac. Your app provides the tools and
                carries out the actions the model requests.
              </p>
              <a class="explainer-link" href={`${base}how-mei-fits/`}>
                See how your app, Mei and the model fit together →
              </a>
            </div>
            <div class="work-list">
              <article>
                <Icon name="tools" />
                <div>
                  <h3>Tool-using agents</h3>
                  <p>
                    Let a model request actions through your app’s APIs, read
                    the results, and decide what to do next.
                  </p>
                </div>
              </article>
              <article>
                <Icon name="chat" />
                <div>
                  <h3>Local assistants</h3>
                  <p>
                    Build assistants that search information supplied by your
                    app, summarize it, or extract data from text.
                  </p>
                </div>
              </article>
              <article>
                <Icon name="code" />
                <div>
                  <h3>Light coding</h3>
                  <p>
                    Write small scripts, process data, or make changes to a few
                    lines of code.
                  </p>
                </div>
              </article>
            </div>
            <aside class="expectation">
              <strong>What to expect.</strong> The models we recommend are best
              suited to assistants, tool calls and small coding tasks. They
              still make mistakes. Give them only the actions they need and
              check important changes. We do not recommend this setup for
              independently building or maintaining large software projects.
            </aside>
          </section>
          <EngineComparison />
          <section
            class="section wrap"
            id="models"
            aria-labelledby="models-title"
          >
            <div class="section-heading">
              <div>
                <h2 id="models-title">Recommended models</h2>
              </div>
              <p>Choose a model family, then pick the version that fits your Mac and the work you do.</p>
            </div>
            <p class="model-memory-note">
              <strong>16 GB options</strong> are expected fits based on measurements on a 32 GiB M1 Max.
              The estimate reserves 4 GiB for macOS and apps and 1 GiB for uncertainty.
              Start with a 16 GB option on a 24 GB Mac to leave more room for other apps.{" "}
              <a href="#context">Set up Mei ↗</a>{" · "}
              <a href="#benchmarks">Compare benchmark results ↗</a>
            </p>
            {modelFamilies.map((family) => (
              <section class="model-family" aria-labelledby={`family-${family.id}`}>
                <div class="model-heading">
                  <img
                    class="model-logo"
                    src={`${base}assets/${"logo" in family ? family.logo : `model-${family.id}.png`}`}
                    alt=""
                    width="64"
                    height="64"
                    loading="lazy"
                    decoding="async"
                  />
                  <div>
                    <h3 id={`family-${family.id}`}>{family.name}</h3>
                    <div class="model-links">
                      <a href={family.modelCard}>Original model card ↗</a>
                      {"guide" in family && (
                        <>
                          <a href={family.guide}>Inkling setup and API example ↗</a>
                          <a href={`${github}#use-mei-with-pi`}>Pi client setup ↗</a>
                        </>
                      )}
                    </div>
                  </div>
                </div>
                {([16, 32] as const).map((tier) => {
                  const options = models.filter((model) => model.family === family.id && model.tier === tier);
                  if (!options.length) return null;
                  const label = `family-${family.id}-${tier}`;
                  return (
                    <div class="model-tier" role="group" aria-labelledby={label}>
                      <h4 id={label}>{tier === 16 ? "16 GB RAM · expected fit" : "32 GB RAM and more"}</h4>
                      <div class="model-grid">
                        {options.map((model) => <ModelOption model={model} />)}
                      </div>
                    </div>
                  );
                })}
              </section>
            ))}
          </section>
          <BenchmarkComparison />
          <section class="section wrap" id="results" aria-labelledby="release-title">
            <div class="section-heading">
              <div><h2 id="release-title">Latest release: Mei {release.version}</h2></div>
              <p>Choose a model and save its startup settings with <a href="#context">Mei setup ↗</a>.</p>
            </div>
            <p><a href={release.url}>Read the full release notes ↗</a> · <a href={`https://github.com/tijs/mei/blob/v${release.version}/docs/benchmarks/INKLING-0.27.0.md`}>Compare all three Inkling profiles with Mei 0.26.0 ↗</a></p>
          </section>
          <section class="section wrap engine">
            <div>
              <h2>How Mei runs models</h2>
            </div>
            <div class="engine-copy">
              <p>
                Mei is written in Swift and uses MLX through vMLX to run models
                on Apple Silicon. Each server process loads one model and
                responds to HTTP requests from your app.
              </p>
              <p>
                It runs as a compiled executable, so you don’t need to install
                Python or manage a Python environment to use it.
              </p>
              <p>
                It can stream generated text and return tool calls. Gemma,
                Groot, Qwen and Ornith can also produce JSON using supported
                schema rules. Mei reads long prompts in chunks to limit memory
                use.
              </p>
              <p>
                We test on an M1 Max with 32 GB of memory. Other Apple Silicon
                Macs can run Mei too. The model you can run and its speed depend
                on your Mac’s memory, the length of the prompt and the work you
                ask it to do.
              </p>
              <p>
                <a href={`${base}how-mei-fits/`}>
                  Read more about how Mei fits into your app →
                </a>
              </p>
              <a href={`${github}/blob/main/docs/OPENAI-COMPATIBILITY.md`}>
                Supported API features and limits ↗
              </a>
            </div>
          </section>
          <section
            class="section wrap getting-started"
            id="get-started"
            aria-labelledby="start-title"
          >
            <div class="section-heading">
              <div>
                <h2 id="start-title">Install and run Mei</h2>
              </div>
              <p>
                Mei is a command-line server. Install it, download a model, then
                connect your own app or send an API request. Mei does not
                include a chat interface.
              </p>
            </div>
            <div class="steps">
              <article>
                <span class="step-number">01</span>
                <h3>Install Mei</h3>
                <p>
                  This installs stable <a href={release.url}>Mei {release.version}</a>.
                  You need an Apple Silicon Mac running macOS 15 or later.
                </p>
                <Code label="Install Mei">{"brew install tijs/tap/mei"}</Code>
                <p class="small">
                  Manual install: <a href={release.archive}>Apple Silicon archive</a>{" "}
                  and <a href={`${release.archive}.sha256`}>checksum</a>.
                </p>
              </article>
              <article>
                <span class="step-number">02</span>
                <h3>Download and set up Gemma</h3>
                <p>
                  This example uses Gemma 4 E4B, a smaller text model.
                  Install the Hugging Face download tool first. If
                  you already have the <code>hf</code> command, skip that first
                  block.
                </p>
                <Code label="Install the download helper">
                  {"brew install uv\nuv tool install huggingface_hub"}
                </Code>
                <Code label="Download and set up Gemma">
                  {modelCommands(starterModel)}
                </Code>
                <p class="small">
                  Setup saves your choices. Stop Mei with Ctrl-C before
                  switching models.
                </p>
              </article>
              <article>
                <span class="step-number">03</span>
                <h3>Send a request</h3>
                <p>
                  Set your OpenAI-compatible client’s base URL to{" "}
                  <code>http://127.0.0.1:8024/v1</code> and use the served model
                  ID <code>{starterModel.profile}</code>.
                </p>
                <Code label="Make a first request">
                  {
                    `curl http://127.0.0.1:8024/v1/chat/completions \\\n  -H 'Content-Type: application/json' \\\n  -d '{\n    "model": "${starterModel.profile}",\n    "messages": [{\n      "role": "user",\n      "content": "Hello, Mei."\n    }]\n  }'`
                  }
                </Code>
                <div class="integration">
                  <span class="integration-dot" aria-hidden="true" />
                  <div>
                    <h4>Use Mei with CoCore</h4>
                    <p>
                      CoCore supports Mei as an external model server. When it
                      connects, it checks whether the selected model can handle
                      tool calls and structured responses.
                    </p>
                    <a href={`${github}/blob/main/docs/COCORE.md`}>
                      CoCore setup instructions ↗
                    </a>
                  </div>
                </div>
              </article>
            </div>
            <section id="context" aria-labelledby="context-title">
              <h3 id="context-title">Set up Mei</h3>
              <p>Run <code>mei setup</code>. Pick a model and tell Mei what you’ll use it for. Mei saves your choices. Start it any time by running <code>mei</code>.</p>
              <Code label="Choose and save your model">{"mei setup\nmei"}</Code>
              <dl class="setup-choices">
                <dt>Everyday chat</dt><dd>For questions, emails, and short drafts. A smaller window uses less memory and leaves room for a typical reply.</dd>
                <dt>Coding and tools</dt><dd>For code, logs, or a coding assistant. Keep more recent tool results and leave room for longer replies.</dd>
                <dt>Long documents</dt><dd>For summarizing or asking about long text. Give the document more room and keep the reply shorter.</dd>
              </dl>
              <p>Setup shows the model ID and limits to use in your client. If a model needs downloading, setup prints the command. <a href={`${github}/blob/main/docs/RUNTIME-POLICIES.md#choose-a-context-limit`}>Advanced context settings ↗</a></p>
            </section>
            <div class="start-links">
              <a class="button" href={release.url}>
                Get Mei {release.version} <Icon name="arrow" />
              </a>
              <a class="text-link" href={`${github}#quickstart`}>
                Read the full quickstart ↗
              </a>
            </div>
          </section>
        </main>
        <SiteFooter base={base} />
        <div class="sr-only" role="status" id="copy-status" />
      </body>
    </html>
  );
}

export function createSite(base = basePath()) {
  const app = new Hono();
  app.get("/", (c) => c.html(<Page base={base} />));
  app.get("/how-mei-fits/", (c) => c.html(<ExplainerPage base={base} />));
  app.get("/how-mei-fits/llama-server.html", (c) =>
    c.html(<ExplainerPage base={base} system="llama" />),
  );
  app.get("/fragments/system-mei.html", (c) =>
    c.html(<SystemDiagram base={base} system="mei" />),
  );
  app.get("/fragments/system-llama.html", (c) =>
    c.html(<SystemDiagram base={base} system="llama" />),
  );
  app.get("/404.html", (c) =>
    c.html(
      <html lang="en">
        <head>
          <meta name="viewport" content="width=device-width,initial-scale=1" />
          <title>Page not found — Mei</title>
          <link rel="stylesheet" href={`${base}assets/site.css`} />
        </head>
        <body>
          <main class="wrap section">
            <h1>Page not found</h1>
            <p>This page doesn’t exist.</p>
            <a class="button" href={base}>
              Back to Mei
            </a>
          </main>
        </body>
      </html>,
    ),
  );
  return app;
}

export const outputRoutes = [
  "/",
  "/how-mei-fits/",
  "/how-mei-fits/llama-server.html",
  "/fragments/system-mei.html",
  "/fragments/system-llama.html",
  "/404.html",
];
