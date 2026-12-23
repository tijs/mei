import { latestReleaseUrl } from "./data.js";

export const juniRepo = "https://github.com/tijs/juni";
export const juniRelease = `${juniRepo}/releases/latest`;
const github = "https://github.com/tijs/mei";

export function SiteHead({
  base,
  path = "",
  title,
  description,
  theme = "#fbf4e9",
  image = "mei-coast.jpg",
  icon = "mei-logo.png",
}: {
  base: string;
  path?: string;
  title: string;
  description: string;
  theme?: string;
  image?: string | null;
  icon?: string;
}) {
  const siteURL = new URL(
    process.env.SITE_URL ?? `https://tijs.github.io${base}`,
  );
  const url = new URL(path, siteURL).href;
  return (
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>{title}</title>
      <meta name="description" content={description} />
      <meta name="theme-color" content={theme} />
      <link rel="canonical" href={url} />
      <meta property="og:title" content={title} />
      <meta property="og:description" content={description} />
      <meta property="og:type" content="website" />
      <meta property="og:url" content={url} />
      {image && <meta property="og:image" content={`${siteURL.href}assets/${image}`} />}
      <link rel="icon" href={`${base}assets/${icon}`} type="image/png" />
      <link
        rel="preload"
        href={`${base}assets/Anton-Regular.ttf`}
        as="font"
        type="font/ttf"
        crossorigin="anonymous"
      />
      <link rel="stylesheet" href={`${base}assets/site.css`} />
      <meta
        name="htmx-config"
        content='{"allowEval":false,"allowScriptTags":false,"selfRequestsOnly":true}'
      />
      <script src={`${base}assets/htmx.min.js`} defer></script>
      <script src={`${base}assets/site.js`} defer></script>
      <script
        async
        data-hostname="mei.computer"
        src="https://scripts.simpleanalyticscdn.com/latest.js"
      ></script>
    </head>
  );
}

type ProjectProps = { base: string; juni?: boolean };

export function Brand({ base, juni = false }: ProjectProps) {
  if (juni) return (
    <a class="brand" href={`${base}juni/#top`} aria-label="Juni home">
      <img class="brand-seal" src={`${base}assets/juni-logo.png`} alt="" width="49" height="49" />
      <span>juni</span>
    </a>
  );
  return (
    <a class="brand" href={`${base}#top`} aria-label="Mei home">
      <svg class="brand-seal" viewBox="238 134 758 745" aria-hidden="true">
        <image href={`${base}assets/mei-logo.png`} width="1254" height="1254" />
      </svg>
      <span>mei</span>
    </a>
  );
}

export function SiteHeader({
  base,
  explainer = false,
  juni = false,
}: {
  base: string;
  explainer?: boolean;
  juni?: boolean;
}) {
  const Links = () => juni ? (
    <>
      <a href="#idea">The idea</a>
      <a href="#research">Research</a>
      <a href={juniRelease}>Latest release ↗</a>
      <a href={`${juniRepo}/blob/main/docs/USAGE.md`}>Get started ↗</a>
      <a href={juniRepo}>GitHub ↗</a>
    </>
  ) : (
    <>
      <a
        href={`${base}how-mei-fits/`}
        aria-current={explainer ? "page" : undefined}
      >
        How Mei fits
      </a>
      <a href={`${base}#models`}>Models</a>
      <a href={latestReleaseUrl}>Latest release ↗</a>
      <a href={`${base}#get-started`}>Get started</a>
      <a href={github}>GitHub ↗</a>
    </>
  );
  return (
    <>
      <header class="site-header wrap">
        <Brand base={base} juni={juni} />
        <nav class="desktop-nav" aria-label="Main navigation">
          <Links />
        </nav>
        <details class="mobile-menu">
          <summary>
            Menu <span aria-hidden="true">☰</span>
          </summary>
          <nav aria-label="Mobile navigation">
            <Links />
          </nav>
        </details>
      </header>
      <nav class="project-tabs wrap" aria-label="Projects">
        <a href={base} aria-current={juni ? undefined : explainer ? "true" : "page"}>Mei</a>
        <a href={`${base}juni/`} aria-current={juni ? "page" : undefined}>Juni</a>
      </nav>
    </>
  );
}

export function SiteFooter({ base, juni = false }: ProjectProps) {
  return (
    <footer class="site-footer wrap">
      <Brand base={base} juni={juni} />
      <p>{juni ? "A local agent harness for the Mac." : "A Swift/MLX model server for Apple Silicon."}</p>
      <nav aria-label="Footer">
        {juni ? (
          <>
            <a href={base}>Mei</a>
            <a href={juniRelease}>Latest release ↗</a>
            <a href={`${juniRepo}/blob/main/docs/USAGE.md`}>Documentation ↗</a>
            <a href={juniRepo}>GitHub ↗</a>
            <a href="https://tangled.org/tijs.org/juni">Tangled ↗</a>
          </>
        ) : (
          <>
            <a href={`${base}how-mei-fits/`}>How Mei fits</a>
            <a href={github}>GitHub ↗</a>
            <a href={`${github}#readme`}>Documentation ↗</a>
            <a href="https://github.com/ml-explore/mlx">MLX ↗</a>
            <a href="https://github.com/tijs/vmlx-swift">vMLX ↗</a>
          </>
        )}
      </nav>
      <small>Open source · MIT · Model weights have their own licenses.</small>
      <a
        class="analytics-link sa-credit"
        href="https://www.simpleanalytics.com?utm_source=mei.computer&utm_content=badge"
        referrerpolicy="origin"
        target="_blank"
        rel="noopener"
      >
        <span class="sa-credit__caption">100% privacy-first analytics</span>
      </a>
    </footer>
  );
}

export function Code({ children, label }: { children: string; label: string }) {
  return (
    <div class="code-block">
      <div class="code-top">
        <span>{label}</span>
        <button
          id={`copy-${label.toLowerCase().replaceAll(" ", "-")}`}
          type="button"
          class="copy-button"
          data-copy
          aria-label={`Copy ${label}`}
        >
          Copy
        </button>
      </div>
      <pre>
        <code>{children}</code>
      </pre>
    </div>
  );
}
