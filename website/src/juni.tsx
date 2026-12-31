import { juniRelease, juniRepo, SiteFooter, SiteHead, SiteHeader } from "./components.js";

export function JuniPage({ base }: { base: string }) {
  return (
    <html lang="en" class="juni">
      <SiteHead
        base={base}
        path="juni/"
        title="Juni — Pick up where you left off"
        description="Juni is a pre-alpha agent harness for the Mac. We’re exploring how a local model can work on a project over time, with tools and permissions you control."
        theme="#fff7df"
        icon="juni-logo.png"
        image="juni-logo.png"
      />
      <body id="top">
        <a class="skip-link" href="#main">Skip to content</a>
        <SiteHeader base={base} juni />
        <main id="main">
          <section class="hero wrap" aria-labelledby="hero-title">
            <div class="hero-copy">
              <h1 id="hero-title">Pick up where you left off.</h1>
              <p class="hero-description">
                We want you to be able to leave a project for a week and come
                back to it without explaining everything to your model again.
              </p>
              <p class="hero-detail">
                <a href={base}>Mei</a> runs the
                model on your Mac. Juni gives it tools and keeps track of what
                it does. You decide which actions to allow.
              </p>
              <p class="hero-detail">
                <strong>Juni 0.6.0 is pre-alpha.</strong> Try it on a copy of your project.
              </p>
              <a class="button" href={juniRelease}>Get Juni for Mac ↗</a>
            </div>
          </section>

          <section class="work section wrap" id="idea">
            <div class="section-intro">
              <h2>What changed since last week?</h2>
            </div>
            <div>
              <p>
                You’ve spent an afternoon comparing quotes for a new kitchen.
                A week later, one contractor sends a lower price. Is it still
                the best deal?
              </p>
              <p>
                In our <a href={`${juniRepo}/blob/main/docs/DOCUMENTS.md`}>kitchen example</a>,
                the new quote leaves out the flooring. You can reopen your
                question in Juni and check the answer against the lines in
                both versions of the quote.
              </p>
              <p>
                The same question comes up when you’re fixing a bug. If someone
                changed the code overnight, Juni should check whether it can
                still reproduce the problem before editing a file.
              </p>
            </div>
          </section>

          <section class="work section wrap" id="research">
            <div class="section-intro">
              <h2>How much can the model do on its own?</h2>
              <p>
                Juni is an early experiment in building a general-purpose agent
                harness in Swift. These are some of the questions behind it.
              </p>
              <p><a href={`${juniRepo}/blob/main/docs/RESEARCH.md`}>Read the research notes ↗</a></p>
            </div>
            <div class="work-list">
              <div>
                <h3>Who checks the work?</h3>
                <p>
                  <a href="https://arxiv.org/abs/2612.02442">Freehand</a> explores
                  how a model can plan its own work. <a href="https://arxiv.org/abs/2610.02001">Mingbird</a> asks
                  where a smaller model needs help. A model might choose how to
                  fix a bug while Juni runs a test to see if the fix worked.
                </p>
              </div>
              <div>
                <h3>What can it forget?</h3>
                <p>
                  A model can only read so much at once. <a href="https://github.com/tkellogg/zap">Zap</a> and{" "}
                  <a href="https://github.com/igormcsouza/tether">Tether</a> gave
                  us an idea for Juni. It could set the quotes aside if it
                  knows which versions it used and where to find them again.
                </p>
              </div>
              <div>
                <h3>What’s worth keeping?</h3>
                <p>
                  After you’ve checked the comparison, could Juni save your
                  method for the next job? <a href="https://microsoft.github.io/SkillOpt/">SkillOpt</a> and{" "}
                  <a href="https://arxiv.org/abs/2609.26760">Growing Harness</a> explore
                  two ways to do that, with written instructions or a small program.
                </p>
              </div>
            </div>
          </section>

          <section class="work section wrap" id="try-juni">
            <div class="section-intro"><h2>Try Juni on your Mac.</h2></div>
            <div>
              <p>
                <a href={`${juniRepo}/releases/tag/v0.6.0`}>Juni 0.6.0</a> helps
                you pick up a project where you left off. Send <code>/juni save kitchen</code> before
                you stop. In a new thread in the same folder, send <code>/juni resume kitchen</code>.
                Juni brings back a summary. Ask it to read the quotes again to see what changed.
              </p>
              <p>
                <a href={juniRelease}>Download the pre-alpha for Apple Silicon</a>.
                Follow the <a href={`${juniRepo}/blob/main/docs/TOOLS.md`}>T3 setup guide</a> to
                use Juni with Mei and Glimmer, or try the{" "}
                <a href={`${juniRepo}/blob/main/docs/USAGE.md`}>Terminal examples</a>.
              </p>
              <p><a href={juniRepo}>Juni on GitHub ↗</a> · <a href="https://tangled.org/tijs.org/juni/tags">Releases on Tangled ↗</a></p>
            </div>
          </section>
        </main>
        <SiteFooter base={base} juni />
      </body>
    </html>
  );
}
