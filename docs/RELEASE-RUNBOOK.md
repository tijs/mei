# Mei release runbook

Every step, in order, for cutting a Mei release. Written 2026-09-08 while
cutting 0.4.0, after discovering that **0.3.0 was tagged and published but the
Homebrew tap was never updated** — `brew install tijs/tap/mei` still served
0.2.0. A release is not finished when the tag is pushed. It is finished when a
user running the documented install command gets the new version.

The version string lives in exactly one place: `Sources/MeiCore/ServerConfig.swift`
(`public static let version`). `scripts/package_release.sh` refuses to package a
version that does not match it.

---

## 0. Decide what ships, and from which vmlx revision

Mei pins `vmlx-swift` to an exact revision in `Package.swift`. A release almost
always moves that pin, so **assemble the vmlx side first**.

- Work on a dedicated vmlx branch (`mei/<version>`), branched from the previous
  release's pin, and cherry-pick only what ships.
- **Cherry-pick, do not merge a research branch.** Research branches carry
  experiments that measured negative and must not ship. 0.4.0's durability fix
  sat on top of the C3 fused-`gate_up` experiment (−2.9% decode); it was
  cherry-picked off that base so C3 stayed out.
- Push the vmlx branch before pinning to it. SwiftPM resolves a `revision:` pin
  from the remote, so an unpushed commit cannot be built from a clean checkout —
  and a local `.package(path:)` dependency must **never** reach a release commit.

Verify the pin actually resolved from the remote, not from a local checkout:

```bash
python3 -c "
import json; s=json.load(open('<scratch>/workspace-state.json'))
print([d['state']['checkoutState']['revision']
       for d in s['object']['dependencies']
       if 'vmlx' in d['packageRef']['identity']])"
```

## 1. Bump the version and write the changelog

- `Sources/MeiCore/ServerConfig.swift` — the version constant.
- `CHANGELOG.md` — a new `## [<version>] - <date>` section above the previous
  one. Say what changed, why it was wrong before, and the measured numbers.
- `README.md` — the "Current stable release", the install heading, the
  `mei --version` sample output, and the release-asset filename. Grep for the
  old version string; it appears in more places than you expect.

## 2. Build from the real pin

```bash
# Install once if `xcrun metal --version` fails:
xcodebuild -downloadComponent MetalToolchain
swift build -c release --scratch-path <scratch> --package-path <repo>
MEI_VMLX_CHECKOUT=<scratch>/checkouts/vmlx-swift \
  MEI_METALLIB_BUILD_DIR=<scratch>/release \
  bash scripts/prepare_metallib.sh <scratch>/release
<scratch>/release/mei --version   # must print the new version
uv run --no-project python scripts/check_model_downloads.py <scratch>/release/mei
```

The download check reads the CLI's actual pull plans and requests the first
byte of every selected file anonymously. Resolve any missing pins or files
before publishing. Verify replacement weights against the original checksums.

SwiftPM's Xcode build system compiles the pinned checkout's precompiled Metal
kernels into `mlx-swift_Cmlx.bundle`. Provisioning copies that build product
next to the binary, ahead of any older colocated library. An explicit
`MEI_METALLIB_BUILD_DIR` makes a missing bundle fatal instead of silently
selecting a wheel. Packaging uses this strict mode automatically.

Record the sidecar's source path, SHA-256, selected checkout revision and MLX
version with the run. With a custom scratch build, also pass
`MEI_VMLX_CHECKOUT=<scratch>/checkouts/vmlx-swift` to packaging. An explicit
`MEI_METALLIB_SOURCE` remains available for controlled comparisons or legacy
builds; verify it independently. Changing the Metal artifact requires the
same real-model correctness/performance checks as other runtime changes.

### Majorana on MLX

Verify the pinned GGUF, saved startup, streaming, oversize rejection, cross-origin
handling and shutdown on an isolated loopback port. Check the signed copy from
the expanded installer. Confirm that neither archive nor installer contains
a separate Majorana executable. For kernel changes compare fixed token IDs,
logits and greedy continuations against a recorded reference. Check prompt
chunk boundaries, cache copies, memory pressure and process footprint.
Run `tools/probe_majorana_prefix.py --port <port>` and
`tools/probe_majorana_batches.py --port <port> --full` on fresh servers.

## 3. Verify before tagging

Do not tag on "it builds". At minimum:

- Run the offline Swift suite separately from the live-server acceptance class:
  `swift test -j 2 --skip MeiAcceptanceTests`. `MeiAcceptanceTests` deliberately
  fails without a server; run it with `--skip-build --filter MeiAcceptanceTests`
  against the owned, guarded server, setting `MEI_ACCEPTANCE_BASE_URL` and
  `MEI_SERVED_MODEL_ID`. An offline pass does not substitute for that live gate.
- `tools/probe_mei.py` against a live server on a real staged model — streaming
  and non-streaming tool calls, cache reuse, the exact context-cap boundary.
  Expect every probe to pass (13 as of 0.5.0; the count grows as probes are
  added, so read the reported total rather than matching a number here).
  Run it with an interpreter that has `transformers` installed — the exact
  context-cap probe tokenizes locally and dies with `ModuleNotFoundError:
  transformers` otherwise. The benchmark venv has it:
  `~/projects/local-model-bench/.venv/bin/python tools/probe_mei.py ...`.
  The "PyTorch was not found" notice it prints is expected and harmless; only
  the tokenizer is used.
- If the release changes cache, prefill, or decode behaviour: a correctness gate
  comparing generated output against a known-good configuration, greedy at
  temperature 0, byte-for-byte. **Run a determinism baseline first** — the same
  prompt through two identical cold servers must produce identical output, or no
  byte comparison between runs means anything.
- Change exactly one variable between the legs of any comparison. A control that
  differs in three ways will produce a confident wrong answer.
- If the vmlx pin moved, **run a throughput gate, not just a correctness gate.**
  A re-pin can turn an upstream default on under a model family while every
  probe still passes and decode quietly drops. 0.6.0 shipped exactly that:
  upstream #455 made compiled routed-MoE decode the default for text-only
  `qwen3_5_moe`, an experiment this repo had already measured at −9.7% short
  decode and rejected. So, for every pinned contender and both context lengths
  (short and loaded), run before/after legs of the **same binary** with only the
  switch moved — `VMLX_QWEN35_COMPILE_DECODE_REGIONS=0` for the text-only
  qwen3_5_moe path, `VMLX_QWEN4_EXP_COMPILE_ROUTED_MOE=0` for the region itself —
  round-robin the legs, warm up first, n≥10, quiet machine, and keep the same
  binary, kernels, model revision, chat template and generation settings.
  Every `server.log` now prints the effective value of these switches at
  startup (`mei: vmlx switch … (source operator|mei-profile|upstream-default)`),
  so an untouched default that flips on a re-pin is visible in the log instead
  of being inferred from timings afterwards. Record the gate's numbers with the
  release; a result that is not written down is a result the next pin re-learns.
- If the vmlx pin moved and any config uses `VMLX_ENABLE_UNSAFE_COMPILE=1`,
  re-verify greedy token equality on the new pin. That flag's documented failure
  mode is silent numerical corruption, and its risk is version-dependent.
- Verify the change actually reached the binary: `strings <binary> | grep <new-symbol>`.
  A SwiftPM `edit`/path setup has silently built the unmodified dependency before.

## 4. Commit, tag, push

```bash
git commit -m "release(<version>): ..."
git tag v<version>
git push origin release/<version> && git push origin v<version>
```

## 5. Package

```bash
scripts/package_release.sh <version>
```

Produces `dist/mei-<version>-macos-arm64/`, the `.tar.gz`, and its `.sha256`.
The script verifies every file and the checksum round-trip, and fails loudly on
mismatch. Model weights are never bundled.

### Build the macOS installer from the same archive

Use the Developer ID Application and Developer ID Installer identities for
the same team. Keep credentials outside the checkout. The installer uses a
copy of the CLI with hardened runtime and a secure timestamp. The original
Homebrew archive and its checksum stay unchanged.

```bash
set -euo pipefail
name="mei-<version>-macos-arm64"  # substitute the release version
export MEI_APP_ID='Developer ID Application: <organization> (<team>)'
export MEI_INSTALLER_ID='Developer ID Installer: <organization> (<team>)'
scripts/package_installer.sh
scripts/test_installer.sh "dist/$name.unnotarized.pkg"
test ! -e "dist/$name.pkg"
productsign --timestamp --sign "$MEI_INSTALLER_ID" "dist/$name.unnotarized.pkg" "dist/$name.pkg"
pkgutil --check-signature "dist/$name.pkg" | grep 'Developer ID Installer:'
```

With upload approval, submit the signed package once using the authenticated
Apple team. Record the submission ID. If interrupted, check its status before
retrying. Wait for Accepted before stapling.

```bash
asc notarization submit --file "dist/$name.pkg" --wait
```

```bash
xcrun stapler staple "dist/$name.pkg"
scripts/test_installer.sh "dist/$name.pkg"
(cd dist && shasum -a 256 "$name.pkg" > "$name.pkg.sha256" && shasum -a 256 -c "$name.pkg.sha256")
```

These checks inspect Installer's choices, exercise the extracted scripts in a
temporary directory, check the CLI, compare Metal resources and verify
Gatekeeper. They do not install on the release host. For an existing release,
use `gh release upload` with just the two new files after verification.
Never replace the tarball or publish an intermediate package.

## 6. Publish the GitHub release

Run publishing on the trusted release Mac. Check that
`~/.local/bin/mei-publish-release` is executable before starting.

```bash
~/.local/bin/mei-publish-release create v<version> --title "Mei <version>" \
  --notes-file <notes> \
  dist/mei-<version>-macos-arm64.tar.gz \
  dist/mei-<version>-macos-arm64.tar.gz.sha256 \
  dist/mei-<version>-macos-arm64.pkg \
  dist/mei-<version>-macos-arm64.pkg.sha256
```

The tap needs the tarball URL and its checksum.

For an existing draft, run `~/.local/bin/mei-publish-release publish v<version>`.
The wrapper runs the GitHub release command and then delivers the confirmed
stable release to Languid over the private webhook. Drafts and prereleases
skip the announcement.

After Languid accepts the event, verify the release link in the post on
[@mei.computer](https://bsky.app/profile/mei.computer). If GitHub has already
published the release and delivery needs a retry, run
`~/.local/bin/mei-publish-release announce v<version>`. Languid checks for an
existing post before publishing a replay.

## 7. Update the Homebrew tap — THE STEP THAT GETS FORGOTTEN

The tap is a separate repository: `https://github.com/tijs/homebrew-tap`.
The working clone is `~/projects/homebrew-tap`; older clones also exist at
`~/projects/mei/tap` and `~/projects/mei-rc/tap`, which are NOT present in a
fresh release worktree — do not assume a `tap/` directory next to the release
branch. The formula is `Formula/mei.rb`. The primary clone can be checked out on
another product's release branch, and its local `main` can trail the remote.
Inspect its status and worktrees, fetch the remote, then use a fresh Mei worktree
from `origin/main`; preserve other products' branches and local changes.

```bash
git -C ~/projects/homebrew-tap status --short
git -C ~/projects/homebrew-tap worktree list
git -C ~/projects/homebrew-tap fetch origin main
# Substitute the version; use a new branch and an unused worktree path.
git -C ~/projects/homebrew-tap worktree add -b release/mei-<version> \
  ~/projects/homebrew-tap-mei-<version> origin/main
cd ~/projects/homebrew-tap-mei-<version>
# edit Formula/mei.rb: url -> the new release asset, sha256 -> from the .sha256
git add Formula/mei.rb
git commit -m "chore: update mei to v<version>"
git push origin HEAD:main
# Assert that remote main contains this commit; a branch-only push is not delivery.
test "$(git ls-remote origin refs/heads/main | cut -f1)" = "$(git rev-parse HEAD)"
```

If the main-branch push is rejected because the remote advanced, fetch and
reconcile that update without overwriting it, then verify the published formula
again. Do not force-push the tap or treat a successful feature-branch push as a
Homebrew release.

The `url` and `sha256` must both change. Take the checksum from the published
`.sha256` asset, not from a local rebuild — the published artifact is what users
download.

Then confirm the release is actually reachable:

```bash
brew update && brew info tijs/tap/mei    # must show the new version
```

## 7b. Merge the release back to `main` — THE OTHER STEP THAT GETS FORGOTTEN

**Assert, do not observe.** Every verification in this runbook must end in a
check that fails loudly, because the failure mode at release time is always a
command reporting success for work it did not do. 0.5.0 hit this three times:

- `package_release.sh --skip-build` packaged a binary from the previous day
  that contained none of the release, and printed "packaging OK". The version
  invariant passed because the stale binary was built after the version bump.
  Now guarded by an mtime check; still confirm
  `shasum -a 256 dist/<bundle>/bin/mei` equals the build you actually probed.
- `git checkout main` FAILS inside a release worktree when `main` is checked
  out elsewhere (`fatal: 'main' is already used by worktree at ...`). The
  subsequent `git merge --ff-only release/<v>` then reports **"Already up to
  date"** — because the branch is merging itself — and `git push origin main`
  pushes the untouched local ref. Every message reads like success.
- The same push looks clean whether or not it moved anything.

So finish 7b with the assertion, not the merge output:

```bash
git merge-base --is-ancestor v<version> main && echo IN-MAIN || echo "*** NOT IN MAIN ***"
```

Run it from any worktree. If it says NOT IN MAIN, find the worktree that owns
`main` (`git worktree list`) and merge there.


```bash
git checkout main && git merge release/<version> && git push origin main
```

The tag is not the merge. On 2026-09-12 `main` was found 19 commits behind and
0 ahead: 0.4.1 and 0.4.2 were both tagged, published and live in the Homebrew
tap, while anyone cloning the repo got pre-0.4.1 code that reported an old
version. Releases had been cut from a research branch and left there.

## Publishing model artifacts

If a release depends on a prepared artifact — a repack, a requantisation —
publish it rather than documenting the preparation. A step a user must perform
themselves is a step most will skip, and the failure is silent: they get a
working server with worse numbers and nothing to search for.

Before uploading weights:

- **Check the licence on the SOURCE.** The base model's licence governs a
  derivative. Mirror it and attribute both the original and any intermediate
  (e.g. whoever did the quantisation).
- **Verify what you are about to publish**, not what you think you built. Hash
  each shard's payload against its manifest and confirm the claimed property
  actually holds.
- **Verify what landed**, not the tool's success message. Query the repo for
  file count and sizes. "UPLOAD DONE" cannot distinguish a real transfer from a
  metadata-only commit.

### HF token gotcha

`HF_TOKEN` in the environment **shadows** `~/.cache/huggingface/token`, and
`whoami` reports whichever is winning, not which tokens exist. A read-only env
token made a write-scoped file token invisible and produced a convincing
`403 … don't have the rights to create a model` — which reads as "this token
lacks scope" rather than "you are using the wrong token". Enumerate the stores
before concluding anything about permissions.

## 8. Record it

- Kiem `proj/mei`: a note with the version, what shipped, the measured numbers,
  and anything deliberately excluded (and why).
- Check off the corresponding todos.

---

## Post-release sanity checklist

- [ ] `mei --version` in the packaged bundle prints the new version
- [ ] Download the published `.tar.gz` and `.pkg`, verify both checksums and recheck the installer signature and ticket
- [ ] `Formula/mei.rb` points at the new asset with the new checksum
- [ ] `brew info tijs/tap/mei` shows the new version
- [ ] `Package.swift` pins a **pushed** vmlx revision, never a local path
- [ ] No experiment that measured negative was swept in by a branch merge


## Preview distribution when stable qualification is incomplete

An explicitly labeled release candidate may make reviewed fixes installable
while contender qualification remains open. This does not waive any stable
promotion gate above. Before publishing a preview, require the offline suite,
focused regressions, clean remote dependency pin, checksummed binary/source
packaging and a bounded native admission check on a fitting staged model.
Record exact native evidence and every uncompleted stable gate in the release
notes. Never present a resource interruption as a quality pass/failure.

Use a prerelease tag (for example `v0.10.0-rc.1`), GitHub prerelease with
`--latest=false`, and separate Homebrew `mei-preview` formula exposing only
`mei-preview`. Keep stable `mei` and the latest stable GitHub release unchanged.
Verify the installed preview from the published asset, merge reviewed source
into main, and assert both remote parity and tag ancestry. Stable promotion
still follows every step of this runbook, including every contender's throughput
and deterministic correctness gates.
