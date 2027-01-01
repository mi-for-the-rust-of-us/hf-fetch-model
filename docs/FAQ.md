# Frequently Asked Questions

<!-- Last updated: 2027-01-01, hf-fm v0.14.4 (why `--preset safetensors` leaves files out: a new entry; post-quantum TLS: CNSA 2.0 and RFC 10024); before that, 2026-12-20, hf-fm v0.14.2 (the Minimum Rust Version moved to 1.95); before that, 2026-12-19, hf-fm v0.14.1 (post-quantum TLS: a new entry, and the TLS-pinning answer's floors moved to rustls 0.23.49; before that, v0.14.0: a link to the disk swap tutorial; `cache move --relink`, links that name the volume, and `status --strict`, in the cache section; before that, v0.13.1: replacing the disk moved repos live on, and `du`'s `TARGET MISSING`; before that, v0.13.0: moving a repo to another disk with `cache move`; before that, v0.12.6: reclaiming the duplicated copies with `cache dedupe`; before that, v0.12.5: duplicated copies and repos moved behind a link; before that, v0.12.3: growing read-ahead: GGUF costs, which models cannot be inspected remotely; reading tensor metadata from Rust; .pth on the range substrate; raising the range budgets) -->

<!--
STYLE CONVENTIONS for editing this FAQ — keep growth consistent.

1. Tone: conversational, matching the project's README voice. Address the
   reader as "you". Prefer short paragraphs over bullet points.
2. Question format: "### How do I …?" or "### What is …?" as the heading.
   Use natural-language questions — GitHub's anchor generator produces
   usable slugs from them (e.g. "#how-do-i-install-it"). Keep them in
   the contents list too.
3. Answer length: 2–4 sentences, plus at most one small code block with
   a concrete command. Anything longer is a tutorial, not an FAQ entry —
   link out instead.
4. Shell context: when showing env vars, give both variants side by
   side — `HF_TOKEN=… hf-fm …` for bash/zsh and
   `$env:HF_TOKEN="…"; hf-fm …` for PowerShell — so Windows users
   are not left guessing. (See CLAUDE.md for the project's shell policy.)
5. "MSRV" should be spelled out the first time as "Minimum Rust Version
   (MSRV)"; the acronym is OK on reuse.
6. Freshness marker: update the "Last updated" date and version at the
   top whenever any answer text changes — not for typo fixes or new
   entries that don't touch existing answers.
7. Scope: answer questions about features that actually ship today.
   Do not pre-document unshipped work — those get dedicated docs when
   they land.
8. Grouping: if a section grows past ~5 entries, consider splitting it.
   If an entry grows past ~6 sentences, consider promoting it to
   docs/tutorials/ or docs/case-studies/ and linking from here.
-->

A living list of the questions we and our early users have actually run into. If your question is not here, please open an issue on [GitHub](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues) — we add entries as real questions arrive.

## Contents

- [About hf-fetch-model](#about-hf-fetch-model)
  - [What is hf-fm? How does it differ from `huggingface-cli`?](#what-is-hf-fm-how-does-it-differ-from-huggingface-cli)
  - [How does it differ from `safetensors_explorer`?](#how-does-it-differ-from-safetensors_explorer)
  - [How does it compare with other Rust tools such as `xpeek`, `loadmaster`, `sift` or `llmfit`?](#how-does-it-compare-with-other-rust-tools-such-as-xpeek-loadmaster-sift-or-llmfit)
  - [Why the two binary names, `hf-fetch-model` and `hf-fm`?](#why-the-two-binary-names-hf-fetch-model-and-hf-fm)
  - [Is it stable? What does a `0.9.x` version number mean?](#is-it-stable-what-does-a-09x-version-number-mean)
- [Installation and authentication](#installation-and-authentication)
  - [How do I install it? What is the Minimum Rust Version?](#how-do-i-install-it-what-is-the-minimum-rust-version)
  - [How do I upgrade hf-fm? Why does `cargo install` silently keep the old version?](#how-do-i-upgrade-hf-fm-why-does-cargo-install-silently-keep-the-old-version)
  - [Does hf-fm pin its TLS dependencies? How do I pick up a security fix as a library user?](#does-hf-fm-pin-its-tls-dependencies-how-do-i-pick-up-a-security-fix-as-a-library-user)
  - [Are hf-fm's connections post-quantum?](#are-hf-fms-connections-post-quantum)
  - [Is the `hf-fm` binary code-signed? Why did my antivirus flag it?](#is-the-hf-fm-binary-code-signed-why-did-my-antivirus-flag-it)
  - [What is the `cli` feature and do I need it?](#what-is-the-cli-feature-and-do-i-need-it)
  - [How do I pass a HuggingFace token? Why does a gated model fail?](#how-do-i-pass-a-huggingface-token-why-does-a-gated-model-fail)
- [Discovery — finding what to inspect or download](#discovery--finding-what-to-inspect-or-download)
  - [A repo has many `.safetensors` files — how do I pick one to inspect?](#a-repo-has-many-safetensors-files--how-do-i-pick-one-to-inspect)
  - [A repo has many `.safetensors` files — can I pick one interactively?](#a-repo-has-many-safetensors-files--can-i-pick-one-interactively)
  - [How do I read a small config or README file from a repo without downloading it?](#how-do-i-read-a-small-config-or-readme-file-from-a-repo-without-downloading-it)
  - [How do I see a model's tensor names without downloading it?](#how-do-i-see-a-models-tensor-names-without-downloading-it)
  - [How do I read a file's tensor metadata from Rust?](#how-do-i-read-a-files-tensor-metadata-from-rust)
  - [How do I compare two HuggingFace models structurally?](#how-do-i-compare-two-huggingface-models-structurally)
  - [How do I compare two models' architecture, not just their tensors?](#how-do-i-compare-two-models-architecture-not-just-their-tensors)
  - [How do I know if a model fits on my GPU?](#how-do-i-know-if-a-model-fits-on-my-gpu)
  - [What fraction of a GGUF file is the MoE expert weights?](#what-fraction-of-a-gguf-file-is-the-moe-expert-weights)
  - [Which quant of a model fits my GPU?](#which-quant-of-a-model-fits-my-gpu)
  - [How reliable is `quants`'s sibling-repo discovery?](#how-reliable-is-quantss-sibling-repo-discovery)
  - [How do I list only the weight files in a repo, not the tokenizer and README?](#how-do-i-list-only-the-weight-files-in-a-repo-not-the-tokenizer-and-readme)
  - [Why does `--preset safetensors` leave out some `.safetensors` files?](#why-does---preset-safetensors-leave-out-some-safetensors-files)
  - [Why did `list-files` say "509 GiB total" for a repo I'd never download in full?](#why-did-list-files-say-509-gib-total-for-a-repo-id-never-download-in-full)
  - [How do I see what is already cached locally?](#how-do-i-see-what-is-already-cached-locally)
- [Cache location and management](#cache-location-and-management)
  - [Where does hf-fm store downloaded files? Is the layout compatible with Python `huggingface_hub`?](#where-does-hf-fm-store-downloaded-files-is-the-layout-compatible-with-python-huggingface_hub)
  - [My disk is getting full — which models are taking the most space?](#my-disk-is-getting-full--which-models-are-taking-the-most-space)
  - [What is a `.chunked.part` file, and is it safe to delete?](#what-is-a-chunkedpart-file-and-is-it-safe-to-delete)
  - [`du` shows a `DUP` column: is a second copy of every file normal?](#du-shows-a-dup-column-is-a-second-copy-of-every-file-normal)
  - [How do I get the duplicated copies' space back without deleting models?](#how-do-i-get-the-duplicated-copies-space-back-without-deleting-models)
  - [How do I move a model to another disk without starting a second cache?](#how-do-i-move-a-model-to-another-disk-without-starting-a-second-cache)
  - [I moved a repo to another disk behind a link — what do `du`, `cache delete` and `cache gc` do with it?](#i-moved-a-repo-to-another-disk-behind-a-link--what-do-du-cache-delete-and-cache-gc-do-with-it)
  - [I replaced the disk my moved repos live on — what do I need to watch?](#i-replaced-the-disk-my-moved-repos-live-on--what-do-i-need-to-watch)
- [Downloading large files on slow connections](#downloading-large-files-on-slow-connections)
  - [Why does my download keep timing out, and how do I extend the budget?](#why-does-my-download-keep-timing-out-and-how-do-i-extend-the-budget)
  - [My download was interrupted — do I have to start over?](#my-download-was-interrupted--do-i-have-to-start-over)
- [Errors and unexpected output](#errors-and-unexpected-output)
  - [Which file formats can `inspect` read?](#which-file-formats-can-inspect-read)
  - [Is it safe to `inspect` a `.pth` file from a repo I don't trust?](#is-it-safe-to-inspect-a-pth-file-from-a-repo-i-dont-trust)
  - [I got a `checksum mismatch` error — what do I do?](#i-got-a-checksum-mismatch-error--what-do-i-do)
  - [Why does `inspect` say `Source: remote (N range requests, X fetched)`?](#why-does-inspect-say-source-remote-n-range-requests-x-fetched)
  - [Which models can't be inspected remotely?](#which-models-cant-be-inspected-remotely)
  - [How do I avoid re-fetching the same remote header on every inspect call?](#how-do-i-avoid-re-fetching-the-same-remote-header-on-every-inspect-call)
  - [Why didn't my pipeline catch a download failure?](#why-didnt-my-pipeline-catch-a-download-failure)

---

## About hf-fetch-model

### What is hf-fm? How does it differ from `huggingface-cli`?

`hf-fetch-model` is a Rust CLI and library for downloading, inspecting, and comparing HuggingFace models. It overlaps with Python's `hf` CLI (formerly `huggingface-cli`) on the basics (fetch a repo, list files, manage the cache) but diverges in four places:

1. it downloads large files with many parallel HTTP connections,
2. it can read a model's tensor-name/dtype/shape metadata **without downloading the weights**, via narrow HTTP Range requests against the file header — `.safetensors`, `.npz`, `.gguf`, and `.pth`, all remotely. `hf` itself has no command that lists tensors (its `models` group has `ls`, `info` and `card`); the Python extension [`hf-mem`](https://github.com/alvarobartt/hf-mem) reads the same headers for its memory estimates,
3. it manages where the cache's bytes sit: `du` names the second copies Windows caches hold, `cache dedupe` reclaims them as hard links, `cache move` relocates a repo to another disk behind a link, and a link whose disk has gone is reported instead of the repo vanishing. `hf cache` has `ls`, `rm`, `prune` and `verify`, and none of these,
4. it ships as a standalone binary with no Python dependency. It writes to the same cache directory as Python `huggingface_hub`, so the two tools coexist happily.

### How does it differ from `safetensors_explorer`?

[`safetensors_explorer`](https://github.com/EricLBuehler/safetensors_explorer) by Eric Buehler is a Rust TUI for exploring safetensors and GGUF files — full-screen interactive browsing, fuzzy search over tensor names, directory-wide merging. It and `hf-fm inspect` are complementary rather than competing:

1. `safetensors_explorer` is an interactive **TUI** that shines at exploring a model locally with the keyboard; `hf-fm inspect` is a **CLI** that produces printable output (pipeable into other tools, pasteable into bug reports),
2. `safetensors_explorer` reads **local files only**; `hf-fm inspect` additionally reads the tensor metadata of a **remote** model via HTTP Range, before anything is downloaded,
3. `safetensors_explorer` currently covers **safetensors and GGUF**; hf-fm covers **safetensors, NumPy `.npz`, GGUF, and PyTorch `.pth`** — all four remote or cached (remote NPZ since v0.11.0, remote safetensors since v0.11.1, remote GGUF since v0.11.2, remote `.pth` since v0.11.4).

Reach for `safetensors_explorer` when you want to sit at a TUI and explore a model locally; reach for `hf-fm inspect` when you want to preview a remote model before downloading, or when you want text output you can pipe and paste.

### How does it compare with other Rust tools such as `xpeek`, `loadmaster`, `sift` or `llmfit`?

Several Rust tools now do part of what hf-fm does, and a few do it better on their own axis. The [ecosystem survey](rust-ecosystem-comparison.md) scores 30-odd of them on hf-fm's 14 capability areas and is re-checked at each survey date; in short, as of January 2027:

- [`xpeek`](https://github.com/samehaisaa/xpeek) reads safetensors, GGUF and PyTorch headers over HTTP Range too, diffs two Hub repos remotely (across formats, and on tensor values, a model against its quantized GGUF included), and gives a pickle load-safety verdict (`xpeek check`), which hf-fm does not.
- [`loadmaster`](https://github.com/bercaakbayir/loadmaster) plans GPU fit from real GGUF and safetensors headers, including MLA attention, `--n-cpu-moe` offload and a split across several GPUs, and prints the `llama-server` command to run. Its next version, 0.4.0, also downloads GGUFs into the HuggingFace cache and hard-links duplicates across stores.
- [`sift`](https://github.com/maxgfr/sift) ranks a repo's quants from their real headers, on quality, with a speed estimate; it fits them against host memory, not VRAM.
- [`llmfit`](https://github.com/AlexsJones/llmfit), by far the most used, answers "which models fit this machine?" from a catalog, across GPU vendors and machines.

What hf-fm alone offers is mostly on the side of the HuggingFace cache: moving a repo to another disk (`cache move`), reclaiming the second copies Windows leaves (`cache dedupe`), naming a repo whose link leads nowhere, and an accounting of every byte (`du`). It also combines SHA-256 verification against the Hub, `gc`, and `quants`, which gathers a model's quantized siblings across repos, with the same functions as a documented library. Pick the tool for the question: hf-fm when the question is about an HF repo and the cache it lands in, one of these when it is about one file, one launch, or one machine.

### Why the two binary names, `hf-fetch-model` and `hf-fm`?

They are the same program. `hf-fetch-model` is the long form that appears on crates.io and shows up in `cargo install` output; `hf-fm` is the short alias you actually type. Both binaries are installed by the same `cargo install` command — pick whichever reads better in your shell history.

### Is it stable? What does a `0.9.x` version number mean?

hf-fm is production-grade on the download and inspect paths we use daily, but the `0.x` version number means we follow Cargo's SemVer interpretation: any minor bump (`0.9 → 0.10`) is allowed to break public API. Patch bumps (`0.9.6 → 0.9.7`) do not break the API — so if you are pinning a dependency, a `~0.9` or `=0.9.7` constraint is safe. The `CHANGELOG.md` always lists breaking changes under each release.

---

## Installation and authentication

### How do I install it? What is the Minimum Rust Version?

From crates.io, in one command:

```
cargo install hf-fetch-model --features cli
```

That installs both `hf-fetch-model` and `hf-fm` into `~/.cargo/bin` (or `%USERPROFILE%\.cargo\bin\` on Windows). The Minimum Rust Version (MSRV) is **1.95**, declared via the `rust-version` field in `Cargo.toml` — Cargo warns if your active toolchain is older. If `cargo install` fails complaining about the Rust version, run `rustup update stable`.

### How do I upgrade hf-fm? Why does `cargo install` silently keep the old version?

Pass `--force` to `cargo install` and then re-check the version that actually landed:

```
cargo install hf-fetch-model --features cli --force
hf-fm --version
```

Without `--force`, `cargo install` short-circuits whenever **any** version of the binary is already in `~/.cargo/bin/` — even when crates.io has a newer release. The "already installed" notice is logged to stderr at low priority and is easy to miss in a busy terminal: the install command exits `0`, looks like it succeeded, but the binary on `PATH` is unchanged. `--force` bypasses the short-circuit and always builds the latest. The companion note at [`docs/dogfooding-feedbacks/cargo-install-silent-skip.md`](dogfooding-feedbacks/cargo-install-silent-skip.md) captures the failure mode in full — including a reproduction recipe and the proposed `hf-fm --check-update` flag tracked as a future patch-release candidate.

### Does hf-fm pin its TLS dependencies? How do I pick up a security fix as a library user?

Since v0.12.4, `Cargo.toml` requires `rustls` and `rustls-webpki` directly (since v0.14.1, `rustls` 0.23.49 and `rustls-webpki` 0.103.16), with default features off, so they add no code and no feature: they only set a floor that no dependency graph containing hf-fm can resolve below. That matters because Cargo never reads a dependency's `Cargo.lock`, so a library such as `candle-mi` can only be protected by a requirement, never by hf-fm's lockfile. A `cargo install` without `--locked` resolves fresh versions (the floors bound them from below); with `--locked` it uses the lockfile published with the crate. If your own lockfile is older than the floors, move it:

```
cargo update -p rustls -p rustls-webpki
```

### Are hf-fm's connections post-quantum?

Their key exchange is, with every HuggingFace host that supports it: of nine measured on 2027-01-01, all but the legacy `cdn-lfs.hf.co`. Since v0.14.1, hf-fm requires `rustls` 0.23.49, which offers the hybrid key exchange `X25519MLKEM768` (classical `X25519` plus the post-quantum ML-KEM-768, standardised in [RFC 10024](https://www.rfc-editor.org/rfc/rfc10024)) first and falls back to a classical group, P-384 first, for a server without it. Versions 0.11.3 to 0.14.0, built from their published lockfiles, offered it last, so they got it only from servers that asked for it with a HelloRetryRequest, as HuggingFace's do, at the cost of one more round trip per first handshake. It protects the key exchange against "record now, decrypt later"; the certificates that authenticate the servers are still classical.

**Is that CNSA 2.0 compliant?** No. CNSA 2.0 is the NSA's algorithm suite for US national security systems, and it asks for more than hf-fm or the Hub offers today:

| | CNSA 2.0 | An hf-fm connection to the Hub |
|---|---|---|
| Key exchange | ML-KEM-1024 | ML-KEM-768, in a hybrid with `X25519` |
| Server certificate | ML-DSA-87 | RSA-2048 with SHA-256, on all nine hosts |
| Encryption | AES-256 | AES-256 or AES-128, as the server picks; several pick AES-128 |

The certificates are the servers' to change. None of the nine accepted ML-KEM-1024 alone, and two accepted it in a hybrid (`SecP384r1MLKEM1024`). hf-fm keeps the classical fallback because `cdn-lfs.hf.co` still needs it. For everyone else the hybrid already answers the pressing risk: traffic recorded today and decrypted once a quantum computer exists. A forged certificate would need that computer at the moment of the connection.

### Is the `hf-fm` binary code-signed? Why did my antivirus flag it?

hf-fm is distributed as **source on crates.io**, not as a pre-built executable. When you run `cargo install hf-fetch-model --features cli`, Cargo compiles the binary **on your own machine** from source you can read. There is no publisher-signed `.exe` to verify because there is no download of a finished binary — the trust model is "build it yourself from open source," which is stronger than trusting a signature on someone else's build. So today the honest answer to "is it Authenticode/notarization signed?" is: it doesn't need to be, because nothing pre-compiled is shipped.

If a heuristic antivirus (Windows Defender SmartScreen, etc.) flags the freshly-built `hf-fm.exe` or a script that launches it, that is almost always a **behavioral false positive** — multi-connection downloaders and process-launching scripts pattern-match to loader malware. It is not specific to hf-fm. Two clean responses: build in a directory your AV is told to trust, or — if you want Windows to trust the binary itself — code-sign it. For purely local use, a self-signed certificate you import into your own Trusted Publishers store is enough:

```powershell
$cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject "CN=hf-fm (local)" -CertStoreLocation Cert:\CurrentUser\My
Set-AuthenticodeSignature -FilePath "$env:USERPROFILE\.cargo\bin\hf-fm.exe" -Certificate $cert -TimestampServer http://timestamp.digicert.com
```

A self-signed certificate is trusted only on machines where you install it; it does nothing for other users. **Publicly-trusted** signing (the kind that satisfies SmartScreen for everyone) requires a CA-issued certificate whose key lives on FIPS-140 hardware — only worth pursuing if/when hf-fm starts shipping pre-built GitHub Release binaries. The likely path then is the [SignPath Foundation](https://signpath.org/), which provides free CI-integrated Authenticode signing to qualifying open-source projects (OSI license, actively maintained, repo-owned builds — hf-fm qualifies on all stated criteria). Until pre-built binaries ship, building from source remains the recommended and verifiable install.

### What is the `cli` feature and do I need it?

hf-fm ships as a **library crate by default** — no command-line binaries unless you ask for them. The `cli` feature pulls in `clap`, `tracing-subscriber`, and the progress bar dependencies needed to build the `hf-fetch-model` and `hf-fm` executables. You need it when running `cargo install`; you do **not** need it when adding hf-fetch-model as a dependency to your own Rust project — in that case, use the default library-only build and call `FetchConfig::builder()` directly.

### How do I pass a HuggingFace token? Why does a gated model fail?

Pass `--token <value>`, set the `HF_TOKEN` environment variable, or log in once with the Python CLI's `hf auth login`. Without `--token`, every subcommand uses `HF_TOKEN`, else the token file `hf auth login` wrote (`~/.cache/huggingface/token`, or `token` under `HF_HOME`), the same order the Python tools follow (since v0.12.2). Set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` to run anonymously even when a token is configured. Gated models (like Meta's Llama releases or Google's Gemma family) require both a valid token and that you have accepted the licence on the model's HuggingFace page. When either is missing, `download`, `inspect`, and `diff` report an `authentication failed: <repo> is a gated model …` error carrying the license URL and token guidance (`download` checks the gate up front, since v0.9.3; `inspect` and `diff` diagnose the underlying 401/403 from their Range requests, since v0.10.5 — `diff` names whichever side is gated).

Three traps worth knowing:

1. **A gated repo's metadata is public.** `list-files` and `inspect --list` fill in sizes and SHA256 hashes with no token at all — only *content* requests (downloads, header Range requests) hit the gate. A successful listing is not proof of access.
2. **Each gated family is licensed separately.** Accepting the Llama 3.2 license grants nothing for Llama 3.1 — request access on the exact repo you need.
3. **Fine-grained tokens need the gated-repo permission.** A fine-grained token without *"Read access to contents of all public gated repos you can access"* gets 403 even after the license is accepted; classic "read" tokens don't have this failure mode.

One useful consequence of trap 1: you can answer *"does this gated model even fit my GPU?"* **before** accepting any license. The public listing already shows the `.safetensors` sizes (their sum ≈ the weight bytes), and popular gated models usually have byte-identical ungated mirrors — verify with `list-files` on both and compare the SHA256 columns; if every LFS hash matches, the mirror *is* the model. Then `hf-fm inspect <mirror> --check-gpu --context N` gives the full header-precise verdict, license-free. Example: `NousResearch/Meta-Llama-3.1-8B` mirrors `meta-llama/Llama-3.1-8B` hash-for-hash.

```
# bash / zsh
HF_TOKEN=hf_xxx hf-fm meta-llama/Llama-3.2-1B

# PowerShell
$env:HF_TOKEN="hf_xxx"; hf-fm meta-llama/Llama-3.2-1B
```

---

## Discovery — finding what to inspect or download

### A repo has many `.safetensors` files — how do I pick one to inspect?

Use `inspect --list` to see them all with sizes, then call `inspect <repo> <n>` with the index you want:

```
hf-fm inspect Qwen/Qwen2.5-Coder-7B-Instruct --list
# → 1  model-00001-of-00004.safetensors  4.54 GiB
#   2  model-00002-of-00004.safetensors  4.59 GiB
#   …
hf-fm inspect Qwen/Qwen2.5-Coder-7B-Instruct 2 --tree
```

Indices are stable for as long as the repository does not change remotely — for scripted reproducibility, pass the `--revision <sha>` that `--list` prints in its header to both commands. Since v0.10.5, the listing covers every tensor format `inspect` can read (`.safetensors` / `.gguf` / `.npz` / `.pth`), so a GGUF-only repo lists and index-resolves the same way. Prefer one command over two? The next question covers the interactive `--pick` flag, which shares the same numbered universe.

### A repo has many `.safetensors` files — can I pick one interactively?

Yes — `--pick` (since v0.10.5) collapses the two-step `--list` → `inspect <repo> <n>` workflow into one command:

```
hf-fm inspect little-lake-studios/demoncore-flux demonCORE --pick --dtypes
# Multiple tensor files match "demonCORE" in little-lake-studios/demoncore-flux:
#   1  transformer/demonCORENSFW_fluxV11.safetensors     15.40 GiB
#   2  transformer/demonCORESFWNSFW_fluxV12.safetensors  15.40 GiB
#   3  transformer/demonCORESFWNSFW_fluxV13.safetensors  15.40 GiB
# Pick [1..3]: 3
# Resolving to transformer/demonCORESFWNSFW_fluxV13.safetensors
```

Under `--pick`, the positional argument is a **case-insensitive substring** filter, never a numeric index: when exactly one file matches, hf-fm skips the prompt and resolves directly (printing `Resolving to <name>` on stderr); with no positional at all, the picker offers every supported tensor file. It composes with every rendering flag (`--tree`, `--dtypes`, `--filter`, `--limit`, `--check-gpu`, `--json`) — the table and prompt go to **stderr**, so `--pick --json > out.json` still writes clean JSON to the file. Pressing Enter on an empty line (or Ctrl-D / Ctrl-Z) cancels with a non-zero exit code.

`--pick` requires an interactive terminal (stdin and stderr attached). In scripts and CI, use `--list` + the numeric index instead — the two workflows coexist and share the same alphabetically-sorted file universe, so `#3` means the same file in both.

### How do I read a small config or README file from a repo without downloading it?

Use `peek` (v0.11.5) — it reuses `inspect`'s HTTP Range substrate, but for everything `inspect` doesn't cover: `config.yaml`, `README.md`, license texts, `.gz`-compressed sidecars. It never parses tensor headers (`inspect` rejects `.safetensors`/`.gguf`/`.npz`/`.pth` and points you back here for anything else):

```
hf-fm peek julien-c/dummy-unknown README.md
hf-fm peek julien-c/dummy-unknown config.json --head 5
```

`--head N` / `--tail N` bound the read (lines by default, `--bytes` for raw byte counts); `--tail --bytes` is one cheap Range-from-end request, `--tail` lines does a bounded backward scan. A `.gz`-suffixed file is transparently decoded (composes with `--head`, not with `--tail` — gzip is sequential, so decompress with `--head` and pipe through `tail` instead):

```
hf-fm peek bluelightai/clt-qwen3-1.7b-base-20k features/index.json.gz --head 5 --bytes
```

`--max <SIZE>` (default `10 MiB`) is the safety cap: an unbounded `peek` of a file over the cap is **rejected before any content byte is fetched**, not truncated to raw output — accidentally peeking a multi-gigabyte weight file gets a clear error pointing at `inspect` instead of binary garbage on your terminal. There's no `--cached` flag; the cached equivalent is `cat $(hf-fm cache path <repo>)/<file>` (`Get-Content` on PowerShell).

### How do I see a model's tensor names without downloading it?

Run `hf-fm inspect <repo>` with no filename for a per-file (or, on sharded repos, per-shard) rollup — tensor *counts* and parameters. To see the tensor *names*, either name a specific file (or an index from `--list`), or add `--filter "<substring>"`, which lists the matching names nested under each shard/file (e.g. `--filter "layers.0."` for everything in block 0; the match is case-insensitive). Internally, hf-fm fetches only the JSON header via an HTTP Range request — for a typical 2 GiB safetensors file, you transfer maybe 70 KiB of metadata. Add `--tree` for the hierarchical view that groups numeric layers (`layers.[0..27]   (×28)`), or `--dtypes` for a dtype-and-parameter summary. For a complete walkthrough on a real 4-shard model, see [Inspect before you download](tutorials/inspect-before-downloading.md).

### How do I read a file's tensor metadata from Rust?

Call `hf_fetch_model::inspect_safetensors`, `inspect_gguf`, `inspect_npz` or `inspect_pth` with a repo id and a filename. Each reads the local cache first and otherwise fetches only the header over HTTP Range, returning the tensors, where they came from and, for a remote read, the requests and bytes it cost. If you download with a `FetchConfig`, call the `_with_config` twin instead (for example `inspect_npz_with_config(repo, file, &config)`), so that a custom `output_dir` is the cache it reads. The [configuration guide](configuration.md#header-inspection) covers the rest of the API.

### How do I compare two HuggingFace models structurally?

`hf-fm diff <REPO_A> <REPO_B>` classifies every tensor across both repos into four buckets — *only-in-A*, *only-in-B*, *dtype/shape differences*, and *matching* — by reading each side's safetensors headers via HTTP Range (no weight data downloaded). For scaled-sibling pairs (one model is a bigger sibling of the other in the same family) the per-tensor output is dominated by the extra-layer wall, so reach for `--dtypes` instead:

```
$ hf-fm diff openai/gpt-oss-20b openai/gpt-oss-120b --dtypes
Left out 1 file (12.82 GiB) not named by the shard index in openai/gpt-oss-20b: original/model.safetensors
Left out 7 files (60.77 GiB) not named by the shard index in openai/gpt-oss-120b: original/model--00001-of-00007.safetensors, original/model--00002-of-00007.safetensors, original/model--00003-of-00007.safetensors and 4 more
  A: openai/gpt-oss-20b
  B: openai/gpt-oss-120b

  Dtype  A Tensors    A Size  B Tensors     B Size       Δ Size
  U8            96  9.46 GiB        144  56.73 GiB   +47.28 GiB
  BF16         363  3.36 GiB        543   4.04 GiB  +692.20 MiB
  ─────────────────────────────────────────────────────────────
  A: 459 tensors, 12.82 GiB | B: 687 tensors, 60.77 GiB | Δ: +228 tensors, +47.95 GiB
```

This is a side-by-side per-dtype histogram with a signed Δ Size column. Same dtype mix on both sides plus proportional scaling = scaled siblings (same architecture, different size). A dtype present in only one side, or a wildly disproportionate Δ Size ratio across dtypes, would point at an architectural variant rather than a clean scale-up. Composes with `--filter` (histograms aggregate over filtered tensors only) and `--json`. The complementary text mode `diff` (without `--dtypes`) remains useful for short tensor-level inspections — see `hf-fm diff --help`.

For deeper structural analysis on the per-tensor list (when `--dtypes` says "same dtype mix but I want to see *which* tensors differ"), the JSON output now ships a `byte_count` field on every entry. Pipe it through `jq` to collapse `only_a` / `only_b` entries by name pattern — useful when one side has 200 extra layers and you want the *kinds* of new tensors, not the raw 200-row list:

```bash
hf-fm diff org/model-A org/model-B --json \
  | jq -r '
      .only_b
      | group_by(.name | gsub("[0-9]+"; "{N}"))
      | map({
          pattern: (.[0].name | gsub("[0-9]+"; "{N}")),
          tensors: length,
          bytes: (map(.b.byte_count) | add),
        })
      | sort_by(-.bytes)
      | .[] | "\(.pattern)  \(.tensors)  \(.bytes) bytes"
    '
```

For a scaled-sibling pair this collapses `model.layers.0.self_attn.q_proj.weight`, `model.layers.1.self_attn.q_proj.weight`, … into a single `model.layers.{N}.self_attn.q_proj.weight` line with a count and a summed-byte total. The same recipe with `.only_a` swapped in does the symmetric job.

That numeric-segment heuristic is now also a built-in flag: `--collapse` groups only-A / only-B / dtype-shape-differences into `Pattern / Tensors / Bytes` tables directly, no `jq` needed — reach for it first. The `jq` recipe above is still worth keeping around for cases `--collapse` doesn't cover: it only groups by digit-run substitution, independently per section (no cross-referencing between only-A and only-B, no expert-routing-aware grouping), so a different heuristic on your own pair is still a `jq` filter away.

### How do I compare two models' architecture, not just their tensors?

`hf-fm diff` and `--dtypes`/`--collapse` above answer *what changed in the tensors*; `hf-fm diff-config <REPO_A> <REPO_B>` answers *why* — a field-by-field diff of `config.json`'s architecture fields (layer count, hidden size, GQA/sliding-window/hybrid-layout fields, and more):

```
$ hf-fm diff-config openai/gpt-oss-20b openai/gpt-oss-120b

  A: openai/gpt-oss-20b
  B: openai/gpt-oss-120b

  Field              A                                                              B
  num_hidden_layers  24                                                             36
  layer_types        sliding_attention, full_attention, sliding_attention, full_a…  sliding_attention, full_attention, sliding_attention, full_a…

  2 of 23 fields differ
```

Reach for this when `diff --dtypes` shows a size jump and you want the architectural cause without eyeballing two raw `config.json` files side by side. Add `--all` to see matching fields too (default is differences-only); `--json` always carries every field with a `differs` flag, regardless of `--all`.

### How do I know if a model fits on my GPU?

Pass `--check-gpu` for a weights-vs-VRAM verdict, and add `--context N` for the full picture including the KV cache:

```
hf-fm inspect meta-llama/Llama-3.2-3B --cached --check-gpu --context 32768
```

`--check-gpu` alone reads the device's total / free / used VRAM via [`hypomnesis`](https://crates.io/crates/hypomnesis) (NVML on Linux/Windows, DXGI on Windows, Metal on macOS; `nvidia-smi` fallback), sums the model's weight bytes across every shard, and prints a one-line `✓ X.YZ GiB headroom` / `✗ short by X.YZ GiB` verdict. Default device is `0`; pass `--check-gpu 1` on a multi-GPU box. Works on the cached and network paths identically. Where no backend can read the device, the verdict reports `unavailable — <reason>` and the command still exits 0 — `--check-gpu` is informational, never a gate.

**`--context N` (v0.10.4) makes it real.** Weights are the easy part; on a consumer card the KV cache is what decides whether a long context fits. `--context N` reads the model's `config.json` and computes the KV bytes at sequence length `N`, then measures the fit against `weights + KV`:

```
  Model weights:  5.98 GiB  (BF16, 3.21B params)
  KV cache @ ctx=32768:  3.50 GiB  (BF16)
  Total:          9.48 GiB  (weights + KV)
  Fit:            ✓ 4.20 GiB headroom (weights + KV; runtime extra)
  Spilling:       not sampled (platform supports detection)
```

The estimate is **parameter-driven, not a per-model lookup table** — it applies the universal formula `2 × layers × kv_heads × head_dim × N × dtype_bytes` to the model's actual architecture integers, so a model hf-fm has never seen computes correctly. It is architecture-aware where the simple formula breaks:

- **GQA** (Llama-3, Mistral): uses `num_key_value_heads`, not the query-head count (often a 4×+ difference).
- **Sliding window** (Mistral, Phi): KV caps at the window. Gemma-2 / Gemma-3 mix local and global layers, which are *blended* (global layers at full context + local layers at the window).
- **Hybrid Mamba/attention** (Granite-4, Nemotron-H, Bamba, Qwen3-Next): KV applies only to the few attention layers, and a separate `Recurrent state` line reports the fixed Mamba2 state (which does **not** grow with context). This is why a hybrid fits far more context than a same-size transformer.
- **MLA** (since v0.14.6: DeepSeek-V2 to V3.2, Kimi K2 and K2.5, GLM-4.7-Flash, GLM-5 to 5.2, Mistral Small 4, Hy4 and others): each layer caches one compressed vector per token, so the formula becomes `layers × (kv_lora_rank + qk_rope_head_dim) × N × dtype_bytes`, plus an indexer key on the layers that have one (DeepSeek-V3.2, GLM-5, Hy4). The per-head formula above would give about 7 times too much for DeepSeek-V2-Lite and 25 times for DeepSeek-V3.

`--context` requires `--check-gpu`, and composes with `--json` (the `gpu_check` object gains a `kv_cache` sub-object and `model.total_bytes`).

**Known limitations** — all flagged in the output, none silent:

- **The MLA figure assumes an engine that caches the compressed vector.** `llama.cpp` and vLLM do, for the models they support, and so does `transformers` since 5.15 (5.18 for the models with an indexer). Earlier `transformers` releases cache every head in full, which for DeepSeek-V3 is 71 times more; so does `llama.cpp` with a GGUF converted before it supported MLA.
- **Other MLA models are skipped.** MiniCPM3, Kimi-Linear, Ling-3.0 and Mistral Large 4, among others, lay their cache out differently, or differently from one engine to the next. So are some re-quantized repos whose config has an indexer that its `model_type` lacks. They print `KV cache: skipped (MLA / latent attention: …)` with the reason, and the verdict falls back to the weights alone.
- **Mixed sliding-window is approximate** (within a few percent): the Gemma blend models the *count* of local vs global layers, not their exact positions in the stack.
- **KV dtype is assumed equal to the activation dtype.** The KV element size comes from the config's `torch_dtype` or `dtype` (bf16 / fp16 = 2 bytes), independent of weight quantization. If you run an FP8 / Q4 KV cache to fit more context, the real figure is smaller — so treat the reported number as a safe upper bound.
- **Non-Mamba2 recurrent state is excluded.** For Qwen3-Next (Gated DeltaNet) and Jamba (Mamba1) the *attention* KV is correct, but the recurrent state is labeled `excluded (small, constant)` rather than computed — it is tens of MiB and constant in context, so it never flips a consumer-GPU verdict.

### What fraction of a GGUF file is the MoE expert weights?

Pass `--group-by` with a glob matching the expert tensor names:

```
hf-fm inspect poolside/Laguna-XS-2.1-GGUF Q4_K_M.gguf --group-by 'blk.*.ffn_*_exps.weight'
```

This buckets every tensor into MATCHED / OTHER by name and prints byte totals, percentages, and — when the matched names carry a single, unambiguous numeric layer index — a `per-MoE-layer expert cost` line. That per-layer figure is exactly what CPU-expert-offload planning (`llama.cpp`'s `--n-cpu-moe`) needs: a large MoE checkpoint that looks too big for your VRAM at first glance can still fit once you know only a fraction of it is expert weight that can live in system RAM. This surfaced from a real [dogfooding session](dogfooding-feedbacks/hf-fm-dogfooding-vram-fit-laguna-session.md) sizing quant candidates by hand with `awk`.

### Which quant of a model fits my GPU?

Pass `--fits` to `quants`:

```
hf-fm quants poolside/Laguna-XS-2.1 --fits 16GiB --reserve 2.5GiB
```

This aggregates the base model's quant sibling repos into one table, sorted by size, and adds a `RESIDENT`/`PLAN` column pair. Candidates that already fit under the budget render `full GPU` with no network cost; only over-budget `.gguf` files are inspected to compute a `--n-cpu-moe N` offload plan, so a checkpoint that looks too big at first glance can still surface as viable once its `MoE` expert tensors are known to be offloadable. `--reserve` carves out headroom (KV cache, runtime) from the budget before the comparison. See the [tutorial](tutorials/pick-a-quant-that-fits.md) for the full walkthrough.

### How reliable is `quants`'s sibling-repo discovery?

There is no HuggingFace Hub endpoint for "find the quant siblings of this repo", so `quants` combines two imperfect signals: a naming match (any repo whose ID contains the base model's short name) builds the candidate pool, and — for `.gguf` candidates — the file's own metadata backlink (`general.source.url` / `general.base_model.*.repo_url`) confirms it when present and checkable. A candidate is only ever *excluded* when a backlink explicitly names a different repo; no backlink, or a failed backlink check (network error, a gated repo), still lists the candidate, just without the `verified` mark — a transient failure should never hide a real candidate. In practice this means naming matches occasionally include unrelated repos that happen to share the base model's name (a full-precision mirror, an unrelated fine-tune) — the stderr summary line's verified count and each row's provenance are the signal to sanity-check before trusting a result.

### How do I list only the weight files in a repo, not the tokenizer and README?

Use `list-files` with a `--preset` matching the weight format:

```
hf-fm list-files google/gemma-2-2b-it --preset safetensors
hf-fm list-files google/gemma-scope-2b-pt-transcoders --preset npz
```

The presets bundle the weight extension plus the common config files (`*.json`, `*.txt`, and for `npz` the `config.yaml` GemmaScope uses). Available presets are `safetensors`, `gguf`, `npz`, `pth`, and `config-only` — `hf-fm list-files --help` shows the full list.

### Why does `--preset safetensors` leave out some `.safetensors` files?

Because they repeat the model, or its pipeline does not use them. Many repos hold the same weights in two precisions, in two layouts, or both as a pipeline and as one file: all of SDXL's `.safetensors` files come to 32.82 GiB, where `diffusers` downloads 13.24. Since v0.14.4 the preset fetches what `diffusers` would and names the others, with the reason:

```
$ hf-fm stabilityai/stable-diffusion-xl-base-1.0 --preset safetensors --dry-run
Left out 5 files (6.62 GiB) holding another variant of the weights: text_encoder/model.fp16.safetensors, text_encoder_2/model.fp16.safetensors, unet/diffusion_pytorch_model.fp16.safetensors and 2 more
Left out 3 files (12.97 GiB) not read by the pipeline in model_index.json: sd_xl_base_1.0.safetensors, sd_xl_base_1.0_0.9vae.safetensors, sd_xl_offset_example-lora_1.0.safetensors
Hint: add --filter "*.safetensors" to include every file
```

Three ways to choose otherwise: `--filter "*.safetensors"` downloads them all, `--filter` with a narrower pattern (`"sd_xl_base_1.0.safetensors"`) adds just that file, and `--variant fp16` takes the half-precision weights instead of the full ones, 6.62 GiB here. ComfyUI and similar tools often want the single-file checkpoint: add it with `--filter`, or fetch it alone with `hf-fm download-file`. The exact rules are in the [CLI reference](cli-reference.md#what---preset-safetensors-leaves-out).

### Why did `list-files` say "509 GiB total" for a repo I'd never download in full?

Some `.gguf` repos hold N *mutually-exclusive* quantizations of the same model (`Q4_K_M.gguf`, `Q5_K_M.gguf`, `Q8_0.gguf`, ...) rather than N shards of one file — summing their sizes implied a single download nobody would make. `list-files`, `du <repo>`, and `search --show size` now detect this shape (versus a genuinely sharded file, where the total is correct because every shard is needed) and show a `min to max (mutually exclusive quants)` range instead:

```
hf-fm list-files bartowski/gemma-2-2b-it-GGUF --preset gguf
#   11 files, 1.30 GiB to 9.74 GiB (mutually exclusive quants)
```

`list-files --json` and `du <repo> --json` keep `total_bytes` as the plain sum (still well-defined, just not the useful number here) and add `quant_alternatives`/`size_min`/`size_max` alongside it — an additive schema change, so existing consumers reading only `total_bytes` are unaffected.

### How do I see what is already cached locally?

Four views, in order of detail:

- `hf-fm list-families` — grouped by model architecture (`gemma2`, `llama`, `qwen2`, …), one repo per line under each family. Shows which cache directory you are looking at on the first line.
- `hf-fm du` — one row per repo with disk usage and a partial-download marker, sorted largest first. Type `hf-fm du <N>` to drill into the Nth repo and see its files.
- `hf-fm du --tree` — hierarchical view of every cached repo and its files in a single box-drawing tree, with sizes right-aligned across all rows. Composes with `--age` to add a last-modified column on each repo branch.
- `hf-fm status <repo>` — per-file completeness status for one repo.

---

## Cache location and management

### Where does hf-fm store downloaded files? Is the layout compatible with Python `huggingface_hub`?

Yes, fully compatible. hf-fm writes to `~/.cache/huggingface/hub/` by default (or `$HF_HOME/hub/` when the environment variable is set), using the same `models--<org>--<name>/` directory layout, the same `blobs/` and `snapshots/` subfolders, and the same `refs/` ref files that Python's `huggingface_hub` produces. You can download a model with Python and inspect it with hf-fm, or vice versa, without either tool noticing the other. On Windows the path is `%USERPROFILE%\.cache\huggingface\hub\`. Since `huggingface_hub` 1.32, the Python tools may also keep Xet files once for the whole cache, in a shared blob store at `<cache>/blobs/` that each repo's `blobs/` links into (where symlinks are available); hf-fm reads such repos and, since v0.12.2, counts that store in `du`, while writing its own downloads the classic way.

### My disk is getting full — which models are taking the most space?

Run `hf-fm du` for a size-sorted summary. Each row has a `#` index you can pass back to the command to see that repo's files one level deeper (`hf-fm du 3`), and `du --age` adds a "last modified" column that is handy for spotting models you downloaded once months ago and never touched again. When you have identified what to remove, use `hf-fm cache delete <repo-id>` (repo ID or the numeric index from `du`); it prompts for confirmation unless you pass `--yes`. `cache delete` also takes several repos in one call (`hf-fm cache delete 3 7 --dry-run` previews both; every argument is resolved before anything is removed, and each index prints the repo it resolved to, because indexes shift after a deletion). On Windows, read the `DUP` column first: it may be the biggest saving in the cache (see the `DUP` answer below). For bulk reclaiming — age-based or size-budget eviction with a `--dry-run` preview — the [Clean up before your disk fills](tutorials/clean-up-before-your-disk-fills.md) tutorial walks the whole `du` → `status` → `cache dedupe` → `cache gc` workflow on a real 763 GiB cache. If Python tools share the cache, files in their shared blob store stay after `cache delete` or `cache gc` (both say how much); `hf cache prune` reclaims the ones no repo links to.

### What is a `.chunked.part` file, and is it safe to delete?

`.chunked.part` files are temporary staging files for multi-connection downloads — hf-fm writes downloaded bytes there before renaming them into the final blob. From v0.9.8 onwards they also persist across interruptions so the next invocation can resume from them, paired with a small `.chunked.part.state` JSON sidecar that tracks per-chunk progress. They are safe to delete when you have abandoned a download for good — run `hf-fm cache clean-partial` for a prompted cleanup (add `--dry-run` to preview, `--yes` to skip confirmation); the sweep removes the partial and its sidecar together. A repo with a stale partial also shows up as a `●` marker in `hf-fm du`. Since v0.12.2 the same holds for the `.incomplete` files that `hf-hub` and Python's `huggingface_hub` download into: `du` marks them, `status` attributes them to their file, and `clean-partial` removes them, skipping any whose download is still running.

### `du` shows a `DUP` column: is a second copy of every file normal?

On Windows, yes, and it is where a fifth of a cache can go. The cache stores each file once, as `blobs/<etag>`, and puts a pointer at `snapshots/<commit>/<name>`. On Linux and macOS the pointer is a symlink, so the bytes exist once. `hf-hub`, which hf-fm uses to write, never tries a symlink on Windows (they need Developer Mode or an elevated shell), so the pointer it writes is a full copy and the bytes exist twice, until hf-fm links it to its blob (since v0.12.6, below). Since v0.12.2 `du` counts both, because both occupy the disk; since v0.12.5 it says which part is the second copy. The `DUP` column and the footer line (`154.16 GiB of 763.22 GiB are duplicated copies (21 repos)`) are that part, `du --sort dup` puts the repos with the most at the top, and `du <repo>` ends with `duplicated copies 7.12 GiB · orphan blobs 0 B · partial downloads 0 B · bookkeeping 140 B`, which together with the listed bytes add up to the bytes on disk.

The figure is found by length (a snapshot file the same length as a blob, in the same repo, that is not a link to it), so it is almost always right and occasionally an attribution: `du --verify-duplicates` hashes each copy against its blob's name, which for an LFS file is the SHA-256 of its content, and says which copies differ and how many (git-stored files, named by a 40-digit git hash in most repos) it cannot check. It takes as long as reading the copies.

`du` also lists the cache's dataset and Space repos (`datasets/<org>/<name>`, `spaces/<org>/<name>`), so its total is the cache's; `cache delete` accepts them, `cache gc` leaves them alone and says how many it leaves out.

### How do I get the duplicated copies' space back without deleting models?

Run `hf-fm cache dedupe` (since v0.12.6, [#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21)), with `--dry-run` first to see what each model repo could reclaim. It compares every copy with its blob byte for byte and replaces each one that matches with a hard link to the blob, so the model keeps every file and the second copy's bytes are freed: 154.16 GiB of 763.22 GiB on the maintainer's cache, in 1 min 34 s. Since v0.12.6 hf-fm also links the copy `hf-hub` writes for a new download to its blob, so new LFS files are not stored twice. The [cache tutorial](tutorials/clean-up-before-your-disk-fills.md#reclaiming-the-copies-keeping-every-model-cache-dedupe) walks through a run, and the [CLI reference](cli-reference.md#cache-dedupe-flags) covers `--verify`, what is left alone and why, and what sharing bytes through a hard link means.

### How do I move a model to another disk without starting a second cache?

Run `hf-fm cache move <repo> <DIR>` (since v0.13.0), with `--dry-run` first. It copies the repo to `<DIR>/models--org--name`, hashing every file with SHA-256 as it is copied and again when read back. It then replaces the repo's cache entry with a link to the copy, checks the link, and deletes the original (`--keep-original` keeps it). The cache stays one cache: hf-fm, `hf-hub` and Python's `huggingface_hub` all follow the link, and `du` shows where the bytes are. `cache move <repo> --back` brings the repo home again, and a repo already moved can move on to a third disk.

On Windows the link is a directory junction, which needs no administrator rights or Developer Mode (a symlink would); on Linux and macOS it is a symlink. Since v0.14.0 the junction names the disk's volume (`\\?\Volume{GUID}\…`) rather than its drive letter, so it follows the disk if Windows gives it another letter, and never leads to another disk that takes the old one; the preview and the result say so. A junction can only point to a local volume, so a network share (a UNC path, or a drive letter mapped to one) is refused in the preview, before anything is copied. A FAT32 volume, such as most USB sticks, cannot hold a file over 4 GiB; exFAT and NTFS can. A repo that Python keeps in its cache-wide shared blob store (`huggingface_hub` ≥ 1.32 with symlinks) is refused too, because its links would dangle once the repo is elsewhere.

A move can be interrupted safely: nothing in the cache changes until the copy is complete and verified, and running the same command again copies only what is missing. If the interruption falls inside the swap itself, after the cache entry was set aside, `du` warns that the repo is out of the cache and names the command that puts it back (`cache move <repo> --back`). While `<cache>/.hf-fm-move/` holds something (a kept original, or what an interrupted move left), `du` reports its bytes on a line of their own, and Python's `scan_cache_dir` lists that directory among its warnings as "not a valid HuggingFace cache directory"; it still reads every repo. Delete the kept original once you are satisfied, and the warning goes. The [CLI reference](cli-reference.md#cache-move-flags) has the details.

### I moved a repo to another disk behind a link — what do `du`, `cache delete` and `cache gc` do with it?

`du` follows the link: the repo counts as cache usage wherever its bytes are, its row ends with `→ D:\hf-cache\models--gpt2`, and when the cache spans more than one volume the footer adds `By volume: C: 762.71 GiB · D: 525.44 MiB`, which answers the question the move was for (what the cache takes from `C:`). Python's `huggingface_hub` reads the link too. `cache delete` removes the link and leaves the bytes where they are, says so, and reports that it freed nothing here; `--with-target` deletes the bytes as well, only from a directory named like the repo's cache folder, and always asks, `--yes` or not. It is not atomic (it deletes the bytes, then the link, so a failure in between leaves the link pointing at a partly emptied directory; run it again, or remove the link without the flag and the leftovers by hand), and it follows a chain of links only to its end, removing just the outermost link, so point the link straight at the directory. `cache gc` skips relocated repos with a note, since evicting one frees nothing on the cache's own disk.

`cache move` (above) makes such a repo in one command. A repo whose bytes you already copied to the other disk by hand (robocopy, Explorer, `cp`) needs no second copy and no hand-made link: `hf-fm cache move <repo> <DIR> --relink` (since v0.14.0) checks the copy offline against the SHA-256 names of its files and points the repo's link at it, deleting nothing. It needs the repo to be behind a link already; a repo still in the cache is moved with plain `cache move`.

### I replaced the disk my moved repos live on — what do I need to watch?

Two things do not follow the bytes when you copy that disk to a new one with robocopy, Explorer, `cp` or `rsync`. First, an outside copy turns each hard link into two files (unless the tool preserves them, as `cp -a` and `rsync -H` do), so a repo `cache dedupe` had deduplicated is inflated again: run `hf-fm cache dedupe` on the new disk. Second, the links in the cache still lead to the old disk. Point each one at the new disk with `hf-fm cache move <repo> <DIR> --relink` (since v0.14.0): it hashes the copy's files against their SHA-256 names, and, while the old disk is still readable, refuses a copy that does not hold what the old link leads to, then swaps the link without copying or deleting anything. On Windows, a link made since v0.14.0 names the old disk's volume, so it can never resolve to the new disk by accident. A Windows link made before stores a path with its drive letter: until it is relinked, give the new disk a different letter, or give it the old one only once the old disk is disconnected for good, since an old disk that takes its letter back captures the link and every check then passes on the wrong bytes. Relinking such a link onto the copy it already leads to also rewrites it to name the volume. On Linux and macOS a symlink always holds a path, relinked or not, so whatever is mounted at that path is what it reads: mount the old disk elsewhere. Then `hf-fm du` should list no `TARGET MISSING`, and `hf-fm cache verify <repo>` hashes each moved repo's files against the Hub.

While the disk is missing, `du` lists each repo behind it last, as `TARGET MISSING` (since v0.13.1; until then such repos were left out without a word), and its footer points to `--relink`; `du --strict` and, since v0.14.0, `status --strict` exit non-zero for scripts. `hf-fm cache delete <repo>` removes only the dangling link, for a repo you no longer want. The [CLI reference](cli-reference.md#moving-the-disk-itself) walks through a relink with real output, and the tutorial [Replace the disk your moved models live on](tutorials/replace-the-disk-your-moved-models-live-on.md) through a whole swap.

---

## Downloading large files on slow connections

### Why does my download keep timing out, and how do I extend the budget?

By default hf-fm gives each file a 300-second budget — fine for typical multi-GiB safetensors at typical home-broadband speeds, but it can run out before a 10 GiB file finishes if your effective throughput is below ~35 MiB/s. Pass `--timeout-per-file-secs <N>` to extend it; `1800` (30 minutes) is a sensible value for files in the 5–15 GiB range on slower links. The companion `--timeout-total-secs` flag is an overall wall-clock budget for the whole invocation — it bounds a multi-file batch *and* a single large file (including `download-file`), elapsing whichever comes first against the per-file limit. (Before v0.10.5 the total budget was only checked between files, so it silently failed to interrupt a single dominant download; it is now a hard cap on in-flight transfers too.)

```
hf-fm google/gemma-4-E2B-it --preset safetensors --timeout-per-file-secs 1800
```

### My download was interrupted — do I have to start over?

No. As of v0.9.8, hf-fm preserves the partial `.chunked.part` file plus a small `.chunked.part.state` sidecar that records per-chunk progress; the next time you run the same command, each parallel chunk picks up from where it stopped. This works across timeouts, Ctrl-C, and crashes — as long as the file on the remote did not change (the etag is verified before resuming). If the etag does not match, hf-fm starts fresh and tells you so.

---

## Errors and unexpected output

### Which file formats can `inspect` read?

Four tensor formats, all remote via HTTP Range or cached: `.safetensors` (remote since v0.11.1), NumPy `.npz` (remote since v0.11.0), `.gguf` (remote since v0.11.2), and PyTorch `.pth` (remote since v0.11.4 — only the `data.pkl` pickle stream inside the `ZIP` archive is fetched, never the tensor-data files). One error points at the edge of that support: an unsupported extension (`.bin`, etc.) gives `hf-fm inspect supports .safetensors, .gguf, .npz, or .pth (got .bin for …)`. On a repo you have not fetched yet, `hf-fm list-files <repo>` shows what is available first. For everything else in a repo — `config.yaml`, `README.md`, `.gz` sidecars — use `peek` (v0.11.5) instead; see [the Discovery entry above](#how-do-i-read-a-small-config-or-readme-file-from-a-repo-without-downloading-it).

### Is it safe to `inspect` a `.pth` file from a repo I don't trust?

Yes — hf-fm never executes arbitrary code from a `.pth` file, cached or remote. PyTorch's `.pth` format is a ZIP archive containing a pickle stream (`data.pkl`); Python's own `pickle.load()` can execute arbitrary code embedded in that stream, which is the well-known reason `torch.load(weights_only=False)` is considered unsafe on untrusted files. hf-fm never touches Python's pickle loader — the `anamnesis` parser crate implements its own minimal pickle interpreter (~36 opcodes) with an explicit `GLOBAL` allowlist: only PyTorch tensor-reconstruction calls (`torch._utils._rebuild_tensor_v2` and friends) and `collections.OrderedDict` are permitted, and any other reference is rejected before it can do anything. The parser is additionally hardened against unguarded-allocation denial of service — a crafted file that declares an astronomical pickle size or tensor count fails fast with a clear error instead of driving a multi-GiB allocation. `inspect` reads metadata only — no tensor data is ever materialised, cached or remote — so the blast radius of a malicious `.pth` is "the parse returns an error," not "arbitrary code runs."

What `inspect` does not give is a verdict on whether the file is safe for *you* to `torch.load`: a rejected global surfaces as a parse error, not an itemised report. For that verdict, [`xpeek check`](https://github.com/samehaisaa/xpeek) audits a pickle's opcodes and globals without running it, locally or over HTTP Range.

### I got a `checksum mismatch` error — what do I do?

A `checksum mismatch` means the file's computed SHA256 does not match the hash HuggingFace's API reported. Most of the time this is caused by a truncated download — delete the local file (or run `hf-fm cache delete <repo>` for the whole repo) and retry; the multi-connection download path will re-fetch it cleanly. If the mismatch repeats on a fresh download, that is genuinely unusual — open an issue on [GitHub](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues) with the repo ID, filename, and the error message.

### Why does `inspect` say `Source: remote (N range requests, X fetched)`?

Remote `.safetensors`, `.npz`, `.gguf` and `.pth` inspect (v0.11.1, v0.11.0, v0.11.2 and v0.11.4 respectively) all ride the same `HttpRangeReader` substrate, and the line reports the *measured* cost of that run rather than a fixed count — the on-screen proof that `inspect` read metadata, not weights. The reader enforces hard budgets (256 requests / 32 MiB per inspect), so even a hostile or corrupted file cannot silently turn an inspect into a full download; a library caller that legitimately needs more raises them with `HttpRangeReader::open_with_limits`, which both budget errors name. When the file is already in your local cache, the line reads `Source: cached` instead and there are no HTTP requests at all — distinct from `Source: cached header (age: ...)`, which `--cache-headers` (below) produces for a *remote* file whose already-parsed header was reused.

For `.safetensors`, the header is a little-endian `u64` length prefix followed by the `JSON` header itself, both at the very start of the file — the reader's 4 KiB read-ahead window usually covers both in a single fetch, with a second fetch only when the header is larger than that window (common on many-tensor models). Every remote path on this substrate also bakes in a fixed one-time access probe (2 requests), so a small shard reads e.g. `Source: remote (4 range requests, 8.0 KiB fetched)` (live-measured against `hf-internal-testing/tiny-random-gpt2`). For `.npz`, the requests fetch the `ZIP` central directory and the per-array `NPY` headers — e.g. `Source: remote (6 range requests, 136.0 KiB fetched)` against a 72 MiB GemmaScope archive. For `.gguf`, the requests cover the front-loaded metadata KV table and tensor-info table, both before the tensor-data section. Most of that is the tokenizer's vocabulary, which the reader scans in windows that double while the scan stays sequential (since v0.12.3): e.g. `Source: remote (7 range requests, 1.94 MiB fetched)` against an 84 MiB quantized `bartowski/SmolLM2-135M-Instruct-GGUF` shard, and 18 requests for `gpt-oss-20b`'s 12.4 MiB header, which took 201 before ([measurements](case-studies/remote-gguf-read-ahead.md)). No format on this substrate parses or keeps tensor data; at most the last read-ahead window, under 1 MiB, runs past a header.

### Which models can't be inspected remotely?

Almost none. A remote inspect stops at 256 range requests or 32 MiB fetched per file, and since v0.12.3 it reads a long header in growing windows, so only the 32 MiB counts: a header up to about 31.9 MiB inspects. The largest measured, `gpt-oss-20b`'s GGUF, has 12.4 MiB of header, nearly all of it tokenizer arrays, and takes 18 requests; to fail, a GGUF would need a tokenizer about two and a half times as big, or a single `.safetensors`, `.pth` or `.npz` file would have to list a few hundred thousand tensors. Such a file fails with `range transfer budget exceeded`: download it and run `inspect --cached`, or, from Rust, open it with `HttpRangeReader::open_with_limits` and a larger budget, and pass the reader to `inspect::inspect_gguf_from_reader` (or its `.safetensors` / `.npz` / `.pth` sibling); the [measurements](case-studies/remote-gguf-read-ahead.md) show where the limit sits.

### How do I avoid re-fetching the same remote header on every inspect call?

Pass `--cache-headers`:

```
hf-fm inspect bartowski/gemma-2-2b-it-GGUF gemma-2-2b-it-Q4_K_M.gguf --cache-headers
```

The first call parses the header normally and saves it to a `.hf-fm-header-cache/` sidecar inside the repo's cache directory, keyed on `(repo, revision, filename, etag)`. A second call against the same file within the hour reports `Source: cached header (age: 2m, not rechecked)` and makes no request at all, where the 84 MiB GGUF shard above took 7, so repeat calls work through the Hub's rate limit, and offline. Past the hour, a hit first spends the reader's 2-request probe to check the file's current etag, reports `Source: cached header (age: 2h, 2 requests to check it is current)`, and is trusted for another hour. The price of that window is that a file replaced upstream within it is read from its old header until the hour ends; published quant files rarely change. Once the hour is up, a changed etag is a cache miss, not a stale hit, and saving the fresh entry removes the one it supersedes, so the sidecar does not grow with every upstream change. An entry takes tens of KiB (about 29 KiB for that shard). `du` counts it like everything else in the repo's directory, so a repo you have only inspected this way shows up there at its sidecar's size, and `cache delete` removes it. Off by default: a plain `inspect` never touches local disk without this flag, even against a repo you have never downloaded. Useful for the iterative-narrowing pattern `hf-fm quants` encourages — checking the same handful of candidates more than once while deciding. `quants --fits --cache-headers` caches the headers its offload plans read in the same place.

### Why didn't my pipeline catch a download failure?

If you wrap a hf-fm command in a shell pipe like `hf-fm download-file ... 2>&1 | tail -20`, the pipeline's exit code is the **last** command's, not hf-fm's. So a hf-fm timeout or network error can be hidden behind a successful `tail`, leaving you thinking the download worked when it didn't. This is true of every CLI tool, not just hf-fm — but it bites here because long downloads invite the impulse to wrap them in `| tail` to keep the terminal tidy. hf-fm does print `error: …` lines to stderr on failure, but if you fold stderr into stdout via `2>&1` and then truncate, the failure signal lives in the tail of the output rather than the exit code.

To check hf-fm's real exit code through a pipe:

```
# bash / zsh — PIPESTATUS holds each pipeline stage's exit code
hf-fm download-file ... 2>&1 | tail -20
echo "hf-fm exit: ${PIPESTATUS[0]}"

# PowerShell — capture and inspect $LASTEXITCODE after the producer
hf-fm download-file ... 2>&1 | Select-Object -Last 20
echo "hf-fm exit: $LASTEXITCODE"
```

Or skip the pipe and check `$?` (bash/zsh) / `$LASTEXITCODE` (PowerShell) directly after the bare command — simplest when you do not actually need to truncate the output.
