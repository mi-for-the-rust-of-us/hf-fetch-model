# Rust Ecosystem Comparison

**Date surveyed:** January 2027 (data read on 2027-01-01)
**hf-fetch-model version at survey:** v0.14.4
**Scope:** Rust crates and binaries only. Python tooling (`huggingface-cli`/`hf`, `accelerate`, `hf-mem`) is out of scope for the matrix by design: this comparison exists to help downstream Rust consumers evaluate alternatives in their own ecosystem. A few Python analogs are named in prose as cross-ecosystem context, but they are never scored in the matrix.

> **Revision note (January 2027).** Re-baselined from v0.13.1 to v0.14.4. Every tool's version was re-checked on crates.io or GitHub; for the tools that decide a claim below (`hf-hub`, `xpeek`, `loadmaster`, `sift`, `mistral.rs`, `pirateface-rs`, `hf-mem`) the relevant parts of the source were checked too, without running the tools. Items verified only from a README are marked so.
>
> hf-fm since December:
> - **each model read and downloaded once** (v0.14.3, v0.14.4): `inspect`, `diff` and `quants` count the weights a loader would load, and `--preset safetensors` leaves second copies out and names them, with `--variant` to choose a precision;
> - **`cache move --relink`**, links that name the volume, and `status --strict` (v0.14.0);
> - **post-quantum key exchange offered first** on every connection (v0.14.1), tested on the wire (v0.14.2).
>
> Since December, elsewhere:
> - **`loadmaster`** has a 0.4.0 on its main branch, not yet released, that downloads GGUFs into the HF cache with a SHA-256 check, compares a base model's quants across publishers, and hard-links duplicate GGUFs across stores;
> - **`pirateface-rs`** (new) deduplicates *inside* the HF cache, on Linux and macOS;
> - **`weightlift`** (new) is a library that finds duplicate weights, moves models between folders with verification, and checks integrity, for models it manages itself;
> - **`xpeek`** 0.3 adds MLA-aware KV sizes, a GPU-size hint and quantization-aware value diffs; **`sift`** 0.10 lists the HF cache;
> - `hf-hub`'s `main` gained cache deletion; 1.0.0 is still the published release.
>
> As a result, three of December's claims are narrower: cache deduplication (now: the *Windows* copies), quantized siblings across repos, and remote inspection. Of the gaps in hf-fm that December listed, MLA has closed (v0.14.6) and multi-GPU has not. A section on [transport security](#transport-security-and-the-nsa-advisory) is new.
>
> *December revision (v0.12.2 to v0.13.1), in brief:* `xpeek` and `loadmaster` appeared, ending hf-fm's claims on remote `diff` and on an architecture-aware KV model; the DiskLayout axis was added for `cache dedupe` and `cache move`.
>
> *October revision (from v0.10.6 to v0.12.2), in brief:* `hf-hub` 1.0 absorbed `huggingface_hub_rust`; `safetensors-browser`, `mistral.rs` and `sift` were found to read headers over HTTP Range; `mistral.rs` had cache list/delete and a fit recommender; `apr` had a cross-format `diff` and a KV-aware fit gate.

---

## What hf-fetch-model does (the comparison reference)

`hf-fetch-model` (binary alias `hf-fm`) is a Rust CLI binary AND embeddable library for working with HuggingFace model repos. The 14 capability areas used as comparison axes:

1. **MultiDL** — multi-connection chunked downloads with auto-tuned concurrency. Every chunk request re-resolves to a freshly signed CDN URL, which Xet-backed repos require. Downloads resume across interruptions via `.chunked.part.state` sidecars. Also: per-file/total timeouts (hard wall-clock cap, including in-flight files), glob filters (`--filter`/`--exclude`), filter presets (`safetensors`/`gguf`/`npz`/`pth`/`config-only`), gated-model preflight auth, and `--dry-run`. On Windows, where a symlink is refused, a downloaded LFS file is hard-linked to its blob instead of stored twice (v0.12.6).
   - **What the `safetensors` preset fetches** (v0.14.4): what `diffusers` would download, leaving out another precision beside its plain file, files a pipeline does not use, and second copies (`consolidated*`, `original/`) recognised by name and size. It names every file it leaves out. `--variant fp16` picks a precision; `--filter "*.safetensors"` brings everything back. SDXL base 1.0 is 13.24 GiB instead of 32.82.
2. **DLFile** — single-file downloads with glob expansion (`download-file org/model "pytorch_model-*.bin"`), with `--dry-run`.
3. **Inspect** — header reading for all four tensor formats, cached or remote via `HttpRangeReader` (HTTP Range requests, no weight bytes). Remote support arrived per format: `.npz` (v0.11.0), `.safetensors` (v0.11.1), `.gguf` (v0.11.2), `.pth` (v0.11.4).
   - **Output:** tensor names, shapes, dtypes, metadata.
   - **Views:** `--tree` (numeric sibling collapsing `[0..N]`, tolerating up to 3 outliers per edge), `--dtypes`, and `--group-by <PATTERN>` (a MATCHED / OTHER byte split with a per-MoE-layer expert cost).
   - **Selection:** `--limit`, `--filter`, `--list`, `--pick`, `--json`.
   - **Quantization detection:** for safetensors, cached and remote.
   - **Sharded aggregation** across `model.safetensors.index.json`, which a repo-level read follows (v0.14.3). It also counts only the components a `model_index.json` names, and one precision of each (v0.14.4, `--variant` to choose).
   - **`--cache-headers`** keeps parsed remote headers on disk; entries younger than an hour are used without a request.
   - **Growing read-ahead** (v0.12.3): a large `.gguf` header inspects in under 20 range requests (`gpt-oss-20b`: 201 requests and 74.1 s before, 18 and 6.8 s after).
   - **`peek`** covers the non-tensor files: configs, READMEs, `.gz` sidecars.
4. **Diff** — tensor-layout comparison between two models, remote or cached (only-in-A, only-in-B, dtype/shape diffs, matching). Options: `--dtypes` side-by-side histograms, `--limit`, and `--collapse` pattern tables. **`diff-config`** compares `config.json` architecture fields. `--variant-a` / `--variant-b` compare a repo's plain weights with one of its precision variants (v0.14.4).
5. **Du** — cache disk usage with a numbered list, drill-down by index, `--age`, `--tree` (box-drawing connectors), partial-download markers (`●`) and `--json`. Every figure is bytes on disk: blobs, Windows snapshot copies and sidecars (v0.12.2).
   - **Whole cache** (v0.12.5): dataset and Space repos are listed, addressed as `datasets/org/name` and `spaces/org/name`; root-level repos (`gpt2`) resolve by their bare name.
   - **`du <repo>`** splits the gap between listed and on-disk bytes into duplicated copies, orphan blobs, partial downloads and bookkeeping.
   - **Links** (v0.12.5, v0.13.1, v0.14.0): a relocated repo shows its target, and the footer splits the cache by volume (`By volume: C: … · D: …`). A link whose target cannot be reached is listed as `TARGET MISSING` instead of vanishing; `du --strict` exits non-zero on one. A link that names its volume says whether the disk is unplugged or the directory gone (v0.14.0).
6. **CacheMgmt** — `cache delete` (several repos, `--dry-run`; on a relocated repo it removes the link, or the bytes too with `--with-target`), `cache clean-partial`, `cache gc --older-than/--max-size --except --dry-run` (skips relocated repos, shows the duplicated bytes beside its proposal), `cache verify` (re-checks SHA256 against HF LFS metadata, with streaming progress), `cache path` (prints the snapshot path for shell substitution).
7. **Search** — Hub search with multi-term filtering, `--library`, `--pipeline`, `--tag`, and `--exact` for a full-id match with model card display.
8. **Info** — model card + README display.
9. **Status** — per-repo file-level cache state (Complete / Partial / Missing / Excluded), with per-file partial attribution, `--json`, a `du` index as argument, and `TARGET MISSING` for a dangling link (`--strict` exits non-zero on one, v0.14.0). A preset download is judged by what the preset selected (v0.14.4).
10. **ListFiles** — remote file listing with sizes + SHA256, optional `--show-cached` cross-reference, `--json`, and `--preset safetensors` to preview that selection.
11. **Discover** — `model_type` grouping over the local cache and Hub discovery of new families. **`quants`** aggregates a base model's quantized sibling repos: it finds them by name and confirms them by GGUF metadata backlinks.
12. **Lib** — embeddable Rust library API, consumed by `candle-mi`. Built on `hf-hub` 1.0, `anamnesis` 0.7.13 (tensor-format parsers) and `hypomnesis` 0.2.16 (GPU memory, used by the CLI). `download_plan_detailed` returns the plan with each file left out and why (v0.14.4). The inspect entry points have `_with_config` twins that honour a `FetchConfig`'s token, revision and output directory (v0.12.3), and every cache command has its library half (`cache::plan_dedupe` / `apply_dedupe`, `cache::plan_move` / `cache::plan_relink` / `apply_move`, `cache::relocated_target_missing`, `cache::relocated_volume_connected`, …).
13. **VRAMFit** — "does this model fit on my GPU?" from metadata only (no weight download). See the dedicated section below.
    - **`inspect --check-gpu`:** v0.10.1. KV-cache budgeting at `--context N` and hybrid Mamba/attention accounting came in v0.10.4, and a `Spilling:` capability line in v0.12.0.
    - **`quants --fits <SIZE> [--reserve <SIZE>]`:** v0.12.1. An offload-aware plan across quantized siblings, which reads real `.gguf` headers for over-budget candidates.
14. **DiskLayout** — managing where the cache's bytes physically sit.
    - **Duplicates:** `du` names the second copy of a file stored beside its blob on Windows, which `hf-hub` 1.0 leaves for every file it downloads, and `huggingface_hub` for a blob another revision already holds (a `DUP` column, `--sort dup`, and `--verify-duplicates`, which hashes each copy against its blob).
    - **`cache dedupe`** (v0.12.6) replaces each copy with a hard link to its blob after a byte-for-byte comparison (`--verify` also checks the SHA-256), skipping repos with a download in progress and files another process holds.
    - **`cache move <REPO|N> <DIR>`** (v0.13.0) moves a repo to another disk and leaves a junction (Windows, no privilege needed) or a symlink in the cache. Every file is SHA-256-verified on both sides, hard links stay hard links, an interrupted move resumes, and `--back` brings the repo home.
    - **After a disk swap** (v0.13.1), every command names a link that does not resolve instead of calling the repo uncached. The docs cover moving the disk itself: an outside copy flattens hard links (rerun `cache dedupe`).
    - **`cache move --relink`** (v0.14.0) points a repo's link, live or dangling, at a copy already made by other means (robocopy, a new disk), after hashing it offline against its files' SHA-256 names and, while the old target is readable, comparing the two trees, so a stale disk back on its old letter is refused. It copies and deletes nothing. On Windows, new junctions name the volume (`\\?\Volume{GUID}\…`, from `mountvol`), so they follow the disk under any drive letter instead of storing one.

The bin is `hf-fm` (alias `hf-fetch-model`); installed via `cargo install hf-fetch-model --features cli`. GPU detection is delegated to `hypomnesis` (NVML / DXGI / `nvidia-smi`, plus Metal on macOS).

---

## Per-tool detail

### A. Direct competitors (Rust HuggingFace clients/CLIs)

**hf-hub** — [github.com/huggingface/hf-hub](https://github.com/huggingface/hf-hub) | [crates.io/crates/hf-hub](https://crates.io/crates/hf-hub)

**v1.0.0 (2026-07-10)**, still the published release, ~356 stars, official HuggingFace-maintained, **~619 reverse deps** (crates.io API).

- **Lineage.** 1.0 is a complete rewrite ported from `huggingface_hub_rust` ([PR #150](https://github.com/huggingface/hf-hub/pull/150)), so HF has one official Rust lineage, not two. 1.0.0 was published from the commit tagged `v1.0.0-rc.2`; there is no `v1.0.0` tag and no GitHub Release for it.
- **Covers:**
  - repo metadata and CRUD;
  - file download, including `snapshot_download` with allow/ignore globs and file-level concurrency, and ranged streams;
  - `list_tree` with LFS sha256 and sizes;
  - **Hub search** (`list_models` with `search` / `author` / `filter` / `sort`);
  - `scan_cache()` (per-repo size and revisions);
  - Xet transfers, Buckets, sync + async APIs.
- **The `hfrs` CLI** exposes most of this but is not on crates.io (`cargo install --git`). Its `cache` command has one subcommand, `list`.
- **Does NOT cover:** tensor-header inspection, diff, cache delete / gc / verify / tree view, deduplication or relocation.
- **On Windows, 1.0.0 writes every snapshot file as a copy of its blob** (`std::fs::copy`, without trying a symlink). `main` now tries a symlink first and, failing that, moves a new blob into place instead of copying it, but still copies an existing one. This is the duplication hf-fm's `du` names and `cache dedupe` reclaims.
- **Unreleased on `main`** (versioned 1.1.0 there, as of 2026-12-22):
  - **new since December:** cache deletion by revision or file, matching Python's, with a plan that reports the bytes it would free, and partial downloads listed by the scan ([#266](https://github.com/huggingface/hf-hub/pull/266); library only, `hfrs cache` still has just `list`), and support for SHA-256 git repos ([#267](https://github.com/huggingface/hf-hub/pull/267));
  - from before: resuming a download cut off mid-body ([#227](https://github.com/huggingface/hf-hub/pull/227), [#260](https://github.com/huggingface/hf-hub/pull/260)), waiting on `Retry-After` ([#228](https://github.com/huggingface/hf-hub/pull/228)), typed scan warnings for snapshot pointers that do not resolve ([#231](https://github.com/huggingface/hf-hub/pull/231)), rejecting repo paths that escape the cache ([#252](https://github.com/huggingface/hf-hub/pull/252)), and no environment-variable reads in the library ([#193](https://github.com/huggingface/hf-hub/pull/193)).

  `hf-hub = "1.0"` will accept that release.

**huggingface-hub** (a.k.a. `huggingface_hub_rust`) — [github.com/huggingface/huggingface_hub_rust](https://github.com/huggingface/huggingface_hub_rust)
Superseded in practice: its code became `hf-hub` 1.0. It is not on crates.io. Dropped from the matrix.

**rust-hf-downloader** — [crates.io/crates/rust-hf-downloader](https://crates.io/crates/rust-hf-downloader)

**v2.19.0 (2026-10-30)**, 42 stars, no release or commit since. Binary-only (not a library).

- **Downloads:** up to 8 parallel chunks per file, one file at a time, with SHA256 verification, gated-model auth and multi-part GGUF grouping. Interrupted downloads now resume instead of restarting (2.15.0). `hf-cache sync --for vllm` fetches only what vLLM reads, `original/` left out.
- **Interfaces:** a TUI, plus one-shot `download` and `search` subcommands with NDJSON `--json` and stable exit codes.
- **Cache:** `hf-cache sync` writes the real `~/.cache/huggingface/hub` layout (SHA256-gated, atomic); `hf-cache path` locates it.
- FLARE-engine repos (payloads on hardware-named branches) with `download --for flare --gpus` (2.19.0).
- **Lacks:** tensor inspection, diff, cache gc / verify / du, library API.

**modelhub** — [github.com/di-osc/modelhub](https://github.com/di-osc/modelhub)

**v0.2.4 (2026-12-29)**, 1 star. Library + CLI for **both HuggingFace and ModelScope**, the closest match to hf-fm's library-plus-CLI shape among downloaders. One download is kept and linked into each hub's native cache.

- `download`: a whole repo with `-j`, or one file; resumable since 0.2.3.
- `snapshot` (new in 0.2.4): selected files by `--include` / `--exclude`, pinned to one commit, with an `--offline` check.
- `list`: across its own, the HF and the ModelScope caches.
- `check`: completeness by existence and size, not SHA.
- `clear`, and incremental `upload` (not to Xet-backed HF repos).
- No tensor inspection or Hub search.

**hf-fetch** — [github.com/avencera/hf-fetch](https://github.com/avencera/hf-fetch) | [crates.io/crates/hf-fetch](https://crates.io/crates/hf-fetch)

**v0.1.2 (2026-10-31)**, library only, ~9k downloads, unchanged since. A small *blocking* downloader on `ureq`, written because `hf-hub` 1.0 brings tokio, reqwest and hf-xet "to fetch a few model files".

- Resolves endpoint, token and cache exactly as Python's `huggingface_hub` does, takes its `.locks/` file lock, and resumes `.incomplete` blobs with a Range request.
- One file at a time, no progress, no retries, no Xet client; Windows snapshots are copies.
- Unrelated to hf-fetch-model despite the name: a reader searching crates.io for "hf-fetch" finds both.

**mirror-fetch** — [github.com/mizorewww/mirror-fetch](https://github.com/mizorewww/mirror-fetch) | [crates.io/crates/mirror-fetch](https://crates.io/crates/mirror-fetch) *(README only)*

**v0.1.0 (2026-11-08)**, library + optional CLI. Resumable, verified downloads tried across an ordered list of mirrors (huggingface.co, hf-mirror.com, ModelScope, your own endpoint).

- `mirror-fetch hf <repo> <files…>` checks each file against the Hub's SHA-256 (LFS) or git blob hash, pinned to the commit the revision names.
- Optional aria2 for several connections per server; a lock beside each `.part` file.
- Writes to plain directories, not the HF cache layout.

**xhf** — [github.com/3axap4eHko/xhf](https://github.com/3axap4eHko/xhf)
**v0.0.4 (2026-12-16)**, 1 star. Binary-only: `search` with `--json`, `repo tree` / `repo cat`, and `download` with glob include / `!` exclude, resumable byte-range chunks within one file, and now `--dry-run` and a resumable batch.

**pirateface-rs** — [github.com/whit3rabbit/pirateface-rs](https://github.com/whit3rabbit/pirateface-rs) | [crates.io/crates/pirateface-rs](https://crates.io/crates/pirateface-rs) — **NEW**

**v0.5.0 (2026-12-22)**, 0 stars. An unofficial Rust port of the Pirate Face CLI: library + `pf`. It downloads Hub models over BitTorrent with HuggingFace as the fallback, checks every file against the Hub's SHA-256 or git hash, and writes the standard HF cache.

- **`pf dedupe`** (Linux and macOS only) hard-links a repo blob onto the same content in `huggingface_hub`'s shared store, a dry run unless `--apply`. It is the only other tool found that deduplicates *inside* the HF cache. It and `cache dedupe` cover different duplicates: hf-fm reclaims the Windows snapshot copies and skips the shared store.
- No tensor inspection, fit or relocation.

**weightlift** — [crates.io/crates/weightlift](https://crates.io/crates/weightlift) — **NEW** *(README only)*

**v0.2.1 (2026-12-21)**, library only, built on `hf-hub` 1.0, for applications that offer a model picker.

- Hub search with filters for quantization, size and hardware fit; remote GGUF metadata over HTTP Range; RAM and VRAM estimates per variant (heuristic).
- A persistent download queue, side-by-side versions with rollback, and SHA-256 or git-hash verification before a file is installed.
- **Storage functions close to hf-fm's:** duplicate weights found by hash, a hard link between two copies, `move_model` with verification, integrity re-checks. Linking and moving apply to the folders it manages, not to the HF cache.

**hf-hub-multi** — [github.com/yexiyue/hf-hub-multi](https://github.com/yexiyue/hf-hub-multi) — **NEW** *(README only)*
**v0.1.1 (2026-12-31)**, library. A fork of `hf-hub` 1.x that can take one pinned file from several sources (ModelScope, GitCode, Modelers, plain HTTP), resume on another when one fails, and check the SHA-256 before the file becomes visible in the HF cache.

**Smaller HF clients**, mostly embedded in larger projects: `skippy-hf-hub` 0.80 (Mesh-LLM's Skippy), `flm-get` 0.2 (ferrisLM), `scratchy-hf-hub-downloader` 0.1, `hoard-hf` 0.1; new since December: `tensa-hub` 0.21, `fuel-hub` 0.101 (a thin wrapper over `hf-hub`), `bare-registry` 0.1 (`hf://` and OCI), and the [AI-Downloader](https://github.com/SoloSaftis/AI-Downloader) desktop app with a CLI and an MCP server.

**model-hub** (v0.1.1, 2026-04-15), **rustyface** (v0.1.3, 2025-07-30), **facecrab** / **ogenius** (v0.1.6, 2026-02-08), **hugging-face-client** (v0.6.0, 2025-05-14) and **hf-hub-enfer** (v0.3.2, 2024-12-06): unchanged; see the matrix.

### B. Tensor format inspectors in Rust

**xpeek** — [github.com/samehaisaa/xpeek](https://github.com/samehaisaa/xpeek) | [crates.io/crates/xpeek](https://crates.io/crates/xpeek)

**v0.3.1 (2026-12-17)**, 0 stars, also on PyPI (`uvx xpeek`) and Homebrew. Binary-first: the crate has public modules, but only the CLI is documented. **The closest peer to hf-fm's `inspect` and `diff`, and ahead of them on values.**

- **Remote over HTTP Range** (`hf://`, `https://`, and since 0.3 `s3://` and `gs://`): safetensors (single and sharded), GGUF, PyTorch (ZIP/ZIP64 and legacy `.bin`), ONNX, `.npy` and Parquet. `.npz` and Arrow are local only.
- **Output:** a grouped tensor table (`model.layers.[0..79]…` with counts), dtype totals, the bytes the remote read cost, `--json`, and an `--agent` mode sized for tool output.
- **Memory (0.3):** KV-cache sizes for GQA, sliding-window, hybrid and **MLA** models, the MoE CPU-offload split, and the GPU size the model would need (`1x24GB`). It detects no GPU, so it gives a size, not a verdict on yours.
- **`xpeek diff`** compares two models, remote or local, across formats and on values: since 0.3 it aligns a safetensors model with its quantized GGUF and reports cosine similarity and signal-to-noise per tensor. `git-init` makes `git diff` print tensor deltas.
- **`xpeek check`** runs a non-executing pickle VM with an opcode audit and exits non-zero on dangerous opcodes or non-allowlisted globals. This is the offline load-safety verdict hf-fm's roadmap lists as a candidate.
- Also `slice` and `stats` (tensor values, LoRA effective rank) and an MCP server.
- **Lacks:** downloads, any cache awareness, Hub search, quantization-sibling or offload planning.

**tenskit** — [github.com/goldnode/tenskit](https://github.com/goldnode/tenskit) | [crates.io/crates/tenskit](https://crates.io/crates/tenskit) — **NEW** *(README only)*

**v0.5.0 (2026-12-30)**, 0 stars, binary-only. Small read-only commands for GGUF, safetensors and HF model directories: `info`, `ls --fold`, `check` (with `--hash`, offline, against what was downloaded), `diff` (with `--values`, and between a model and its GGUF conversion), `hash`, `stats`, `recipe`. It finds models in the HF cache by name, and reads headers remotely from `hf://`, one file at a time and without signing in.

**safetensors-browser** — [github.com/danieldk/safetensors-browser](https://github.com/danieldk/safetensors-browser) | [crates.io/crates/safetensors-browser](https://crates.io/crates/safetensors-browser)

**v0.2.0 (2026-02-19)**, by Daniël de Kok (a HuggingFace engineer), binary-only, unchanged. A **remote Hub inspector** whose only input is a repo ID plus `--revision`: it reads each shard's header with two HTTP Range requests, caches the header stubs, and shows them in a ratatui TUI with fuzzy search, AWQ/GPTQ-aware. Safetensors only.

**safetensors_explorer** — [github.com/EricLBuehler/safetensors_explorer](https://github.com/EricLBuehler/safetensors_explorer)
Crate **v0.2.0 (2025-07-28)**, ~68 stars, by Eric Buehler (also `mistral.rs`). Interactive TUI over local `.safetensors` and `.gguf` files: hierarchical tree, fuzzy search, sharded-index detection. Local files only, binary-only.

**gguf-rs-lib / `gguf-cli`** (ThreatFlux) — [github.com/ThreatFlux/gguf](https://github.com/ThreatFlux/gguf)
**v0.3.13 (2026-12-29)**, ~6 stars. Library + `gguf-cli` (GitHub release binaries): `info`, `tensors --filter`, `metadata`, `validate`, and `compare` of two GGUF files. Local files only.

**gguf-rs** (Zack Shen) — [github.com/zackshen/gguf](https://github.com/zackshen/gguf)
**v0.1.8 (2026-06-15)**, unchanged. A GGUF parsing library that also ships a `gguf` CLI. Local files only.

**inspector-gguf** (v0.4.0, 2026-12-31; GUI + CLI + library, exports to CSV, YAML, HTML and PDF), **llm_hunter** (v0.3.5, forensic-identification library), **safetensors-cli** (v0.1.0, minimal): local files only.

**safetensors** (canonical Rust crate) — [github.com/safetensors/safetensors](https://github.com/safetensors/safetensors)
crates.io **v0.8.0 (2026-06-09)**, ~4.1k stars; `v0.9.0-rc.1` (2026-09-23) on GitHub only. Library only.

**candle's `tensor-tools`** — see candle below: a local `ls` / `print` across six formats.

**Newer inspection libraries** (no CLI or a minimal one, local files): `tensformats` 0.4 (GGUF, safetensors, HF directories, checked against each format's rules), `uast-safetensors` 0.1, `hoard-gguf` 0.1, `bonsai-gguf` 0.1, `proxima-gguf` / `proxima-safetensors` 0.1, `engram-parser` 0.3, the `mlmf-*` 0.12 crates; new since December: `oi-kit-inference-gguf` 0.3, `gguf-mmap` 0.3, `flm-safetensors` 0.2.

**Integrity, provenance and diff of local files**, a cluster that is new since December apart from `assay`:
- [`selvedge`](https://github.com/DreamLab-AI/selvedge) 0.1: SHA-256 manifests per tensor, diffs, declared edits and a reviewed revision ledger for GGUF and safetensors;
- [`weight-diff`](https://github.com/SuperInstance/weight-diff) 0.3: tensor-by-tensor GGUF diff with numeric deltas;
- [`weightsentinel`](https://github.com/Lem4d/weightsentinel) (GitHub only): a static security scanner (pickle opcodes, chat templates, hidden trailing bytes), also over a Hub repo's headers, with an inventory of the HF cache;
- [`assay`](https://github.com/mlab-sh/assay) (GitHub only): an offline integrity scanner with a `compare` mode.

### C. Adjacent: ML inference frameworks with download tooling

**candle** — [github.com/huggingface/candle](https://github.com/huggingface/candle)

candle-core **v0.11.1 (2026-10-31)**, ~21.6k stars. Pulls models via `hf-hub` per example. No centralized download CLI. The workspace's **`tensor-tools`** binary (`ls` / `print` / `quantize` / `dequantize`) reads local safetensors, npz, ggml, gguf, pth and pickle files.

**mistral.rs** — [github.com/EricLBuehler/mistral.rs](https://github.com/EricLBuehler/mistral.rs)

GitHub **v0.9.5 (2026-10-19)**, ~8k stars; the crates.io crates lag at 0.8.1. Beyond `run` / `serve` / `quantize` / `doctor` / `bench`, it covers three of hf-fm's axes:

- **`cache list` / `cache delete -m <id>`** over the HF hub cache, unchanged since v0.7.0 (2026-01): per-model size and last use. No gc, verify, partial-download handling, deduplication or relocation.
- **`uqff inspect | report | verify`**: a TUI explorer and structure checks for UQFF artifacts, reading remote files over HTTP Range. UQFF format only.
- **`tune`:** a fit-and-quant recommender. It sizes each quantization level from `config.json`, reports Fits / Hybrid / TooLarge with the largest context that fits, maps across GPUs, and `--quant auto` applies its pick.
- **On `main`, still unreleased:** a `download` subcommand (fetch what a model needs without loading it, `--quant` and `--hf-cache` included) and fast Xet downloads through `hf-hub` ([#2536](https://github.com/EricLBuehler/mistral.rs/pull/2536)).

**apr-cli** — [docs.rs/crate/apr-cli/latest](https://docs.rs/crate/apr-cli/latest) | part of [paiml/aprender](https://github.com/paiml/aprender)

**v0.83.2 (2026-12-31)**, published in lockstep with `aprender`, ~167 stars; twelve releases in December, mostly GPU kernels and engine performance. An inference orchestration tool centered on its own APR format.

- **`apr serve plan hf://org/model`** emits a READY / WARNINGS / BLOCKED fit verdict from `config.json` alone: a parameter count estimated from config and sized at Q4, plain GQA KV at f16, activations and a fixed overhead, against `nvidia-smi memory.total`.
- **One model store** for `run`, `pull`, `list`, `rm` and `serve run` since late November ([#7492](https://github.com/paiml/aprender/pull/7492)), with a BLAKE3 manifest that `apr pull --verify` re-checks offline. It is apr's own cache, not the HF one.
- **`apr inspect ORG/REPO --no-weights`** reads a repo's `config.json` and shard index through the pull cache ([#7439](https://github.com/paiml/aprender/pull/7439)); tensor headers are read from local files only.
- `apr diff` compares two local model files across APR, GGUF and SafeTensors.

**burn** (v0.22.1; 0.23.0-pre.4, ~16.5k stars) has no CLI for HF model management. The **llm** crate (v1.3.8) is a multi-backend LLM API client. Both out of scope.

### D. Adjacent: GPU-fit / VRAM estimation

**llmfit** — [github.com/AlexsJones/llmfit](https://github.com/AlexsJones/llmfit) | [crates.io/crates/llmfit](https://crates.io/crates/llmfit)

**v1.1.28 (2026-12-27)**, **~42.3k stars**, very active. A TUI + CLI + library (`llmfit-core`) that answers "which models fit my hardware?" with a Perfect / Good / Marginal / Too Tight verdict.

- **Weights:** `params × bits-per-param`, from a built-in catalog refreshed weekly from HF metadata; it never reads file headers.
- **KV cache counts toward the fit**, with a choice of KV quant. Hybrid models count only their full-attention layers, and cluster plans size GLM-5.x KV as MLA (1.1.28).
- **VRAM detection** is the broadest surveyed (NVIDIA, AMD, Intel Arc, Apple, Ascend, Jetson), and it plans **pipeline parallelism across cluster nodes**.
- **Also:** an inference `bench` with community results, tool-call probes, an MCP server, `download` of a GGUF by real file size, memory for an agent loop (`--agent-turns`), and `storage`, which estimates the disk a library of N models needs (a calculation; it does not read your cache).

**loadmaster** — [github.com/bercaakbayir/loadmaster](https://github.com/bercaakbayir/loadmaster) | [crates.io/crates/loadmaster](https://crates.io/crates/loadmaster)

**v0.3.0 (2026-11-06)** is the published release, 1 star, "pre-release"; **0.4.0 is merged on `main` (2026-12-30) but not released.** A CLI (`loadmaster`, alias `lm`) over a workspace of published library crates. **The closest peer to `quants --fits`, and with 0.4.0 the tool that overlaps hf-fm on the most axes.**

In 0.3.0:
- **`plan hf://org/repo[/file.gguf]`** plans from GGUF or safetensors headers (a few MB), never the weights. On a bare GGUF repo it compares every quant, planning one header exactly and scaling the rest by file size.
- **Its budget:** exact per-layer bytes; KV for GQA, sliding window, **MLA** and hybrid models; compute buffers and the vision projector.
- **Placement follows llama.cpp's:** f16 KV, then q8_0, then q4_0, then **`--n-cpu-moe` expert offload** before whole layers; a layer split across several GPUs.
- **Output:** the exact `llama-server` (or vLLM / tabbyAPI) command, with alternatives. `--pretend "rtx 3090"` plans for hardware you lack.
- **`scan`** indexes the HF cache, Ollama and LM Studio, read-only. **`suggest`** searches the Hub for models that run here.
- Validated against llama.cpp on Apple M2 / M5 Pro (29 runs); NVIDIA is listed as not yet validated.
- Also serves several models behind one port and probes tool-call conformance.

On `main` (0.4.0), read in the source:
- **`pull`** lists a repo's GGUF quants with their fit, then downloads one into the HF cache, resumable and checked against the Hub's SHA-256. On Windows it falls back to a hard link, so it leaves no second copy. **`--all-repos`** adds the 12 most downloaded GGUF repos that declare the same base model.
- **`gc`** finds the same GGUF in the HF cache, Ollama, LM Studio and loose folders by SHA-256, and `--link` replaces the extra copies with hard links. It looks at the files each store shows, so it does not pair a Windows snapshot copy with its own blob, and it skips safetensors.
- **`outdated`** reports models that changed upstream, chat template included.
- Its README lists large real downloads as not yet validated.

**sift** — [github.com/maxgfr/sift](https://github.com/maxgfr/sift)

**v0.10.1 (2026-12-24)**, four releases since December, prebuilt binaries and a Homebrew tap, not on crates.io, 1 star.

- **`sift fit <hf-repo>[:QUANT] --ctx N`** reads the real GGUF headers over HTTP Range (safetensors from `data_offsets` plus `config.json`) and prints a per-quant table: size, fit (yes / tight / no), measured bits-per-weight, estimated tok/s, a recommended quant ranked on quality.
- **KV is sized layer by layer**, sliding windows, linear attention and DeepSeek's latent attention (MLA) included.
- **`fits` is computed against host memory.** NVIDIA and AMD VRAM are read and reported, but its README says offload is not modelled, so `fits` "understates what a discrete GPU can actually run".
- **Also:** `sift ls` (local models across LM Studio, Ollama, colibri and, since 0.9.0, the HF cache, with incomplete models marked), `inspect` (remote too), `bench`, and a header cache revalidated by ETag.

**Smaller fit tools** (catalog-, config- or runtime-based):
- `rigspark` (now a wider local-AI application, 28 stars), `ridgepoint` (PyPI, Rust core), `paddock` 0.1 (Apple Silicon), `snug` (GitHub only);
- `hotset` 0.4 (profile-guided MoE expert placement inside llama.cpp, a runtime rather than a pre-download check), `lmdeck` 0.3 (recipe manager that checks whether a recipe fits; Linux and macOS), `ferrotensor-cli` 0.7, `oi-kit-inference-recommendation` 0.6;
- new since December: `kvfit` 0.1 (KV-cache budgets and capacity for vLLM and SGLang servers), `gguf_inspector` 0.1 (header and RAM estimate).

### E. Adjacent: cache management

**hf-store-rs** — [github.com/dinoml/hf-store-rs](https://github.com/dinoml/hf-store-rs) *(README only)*
**v0.1.0 source tag (2026-07-22)**, no crate, no binaries, no commits since August, 0 stars. A library with a thin CLI, `hf-store fetch | inspect | verify | gc plan | gc execute`, on the canonical HF cache layout. HF-cache-aware verify and gc; its implementation depth is unverified.

**hf2lms** — [github.com/valsaven/hf2lms](https://github.com/valsaven/hf2lms) *(README only)*
**v0.1.1 (2026-11-22)** on crates.io, 0.2.0 on GitHub, binary-only TUI. Scans the HF cache for `.gguf` files and **hard-links** them into an LM Studio models directory, so two tools share one copy. Same volume only. It links across tools; it does not deduplicate within the HF cache.

**LoadedLLM** — [github.com/LoadedLLMdev/LoadedLLM](https://github.com/LoadedLLMdev/LoadedLLM) — **NEW** *(README only)*
**v1.0.0 (2026-12-30)**, 1 star, a desktop app built from source. It archives model files with lossless compression and chunk deduplication, and restores them byte for byte. Its own library and archive, not the HF cache. [`tencas`](https://github.com/NullDev81/tencas) 0.6 does something similar for safetensors checkpoints from a CLI, storing unchanged tensors once.

**General-purpose cleaners that recognize the HF cache:**
- `ccmd` ([cache-commander](https://github.com/juliensimon/cache-commander), v0.4.5, ~75 stars): TUI + MCP scanner that decodes `models--org--name` into repo names and deletes.
- `Jharu` ([riponcm/Jharu](https://github.com/riponcm/Jharu), v1.0.0, ~98 stars, a Tauri desktop app, not a crate): lists models across HF, Ollama, PyTorch and LM Studio, and finds identical files across tools by BLAKE3, moving the extra copies to the Trash. It does not hard-link them, and is not HF-layout-aware.
- `diskard` (0.3.0 crate; its activity is now a macOS app in beta).

**llmserve** — [github.com/AlexsJones/llmserve](https://github.com/AlexsJones/llmserve)
**v0.0.11 (2026-12-15)**, ~448 stars. TUI for orchestrating inference servers; discovers models in several caches, but in the HF hub cache only repos with `mlx` in their name.

**Also seen** (0 stars, small): `hf-cache-reader` 0.1 (read-only scanner), `modelwarden` 0.5 (inventory against its own manifests), `gguf-janitor` (Windows; dedupes GGUFs across tools with NTFS hard links), `tenstag` 0.12 (library that finds models wherever programs keep them and tags them by content).

Plus the HF-cache listings in `hf-hub` (`scan_cache`, `hfrs cache list`), `mistral.rs` (`cache list`), `modelhub` (`list`), `loadmaster` (`scan`), `sift` (`ls`), `weightlift` (inventory) and `rust-hf-downloader` (`hf-cache`).

**Found in no other Rust tool:** relocating an HF-cache repo to another disk behind a link, reclaiming the Windows copies of a snapshot file beside its own blob, or reporting a *repo* whose link leads nowhere. (Single snapshot files that do not resolve are reported by `loadmaster scan` and by `hf-hub`'s `main`.)

### Cross-ecosystem context (Python — not scored in the matrix)

- **`hf cache`** — `huggingface_hub`'s cache CLI at **2.9.0** (2026-12-30) still has four subcommands:
  - `ls` (filters, sort, JSON; unreferenced shared blobs shown as a hint);
  - `rm` (repos, revisions, or single files via `hf://` URIs);
  - `prune` (detached revisions, `.incomplete` leftovers, unreferenced shared blobs);
  - `verify` (checksums against the Hub).
  Since December: interrupted non-Xet downloads resume, cached files are used when the connection drops, and `verify` ignores OS helper files. **No relocation, no per-volume view, and no command that deduplicates an existing cache.** Without symlinks (Windows without Developer Mode) it moves a newly downloaded blob into `snapshots/`, so the file is stored once but downloaded again for the next revision that holds it, and it copies a blob that is already present.
- **Shared blob store** — since `huggingface_hub` 1.32.0 (2026-09-17), Xet files are stored once at `<cache>/blobs/<2-hex>/<xet_hash>`, and each repo's `blobs/<etag>` becomes a symlink into that store. hf-fm's `cache move` refuses such a repo, and `cache dedupe` skips such blobs.
- **Xet V2 repos** — `huggingface_hub` 2.9.0 supports a new kind of Hub repo whose large files carry a Xet hash and **no LFS SHA-256**. It affects every tool here that verifies against that SHA-256, hf-fm included: since v0.14.5 `cache verify` says that it could not check such a file, where v0.14.4 would skip it as having no LFS hash. None of 80 trending and recent public models sampled on 2027-01-01 used the format. hf-fm has not been tested against one; checking by Xet hash [waits for a public repo](roadmaps/cache-management-roadmap.md).
- **`hf-mem`** — [github.com/alvarobartt/hf-mem](https://github.com/alvarobartt/hf-mem) **1.1.5** (2026-12-28), ~961 stars. It checks GPU fit, GPU counts and the longest context that fits, with MoE and CPU-offloaded weight breakdowns, sliding windows, tensor-parallel replication and the HF cache. It reads safetensors, GGUF and ONNX headers over HTTP Range, and follows `model_index.json` and the root index so that a model is counted once, as hf-fm does since v0.14.4. It is the most thorough Python counterpart to `--check-gpu`.
- **`diffusers`** — 0.44.0 (2026-12-29). Its own choice of files is the reference for hf-fm's `safetensors` preset: on 146 selections (89 pipelines, 57 with a variant) the two agreed on every one.
- **`accelerate estimate-memory`** — loads the model on a meta device and reports per-dtype memory. The reference point any VRAM-fit tool is measured against.

### Notable observations

- `hf-hub` has **~619 reverse deps**, dominated by libraries. Its weight is also why `hf-fetch` exists: a blocking, small-dependency client for those who only need a file.
- **Fit planners are becoming model managers.** `loadmaster` went from "will it run?" to downloading, deduplicating and tracking updates in one month; `weightlift` starts from that idea as a library. December could say that no such tool downloads into or manages the HF cache. With `loadmaster` 0.4.0 that will no longer hold.
- **The inference engines keep growing hf-fm's axes inside their own CLIs:** `mistral.rs` adds `download`; `apr` unifies its store and inspects config by repo id. Each serves its own engine's workflow, not the HF repo as such.
- `llmfit` (42.3k stars) remains by far the most-used Rust tool in this space. Its fit is catalog-based, and three header-reading tools (`sift`, `loadmaster`, hf-fm) position themselves against that.
- **Most newcomers are weeks old, with 0 or 1 star.** They show where interest is going, not yet what people rely on.

### Which files count as the model?

Many repos hold the same weights twice: `fp16` beside full precision, `consolidated.safetensors` beside the shards, `original/`. A tool that adds up every `.safetensors` file reports, or downloads, two or three times the model.

- **Reading sizes:** following the root index is common (`loadmaster`, `mistral.rs`, `xpeek`, Python's `hf-mem`). Of those, only `hf-mem` also sizes a `diffusers` pipeline component by component; `loadmaster` declines pipelines and says so. hf-fm did none of this before v0.14.3.
- **Downloading:** `mistral.rs` fetches the shards the index names, and `rust-hf-downloader` skips `original/` with `--for vllm`. No general downloader surveyed, in Rust or `hf download`, was found to leave second copies out by default or to say which files it left. hf-fm's `--preset safetensors` does both; without the preset, hf-fm too downloads everything.

### Transport security and the NSA advisory

In December 2026 the NSA published [Immediate Actions to Push Toward Post-Quantum](https://media.defense.gov/2026/Dec/01/2004039413/-1/-1/0/CSA_Immediate_Actions_Push_Toward_PQC.PDF). It is written for organizations that run systems, and most of its actions concern servers and certificates. Two reach a download client: use TLS 1.3 with post-quantum settings where available (hybrids per RFC 10024), and update software to versions that enable them.

What a Rust client can offer depends on its TLS library. `rustls` has the hybrid key exchange `X25519MLKEM768` with its `aws-lc-rs` provider and not with `ring`. Read from each default branch's lockfile on 2027-01-01:

| TLS stack | Post-quantum key exchange | Tools |
|---|---|---|
| `rustls` 0.23.49 or later with `aws-lc-rs` | offered first | hf-fm (required, and tested on the wire), `pirateface-rs` (by its lockfile) |
| `rustls` before 0.23.49 with `aws-lc-rs` | available; its place in the order depends on how `rustls` is built | `hf-hub`, `hf-hub-multi`, `loadmaster`, `xhf` |
| `rustls` with `ring` | none | `rust-hf-downloader`, `modelhub`, `hf-fetch`, `mirror-fetch`, `xpeek`, `llmfit`, `tenskit` |
| both providers in the graph | not determined | `mistral.rs`, `apr`, `tensa-hub` |
| the system's `curl` | depends on the machine | `sift` |

How to read it:
- **Only hf-fm was measured.** The other rows are inferred from lockfiles. Installing without `--locked`, or using one as a library, can resolve a newer `rustls` and move a tool from the second row to the first.
- **`ring` is often a deliberate choice:** `aws-lc-rs` compiles C code. `tenskit`'s source says so, and that the choice is to be looked at again.
- **The risk is modest for public models.** The hybrid protects against traffic recorded today and decrypted later, which matters for access tokens and private repos, much less for weights anyone can download.
- **No client can comply alone.** CNSA 2.0, the suite the advisory refers to for US national security systems, asks for ML-KEM-1024, ML-DSA-87 certificates and AES-256. The Hub's servers use RSA certificates, so no connection to it qualifies, hf-fm's included ([details](FAQ.md#are-hf-fms-connections-post-quantum)).

Integrity is a separate matter: the SHA-256 checks described above do not depend on TLS.

---

## Comparison matrix

Cells: ✓ = present · ◐ = partial · — = absent.

Capability headers (the 14 hf-fm areas above):

| # | Header | Capability |
|---|---|---|
| 1 | MultiDL | multi-connection chunked download with resume + filters/presets |
| 2 | DLFile | single-file download with glob expansion |
| 3 | Inspect | tensor-header inspection (tree, dtypes, sharded aggregation, JSON; remote and cached) |
| 4 | Diff | tensor-layout diff between two models |
| 5 | Du | cache disk-usage drill-down + tree |
| 6 | CacheMgmt | cache delete / clean-partial / gc / verify (SHA256) / path |
| 7 | Search | Hub search with library/pipeline/tag filters |
| 8 | Info | model card / README display |
| 9 | Status | per-repo file-level cache state |
| 10 | ListFiles | remote file listing with sizes + SHA256 |
| 11 | Discover | `model_type` grouping / Hub family discovery / quant siblings |
| 12 | Lib | embeddable Rust library API |
| 13 | VRAMFit | "does this model fit my GPU?" verdict from metadata only (no weight download) |
| 14 | DiskLayout | duplicate copies named and reclaimed, repos relocated across volumes, links that do not resolve reported |

| Tool | MultiDL | DLFile | Inspect | Diff | Du | CacheMgmt | Search | Info | Status | ListFiles | Discover | Lib | VRAMFit | DiskLayout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **hf-fetch-model v0.14.4** *(reference)* | ✓ +each model once, `--variant` | ✓ | ✓ 4 fmts remote+cached, tree, dtypes, group-by, quant, sharded, JSON, header cache | ✓ +dtypes, collapse, config, variants | ✓ tree, bytes on disk, DUP, datasets/Spaces, per volume, `--strict` | ✓ delete/clean-partial/gc/verify/path | ✓ | ✓ | ✓ | ✓ | ✓ +quant siblings | ✓ | ✓ +KV/ctx, quant fit plan | ✓ dedupe, move/`--back`/`--relink`, dangling links, links by volume |
| hf-hub 1.0.0 | ◐ file-level concurrency | ✓ globs | — | — | ◐ `scan_cache` | — | ✓ `list_models` | ◐ metadata | — | ✓ `list_tree` + LFS sha | — | ✓ | — | — copies on Windows |
| modelhub 0.2.4 | ◐ resumable | ✓ globs | — | — | ◐ list | ◐ check by size, clear | — | — | ◐ | — | — | ✓ (HF+ModelScope) | — | — |
| rust-hf-downloader 2.19.0 | ✓ 8 chunks/file, resume | ✓ | — | — | — | ◐ writes/locates HF cache | ✓ TUI + CLI | — | — | ◐ | — | — bin only | — | — |
| hf-fetch 0.1.2 | — one file, resume | ◐ by name | — | — | — | — | — | — | — | — | — | ✓ blocking | — | — |
| mirror-fetch 0.1.0 | ◐ via aria2, mirrors | ✓ verified | — | — | — | — | — | — | — | — | — | ✓ | — | — |
| xhf 0.0.4 | ✓ resumable chunks | ✓ | — | — | — | — | ◐ | — | — | ◐ tree | — | — bin only | — | — |
| pirateface-rs 0.5.0 *(new)* | ◐ BitTorrent, HF fallback | ✓ by name | — | — | — | ◐ dedupe | — | — | — | — | — | ✓ | — | ◐ dedupes blobs against the shared store, Unix |
| weightlift 0.2.1 *(new, README only)* | ◐ queue, resumable | ✓ by name | ◐ GGUF metadata, remote | — | ◐ usage | ◐ own folders: verify, delete, clean | ✓ filters, fit | ✓ README | ◐ | ◐ | — | ✓ lib only | ◐ heuristic | ◐ own folders: duplicates, link, move |
| hf-hub-multi 0.1.1 *(new, README only)* | ◐ 4 ranges, several sources | ✓ verified | — | — | — | — | — | — | — | — | — | ✓ | — | — |
| model-hub 0.1.1 | ✓ concurrent+resume | ◐ no glob | — | — | — | — | — | — | — | — | — | ✓ (HF+ModelScope) | — | — |
| rustyface 0.1.3 | ◐ concurrent, no chunks | — repo-only | — | — | — | — | — | — | — | — | — | — bin only | — | — |
| facecrab 0.1.6 | — single-conn | ✓ resolve-by-id | — | — | — | ◐ registry.toml | — | — | — | — | — | ✓ | — | — |
| ogenius 0.1.6 | — | ✓ via facecrab | — | — | — | — | — | — | — | — | — | ◐ via facecrab | — | — |
| hugging-face-client 0.6.0 | ◐ basic | ◐ basic | — | — | — | — | — | — | — | ◐ | — | ✓ | — | — |
| hf-hub-enfer 0.3.2 *(abandoned)* | ◐ | ◐ | — | — | — | — | — | — | — | ◐ | — | ✓ | — | — |
| xpeek 0.3.1 | — | — | ✓ remote safetensors/GGUF/PyTorch/ONNX/.npy, grouped, JSON; `.npz` local | ✓ remote, cross-format, values, quantized | — | — | — | — | — | — | — | ◐ CLI documented | ◐ weights + KV incl. MLA, GPU size needed, no detection | — |
| tenskit 0.5.0 *(new, README only)* | — | — | ◐ GGUF/safetensors, local; remote one file | ✓ local with values; remote headers | — | ◐ offline hash check | — | — | — | — | — | — bin only | — | — |
| safetensors-browser 0.2.0 | — | — | ✓ remote via Range, safetensors only, sharded, AWQ/GPTQ | — | — | — | — | — | — | — | — | — bin only | — | — |
| safetensors_explorer 0.2.0 | — | — | ✓ local TUI tree, sharded, fuzzy | — | — | — | — | — | — | — | — | — bin only | — | — |
| gguf-rs-lib 0.3.13 *(ThreatFlux)* | — | — | ◐ GGUF only, local | ◐ `compare`, GGUF, local | — | — | — | — | — | — | — | ✓ | — | — |
| gguf-rs 0.1.8 *(Zack Shen)* | — | — | ◐ GGUF only, local CLI | — | — | — | — | — | — | — | — | ✓ | — | — |
| inspector-gguf 0.4.0 | — | — | ◐ GGUF only, GUI+CLI | — | — | — | — | — | — | — | — | ✓ | — | — |
| llm_hunter 0.3.5 | — | — | ◐ forensic ID (GGUF + entropy) | — | — | — | — | — | — | — | — | ✓ lib only | — | — |
| safetensors-cli 0.1.0 | — | — | ◐ minimal | — | — | — | — | — | — | — | — | — bin only | — | — |
| safetensors 0.8.0 | — | — | — no CLI | — | — | — | — | — | — | — | — | ✓ format only | — | — |
| candle 0.11.1 | — via hf-hub | — via hf-hub | ◐ `tensor-tools`, 6 fmts, local | — | — | — | — | — | — | — | — | ✓ framework | — | — |
| mistral.rs 0.9.5 | ◐ via hf-hub | ◐ `--quant` file pick | ◐ `uqff inspect`, UQFF only, remote | — | ◐ `cache list` | ◐ `cache delete` | — | — | — | — | — | ✓ | ✓ `tune`, config.json-based, multi-GPU | — |
| apr-cli 0.83.2 | ◐ `apr pull`, own store | — | ◐ local files; config by repo id | ✓ `apr diff`, 3 fmts, local | — | ◐ own store: list/rm, BLAKE3 verify | — | — | — | — | — | ✓ via aprender | ✓ `serve plan`, config.json + GQA KV | — |
| llmfit 1.1.28 | — | ◐ `download`, GGUF by size | — | — | — | — | ◐ `hf-search` | — | — | — | ◐ model browser | ✓ lib+bin | ✓ multi-vendor, KV/ctx, quant pick, cluster | — |
| loadmaster 0.3.0 | — | — | — | — | ◐ `scan`, read-only | — | ◐ `suggest` | — | — | — | — | ✓ workspace crates | ✓ real headers, KV incl. MLA, `--n-cpu-moe`, multi-GPU, launch command | — |
| loadmaster `main` *(0.4.0, unreleased)* | ◐ GGUF, resumable | ✓ by quant | — | — | ◐ `scan` | ◐ SHA-256 on download only | ◐ `suggest` | — | — | ◐ GGUF quants with fit | ◐ quant siblings (12 repos) | ✓ workspace crates | ✓ as 0.3.0, several models together | ◐ hard-links duplicate GGUFs across stores |
| sift 0.10.1 | — | — | ◐ remote GGUF/safetensors | — | ◐ `ls` | — | — | — | — | — | — | — not published | ◐ real headers, per-quant, KV incl. MLA, but host memory only | — |
| burn 0.22.1 | — | — | — | — | — | — | — | — | — | — | — | ✓ framework | — | — |
| hf-store-rs 0.1.0 *(README only)* | — | ◐ fetch | ◐ | — | — | ◐ verify, gc | — | — | — | — | — | ✓ | — | — |
| hf2lms 0.1.1 | — | — | — | — | — | — | — | — | — | — | — | — bin only | — | ◐ hard-links HF GGUFs into LM Studio |
| llmserve 0.0.11 | — | — | — | — | ◐ discovery | ◐ multi-cache discovery | — | — | ◐ status | — | ◐ across caches | — bin only | — | — |
| diskard 0.3.0 | — | — | — | — | ◐ scan | ◐ delete-only (no verify/gc-by-rev) | — | — | — | — | — | — bin only | — | — |

---

## Gaps unique to hf-fm in the surveyed Rust ecosystem

The list keeps shrinking, which is what a healthy ecosystem looks like. Nothing was added to it since December, and three entries are narrower.

**Still unique:**

- **Relocating an HF-cache repo (`cache move`, `--back`, `--relink`).** hf-fm alone moves a repo to another disk behind a link, with SHA-256 verification and resume, re-points that link at a copy made by other means after checking it, splits the cache by volume, and reports a repo whose target is gone (`TARGET MISSING`, `--strict`) instead of letting it vanish. `weightlift` moves models with verification too, but between folders it manages.
- **Reclaiming the Windows copies inside the cache.** On Windows `hf-hub` 1.0.0 and `hf-fetch` store every snapshot file as a copy beside its blob; Python's `huggingface_hub` without symlinks, and `hf-hub`'s unreleased `main`, copy a blob that is already present. hf-fm alone names those copies (`DUP`), reclaims them (`cache dedupe`), and avoids making them in its own downloads.
- **Re-checking a cached repo against the Hub's SHA-256, with `clean-partial` and an age- or size-based `gc`.** Several tools now verify a file as they download it (`loadmaster` `main`, `pirateface-rs`, `mirror-fetch`, `weightlift`), and `tenskit` re-checks a cached model offline. `hf-store-rs` (README only, no commits since August) documents a verify and a gc of its own. None found combines them as hf-fm does. In Python, `hf cache verify` and `prune` cover much of the same ground.
- **`du` over the whole HF cache with a tree, index drill-down and an attributed gap** (duplicated copies, orphan blobs, partial downloads, bookkeeping). Others list per-repo sizes.

**Narrower than in December:**

- **Deduplicating the HF cache.** December said nothing else did it. `pf dedupe` now does, for a different duplicate (a repo blob that the shared store also holds) and on the systems where hf-fm's Windows case does not arise. Across tools rather than within the cache, `loadmaster` `main`, `hf2lms`, `gguf-janitor` and `Jharu` all remove duplicates.
- **Quantized-sibling aggregation** (`quants`). Released tools still compare quants *within* a repo or a catalog. `loadmaster`'s `pull --all-repos`, once released, gathers the 12 most downloaded GGUF repos that declare the same base model and ranks them on your hardware. hf-fm keeps the wider net (safetensors quants too, repos found by name that declare nothing, GGUF backlinks as confirmation) and real headers for over-budget candidates; `loadmaster`'s use of the Hub's own base-model tag is the more reliable signal where a publisher sets it.
- **Remote inspection of all four tensor formats, in one CLI and one library.** `xpeek` reads more formats than hf-fm remotely (ONNX, `.npy`, Parquet, and tensor values), all but `.npz`. What hf-fm keeps: remote `.npz`, quantization detection, `--group-by` byte splits with per-expert cost, a header cache, correct sizes for `diffusers` pipelines and precision variants, and the same functions as a documented library.

**No longer unique (since December):**

- **`diff` between two Hub repos without downloading them.** `xpeek` does it, across formats and now between a model and its quantized GGUF, with error measures. hf-fm's `diff` still adds dtype histograms, `--collapse` pattern tables and `diff-config`.
- **An architecture-aware KV model with MoE offload.** `loadmaster` models KV for GQA, sliding window, hybrid and **MLA**, and plans `--n-cpu-moe` offload with a ready launch command. `sift` and `xpeek` size MLA as well, and so does hf-fm since v0.14.6, for the model types whose cache it has checked.

Library + CLI parity is not unique either: `modelhub`, `llmfit` (`llmfit-core`), `loadmaster` (its workspace crates), `pirateface-rs` and `hf-hub` (with its unpublished `hfrs`) all pair the two. hf-fm's distinction is that the same inspect, cache and fit functions its CLI uses are public API, `cache::plan_move` and `cache::plan_dedupe` included.

The closest competitor footprint is a set of separate tools whose union covers inspection, diff, fit and, soon, downloads with deduplication across stores, but not relocation or the Windows copies:
- `hf-hub` (lib, search, download);
- `rust-hf-downloader` (download CLI);
- `xpeek` (remote inspect and diff);
- `loadmaster` (fit; with 0.4.0 also GGUF downloads, sibling quants and cross-store links) or `sift` (fit);
- `llmfit` (fit by catalog, at scale);
- `pirateface-rs` (dedupe against the shared store);
- `hf-store-rs` (verify/gc, unreleased).

## VRAMFit — a crowded niche

In June the question was whether hf-fm's `--check-gpu` had peers. In October there were four, and since December five: two read real headers, and one of those two, `loadmaster`, plans MoE offload as hf-fm does. The newcomers since (`weightlift`, `kvfit`) estimate from metadata or for servers.

| | hf-fm `inspect --check-gpu` / `quants --fits` | loadmaster `plan` | sift `fit` | llmfit | mistral.rs `tune` | apr `serve plan` |
|---|---|---|---|---|---|---|
| Status | shipped v0.10.1; KV v0.10.4; `quants --fits` v0.12.1 | pre-release, 0.3.0 (2026-11); 0.4.0 on `main` | shipped, 0.10.1 | shipped, very active | shipped | shipped |
| Weights from | **exact tensor byte lengths in the file headers**, remote or cached, all four formats | **real GGUF / safetensors headers**; other quants of a repo scaled by file size | **real GGUF headers over Range**; safetensors `data_offsets` | params × bits-per-param, from a catalog | `config.json` dimensions per quant level | `config.json` param estimate, always at Q4 |
| KV-cache | ✓ at `--context N`: GQA, sliding window, hybrid Mamba/attention, and **MLA** since v0.14.6 (checked model types; others skipped with a reason) | ✓ GQA, sliding window, **MLA**, hybrid; f16 → q8_0 → q4_0 | ✓ at `--ctx`, layer by layer, **MLA** included | ✓ at a chosen context and KV quant; hybrid-aware | ✓ reports the largest context that fits | ✓ plain GQA, f16 |
| Quantization / offload | exact footprints; `quants --fits` plans across sibling repos with an `--n-cpu-moe` offload plan | per-quant table; `--n-cpu-moe` and layer offload; best fit marked | per-quant table, measured bits-per-weight, ranked on quality | picks best quant Q8_0 → Q2_K | Fits / Hybrid / TooLarge per level; `--quant auto` applies it | label only |
| Memory it fits against | live VRAM via `hypomnesis` (NVML / DXGI / `nvidia-smi` / Metal), one device per run | NVML or Apple unified memory; `--pretend` catalog; split across GPUs; several models at once on `main` | **host memory**; VRAM reported but not used | multi-vendor, sums GPUs, cluster nodes | its runtime's device mapping, multi-GPU | `nvidia-smi memory.total` (nameplate, first GPU) |
| Shape | flags on `inspect` and `quants` | standalone CLI + library crates; emits the launch command | standalone CLI with an ETag-validated header cache | TUI + CLI + library | subcommand of an inference engine | gate inside an inference pipeline |
| Primary question | "should I download this model, and which sibling quant fits?" | "will it fit, and how do I launch it?" | "which quant of this repo, and how fast?" | "which models fit this machine?" | "how should I run this model here?" | "should I serve this model?" |

**Where hf-fm stands:**
- **Header-exact sizing** is shared by three: hf-fm, `loadmaster` and `sift` (and `xpeek` reports weights, KV and a GPU size without checking yours).
- **What only hf-fm has:**
  - header-exact sizing for `.npz` and `.pth` as well as safetensors and GGUF;
  - sizing a `diffusers` pipeline, one precision per component (in Rust; Python's `hf-mem` does too);
  - among released tools, planning across a base model's *sibling repos*.
- **What the others have that hf-fm lacks:**
  - `loadmaster`: a multi-GPU split, speed estimates, the launch command, `--pretend` hardware, and a published validation against llama.cpp;
  - `sift`: throughput estimates, measured bits-per-weight, quality-first ranking;
  - `llmfit`: breadth (multi-vendor, multi-GPU, clusters, a model catalog) and by far the largest user base;
  - `mistral.rs`: the verdict wired straight into the engine that runs the model;
  - Python's `hf-mem` 1.x: GPU counts, tensor-parallel replication and the longest context that fits.
- hf-fm's multi-GPU sweep is planned for v0.15.0, and is now its clearest gap against its peers.

---

## Strategic read

The `hf-hub` reverse-dependency graph (~619 crates, mostly libraries) still shows library composition rather than user-facing tools. Around it, hf-fm's axes are picked up by tools that are integrated in their own right:
- **file-centric inspectors** (`xpeek`, `tenskit`) take remote inspection and diff, and go further into tensor values;
- **fit planners** (`loadmaster`, `sift`, `llmfit`) take the VRAM question, and `loadmaster` is extending into downloads and disk space;
- **inference engines** (`mistral.rs`, `apr`) grow download, cache, inspect and fit commands for their own workflows;
- **downloaders** (`rust-hf-downloader`, `modelhub`, `hf-fetch`, `mirror-fetch`, `hf-hub-multi`, `pirateface-rs`) add resume, other sources and cache compatibility;
- **cleaners and linkers** (`Jharu`, `hf2lms`, `gguf-janitor`, `pf dedupe`) mostly work across caches, and now also inside one.

None is a library-and-CLI superset, and hf-fm is one capable tool among several on inspection, diff and fit.

What hf-fm alone does is mostly about the cache on disk, and less of it than in December: relocation, the Windows copies, links that lead nowhere, and a whole-cache accounting that explains its own gaps. The ecosystem's own clients still leave second copies on Windows, so the need is real; it may also shrink once `hf-hub`'s `main` is released, since that copies less. Where hf-fm is behind is as clear: several GPUs, tensor values, a pickle verdict. What it offers as a whole is an HF repo's lifecycle, from "should I download it, and which files?" to "where do its bytes live?", for four formats, in one CLI and one library. Someone who needs only one of those steps may be better served by a tool named above.

---

## Sources

- [hf-hub GitHub](https://github.com/huggingface/hf-hub) / [crates.io](https://crates.io/crates/hf-hub) (1.0.0) / [reverse deps API](https://crates.io/api/v1/crates/hf-hub/reverse_dependencies) / [PR #150](https://github.com/huggingface/hf-hub/pull/150) / [PR #266](https://github.com/huggingface/hf-hub/pull/266) / [PR #193](https://github.com/huggingface/hf-hub/pull/193) / [1.0.0 storage.rs](https://github.com/huggingface/hf-hub/blob/v1.0.0-rc.2/hf-hub/src/cache/storage.rs)
- [huggingface_hub_rust](https://github.com/huggingface/huggingface_hub_rust)
- [rust-hf-downloader releases](https://github.com/JohannesBertens/rust-hf-downloader/releases) / [crates.io](https://crates.io/crates/rust-hf-downloader)
- [modelhub](https://github.com/di-osc/modelhub) / [hf-fetch](https://github.com/avencera/hf-fetch) / [mirror-fetch](https://github.com/mizorewww/mirror-fetch) / [xhf](https://github.com/3axap4eHko/xhf) / [model-hub](https://github.com/waitsalt/model-hub)
- [pirateface-rs](https://github.com/whit3rabbit/pirateface-rs) ([dedupe source](https://github.com/whit3rabbit/pirateface-rs/blob/master/src/dedupe/mod.rs)) / [weightlift](https://docs.rs/weightlift) / [hf-hub-multi](https://github.com/yexiyue/hf-hub-multi)
- [rustyface](https://github.com/AspadaX/RustyFace) / [facecrab](https://crates.io/crates/facecrab) / [ogenius](https://crates.io/crates/ogenius) / [hugging-face-client](https://crates.io/crates/hugging-face-client) / [hf-hub-enfer](https://crates.io/crates/hf-hub-enfer)
- [xpeek](https://github.com/samehaisaa/xpeek) / [safetensors-browser](https://github.com/danieldk/safetensors-browser) / [safetensors_explorer](https://github.com/EricLBuehler/safetensors_explorer) / [tenskit](https://github.com/goldnode/tenskit)
- [gguf-rs-lib / ThreatFlux](https://github.com/ThreatFlux/gguf) / [gguf-rs (Zack Shen)](https://github.com/zackshen/gguf) / [inspector-gguf](https://github.com/FerrisMind/inspector-gguf)
- [llm_hunter](https://github.com/jpegleg/llm_hunter) / [safetensors-cli](https://github.com/gzsombor/safetensors-cli) / [safetensors](https://github.com/safetensors/safetensors) / [tensformats](https://github.com/tenslib/tensformats)
- [candle](https://github.com/huggingface/candle) ([tensor-tools](https://github.com/huggingface/candle/tree/main/tensor-tools)) / [mistral.rs releases](https://github.com/EricLBuehler/mistral.rs/releases) / [mistral.rs CLI reference](https://github.com/EricLBuehler/mistral.rs/tree/master/docs/src/content/docs/reference/cli)
- [apr-cli on docs.rs](https://docs.rs/crate/apr-cli/latest) / [aprender monorepo](https://github.com/paiml/aprender) ([#7492](https://github.com/paiml/aprender/pull/7492), [#7439](https://github.com/paiml/aprender/pull/7439))
- [burn](https://github.com/tracel-ai/burn) / [llm crate (graniet/llm)](https://github.com/graniet/llm)
- [llmfit](https://github.com/AlexsJones/llmfit) / [loadmaster](https://github.com/bercaakbayir/loadmaster) ([gc](https://github.com/bercaakbayir/loadmaster/blob/main/docs/lifecycle.md), [pull](https://github.com/bercaakbayir/loadmaster/blob/main/docs/pull.md)) / [sift](https://github.com/maxgfr/sift) / [hotset](https://github.com/Hajjar-Software/hotset) / [lmdeck](https://github.com/javierbits/lmdeck)
- [hf-store-rs](https://github.com/dinoml/hf-store-rs) / [hf2lms](https://github.com/valsaven/hf2lms) / [cache-commander (ccmd)](https://github.com/juliensimon/cache-commander) / [Jharu](https://github.com/riponcm/Jharu) / [llmserve](https://github.com/AlexsJones/llmserve) / [diskard](https://github.com/connectwithprakash/diskard) / [gguf-janitor](https://github.com/cp3wangyue/gguf-janitor) / [tenstag](https://github.com/tenstag/tenstag)
- Python context: [huggingface_hub releases](https://github.com/huggingface/huggingface_hub/releases) / [cache CLI at v2.9.0](https://github.com/huggingface/huggingface_hub/blob/v2.9.0/src/huggingface_hub/cli/cache.py) / [RFC #3432](https://github.com/huggingface/huggingface_hub/issues/3432) / [shared blob store](https://github.com/huggingface/huggingface_hub/blob/v2.2.0/src/huggingface_hub/utils/_shared_blobs.py) / [Xet V2 uploads, #5608](https://github.com/huggingface/huggingface_hub/pull/5608) / [diffusers](https://github.com/huggingface/diffusers) / [hf-mem](https://github.com/alvarobartt/hf-mem) / [accelerate estimate-memory](https://huggingface.co/docs/accelerate/main/en/usage_guides/model_size_estimator)
- Post-quantum: [NSA advisory, December 2026](https://media.defense.gov/2026/Dec/01/2004039413/-1/-1/0/CSA_Immediate_Actions_Push_Toward_PQC.PDF) / [RFC 10024](https://www.rfc-editor.org/rfc/rfc10024)
