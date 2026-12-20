# Rust Ecosystem Comparison

**Date surveyed:** December 2026
**hf-fetch-model version at survey:** v0.13.1 (hf-fm's own entries updated for v0.14.0 on 2026-12-07 and for v0.14.2 on 2026-12-20; the other tools are as surveyed)
**Scope:** Rust crates and binaries only. Python tooling (`huggingface-cli`/`hf`, `accelerate`, `hf-mem`) is out of scope for the matrix by design: this comparison exists to help downstream Rust consumers evaluate alternatives in their own ecosystem. A few Python analogs are named in prose as cross-ecosystem context, but they are never scored in the matrix.

> **Revision note (December 2026).** Re-baselined from v0.12.2 to v0.13.1, and every competitor re-checked against crates.io, GitHub and, where a claim needed it, the tool's source or README. Items verified only from a README are marked so.
>
> hf-fm since October:
> - **disk accounting** that names what it counts: a `DUP` column for the duplicated Windows copies, dataset and Space repos, relocated repos and a per-volume split (v0.12.5);
> - **`cache dedupe`**, which reclaims those copies as hard links (v0.12.6; 763 GiB down to 609 GiB on the maintainer's cache);
> - **`cache move`**, which relocates a repo to another disk behind a junction or symlink, and back (v0.13.0);
> - **links that do not resolve**, reported instead of silently dropped after a disk swap, with `du --strict` (v0.13.1);
> - **`cache move --relink`**, which points a repo's link at a copy made by other means after checking it offline against SHA-256 names, junctions that name the volume rather than its drive letter, and `status --strict` (v0.14.0, added after the survey; the other tools were not re-checked for it);
> - growing read-ahead for remote GGUF headers (up to 11.7× faster) and `_with_config` inspect twins (v0.12.3).
>
> Since October, elsewhere:
> - two newcomers overlap hf-fm more than any October tool: **xpeek** (remote inspect and remote `diff` across safetensors, GGUF and PyTorch, plus a pickle audit) and **loadmaster** (header-based fit planning with `--n-cpu-moe` offload, a launch command, and an HF-cache scan);
> - `sift` went from 0.5.1 to 0.8.0, with layer-by-layer KV and MoE layouts;
> - `llmfit` grew to 39.6k stars;
> - Python's `hf-mem` reached 1.0 with GPU-fit checks and CPU-offload breakdowns;
> - `hf-hub` 1.0.0 is still the published release, with resume and scan-warning work unreleased on `main`.
>
> As a result two of October's "gaps unique to hf-fm" are gone (remote-repo `diff`, architecture-aware KV) and one is narrower (four-format remote inspection). The cache work opened a new one: nothing found in Rust or Python deduplicates or relocates the HF cache.
>
> *October revision (from v0.10.6 to v0.12.2), in brief:* `hf-hub` 1.0 absorbed `huggingface_hub_rust`; `safetensors-browser`, `mistral.rs` and `sift` were found to read headers over HTTP Range; `mistral.rs` had cache list/delete and a fit recommender; `apr` had a cross-format `diff` and a KV-aware fit gate.

---

## What hf-fetch-model does (the comparison reference)

`hf-fetch-model` (binary alias `hf-fm`) is a Rust CLI binary AND embeddable library for working with HuggingFace model repos. The 14 capability areas used as comparison axes:

1. **MultiDL** — multi-connection chunked downloads with auto-tuned concurrency. Every chunk request re-resolves to a freshly signed CDN URL, which Xet-backed repos require. Downloads resume across interruptions via `.chunked.part.state` sidecars. Also: per-file/total timeouts (hard wall-clock cap, including in-flight files), glob filters (`--filter`/`--exclude`), filter presets (`safetensors`/`gguf`/`npz`/`pth`/`config-only`), gated-model preflight auth, and `--dry-run`. On Windows, where a symlink is refused, a downloaded LFS file is hard-linked to its blob instead of stored twice (v0.12.6).
2. **DLFile** — single-file downloads with glob expansion (`download-file org/model "pytorch_model-*.bin"`), with `--dry-run`.
3. **Inspect** — header reading for all four tensor formats, cached or remote via `HttpRangeReader` (HTTP Range requests, no weight bytes). Remote support arrived per format: `.npz` (v0.11.0), `.safetensors` (v0.11.1), `.gguf` (v0.11.2), `.pth` (v0.11.4).
   - **Output:** tensor names, shapes, dtypes, metadata.
   - **Views:** `--tree` (numeric sibling collapsing `[0..N]`, tolerating up to 3 outliers per edge), `--dtypes`, and `--group-by <PATTERN>` (a MATCHED / OTHER byte split with a per-MoE-layer expert cost).
   - **Selection:** `--limit`, `--filter`, `--list`, `--pick`, `--json`.
   - **Quantization detection:** for safetensors, cached and remote.
   - **Sharded aggregation** across `model.safetensors.index.json`.
   - **`--cache-headers`** keeps parsed remote headers on disk; entries younger than an hour are used without a request.
   - **Growing read-ahead** (v0.12.3): a large `.gguf` header inspects in under 20 range requests (`gpt-oss-20b`: 201 requests and 74.1 s before, 18 and 6.8 s after).
   - **`peek`** covers the non-tensor files: configs, READMEs, `.gz` sidecars.
4. **Diff** — tensor-layout comparison between two models, remote or cached (only-in-A, only-in-B, dtype/shape diffs, matching). Options: `--dtypes` side-by-side histograms, `--limit`, and `--collapse` pattern tables. **`diff-config`** compares `config.json` architecture fields.
5. **Du** — cache disk usage with a numbered list, drill-down by index, `--age`, `--tree` (box-drawing connectors), partial-download markers (`●`) and `--json`. Every figure is bytes on disk: blobs, Windows snapshot copies and sidecars (v0.12.2).
   - **Whole cache** (v0.12.5): dataset and Space repos are listed, addressed as `datasets/org/name` and `spaces/org/name`; root-level repos (`gpt2`) resolve by their bare name.
   - **`du <repo>`** splits the gap between listed and on-disk bytes into duplicated copies, orphan blobs, partial downloads and bookkeeping.
   - **Links** (v0.12.5, v0.13.1, v0.14.0): a relocated repo shows its target, and the footer splits the cache by volume (`By volume: C: … · D: …`). A link whose target cannot be reached is listed as `TARGET MISSING` instead of vanishing; `du --strict` exits non-zero on one. A link that names its volume says whether the disk is unplugged or the directory gone (v0.14.0).
6. **CacheMgmt** — `cache delete` (several repos, `--dry-run`; on a relocated repo it removes the link, or the bytes too with `--with-target`), `cache clean-partial`, `cache gc --older-than/--max-size --except --dry-run` (skips relocated repos, shows the duplicated bytes beside its proposal), `cache verify` (re-checks SHA256 against HF LFS metadata, with streaming progress), `cache path` (prints the snapshot path for shell substitution).
7. **Search** — Hub search with multi-term filtering, `--library`, `--pipeline`, `--tag`, and `--exact` for a full-id match with model card display.
8. **Info** — model card + README display.
9. **Status** — per-repo file-level cache state (Complete / Partial / Missing / Excluded), with per-file partial attribution, `--json`, a `du` index as argument, and `TARGET MISSING` for a dangling link (`--strict` exits non-zero on one, v0.14.0).
10. **ListFiles** — remote file listing with sizes + SHA256, optional `--show-cached` cross-reference, `--json`.
11. **Discover** — `model_type` grouping over the local cache and Hub discovery of new families. **`quants`** aggregates a base model's quantized sibling repos: it finds them by name and confirms them by GGUF metadata backlinks.
12. **Lib** — embeddable Rust library API, consumed by `candle-mi`. Built on `hf-hub` 1.0, `anamnesis` 0.7.13 (tensor-format parsers) and `hypomnesis` 0.2.16 (GPU memory, used by the CLI). The inspect entry points have `_with_config` twins that honour a `FetchConfig`'s token, revision and output directory (v0.12.3), and every cache command has its library half (`cache::plan_dedupe` / `apply_dedupe`, `cache::plan_move` / `cache::plan_relink` / `apply_move`, `cache::relocated_target_missing`, `cache::relocated_volume_connected`, …).
13. **VRAMFit** — "does this model fit on my GPU?" from metadata only (no weight download). See the dedicated section below.
    - **`inspect --check-gpu`:** v0.10.1. KV-cache budgeting at `--context N` and hybrid Mamba/attention accounting came in v0.10.4, and a `Spilling:` capability line in v0.12.0.
    - **`quants --fits <SIZE> [--reserve <SIZE>]`:** v0.12.1. An offload-aware plan across quantized siblings, which reads real `.gguf` headers for over-budget candidates.
14. **DiskLayout** — *new axis in this revision:* managing where the cache's bytes physically sit.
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

**v1.0.0 (2026-07-10)**, still the published release, ~351 stars, official HuggingFace-maintained, **~598 reverse deps** (crates.io API).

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
- **Unreleased on `main` since October** (as of 2026-12-03): resuming a download cut off mid-body ([#227](https://github.com/huggingface/hf-hub/pull/227), [#260](https://github.com/huggingface/hf-hub/pull/260)), waiting on `Retry-After` ([#228](https://github.com/huggingface/hf-hub/pull/228)), typed scan warnings for snapshot pointers that do not resolve ([#231](https://github.com/huggingface/hf-hub/pull/231)), and rejecting repo paths that escape the cache ([#252](https://github.com/huggingface/hf-hub/pull/252)). The removal of every environment-variable read from the library ([PR #193](https://github.com/huggingface/hf-hub/pull/193)) is unreleased too; `hf-hub = "1.0"` will accept it.

**huggingface-hub** (a.k.a. `huggingface_hub_rust`) — [github.com/huggingface/huggingface_hub_rust](https://github.com/huggingface/huggingface_hub_rust)
Still **v0.0.0 (2026-03-26)**. Superseded in practice: its code became `hf-hub` 1.0. Dropped from the matrix.

**rust-hf-downloader** — [crates.io/crates/rust-hf-downloader](https://crates.io/crates/rust-hf-downloader)

**v2.19.0 (2026-10-30)**, 41 stars, active (five releases since October). Binary-only (not a library).

- **Downloads:** up to 8 parallel chunks per file, one file at a time, with SHA256 verification, gated-model auth and multi-part GGUF grouping. Interrupted downloads now resume instead of restarting (2.15.0).
- **Interfaces:** a TUI, plus one-shot `download` and `search` subcommands with NDJSON `--json` and stable exit codes.
- **Cache:** `hf-cache sync` writes the real `~/.cache/huggingface/hub` layout (SHA256-gated, atomic); `hf-cache path` locates it.
- **New since October:** FLARE-engine repos (payloads on hardware-named branches) with `download --for flare --gpus` (2.19.0).
- **Lacks:** tensor inspection, diff, cache gc / verify / du, library API.

**modelhub** — [github.com/di-osc/modelhub](https://github.com/di-osc/modelhub)

**v0.2.3 (2026-11-27)**, 1 star. Library + CLI for **both HuggingFace and ModelScope**, the closest match to hf-fm's library-plus-CLI shape among downloaders.

- `download`: a whole repo with `-j`, or one file; resumable since 0.2.3.
- `list`: across its own, the HF and the ModelScope caches.
- `check`: completeness by existence and size, not SHA.
- `clear`, and incremental `upload`.
- No tensor inspection or Hub search.

**hf-fetch** — [github.com/avencera/hf-fetch](https://github.com/avencera/hf-fetch) | [crates.io/crates/hf-fetch](https://crates.io/crates/hf-fetch) — **NEW**

**v0.1.2 (2026-10-31)**, library only, ~3.1k downloads (pulled in as a dependency). A small *blocking* downloader on `ureq`, written because `hf-hub` 1.0 brings tokio, reqwest and hf-xet "to fetch a few model files".

- Resolves endpoint, token and cache exactly as Python's `huggingface_hub` does, takes its `.locks/` file lock, and resumes `.incomplete` blobs with a Range request.
- One file at a time, no progress, no retries, no Xet client; Windows snapshots are copies.
- Unrelated to hf-fetch-model despite the name: a reader searching crates.io for "hf-fetch" finds both.

**mirror-fetch** — [github.com/mizorewww/mirror-fetch](https://github.com/mizorewww/mirror-fetch) | [crates.io/crates/mirror-fetch](https://crates.io/crates/mirror-fetch) — **NEW** *(README only)*

**v0.1.0 (2026-11-08)**, library + optional CLI. Resumable, verified downloads tried across an ordered list of mirrors (huggingface.co, hf-mirror.com, ModelScope, your own endpoint).

- `mirror-fetch hf <repo> <files…>` checks each file against the Hub's SHA-256 (LFS) or git blob hash, pinned to the commit the revision names.
- Optional aria2 for several connections per server; a lock beside each `.part` file.
- Writes to plain directories, not the HF cache layout.

**xhf** — [github.com/3axap4eHko/xhf](https://github.com/3axap4eHko/xhf)
**v0.0.2 (2026-09-15)**, unchanged. Binary-only: `search` with `--json`, `repo tree` / `repo cat`, and `download` with glob include / `!` exclude and resumable byte-range chunks within one file.

**Smaller HF clients since October**, all early and embedded in larger projects: `skippy-hf-hub` 0.80 (the Mesh-LLM Skippy project's Hub client), `flm-get` 0.2 (ferrisLM), `scratchy-hf-hub-downloader` 0.1 (parallel ranged fetch into the HF cache layout), `hoard-hf` 0.1 (Xet/HTTP transport).

**model-hub** (v0.1.1, 2026-04-15), **rustyface** (v0.1.3, 2025-07-30), **facecrab** / **ogenius** (v0.1.6, 2026-02-08), **hugging-face-client** (v0.6.0, 2025-05-14) and **hf-hub-enfer** (v0.3.2, 2024-12-06): unchanged since October; see the matrix.

### B. Tensor format inspectors in Rust

**xpeek** — [github.com/samehaisaa/xpeek](https://github.com/samehaisaa/xpeek) | [crates.io/crates/xpeek](https://crates.io/crates/xpeek) — **NEW** *(README only)*

**v0.2.0 (2026-11-29)**, 0 stars, also on PyPI (`uvx xpeek`) and Homebrew. Binary-first: the crate has a `lib.rs`, but only the CLI is documented. **The closest peer to hf-fm's `inspect` and `diff` found so far.**

- **Remote over HTTP Range** (`hf://org/repo` or any URL): safetensors (single and sharded), GGUF, PyTorch (ZIP/ZIP64 and legacy `.bin`), `.npy` and Parquet. `.npz`, ONNX and Arrow are local only.
- **Output:** a grouped tensor table (`model.layers.[0..79]…` with counts), dtype totals, the bytes the remote read cost, `--json`, and an `--agent` mode sized for tool output.
- **GGUF:** weights plus f16 KV cache at 4K, 8K and 32K context. No GPU detection or verdict.
- **`xpeek diff`** compares two models, remote or local, across formats (`checkpoint.pt` against `checkpoint.safetensors`), with `--atol` on values; `git-init` makes `git diff` print tensor deltas.
- **`xpeek check`** runs a non-executing pickle VM with an opcode audit (nested `_load_from_bytes` included) and exits non-zero on dangerous opcodes or non-allowlisted globals. This is the offline load-safety verdict hf-fm's roadmap lists as a candidate.
- Also `slice` (tensor values) and an MCP server.
- **Lacks:** downloads, any cache awareness, Hub search, quantization-sibling or offload planning.

**safetensors-browser** — [github.com/danieldk/safetensors-browser](https://github.com/danieldk/safetensors-browser) | [crates.io/crates/safetensors-browser](https://crates.io/crates/safetensors-browser)

**v0.2.0 (2026-02-19)**, by Daniël de Kok (a HuggingFace engineer), binary-only, unchanged. A **remote Hub inspector** whose only input is a repo ID plus `--revision`: it reads each shard's header with two HTTP Range requests, caches the header stubs, and shows them in a ratatui TUI with fuzzy search, AWQ/GPTQ-aware. Safetensors only.

**safetensors_explorer** — [github.com/EricLBuehler/safetensors_explorer](https://github.com/EricLBuehler/safetensors_explorer)
Crate **v0.2.0 (2025-07-28)**, ~67 stars, by Eric Buehler (also `mistral.rs`). Interactive TUI over local `.safetensors` and `.gguf` files: hierarchical tree, fuzzy search, sharded-index detection. Local files only, binary-only.

**gguf-rs-lib / `gguf-cli`** (ThreatFlux) — [github.com/ThreatFlux/gguf](https://github.com/ThreatFlux/gguf)
**v0.3.9 (2026-11-14)**, ~6 stars; the seven releases since October are dependency and CI maintenance. Library + `gguf-cli` (GitHub release binaries): `info`, `tensors --filter`, `metadata`, `validate`, and `compare` of two GGUF files. Local files only.

**gguf-rs** (Zack Shen) — [github.com/zackshen/gguf](https://github.com/zackshen/gguf)
**v0.1.8 (2026-06-15)**, unchanged. A GGUF parsing library that also ships a `gguf` CLI. Local files only.

**inspector-gguf** (v0.3.1, GUI + CLI + library), **llm_hunter** (v0.3.5, forensic-identification library), **safetensors-cli** (v0.1.0, minimal) — unchanged; local files only.

**safetensors** (canonical Rust crate) — [github.com/safetensors/safetensors](https://github.com/safetensors/safetensors)
crates.io **v0.8.0 (2026-06-09)**, ~4.1k stars; `v0.9.0-rc.1` (2026-09-23) on GitHub only. Library only.

**candle's `tensor-tools`** — see candle below: a local `ls` / `print` across six formats.

**Newer inspection libraries** (no CLI or a minimal one, local files), many since October: `tensformats` 0.3 (GGUF, safetensors, HF directories, checked against each format's rules), `uast-safetensors` 0.1 (every byte range checked), `hoard-gguf` 0.1 and `bonsai-gguf` 0.1 (GGUF inspectors), `proxima-gguf` / `proxima-safetensors` 0.1 (sans-IO parsers), `engram-parser` 0.3, and the `mlmf-*` 0.12 crates. Also `assay` ([mlab-sh/assay](https://github.com/mlab-sh/assay), GitHub only), an offline integrity scanner with a `compare` mode.

### C. Adjacent: ML inference frameworks with download tooling

**candle** — [github.com/huggingface/candle](https://github.com/huggingface/candle)

candle-core **v0.11.1 (2026-10-31)**, ~21.6k stars. Pulls models via `hf-hub` per example. No centralized download CLI. The workspace's **`tensor-tools`** binary (`ls` / `print` / `quantize` / `dequantize`) reads local safetensors, npz, ggml, gguf, pth and pickle files.

**mistral.rs** — [github.com/EricLBuehler/mistral.rs](https://github.com/EricLBuehler/mistral.rs)

GitHub **v0.9.5 (2026-10-19)**, ~7.9k stars; the crates.io crates lag at 0.8.1. Beyond `run` / `serve` / `quantize` / `doctor` / `bench`, it covers three of hf-fm's axes:

- **`cache list` / `cache delete -m <id>`** over the HF hub cache, unchanged since v0.7.0 (2026-01): per-model size and last use. No gc, verify, partial-download handling, deduplication or relocation.
- **`uqff inspect | report | verify`**: a TUI explorer and structure checks for UQFF artifacts, reading remote files over HTTP Range. UQFF format only.
- **`tune`:** a fit-and-quant recommender. It sizes each quantization level from `config.json`, reports Fits / Hybrid / TooLarge with the largest context that fits, maps across GPUs, and `--quant auto` applies its pick.
- **On `main`, unreleased:** a `download` subcommand (fetch what a model needs without loading it, `--quant` and `--hf-cache` included) and fast Xet downloads through `hf-hub` ([#2536](https://github.com/EricLBuehler/mistral.rs/pull/2536)).

**apr-cli** — [docs.rs/crate/apr-cli/latest](https://docs.rs/crate/apr-cli/latest) | part of [paiml/aprender](https://github.com/paiml/aprender)

**v0.76.0 (2026-12-06)**, published in lockstep with `aprender`, ~150 stars. An inference orchestration tool centered on its own APR format.

- **`apr serve plan hf://org/model`** emits a READY / WARNINGS / BLOCKED fit verdict from `config.json` alone: a parameter count estimated from config and sized at Q4, plain GQA KV at f16, activations and a fixed overhead, against `nvidia-smi memory.total`.
- **One model store** for `run`, `pull`, `list`, `rm` and `serve run` since late November ([#7492](https://github.com/paiml/aprender/pull/7492)), with a BLAKE3 manifest that `apr pull --verify` re-checks offline. It is apr's own cache, not the HF one.
- **`apr inspect ORG/REPO --no-weights`** reads a repo's `config.json` and shard index through the pull cache ([#7439](https://github.com/paiml/aprender/pull/7439)); tensor headers are read from local files only.
- `apr diff` compares two local model files across APR, GGUF and SafeTensors.

**burn** (v0.22.0; 0.23.0-pre.3, ~16.4k stars) has no CLI for HF model management. The **llm** crate (v1.3.8) is a multi-backend LLM API client. Both out of scope.

### D. Adjacent: GPU-fit / VRAM estimation

**llmfit** — [github.com/AlexsJones/llmfit](https://github.com/AlexsJones/llmfit) | [crates.io/crates/llmfit](https://crates.io/crates/llmfit)

**v1.1.22 (2026-12-02)**, **~39.6k stars**, very active. A TUI + CLI + library (`llmfit-core`) that answers "which models fit my hardware?" with a Perfect / Good / Marginal / Too Tight verdict.

- **Weights:** `params × bits-per-param`, from a built-in catalog refreshed weekly from HF metadata; it never reads file headers.
- **KV cache counts toward the fit**, with a choice of KV quant (block scales included since 1.1.22). Hybrid models count only their full-attention layers.
- **VRAM detection** is the broadest surveyed (NVIDIA, AMD, Intel Arc, Apple, Ascend, Jetson), and since 1.1.22 it plans **pipeline parallelism across cluster nodes**.
- **Also:** an inference `bench`, tool-call probes, an MCP server, `download` of a GGUF by real file size.

**loadmaster** — [github.com/bercaakbayir/loadmaster](https://github.com/bercaakbayir/loadmaster) | [crates.io/crates/loadmaster](https://crates.io/crates/loadmaster) — **NEW** *(README only)*

**v0.3.0 (2026-11-06)**, 1 star, "pre-release". A CLI (`loadmaster`, alias `lm`) over a workspace of published library crates (`loadmaster-plan`, `-model`, `-hw`, `-store`, …). **The closest peer to `quants --fits`.**

- **`plan hf://org/repo[/file.gguf]`** plans from GGUF or safetensors headers (a few MB), never the weights. On a bare GGUF repo it compares every quant, planning one header exactly and scaling the rest by file size.
- **Its budget:** exact per-layer bytes; KV for GQA, sliding window, **MLA** and hybrid models; compute buffers and the vision projector.
- **Placement follows llama.cpp's:** f16 KV, then q8_0, then q4_0, then **`--n-cpu-moe` expert offload** before whole layers; a layer split across several GPUs.
- **Output:** the exact `llama-server` (or vLLM / tabbyAPI) command, with alternatives. `--pretend "rtx 3090"` plans for hardware you lack.
- **`scan`** indexes the HF cache, Ollama and LM Studio, read-only, with a fit at 8k / 32k / 128k. **`suggest`** searches the Hub for models that run here.
- Validated against llama.cpp on Apple M2 / M5 Pro (29 runs); NVIDIA and Windows are listed as not yet validated.
- Also serves several models behind one port and probes tool-call conformance.

**sift** — [github.com/maxgfr/sift](https://github.com/maxgfr/sift)

**v0.8.0 (2026-12-01)**, four releases since October, prebuilt binaries and a Homebrew tap, not on crates.io, 1 star.

- **`sift fit <hf-repo>[:QUANT] --ctx N`** reads the real GGUF headers over HTTP Range (safetensors from `data_offsets` plus `config.json`) and prints a per-quant table: size, fit (yes / tight / no), measured bits-per-weight, estimated tok/s, a recommended quant ranked on quality.
- **Since October:** KV sized layer by layer (0.6.0), MoE experts found in every layout, and routing of each candidate to an engine that can run it (0.8.0).
- **`fits` is computed against host memory.** NVIDIA and AMD VRAM are read and reported, but its README says offload is not modelled, so `fits` "understates what a discrete GPU can actually run".
- **Also:** `sift ls` (local models across LM Studio, Ollama and colibri, not the HF cache), `inspect` (remote too), `bench`, and a header cache revalidated by ETag.

**Smaller fit tools** (catalog-, config- or runtime-based):
- `rigspark` 3.0 (offline catalog), `ridgepoint` (PyPI, Rust core), `paddock` 0.1 (Apple Silicon), `snug` (GitHub only);
- new since October: `hotset` 0.4 (profile-guided MoE expert placement that streams experts from SSD inside llama.cpp, a runtime rather than a pre-download check), `lmdeck` 0.3 (recipe manager that checks whether a recipe fits; Linux and macOS), `ferrotensor-cli` 0.7 (memory planning for training and inference), `oi-kit-inference-recommendation` 0.2.

### E. Adjacent: cache management

**hf-store-rs** — [github.com/dinoml/hf-store-rs](https://github.com/dinoml/hf-store-rs) *(README only)*
**v0.1.0 source tag (2026-07-22)**, no crate, no binaries, no commits since August, 0 stars. A library with a thin CLI, `hf-store fetch | inspect | verify | gc plan | gc execute`, on the canonical HF cache layout. Still the only other Rust tool found with HF-cache-aware verify and gc; its implementation depth is unverified.

**hf2lms** — [github.com/valsaven/hf2lms](https://github.com/valsaven/hf2lms) — **NEW** *(README only)*
**v0.1.1 (2026-11-22)**, binary-only TUI. Scans the HF cache for `.gguf` files and **hard-links** them into an LM Studio models directory, so two tools share one copy. Same volume only. It links across tools; it does not deduplicate within the HF cache.

**General-purpose cleaners that recognize the HF cache:**
- `ccmd` ([cache-commander](https://github.com/juliensimon/cache-commander), v0.4.5, ~75 stars): TUI + MCP scanner that decodes `models--org--name` into repo names and deletes.
- `Jharu` ([riponcm/Jharu](https://github.com/riponcm/Jharu), v1.0.0, ~88 stars, a Tauri desktop app, not a crate): lists models across HF, Ollama, PyTorch and LM Studio, and finds identical files across tools by BLAKE3, moving the extra copies to the Trash. It does not hard-link them, and is not HF-layout-aware.
- `diskard` 0.2.0 (dormant).

**llmserve** — [github.com/AlexsJones/llmserve](https://github.com/AlexsJones/llmserve)
crates.io **v0.0.7**; GitHub v0.0.10, ~431 stars. TUI for orchestrating inference servers; discovers models in several caches, but in the HF hub cache only `mlx-community` repos.

**Also seen** (0 stars, small): `hf-cache-reader` 0.1 (read-only scanner), `modelwarden` 0.5 (inventory against its own manifests), `gguf-janitor` (Windows; dedupes GGUFs across tools with NTFS hard links), `tenstag` 0.12 (library that finds models wherever programs keep them and tags them by content).

Plus the HF-cache listings in `hf-hub` (`scan_cache`, `hfrs cache list`), `mistral.rs` (`cache list`), `modelhub` (`list`), `loadmaster` (`scan`) and `rust-hf-downloader` (`hf-cache`).

**Nothing found in Rust relocates an HF-cache repo to another disk, deduplicates the Windows copies inside the cache, or reports a cache entry whose link no longer resolves.**

### Cross-ecosystem context (Python — not scored in the matrix)

- **`hf cache`** — `huggingface_hub`'s cache CLI at **2.6.0** (2026-12-04) still has four subcommands:
  - `ls` (filters, sort, JSON; unreferenced shared blobs shown as a hint);
  - `rm` (repos, revisions, or single files via `hf://` URIs);
  - `prune` (detached revisions, `.incomplete` leftovers, unreferenced shared blobs);
  - `verify` (checksums against the Hub).
  Since October: shared blobs counted once in revision totals, `hf cache rm` no longer reports success when a file cannot be deleted, a concurrent-download fix for symlink-less caches. **No deduplication, relocation, or per-volume view.** Without symlinks (Windows without Developer Mode) it moves a newly downloaded blob into `snapshots/`, so the file is stored once but downloaded again for the next revision that holds it, and it copies a blob that is already present.
- **Shared blob store** — since `huggingface_hub` 1.32.0 (2026-09-17), Xet files are stored once at `<cache>/blobs/<2-hex>/<xet_hash>`, and each repo's `blobs/<etag>` becomes a symlink into that store. hf-fm's `cache move` refuses such a repo, and `cache dedupe` skips such blobs.
- **`hf-mem`** — [github.com/alvarobartt/hf-mem](https://github.com/alvarobartt/hf-mem) **1.1.3** (2026-12-04), ~958 stars. Since 1.0.0 (2026-11-09) it checks GPU fit, GPU counts and the longest context that fits, with MoE and CPU-offloaded weight breakdowns, sliding windows, tensor-parallel replication and the HF cache. It reads safetensors and GGUF headers over HTTP Range, as hf-fm does, and is the most thorough Python counterpart to `--check-gpu`.
- **`accelerate estimate-memory`** — loads the model on a meta device and reports per-dtype memory. The reference point any VRAM-fit tool is measured against.

### Notable observations

- `hf-hub` has **~598 reverse deps**, dominated by libraries. Its weight is also why `hf-fetch` exists: a blocking, small-dependency client for those who only need a file.
- **The newest entrants are integrated tools of their own**, each around one question: `xpeek` around "what is in this file?", `loadmaster` around "will it run, and how do I launch it?", `sift` around "which quant, how fast?". Each overlaps hf-fm on two or three axes and none downloads into or manages the HF cache.
- **The inference engines keep growing hf-fm's axes inside their own CLIs:** `mistral.rs` adds `download`; `apr` unifies its store and inspects config by repo id. Each serves its own engine's workflow, not the HF repo as such.
- `llmfit` (39.6k stars) remains by far the most-used Rust tool in this space. Its fit is catalog-based, and three header-reading tools (`sift`, `loadmaster`, hf-fm) now position themselves explicitly against that.
- `rust-hf-downloader` is still the closest direct competitor on download/search, and now resumes, but remains binary-only with no tensor inspection.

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
| **hf-fetch-model v0.14.0** *(reference)* | ✓ | ✓ | ✓ 4 fmts remote+cached, tree, dtypes, group-by, quant, sharded, JSON, header cache | ✓ +dtypes, collapse, config | ✓ tree, bytes on disk, DUP, datasets/Spaces, per volume, `--strict` | ✓ delete/clean-partial/gc/verify/path | ✓ | ✓ | ✓ | ✓ | ✓ +quant siblings | ✓ | ✓ +KV/ctx, quant fit plan | ✓ dedupe, move/`--back`/`--relink`, dangling links, links by volume |
| hf-hub 1.0.0 | ◐ file-level concurrency | ✓ globs | — | — | ◐ `scan_cache` | — | ✓ `list_models` | ◐ metadata | — | ✓ `list_tree` + LFS sha | — | ✓ | — | — copies on Windows |
| modelhub 0.2.3 | ◐ resumable | ✓ | — | — | ◐ list | ◐ check by size, clear | — | — | ◐ | — | — | ✓ (HF+ModelScope) | — | — |
| rust-hf-downloader 2.19.0 | ✓ 8 chunks/file, resume | ✓ | — | — | — | ◐ writes/locates HF cache | ✓ TUI + CLI | — | — | ◐ | — | — bin only | — | — |
| hf-fetch 0.1.2 *(new)* | — one file, resume | ◐ by name | — | — | — | — | — | — | — | — | — | ✓ blocking | — | — |
| mirror-fetch 0.1.0 *(new)* | ◐ via aria2, mirrors | ✓ verified | — | — | — | — | — | — | — | — | — | ✓ | — | — |
| xhf 0.0.2 | ✓ resumable chunks | ✓ | — | — | — | — | ◐ | — | — | ◐ tree | — | — bin only | — | — |
| model-hub 0.1.1 | ✓ concurrent+resume | ◐ no glob | — | — | — | — | — | — | — | — | — | ✓ (HF+ModelScope) | — | — |
| rustyface 0.1.3 | ◐ concurrent, no chunks | — repo-only | — | — | — | — | — | — | — | — | — | — bin only | — | — |
| facecrab 0.1.6 | — single-conn | ✓ resolve-by-id | — | — | — | ◐ registry.toml | — | — | — | — | — | ✓ | — | — |
| ogenius 0.1.6 | — | ✓ via facecrab | — | — | — | — | — | — | — | — | — | ◐ via facecrab | — | — |
| hugging-face-client 0.6.0 | ◐ basic | ◐ basic | — | — | — | — | — | — | — | ◐ | — | ✓ | — | — |
| hf-hub-enfer 0.3.2 *(abandoned)* | ◐ | ◐ | — | — | — | — | — | — | — | ◐ | — | ✓ | — | — |
| xpeek 0.2.0 *(new)* | — | — | ✓ remote safetensors/GGUF/PyTorch/.npy, grouped, JSON; `.npz` local | ✓ remote, cross-format, values | — | — | — | — | — | — | — | ◐ CLI documented | ◐ GGUF weights + KV at 3 contexts, no GPU check | — |
| safetensors-browser 0.2.0 | — | — | ✓ remote via Range, safetensors only, sharded, AWQ/GPTQ | — | — | — | — | — | — | — | — | — bin only | — | — |
| safetensors_explorer 0.2.0 | — | — | ✓ local TUI tree, sharded, fuzzy | — | — | — | — | — | — | — | — | — bin only | — | — |
| gguf-rs-lib 0.3.9 *(ThreatFlux)* | — | — | ◐ GGUF only, local | ◐ `compare`, GGUF, local | — | — | — | — | — | — | — | ✓ | — | — |
| gguf-rs 0.1.8 *(Zack Shen)* | — | — | ◐ GGUF only, local CLI | — | — | — | — | — | — | — | — | ✓ | — | — |
| inspector-gguf 0.3.1 | — | — | ◐ GGUF only, GUI+CLI | — | — | — | — | — | — | — | — | ✓ | — | — |
| llm_hunter 0.3.5 | — | — | ◐ forensic ID (GGUF + entropy) | — | — | — | — | — | — | — | — | ✓ lib only | — | — |
| safetensors-cli 0.1.0 | — | — | ◐ minimal | — | — | — | — | — | — | — | — | — bin only | — | — |
| safetensors 0.8.0 | — | — | — no CLI | — | — | — | — | — | — | — | — | ✓ format only | — | — |
| candle 0.11.1 | — via hf-hub | — via hf-hub | ◐ `tensor-tools`, 6 fmts, local | — | — | — | — | — | — | — | — | ✓ framework | — | — |
| mistral.rs 0.9.5 | ◐ via hf-hub | ◐ `--quant` file pick | ◐ `uqff inspect`, UQFF only, remote | — | ◐ `cache list` | ◐ `cache delete` | — | — | — | — | — | ✓ | ✓ `tune`, config.json-based, multi-GPU | — |
| apr-cli 0.76.0 | ◐ `apr pull`, own store | — | ◐ local files; config by repo id | ✓ `apr diff`, 3 fmts, local | — | ◐ own store: list/rm, BLAKE3 verify | — | — | — | — | — | ✓ via aprender | ✓ `serve plan`, config.json + GQA KV | — |
| llmfit 1.1.22 | — | ◐ `download`, GGUF by size | — | — | — | — | ◐ `hf-search` | — | — | — | ◐ model browser | ✓ lib+bin | ✓ multi-vendor, KV/ctx, quant pick, cluster | — |
| loadmaster 0.3.0 *(new)* | — | — | — | — | ◐ `scan`, read-only | — | ◐ `suggest` | — | — | — | — | ✓ workspace crates | ✓ real headers, KV incl. MLA, `--n-cpu-moe`, multi-GPU, launch command | — |
| sift 0.8.0 | — | — | ◐ remote GGUF/safetensors | — | — | — | — | — | — | — | — | — not published | ◐ real headers, per-quant, but host memory only | — |
| burn 0.22.0 | — | — | — | — | — | — | — | — | — | — | — | ✓ framework | — | — |
| hf-store-rs 0.1.0 *(README only)* | — | ◐ fetch | ◐ | — | — | ◐ verify, gc | — | — | — | — | — | ✓ | — | — |
| hf2lms 0.1.1 *(new)* | — | — | — | — | — | — | — | — | — | — | — | — bin only | — | ◐ hard-links HF GGUFs into LM Studio |
| llmserve 0.0.7 | — | — | — | — | ◐ discovery | ◐ multi-cache discovery | — | — | ◐ status | — | ◐ across caches | — bin only | — | — |
| diskard 0.2.0 | — | — | — | — | ◐ scan | ◐ delete-only (no verify/gc-by-rev) | — | — | — | — | — | — bin only | — | — |

---

## Gaps unique to hf-fm in the surveyed Rust ecosystem

The list has moved: two October gaps are gone, one is narrower, and the cache work added one that no other ecosystem fills either.

**Still unique:**

- **Deduplicating and relocating the HF cache (DiskLayout).** On Windows `hf-hub` 1.0.0 and `hf-fetch` store every snapshot file as a copy beside its blob; Python's `huggingface_hub` without symlinks, and `hf-hub`'s unreleased `main`, copy a blob that is already present. hf-fm alone names those copies (`DUP`), reclaims them as hard links (`cache dedupe`), and avoids making them in its own downloads. It alone moves a repo to another disk behind a link with SHA-256 verification and resume (`cache move`, `--back`), re-points that link at a copy made by other means after checking it (`--relink`, v0.14.0), splits the cache by volume, and reports a link whose target is gone (`TARGET MISSING`, `du --strict`) instead of letting the repo vanish. The nearest tools work across caches, not within one: `hf2lms` hard-links GGUFs into LM Studio, `gguf-janitor` links duplicates across tools, `Jharu` moves duplicates to the Trash. Python's `hf cache` has none of it.
- **HF-aware cache lifecycle with LFS-checksum verify.** `hf-store-rs` (v0.1.0, README only, no commits since August) remains the only other Rust tool found with HF-cache-aware verify and gc. Others list, scan or delete: `hf-hub` `scan_cache`, `mistral.rs` `cache list/delete`, `modelhub` (completeness by size), `loadmaster` `scan`. None verifies SHA256 against the Hub's LFS metadata as `cache verify` does, and none has `clean-partial` or revision-aware gc.
- **`du` over the whole HF cache with a tree, index drill-down and an attributed gap** (duplicated copies, orphan blobs, partial downloads, bookkeeping). Others list per-repo sizes.
- **Quantized-sibling aggregation** (`quants`). `sift`, `loadmaster` and `llmfit` compare quants *within* a repo or a catalog; none found gathers a base model's sibling repos across publishers, confirmed by GGUF metadata backlinks, and plans across them.

**Narrower than in October:**

- **Remote inspection of all four tensor formats, in one CLI and one library.** `xpeek` now reads safetensors, GGUF and PyTorch over HTTP Range (and `.npy` and Parquet), with grouped tables and JSON. What hf-fm keeps: remote `.npz`, quantization detection, `--group-by` byte splits with per-expert cost, a header cache, and the same functions exposed as a documented library.

**No longer unique:**

- **`diff` between two Hub repos without downloading them.** `xpeek diff hf://… hf://…` does it, across formats and with value tolerances. hf-fm's `diff` still adds dtype histograms, `--collapse` pattern tables and `diff-config`, but the capability exists elsewhere.
- **An architecture-aware KV model with MoE offload.** `loadmaster` reads real headers, models KV for GQA, sliding window, hybrid and **MLA** (which hf-fm's `--check-gpu` skips), and plans `--n-cpu-moe` offload with a ready launch command. hf-fm's distinction is narrower: all four formats, and planning across sibling repos rather than within one.

Library + CLI parity is not unique either: `modelhub`, `llmfit` (`llmfit-core`), `loadmaster` (its workspace crates) and `hf-hub` (with its unpublished `hfrs`) all pair the two. hf-fm's distinction is that the same inspect, cache and fit functions its CLI uses are public API, `cache::plan_move` and `cache::plan_dedupe` included.

The closest competitor footprint is now a set of seven or more separate tools whose union covers inspection, diff and fit, but still not HF-cache deduplication, relocation, LFS-verified cache management or sibling-quant planning:
- `hf-hub` (lib, search, download);
- `rust-hf-downloader` (download CLI);
- `xpeek` (remote inspect and diff);
- `loadmaster` or `sift` (fit);
- `llmfit` (fit by catalog, at scale);
- `hf-store-rs` (verify/gc, unreleased);
- `hf2lms` (cross-tool links).

## VRAMFit — a crowded niche

In June the question was whether hf-fm's `--check-gpu` had peers. In October there were four. In December there are five, two of which read real headers, and one of those two, `loadmaster`, plans MoE offload as hf-fm does.

| | hf-fm `inspect --check-gpu` / `quants --fits` | loadmaster `plan` | sift `fit` | llmfit | mistral.rs `tune` | apr `serve plan` |
|---|---|---|---|---|---|---|
| Status | shipped v0.10.1; KV v0.10.4; `quants --fits` v0.12.1 | pre-release, 0.3.0 (2026-11) | shipped, 0.8.0 | shipped, very active | shipped | shipped |
| Weights from | **exact tensor byte lengths in the file headers**, remote or cached, all four formats | **real GGUF / safetensors headers**; other quants of a repo scaled by file size | **real GGUF headers over Range**; safetensors `data_offsets` | params × bits-per-param, from a catalog | `config.json` dimensions per quant level | `config.json` param estimate, always at Q4 |
| KV-cache | ✓ at `--context N`: GQA, sliding window, hybrid Mamba/attention; MLA detected and skipped | ✓ GQA, sliding window, **MLA**, hybrid; f16 → q8_0 → q4_0 | ✓ at `--ctx`, layer by layer | ✓ at a chosen context and KV quant; hybrid-aware | ✓ reports the largest context that fits | ✓ plain GQA, f16 |
| Quantization / offload | exact footprints; `quants --fits` plans across sibling repos with an `--n-cpu-moe` offload plan | per-quant table; `--n-cpu-moe` and layer offload; best fit marked | per-quant table, measured bits-per-weight, ranked on quality | picks best quant Q8_0 → Q2_K | Fits / Hybrid / TooLarge per level; `--quant auto` applies it | label only |
| Memory it fits against | live VRAM via `hypomnesis` (NVML / DXGI / `nvidia-smi` / Metal), one device per run | NVML or Apple unified memory; `--pretend` catalog; split across GPUs | **host memory**; VRAM reported but not used | multi-vendor, sums GPUs, cluster nodes | its runtime's device mapping, multi-GPU | `nvidia-smi memory.total` (nameplate, first GPU) |
| Shape | flags on `inspect` and `quants` | standalone CLI + library crates; emits the launch command | standalone CLI with an ETag-validated header cache | TUI + CLI + library | subcommand of an inference engine | gate inside an inference pipeline |
| Primary question | "should I download this model, and which sibling quant fits?" | "will it fit, and how do I launch it?" | "which quant of this repo, and how fast?" | "which models fit this machine?" | "how should I run this model here?" | "should I serve this model?" |

**Where hf-fm stands:**
- **Header-exact sizing** is now shared by three: hf-fm, `loadmaster` and `sift` (and `xpeek` reports GGUF weights and KV without a verdict).
- **What only hf-fm has:**
  - header-exact sizing for `.npz` and `.pth` as well as safetensors and GGUF;
  - planning across a base model's *sibling repos* rather than within one.
- **What the others have that hf-fm lacks:**
  - `loadmaster`: MLA KV, a multi-GPU split, the launch command, `--pretend` hardware, and a published validation against llama.cpp;
  - `sift`: throughput estimates, measured bits-per-weight, quality-first ranking;
  - `llmfit`: breadth (multi-vendor, multi-GPU, clusters, a model catalog) and by far the largest user base;
  - `mistral.rs`: the verdict wired straight into the engine that runs the model;
  - Python's `hf-mem` 1.x: GPU counts, tensor-parallel replication and the longest context that fits.
- hf-fm's multi-GPU sweep is planned for v0.15.0, and MLA remains unbudgeted.

---

## Strategic read

The `hf-hub` reverse-dependency graph (~598 crates, mostly libraries) still shows library composition rather than user-facing tools. Around it, hf-fm's axes are picked up one or two at a time, and since October more often by tools that are integrated in their own right:
- **file-centric inspectors** (`xpeek`) take remote inspection and diff;
- **fit planners** (`loadmaster`, `sift`, `llmfit`) take the VRAM question, two of them from real headers;
- **inference engines** (`mistral.rs`, `apr`) grow download, cache, inspect and fit commands for their own workflows;
- **downloaders** (`rust-hf-downloader`, `modelhub`, `hf-fetch`, `mirror-fetch`) add resume and cache compatibility;
- **cross-tool cleaners and linkers** (`Jharu`, `hf2lms`, `gguf-janitor`) work across caches, never inside the HF layout.

None is a library-and-CLI superset, and hf-fm is now one capable tool among several on inspection, diff and fit.

Where hf-fm stands alone has shifted toward the cache on disk. The ecosystem's own clients leave second copies on Windows (`hf-hub` 1.0 for every file), and nothing else, in Rust or Python, names those copies, reclaims them, moves a repo to another disk behind a link, or survives that disk being swapped. Add LFS-verified cache management and sibling-quant planning, and hf-fm's defensible ground is the HF repo's whole lifecycle, from "should I download it?" to "where do its bytes live?", in one CLI and one library. That integration, the header-exact precision across four formats, and the cache lifecycle are what to defend, not "only one."

---

## Sources

- [hf-hub GitHub](https://github.com/huggingface/hf-hub) / [crates.io](https://crates.io/crates/hf-hub) (1.0.0) / [reverse deps API](https://crates.io/api/v1/crates/hf-hub/reverse_dependencies) / [PR #150](https://github.com/huggingface/hf-hub/pull/150) / [PR #193](https://github.com/huggingface/hf-hub/pull/193) / [1.0.0 storage.rs](https://github.com/huggingface/hf-hub/blob/v1.0.0-rc.2/hf-hub/src/cache/storage.rs)
- [huggingface_hub_rust](https://github.com/huggingface/huggingface_hub_rust)
- [rust-hf-downloader releases](https://github.com/JohannesBertens/rust-hf-downloader/releases) / [crates.io](https://crates.io/crates/rust-hf-downloader)
- [modelhub](https://github.com/di-osc/modelhub) / [hf-fetch](https://github.com/avencera/hf-fetch) / [mirror-fetch](https://github.com/mizorewww/mirror-fetch) / [xhf](https://github.com/3axap4eHko/xhf) / [model-hub](https://github.com/waitsalt/model-hub)
- [rustyface](https://github.com/AspadaX/RustyFace) / [facecrab](https://crates.io/crates/facecrab) / [ogenius](https://crates.io/crates/ogenius) / [hugging-face-client](https://crates.io/crates/hugging-face-client) / [hf-hub-enfer](https://crates.io/crates/hf-hub-enfer)
- [xpeek](https://github.com/samehaisaa/xpeek) / [safetensors-browser](https://github.com/danieldk/safetensors-browser) / [safetensors_explorer](https://github.com/EricLBuehler/safetensors_explorer)
- [gguf-rs-lib / ThreatFlux](https://github.com/ThreatFlux/gguf) / [gguf-rs (Zack Shen)](https://github.com/zackshen/gguf) / [inspector-gguf](https://github.com/FerrisMind/inspector-gguf)
- [llm_hunter](https://github.com/jpegleg/llm_hunter) / [safetensors-cli](https://github.com/gzsombor/safetensors-cli) / [safetensors](https://github.com/safetensors/safetensors) / [tensformats](https://github.com/tenslib/tensformats)
- [candle](https://github.com/huggingface/candle) ([tensor-tools](https://github.com/huggingface/candle/tree/main/tensor-tools)) / [mistral.rs releases](https://github.com/EricLBuehler/mistral.rs/releases) / [mistral.rs CLI reference](https://github.com/EricLBuehler/mistral.rs/tree/master/docs/src/content/docs/reference/cli)
- [apr-cli on docs.rs](https://docs.rs/crate/apr-cli/latest) / [aprender monorepo](https://github.com/paiml/aprender) ([#7492](https://github.com/paiml/aprender/pull/7492), [#7439](https://github.com/paiml/aprender/pull/7439))
- [burn](https://github.com/tracel-ai/burn) / [llm crate (graniet/llm)](https://github.com/graniet/llm)
- [llmfit](https://github.com/AlexsJones/llmfit) / [loadmaster](https://github.com/bercaakbayir/loadmaster) / [sift](https://github.com/maxgfr/sift) / [hotset](https://github.com/AbdHajjar/hotset) / [lmdeck](https://github.com/javierbits/lmdeck)
- [hf-store-rs](https://github.com/dinoml/hf-store-rs) / [hf2lms](https://github.com/valsaven/hf2lms) / [cache-commander (ccmd)](https://github.com/juliensimon/cache-commander) / [Jharu](https://github.com/riponcm/Jharu) / [llmserve](https://github.com/AlexsJones/llmserve) / [diskard](https://github.com/connectwithprakash/diskard) / [gguf-janitor](https://github.com/cp3wangyue/gguf-janitor) / [tenstag](https://github.com/tenstag/tenstag)
- Python context: [huggingface_hub releases](https://github.com/huggingface/huggingface_hub/releases) / [cache CLI at v2.6.0](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/cli/cache.py) / [RFC #3432](https://github.com/huggingface/huggingface_hub/issues/3432) / [shared blob store](https://github.com/huggingface/huggingface_hub/blob/v2.2.0/src/huggingface_hub/utils/_shared_blobs.py) / [hf-mem](https://github.com/alvarobartt/hf-mem) / [accelerate estimate-memory](https://huggingface.co/docs/accelerate/main/en/usage_guides/model_size_estimator)
