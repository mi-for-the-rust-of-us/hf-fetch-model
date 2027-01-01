# Cache Management Roadmap

**Date:** March 26, 2026
**Status:** Proposed
**Context:** hf-fetch-model can download, inspect, and search models, but managing the local HuggingFace cache remains manual. Users accumulate tens of GBs across dozens of models and have no way to reclaim space, clean up failed downloads, or even find where a model is stored — short of navigating the opaque `models--org--name` directory structure by hand.

---

## The pain

The HuggingFace cache (`~/.cache/huggingface/hub/`) grows silently. Every `hf-fm <REPO_ID>` adds a `models--org--name/` directory that persists indefinitely. There is no expiry, no size limit, no garbage collection. Users discover the problem when their disk fills up, then face a manual cleanup: figure out which `models--` directories correspond to which repos, guess which ones are safe to delete, and hope they don't break symlinks or leave orphaned refs.

hf-fetch-model already provides *visibility* (`du`, `status`, `list-files --show-cached`) and *integrity checking* infrastructure (`checksum.rs`). What's missing is the ability to **act** — delete, clean, verify, and organize the cache from the CLI.

---

## What Python's `huggingface-cli` provides

Python's `huggingface_hub` CLI offers cache management via `hf cache`:

| Command | Description |
|---------|-------------|
| `hf cache ls` | List cached repos with disk usage |
| `hf cache ls --revisions` | List cached revisions per repo |
| `hf cache rm <REVISION_HASH>` | Remove a specific revision by hash |
| `hf cache prune` | Remove unreferenced revisions (detached snapshots with no ref pointing to them) |
| `hf cache verify` | Verify cached file checksums |

The Python CLI was revamped in v1.0/v1.1 (2025–2026, see [#1065](https://github.com/huggingface/huggingface_hub/issues/1065) and [PR #3439](https://github.com/huggingface/huggingface_hub/pull/3439)), adding sorting options and improved commands. Some long-standing gaps remain:
- `rm` operates on revision hashes, not human-readable repo IDs
- No `--older-than` age-based eviction
- No `--except` to protect specific repos during bulk cleanup
- No dataset cache scanning ([#2218](https://github.com/huggingface/huggingface_hub/issues/2218) — open since April 2024)

hf-fetch-model can offer a simpler, repo-ID-based UX with age-based eviction and partial-download cleanup.

---

## Proposed features

### Tier 1 — Essential

#### `hf-fm cache delete <REPO_ID> [--yes]`

The most common operation: remove a specific cached model by its human-readable repo ID. Shows size before deleting, prompts for confirmation unless `--yes` is passed.

```
$ hf-fm cache delete EleutherAI/pythia-1.4b
  EleutherAI/pythia-1.4b  (2.80 GiB, 8 files)
  Delete? [y/N] y
  Deleted. Freed 2.80 GiB.
```

**Why not just `rm -rf`?** The HF cache uses symlinks and ref files. Naive deletion can leave orphaned refs or break other revisions of the same model. `cache delete` removes the entire `models--org--name/` directory cleanly.

**Implementation:** `cache::hf_cache_dir()` + `chunked::repo_folder_name()` to locate the directory, `cache_repo_usage()` for the size preview, `std::fs::remove_dir_all()` for deletion.

#### `hf-fm cache clean-partial`

Remove `.chunked.part` files and incomplete snapshots left by interrupted downloads. Safe and non-destructive to complete downloads.

```
$ hf-fm cache clean-partial
  Found 2 partial downloads:
    google/gemma-2-2b-it: model-00002-of-00002.safetensors.chunked.part  (1.30 GiB)
    meta-llama/Llama-3.2-1B: model.safetensors.chunked.part             (0.45 GiB)
  Clean? [y/N] y
  Removed 2 partial files. Freed 1.75 GiB.
```

**Implementation:** Walk the cache directory, identify `.chunked.part` files. The `has_partial` flag in `CachedModelSummary` already detects these at the repo level.

### Tier 2 — Quality of life

#### `hf-fm cache gc --older-than <DAYS>` / `--max-size <SIZE>`

Two eviction strategies — by age or by budget. Users think in either "what haven't I used recently?" or "how much space can I spare?". Inspired by Cargo's `cargo clean gc --max-download-size=1GiB` ([Rust Blog](https://blog.rust-lang.org/2023/12/11/cargo-cache-cleaning/)).

**Age-based:** remove models not accessed in N days.
```
$ hf-fm cache gc --older-than 30
  Will remove:
    EleutherAI/pythia-1.4b  (2.80 GiB, last accessed 45 days ago)
    RWKV/RWKV7-Goose-0.1B  (0.21 GiB, last accessed 62 days ago)
  Keep:
    google/gemma-2-2b-it    (5.10 GiB, accessed 2 days ago)
  Proceed? [y/N] y
  Removed 2 repos. Freed 3.01 GiB.
```

**Budget-based:** delete oldest repos until total cache size is under the target.
```
$ hf-fm cache gc --max-size 5GiB
  Cache is 9.31 GiB, target 5.00 GiB — need to free 4.31 GiB.
  Will remove (oldest first):
    RWKV/RWKV7-Goose-0.1B  (0.21 GiB, last accessed 62 days ago)
    EleutherAI/pythia-1.4b  (2.80 GiB, last accessed 45 days ago)
    google/gemma-scope-2b-pt-res  (1.20 GiB, last accessed 30 days ago)
  Proceed? [y/N] y
  Removed 3 repos. Freed 4.21 GiB. Cache now 5.10 GiB.
```

Both strategies can be combined: `--older-than 30 --max-size 20GiB` removes repos older than 30 days *and* trims further if still over budget.

**Flags:** `--yes` (skip prompt), `--except <REPO_ID>` (protect specific repos), `--dry-run` (preview only).

**"Last accessed" heuristic:** Use the most recent modification time among files in the snapshot directory. This is an approximation (the HF cache doesn't track access times explicitly) but matches how `huggingface-cli` determines staleness.

#### `hf-fm cache verify [REPO_ID]`

Re-verify SHA256 checksums of cached files against HF LFS metadata. Detailed design already exists in the [v0.10.0 roadmap](v0.10.0-roadmap.md). Non-destructive, requires network to fetch expected hashes.

### Tier 3 — Scripting and convenience

#### `hf-fm cache path <REPO_ID>`

Print the snapshot directory path for a cached model. Useful for scripting and shell integration.

```
$ hf-fm cache path google/gemma-2-2b-it
/home/user/.cache/huggingface/hub/models--google--gemma-2-2b-it/snapshots/abc1234def5678

$ cd $(hf-fm cache path google/gemma-2-2b-it)
```

**Implementation:** `hf_cache_dir()` + `repo_folder_name()` + `read_ref()` to resolve the snapshot path. Returns non-zero exit code if the repo is not cached.

**Limitation:** resolves the `main` ref only. Repos downloaded at a non-default revision (e.g., `--revision some-branch`) are not resolved. A future `--revision` flag will address this.

**Note:** `cache list` was considered as a separate command but dropped in favor of consolidating all cache visibility into `du` with progressive flags (`--age`, `--tree`). See the [du extensions roadmap](hf-fetch-model-du-extensions-roadmap.md) for details. One command to learn, fewer to remember.

---

## Subcommand grouping

Action commands group under a `cache` subcommand. Visibility stays in `du`:

```
# Seeing (du — one command, progressive flags)
hf-fm du                          # numbered list with partial markers
hf-fm du <N>                      # drill into Nth repo
hf-fm du --age                    # add last-access column
hf-fm du --tree                   # structural view

# Acting (cache — destructive operations)
hf-fm cache delete <REPO_ID|N>
hf-fm cache clean-partial
hf-fm cache gc --older-than 30
hf-fm cache gc --max-size 20GiB
hf-fm cache verify <REPO_ID>
hf-fm cache path <REPO_ID>
```

`du` for **seeing**, `cache` for **acting**. No `cache list` — `du` covers all visibility needs. Inspired by Docker's `docker system df` + `docker system prune` separation.

**Implementation note:** Clap supports nested subcommands via `#[command(subcommand)]` on an enum field. Add a `Cache` variant to `Commands` with its own `CacheCommands` enum.

---

## Relationship to v0.10.0 roadmap

The [v0.10.0 roadmap](v0.10.0-roadmap.md) covers `verify`, `clean` (with `--older-than`, `--repo`, `--all`, `--except`), and `du --tree`. This roadmap extends that vision with:

- **`cache delete`** — simpler single-repo deletion (v0.10.0's `clean --repo` covers this but `cache delete` is more discoverable)
- **`cache clean-partial`** — targeted partial-download cleanup (v0.10.0's `clean` removes entire repos, not individual partial files)
- **`cache gc --max-size`** — budget-based eviction (inspired by Cargo's `cargo clean gc --max-download-size`)
- **`cache path`** — scripting helper (not in v0.10.0)
- **`du` consolidation** — all cache visibility in `du` with `--age` and `--tree` flags, no separate `cache list`
- **Subcommand grouping** — `du` for seeing, `cache` for acting (inspired by Docker's `df` + `prune` separation)

These can be implemented incrementally across releases, starting with `cache delete` and `cache clean-partial` which address the most immediate pain.

---

## Release plan

Incremental delivery across patch and minor releases. Ship the highest-impact features first in small releases, reserve the minor bump for the more complex features that need the "last accessed" heuristic and network-based verification.

### v0.9.2 — CLI ergonomics (dogfooding) ✓

| Feature | Scope |
|---------|-------|
| Version in `--help` | `hf-fm --help` now shows the version number in the header |
| `--preset pth` | Filter preset for PyTorch `.bin` weight files (`pytorch_model*.bin`) |
| Glob in `download-file` | `hf-fm download-file org/model "pytorch_model-*.bin"` expands globs |
| `--flat` download flag | Copies files to flat `{output-dir}/{filename}` layout after download |

Addresses immediate friction from dogfooding. Ships fast, no architectural changes. **Shipped.**

### v0.9.3 — Immediate pain relief ✓

| Feature | Scope |
|---------|-------|
| `cache delete` | Single-repo deletion by repo ID or numeric index, confirmation prompt, `--yes` flag |
| `cache clean-partial` | Remove `.chunked.part` files from interrupted downloads, `--dry-run`, `--yes` |
| `du` numbered indexing | Add `#` column, accept `du <N>` for drill-down, `●` partial marker, dynamic column width |

Also shipped in v0.9.3 beyond the original plan: gated model pre-flight check, `du` cache path header, `candle_inspect` example, cache layout verification test. **Shipped.**

### v0.9.4 — Scripting and visibility ✓

| Feature | Scope |
|---------|-------|
| `cache path` | Print snapshot directory path for scripting |
| `du --age` | Add last-modified age column to `du` output (replaces the dropped `cache list`) |

Also shipped in v0.9.4 beyond the original plan: `--tag` search flag, binary name fix, em-dash legend, `--exact` help text, search cross-references, algorithmic fixes (targeted cache scans, BTreeSet dedup, filter-before-clone, TiB formatting). **Shipped.**

### v0.9.5 — Library hardening ✓

| Feature | Scope |
|---------|-------|
| Cache layout centralization | Extract all hf-hub cache path construction (`models--org--name`, `snapshots/`, `refs/`, `blobs/`) into a single `cache_layout.rs` module that delegates to `hf_hub::Repo::folder_name()`, `CacheRepo::pointer_path()`, etc. Replaces ~15 scattered `format!("models--{}", ...)` call sites across `chunked.rs`, `cache.rs`, `download.rs`, and `main.rs`. One file to audit when hf-hub bumps. |
| Watch-based progress channel | Add a `tokio::sync::watch::Receiver<ProgressEvent>` API alongside the existing `Arc<dyn Fn>` callback. Async GUI/TUI consumers can `.changed().await` on the receiver instead of bridging the callback into a channel themselves. The existing callback API stays unchanged (backward compatible). |

Also shipped in v0.9.5 beyond the original plan: 8 audit fixes (chunked download timeout, TCP connect timeout, Windows blob corruption, POSIX symlink TOCTOU race, inspect task cancellation, blocking I/O moved to `spawn_blocking`, CDN URL expiry detection with re-probe, temp file RAII cleanup), shared HTTP client for `list_repo_files_with_metadata`, `parse_header_json` zero-clone iteration, `check_disk_space` cache scan removal. **Shipped.**

### v0.9.6 — Inspect discoverability ✓ ✓

| Feature | Scope |
|---------|-------|
| Dynamic table column widths | All 12 CLI tables (`inspect`, `diff`, `list-files`, `status`, `du`, `search`, `list-families`, `discover`, `--dry-run`, shard summary, multi-file summary, cache status) compute widths from actual data instead of hardcoded values. Fixes misalignment for long tensor/file names (e.g., multimodal models with `model.vision_tower.encoder.layers.*.mlp.*` prefixes). |
| `inspect --dtypes` | Per-dtype summary (tensor count, params, bytes) instead of individual tensors. Composes with `--filter` for subset breakdowns. |
| `inspect --dtypes --json` | Compact JSON schema (`{ dtypes: [...], total_tensors, total_params }`) for cross-model scripting (e.g., "find all cached models with FP8 tensors"). |
| `inspect --limit N` | Truncates tensor list to first N entries (applied after `--filter`). Solves the "wall of JSON" problem; the `--json` output gains a `truncated: { shown, total }` field so consumers can detect incomplete output. Schema-identical to v0.9.5 when not truncated. |
| `inspect --tree` | Hierarchical view grouped by dotted namespace. Single-child chains merge into one line; numeric sibling groups with structurally-identical sub-trees collapse to `layers.[0..N]   (×K)` with the template shown once. Composes with `--filter` and `--json` (tagged-enum schema: `leaf` / `branch` / `ranged`). Conflicts with `--dtypes` and `--limit` (clap parse-time rejection). |
| Cargo + GitHub description | Updated to reflect inspect/diff scope, not just downloads ("Download, inspect, and compare HuggingFace models from Rust..."). |

**Theme: structural discovery.** The HuggingFace ecosystem has many tools for *aggregating* (param counts, dtype distributions) but few for *exploring* (where do these tensors live? what's the namespace structure?). The `--tree` view in particular surfaces architectural variation (e.g., Gemma 4's per-layer shape differences) that flat listings hide.

Closest prior art: [EricLBuehler/safetensors_explorer](https://github.com/EricLBuehler/safetensors_explorer) — interactive TUI for local files. `hf-fm inspect --tree` differs by being remote-capable (HTTP Range), printable (pasteable into bug reports/comments), explicitly range-collapsing, and integrated with the same toolchain as downloads.

Critical for answering candle ecosystem issues ([#3448](https://github.com/huggingface/candle/issues/3448), [#2875](https://github.com/huggingface/candle/issues/2875)) where users are stuck because they can't see the tensor structure.

### v0.9.7 — Inspect discoverability & newbie-friendly UX ✓

| Feature | Scope |
|---------|-------|
| `inspect --list` | New discovery flag: numbered `.safetensors` table (filename + size) with `Repo:` and `Rev: <commit-sha>` header, alphabetically sorted so shards order naturally. No header parsing. Footer tip advertises the short SHA to pass via `--revision` for reproducibility. Composes with `--cached` (lists local snapshot, immune to remote changes) and `--revision` (locks both `--list` and the follow-up `inspect <n>` to the same commit). |
| `inspect <repo> <n>` numeric index | Bare-integer filenames resolve against the alphabetically-sorted safetensors listing (1-based). Literal filenames unchanged. Transparency line `Resolving index 3 → <name> (repo rev: <short-sha>)` printed to stderr before the inspect proceeds, so users catch mismatches immediately. Out-of-range indices produce a clear error pointing at `--list`. |
| `inspect` clear error on unsupported file types | Dogfooding Gap 1 resolved: passing a non-safetensors file (e.g. `.npz`) now emits `hf-fm inspect supports .safetensors only (got .npz for <path>)` instead of the misleading `failed to parse header JSON: expected value at line 1 column 1`. Driven by a new `FetchError::UnsupportedInspectFormat { filename, extension }` variant; retry classification updated accordingly. |
| `--preset npz` | Dogfooding Gap 3 resolved: new `Preset::Npz` variant plus `Filter::npz()` builder helper. Matches `*.npz`, `*.npy`, `config.yaml`, `*.json`, `*.txt` — tuned to NumPy-based weight repos such as Google's GemmaScope transcoders. Wired into the default download command, `--dry-run`, `list-files`, and `warn_redundant_filters`. |
| Alphabetical `--help` command listing | `hf-fm --help` and `hf-fm cache --help` now list subcommands alphabetically at runtime (via `display_order` re-assignment in `main`). Adding a new command lands in the right place automatically regardless of enum declaration order — no reviewer discipline required. |
| `list-families` line wrapping + cache header | Each repo prints on its own line, indented under the family column (the single run-on line for large families like `llama` is gone). Output now starts with `Cache: <absolute path>`, matching the header style used by `du`. |
| `inspect --help` examples block | `after_help` footer on the `inspect` subcommand with four concrete invocations (inspect-all / --list / index / --tree) plus a note on index stability and `--revision` pinning. Highest-ROI newbie-facing change: visible the moment the user types `--help`. |
| `indicatif` bumped `0.17 → 0.18` | Zero source changes needed — every API we call (`MultiProgress`, `ProgressBar`, `ProgressStyle`) was stable across the bump. Concrete build-tree win: `hf-hub` already pulled in `indicatif 0.18`, so we were compiling it **twice**; now we compile it once. |
| `cargo update` patch bumps | Eleven semver-compatible updates (tokio, openssl, clap, clap_derive, hyper-rustls, typenum, webpki-roots, and others). Routine hygiene. |

**Theme: discoverability + cache visibility.** v0.9.6 shipped structural discovery *inside* a safetensors file (`--tree`, `--dtypes`); v0.9.7 extends the principle *outward* to the repo level — "what can I inspect in this repo?" answered by `--list`, "which cache am I looking at?" answered by the new `Cache:` header on `list-families`, "which commit am I picking from?" answered by `Rev:` on `inspect --list`. The pattern unifies as: **every discovery command announces its scope before showing results**, so the user never has to guess at provenance.

**New public APIs.** Two additions to the library surface, both narrow and documented:

- `hf_fetch_model::repo::list_repo_files_with_commit(repo_id, token, revision, client) → (Vec<RepoFile>, Option<String>)` — same HTTP call as `list_repo_files_with_metadata` but also returns the resolved commit SHA. The existing `list_repo_files_with_metadata` is now a thin wrapper over this, so the seven existing callers in the crate see no breaking change.
- `hf_fetch_model::inspect::list_cached_safetensors(repo_id, revision) → (Vec<(String, u64)>, Option<String>)` — cheap name-and-size enumeration of cached safetensors, paired with the snapshot's commit SHA. Does **not** parse headers (unlike `inspect_repo_safetensors_cached`). Type-aliased as `CachedSafetensorsListing`.

**Known narrow gap surfaced.** Building the `--revision` hardening for `inspect --list` revealed a pre-existing limitation of every `--cached` code path: `cache::read_ref` looks for `refs/<revision>` on disk, which exists for branches/tags (`main`, `v1.0.0`) but **not** for raw commit SHAs — SHAs live in `snapshots/`, not `refs/`. So `--cached --revision <full-sha>` currently prints `Rev: (unknown)` and an empty listing even when the snapshot directory exists on disk. Not a regression — every existing `--cached` path has this limitation; `--list` just made it newly *visible*. ~10-line fix in `cache.rs`, deserves its own PR with tests. Detailed analysis in [`docs/dogfooding-feedbacks/hf-fm-dogfooding.md`](../dogfooding-feedbacks/hf-fm-dogfooding.md) under "Known narrow gap uncovered".

### v0.9.8 — Download durability ✓

| Feature | Scope |
|---------|-------|
| `--timeout-per-file-secs`, `--timeout-total-secs` CLI flags | Plumbs the existing `FetchConfigBuilder::timeout_per_file` / `timeout_total` builder methods through to the CLI. The 300 s default in `download.rs` is unchanged when the flag is omitted; users with slow connections on multi-GiB files can now extend it (e.g. `--timeout-per-file-secs 1800`). Wired through the default download command, `download-file`, and the `download-file` glob path via a shared `apply_timeout_overrides` helper so the per-call-site plumbing is DRY. |
| Partial state preservation on transient interruption | Inverts the `TempFileGuard` policy in `chunked.rs` from "wipe-by-default, `commit()` to keep" to "keep-by-default, `mark_corrupt()` to wipe". The intent split: transient failures (timeout-induced future drop, Ctrl-C, panic, retryable chunk error) leave the `.chunked.part` on disk and survive into the next invocation; confirmed corruption (etag/total-size/schema mismatch) wipes inline. The v0.9.5 RAII intent — clean cleanup of `.chunked.part` on JoinSet abort — is preserved through `mark_corrupt()`. |
| Resume after interruption via `.chunked.part.state` sidecar | New `chunked_state.rs` module storing per-chunk completion offsets as JSON next to the partial. `prepare_or_resume_temp_file` reuses an existing `(.chunked.part, .chunked.part.state)` pair when its `(schema_version, etag, total_size, connections)` quadruple matches the current download — bytes already downloaded are kept and each chunk sends `Range: bytes=<start+completed>-<end>` to skip them. On any invariant mismatch, both files are removed and a fresh state is written. The sidecar is updated atomically (write-tmp + rename) every 16 MiB of per-chunk progress and removed by `finalize_chunked_download` after the blob rename. End-to-end verified on the real Gemma 4 multimodal repo (9.54 GiB) at the slow-connection regime where the v0.9.7 binary was unable to complete. |
| `cache clean-partial` sweeps the new sidecars | `PartialFile::sidecar_paths()` enumerates the `.chunked.part.state` and `.chunked.part.state.tmp` siblings; `run_cache_clean_partial` removes them best-effort alongside the main partial. Without this, the sweep would leave kilobyte-sized orphans. |

**Theme: download durability.** v0.9.5 hardened the TCP/HTTP layer (TCP connect timeout, CDN expiry re-probe, TempFileGuard RAII). v0.9.8 hardens the wall-clock layer above it: configurable per-file and total budgets, preserved partial state on interruption, and resumeable downloads across invocations. The user-visible contract becomes: *if you see bytes on disk, they survive — and the next invocation continues where you left off, as long as the upstream file has not changed*.

**Concrete unblock.** Resolves the slow-connection lockup discovered while answering candle [#3448](https://github.com/huggingface/candle/issues/3448) (Gemma 4): a 9.54 GiB safetensors file at ~7 MiB/s effective throughput is uncompletable under the v0.9.7 CLI's 300 s/file ceiling regardless of retries (each retry truncated the prior partial via `prepare_temp_file`'s `File::create()`). With v0.9.8, `hf-fm download-file google/gemma-4-E2B-it model.safetensors --timeout-per-file-secs 1800` succeeds in one continuous run; if interrupted, the next invocation resumes via the sidecar.

**Test surface.** 119 tests passing (was 117 in v0.9.7, +2 sidecar-paths unit tests, +13 in the new `chunked_state` module, +3 for the TempFileGuard inversion, +3 CLI tests for the new flags, balanced against the 3 existing chunked.rs tests). `clippy --features cli --all-targets -- -D warnings -W clippy::pedantic` is clean — pre-existing `too_many_lines` warnings on six orchestration functions (`run`, `run_download`, `run_diff`, `run_inspect_single`, `run_list_files`, `download_all_files_map`) annotated with `#[allow(clippy::too_many_lines)]` + EXPLICIT reason comments, framed as a deliberate Phase-1-scope decision rather than fragmented refactors of unrelated code paths.

### v0.10.0 — Cache maturity & first docs (in progress)

| Feature | Scope |
|---------|-------|
| `cache verify` ✓ | SHA256 re-verification against HF LFS metadata (requires network). Detailed design in [v0.10.0 roadmap](v0.10.0-roadmap.md). Streaming spinner progress per file (rotating `\| / - \\` ASCII bar via `indicatif`) so multi-GiB safetensors hashes give continuous liveness feedback rather than a long blank pause. |
| `cache gc` ✓ | Age-based (`--older-than`) and budget-based (`--max-size`) eviction, with `--except`, `--dry-run`, `--list-kept`. Active partial downloads (mtime within the last hour) are skipped to avoid racing with `hf-fm download`. |
| `du --tree` ✓ | Tree-view of cache directory structure with box-drawing characters. Reuses the visual style established by `inspect --tree` in v0.9.6 (same `├──`, `└──`, `│   ` connectors and dynamic column-width approach). Each cached repo renders as a branch (size + file count, optional `--age` column, partial-download marker) with its files as leaves sorted by size descending. Composes with `--age`; conflicts at clap parse-time with the positional `du <REPO>` form (the per-repo view is already covered there). |
| Cache fast-path correctness ✓ | `download_all_files_map` previously short-circuited to `Cached` whenever the snapshot directory contained any include-filter-matching file, leading to a misleading "Cached at:" message when only the small config files were on disk and `model.safetensors` was absent. The fast-path now runs *after* the remote file listing and verifies every filtered remote file resolves to a real path under the snapshot dir. Cost: one cheap HTTP listing per `hf-fm <repo>` call when the cache happens to be complete. Discovered while dogfooding v0.9.8; landed on `main` immediately so future `hf-fm <repo>` invocations are correct. |
| Pipe-eats-exit-code FAQ entry ✓ | Wrapping `hf-fm download-file ... 2>&1 \| tail -20` masks hf-fm's exit code with `tail`'s, hiding download failures. New FAQ entry under "Errors and unexpected output" explains the mechanic and gives copy-paste recipes for `${PIPESTATUS[0]}` (bash/zsh) and `$LASTEXITCODE` (PowerShell). Not a code bug — pure documentation — but worth naming because long downloads invite the `\| tail` reflex. |
| **First docs effort** ◐ | **First tutorial shipped: [Inspect before you download](../tutorials/inspect-before-downloading.md) ✓ — establishes `docs/tutorials/` and lands the inspect-without-downloading walkthrough using `zed-industries/zeta-2` as the running example, pinned to a specific SHA for reproducibility, with a closing pivot to bartowski's GGUF Q4_K_M for the "doesn't fit on a 5060 Ti" case. Second tutorial shipped with v0.10.5: [Clean up before your disk fills](../tutorials/clean-up-before-your-disk-fills.md) ✓ — the cache-management capstone of the v0.10 line (`du` → `status` → `cache delete` / `clean-partial` / `gc` / `verify` / `path`, framed as "`du` for seeing, `cache` for acting"), with exact outputs captured from the maintainer's real 592 GiB / 66-repo cache and a dry-run-first safety discipline replacing the SHA-pinning convention (the cache is machine-local, so outputs are illustrative rather than reproducible). First two case studies shipped with v0.10.5 ✓: [`docs/case-studies/`](../case-studies/) lands [per-layer shape variation in Gemma 4](../case-studies/gemma4-per-layer-shape-variation.md) (candle [#3448](https://github.com/huggingface/candle/issues/3448)) and [reconstructing an OOM from a crash log](../case-studies/qwen3-next-memory-forensics.md) (candle [#3530](https://github.com/huggingface/candle/issues/3530)) — written, as planned, *after* the threads settled, and deliberately honest about how far each got ("mitigated success": correct diagnosis posted, loop never closed by the reporter). Still pending: broader workflow tutorial (`search` → `inspect` → `download` → `cache` lifecycle); further case studies as more threads mature. Establishes the habit of shipping docs alongside features.** |

These are more complex than prior releases: verify needs network + checksum comparison, gc needs the last-accessed heuristic and interactive prompt safety, `du --tree` is a display feature that benefits from the `du --age` timestamps added in v0.9.4. The docs effort scopes to the new v0.10.0 cache features plus the first case studies (not a comprehensive rewrite of all existing docs). This is the project's coming-of-age release: where `hf-fetch-model` graduates from "useful tool with `--help`" to "documented, mature tool with narrative onboarding".

The cache fast-path correctness and pipe-FAQ ✓ items above are early increments toward v0.10.0 — UX bugs surfaced during v0.9.8 dogfooding, fixed on `main` immediately rather than waiting for a v0.9.9 patch release. They establish a small precedent: post-release dogfooding gaps land on the next-minor's branch, not the current-patch's. With `cache verify`, `cache gc`, and `du --tree` all marked ✓, the v0.10.0 feature work is complete; only the **First docs effort** remains before the version bump.

### v0.10.1 — `inspect --check-gpu` (hypomnesis adoption) ✓

| Feature | Scope |
|---------|-------|
| `inspect <repo> [FILE] --check-gpu [N]` ✓ | Adds a GPU-fit verdict to `inspect`: model weight size compared against free VRAM on device `N` (default 0). Works on both per-file (`inspect <repo> file.safetensors --check-gpu`) and whole-repo (`inspect <repo> --check-gpu`, forces shard aggregation so the verdict reflects the precise sum of tensor byte-lens across every shard, not the looser file-size proxy). Uses the **unfiltered** model totals (so `--filter` / `--limit` only affect the printed tensor table). On systems with no NVIDIA GPU detected, an out-of-range device index, or where neither NVML nor DXGI is usable, the verdict line reports the failure verbatim and the command still exits 0 — `--check-gpu` is informational, never a gate. |
| `--json` composition ✓ | `gpu_check` JSON object added to the existing per-file schema, the `--tree --json` schema, and the `--dtypes --json` schema (each gated by `#[serde(skip_serializing_if = "Option::is_none")]` so non-`--check-gpu` JSON output stays byte-identical to v0.10.0). The repo-level plain `--json` schema switches from a `Vec<(filename, header)>` array to `{"files": [...], "gpu_check": {...}}` when `--check-gpu` is passed (the array schema is preserved when `--check-gpu` is absent). |
| `hypomnesis = "0.2"` dependency ✓ | Bumped from the originally-planned `"0.1"` to the current crates.io tip; 0.2.0 was released after the v0.10.1 roadmap line was written and is API-additive (`device_info` / `device_count` unchanged). hf-fm v0.10.1 is hypomnesis's **first external consumer** — concrete dogfooding observations captured in [`docs/dogfooding-feedbacks/hypomnesis-adoption.md`](../dogfooding-feedbacks/hypomnesis-adoption.md). |
| `format_size` extracted to `src/format.rs` ✓ | The byte-formatter that has lived in `src/bin/main.rs` since v0.9.4 moves to a binary-internal module (via `#[path = "../format.rs"] mod format;`) so the new `src/gpu_check.rs` verdict renderer can reuse it. Five new unit tests cover the four bucket transitions (B / KiB / MiB / GiB / TiB). No public library API change. |
| Tutorial update ✓ | Tutorial §6 of [Inspect before you download](../tutorials/inspect-before-downloading.md) gains a real `--check-gpu` walkthrough against zeta-2 on an RTX 5060 Ti (verdict: `✗ short by 1.77 GiB` — exact numbers vary run-to-run with other GPU processes, the ✗ is stable). §7's "manual math" paragraph is compressed to a one-liner that points at the verdict already shown in §6. The tutorial's STYLE CONVENTIONS §4 prescribed this change in advance; v0.10.1 closes that forward reference. |

Sample output:

```
$ hf-fm inspect google/gemma-4-E2B-it model.safetensors --check-gpu

  Model weights:  9.54 GiB  (BF16, 5.12B params)
  GPU 0:          NVIDIA GeForce RTX 5060 Ti — 16.0 GiB VRAM
                  free: 14.2 GiB, used: 1.8 GiB
  Fit:            ✓ 4.66 GiB headroom for weights + KV cache + runtime

  Note: reports weights only. Large-context inference typically needs ~1.3–1.5×
  weight size for KV cache and activations.
```

Validates the `hypomnesis` API surface against a real consumer before `candle-mi` migrates in `hypomnesis` Phase 3 (candle-mi v0.2). Implementation-light on the hf-fm side: read the device info, format the verdict alongside the existing inspect output. The hard work — Windows DXGI per-process VRAM, NVML `u64::MAX` sentinel handling, `nvidia-smi` fallback — lives in `hypomnesis` and is already battle-tested code ported from candle-mi.

**Status:** shipped. `hypomnesis 0.2.0` (the current tip; the originally-planned 0.1.0 was bumped because 0.2 is API-additive over 0.1 and the upstream brief moved on). hf-fm v0.10.1 is the proof-of-concept consumer named in the [hypomnesis brief](https://github.com/mi-for-the-rust-of-us/hypomnesis/blob/main/docs/hypomnesis-brief.md) under *First consumer*. Concrete adoption feedback for the upstream maintainer (us) is captured in [`docs/dogfooding-feedbacks/hypomnesis-adoption.md`](../dogfooding-feedbacks/hypomnesis-adoption.md).

### v0.10.2 — GGUF inspect (cached) + anamnesis dep + hypomnesis 0.2.1 adoption

| Feature | Scope |
|---------|-------|
| `inspect <repo> file.gguf --cached` | Parse GGUF metadata block from locally-cached files. Implementation delegates to `anamnesis::parse_gguf(path).inspect()` — anamnesis is the format-knowledge crate; hf-fm is the HTTP/cache substrate. |
| `--tree` for GGUF | Same hierarchical view, applied to GGUF tensor names. |
| `--dtypes` for GGUF | Same per-dtype summary, applied to GGUF tensors (which use a different dtype encoding than safetensors — needs a small mapping layer). |
| `anamnesis = "0.4.5"` dependency | First adoption of [anamnesis](https://crates.io/crates/anamnesis) — a framework-agnostic Rust crate for parsing tensor formats and dequantising quantised weights. Pulled in here because anamnesis already has a battle-tested GGUF parser; v0.10.3 then extends the dep across the other formats with no further library work. |
| `hypomnesis 0.2 → 0.2.1` + `name_or_unknown()` adoption + `test-helpers` dev-feature | Cashes in the [hypomnesis-adoption.md](../dogfooding-feedbacks/hypomnesis-adoption.md) dogfooding report. Bumps the runtime dep to 0.2.1, replaces the inline `dev.name.as_deref().unwrap_or("unknown GPU")` at [src/gpu_check.rs:200](../../src/gpu_check.rs#L200) with the upstream convenience, and adds `hypomnesis = { version = "0.2.1", features = ["test-helpers"] }` under `[dev-dependencies]` so the `GpuDeviceInfo::builder()` becomes available to tests without leaking into the runtime binary. Writes the two fit-path / miss-path JSON unit tests that the comment block at [src/gpu_check.rs:475-482](../../src/gpu_check.rs#L475-L482) currently defers to manual smoke testing. **Pulled forward from v0.10.4** so the v0.10.1 hypomnesis adoption loop closes in the same patch that opens the anamnesis adoption loop. |
| `diff --dtypes` flag | Side-by-side per-dtype histograms for two repos plus a Δ row showing per-dtype byte/tensor deltas. Refactors `inspect --dtypes`'s aggregator into a shared helper, then renders two columns + a delta column. Composes with `--filter` (histogram aggregates over filtered tensors) and `--summary` (`--dtypes` replaces the per-tensor body; `--dtypes --summary` prints histogram + one-line totals). `--json` gains a `dtype_histograms: { a, b }` field alongside the existing per-tensor diff. **Direct enabler for the candle #3530 p2 reply** — if/when @sempervictus shares the crashing 80B repo and the working 35B sibling, this flag lands the side-by-side dtype evidence that distinguishes "scaled sibling, allocator-side bug" from "architectural variant" in one screenshot. Context: [docs/issues/candle-3530-p1.md](../issues/candle-3530-p1.md). |
| `diff --json` byte-count enrichment + jq recipe | Adds `byte_count: u64` to `DiffTensorSide` ([src/bin/main.rs:3507](../../src/bin/main.rs#L3507)) so a downstream analyzer can sum bytes per pattern bucket from the existing `diff --json` output. Documents a `jq` recipe in [docs/FAQ.md](../FAQ.md) collapsing `model.layers.{N}.*` into one bucket per pattern with a count and a summed byte total. **JSON-first by design**: the recipe is the structured-analysis hook for layer-index collapse; baking a `--collapse` flag into the tool waits on real-world cases informing the right heuristic (numeric-segment abstraction? template grouping? expert-routing-aware?). One-line struct change + a doc paragraph; the bake-in is deferred to v0.11 once two or three real cases land. |

Closes the format-coverage gap with `safetensors_explorer` for cached files. Lower lift than full remote support — local file reading only, leverages existing tree/dtypes infrastructure from v0.9.6. The dominant audience here is `llama.cpp` users who already have GGUF files in their HF cache.

**The dep enters here, not in v0.10.3.** v0.10.2 *needs* a GGUF parser to ship the cached-inspect feature; anamnesis already has one. Bringing it in at v0.10.2 gates v0.10.3's three-format extension on a single, focused dependency commit.

**Ecosystem-adoption release.** Hf-fm's two adjacent co-developed libraries — hypomnesis (GPU substrate, dep since v0.10.1) and anamnesis (format substrate, *new* dep here) — both land properly in one stroke. The release also ships the candle #3530 reply enabler (`diff --dtypes`) and opens the JSON-first analysis hook for future case studies.

**Commit order on the v0.10.2 work branch, smallest to largest, smallest-risk to highest-risk:**

1. **hypomnesis 0.2.1 bump** — `Cargo.toml` runtime + dev-deps lines, [src/gpu_check.rs:200](../../src/gpu_check.rs#L200) call-site swap, two unblocked fit/miss JSON unit tests replacing the deferred-tests comment block. ~15 LOC + tests. Zero new dispatch paths.
2. **`diff` enhancements** — refactor `inspect --dtypes` aggregator into a shared helper; add `--dtypes` flag to `diff` with side-by-side rendering and the `dtype_histograms` JSON field; add `byte_count` to `DiffTensorSide`. ~80 LOC + tests. Additive flag, no behavior change on default `diff`.
3. **jq recipe in [docs/FAQ.md](../FAQ.md)** — a new entry under the Discovery section: "How do I compare two HuggingFace models structurally?" pointing at `diff` / `diff --dtypes` / `diff --json | jq …`. Doc-only.
4. **anamnesis 0.4.5 adoption + GGUF inspect cached + `--tree` / `--dtypes` for GGUF** — new dep, new format, new dispatch path, dtype-mapping layer, adversarial-input caps. The bulk of the release.

The order is insurance — commits 1–3 are small, contained, and ship the candle #3530 enabler. If commit 4 hits an unforeseen GGUF / adversarial-input snag, v0.10.2 can still ship with only commits 1–3 and the GGUF work moves to v0.10.3 without renumbering or backing out.

### v0.10.3 — Cached-file format coverage via anamnesis + GGUF render polish

| Feature | Scope |
|---------|-------|
| `inspect <repo> file.npz --cached` | Parse `.npz` archive metadata via `anamnesis::inspect_npz(path)`. Tensor list, dtypes, shapes — uniform with the other three formats. |
| `inspect <repo> file.pth --cached` | Parse `.pth` (PyTorch state_dict) metadata via `anamnesis::parse_pth(path).inspect()`. Tensor list, dtypes, shapes. |
| Safetensors parser dedup | Replace hf-fm's in-tree JSON header parser with `anamnesis::parse_safetensors_header(&bytes)` on the cache-hit path. hf-fm continues to fetch the bytes; anamnesis owns the format knowledge. |
| Format-aware error message | Lift the `FetchError::UnsupportedInspectFormat` rejection introduced in v0.9.7: `inspect` now dispatches by extension across all four formats (`.safetensors` / `.npz` / `.pth` / `.gguf`) for cached files. |
| Quant-scheme display | `inspect` output gains a `Format: <QuantScheme>` line (FP8 / GPTQ INT4 g=128 / AWQ / BnB-NF4 / etc.) and a "Dequantised: X GB" line, both pulled from `anamnesis::InspectInfo`. |
| `--tree` for GGUF | Extend [`print_tree_summary`](../../src/bin/main.rs) to accept GGUF tensor lists. The renderer is already format-agnostic (it takes `&[TensorInfo]`), so the work is mostly verification: GGUF tensor names use `blk.<N>.<part>` layout instead of safetensors' `model.layers.<N>.<part>`, and the numeric-sibling collapse (`[0..N]`) should already work because it's regex-based. Deferred from v0.10.2 commit 4c after smoke-testing showed it's purely a render-path verification problem, not a parser problem. |
| `--dtypes` for GGUF | Extend [`print_dtype_summary`](../../src/bin/main.rs) for GGUF tensors. Needs a small **dtype-mapping layer** because GGUF dtype names (`Q2_K`, `IQ1_S`, `IQ2_XXS`, `Q4_K_M`, `IQ4_NL`, etc.) don't have entries in `TensorInfo::dtype_bytes()` (which only knows `BOOL` / `U8` / `F16` / `BF16` / etc.). Two paths: (a) extend `dtype_bytes` to handle GGUF block-quant types by recognising the `Q*_*` / `IQ*_*` prefixes and looking up byte sizes from an `anamnesis::parse::gguf::GgufType::type_size()` table; or (b) bypass `dtype_bytes` for the GGUF path and use the per-tensor `byte_len` directly (already populated from anamnesis at parse time, so summing-per-dtype just walks the existing data). Option (b) is the right move — it preserves `dtype_bytes` as a "pure-element-size" helper for plain dtypes and avoids cross-format pollution. The aggregator gets an alternate code path keyed off the format flag. |
| GGUF render polish (3 cosmetic fixes from v0.10.2 commit 4b) | The render path was designed for safetensors's narrow metadata shape and shows three rough edges on GGUF that v0.10.2 documented but deferred: (a) the `Header:` line prints `0 B (JSON), <total> total` because the "(JSON)" suffix is hardcoded — for GGUF, drop the suffix and the leading `0 B`, leaving just `Header: <total> total`; (b) the one-line comma-separated `Metadata:` rendering struggles with 30+ GGUF keys — switch to tabular when keys > 6, sorted/grouped by namespace prefix (`general.` / `<arch>.` / `tokenizer.` / `quantize.`); (c) `tokenizer.chat_template` values are multi-line Jinja templates that wrap awkwardly inline — combined with (b)'s tabular fix, long values get their own indented block automatically. All three live in the same renderer code; bundling them with the `--tree` / `--dtypes` work keeps the GGUF-rendering touch coherent. |

**Theme: cashing in the anamnesis dep, finishing GGUF rendering.** v0.10.2 introduced `anamnesis 0.4.5` as a dependency (the GGUF parser) and shipped basic `inspect <repo> file.gguf --cached` in [commit 4b](../../CHANGELOG.md); v0.10.3 extends that adoption to the other three formats, retires hf-fm's duplicated safetensors header parser, **and finishes the GGUF rendering work deferred from v0.10.2** — `--tree` and `--dtypes` support plus the three cosmetic fixes against the safetensors-flavoured renderer. **No new HTTP work**; mostly dispatch wiring + render-path enhancements. The format-agnostic rename of `SafetensorsHeaderInfo` (a misleading name once the type covers all four formats) lands here too — breaking change is acceptable because the field shape stays identical; consumers just update the type name.

After v0.10.3, `hf-fm inspect <repo> <any-tensor-file> --cached` works uniformly across all four tensor formats anamnesis supports, with all rendering flags (`--list`, `--filter`, `--limit`, `--tree`, `--dtypes`, `--json`) honoured across every format. Sets the stage for v0.11, where the same four formats become inspectable *remotely* via HTTP Range.

**Commit order on the v0.10.3 work branch, smallest to largest, smallest-risk to highest-risk:**

The eight feature-table items above land in three phases. Each phase is independently shippable as v0.10.3 — if a later phase stalls, the remainder defers to v0.10.4 without renumbering or backing out.

**Phase A — Finish v0.10.2-deferred GGUF rendering (no new format scope):**

1. **GGUF render polish (3 cosmetic fixes from v0.10.2 commit 4b)** — pure render-path changes: drop the `(JSON)` suffix + leading `0 B` from the `Header:` line for GGUF; switch the one-line comma-separated `Metadata:` to a tabular block (sorted/grouped by namespace prefix) when keys > 6; render `tokenizer.chat_template`'s multi-line Jinja value as an indented block automatically via the tabular fix. All three live in the same renderer code; bundling preserves coherence. ~50 LOC, no new dispatch paths.

2. **`--tree` for GGUF** — verification + tests that [`print_tree_summary`](../../src/bin/main.rs) handles GGUF's `blk.<N>.<part>` naming the same way it handles safetensors's `model.layers.<N>.<part>`. The numeric-sibling collapse is regex-based and should work as-is. ~10 LOC + fixture-driven tests.

3. **`--dtypes` for GGUF** — the dtype-mapping layer (option (b) per the feature table above: bypass `dtype_bytes` for GGUF and use per-tensor `byte_len` already populated by anamnesis at parse time). [`print_dtype_summary`](../../src/bin/main.rs)'s aggregator gains a format-keyed alternate code path. ~40 LOC + tests.

**Phase B — Extend anamnesis adoption across the remaining three formats:**

4. **Safetensors parser dedup (cache-hit path)** — replace hf-fm's in-tree JSON header parser with `anamnesis::parse_safetensors_header(&bytes)`. Pure refactor — same in/out behavior, existing safetensors fixtures verify identical output. The bespoke remote-inspect `fetch_header_bytes` path stays (retired in v0.11.1). ~30 LOC net negative.

5. **NPZ cached inspect** — new `.npz` dispatch via `anamnesis::inspect_npz(path)`. Anamnesis's NPZ primitive is already shipped in v0.4.3 (the originally-motivating GemmaScope case). New test fixture needed. ~40 LOC + fixture + tests.

6. **PTH cached inspect** — new `.pth` dispatch via `anamnesis::parse_pth(path).inspect()`. PTH parsing is anamnesis's most complex format (pickle VM, adversarial-input caps), but at hf-fm's layer it is just one more dispatch arm. New test fixture needed. ~40 LOC + fixture + tests. **Highest-risk commit** because anamnesis's PTH coverage is the newest of the four — real-world `.pth` files may stress the parser in ways NPZ / GGUF have not.

7. **Format-aware error wording** — lift the `FetchError::UnsupportedInspectFormat` Display message (and the inline dispatch's error path) so the supported set is named explicitly: `.safetensors` / `.npz` / `.pth` / `.gguf` for cached files. Trivial wording-only change; ~5 LOC. Naturally lands after commits 5 + 6 so the wording matches what is actually implemented.

**Phase C — User-facing polish:**

8. **Quant-scheme display** — `inspect` output gains the `Format: <QuantScheme>` and `Dequantised: X GB` lines, both pulled from `anamnesis::InspectInfo`. Benefits from all four formats being inspectable so the field renders uniformly. ~30 LOC.

**Rescue path** (insurance — commits 1–3 ship the deferred v0.10.2 promise on their own):

- If only Phase A lands cleanly: ship v0.10.3 as "GGUF rendering completion". Phases B + C defer to v0.10.4. The GGUF work was the chief deferred-from-v0.10.2 commitment and stands alone.
- If commit 6 (PTH) hits anamnesis-side friction: ship 1–5 + 7 (re-scoped to name only the three formats actually supported in this release) as v0.10.3. PTH + Phase C defer to v0.10.4.
- If commit 8 (quant-scheme) hits unexpected `InspectInfo` API friction: ship 1–7 as v0.10.3 (full four-format `--cached` coverage minus the polish line). Quant-scheme defers to v0.10.4.

### v0.10.4 — `--check-gpu` follow-ups (KV-cache & hybrid-Mamba budgeting)

| Feature | Scope |
|---------|-------|
| `inspect --check-gpu --context N` (transformer KV) | KV-cache budgeting for standard transformer architectures. Computes KV bytes from the model's `num_key_value_heads × head_dim × dtype_bytes × 2 (K+V) × num_hidden_layers × context` against the user-supplied context length, adds it to the weight bytes, and reports a *real* fit verdict instead of the v0.10.1 "weights only" disclaimer. Reads `config.json` from cache / API for the architectural parameters (already on the cache-first path used by `inspect`); falls back to a clear error when the config is missing or doesn't expose the GQA-related keys. Replaces the v0.10.1 closing note (`Note: reports weights only…`) with a `KV cache @ ctx=N: X.YZ GiB` line and a precise `Total: W + KV = X.YZ GiB` rollup. |
| `inspect --check-gpu --context N` (hybrid Mamba + attention) | Same flag, hybrid-architecture branch. When `config.json` flags a hybrid model (Qwen3-Next, Nemotron-H, Jamba family — detected via `model_type` / `architectures` / the presence of Mamba-specific keys like `mamba_d_state`), the budget includes **both** the KV bytes for the attention layers (as above, but counting only `num_attention_layers`, not all layers) **and** the SSM/Mamba state bytes (`mamba_d_state × hidden_size × mamba_expand × num_ssm_layers × dtype_bytes`, approximated per the model's specific SSM variant). Output adds a `Mamba state: X.YZ GiB` line alongside `KV cache: X.YZ GiB` and rolls into `Total: W + KV + Mamba = X.YZ GiB`. **Direct response to the [candle #3530](../issues/candle-3530-p2.md) investigation**: that case identified the bug locus as a KV-allocator cap on Spark / SM121 that doesn't grow into available UMA pages, but only *after* establishing that the model + KV + Mamba state + runtime accounted cleanly for the observed memory pressure. Letting users predict KV + Mamba budgets *before* launching vllm-rs / candle would catch this class of crash at design time instead of inference time. |
| `inspect <repo>` discoverability hint (no FILE) | A bare `inspect <repo>` with no rendering flag resolves to the per-file rollup ([`print_multi_file_summary`](../../src/bin/main.rs)), which prints only `File / Tensors / Params` columns plus the `N files, N tensors, … params` summary — no tensor names, and no nudge toward the per-tensor views that *do* exist (`--tree`, `--dtypes`, a literal `<filename>`, or the v0.9.7 numeric index). Add a one-line footer hint after the summary pointing at those, special-cased for the common single-`.safetensors` repo where the rollup is least informative (one row, a param count, and nothing else). Pure render-path addition; no new dispatch path. **Dogfooding origin:** the mdlm-owt `inspect` session (2026-05-29) — the user landed on the bare rollup (`131 tensors, 169.6M params`), saw no tensor names, and had to already know to append `--tree` or a filename to get per-tensor detail. |
| `inspect` repo-level `Source:` label accuracy | The network repo-inspect path hardcodes `Source: mixed` ([src/bin/main.rs:5643](../../src/bin/main.rs#L5643)) regardless of provenance: the per-file source returned by `inspect_repo_safetensors` is discarded at the `.map(\|(name, info, _source)\| (name, info))` site ([src/bin/main.rs:5624](../../src/bin/main.rs#L5624)), so `mixed` is a constant masquerading as computed state — it prints even when every file was range-fetched remotely. Thread the discarded `_source` through and compute the label honestly: `cached` (all local), `remote` (all range-fetched), or `mixed (N cached, M remote)` for a genuine split. Brings the repo-level header into line with the per-file `inspect`, whose `cached` / `remote (2 HTTP requests)` label ([src/bin/main.rs:5351-5355](../../src/bin/main.rs#L5351)) is already accurate. **Dogfooding origin:** same mdlm-owt session — `Source: mixed` read as opaque, and investigation confirmed it is not even derived from the actual cached/remote mix. |

*(The `GpuDeviceInfo::name_or_unknown()` adoption originally scheduled here was pulled forward to v0.10.2 — see that section.)*

**Theme: extending `--check-gpu` with hybrid-aware memory budgeting.** v0.10.1 shipped single-device, weights-only `--check-gpu`; v0.10.4 spends the hypomnesis dependency on the two features users will ask for once they have used `--check-gpu` on real boxes: transformer KV budgeting at a user-supplied context length, and hybrid-Mamba state budgeting for the Qwen3-Next / Nemotron-H / Jamba class of models. The hybrid branch is motivated by the [candle #3530](../issues/candle-3530-p2.md) case study: predicting the KV + Mamba memory budget *before* a long-context launch is the diagnostic that would have surfaced sempervictus's KV-pool exhaustion at design time. Lands after the anamnesis-driven v0.10.2 / v0.10.3 patches because both KV-cache branches want the same config-aware infrastructure those patches are building (the cache-first `config.json` read in particular).

**Dogfooding polish (secondary thread).** Alongside the `--check-gpu` budgeting work, v0.10.4 picks up two small `inspect`-output fixes surfaced by the mdlm-owt dogfooding session (2026-05-29, full report in [`docs/dogfooding-feedbacks/hf-fm-dogfooding-mdlm-owt-session.md`](../dogfooding-feedbacks/hf-fm-dogfooding-mdlm-owt-session.md)): a discoverability hint on the bare `inspect <repo>` rollup, and an honest repo-level `Source:` label to replace the hardcoded `mixed`. Both are render-path-only, ship independently of the GPU work, and can land first as low-risk warm-up commits if the KV / Mamba branches need more time. The third finding from that session — a `cat`-style stdout view for small text files — is **not** added here: it is already the v0.11.5 `peek` feature (below), which this session independently corroborates.

**Out of scope for v0.10.4 (still deferred):** Multi-GPU `--check-gpu all` and the multi-context "fit profile" sweep — both lifted into v0.15.0 below, where they ship together as the *"matrix verdicts"* family; AMD ROCm support (waits on hypomnesis's `rocm-smi` backend, planned in hypomnesis 0.3); Apple Metal (likewise, future hypomnesis backend); `--print-arch` flag surfacing the full `config.json` architectural-parameters block (one for users who want to do the KV / Mamba math by hand or sanity-check hf-fm's numbers — natural v0.10.5 follow-on once the cache-first config read lands); `diff-config <REPO_A> <REPO_B>` for architectural comparison between scaled-sibling pairs (originally "v0.11 scope," never revisited — now tracked in v0.12.0's backlog-cleaning phase). All are reasonable later-release extensions.

**Addendum (found during v0.11.4 testing, 2026-08-18):** this section (and the `[0.10.4]` CHANGELOG entry) named "Jamba" as a hybrid-Mamba family the four `config.json` signals above were meant to cover — but Jamba's real config was apparently never checked against them. Its actual convention, `attn_layer_offset` + `attn_layer_period` (attention at layer `offset`, then every `period`-th layer after), matches none of the four, so every real Jamba checkpoint silently fell through to the standard formula and had its KV cache overcounted 8× (all layers instead of the true attention-only count) with no warning — since v0.10.4, invisible until tested against a real Jamba checkpoint. Fixed as a fifth `classify_hybrid_layers` signal; see `[Unreleased] → Fixed` in `CHANGELOG.md` for the full diagnosis and live-verification numbers.

### v0.10.5 — `inspect --pick` (interactive file selection) ✓

| Feature | Scope |
|---------|-------|
| `inspect <repo> [FILE] --pick` ✓ | Interactive numbered picker for `inspect`'s file argument. With no positional, lists every supported tensor file in the repo (`.safetensors` / `.gguf` / `.npz` / `.pth` — multi-format from day one, inheriting v0.10.3's dispatcher). With a positional substring, narrows the listing first: if exactly one file matches, auto-runs against that file (printing `Resolving to: <name>` on stderr for transparency); if several match, prints a numbered table and prompts for selection. Composes with every existing rendering flag (`--dtypes`, `--tree`, `--filter`, `--limit`, `--check-gpu`, `--json`). Conflicts with `--list` at clap parse time — `--list` is the non-interactive form of the same listing, combining them is incoherent. |
| TTY safety + cancellation ✓ | Pre-flight check on `stdin.is_terminal() && stderr.is_terminal()` (stdout intentionally not checked — the prompt goes to stderr, so `hf-fm inspect ... --pick > out.json` works correctly with the picker on the terminal and JSON to the file). Non-interactive contexts (CI logs, piped stdin, captured stderr) get a clear error pointing at the existing `--list` + numeric-index workflow. Ctrl-C exits with the standard interrupt code; Ctrl-D / empty input bails with `cancelled — no file picked` and a non-zero exit code. Invalid input (`"foo"`, out-of-range integer, zero) loops the prompt without crashing. |
| FAQ entry ✓ | The *Discovery — finding what to inspect or download* section in [`docs/FAQ.md`](../FAQ.md) gains a third sub-question on file selection: *"A repo has many `.safetensors` files — can I pick one interactively?"* — pointing at `--pick` alongside the v0.9.7 `--list` + numeric-index path. The two coexist: power users continue running `inspect <repo> --list` then `inspect <repo> 3`; impatient users (and the maintainer) reach for `--pick`. |
| `--timeout-total-secs` hard wall-clock enforcement (dogfooding fix) ✓ | Surfaced 2026-06-12 while staging interrupted downloads for the cache tutorial: the overall budget was only a between-files check and was ignored entirely by `download-file`, so a single dominant file ran to `--timeout-per-file-secs` (300 s). Both paths now bound the in-flight download by the total budget (`timeout_at` deadline / `bound_by_total_timeout`); effective cap is `min(per-file, remaining-total)`. Verified live; three `start_paused` virtual-time tests. |
| `inspect` gated-repo diagnosis on 401/403 (dogfooding fix) ✓ | Surfaced 2026-06-12 while provisioning the Goodfire geometric-calculator replication: `inspect meta-llama/Llama-3.1-8B --check-gpu` died with the raw `Range request for model-00002-of-00004.safetensors returned status 403 Forbidden`, although `download` has had a gated pre-flight since v0.9.3 — and `list-files` *deepens* the trap because the Hub serves gated repos' metadata (sizes, SHA256s) publicly, so everything looks accessible until the first content byte. Fix: on a `returned status 401/403` inspect error, one best-effort `fetch_model_card` probe; if the repo is gated, the raw error becomes a `FetchError::Auth` with the license URL and token guidance (no-token vs token-rejected wording, the latter noting that each gated family is licensed separately — a Llama 3.2 grant does not cover Llama 3.1). Binary-side only; probe failures fall back to the original error. Verified live against the originating repo. Sibling fix in the same release: `diff` issues the same Range requests against two repos — each side's fetch is wrapped separately with the shared helper (`enrich_gated_content_error`), so the diagnosis names exactly which repo is gated. |
| `status` per-file partial attribution (dogfooding fix) ✓ | Surfaced mid-download of `microsoft/Phi-3.5-mini-instruct` ([report](../dogfooding-feedbacks/hf-fm-dogfooding-status-partial-misattribution.md), 2026-06-10): `repo_status`'s `else if has_any_partial` arm is repo-level, so during any active download every absent file prints `Partial` with the *same* size (the first `.chunked.part` found by `find_partial_blob_size`), and preset-`Excluded` / genuinely-`Missing` files are swallowed by the short-circuit before their arms are reached. Fix: a **per-file** lookup keyed on `RepoFile.sha256` → `blobs/<sha256>.chunked.part` (the data is already in hand — the chunked path writes `<etag=sha256>.chunked.part`), falling through to the existing `Excluded` / `Missing` arms when a file has no chunk of its own. Reporting-only (the transfer finalizes correctly); blast radius is the `status` display, **not** the `du` GC, which keys off the separate repo-level `CachedModelSummary.has_partial` flag and stays correct — so `repo_has_partial` stays in place. |

Sample interactive session:

```
$ hf-fm inspect little-lake-studios/demoncore-flux demonCORE --pick --dtypes
Multiple .safetensors files match "demonCORE" in little-lake-studios/demoncore-flux:
  1  transformer/demonCORESFWNSFW_fluxV12.safetensors  15.40 GiB
  2  transformer/demonCORESFWNSFW_fluxV13.safetensors  15.40 GiB
  3  transformer/demonCORENSFW_fluxV11.safetensors     15.40 GiB
Pick [1..3]: 2
Resolving to transformer/demonCORESFWNSFW_fluxV13.safetensors

  Dtype    Tensors       Params       Size
  F8_E4M3      948       16.53B  15.40 GiB
  ...
```

**Theme: discovery UX for the long-filename case.** v0.9.7 added `--list` + numeric-index resolution for the same problem, but at the cost of a two-step workflow. `--pick` collapses that to one keystroke for unique matches and one numeric choice for ambiguous ones — and inherits format coverage from v0.10.3's multi-format dispatcher, so the picker works uniformly across `.safetensors`, `.gguf`, `.npz`, and `.pth` from its first release. No new library API, no new dependencies — `std::io::IsTerminal` is already in scope from other CLI paths, and the candidate-narrowing logic reuses the listing helper introduced in v0.9.7. ~80 LOC in `src/bin/main.rs`; candidate-narrowing is pure and unit-testable; the prompt loop itself gets a manual smoke test per shell.

**Concrete dogfooding origin.** Surfaced from the typed-the-full-filename pain documented in candle [#3448](https://github.com/huggingface/candle/issues/3448) (gemma-4-E2B-it's `model.safetensors` typed in full to inspect `--filter embed`) and candle [#2875](https://github.com/huggingface/candle/issues/2875) (demoncore-flux's `transformer/demonCORESFWNSFW_fluxV13.safetensors` — 50 characters of exact filename to get the dtype histogram). The fix is mechanical once you've felt the pain twice.

**Out of scope for v0.10.5 (deferred):**

- **Shell tab completion** (clap_complete-generated bash / zsh / fish / PowerShell scripts with a dynamic callback into `hf-fm inspect <repo> --list`). Native TAB behavior would be nicer than typing a substring, but each shell needs its own integration, dynamic completions on TAB feel slow when they trigger an HTTP listing, and the cross-shell maintenance burden is minor-release scope, not patch. Revisit for v0.11 if user demand surfaces.
- **Multi-selection.** One file per `inspect` invocation, same as today. Users who want all files run `inspect <repo>` (aggregated); users who want a subset can run the command twice. Multi-selection would force the rendering pipeline to handle a `Vec<picked>` instead of a single filename — a deeper refactor that exceeds the patch's UX-only ambition.
- **Fuzzy matching beyond substring** (Levenshtein, prefix-completion via lookahead, etc.). Substring is the cheapest contract that says what the user means: *"the filename contains these characters"*. Stronger matchers expand the surface for "did you mean" confusion that the explicit picker already solves.

**Status: shipped (all four table rows).** One design decision went beyond the table: rather than giving `--pick` a private multi-format listing, the **whole listing universe was unified** — `inspect --list` and the v0.9.7 numeric index now also cover `.safetensors` / `.gguf` / `.npz` / `.pth`, so `#N` means the same file in `--list`, `inspect <repo> <n>`, and the picker (one additive library helper, `inspect::list_cached_tensor_files`, plus the shared `is_supported_tensor_file` predicate). Two further contracts fixed at implementation time: under `--pick` the positional is **always** a substring (never a numeric index — the picker is the selection mechanism), and the substring match is **case-insensitive**.

### v0.10.6 — Dogfooding polish & onboarding ✓

| Feature | Scope |
|---------|-------|
| README onboarding: intention-based tutorial callout ✓ | The above-the-fold "New to hf-fm?" callout pointed only at the inspect tutorial; the v0.10.5 cache tutorial existed but lived solely in the Documentation table, so a newcomer hitting the top of the README never saw it. Reworked into a two-bullet **"I want to…"** intention list — *"I want to know which model to download"* → [Inspect before you download](../tutorials/inspect-before-downloading.md), *"I want to manage the models on my disk"* → [Clean up before your disk fills](../tutorials/clean-up-before-your-disk-fills.md) — lifecycle-ordered (choose → manage), with the FAQ / CLI-reference pointers kept below. Both tutorials now surface at the same tier. Doc-only; [README.md:24](../../README.md#L24). Intention-list framing was chosen over a skill-level split (the commands are different *jobs*, not beginner-vs-advanced) and held at two bullets to match the two shipped tutorials, leaving an obvious slot for a future "downloading efficiently" line. |
| Filtered repo-level `inspect` lists matched tensor names (dogfooding fix) ✓ | `hf-fm inspect <repo> --filter X` with no `FILE` and no aggregation flag prints only a per-**file** match *count*, never the matched tensor names — so the common "what's in block N?" question takes a second command against a specific shard. Both repo-rollup renderers will list the matched names when `filter.is_some()`: [`print_shard_index_summary`](../../src/bin/main.rs) reads them straight from `index.weight_map` ([src/inspect.rs:253](../../src/inspect.rs#L253)) with **no header reads** (the loop at [src/bin/main.rs:6493-6502](../../src/bin/main.rs#L6493) already binds each name, then discards it for a counter), and [`print_multi_file_summary`](../../src/bin/main.rs#L6695) lists them from the `info.tensors` it already walks. Names only — shapes / dtypes / sizes still need header reads, so the per-file `Hint:` stays. Report: [`inspect-filtered-repo-level-names.md`](../dogfooding-feedbacks/inspect-filtered-repo-level-names.md) Symptom 1. |
| `--json` honored on the shard-index fast path (dogfooding fix) ✓ | Contract bug: on a **sharded** repo, `inspect <repo> --filter X --json` (no aggregation flag) returns early through `print_shard_index_summary` — which takes no `json` parameter — and **silently prints the human rollup instead of JSON** ([src/bin/main.rs:5917-5923](../../src/bin/main.rs#L5917-L5923) returns before the `if json` branch), breaking any `jq` pipeline. `--json` must always emit JSON: thread `json` into the shard path and emit a JSON shard-summary (`{ files: [...], weight_map_matches: [...] }`) built from the index, preserving the no-header-read cheapness. Narrow scope (sharded repo + `--filter` / no-`FILE` + no aggregation) is why it survived to now; higher severity than Symptom 1 because it fails *silently*. Report: same doc, Symptom 2. |
| Case-insensitive `inspect` / `diff` `--filter` ✓ | v0.10.5 made `--pick`'s substring matching case-insensitive, but `--filter` everywhere is still case-sensitive `name.contains(pattern)` ([src/bin/main.rs:6495](../../src/bin/main.rs#L6495) plus ~7 sibling call sites in inspect/diff), so `--filter "Layers.0"` silently matches nothing for a user who internalised the `--pick` contract. Centralize into one `matches_filter` helper and align `--filter` to the same case-insensitive substring contract. **Behavior change** — it only *widens* matches, so it is vanishingly unlikely to break a consumer; flagged under CHANGELOG `Changed`. Rides the names-listing edit, which already touches these functions. |
| Unified per-tensor-detail hint wording ✓ | The two repo-rollup renderers print materially different nudges for the same situation: the terse `Hint: use hf-fm inspect <repo> <filename> for per-tensor detail` ([src/bin/main.rs:6548](../../src/bin/main.rs#L6548)) vs the richer "this rollup hides tensor names — run … `--tree` (or `--dtypes`)" ([src/bin/main.rs:6786](../../src/bin/main.rs#L6786)). Unify on the richer wording so a sharded vs non-sharded repo gives the same-quality hint. Lands in the same edit as the names-listing fix. |
| `list-files` pluralization fix ✓ | `run_list_files`'s summary footer hardcodes the word `files`, so a single-match repo prints `1 files, 3.68 GiB total` ([src/bin/main.rs:7111](../../src/bin/main.rs#L7111), [:7115](../../src/bin/main.rs#L7115)) — the lone holdout among the binary's rollups, every other of which already routes through the `pluralize()` helper two screens up in the same file. Two-line fix; no test asserts the current string. |
| `FetchError::Auth` doc-comment corrected ✓ | The variant's rustdoc still says *"Reserved for future use… auth failures surface as `FetchError::Api`"* ([src/error.rs:35-37](../../src/error.rs#L35)), but `lib.rs` actively constructs `Auth` for gated-repo scenarios ([src/lib.rs:277](../../src/lib.rs#L277), [:299](../../src/lib.rs#L299)) and `retry.rs:106` treats it as a real, non-retryable variant. Stale public-API doc that misleads library consumers (candle-mi, anamnesis) into thinking they cannot pattern-match on `Auth`, and contradicts [src/lib.rs:214](../../src/lib.rs#L214) which documents the gated path correctly. Replace with the actual gated-repo semantics (no token, or token rejected on 401/403). Doc-comment only. |
| Doc clarifications ✓ | Cheap correctness sweep across the reference docs: (a) document `--filter` as case-**in**sensitive (clap help [src/bin/main.rs:444](../../src/bin/main.rs#L444) and [cli-reference.md](../cli-reference.md)) — done with the case-insensitive filter change; (b) add the `du` `●` partial-marker legend to [cli-reference.md](../cli-reference.md) (it is legended in the README but was absent from the reference — `--show-cached`'s `✓`/`✗` glyphs were already documented there); (c) narrow the README `status` row's "complete / partial / missing / excluded" wording to note that four-state vocabulary is the per-repo `status <REPO_ID>` view — the all-repos table prints only `ok` / `PARTIAL` ([src/bin/main.rs:2334](../../src/bin/main.rs#L2334)). |
| `anamnesis` `0.6.5` → `0.6.7` (security) ✓ | Picks up anamnesis Phase 6.11 (pickle-VM) + 6.12 (vendored-ZIP) parser hardening, which protects hf-fm's `inspect --cached` PTH / NPZ paths — the `inspect_pth_cached` / `inspect_npz_cached` parsers hand untrusted on-disk files to anamnesis on every cached inspect. Inert for hf-fm's metadata-only usage (it never calls `remember` / dequant); the `inspect_cached_*` integration suite passes unchanged. 6.12 also drops the external `zip` crate (anamnesis now vendors ZIP handling), trimming four transitive deps (`zip`, `arbitrary`, `crossbeam-utils`, `derive_arbitrary`). Continues the v0.10 supply-chain-hygiene theme; this is the bump flagged as pending after v0.10.5. |

**Theme: dogfooding polish & onboarding.** No new feature surface — v0.10.6 is a grab-bag patch of small UX and correctness fixes, most surfaced by dogfooding, bundled because they are individually trivial and collectively raise the floor. The spine is the **`inspect --filter` repo-level** pair (names listed + `--json` honored), which closes the one genuine contract bug (silent non-JSON) the v0.10 line shipped; the case-insensitive `--filter` alignment and the hint-wording unification ride the same renderer edits. Around it sit two one-edit correctness fixes (the `1 files` pluralization, the `FetchError::Auth` doc-comment), the intention-based README onboarding callout, and a doc-clarification sweep. Everything is additive except the case-insensitive `--filter` widening, flagged under CHANGELOG `Changed`.

These items were surfaced by a thorough three-axis project assessment (docs/UX, code-quality, CLI-ergonomics) run 2026-06-14, which confirmed the codebase carries essentially no tech debt (zero TODO/FIXME markers, SPDX headers complete, all binary `unwrap`/`expect` confined to `#[cfg(test)]`) — so the patch is deliberately small and high-confidence. Larger ideas the assessment raised but deferred as minor-release-shaped: `list-files --json` / `du --json` (`--json` coverage parity), `diff --limit` (parity with `inspect --limit`), `download-file --dry-run`, and a "reclaimed bytes" totals line on `cache gc` / `cache delete`.

**Commit order (smallest / lowest-risk first):**

1. **README onboarding callout** ✓ — doc-only, already on `main`.
2. **`list-files` pluralization** — 2-line `pluralize()` swap.
3. **`FetchError::Auth` doc-comment** — rustdoc-only public-API correctness.
4. **Doc clarifications** — reference-doc legends + `status` cell scoping.
5. **`inspect --filter` names + `--json` + case-insensitive + unified hint** — the one code-heavy commit, all within the two rollup renderers; lands with new unit tests (matched-names listing for both the shard-index and multi-file paths, the JSON shard-summary shape, and case-insensitive matching).

### v0.10.7 — CLI parity & scriptability (shipped 2026-06-21, closes the v0.10 line)

| Feature | Scope |
|---------|-------|
| ✅ `list-files --json` | `list-files` carries the richest scriptable payload in the tool (filename, size, SHA256, cache status) yet is the **only** "list remote facts" command with no `--json`, while `inspect` / `diff` / `info` all have it — so the natural pre-download scripting hook (size budgeting, checksum-manifest generation) currently forces parsing of the aligned human table. Add `--json` to [`Commands::ListFiles`](../../src/bin/main.rs#L488) and its handler; the row data is already collected, so the work is serialising the existing per-file struct. Binary-side only. |
| ✅ `du --json` + `status --json` | The two cache-introspection commands most likely to feed cron / CI — *"am I over budget?"* (`du`) and *"is this repo complete?"* (`status`) — print only human tables, while the adjacent `cache verify` is already documented as CI-composable. Add `--json` to [`Commands::Du`](../../src/bin/main.rs#L357) ([`run_du`](../../src/bin/main.rs#L2396) / [`run_du_repo`](../../src/bin/main.rs#L2493)) and [`Commands::Status`](../../src/bin/main.rs#L299) ([`run_status_all`](../../src/bin/main.rs#L2311) / [`run_status`](../../src/bin/main.rs#L6793)). The per-repo size / file-count struct ([`RepoDiskUsage`](../../src/bin/main.rs#L2600)) and the per-file `FileStatus` already hold everything the JSON needs; the work is serialisation, not new computation. Shipped together so the two never re-create the parity gap that motivated this release. Binary-side only. |
| ✅ `diff --limit N` | `diff` prints the **entire** only-A / only-B / differ bodies with no cap ([`run_diff`](../../src/bin/main.rs#L3791) section loops at [src/bin/main.rs:3904-3957](../../src/bin/main.rs#L3904)) — hundreds of rows on the README's own scaled-sibling example (`gpt-oss-20b` vs `120b`). `inspect` already solved exactly this with `--limit`; `diff`'s per-tensor body is the conspicuous sibling missing it. Add `--limit N` to [`Commands::Diff`](../../src/bin/main.rs#L320), applied per-section after `--filter`, and carry the same `truncated: { shown, total }` field into `diff --json` that `inspect --json` gained in v0.9.6 so consumers detect incomplete output. Additive. |
| ✅ `download-file --dry-run` | [cli-reference.md:470](../cli-reference.md) explicitly notes `download-file` does **not** take `--dry-run`, unlike the default `download` command — so for a glob (`"pytorch_model-*.bin"`) the user cannot preview which files / how many bytes will be pulled before committing the transfer. Add `--dry-run` to [`Commands::DownloadFile`](../../src/bin/main.rs#L244) and route [`run_download_file`](../../src/bin/main.rs#L1391) / the glob path [`run_download_file_glob`](../../src/bin/main.rs#L1507) to the existing [`run_dry_run`](../../src/bin/main.rs#L1256) per-file to-download renderer instead of downloading. Reuses the default command's dry-run table verbatim — parity of the safety flag, not new rendering. Additive. |
| ❌ ~~Reclaimed-bytes totals line on `cache gc` / `cache delete`~~ **(dropped — not a real gap)** | Investigation found the accounting already exists: `run_cache_gc` prints `Removed N repos. Freed X.` (and the dry-run preview prints `Cache: A → B (free X)`), and `run_cache_delete` prints `Deleted. Freed X.`. The original premise ("mutation handlers print per-repo removals with no rollup") was stale, so this item was dropped rather than restyle existing output to a different word. |

**Theme: CLI parity & scriptability — and the v0.10 line's closer.** Where v0.10.6 raised the floor with polish and one contract-bug fix, v0.10.7 makes the **surface uniform**: every item closes a gap where a flag exists on one command but is conspicuously absent on a sibling (`--json` on `list-files` / `du` / `status`, `--limit` on `diff`, `--dry-run` on `download-file`), plus a totals-row consistency fix on the `cache` mutations. The throughline is *scripts should not have to special-case which command supports what* — the read commands (`list-files`, `du`, `status`, `diff`) all become `jq`-pipeable, and the action commands (`download-file`, `cache gc/delete`) all gain the preview / accounting their siblings already have. This is deliberately the last v0.10.x patch: it spends the release on consistency rather than new reach, so the v0.10 line ends with a uniform CLI before v0.11 pivots to remote inspection.

**No new public library API.** All six additions are binary-side only — new `--json` paths serialise structs that already exist (`RepoDiskUsage`, `FileStatus`, the `list-files` row, the diff sides), `--limit` / `--dry-run` reuse existing renderers, and the reclaimed-bytes line reads the existing plan total. candle-mi and anamnesis are untouched, keeping the patch cleanly additive.

**Scope note.** This is a *working* patch — roughly five ~half-day items rather than v0.10.6's hours — but it stays patch-appropriate by the project's cadence (the v0.9.x patches routinely added whole flags), and the binary-only blast radius keeps the risk low.

**Commit order (smallest / lowest-risk first) — status as of 2026-06-21:**

1. ❌ ~~**Reclaimed-bytes totals line**~~ — **dropped**: the accounting already exists (see the struck row above), so this was a non-gap, not work.
2. ✅ **`download-file --dry-run`** (`373963d`) — synthesises a `filter=[filename]` config and reuses `run_dry_run`'s table via an extracted `render_download_plan` helper; tailored header, explicit-miss errors / glob-miss exits 0.
3. ✅ **`list-files --json`** (`6cbba39`) — serialises the per-file row + a typed `FileCacheState` enum (glyph for humans, word for JSON); shipped ahead of `diff --limit` (swapped 3↔4 for strict risk-ascending).
4. ✅ **`diff --limit N`** (`1149d3e`) — per-section `.take(N)` after `--filter`, summary keeps true counts, `truncated {only_a,only_b,differ}` (each `{shown,total}`) in `--json`.
5. ✅ **`du --json` + `status --json`** (`21551b4`) — `du`: flat, `--tree` (nested files per repo), and `<repo>` drill-down; `status`: all-repos + per-repo (per-file `state`). Shared `emit_json` / `system_time_to_unix` / `file_status_json_fields` helpers. **(closes the v0.10 line)**

**Bonus (not originally planned):**
- ✅ **`test(json)`** (`c1c4d9b`) — replaced the smoke/substring `--json` assertions (and the absent `diff`/`info` ones) with real `serde_json`-parse-based schema + invariant tests across every `--json` output; added `serde_json` to dev-dependencies. Surfaced while building item 2's tests.
- ✅ **`refactor(json)`** (`d2db0df`) — cross-item consistency pass: unified the four items' JSON printers on `emit_json`, restored `run_list_files`' doc summary (lost in item 2), and fixed a publish-blocking rustdoc link (`download_plan`) caught by `cargo doc -D warnings`.

**Status: 4 of 4 features shipped (1 dropped as a non-gap); the v0.10 `--json` parity set is complete. Pending before tagging v0.10.7: rename CHANGELOG `[Unreleased]` → `[0.10.7]`, bump `Cargo.toml`/`Cargo.lock`.**

Each commit is independently shippable: if a later one stalls, the remainder still constitutes a coherent parity release and the holdout defers to a follow-up without renumbering.

---

The v0.11 minor is dedicated to **remote inspection**. v0.11.0 builds an `HttpRangeReader: Read + Seek` adapter once over `reqwest` Range requests; each subsequent patch wires one more tensor format through the same adapter. anamnesis owns format knowledge; hf-fm owns HTTP plumbing. Format order is risk-ascending: NPZ (anamnesis primitive already shipped in v0.4.3) → safetensors (anamnesis primitive already shipped in v0.4.4, pure hf-fm wiring, retires the bespoke parser) → GGUF (medium library work, the originally-promised v0.11.0 feature) → PTH (largest library work, lowest demand), with v0.11.3 pausing for edition-2024 and dependency hygiene in between. v0.11.5 then generalises the substrate **beyond the tensor-format matrix** — `peek` reuses `HttpRangeReader` for arbitrary small text / config / `.gz`-compressed sidecar files (`config.yaml`, `README.md`, `index.json.gz`), with no anamnesis dispatch.

### v0.11.0 — Remote inspect framework + NPZ remote ✓

| Feature | Scope |
|---------|-------|
| `HttpRangeReader: Read + Seek` adapter ✓ | New [`src/http_range.rs`](../../src/http_range.rs) module on top of `reqwest` Range requests: 64 KiB tail prefetch (the ZIP EOCD scan + central directory cost one request), 4 KiB read-ahead coalescing, cached extents never re-fetched, `reqwest` errors translated into `std::io::Error` with the typed `FetchError` recoverable afterwards (`take_last_error` — keeps the gated-repo 401/403 diagnosis alive through anamnesis). Beyond the planned scope: **hard safety budgets** (256 requests / 32 MiB per reader, overridable via `with_limits`) so an adversarial archive can never degenerate into a full download, per-response validation (206-only with the body unread on a 200, `Content-Range` match, streamed body cap, cross-request `ETag` consistency), and a transport-agnostic `RangeReader<F: RangeFetcher>` split so the buffering/budget/`Seek` logic is fully unit-tested offline (15 tests, incl. an end-to-end where `anamnesis::inspect_npz_from_reader` parses a hand-built stored-entry NPZ through the reader). The reusable substrate for every subsequent remote-inspect format. |
| `inspect <repo> file.npz` (no `--cached`) ✓ | NPZ dispatch wired to `anamnesis::inspect_npz_from_reader(&mut reader)` on a `spawn_blocking` thread (public API stays async; the reader bridges via `Handle::block_on`). Live-verified against the motivating GemmaScope case: a 72.04 MiB uncached `embedding/width_4k/average_l0_111/params.npz` inspected in **6 range requests / 136.0 KiB fetched**, reported honestly on the `Source:` line (`remote (6 range requests, 136.0 KiB fetched)` — new `RangeStats` type). Cache-first like safetensors; every rendering flag (`--tree` / `--dtypes` / `--filter` / `--limit` / `--json` / `--check-gpu`) and the `--list` / numeric-index / `--pick` flows compose unchanged. |
| Bespoke `fetch_header_bytes` retained ✓ | hf-fm's existing safetensors remote-inspect path stays on its bespoke two-Range-request implementation (`Source: remote (2 HTTP requests)` label unchanged). v0.11.1 retires it. |

**Why NPZ first.** The anamnesis primitive is the only one already shipped — v0.11.0's risk concentrates on the new adapter (the genuinely new piece). NPZ also closes the original candle-mi GemmaScope dogfooding loop that motivated anamnesis's v0.4.3 work: the v0.11.0 ship makes that real end-to-end.

**Status: shipped.** One design decision was overturned by reality mid-implementation: the plan was *probe once, then issue all range requests directly against the signed CDN URL with a token-free client*. The first live run 403'd on every range — **Xet-backed repos sign each CDN URL for the exact `Range` header that minted it** (a `ByteRange`/`ExpectedHeader` condition inside the signed-URL policy), so a URL minted by the `bytes=0-0` probe can never serve any other range. The fix is the pattern the bespoke safetensors path has used all along: each range request targets the HF `/resolve` URL and follows the redirect to a freshly-signed CDN URL (`reqwest` strips `Authorization` on the cross-host redirect, so the token still never reaches the CDN). The fetcher *shrank* — stored CDN URL, `X-Amz-Expires` tracking, and the one-shot re-probe are all unnecessary under per-request re-resolution. **Follow-up confirmed and fixed in-release:** the chunked *download* path stored `RangeInfo::cdn_url` from its `bytes=0-0` probe and issued every chunk request against it — live-tested against the same Xet repo (forced via `--chunk-threshold-mib 10`), **all chunks 403'd with no fallback**: chunked downloads of Xet-backed files ≥ the 100 MiB default threshold were hard-broken. Fixed the same way as inspect (chunk requests re-resolve through `/resolve`, one fresh signature per chunk), removing the now-moot v0.9.5 `X-Amz-Expires` pre-check / re-probe machinery in the same stroke; the failing command then completed at full multi-connection speed (72.04 MiB, 4 connections, 6.0 s, SHA256-verified). Recent large downloads had succeeded only because those repos were not yet Xet-migrated. Also shipped: anamnesis `0.6.7 → 0.6.9`, hypomnesis `0.2.3 → 0.2.5` (spilling detection; verdict-side adoption deferred), and the `.gguf` / `.pth` remote rejection now names each format's actual release (v0.11.2 / v0.11.3).

### v0.11.1 — Remote safetensors via anamnesis ✓

| Feature | Scope |
|---------|-------|
| Retire hf-fm's bespoke `fetch_header_bytes` ✓ | Feed `HttpRangeReader` (v0.11.0, already `Read + Seek`) directly into `anamnesis::parse_safetensors_header_from_reader<R: Read>` — the two types are already compatible, no adapter needed. Deletes hf-fm's manual two-Range-request fetch (length prefix + header bytes) and its hand-rolled JSON parsing entirely; `src/inspect.rs`'s `fetch_header_bytes` goes away. |
| `Header:` line polish for NPZ / PTH ✓ | Cosmetic nit spotted during v0.11.0 dogfooding: remote **and** cached NPZ print `Header: 0 B (JSON), <total> total` — the `0 B (JSON)` prefix is a safetensors-ism (v0.10.3's render polish dropped it for GGUF only). Extend the same fix to NPZ / PTH: these formats have no discrete header, so render just `Header: <total> total` (or relabel the line `Size:`). Render-path only, ~10 LOC in `format_header_line`. |

**No anamnesis library work required.** The plan originally called for a new ~30 LOC reader-based primitive in anamnesis; `parse_safetensors_header_from_reader<R: Read>` turns out to have already shipped in anamnesis 0.4.4 (2026-05-02), months before this phase — hf-fm's existing `anamnesis = "0.6.9"` dependency already includes it. This phase is now pure hf-fm-side wiring: smaller than originally scoped, and safe to do immediately since it depends on nothing beyond what's already in tree.

**User-facing:** no behavioural change on safetensors — `hf-fm inspect <repo> file.safetensors` works identically; NPZ / PTH lose a misleading `0 B (JSON)` prefix. **Architecturally:** single source of truth for safetensors layout — remote and cached paths both go through the same anamnesis primitive. The duplicated parser is gone.

**Status: shipped.** Landed exactly as scoped above, plus one API consequence discovered during implementation: `inspect::inspect_safetensors`'s return type grew a third `Option<RangeStats>` tuple element (matching `inspect_npz`'s v0.11.0 shape) so the `Source:` line could report honest transfer stats instead of the old hardcoded `remote (2 HTTP requests)` string — verified safe (no downstream consumer calls the function directly). The cache-hit and remote paths were further unified behind a new private `safetensors_header_to_info` mapping so quant detection (`Format:`/`Size:` lines) now works identically whether the file came from cache or network — previously cached-only. Live-verified against real repos, not just synthetic tests: `hf-internal-testing/tiny-random-gpt2` reads as `Source: remote (4 range requests, 8.0 KiB fetched)` (2 of those are the substrate's fixed one-time access probe, shared with every format on this reader; the rest fetch the length prefix and header, one or two depending on header size relative to the reader's 4 KiB read-ahead window), and the NPZ/PTH `Header:` fix was confirmed live against a cached `google/gemma-scope-2b-pt-res` `.npz`.

### v0.11.2 — Remote GGUF inspect ✓

| Feature | Scope |
|---------|-------|
| `parse_gguf_front_matter_from_reader<R: Read + Seek>` (anamnesis library work) ✓ | Not the originally-scoped `Read + Seek` refactor — that had already shipped in anamnesis 0.4.5 as `inspect_gguf_from_reader` (see "Design detour" below). Instead: a new public `GgufFrontMatter` type + `parse_gguf_front_matter_from_reader(_with_limits)` pair, exposing the full per-tensor list and metadata table (not just the aggregate summary) over any `Read + Seek` source, via the same internal `read_gguf_structure` core. Adversarial-input guards from the existing parser (caps on tensor count, KV count, string length, array length, nesting depth, dimension count, element product) carry over unchanged — no new parsing logic. Shipped as anamnesis `0.7.1`. |
| `inspect <repo> file.gguf` (no `--cached`) ✓ | GGUF dispatch wired through `HttpRangeReader` (`inspect::inspect_gguf`, mirroring `inspect_npz` / `inspect_safetensors`'s cache-first shape). `inspect_gguf_cached` and the new remote path share one `gguf_front_matter_to_header_info` mapping function. |

**The originally-promised v0.11.0 feature, now landing on a battle-tested adapter.** A 2 GiB quantised GGUF inspectable in a few range requests fetching the front-loaded metadata block + tensor info table — no weight data downloaded.

**Design detour: summary-only vs. full parity.** Investigation found the roadmap's assumed anamnesis work (refactoring `parse_gguf`'s cursor off `memmap2::Mmap`) had already shipped in anamnesis 0.4.5, well before the pinned `0.6.9`, as `inspect_gguf_from_reader<R: Read + Seek> -> GgufInspectInfo`. But `GgufInspectInfo` is deliberately summary-only (version/arch/tensor_count/total_bytes/distinct-dtypes/alignment) — no per-tensor name/shape/offset list, unlike `NpzInspectInfo` / `SafetensorsHeader` (remote NPZ/safetensors, both full tensor tables) and unlike `ParsedGguf` (cached GGUF). Wiring remote GGUF on top of it alone would have made `--tree` / `--dtypes` / `--filter` / the per-tensor listing silently degrade for GGUF specifically — the one format not at parity with its cached and sibling-remote counterparts. Asked the user; decided on full parity. anamnesis's `read_gguf_structure` internal core already computed everything needed (full tensor-info table + metadata, without touching tensor data) — it just hadn't been exposed publicly in that shape, so the fix was a small, additive anamnesis API surface, not new parsing logic. Shipped as anamnesis `0.7.1` (its Phase 7.1); the separately-drafted GGUF-reader dequant parallelisation it displaced remains queued untouched in anamnesis's `ROADMAP.md`, renumbered to Phase 7.2 / `v0.7.2`.

**Status: shipped.** `inspect::inspect_gguf` follows `inspect_npz` / `inspect_safetensors`'s exact shape: cache-first via `resolve_cached_path`, then `HttpRangeReader::open` + `spawn_blocking` running `anamnesis::parse_gguf_front_matter_from_reader` on the reader, with the typed transport error preferred over the parse error on failure (keeps the gated-repo 401/403 diagnosis alive). `run_inspect_single`'s remote-rejection gate now only covers `.pth`; the `.gguf` half of the old combined rejection test (`tests/cli.rs`) was removed and the PTH half kept (renamed `inspect_remote_pth_errors_names_its_release`). Verified offline (no live-network integration test in `cargo test`, matching the existing NPZ/safetensors precedent): a new `src/http_range.rs` unit test (`gguf_front_matter_over_range_reader_reads_metadata_not_data`) hand-builds a minimal 2-tensor synthetic GGUF with a 600 KiB dummy data section and confirms the front-matter parse completes in **exactly 1 range request, 64 KiB fetched** — well under a quarter of the payload, and bounded by the reader's internal 64 KiB `BufReader` capacity rather than the file size. **Live-verified against a real repo** (manual smoke test, not a `cargo test` target): `bartowski/SmolLM2-135M-Instruct-GGUF`'s uncached `SmolLM2-135M-Instruct-IQ3_XS.gguf` (84.12 MiB, 272 tensors, `Q3`/`Q4`/`Q8`-mixed quantization) reads as `Source: remote (30 range requests, 1.75 MiB fetched)` (1.75 MiB of 84.12 MiB, 2% of the file), with `--tree` (namespace-collapsed `blk.[0..29].` view) and `--dtypes` (per-dtype histogram: `IQ4_NL`/`F32`/`IQ3_S`/`Q8_0`) both rendering identically to the cached path, confirming full tensor-table parity end to end. On the anamnesis side: 5 new unit tests (`front_matter_from_reader_*`, mirroring the existing `inspect_from_reader_*` family), a new `fuzz_gguf_front_matter` target, and a new `bench_gguf_front_matter` CodSpeed benchmark alongside the existing `bench_gguf_inspect` (same synthetic fixture) — guarding the full-tensor-list path against a regression the summary-only benchmark wouldn't catch.

### v0.11.3 — Edition 2024 & dependency hygiene ✓

| Feature | Scope |
|---------|-------|
| Rust edition 2021 → 2024 ✓ | hf-fm was the last of the three co-developed crates still on 2021 (anamnesis and hypomnesis were already on 2024). The full `rust-2024-compatibility` lint group surfaced exactly one category — 19 `tail_expr_drop_order` sites, every one a `while let Some(x) = <expr>.await` loop or async-fn tail, none holding a lock or guard across the changed drop point. The one real work item was **28** `clippy::collapsible_if` sites collapsed into let-chains (a prior audit's "16" was the lib-only count; the true split is 16 lib / 11 binary / 1 test). `cargo fmt` also applied the 2024 style edition, which usefully corrected the indentation of several trailing `// BORROW:` / `// INDEX:` annotation comments. |
| `hypomnesis` feature-union fix ✓ | hf-fm declared `hypomnesis` bare, and **hypomnesis 0.2.8 made `cli` a default feature**; Cargo unions features graph-wide, so hf-fm was force-enabling `clap` + `ctrlc` for every consumer and **overriding candle-mi's own opt-out**. Latent rather than new — `^0.2.5` already admitted 0.2.9 and only the lockfile held it back. Fixed with `default-features = false` plus an explicit GPU-source feature list on both the runtime and dev-dependency entries. Library build 196 → 180 crates. |
| `hf-hub` 0.5 → 1.0, `reqwest` 0.12 → 0.13 ✓ | `hf-hub` 1.0 reached stable on crates.io, which was the standing precondition for the deferred `reqwest` bump (1.0 requires `reqwest ^0.13`, so they move together). A port, not a bump: 19 compile errors — `hf_hub::api::tokio` gone, `(owner, name)` addressing, `bon` builders, one collapsed `HFError`, `siblings` now `Option<Vec<_>>`, and the revision moved off the repo handle onto each call (absorbed by the new `repo::ModelRepo`). Breaking for `FetchError::Api`'s inner type and the four functions taking a repo handle; candle-mi uses none of them. |
| MSRV 1.88 → 1.91 ✓ | A consequence of `hf-hub` 1.0's mandatory `hf-xet` dependency — and a lesson: **`cargo`'s MSRV check under-reports the real floor**. Cargo saw only declared `rust-version` fields (1.89, via `konst ^0.4` / `redb ^3.1`), but `xet-core-structures` declares none and calls `str::floor_char_boundary`, stable since 1.91, so 1.89 and 1.90 fail with an unpredicted `E0658`. The floor was established by **bisection** (1.90 fails, 1.91 passes); the CI lane's comment records the method. |
| `anamnesis` 0.7.1 → 0.7.3 + dep sweep ✓ | Phases 7.2 / 7.3 upstream, neither touching an API hf-fm calls. Plus 119 semver-compatible transitive updates. |

**Theme: paying down the substrate before the last format lands.** No user-facing features. This release exists because three separate pieces of housekeeping all came due at once — the edition, a real supply-chain defect leaking a CLI-only feature into downstream consumers, and the `hf-hub` 1.0 stable release finally unblocking the `reqwest` 0.13 bump that had been deferred since 2026-05-19. Doing them together, before the remote-PTH work, keeps the v0.11.4 diff about PTH rather than about dependencies. Verified beyond the suite with a cold-cache live download, a forced 4-connection chunked download, and a remote Range inspect confirming the same `4 range requests, 8.0 KiB fetched` figure v0.11.1 recorded.

### v0.11.4 — Remote PTH inspect ✓

| Feature | Scope |
|---------|-------|
| `parse_pth_front_matter_from_reader<R: Read + Seek>` (anamnesis library work) ✓ | Not the originally-scoped `inspect_pth_from_reader` refactor — that had already shipped, but (as with GGUF's v0.11.2 detour) it turned out to be summary-only. A new `PthFrontMatter` type (`tensors: Vec<PthTensorInfo>`, `big_endian`) + `parse_pth_front_matter_from_reader(_with_limits)` pair exposes the full per-tensor list over any `Read + Seek` source, reusing the exact same `data.pkl`-materialise-via-central-directory + pickle-interpreter core `inspect_pth_from_reader` already used — no new parsing logic, no pickle-VM or security-boundary changes. Shipped as anamnesis `0.7.5`. |
| `inspect <repo> file.pth` (no `--cached`) ✓ | PTH dispatch wired through `HttpRangeReader` (`inspect::inspect_pth`, mirroring `inspect_npz` / `inspect_gguf`'s cache-first shape exactly, via a new shared `pth_tensor_info_to_header_info` mapping function reused by both the cached and remote paths). |
| `--tree` tolerates one edge outlier per numeric-sibling range ✓ | Not originally scoped — found live-verifying `--tree` against `RWKV/RWKV7-Goose-World-PTH`: `blocks.0` fuses the input-embedding `LayerNorm` and lacks `blocks.1`–`11`'s `att.v0`/`v1`/`v2` value-residual tensors, so the pre-existing all-or-nothing collapse rule refused to collapse `blocks.[0..11]` at all. `try_collapse_range` now tries a leading and/or trailing single-sibling outlier before giving up, rendering `blocks.0` standalone next to `blocks.[1..11]   (×11)` instead of 12 fully-expanded blocks. Scoped to edge outliers only (never the middle) — see `src/bin/main.rs`'s doc comment on `try_collapse_range` for why. Validated on a second, unrelated model family at far larger scale: [`docs/dogfooding-feedbacks/numeric-sibling-collapse-edge-outlier-validation.md`](../dogfooding-feedbacks/numeric-sibling-collapse-edge-outlier-validation.md) — `ModelCloud/DeepSeek-V2-Lite-gptq-4bit`'s `first_k_dense_replace=1` MoE architecture (layer 0 dense, layers 1–26 each with 64 experts) collapses from 20,834 tensors to 109 tree lines, with the nested `experts.[0..63]   (×64)` range collapsing recursively inside it. The same report also live-refutes a plausible-but-wrong hypothesis (mixed-precision GPTQ quantization at the edges) against `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` — its `I32`/`F16` split is uniform across all 28 layers, so it collapses fully with no outlier. Further validation swept three more MoE families (`Qwen3-30B-A3B`, `OLMoE`, older `Qwen2-57B-A14B`, all uniform — confirming `first_k_dense_replace` is DeepSeek-specific, not a general MoE trait) and one deliberate negative control (`ai21labs/Jamba-tiny-dev`'s hybrid Mamba/Attention stack, periodic not edge-bounded — correctly falls back to full expansion). |
| `--tree` numeric-sibling ordering bug (found via the Jamba negative control) ✓ | Uncollapsed numeric siblings (≥10 of them) rendered in `BTreeMap`'s lexicographic string order (`0, 1, 10, 11, ..., 2, 3, ...`) instead of numeric order — invisible below 10 siblings and invisible whenever collapse succeeds (`try_collapse_range` already re-sorts numerically before checking collapsibility), so only a full-collapse-failure case with ≥10 siblings exposed it. `trie_to_tree` now numeric-sorts a purely-numeric-segmented sibling group once, at tree-build time, fixing both the collapse-success and collapse-failure paths at the source. New regression test `tree_children_sort_numerically_even_when_collapse_fails` (verified to fail without the fix by temporarily reverting it); live re-verified against `ai21labs/Jamba-tiny-dev`. |
| `--check-gpu` repo-level full-table dump (found cross-version-testing v0.11.2/v0.11.3 via `git worktree`) ✓ | `--check-gpu` alone (no `--tree` / `--dtypes` / `--limit`) forces `run_inspect_repo`'s aggregation path to sum weight bytes precisely, but `run_inspect_repo_aggregated` had no compact branch for that case — it fell through to the full `print_multi_shard_table`, 20,848 lines on `DeepSeek-V2-Lite-gptq-4bit` before the four-line verdict. Confirmed present in v0.11.2 and v0.11.3 (built via `git worktree`, not just the working tree) — a pre-existing gap since `--check-gpu` shipped in v0.10.1, invisible until tested against a many-tensor MoE checkpoint. Now routes `!tree && !dtypes && limit.is_none()` (with or without `--filter`) through the same compact `print_multi_file_summary` rollup the non-aggregation bare path already used; `--limit` stays on the table path (no truncation support in the rollup). New regression test `inspect_cached_sharded_check_gpu_shows_compact_rollup_not_full_table` (verified to fail without the fix). |

**Closes the matrix.** Every tensor format anamnesis supports is now remotely inspectable via the same `HttpRangeReader` substrate. After v0.11.4, `hf-fm inspect <repo> <any-tensor-file>` works uniformly — cached or remote, regardless of format.

**Same design detour as v0.11.2, this time flagged before implementation instead of during.** Investigation found anamnesis 0.7.4's `inspect_pth_from_reader` (like `inspect_gguf_from_reader` before it) returns only the aggregate `PthInspectInfo` — no per-tensor list, which every hf-fm rendering flag (`--tree` / `--dtypes` / `--filter` / `--limit`) needs. Rather than implement the anamnesis-side fix inline, the gap was written up as a dogfooding report (`docs/dogfooding-feedbacks/pth-front-matter-for-hf-fm-remote-inspect.md`, filed against the anamnesis repo — cross-repo dogfooding, same pattern as [`hypomnesis-adoption.md`](../dogfooding-feedbacks/hypomnesis-adoption.md) but in the opposite direction, hf-fm reporting to anamnesis instead of the reverse) so the maintainer could implement anamnesis 0.7.5 in its own session against its own release cadence, deliberately not folded into the concurrently-planned anamnesis 0.8.0 (Python bindings). anamnesis 0.7.5 shipped exactly the asked-for shape, plus a bonus: its own consistency pass caught a real bug in the new `build_pth_tensor_info` reduction (an element-count fold that could report `byte_len: usize::MAX` for a zero-element tensor with an overflowing leading dimension, fixed before hf-fm ever depended on the release).

**Status: shipped.** `inspect::inspect_pth` follows `inspect_npz` / `inspect_gguf`'s exact shape: cache-first via `resolve_cached_path`, then `HttpRangeReader::open` + `spawn_blocking` running `anamnesis::parse_pth_front_matter_from_reader` on the reader, with the typed transport error preferred over the parse error on failure (keeps the gated-repo 401/403 diagnosis alive). The old synchronous `is_pth && !cached` rejection in `run_inspect_single` is gone; the `tests/cli.rs` test that asserted it (`inspect_remote_pth_errors_names_its_release`) is replaced by `inspect_remote_pth_reaches_the_network_layer`, which asserts the opposite — a remote `.pth` inspect against a nonexistent repo now fails with a network-shaped error, not the old static message. New offline unit test `pth_front_matter_over_range_reader_reads_metadata_not_data` in `src/http_range.rs` reuses a **real** 448-byte `data.pkl` pickle stream extracted from anamnesis's own `tests/fixtures/pth_reference/algzoo_rnn_small.pth` fixture (rather than hand-rolling pickle VM opcodes — the same reasoning anamnesis's own `bench_pth_inspect` fixture uses) wrapped in a synthetic ZIP archive with a 600 KiB dummy storage entry the parse must never fetch. **Live-verified against a real repo** (manual smoke test, not a `cargo test` target, matching the NPZ/GGUF precedent): `RWKV/RWKV7-Goose-World-PTH`'s uncached `RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth` (364.49 MiB, 399 `BF16` tensors) reads as `Source: remote (12 range requests, 113.7 KiB fetched)` — 113.7 KiB of 364.49 MiB, well under 1% of the file — with `--filter` and `--json` rendering identically to the cached path. `--tree` on this same file is what surfaced the edge-outlier collapse gap above: `blocks.0` (input-embedding `LayerNorm` fused in) is now rendered standalone next to `blocks.[1..11]   (×11)`, confirmed via 7 new offline unit tests (full-range regression, each edge case, both edges, middle-outlier refusal, and aggregate-total correctness) plus this live re-verification after the fix.

### v0.11.5 — `hf-fm peek` (arbitrary small-file fetch, no anamnesis dispatch) ✓

| Feature | Scope |
|---------|-------|
| `hf-fm peek <repo> <file> [--head N \| --tail N] [--bytes] [--gunzip \| --no-gunzip] [--max <SIZE>]` | Small-file inspection **outside the tensor-format matrix**. Reuses the v0.11.0 `HttpRangeReader` substrate to fetch up to a configurable cap (default `--max 10MiB`) of any file in the repo and stream it to stdout. **No anamnesis dispatch** — peek is format-agnostic and explicitly does not parse tensor headers (use `inspect` for that). With no `--head` / `--tail` flag, behaves like `cat` over the substrate — stream up to the cap and stop. |
| `--head N` / `--tail N` (default: lines) | Standard POSIX-style line counts; `--bytes` switches to byte counts. `--head` is cheap (sequential read until N newlines or N bytes); `--tail` issues a Range request from the end (`--bytes`) or chunked end-scan reading ~4 KiB blocks backward until N newlines are seen (`--lines`, the default). Worst-case bounded by the file's longest-line length. |
| `--gunzip` / `--no-gunzip` | Transparent gzip decoding via `flate2::read::GzDecoder<HttpRangeReader>`. Default ON when the URL ends in `.gz`; can be forced via the explicit flag or disabled with `--no-gunzip`. Streaming decoder integrates with `--head` (decode-and-count) but **not** with `--tail` (gzip is sequential; the combination errors at clap parse time pointing at the alternative of `peek file.gz --gunzip --max <SIZE>` followed by `\| tail`). |
| `--max <SIZE>` size cap | The footgun guard — accidentally peeking `model.safetensors` with no flags is rejected with a clear error pointing at `inspect` for tensor formats and at raising `--max` for genuine large-text cases. Default 10 MiB keeps `peek` honest. |
| `--cached` not provided | Peek is remote-only by design. The cached equivalent is `cat $(hf-fm cache path <repo>)/<file>` (or `Get-Content` on PowerShell); adding a `--cached` flag would duplicate that pattern with worse ergonomics. |

**Implementation order.** Three build steps, each a hard prerequisite for the next — `--gunzip`'s own spec ("composes with `--head`, rejects `--tail`") can't be written, let alone tested, until both flags already exist to compose against.

| Order | Feature | Effort estimate | Why this order |
|---|---|---|---|
| 1 | Core `peek <repo> <file>` streaming + `--max <SIZE>` cap | Small (~15–20 LOC + tests) | Foundational — nothing else has a stream to attach to until the bare fetch-and-stream-to-stdout path exists over the v0.11.0 `HttpRangeReader`. `--max` ships with it, not after: the footgun guard (rejecting an uncapped tensor-file peek) is part of the core safety contract, not a bolt-on. |
| 2 | `--head N` / `--tail N` (`--bytes` variant) | Medium (~25–35 LOC + tests) | The bulk of the real work: `--head` is a bounded read of the step-1 stream, but `--tail` needs a Range-from-end request (`--bytes`) and a chunked backward newline-scan (`--lines`, the default) — genuinely more than the one-line table entry suggests. Must land before step 3, since gunzip integrates with `--head` and must explicitly reject `--tail`. |
| 3 | `--gunzip` / `--no-gunzip` | Small–Medium (~15–20 LOC + tests) | Wraps step 1's stream in `flate2::read::GzDecoder`, adds `.gz`-suffix default-on detection, and the clap-time mutual-exclusion check against `--tail` — which only has something to reject once step 2 exists. |
| — | `--cached` not provided | None (deliberately not built) | A scope decision, not an implementation step — see the row above. Listed here only so the table matches the feature table 1:1. |

Revises the section's original "~50 LOC" whole-feature estimate slightly upward (to ~55–75 LOC) now that `--tail`'s backward-scan is broken out explicitly rather than folded into a single flags line.

Sample sessions:

```
$ hf-fm peek bluelightai/clt-qwen3-1.7b-base-20k config.yaml
features_per_layer: 20480
num_layers: 28
base_model: Qwen/Qwen3-1.7B-Base
quant: bf16
activation: jump_relu

$ hf-fm peek bluelightai/clt-qwen3-1.7b-base-20k features/index.json.gz --gunzip --head 5 --bytes
{"version":"1.0","format":"variable_chunks","0":{"filename":"layer_0.bin","offsets":[0,15
[truncated at --head 5 bytes shown above; pass --max <SIZE> to read more, then pipe through jq]
```

**Theme: generalising the v0.11.x remote-inspect substrate beyond tensor formats.** v0.11.0–v0.11.4 wired the four anamnesis-supported tensor formats through `HttpRangeReader`; v0.11.5 reuses the same adapter for **everything else** — `config.yaml`, `README.md`, `index.json.gz`, license texts, generation configs, and any small text/JSON sidecar a repo ships. No new library work in anamnesis (peek deliberately does not invoke any parser); the entire feature is hf-fm-side HTTP plumbing on top of the existing adapter.

**Concrete dogfooding origin.** Surfaced during the candle-mi v0.1.11 / COLM 2026 rebuttal investigation: needed to peek at `bluelightai/clt-qwen3-1.7b-base-20k`'s `features/index.json.gz` (a 2.33 MiB gzipped JSON sidecar containing per-feature top-token offsets used by the `circuit-tracer` dashboard) to decide whether the BlueLightAI CLT vocabulary scan could bypass running Qwen3 forward passes through candle-mi's transformer arm. `inspect` rejected the file (correct — it's not a tensor format); `download-file --output-dir <cache>` worked but persisted a non-standard cache copy. `peek <repo> features/index.json.gz --gunzip` would have answered the question in one command with no cache pollution. A second, independent dogfooding session (mdlm-owt, 2026-05-29) corroborates the same gap from the opposite direction: `download-file` writes small config / modeling-source files to disk only to be `Read` back, with no stdout dump for the common inspect-before-build case — precisely what `peek` provides.

**Out of scope for v0.11.5 (deferred):**

- **Binary file rendering.** Output for non-text formats is garbage and the tool does not hexdump. `inspect` covers tensor formats; arbitrary binary peek would need its own subcommand.
- **Search / grep semantics.** `peek <repo> <file> --gunzip \| rg pattern` is the composition; baking grep into peek expands the surface for "did you mean to use ripgrep?" confusion.
- **Cached file path.** Already covered by `cat $(hf-fm cache path <repo>)/<file>` (see `--cached` row above).
- **Range across multiple files.** Single-file scope. Multi-file scans are `hf-fm list-files` + a shell loop.

~55–75 LOC + tests on top of v0.11.0's `HttpRangeReader` — see the **Implementation order** table above for the per-step breakdown. `flate2` is the only new candidate direct dep; first check whether it's already transitively present via `reqwest` (for `Content-Encoding: gzip`) or `zip` (the `.zip` decompression path used by NPZ / PTH) before adding it explicitly. If transitive, no Cargo.toml change beyond the new subcommand wiring.

**Actual effort exceeded the estimate**, mostly in tests and rustdoc rather than logic: the generic, offline-testable core (`stream_peek` and its helpers, generic over any `Read + Seek`) landed as its own public library module, `src/peek.rs` (~935 lines including 22 unit tests and full `CONVENTIONS.md`-mandated doc comments; the actual streaming/validation logic is closer to the original ~55–75 LOC estimate). `flate2` was confirmed transitive (via `anamnesis`'s vendored ZIP handling, not `reqwest`) and promoted to direct per the plan above.

**Found and fixed along the way — not scoped, discovered via live testing.** The first live `peek` call against a real non-LFS file (`julien-c/dummy-unknown/README.md`) failed with an opaque `HTTP error: builder error`. Root cause: `chunked::probe_range_support` (shared by every `HttpRangeReader` consumer, including `inspect`) passed HF's redirect `Location` header straight to `reqwest::Client::get`, which requires an absolute URL — fine for every tensor format `inspect` targets (Git-LFS files always redirect to an absolute CDN URL) but broken for small, git-tracked files, which HF redirects through a **relative** `/api/resolve-cache/...` path. Purely latent since the v0.11.0 substrate shipped; invisible until `peek` became the first feature to Range-fetch a non-LFS file. Fixed with a new `resolve_redirect_url` helper (`Url::join` against the request's own URL, per RFC 9110 §10.2.2) plus 3 regression tests. Full write-up in `CHANGELOG.md`'s `[Unreleased]` → `Fixed` section.

**Status: implemented and live-verified against the real Hub** (`julien-c/dummy-unknown` for the core `--head`/`--tail`/`--max` matrix and the gated-repo diagnosis path, `bluelightai/clt-qwen3-1.7b-base-20k`'s real `features/index.json.gz` for `--gunzip`, both auto-detected and explicit) — 22 offline unit tests, 3 redirect-fix regression tests, 13 live CLI tests in `tests/cli.rs`, full suite green (`cargo fmt` / `clippy -D warnings` / `cargo test --all-features` / `cargo doc -D warnings`). Pending before tagging v0.11.5: rename `CHANGELOG.md`'s `[Unreleased]` → `[0.11.5]`, bump `Cargo.toml`/`Cargo.lock`.

---

### v0.12.0 — Backlog cleaning ✓

**Theme.** v0.11.5 closes the v0.11.x line. A dedicated sweep of this roadmap, `CHANGELOG.md`, and the dogfooding reports at that close-out point turned up five items that were scoped, half-shipped, or explicitly deferred across the v0.10.x/v0.11.x lines and never came back for closure — plus one stale doc reference from the same sweep. None needs new hardware, so this phase takes the slot the multi-GPU matrix work would otherwise have claimed next; that work is pushed to v0.15.0 (below) to wait for a second GPU, so backlog cleaning fills the gap instead of leaving it idle.

| Item | Scope | Origin |
|---|---|---|
| `diff --collapse` flag | Numeric-segment / layer-index collapsing for `diff`'s per-tensor output — the tool-side counterpart to the `jq` recipe already shipped in `docs/FAQ.md` (v0.10.2). Needs a heuristic decision first (numeric-segment abstraction? template grouping? expert-routing-aware, given `--tree`'s v0.11.4 experience with MoE routing?); the "two or three real cases" the original note wanted to inform that choice were never tracked, so start there before designing the flag. | v0.10.2: *"the bake-in is deferred to v0.11 once two or three real cases land."* Never revisited. |
| `diff-config <REPO_A> <REPO_B>` | Architectural comparison between scaled-sibling pairs (e.g. a 35B vs. an 80B variant) — a `config.json` field-by-field diff, complementing `diff --dtypes`'s tensor-level view. | v0.10.4 deferred list, labeled `"v0.11 scope"`. Never revisited. |
| hypomnesis spilling-detection verdict adoption | hypomnesis 0.2.5 (bumped in v0.11.0) added VRAM over-commit / spilling detection as a `device_info` signal; `--check-gpu`'s fit verdict has never read it. Wire it into the verdict output (a `Spilling:` line, or fold into the existing fit/no-fit determination) — check the current hypomnesis API surface first, since two releases have passed since the bump. | v0.11.0: *"spilling detection; verdict-side adoption deferred."* Still unused as of v0.11.5. |
| Flaky `tests/cli.rs` pair | `dry_run_cached_repo_shows_zero_download` and `cache_delete_nonexistent_repo` share cache state and pass only by scheduling luck under parallel test execution. Fix: self-sufficient cache setup for both, `serial_test` as a new dev-dependency to serialise the ones that share a cache directory. Unblocks restoring `cargo test` to the MSRV CI lane, currently lint-only because of this exact flake. | `CHANGELOG.md` `[0.11.3]`, "Known issue" — fix already named, never applied. |
| `--tree` edge tolerance: `K > 1` outliers per edge | `try_collapse_range` tolerates exactly one structurally-different sibling per edge (v0.11.4). DeepSeek-V3's `first_k_dense_replace=3` needs three. Raise the tolerance to a small constant `K` (start at 2–3, not unbounded) and re-verify live against a DeepSeek-V3-class checkpoint if one becomes practical to round-trip (670B+ params / 160+ shards was the blocker at write time). | `numeric-sibling-collapse-edge-outlier-validation.md`: *"a natural, bounded extension... deliberately left as a documented, not-yet-needed follow-up."* Named, scoped, unverified. |
| `docs/FAQ.md` stale style-comment | The file's own maintenance-convention comment (top of file, "Scope" rule) still cites the `peek` subcommand as the example of "unshipped work" to avoid pre-documenting — but `peek` shipped in v0.11.5. One-line fix, doc-only, no behavior change. | Doc hygiene, surfaced by the same v0.11.5-closeout sweep. |

**Deferred out of this phase** (same sweep, lower priority, not broken promises): the GGUF-reader dequant parallelisation queued in anamnesis's own `ROADMAP.md` — cross-repo, not hf-fm's backlog to close; and `peek`'s remaining out-of-scope siblings (`Binary file rendering`, `Search / grep semantics`, `Range across multiple files`, `Cached file path`) — design boundaries drawn on purpose, not gaps.

No implementation order imposed — the six items are independent (different subsystems: `diff`, `gpu_check.rs`, test infra, `--tree`, docs) and can land in any sequence or in parallel across small commits.

---

### v0.12.1 — Quant-aware fit planning (VRAM-budget dogfooding) ✓

**Theme.** Surfaced by the [Laguna VRAM-fit dogfooding session](../dogfooding-feedbacks/hf-fm-dogfooding-vram-fit-laguna-session.md) (2026-08-24, against v0.11.5): a pure consumer question — "which quant of `poolside/Laguna-XS-2.1` fits a 16 GiB card?" — took five separate `list-files` calls and hand assembly to answer, because every input `hf-fm` needed was already inside the tool and no command emitted the joined view. Unlike v0.12.0's backlog items, none of these five gaps were previously scoped anywhere in this roadmap — they're new-in-v0.12.1, not deferred-and-reclaimed. Four of the five compose into one feature seen from different angles (aggregate quant siblings, size them, compute what each would take to run); the fifth (header caching) is independent perf work. Like v0.12.0, nothing here needs a second GPU, so it can land immediately after v0.12.0 without waiting on the v0.15.0 hardware prerequisite.

| Item | Scope | Origin |
|---|---|---|
| `inspect --group-by <PATTERN>` tensor-name-class rollup | New rollup mode alongside the existing `--dtypes` histogram — `--dtypes` buckets by dtype, this buckets by a tensor-name glob (e.g. `blk.*.ffn_*_exps`), printing `MATCHED` vs `OTHER` byte totals and percentages, plus a per-MoE-layer average once composed with the model's layer count (e.g. `per-MoE-layer expert cost: 0.453 GiB`). Foundational: the `--fits` row below consumes this rollup directly rather than reimplementing it. | Gap 3, promoted mid-report from MEDIUM to HIGH once its role in `--fits` became clear: *"`inspect` has no rollup by tensor-name class"*. |
| `hf-fm quants <REPO_ID>` + `--fits <SIZE> [--reserve <SIZE>]` | Aggregates a base model's quant sibling repos — discovered via a GGUF `general.source.url` / `base_model` tag backlink, or the `<base>-<SCHEME>` naming convention — into one sorted table (artifact / size / repo / bits). `--fits` composes with it to emit a **plan, not a boolean**: for MoE checkpoints it uses the `--group-by` rollup to compute the minimum `--n-cpu-moe N` that keeps the resident footprint under budget (`N = ceil((W − budget + reserve) / (E/L))`), so a build 40% over the raw VRAM budget can still surface as viable via CPU offload instead of being rejected by a naive size comparison. | Gap 1 (HIGH), the report's defining gap — "no cross-repo quant view, and no offload-aware fit planning". Depends on the `--group-by` row above. |
| `list-files` / `du` quant-repo total-footer fix | Detects self-contained-multi-file quant repos (N mutually exclusive `.gguf` alternatives) versus sharded repos (one logical file split via `index.json`), and stops summing across the former — a min/median/max readout or a suppressed total, instead of `"31 files, 509.16 GiB total"` implying a single 509 GiB download nobody would make. | Gap 4 (LOW) — *"the `list-files` total footer is misleading for quant repos"*. |
| `search --show size` range output for multi-quant repos | A correction, not a new flag: `--show size` already shipped in v0.10.4 (closes [Gap 1 of the anamnesis Phase 5 report](../dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-phase5.md)), so this report's framing — "the one field missing" — is inaccurate. What is genuinely still open is that `--show size` sums every file in the repo ([`fetch_repo_total_size`](../../src/discover.rs)), inheriting the exact category error the row above fixes for `list-files`: a 27-file quant repo renders one meaningless total. Reuses that row's shard-vs-quant detection to switch to a size range (`8.76 to 36.83 GiB (27 files)`) for detected quant repos. | Gap 2 (HIGH in the report; the "missing field" framing does not hold up against the code, so scope is narrowed here to the summation defect only). |
| Remote header cache keyed on `(repo, revision, filename, etag)` | Persists parsed `inspect` headers under the existing cache root so repeat inspection of the same remote file — the natural pattern of iterative narrowing over a handful of quant candidates — is free on the second and third call. `--cached` already establishes the vocabulary for controlling this. Independent of the four rows above. The 59 sequential range requests a single `inspect` call issues also look parallelizable; noted as a follow-on, not part of this item's scope. | Gap 5 (MEDIUM) — *"remote headers are not cached between invocations"*. |

**Implementation order.** Row 1 (`--group-by`) before row 2 (`quants` + `--fits`) is a hard dependency — the offload-plan arithmetic reads the rollup directly — and mirrors the report's own sequencing note: *"Gap 3 is the one to build first, because it is the only one that is purely local to a single header parse, and both of the others become straightforward once a byte rollup exists."* Rows 3 and 4 share one detection heuristic (self-contained multi-file quant repo vs. `index.json` shard set) and are natural to land together, in either order, independent of rows 1–2. Row 5 is independent perf work and can land at any point in the sequence.

**Relationship to [v0.15.0](multi-gpu-roadmap.md).** `--fits`'s offload plan and `--check-gpu`'s device verdict are complementary, not overlapping: `--check-gpu` answers "does this one already-chosen file fit on this one GPU, at this context length"; `--fits` answers "which of N candidate quant files fits at all, and what CPU-offload split do the tight ones need" *before* a file is chosen. Composing them — `--fits` narrowing the candidates, `--check-gpu` confirming the winner against live free VRAM rather than the nominal budget passed to `--fits` — is a natural follow-up but out of scope here, since `--fits` takes a user-supplied byte budget, not a live device query.

---

### v0.12.2 — Honest disk accounting & header-cache follow-through ✓

**Theme.** Unlike v0.12.0 and v0.12.1, this patch was not planned in this roadmap ahead of time: it is what turned up after v0.12.1 shipped, on the maintainer's own 816 GiB Windows cache. Its spine is [#16](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/16) ([report](../issues/hf-fetch-model-16-p1.md)). `du`, `status`, `cache gc` and `cache delete` measured a repo by its `snapshots/` alone, so the Windows copy layout read as half its size and a symlinked Unix cache as almost nothing. Fixing that made every repo-level figure *bytes on disk*, and most of the release is the follow-through: making `du <repo>` agree with the whole-cache view, then counting, bounding and honestly costing v0.12.1's own `--cache-headers` sidecar, whose row 5 above had promised repeat inspection "free on the second and third call". Like v0.12.0 and v0.12.1, nothing here needs a second GPU. Planned as the last v0.12.x release, it then took in everything a full re-verification of the docs and of the surrounding ecosystem turned up: how hf-fm authenticates, the partials and shared blob store of the Python tools, and the names the Hub sends. It ships as a patch although `du --json` values change and requests without a token now carry an implicit one. Its Rust API changes are additive (`auth::resolve_token`, `cache::repo_usage`, `cache::shared_store_size`, `PartialFile::is_in_use`, `FetchError::UnsafeName`, the last on a `#[non_exhaustive]` enum), except two new fields on `CachedModelSummary`, which has no `#[non_exhaustive]` and so breaks code that builds one by hand; none of hf-fm's consumers does (`CHANGELOG.md` carries notes for scripts and library callers).

| Item | Scope | Origin |
|---|---|---|
| Disk accounting counts bytes on disk | `walk_repo_files` walks `blobs/`, then `snapshots/` (a symlink adds nothing, a Unix hard link to a counted blob adds nothing), then everything else in the repo directory (`refs/`, hf-fm's sidecars), each physical file once: exactly what `cache delete`'s `remove_dir_all` frees. Byte-exact against an independent script on the reporting machine: 75 repos, 875,158,823,198 bytes on each side. Same root cause, also fixed: `inspect --list`'s per-file sizes and the post-download summary, which read a symlink's target-path length instead of the file's size (on Linux, the walk reported 20 bytes for a 1 MB file, the download summary 7). | [#16](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/16): 636.16 GiB reported against 825.41 GiB on disk. The issue said the Unix layout was unaffected; it was the worse case. |
| `du <repo>` agrees with the whole-cache view | Its total is now bytes on disk. When that prints differently from the listing's sum, both appear (`listed above` / `total on disk`) with a note on why, in either direction: Windows copies, an unfinished download's preallocated temp files or orphan blobs put more on disk; symlinked revisions sharing a blob put less. `--json` gains `listed_bytes`. | Found by the consistency pass over [#16's reply 2](../issues/hf-fetch-model-16-p2.md): the issue's own example command still printed 123.29 MiB for a repo holding 244.94 MiB. |
| Header cache: counted, pruned, trusted for an hour | The `.hf-fm-header-cache/` sidecar is counted by `du`, and a repo holding only it is listed. Saving an entry prunes the ones it supersedes (same file and revision, another etag). An entry under an hour old (`header_cache::TRUST_WINDOW`) is used with no request at all; an older one is used once the 2-request etag probe confirms it, and is then refreshed. The `Source:` line reports which. | Measuring row 5 of v0.12.1: every hit still spent the probe, so the cache saved range requests, not the network, and none of its docs said so. |
| `quants --fits --cache-headers` | Routes `--fits`'s offload-plan header reads through the same cache, shared with `inspect`; stderr reports `N of M read from the header cache`. Off by default, requires `--fits`. | The [Laguna session](../dogfooding-feedbacks/hf-fm-dogfooding-vram-fit-laguna-session.md)'s base model, rerun: 76 over-budget headers (one measured at 59 range requests) per run, and an anonymous rerun minutes later got `429` on every row. With the cache, a rerun read 76 of 76 from it. |
| `cache gc` ages a repo with no snapshot files | Such a repo (header-cache only, or a first download with only `.chunked.part` blobs) takes its age from its other files. | A header-only repo was unreachable by `--older-than`, and `--max-size`, which evicts unknown ages first, removed an *active* first download before anything else. |
| `du` tables sized from the data | Footers take their own width; `du <repo>`'s SIZE column, the `#` and FILES columns are sized from their contents (old widths kept as floors); the flat rule spans its rows (it ran 6 characters long); the tree's dot leaders run up to each size on a shared grid instead of touching a full-width size or stopping 15 spaces short of a narrow one; no blank line before the tree's rule. | v0.9.6's dynamic-width convention, still missed in a few `du` corners; most surfaced once quant `min to max` ranges widened the SIZE column. |
| `format_size` chooses the unit after rounding | No more `1024.0 KiB` or `1000.00 MiB`; PiB and EiB follow TiB, so every `u64` prints in at most 10 characters (`u64::MAX` is `16.00 EiB`). `peek`'s private copy stays identical. | Found by the first consistency pass, contradicting the function's own doc. |
| Partials of `hf-hub` / `huggingface_hub`, and `gc`'s download guard | Their `.incomplete` temp files (`<etag>.<attempt>.incomplete` since `huggingface_hub` 1.18) are partials everywhere: `du`'s `●`, `status`'s per-file `Partial`, and `cache clean-partial`, which skips any whose download lock `.locks/<repo>/<etag>.lock` is still held (`PartialFile::is_in_use`). `cache gc` spares an active download by the partial's own mtime (`CachedModelSummary::partial_modified`), not the snapshot age. | `hf-hub` leaves `.incomplete` behind on failure, including for hf-fm's own single-connection downloads; the gc gap surfaced while wiring the new partials in. |
| `huggingface_hub`'s shared blob store | A repo's `blobs/<etag>` symlink into `<cache>/blobs/` is charged at its payload's size (any other symlink is still refused); `CachedModelSummary::shared_size` and `cache::shared_store_size` let every cache-wide total count the store once. `cache delete` reports only what it frees and `gc` budgets the same way; neither deletes shared payloads, which `hf cache prune` reclaims. | `huggingface_hub` 1.32.0 (2026-09-17), found by the October [ecosystem re-survey](../rust-ecosystem-comparison.md): this release's own walk would have counted such a repo at almost nothing. Verified on Linux; Windows without Developer Mode has no store. |
| One token, one endpoint | Without a token, every request carries the one `huggingface_hub` would use (`HF_TOKEN`, then the `hf auth login` token file; `HF_HUB_DISABLE_IMPLICIT_TOKEN` opts out), resolved by `auth::resolve_token` for hf-fm's clients and for `hf-hub`'s alike; `hf-hub`'s endpoint is pinned to `https://huggingface.co`; `hf-hub` gets a client with the 30 s connect timeout. A `404` from `/resolve` is read by its `X-Error-Code`, so a mistyped repo or revision is an error, not "no `config.json`". | One download mixed authenticated and anonymous requests, and `hf-hub` 1.1 (merged, unreleased, accepted by `hf-hub = "1.0"`) reads no environment at all. The 404 bug surfaced when a CLI test first ran authenticated. |
| Names from the Hub checked before they become paths | Etags and commit hashes must be one plain name, listed filenames must stay in their snapshot directory; otherwise `FetchError::UnsafeName`, before anything is written. | Defence in depth, promised by `SECURITY.md`'s path-traversal scope. |
| `hypomnesis` optional | Enabled by the `cli` feature only, its one caller being the binary's `--check-gpu`. | Library consumers built GPU bindings they never call. |
| Release pipeline hardening | crates.io Trusted Publishing (no long-lived token), a `release` environment, SHA-pinned actions, a `cargo-deny` CI job, and a publish job that runs no dependency code while it can mint a token. | The 2026-03-24 LiteLLM supply-chain compromise. |
| Dependencies and lint | anamnesis `0.7.7 → 0.7.10` (a 4-bit `GPTQ`/`AWQ` size understated 8×; `GGUF` `NVFP4`/`Q1_0`/`Q2_0` now parse), hypomnesis `0.2.11 → 0.2.14` (floor raised: a new error variant), `dirs` 7, `tokio`, `clap`, `thiserror`, the toolchain action; `clippy::assert_is_empty`, new in Rust 1.99. | Upstream releases. |
| Docs from real output | Both cache-facing tutorials recaptured from the fixed binaries; the README's `du` examples regenerated as exact output on a staged sparse cache; a new `--cache-headers` section in [Pick a quant that fits](../tutorials/pick-a-quant-that-fits.md). Then every document re-verified: `configuration.md`'s snippets compiled against the crate (two did not compile), `diagnostics.md` rebuilt from a real capture, `architecture.md` rewritten, `upstream-differences.md` re-reviewed at source, `SECURITY.md` and the [ecosystem survey](../rust-ecosystem-comparison.md) brought to v0.12.2; docs.rs now documents the `indicatif` feature. | Every figure the fixes changed; v0.12.2 was planned to close the v0.12.x line. |

**Implementation order.** Not planned up front, but the dependencies ran one way: the accounting fix (row 1) had to land before `du <repo>` (row 2) could agree with it, and counting the whole repo directory was the precondition for the header-cache rows, which then exposed the `cache gc` age gap. The layout and `format_size` fixes came out of two independent consistency passes over the `du` code and are orthogonal to the rest.

**Found along the way.** Three things worth keeping. First, the fix commit's `Closes #16` auto-closed the issue while its remediation half (hard-linking pointers, reclaiming existing copies) was undone; reply 2 explains, and that half moved to [#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21) ([draft](../issues/hf-fetch-model-21-p1.md)). Second, the Unix half of the fix lives behind `#[cfg(unix)]`, which this Windows machine cannot even compile; a WSL2 mirror of `ci.yml` now runs every step on Linux before a push. Third, measuring the header cache rate-limited an anonymous session against the Hub, which is what turned "skip the range requests" into "skip the network for an hour".

**Deferred out of this phase:** [#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21), reclaiming the duplicated Windows copies, which first needs a way to recognise a hard link on Windows without the unstable `windows_by_handle` or an `unsafe` Win32 call; the fixed size widths still in `status`, `cache verify`, `quants` and `inspect`; v0.12.1's noted follow-on of parallelising a header's sequential range requests; and, by the maintainer's decision, the candle-mi NPZ dogfooding items and the small anamnesis-side items (`nvfp4`, `QUANT_SCHEME_BITS`), each until work turns to that repo. The NPZ items came back in v0.12.3 (below).

**Status: shipped** as v0.12.2, planned as the last v0.12.x release until v0.12.3 (below) reopened the line. Every commit passed the full local gauntlet before landing, the Linux mirror of `ci.yml` ran the `cfg(unix)` paths, and a final consistency pass over the release's Rust code (14 findings, all fixed) preceded the release commit. The first release through the hardened publish pipeline (Trusted Publishing, `release` environment).

---

### v0.12.3 — Inspect API ergonomics (the candle-mi NPZ asks) ✓

**Theme.** hf-fm's one library consumer, candle-mi, replaced a 288 MiB download with `inspect::inspect_npz` and measured 3512× fewer bytes. Its [adoption report](../dogfooding-feedbacks/candle-mi-npz-range-inspect.md) (2026-09-21, validated 2026-09-25 against v0.12.1) found the capability complete and the way to it broken, and ranked four asks. v0.12.2 was planned as the last v0.12.x release and deferred all four until work turned to candle-mi. It now has, and this patch takes them up rather than holding them for v0.15.0, whose multi-GPU work they do not touch. Finding 3 is already closed: v0.12.2's `auth::resolve_token` gave the inspect path the same implicit token as the download path, which is the parity it asked for, so three asks remain. All three are additive or doc-only, which Cargo's `0.y.z` convention allows in a patch, so candle-mi's `hf-fetch-model = "0.12.1"` requirement picks up 0.12.3 with `cargo update` alone. Unlike v0.12.2, the scope is fixed here before any code, and the decisions below are settled before row 2 starts.

| Item | Scope | Origin |
|---|---|---|
| Remote inspect entry points where a caller looks | Re-export at the crate root, beside the `HttpRangeReader` already there, the eight remote-capable functions and their eight twins from row 2 (decision 4). Their return types stay in `inspect::`, except `ModelConfig` and `AdapterConfig`, which are at the root already. Name them in the crate docs' `## Inspect Before Downloading`, which advertises the capability but names only `inspect_repo_safetensors`; in `README.md` and the [inspect tutorial](../tutorials/inspect-before-downloading.md), which name `inspect_npz` zero times; and in one opening line of `http_range`'s module docs that sends callers to `inspect::inspect_*` rather than the substrate. Add `#[doc(alias = "range_reader")]` on `inspect_npz`, the name one session searched for. The crate docs' "Beyond the remote-or-cached `.safetensors` / `.npz` paths above" then refers to something that is above. | Finding 1, the loudest: three candle-mi sessions missed `inspect::inspect_npz`, and two wrote a wrong API into its source as a TODO. The crate root re-exports the substrate and not the entry point, and the only prose naming the four functions is a release-history parenthetical. |
| `_with_config(.., &FetchConfig)` twins for the eight remote-capable functions | New functions taking the crate's own config object, one beside each of `inspect_safetensors`, `inspect_gguf`, `inspect_npz`, `inspect_pth`, `inspect_repo_safetensors`, `fetch_model_config`, `fetch_adapter_config` and `fetch_shard_index` (decision 1), so the token, the revision and the cache directory a caller configured reach that path together (decision 2), and the adjacent `token: Option<&str>, revision: Option<&str>` arguments can no longer be transposed. The cache-first lookup gets a private variant of `resolve_cached_path` that takes the cache root, since the public one keeps its signature. `FetchConfig` gains the read accessors `token()`, `revision()` and `output_dir()` (decision 3). | Finding 2: `FetchConfig`'s `token` and `revision` are `pub(crate)` with no accessor, so candle-mi re-reads `HF_TOKEN` itself. Found on validation, and worse: every inspect path resolves the default cache with `cache::hf_cache_dir()`, where downloads use `output_dir` as the cache root, so a caller with a custom cache directory silently loses cache-first inspection. |
| `open_with_limits`' budgets stated as numbers, and the knob named in budget errors | Reword the doc so the caps and the typical spend cannot be confused, in the report's own words: "The defaults (256 requests, 32 MiB) are generous for archive-header parsing, which typically spends a handful of requests and well under 1 MiB." The two budget-exceeded messages, which already state the cap, append how to raise it (`HttpRangeReader::open_with_limits` / `RangeReader::with_limits`). | Finding 4: candle-mi read the typical spend as the cap and committed a TODO on that reading. The message half of the ask was half met already: both messages name the cap, and neither names the knob. |

**Decisions before row 2 starts.**

1. **Which functions get a `_with_config` twin.** *Decided (2026-10-11): (b), every function that can reach the network, so eight twins.* Eighteen public `inspect` functions read the default cache, and `resolve_cached_path` itself is public: five remote-capable inspect functions (`inspect_safetensors`, `inspect_gguf`, `inspect_npz`, `inspect_pth`, `inspect_repo_safetensors`), three remote-capable `fetch_*` functions (`fetch_model_config`, `fetch_adapter_config`, `fetch_shard_index`), and ten cache-only ones. The options were (a) the five remote inspect functions only, which is what the report asks for; (b) those plus the three remote `fetch_*` functions; and (c) all eighteen through one new type built from `&FetchConfig`, a new API shape that is more than a patch should introduce. Under (b) the ten cache-only functions keep the default cache. So that they are not forgotten, they are listed by name in [Cache-only inspect under a custom cache directory](#cache-only-inspect-under-a-custom-cache-directory--candidate-minor-version-boundary) (below), and `FetchConfigBuilder::output_dir`'s doc says which functions honour it.
2. **Which `FetchConfig` fields the twins honour.** *Decided (2026-10-11): these three.* `token` (unset still means the implicit token, as everywhere since v0.12.2), `revision` (unset means `main`), and `output_dir` as the cache root, exactly as downloads use it. Filters, concurrency, timeouts, retries, checksum verification, chunking and progress have no meaning for a header read, and the twins' docs say they are ignored.
3. **Accessors beside the twins.** *Decided (2026-10-11): add them.* `FetchConfig::token()`, `revision()` and `output_dir()`, next to the existing `concurrency()`, `connections_per_file()` and `chunk_threshold()`. With eight twins their use is narrower than it was under (a): handing the configured revision to the cache-only functions, and the explicit token to a caller's own requests, such as `repo::list_repo_files_with_metadata`. `token()` returns only an explicit token; `None` means one is resolved at request time. The report argued against accessors *instead of* the twins, not beside them; they are cheap, and they complete the pattern the type started.
4. **Which names go to the crate root (row 1).** *Decided (2026-10-11): the eight remote-capable functions and their eight twins*, following decision 1, so the root advertises every entry point that takes a `FetchConfig`, in both forms, and a caller never finds a twin a module deeper than its original. The sixteen names were checked against the root namespace: no collision.
5. **The twins' names.** *Decided (2026-10-11): `_with_config` everywhere.* The uniform suffix the crate already uses for this (`download_with_config`, `download_files_with_config`) gives `inspect_npz_with_config`, and also `fetch_model_config_with_config` and `fetch_adapter_config_with_config`, which read awkwardly. The alternative was a different suffix for all eight. A caller who knows a function finds its twin without looking it up, and predictability is worth more than euphony in a public name.

**Implementation order.** Row 3 is independent (one doc paragraph and two error strings) and can land first. Row 2 comes before row 1, so that the re-exports and the docs name the final API once, twins included. Row 1's docs pass is last, with every new example a compiled doctest, as v0.12.2 did for `configuration.md`. At release, the report gets a *Resolution* section recording what shipped for each finding, finding 3 included, in the register of its existing validation record.

**candle-mi follows.** candle-mi 0.2.2 adopts 0.12.3 directly, with anamnesis `^0.7.10` in lockstep: one adoption instead of one for 0.12.2 and another for 0.12.3. Its NPZ probe's re-read of the environment gives way to `inspect_npz_with_config`, and the comments that v0.12.2's implicit token made stale go with it. That work is candle-mi's and is tracked there.

**Out of scope:** [#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21), reclaiming the duplicated Windows copies; the cache-directory environment variables (`HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `XDG_CACHE_HOME`), which sit next to row 2 because both decide which cache inspect reads, but honouring them moves where hf-fm looks for some users, a behaviour change kept for a minor-version boundary; the fixed size widths in `status`, `cache verify`, `quants` and `inspect`; a `.locks/` lock for hf-fm's own downloads; parallelising a header's range requests; the anamnesis-side items (`nvfp4`, `QUANT_SCHEME_BITS`); and the ten cache-only functions that decision 1 leaves without a twin, tracked as a candidate below.

**Status: shipped** as v0.12.3 (2026-10-12). The rows landed in the planned order, each after a full local gauntlet: row 3 as `deaffe8`, row 2 as `dc4e74e`, row 1 as `17958ef`, then a docs pass that gave the report its *Resolution* section. Two things went beyond the table. The three `fetch_*` functions, near-identical copies of one body, became a single private helper with byte-identical error messages, so each twin threads its access through one place. And writing the twins' `# Errors` sections showed the originals missing paths: an `Io` bullet on `inspect_safetensors`, `fetch_shard_index` and `fetch_adapter_config`, and three on `inspect_repo_safetensors`; all were added. Measured from an external crate, the NPZ twin's remote path read the report's own file in 8 range requests and 86,037 bytes, its original figures exactly.

A fresh-eyes consistency pass over the release's Rust code then found nine things, all fixed before release. The one bug predates v0.12.3, but the twins' docs promised past it: `hf-hub` and Python's `huggingface_hub` write no `refs/<sha>` file for a commit-hash revision, so every `read_ref` caller (inspect, `status`, `list-files`, `cache path`, `cache verify`, the download plan) missed a snapshot pinned that way. `read_ref` now resolves such a revision to its snapshot, as `hf-hub` does (`ef880f6`). `inspect_repo_safetensors_with_config`'s per-shard plumbing gained an offline test, and `HubAccess` went by reference, per `CONVENTIONS.md` (`18c24e9`). The rest was documentation. The `.gguf` spend had been understated: a `.gguf` header carries its tokenizer's vocabulary and costs tens to a couple of hundred requests and up to about 10 MiB, not "a handful". The pass also fixed stale and over-general wording, `UnsafeName` missing from eleven `# Errors` sections, and an ambiguous "raise it" in the new hint. One number from it is worth keeping in view: the largest `.gguf` header measured here, 170 requests on `unsloth/Qwen3.5-4B-GGUF`, already spends two thirds of the 256-request cap.

That number led to two more changes before release. Measured on real files, the largest `.gguf` headers were worse than it suggested: `gpt-oss-20b` took 201 requests and `Llama-4-Scout` 202, well over a minute each, because anamnesis reads a GGUF header through a 64 KiB buffer and the reader fetched one request per refill. `RangeReader` now doubles its read-ahead window while a read stays sequential, up to 1 MiB (`bd2aa25`). Those headers now take 18 requests and under 7 s, and the 32 MiB byte budget is the limit that binds: a header up to about 31.9 MiB inspects. The [case study](../case-studies/remote-gguf-read-ahead.md) has the before-and-after table for eleven real files, and permanent tests cover the boundary offline and `gpt-oss-20b` live. Separately, a failed multi-shard read no longer prints a `tokio` shutdown panic after its error: `inspect_shards` now waits for the reads already running instead of abandoning them (`7b75885`).

Three display fixes rounded the release out, all older than it and found while re-capturing the docs from real output. `inspect --tree` now pads shapes and right-aligns sizes within each sibling group (`c6968ba`); the README's example had shown them aligned since v0.9.6, but by hand, never as the tool printed them. Every listing now ends with the labelled footer v0.10.2 had given only the single-file one, through one helper, and the multi-shard table no longer pads its last column into trailing spaces (`7520cec`). Every `inspect` capture in the README and the inspect tutorial was re-taken from the release build.

### v0.12.4 — `rustls` floor & `zip` dev-dependency dropped (the 2026-10-19 advisories) ✓

**Theme.** On 2026-10-19, RustSec published seven advisories against two crates in hf-fm's lockfile, and candle-mi's scheduled cargo-deny run turned red on them the same day (run 39249211374). Four concern `rustls` 0.23.45 (RUSTSEC-2026-0346, -0347, -0348, -0349; fixed in 0.23.46) and reach hf-fm through `reqwest`, which carries every download and every range request. Three concern `zip` 8.6.0 (RUSTSEC-2026-0367, -0368, -0369; fixed only in `zip` 9) and reach hf-fm as a dev-dependency used by one test helper. `cargo audit` (the `audit` job) fails on all seven, and on five more already open since 2026-10-16 (RUSTSEC-2026-0338 to -0342, `quinn-proto` 0.11.16, fixed in 0.11.18). `quinn-proto` is recorded in `Cargo.lock` but is in no graph hf-fm builds (`cargo tree -i quinn-proto --target all` prints nothing), which is why the graph-walking cargo-deny never reported it while the lockfile-reading `cargo audit` does. A lockfile refresh would clear the `rustls` four for hf-fm's own builds, but not for a library consumer: Cargo never reads a dependency's `Cargo.lock`, so candle-mi or anyone else depending on hf-fm can still resolve 0.23.45. Only a version requirement reaches them. Re-running the audit on 2026-10-31, before implementing, found three more advisories that postdate this section's first draft, and the first changes the plan: RUSTSEC-2026-0382 (`rustls-webpki` 0.103.14, "certificate verification may accept distrusted intermediates", fixed in 0.103.16, issued 2026-10-20), RUSTSEC-2026-0383 (`webpki-root-certs` 1.0.9, fixed in 1.0.10) and RUSTSEC-2026-0386 (`tokio` 1.53.2, an `unsound` warning about `AsyncFd`, fixed by 1.54.1). `rustls` 0.23.46 still accepts `rustls-webpki` from 0.103.14 (`^0.103.14`, from crates.io's dependency list), so the `rustls` floor alone leaves -0382 reachable for every library consumer, and -0382 is the one advisory that touches certificate verification on every connection. It therefore gets a floor of its own. Every row below is additive or test-only, so this is a patch: candle-mi's `hf-fetch-model = "0.12.3"` picks it up with `cargo update`.

How far each `rustls` advisory reaches hf-fm, from the features its graph enables (`aws-lc-rs`, `std`, `tls12`, `http1`, `http2`, per `cargo tree -e features -i rustls`):

| Advisory | Reach in hf-fm |
|---|---|
| -0346, `Debug` impls expose TLS secrets | Only if a session is formatted with `{:?}`; hf-fm never names a `rustls` type. |
| -0347, buffered data sent to outer server after ECH rejection | None: `reqwest` does not enable ECH. |
| -0348, Brotli certificate decompression allocates up to 1 GiB | None: the `brotli` feature is not enabled. |
| -0349, unauthenticated ServerHello downgrades later connections to classical key exchange | Applies: any resuming client is exposed. The cost is losing post-quantum key exchange on later connections ("harvest now, decrypt later"), not an authentication bypass. |
| -0382 (`rustls-webpki`), certificate verification may accept distrusted intermediates | Applies to every connection hf-fm makes: it is the certificate path itself. Not fixed by `rustls` 0.23.46, which still allows `rustls-webpki` 0.103.14. |
| -0383 (`webpki-root-certs`), bundled roots trust distrusted emSign intermediates | None on a native build: `rustls-platform-verifier` 0.7.0 depends on it only under `cfg(target_arch = "wasm32")`, and `cargo tree -i webpki-root-certs` prints nothing without `--target all`. A lockfile entry only. |

| Item | Scope | Origin |
|---|---|---|
| `rustls` floor | A direct `rustls = { version = "0.23.46", default-features = false }` in `[dependencies]`, with a comment naming the four advisories. It enables no features: Cargo unifies it with `reqwest`'s own `rustls` requirement, so its only effect is that no graph containing hf-fm can resolve below 0.23.46. No source file names `rustls` and the crate sets no `unused_crate_dependencies` lint, so no `use rustls as _;` is needed. `cargo update -p rustls` moves the lockfile, which is what `cargo install hf-fetch-model --locked` builds the CLI from. The MSRV is unchanged: `rustls` 0.23.46 declares 1.71, and the MSRV-aware resolver already selects it under 1.91. The floor goes when `reqwest`'s own requirement is at least 0.23.46. | RUSTSEC-2026-0346 to -0349. The fix has to be a requirement because hf-fm is a library; a lockfile only protects the binary. |
| `rustls-webpki` floor | A second direct requirement, `rustls-webpki = { version = "0.103.16", default-features = false }`, on the same terms as the first (no features, no source reference, Cargo unifies it with `rustls`'s own requirement), commented with -0382. `0.103.16` is the smallest fix and stays below `0.104.0-alpha.1`, which is the advisory's own boundary. Its MSRV is 1.71. It goes when `rustls`'s own requirement is at least 0.103.16. | RUSTSEC-2026-0382. Decided on 2026-10-31 with the maintainer: the `rustls` floor does not carry it, so a lockfile alone would leave library consumers exposed. |
| Lockfile refresh | `cargo update -p rustls -p rustls-webpki -p quinn-proto -p webpki-root-certs -p tokio` in one step: `quinn-proto` 0.11.16 -> 0.11.19 (the advisories' fix is 0.11.18; 0.11.19 is what resolved), `webpki-root-certs` 1.0.9 -> 1.0.11 (wasm32-only, see the table above), `tokio` 1.53.2 -> 1.54.1 (hf-fm never constructs an `AsyncFd`). Lockfile only for the last three, with no requirement, because nothing hf-fm builds reaches them: the fix is for `cargo audit` and for hygiene, not for a consumer. | RUSTSEC-2026-0338 to -0342 (the reason PRs #22 and #23 have been red since 2026-10-16), -0383 and -0386. |
| `hypomnesis` 0.2.14 -> 0.2.15 | The `Cargo.toml` requirement, runtime and dev entries alike, and the lockfile; `cargo update -p hypomnesis` moves that one package and adds none. What reaches hf-fm: `device_info` returns `HypomnesisError::Nvml` rather than `NoGpuSource` when `NVML` loads but cannot start (rendered already by `friendly_error`'s `NVML backend reported:` arm), and a Windows `DXGI` zero no longer masks a broken `NVML`. No new variant, so the exhaustive match still compiles. The same release corrected its `NoGpuSource` text on Linux, so `gpu_check::friendly_error` follows (`NVML / nvidia-smi` there, with a test per platform), as v0.12.2's macOS fix did. | Upstream release 2026-10-27, from a field check on two multi-GPU Linux nodes. Missed when this section was drafted, and found by asking what the release had left behind. |
| `zip` dev-dependency dropped | `make_in_memory_npz` in `src/inspect.rs`'s test module, the only user of `zip` (three tests call it, all STORED entries), builds its archive by hand: one local file header per entry, the central directory, the end-of-central-directory record, with CRC-32 from `flate2::Crc` (`flate2` is already a direct dependency). About sixty lines with comments, no ZIP64, no compression. The `[dev-dependencies]` entry for `zip` and its comment go. The three tests assert the same things as before. An archive from the writer passes Python's `zipfile.testzip()` and loads with `numpy.load`, which checked the writer against an implementation that verifies CRCs; the in-repo reader does not need them. The writer only produces inputs for `anamnesis::inspect_npz_from_reader`; whether that reader is right is anamnesis's question, answered against real `numpy.savez` and `torch.save` output by its Phase 7.11. | RUSTSEC-2026-0367 to -0369. This is anamnesis Phase 7.11's decision (drop the dependency rather than move to `zip` 9 or add ignores), at one call site instead of more than a hundred. |

**Acceptance.** `cargo audit` and `cargo deny check` clean, with `deny.toml`'s `ignore = []` still empty. `cargo tree -i zip -e normal,dev,build` shows no `zip`, and `cargo tree -i rustls` and `cargo tree -i rustls-webpki` show only 0.23.46 and 0.103.16. The usual gauntlet on stable and MSRV 1.91. A cold-cache live download and one remote range inspect confirm the TLS path behaves exactly as before. The two dependabot PRs open since 2026-10-16, #23 (`serde_json`, `sha2`) and #22 (`dtolnay/rust-toolchain`), whose only red job is `Security audit`, are rebased onto the release and should then pass.

**candle-mi follows.** candle-mi raises its requirement from `"0.12.3"` to `"0.12.4"`, so the floor reaches candle-mi's own dependents and not just its lockfile. candle-mi's `deny.toml` keeps its three `zip` ignores (commit `823c65e`): there `zip` 8.6 is a required dependency of `candle-core` 0.11, which hf-fm cannot influence, and the ignores go when candle moves to `zip` 9 (huggingface/candle#4037, #4041).

**Out of scope:** switching `reqwest` to `native-tls` or another TLS backend (it would bring in OpenSSL on Linux to avoid one patch release); a `rustls` `[patch]` or fork; and anything in the [v0.15.0 multi-GPU plan](multi-gpu-roadmap.md).

**Status: shipped** as v0.12.4 on 2026-10-31 (tag `v0.12.4`, published through Trusted Publishing; the crates.io manifest carries `rustls ^0.23.46`, `rustls-webpki ^0.103.16` and `hypomnesis ^0.2.15`). Before the tag, the full local gauntlet passed on the release state (fmt, clippy on both feature sets and on 1.91, tests in both forms and on 1.91, `cargo audit`, `cargo deny`, `cargo doc -D warnings`, `cargo publish --dry-run`), CI was green on the release commit and on its follow-up, and a cold-cache download of two repos and a remote range `inspect` ran through the new TLS stack. Two things turned up on the way and are in the release: the dependency check found RUSTSEC-2026-0382 (above), and the lockfile that took `serde_json` 1.0.154 made the examples' debug info exceed MSVC's PDB limit locally (`LNK1140`), fixed by `[profile.dev] debug = "line-tables-only"`. candle-mi follows with its requirement at `0.12.4`: its own lockfile had `rustls` 0.23.46 but `rustls-webpki` 0.103.15, which -0382 affects, so the first floor alone would not have protected it. Not run here: the Linux lane beyond CI (the change has no `cfg`-gated code).

### v0.12.5 — `du` names the duplicates and lists dataset repos (the 2026-10-30 dogfooding) ✓

**Status: shipped** as v0.12.5 on 2026-10-31 (tag `v0.12.5`, published through Trusted Publishing).

**Theme.** v0.12.2 made every repo-level figure *bytes on disk*, which put the Windows duplicate copies inside the totals without attributing them. The [`du` duplicates and cache-cleaning report](../dogfooding-feedbacks/hf-fm-dogfooding-du-duplicates-cache-cleaning.md) (hf-fm 0.12.3, the maintainer's cache, during an askesis session) measured them: **23 repos, 184.1 GiB of 816.32, 22.6 % of the cache, stored twice**. No hf-fm command reports that figure, and a reader sorting `du` by `SIZE` is looking at the right bytes and the wrong question. The same report found that `du` omits `datasets--` repos (34.5 GiB missing from a total that reads as the cache's), and its addendum, a real `cache delete` of seven repos (87.65 GiB, each deletion freeing exactly its `du` size plus 18-40 KB of cluster slack), asks for two small safety features. A second addendum (a repo moved to `D:` behind a junction, hf-fm 0.12.4) adds four more small asks, each checked against source (rows 7 to 9, decisions 3, 7 and 8); a fifth, `cache move`, is scheduled as v0.13.0.

**Evidence, and what it does not show.** One copy was hashed (`sha256sum` of a 1.6 GB snapshot file equals the name of its blob); the other repos are matched by size, which is why `--verify-duplicates` exists. The copies are distinct files, not hard links: no snapshot file on the cache has a link count above 1. The report's cleanup of seven repos came after its scan, and two of the seven (the two `NousResearch/Meta-Llama-3.1-8B*` repos, 14.96 GiB each) were among the 23; subtracting them gives 21 repos and 154.2 GiB, which a rerun of an independent scan on the cleaned cache reproduced (the eight largest remaining repos match the report's table to 0.01 GiB). Figures in brackets below are those of the cleaned cache.

**The claim this release acts on.** Reporting the duplicates needs none of [#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21)'s prerequisites. Copies are two distinct files, recognisable with stable `std`. What needs Windows hard-link recognition (the unstable `windows_by_handle`, an `unsafe` Win32 call, or the `same-file` crate) is the *reclaim*, and `du` counting a hard-linked pointer once afterwards; both stay in [v0.12.6](#v0126--cache-dedupe-reclaim-the-duplicated-windows-copies-21) (#21).

**Compatibility.** Text output gains a column, a footer and figures; `du`'s total gains the dataset repos; `du --json` gains fields and new `repos[]` entries, so `repo_count` and `total_bytes` change, as `du --json`'s values did in v0.12.2. That is a patch on the same precedent. In the Rust API, the new per-repo figures are fields on `CachedModelSummary`, which has no `#[non_exhaustive]`, so code that builds one by hand breaks (as in v0.12.2; none of hf-fm's consumers does, and `CHANGELOG.md` carries a note for library callers). `RepoUsage` is `#[non_exhaustive]` and gains the same figures without a break.

**Decisions** (the author's own, where the report is silent; each is for the maintainer to confirm).

1. *The dataset scan stays out of `cache_summary()`.* That function feeds `cache gc` (its eviction candidates, deleted through `repo_dir`), `status` and `clean-partial`, and `cache_layout::repo_folder_name` hard-codes `models--`; widening it would make datasets evictable and let a dataset `org/name` resolve to the model of the same name. `du` gets its own scan of the other prefixes. `cache gc` keeps selecting models only, and its preview names what it leaves out (`N dataset repos, X GiB, not counted`), so `du` and `gc` visibly disagree about the total for a stated reason rather than a silent one (the v0.12.2 lesson).
2. *A listed dataset is addressed as `datasets/<org>/<name>`*, the Hub's URL prefix, because a model and a dataset can share an `org/name`. `repo_folder_name` and `repo_dir` gain a repo-type-aware form; `resolve_du_arg`, which today returns any argument containing `/` verbatim, learns the prefix.
3. *Root-level repos* (`datasets--wikitext`; models such as `gpt2`) have no `/`, so `resolve_du_arg` rejects them as neither an ID nor an index. A bare name is accepted only when it names a cached repo, so a typo keeps today's error. The fix is in `resolve_du_arg`, so it reaches every command that calls it: `du`, `cache path`, `cache delete`, `cache verify` and `cache clean-partial` (the [second addendum](../dogfooding-feedbacks/hf-fm-dogfooding-du-duplicates-cache-cleaning.md) reported `du gpt2` and `cache path gpt2`; the other three share the error). The download commands (`hf-fm <REPO_ID>`, `download-file`, `list-files`) reject a bare name with their own `contains('/')` checks, but those go to the Hub, not the cache, and stay as they are: the Hub does serve `gpt2`, so that is a separate gap, noted here and not fixed here.
4. *The size floor* (the report's scan used 1 MB) is settled by measurement against the report's per-repo table, and kept only if small non-LFS files of equal size pair by chance.
5. *`TYPE` column versus a separate section*: a column unless the table gets too wide.
6. *A `--sort dup` option* is the author's reading of the report's "a `DUP` column sorted beside `SIZE`". Without it, `du --json` does the job.
7. *A repo directory that is a junction or a symlink is "relocated"* (second addendum, findings 3 and 4; hf-fm 0.12.4 checked in source and on the maintainer's machine, where `models--gpt2` is a junction to `D:\hf-cache`). `std` classifies a Windows junction as a symlink (`symlink_metadata(..).file_type().is_symlink()`), which is why `delete_repo_dir` refuses it today and why `du` walks through it unchanged. The target comes from `std::fs::canonicalize`, whose Windows result carries the drive in a `Prefix` component: stable `std`, no `unsafe`, no dependency. Whether `read_link` alone would do for a junction is not assumed; a spike on the maintainer's junction settles it before the code. The volume is the drive prefix on Windows and `st_dev` on Unix.
8. *`cache delete` on a relocated repo removes the link, not the bytes, unless `--with-target`.* This reverses the current "refuse" on purpose, so it is the one change in this release that deserves the maintainer's explicit confirmation. The existing refusal guards against a tampered cache redirecting a deletion; removing the link itself (`remove_dir`, which never follows it) keeps that guarantee, and only `--with-target` touches the target, after a prompt that names the path, and only when the target's final component equals the repo's `models--…` folder name, so a link pointed at an unrelated directory cannot be used to delete it. `--with-target` is refused under `--yes` alone; it needs its own confirmation. `cache move` (v0.13.0, below) is not part of this decision.

| Item | Scope | Origin |
|---|---|---|
| 1. `du` names the duplicates | The summary gains a `DUP` column beside `SIZE` and a footer (`154.17 GiB of 763.22 GiB are duplicated copies (21 repos)`; the denominator is `du`'s total, datasets included). Detection is stable `std` with no new dependency: a blob is a *duplicate* when a snapshot entry of the same size, in the same repo, is a distinct physical file (Unix: a different `(st_dev, st_ino)` from `physical_id`; Windows: no identity, none needed, the layout has no links, until [v0.12.6](#v0126--cache-dedupe-reclaim-the-duplicated-windows-copies-21) adds one). Each blob pairs with at most one snapshot entry. A blob that a symlinked entry resolves to is *paired* and counts nowhere beyond the listing. `--verify-duplicates` hashes the copy and compares it with the blob's name, which is the SHA-256 for LFS files only; non-LFS files (named by a git blob sha1) are skipped and said to be, their byte comparison belonging to #21's `cache dedupe`. It is slow by design and off by default. Detection needs per-blob sizes that `walk_blob_files` does not keep today, and a size-to-blob pairing built in `walk_snapshot_files`: bookkeeping in passes that exist, but not free. | Report finding 1 and proposal 1. v0.12.2 counted the copies and left the attribution to the reader, one repo at a time, out of 76. |
| 2. `du <repo>` replaces its note with figures | Where the repo holds more on disk than it lists, the note becomes numbers (format only, illustrative): `duplicated copies 22.42 GiB · orphan blobs 0 B · bookkeeping 412 KiB`. Each figure has one definition, and together with the listed bytes they partition `total on disk`: *listed* is the snapshot's logical files; *duplicated* is as above; *orphan* is a blob that neither pairs with an entry nor is a partial; *partial downloads* is `.chunked.part` and its `.state` sidecars and `.incomplete` files (the report's three causes omit this branch, which `du_repo_gap_note` handles today, so it gets a fourth figure); *bookkeeping* is everything outside `blobs/` and `snapshots/` (`refs/`, hf-fm's header cache). The "less on disk" branch (listed > disk, symlinked entries sharing a blob across revisions) keeps its note: it has nothing to attribute. Shared-store payloads (`shared_size`, v0.12.2) are charged to *listed*, as they already are in `total_size`, and shown as today. A repo with no snapshot files prints its existing summary, with no figures. | Report finding 1 and proposal 1: the three causes the note lists are the numbers it can compute. |
| 3. `--json` | `du --json` gains `duplicated_bytes` per repo and in the summary; `du <repo> --json` gains `duplicated_bytes`, `orphan_blob_bytes`, `partial_bytes` and `bookkeeping_bytes`. No existing key changes meaning (`size`, `total_bytes`, `listed_bytes`). | Report proposal 1. The summary's JSON had `size` and nothing to say why. |
| 4. `du` lists `datasets--` and `spaces--` repos | The scan of decision 1, a `TYPE` column (decision 5), and `repo_type` per repo in `du --json`; addressing per decisions 2 and 3. `du --help` says what the listing covers (it mentions no datasets today, and the summary's total reads as the cache's). `cache delete` accepts a listed dataset; the other `cache` commands stay models-only and say so. | Report finding 5 and proposal 2: three `datasets--` repos, 34.54 GiB, none listed, including the largest dataset the maintainer owns. The gaps list at the top of this roadmap already cites the Python tooling's version of the gap (`huggingface_hub` #2218). |
| 5. `cache delete`: `--dry-run`, several IDs per call | `--dry-run` prints what would go and what it frees (`total_size - shared_size`, as the real run reports) without deleting or prompting. `cache delete A B C` resolves every argument first, then deletes, so one bad argument aborts before anything is removed; the resolved list is de-duplicated (an index and an ID can name the same repo). Every argument that was a numeric index prints the repo ID it resolved to, **including under `--yes`**, which the report's session used and which has no prompt to carry the safeguard. `resolve_du_arg` rescans and re-sorts on every call, so indexes shift after each deletion; it also lacks the zero-byte filter `du` applies, so an index can differ from the displayed `#` even before a deletion, which is fixed here by sharing the filter. | Report addendum: the dry run was done by hand with `du <repo> --json` before each of seven calls, and the shifting-index trap is why those calls went by repo ID. |
| 6. `cache gc --dry-run` prints the duplicated bytes | Beside its eviction proposal, the preview states how many of the cache's bytes are duplicated copies (the same figure `du`'s footer prints), so a budget-driven eviction is not chosen blind. `gc` still selects whole repos by age and budget and does not deduplicate; deleting models to recover space that deduplication would recover without losing any is the failure mode the line exposes. | Report finding 6 ("could at least print the duplicated bytes beside its proposal"). |
| 7. `status` takes an index | `hf-fm status 60` resolves through `resolve_du_arg` as `du` and `cache path` do, and prints the resolved repo ID on stderr, so `--json` output stays clean (its payload carries the ID anyway). Bare names follow decision 3. Today `status 60` queries the Hub for a repo named `60` and answers "repository not found: 60". The index warning of row 5 applies: indexes are those of the last `du`. | Second addendum, finding 2. |
| 8. `du` marks relocated repos, with per-volume totals | Decisions 7 and 8's first half. A repo whose directory is a junction or symlink gets a marker in the summary and in `du <repo>` (`-> D:\hf-cache\models--gpt2`), and the footer gains one line per volume the cache's bytes sit on (`C: 640.12 GiB · D: 123.10 GiB`), printed only when more than one volume is involved. `du`'s total and every existing figure stay as they are: a relocated repo is still cache usage, and the second addendum measured that `du` is already right on that. `du --json` gains `relocated_to` per repo (the target path, absent otherwise) and `volume_bytes` in the summary. Answers "what did this free on C:?", which the total cannot. Not done: guessing free space or reading the volume's capacity. | Second addendum, finding 3. |
| 9. `cache delete` on a relocated repo | Decision 8. Default: remove the link, say where the bytes are, and report what it frees on the cache's volume (0 B) beside what stays at the target. `--with-target` removes both, with the confirmation and the folder-name guard of decision 8. `--dry-run` (row 5) previews both. `cache gc` keeps skipping relocated repos, with a line naming them: an eviction that frees nothing on the volume it is run for is not an eviction. | Second addendum, finding 4. |
| 10. Docs | The `du` and cache tutorials, `cli-reference.md` and `--help` gain the new column, figures and flags, recaptured from the built binary. A warning goes beside `cache delete` and `gc`: on Windows, do not hard-link the copies by hand before v0.12.6, because `physical_id` is `None` there, so the volume frees the bytes while `du` keeps reporting them and `cache delete` keeps promising to free them twice. | Report finding 4, which the report calls its strongest argument for doing the reclaim inside hf-fm. |

**Implementation order.** Detection (row 1) first, because rows 2, 3 and 6 are views of its output. Dataset listing (row 4) is independent of it and can land before or after, but it changes `cache_layout` and `resolve_du_arg`, which row 5 also touches, so the two share a commit boundary. Row 5's other features are independent of both. Row 7 is a few lines once decision 3 lands. Rows 8 and 9 share decision 7's detection (one helper, `cache_layout`-side) and row 9 builds on row 5's `--dry-run` and multi-ID plumbing, so it goes after it. Row 10 follows the binary.

**Acceptance.** On the maintainer's cache, the report's figures in the report's terms and the cleaned cache's in brackets:
- Row 1: `hf-fm du` reports about 184.1 GiB duplicated in 23 repos [154.17 GiB in 21], within the margin the size floor accounts for. `mntss/clt-gemma-2-2b-2.5M` (159.05 GiB, one copy, no bytes in `blobs/`) reports none, as the negative control. `--verify-duplicates` confirms the report's `sha256sum` result on the repo holding `Mistral-7B-Instruct-v0.3-IQ1_S.gguf` (`bartowski/Mistral-7B-Instruct-v0.3-GGUF`).
- Row 4: `du` lists the three dataset repos, and its total equals the cache's logical bytes [`du -sb` of the cache is 819,504,770,786 bytes, which is `du`'s 728.67 GiB for the models, plus 34.55 GiB of datasets, plus 195 bytes of `CACHEDIR.TAG` and `.locks`; `du -sh` rounds up to allocated clusters and is not the reference]. The root-level `wikitext` dataset is addressable.
- Row 2: for every repo where listed ≤ on disk and no shared-store payload is charged, the figures plus the listed bytes equal `total on disk`, checked across the whole cache; the exceptions (the "less on disk" branch, shared-store repos, repos with no snapshot files) print the notes they print today.
- Row 5: `cache delete --dry-run` reports the figure the real run then frees; a multi-ID call with one unknown ID removes nothing; an index among the arguments prints its resolved ID under `--yes`.
- Row 6: `cache gc --dry-run` prints the same duplicated figure as `du`'s footer for the same cache.
- Row 7: `hf-fm status <index>` resolves like `du <index>`; `du gpt2`, `cache path gpt2` and `status gpt2` work (the maintainer's cache has `gpt2` and `bert-base-uncased` style root-level repos) while `du gpt3` still errors.
- Row 8: with `models--gpt2` junctioned to `D:`, `du` marks it and shows its target, the footer splits `C:` from `D:` and the two add up to `du`'s unchanged total. With every repo on one volume, no volume line is printed. The `cfg(unix)` symlink arm runs on the WSL2 mirror.
- Row 9: on a throwaway junctioned copy (as the report did with `julien-c/dummy-unknown`), `cache delete` removes the junction and leaves every file at the target; `--with-target` removes both after its own prompt and refuses a target whose folder name is not the repo's; a link pointed at an unrelated directory is never removed through `--with-target`.
- Row 10: the README and tutorial captures are regenerated from the release binary, as in v0.12.2.
- On Unix, a cache whose pointers are symlinks or hard links reports zero duplicates (the staged sparse cache behind the README's `du` examples covers it); the `cfg(unix)` paths run on the WSL2 mirror of `ci.yml`, since this machine cannot compile them.

**Implementation notes (2026-10-31, before release).** What the code settled where the decisions above left it open, and what it measured.
- *Decision 4, the size floor: none.* The detector pairs a blob with a same-length snapshot file at any size, and on the maintainer's cache reports **154.16 GiB in 21 repos** against the report's 154.17: the report's table is reproduced row for row (38.30, 22.42, 16.13, 15.60, 11.97, 9.69, 9.54, 7.12 GiB ...), the negative control `mntss/clt-gemma-2-2b-2.5M` reports none, and `du`'s total, 819,504,770,591 bytes across 72 repos, is `du -sb` of the cache less the 195 bytes of `CACHEDIR.TAG` and `.locks`. A floor would only have hidden small copies that are real.
- *Decision 5, `TYPE` column: none; the prefix instead.* The `REPO` column prints a dataset as `datasets/<org>/<name>`, which is the string the commands take, so the listing cannot be misread as a model of the same name and no column is added. `repo_type` is in `--json`.
- *Decision 6, `--sort dup`:* kept; `#` stays each repo's rank by size, since that is what `du <N>` resolves.
- *Pairing by name.* A blob is "pointed at" when a symlink entry's target ends in its file name, as well as by identity where the platform has one; by identity alone every symlinked blob on Windows (Developer Mode) would have read as an orphan.
- *Not in the roadmap:* `du --verify-duplicates` reports per repo on stderr; the figure line is shared with `cache gc`; and the CLI now parses on a 16 MiB worker thread, because the `clap` derive's command builder had come within two flags of Windows' 1 MiB main thread in a debug build and these two overflowed it before `--version` could print.
- *Verified:* the full local gauntlet on stable and on 1.91, and the Linux mirror of `ci.yml` in WSL2 (fmt, both clippy passes, MSRV clippy and tests, tests in both forms), all green; a staged, symlinked Linux cache reproduces the README's `du` block byte for byte with no `DUP` column, and its `du <repo>` on the interrupted download gives `partial downloads 2.73 GiB`.

**candle-mi follows** only if it reads the changed `cache` types: it raises its requirement to `"0.12.5"` for the new `CachedModelSummary` fields; it is otherwise unaffected.

**Deferred to [v0.12.6](#v0126--cache-dedupe-reclaim-the-duplicated-windows-copies-21).** `cache dedupe`, Windows hard-link recognition and prevention, which that section designs: hard links, not dropping blobs; `winapi-util` proposed over `same-file`; byte comparison, with the hash opt-in. #21's open question, whether `huggingface_hub` tolerates a hard-linked pointer, was measured on 2026-10-31 and answered yes. Until then, a hand-made hard link would be reported as a duplicate by the new column on Windows, just as `du`'s totals count it twice.

**Out of scope:** `cache move` (v0.13.0, below: it creates junctions, which `std` cannot do, and moves bytes, which this patch release does not); `cache dedupe` and hard-link creation or recognition; dropping a blob once its snapshot copy is verified (measured tolerated by both tools, and decided against in v0.12.6: it is irreversible and costs a re-download when another revision shares the blob); dataset and Space *downloads* (`--repo-type`), a separate gap, found while archiving a private dataset repo (an unpublished dogfooding note of 2026-10-25); and anything in the [v0.15.0 multi-GPU plan](multi-gpu-roadmap.md).

### v0.12.6 — `cache dedupe`: reclaim the duplicated Windows copies ([#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21)) ✓

**Status: shipped** as v0.12.6 on 2026-11-01 (tag `v0.12.6`, published through Trusted Publishing); [#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21) closed.

**Theme.** v0.12.5 makes the duplicates visible (154.2 GiB in 21 repos on the maintainer's cache, 184.1 GiB in 23 before its cleanup); v0.12.6 reclaims them. It is the work #21 asks for, kept out of v0.12.5 because it needs what that release does not: a way to recognise a hard link on Windows, so that `du`, the `DUP` column and `cache delete` count a hard-linked pointer once. The design was settled with the maintainer on 2026-10-31: **hard links, not dropping the blob.** Both were measured the same day against `huggingface_hub` 1.19.0 and hf-fm `main` (the table is in [a comment on #21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21#issuecomment-6542314176)): a hard-linked pointer and a pointer whose blob was dropped both scan and load cleanly, `hf-fm download-file` reads "Cached" for both, and `du` counts the hard link twice (6.00 MiB for a 3 MiB file). Dropping the blob works for the tools but is irreversible, and costs a re-download when another revision shares that blob, so it stays out.

**Facts checked in source.**
- `hf-hub`'s Windows `create_pointer_symlink` calls `let _ = std::fs::remove_file(&pointer)` before it copies (`hf-hub-1.0.0/src/cache/storage.rs`), and `huggingface_hub`'s `_create_symlink` does `os.remove(dst)` first too. Re-materialising a pointer that is a hard link therefore drops one name. And `std::fs::copy(blob, a hard link to the blob)` fails with a sharing violation on Windows and leaves the blob intact, so even a writer that skipped the removal could not truncate it (a test, below, keeps that true).
- `hf-hub` is called for writing from one place in this crate, `ModelRepo::download_file` ([`src/repo.rs`](../../src/repo.rs), reached from `download.rs`). `symlink_or_copy` has one caller, in the chunked path, and returns early when the destination exists. `download_direct` writes a standalone file straight into the snapshot, with no blob, so it never duplicates anything.
- `finalize_chunked_download` renames its temp file over the blob, so a pointer that already shares the old blob keeps the old file: a re-download of the same etag re-duplicates it until the next `cache dedupe`. Harmless, and worth one line of documentation.
- `huggingface_hub` ≥ 1.32.0 keeps a cache-wide blob store (v0.12.2): `blobs/<etag>` is then a symlink into `<cache>/blobs/xx/<hash>`. A hard link to such a symlink links the symlink itself, which dangles when its relative target is read from the pointer's directory (tested in WSL during review; unverified on Windows, where the store needs symlink rights).

**Compatibility.** Additive, so a patch, on the precedent of v0.12.2 and v0.12.5, with five things stated. A new compiled dependency on every Windows build: `winapi-util` 0.1.11 adds a graph edge but no lockfile package (it is already in `Cargo.lock`, behind an Android build-dependency), declares no MSRV, builds on the 1.91 lane, and is `Unlicense OR MIT`, which `deny.toml` allows. The on-disk layout of new Windows downloads changes (a hard link where there was a copy), visible to `candle-mi` and to the Python tools, which the measurement above shows tolerate it. `du` on Windows opens each file once more (decision 1). `du`'s figures change only for hard-linked layouts, which this release both creates and now counts correctly. And in the Rust API the new functions are additive (`cache::plan_dedupe`, `cache::apply_dedupe`, with `# Errors` sections, and report types that are `#[must_use]` and `#[non_exhaustive]`).

**Decisions** (the author's own, except the hard-link design and decision 1, which the maintainer confirmed; the others are for the maintainer to confirm).

1. *Recognition through `winapi-util`, not `same-file`* (confirmed by the maintainer on 2026-10-31). #21 named `same-file`.
   - Why: `same_file::Handle` is `Eq + Hash`, keeps a file open per entry and offers equality only. The crate under it, `winapi-util` (same author, safe wrappers over `windows-sys`), exposes `volume_serial_number`, `file_index` and `number_of_links` directly, which is `physical_id`'s shape, and holds no handle beyond the call. As `[target.'cfg(windows)'.dependencies]`, no other platform's build changes.
   - Evidence: a spike on 2026-10-31 (a scratch crate on this machine's NTFS volume, Windows 11) confirms it. A blob and a hard link to it report the same `(volume_serial_number, file_index)` with `number_of_links` 2, a plain copy reports a different index and 1, and identity for 2000 files took 163 ms against 154 ms for `std::fs::metadata` alone.
   - Caveat, from `same-file`'s own source: a 64-bit file index is not guaranteed unique on ReFS, which has 128-bit IDs. The identity is therefore `(volume, index, length)`: the `seen` sets in `cache.rs` widen to three `u64`s on every platform (Unix: `(dev, ino, len)`), so a collision between files of different lengths cannot hide bytes from `du`.
   - `number_of_links` is not used for identity (a count above 1 can come from another pointer, not the blob); `cache dedupe` may print it.
   - `same-file` stays the documented fallback.
2. *Command shape:* `hf-fm cache dedupe [REPO_ID...] [--dry-run] [--yes] [--verify]`. It prints the plan per repo (files, bytes), prompts `[y/N]` unless `--yes`, and `--dry-run` previews without a prompt: the grammar of `cache gc` and, since v0.12.5, `cache delete`, including that a numeric index among the arguments prints the repo ID it resolved to, under `--yes` too. The report asked for "dry-run first (the default)"; the prompt gives the same protection and matches its siblings. No argument means every cached repo, as `clean-partial` does. Models only, as `gc` is (v0.12.5 decision 1).
3. *Pairing and verification.* A snapshot entry that is a regular file is a candidate copy; its candidate blobs are the regular files in the same repo's `blobs/` of equal length.
   - A blob that is a symlink (the shared store) is not a candidate; the pair is skipped with the reason "blob lives in the shared store", because a hard link to the symlink would dangle.
   - The copy is streamed against each candidate and must be byte-equal; the first equal one wins. This is conclusive and stops at the first differing byte; it needs no hash.
   - Every copy of a blob is replaced, each by its own link, so a blob with copies from two cached revisions reclaims both. `DUP` (v0.12.5) counts the blob once, so the reclaimed figure equals `DUP` only where each blob has one copy, and is higher otherwise, never lower.
   - A deviation from #21 and the report, which asked for the SHA-256 of the copy against the blob's name for LFS files: byte equality already refuses the case the hash was meant for, a corrupt blob beside a good copy, because they differ. The hash would add only "both equal and both corrupt", where linking loses nothing, at the cost of hashing 154 GiB. `--verify` adds it for those who want it (for a blob named by 64 hex digits; a blob named otherwise, such as a Xet hash if one occurs, is then reported as unverifiable, not corrupt).
4. *The preview is an upper bound.* `plan_dedupe` pairs by length alone and reads no file, so `--dry-run` prints "up to X". `apply_dedupe` does the byte comparison and reports what it reclaimed and what it skipped, with a reason for each (shared store, content differs, in use, volume without hard links, other). The figure that matters, the volume's growth in free space, is the apply figure.
5. *The replacement, one routine for both dedupe and prevention (`link_over(pointer, blob)`).*
   - It re-checks identity immediately before linking, so a stale plan, or a pointer already linked to the blob, is "already linked" and nothing more.
   - It creates a hard link beside the pointer under a temporary name and renames it over the pointer, so there is no moment without a readable pointer. A rename onto a name that is already a hard link of the same file is a no-op on Unix and leaves the temporary name, so the routine removes the temporary name whenever it still exists afterwards.
   - A file that cannot be replaced (open elsewhere, a volume without hard links such as exFAT or FAT32, a different volume) is skipped with its reason and the run goes on.
   - A repo with a partial download or a held download lock is skipped whole (`PartialFile::is_in_use`, the guard `cache gc` uses), because `hf-hub` removes the pointer and copies concurrently with a rename. (Corrected after review: the lock does not cover every such rewrite; see the implementation notes below.)
6. *Prevention, and its limits.* The Windows arm of `symlink_or_copy` tries a symlink, then a hard link through the same routine, then a copy; where a symlink is possible (Developer Mode, elevation) it still wins. After `ModelRepo::download_file`, a pointer that `hf-hub` copied is linked only when hf-fm holds the file's expected SHA-256 from the listing metadata (`download_single_file` has it in `metadata_map`, the lookup that already drives checksum verification), `blobs/<sha256>` exists as a regular file, and the two are of equal length. Never by length alone: a same-size re-upload with new bytes would otherwise be linked to the old blob and serve stale content. A non-LFS file is left as a copy for a later `cache dedupe`.
7. *`du` and its neighbours follow.* `physical_id` gains the path (Unix ignores it) and its Windows arm opens the file for identity; the one call site that passes it as a function item to `and_then` needs a closure. v0.12.5's detector then uses identity on both platforms, replacing "Windows: no identity, none needed". The footer reads "run `hf-fm cache dedupe`" only when the duplicates are in model repos, `gc --dry-run` appends a pointer to the command to the duplicated-bytes line that v0.12.5 already prints, and the by-hand warning that v0.12.5 added is removed, because a hand-made hard link is now counted once.

| Item | Scope | Origin |
|---|---|---|
| 1. Windows identity | Decisions 1 and 7. `physical_id` returns `Some((volume_serial_number, file_index))` on Windows, widened to include the length in every `seen` set. `CachedModelSummary::total_size`'s doc and `physical_id`'s lose "a hard link on Windows is counted twice", and so do the comment at `walk_repo_files`' shared-store set ("`physical_id` is unavailable on Windows") and the `unnecessary_wraps` note that only explained the Unix-only `Some`. `du`'s wall time on the 69-model cache is measured before and after and recorded in the CHANGELOG; the spike put the extra open at about 0.08 ms per file, the order of the `metadata` call `du` already makes. | #21: "the constraint that has to be solved first". |
| 2. `cache dedupe` | Decisions 2 to 5. Library: `cache::plan_dedupe(repo_id)` and `cache::apply_dedupe(&plan)`. Applies on every platform, since an identical copy beside its blob is the same waste anywhere; on a symlinked Unix cache the plan is empty. | #21 proposal 2; report proposal 3. |
| 3. Prevention | Decision 6. | #21 proposal 1; report proposal 4. |
| 4. Neighbours | Decision 7: footer, `gc` hint, removal of the by-hand warning (not before row 1). A deduplicated repo's `DUP` reads 0, and `du <repo>`'s *duplicated* figure falls to 0 and its *total on disk* by the reclaimed bytes. | Report finding 4: a hand-made reclaim leaves `du` wrong the other way, which this release ends. |
| 5. Tests | Both platforms where the layout allows. Hard-link tests run for real on this machine, since hard links need no privilege. Tests that need a symlink (the three layouts in one cache, "leaves a symlinked pointer alone") print `skipped` here, as in v0.12.2, and run only on `windows-latest` and Linux. Specifically: `walk_counts_a_hard_linked_pointer_once` loses its `#[cfg(unix)]` and its "nothing creates these today" doc, which makes it #21's Windows test; dedupe replaces a good copy and then finds nothing; refuses a copy that differs and a length mismatch; skips a shared-store blob and a symlinked pointer; skips a file held open, opened with `OpenOptionsExt::share_mode(0)`, since `std`'s default share mode lets a rename succeed; a stale plan and an already-linked pointer are "already linked" and leave no temporary name; `std::fs::copy(blob, its hard link)` fails and leaves the blob intact; the prevention step links an `hf-hub`-style copy to the blob named by the expected SHA-256 and refuses a same-length blob of other content, and its assertion is "one physical file" (a symlink or a hard link), since the symlink step cannot be forced to fail and `windows-latest` may allow it. The Unix arms of the new code are what the Linux lane and the WSL2 mirror of `ci.yml` check. | `CLAUDE.md`'s CI blind spots; #21. |
| 6. Docs | `clean-up-before-your-disk-fills.md` gains the dedupe walkthrough (recaptured from the built binary), with `cli-reference.md`, the README's command table, an FAQ entry that also says hard-linked files share their bytes (editing one in place changes the other, as a symlink on Unix always did) and `--help`. Stale statements that decision 6 and row 1 change: `upstream-differences.md` (the `symlink_or_copy` description, "the file held twice"), `configuration.md`'s "the repo holds those bytes twice", and the tutorial's explanation of the two totals. The `du` note and tutorial figures belong to v0.12.5; the by-hand warning goes here. | Every figure and sentence the change touches. |

**Implementation order.** Row 1 first, with row 4's neighbours that read its result and the tests that guard it; v0.12.5's detector is wrong on Windows without it. Row 2 next, as library functions and then the command, each with its tests. Row 3 last: it only stops new copies, and everything before it handles the old ones. Row 6 follows the binary.

**Acceptance.** On the maintainer's cache (the figures of v0.12.5: 21 repos, 154.2 GiB duplicated, 69 model repos):
- `cache dedupe --dry-run` writes nothing and prints "up to" a figure at least as large as `DUP`; on this cache they are equal, which `du <repo>` confirms by `listed + duplicated = total on disk` for each repo (one copy per blob).
- `cache dedupe --yes` then reports what it reclaimed and what it skipped with reasons. The volume's free space grows by the reclaimed figure within the cluster slack, which scales with the files replaced (up to one cluster each), not with the repos, `du`'s total falls by the same amount, `DUP` reads 0, and a second run reports nothing to do.
- `hf-fm cache verify` passes on the touched repos that have LFS files (it is single-repo, needs the network, and skips the others; the report asked for "every touched repo").
- Python `huggingface_hub`'s `scan_cache_dir` reports no warnings, `try_to_load_from_cache` loads one repo, and a forced re-download (`hf_hub_download(force_download=True)`) of a file whose pointer is a hard link leaves the blob intact; this last one is a manual check, since its source removes the pointer first. `hf-fm download-file` reads "Cached".
- A fresh download on Windows leaves one physical file for an LFS file, by the chunked path and by the `hf-hub` path alike; a non-LFS file may stay a copy.
- The CHANGELOG records `du`'s time before and after, and the time and read throughput of the dedupe run, which is the cost of comparing 154 GiB against its blobs.

**Implementation notes (2026-11-01, before release).** What the code settled where the decisions above left it open, and what it measured.
- *Decisions 2 to 7, confirmed by the maintainer on 2026-11-01, with three refinements.* Prevention byte-compares the pointer with `blobs/<sha256>` before linking, rather than trusting the name and the length: with `--no-checksum`, a listing that changed between listing and download, or a bit-rotted blob of that name, the roadmap's condition alone would link other bytes. A repo with any partial download or a held lock is skipped whole, not only a recent one, because hf-fm's own `.chunked.part` takes no lock and cannot be seen to be in use. Under `--verify`, a byte-equal pair whose blob is not named by a SHA-256 is linked and counted as unchecked.
- *Where the code lives.* `src/cache/dedupe.rs`, a private submodule of `cache` (so it reuses `physical_id`, `scan_partials` and `download_lock_held` without widening them), re-exported as `cache::plan_dedupe` and `cache::apply_dedupe`. `link_over` links under `<name>.hf-fm-link.tmp` and replaces a leftover of that name only when it is already a link to the same blob. `symlink_or_copy` calls `std::fs::hard_link` directly rather than `link_over`, since its pointer does not exist yet. The Windows identity opens the file with no access rights, as `std::fs::metadata` does, so a file held exclusively is still identified.
- *Not in the roadmap:* `du <repo>` points to the command as the footer does, and a run that links nothing says `Nothing reclaimed`.
- *Measured on the maintainer's cache* (72 repos, 2,839 files, 763.22 GiB, 21 repos holding 154.16 GiB of copies). `du`: 700 ms warm before identity, 980 ms with it, 965 ms after the reclaim. `cache dedupe --dry-run`: up to 155.00 GiB in 231 files. `cache dedupe --yes`: 154.16 GiB reclaimed in 228 files, the `DUP` figure to the byte (165,524,494,120 B), comparing 309.23 GiB in 1 min 34 s (3.29 GiB/s); `C:`'s free space grew by 165,524,770,816 B, 270 KiB more (cluster slack over 228 files); `du`'s total fell from 819,504,770,591 B to 653,980,276,471 B, by exactly the reclaimed bytes, and `DUP` reads 0.
- *Where acceptance came out differently.* The preview is not equal to `DUP` on this cache, and a second run does not report nothing to do. `google/gemma-scope-2b-pt-transcoders` holds 27 snapshot files of one length (302,131,416 B) and only 24 blobs: three files are stored in the snapshot alone. Length pairing counts all 27 (7.60 GiB against `DUP`'s 6.75 GiB); the comparison links 24 and leaves three with "no blob of its length holds the same bytes", and every later run compares those three again (144 MiB read, well under a second) and says `Nothing reclaimed`. Both behaviours are correct for a plan that reads nothing, and are documented.
- *Checked against the tools.* `huggingface_hub` 1.19.0's `scan_cache_dir` on the reclaimed cache reports one warning, which predates it (`sentence-transformers/all-MiniLM-L6-v2` holds only hf-fm's header cache, with no `snapshots/`); `try_to_load_from_cache` returns a deduplicated `Phi-3.5-mini-instruct` shard (`st_nlink` 2) whose safetensors header parses. In a throwaway `HF_HOME`, after `cache dedupe` of `julien-c/dummy-unknown`, `hf_hub_download(force_download=True)` left all three LFS blobs hashing to their names, and `hf-fm download-file` read `Cached at`. `cache verify` passes on four of the touched repos (`Qwen/Qwen3-0.6B-Base`, `bartowski/Qwen2.5-0.5B-Instruct-GGUF`, `google/gemma-scope-2b-pt-res`, `kuleshov-group/mdlm-owt`); the other 17 were not re-hashed. A fresh `julien-c/dummy-unknown` download leaves 2.2 KiB of non-LFS copies by the `hf-hub` path (276.5 KiB before) and none by the chunked path.
- *After review (2026-11-01).* Two reviews of the branch, one of the code and one of the docs, found no path that loses or mislinks a file, and the following, all fixed before release. Decision 5's reasoning about the lock was too strong: `hf-hub` 1.0 holds its download lock across rewriting a pointer only for a fresh non-Xet download, and rewrites it with no lock on the Xet path, when the blob is already there, and in its snapshot cache mode; what keeps such a race harmless is that `std::fs::copy(blob, its hard link)` fails on Windows (a test guards it), so the lock check only keeps the run out of the way of downloads it can see, and is now made before each file rather than once per repo. On Windows the usual "in use" (a pointer opened without delete-sharing, as Python opens files, or a read-only one) makes the rename fail with "access denied", which was reported as an opaque error and is now "in use or read-only". The prevention step had run inside the download timeouts and on cache hits; it now runs after the download is logged, outside the timeouts, and only for files the call fetched. A temporary link a crash leaves in `snapshots/` is now named per process (`<name>.hf-fm-link.<pid>.tmp`), listed by the next plan and removed. A copy hard-linked under several names is reclaimed once, by its link count. The repo-level skip says to wait for a running download (a held lock) or to run `clean-partial` (a partial), and no longer ends with "Nothing to reclaim: no snapshot file is a separate copy". One finding was kept as designed: when one blob of the copy's length cannot be read and the others differ, the error is the reason given, because the unread blob may be the match.
- *Verified:* the full local gauntlet on stable and on 1.91 before each commit, `cargo doc -D warnings` on both feature sets, and the Linux mirror of `ci.yml` in WSL2 (fmt, both clippy passes, MSRV clippy and tests, tests in both forms; 273 library tests, the symlink-dependent ones running for real, as they print `skipped` on this Windows machine).

**Out of scope:** dropping the blob (decided against above); sharing identical payloads *across* repos, which hard links could also do, but which changes the unit of work from a repo to the whole cache; reclaiming duplicates in dataset and Space repos (v0.12.5 lists them; dedupe is models-only, so the footer's pointer to the command appears only for model repos); hard links on a volume that does not support them, beyond skipping with a reason; and anything in the [v0.15.0 multi-GPU plan](multi-gpu-roadmap.md).

### v0.13.0 — `cache move <REPO_ID> <DIR>`: relocate a repo to another disk ✓

**Status: shipped** as v0.13.0 on 2026-11-07 (tag `v0.13.0`), after the real 159 GiB move below.

Asked for by the [second addendum](../dogfooding-feedbacks/hf-fm-dogfooding-du-duplicates-cache-cleaning.md) (finding 5): the whole relocation in one command, copy, verify by hash, junction, keep or drop the original, for what the maintainer does by hand today (`robocopy`, `sha256`, `mklink /J`) and next needs for the 159 GiB `mntss/clt-gemma-2-2b-2.5M`. Scheduled as v0.13.0 on 2026-10-31 (the multi-GPU release moved to v0.14.0). It is a minor release, not a v0.12.5 item, because it does not fit a patch, for three reasons found in source:
- **`std` cannot create a junction.** `std::os::windows::fs::symlink_dir` makes a symlink, which needs Developer Mode or elevation; the report's "no admin rights" holds for `mklink /J` only. A junction needs `FSCTL_SET_REPARSE_POINT` (`unsafe`, or a small crate such as `junction`) or a `cmd /c mklink /J` subprocess. Each is a dependency or `unsafe` decision, the kind v0.12.6 weighs for `winapi-util`.
- **It moves bytes, so it can lose them.** Copy, verify, swap and drop need a crash-safe order (the original kept until the link and the target both verify), a refusal when the repo is in use (`PartialFile::is_in_use`, as `dedupe`), and a plan that survives an interrupted 159 GiB copy.
- **It composes with `cache dedupe`**, as the report says: copied naively, a hard-linked blob and its pointer become two files on the target. Preserving the link needs v0.12.6's identity and `link_over`, so it follows them.

It builds on v0.12.5's relocated-repo detection (decision 7) and on `delete`'s `--with-target` guard (decision 8).

**Command.**

```
hf-fm cache move <REPO_ID|N> <DIR> [--dry-run] [--yes] [--keep-original]
hf-fm cache move <REPO_ID|N> --back [--dry-run] [--yes] [--keep-original]
```

`<DIR>` is the parent directory: the repo lands at `<DIR>/<folder>` (`D:\hf-cache\models--gpt2`, as the report did it), so the target keeps the folder name that `cache delete --with-target` checks. It is created if missing, and the preview says so. The argument resolves as `cache delete`'s do (`resolve_repo_arg`, `resolve_index`): an index prints the repo it resolved to, `--yes` or not, and a dataset or Space is `datasets/org/name` or `spaces/org/name`. The preview gives the source and destination, the files and bytes to copy, the hard links kept, what an earlier interrupted run already copied, the destination's free space, and what happens to the original; it prompts `[y/N]` unless `--yes`, and `--dry-run` stops there. The result states the free space, before and after, of the volume the bytes leave (the cache's, except for `--back`), which the [dedupe note](../dogfooding-feedbacks/hf-fm-dogfooding-dedupe-reclaimed-vs-volume.md) asks of every reclaim.

**Compatibility.** A minor release for the reasons above; additive everywhere else. A new compiled dependency on Windows builds (`junction`, decision 1). `du`'s text and `--json` gain one line and one field (row 4); no existing key changes meaning. In the Rust API, new functions with `# Errors` sections and new types that are `#[must_use]` and `#[non_exhaustive]`.

**Decisions** (confirmed by the maintainer on 2026-11-07).

1. *Junction creation: the `junction` crate.* `junction` 2.1.0 (MIT, MSRV 1.85, published 2026-09-24) as a `[target.'cfg(windows)'.dependencies]` entry with `default-features = false`: its default feature, `unstable_admin`, asks for the backup and restore privileges when opening a directory is refused, which a non-administrator does not hold; without it, it asks for none beyond what creating a directory needs. Its `windows-sys` 0.61 is already in `Cargo.lock`, and it adds `scopeguard` alone. A `cmd /c mklink /J` subprocess was rejected (cmd.exe expands `%VAR%` even inside quotes, and its errors are localised text), and so was a symlink first with the junction as fallback (two layouts in the wild instead of one). Unix uses `std::os::unix::fs::symlink`. `junction::create` makes the directory before it sets the reparse point and leaves it empty when the second step fails, so the caller removes it.
2. *The original is dropped once the link has been checked; `--keep-original` keeps it* at `<cache>/.hf-fm-move/<folder>`. Freeing the cache's disk is the point of the command, so the default frees it; the prompt names what goes, and `--dry-run` previews it. The dot prefix keeps every hf-fm listing from reading the directory as a repo.
3. *Verification hashes both sides.* Each source file is hashed with SHA-256 while it is copied; the copy is flushed (`sync_all`), read back and hashed, and the two digests must agree. That is one read of each side, against three for a byte comparison after the copy (the `cache dedupe` precedent), which would read the source twice. A blob whose name is 64 hex digits is also checked against its name, for free; a mismatch means the cache's own copy is corrupt, is reported as such with a pointer to `cache verify`, and does not stop the move, since moving the bytes faithfully makes nothing worse. Reading the copy back right after writing it can be served by the operating system's cache, so this proves the copy path, not the medium, as the report's `sha256` by hand did.
4. *Scope: any repo type, a repo already relocated, and the way back.* Datasets and Spaces move as models do, since the command acts on the directory alone (the report counted 34.5 GiB of datasets). A repo already behind a link moves again (`D:` to `E:`), and `--back` brings a relocated repo's bytes back into the cache and replaces the link with them, which is the undo the report's "keep or undo the move" asks for. Several repos per call stay out (the roadmap's title is single-repo, and `<DIR>` as the last of several positionals reads badly).

**Design** (the author's, on the decisions above).

*Three cases, one engine.* Let `C` be the repo's cache entry and `T` the directory a link resolves to.

| Case | `C` before | Bytes copied from | After |
|---|---|---|---|
| Relocate | a directory | `C` | `C` is a link to `<DIR>/<folder>` |
| Move again | a link to `T` | `T` | `C` is a link to `<DIR>/<folder>`; `T` dropped, or kept |
| Back (`--back`) | a link to `T` | `T` | `C` is a directory in the cache; `T` dropped, or kept |

`T` is deleted by the drop, so before the second and third cases it must pass the checks `cache delete --with-target` makes (`checked_link_target`): its final component is the repo's folder name, and it holds `blobs/` or `snapshots/`. A link pointed at anything else is refused, as in v0.12.5's decision 8.

*A crash-safe order, recoverable from the filesystem alone.* No journal: every intermediate state has a name that a later run recognises. The staging directory is `<parent of the destination>/.hf-fm-move/<folder>.partial`, on the destination's volume, so its last step is a rename; the cache entry is set aside as `<cache>/.hf-fm-move/<folder>.swap`.

1. *Preflight* (`plan_move`, which reads only). The repo is cached and no download is in progress (`download_in_progress` of v0.12.6: a partial download, or a download lock another process holds). No link inside the repo points outside it or by an absolute path: `huggingface_hub`'s cache-wide blob store (v0.12.2) links each blob to `../../blobs/…`, which would dangle once the repo is elsewhere, so such a repo is refused, with the links named. `<DIR>` is not inside the cache or the repo. `<DIR>/<folder>` does not exist already: it may be an unrelated or a stale copy, and is never merged into. With `--keep-original`, no kept original may be in the way. The destination's free space (`fs2::available_space`) covers the bytes still to copy. A destination on the source's own volume frees nothing there; it is warned about, not refused.
2. *Probe*, before any byte moves. A link is created and removed at `<cache>/.hf-fm-move/<folder>.probe`, pointing at `<DIR>`, and, when the repo holds hard links, a hard link is tried in the staging directory. A volume that cannot hold the junction (a network share, FAT32) fails here rather than after 159 GiB; a volume without hard links is accepted, the linked names then being copied as separate files: the probe checks the free space again with their bytes added, and the result reports them.
3. *Copy into staging*, in path order, so `blobs/` comes before `snapshots/`. A directory is created; a link inside the repo is recreated with the same relative target; a file whose `physical_id` was already copied becomes a hard link to that copy, so a deduplicated repo stays deduplicated (the composition the report asks for); any other file is streamed into `<name>.hf-fm-copy.tmp` with the hashing of decision 3, given the source's modification time (`File::set_times`, so `cache gc --older-than` judges a repo brought `--back` by its age, not by the move) and permissions, and renamed to its name.
4. *Resume.* A staged file at its final name with the source's length and modification time is trusted, since it got that name only after its digests agreed (rsync's quick check: a `refs/main` that changed between two runs keeps its length of 40 and has a newer time, so it is copied again). A leftover `.tmp` is overwritten. Staged entries the source no longer holds are removed before the swap.
5. *Re-check the source.* Its tree is walked again, metadata only, and compared with what was copied (path, kind, length, modification time), and `download_in_progress` is asked again. A change aborts the run with the staging kept, so the next run copies only the difference.
6. *Swap.* `C` is renamed to the aside (the directory itself, or in the second and third cases the link itself, never what it points at). The link `C` is created, and the staging renamed to `<DIR>/<folder>`; for `--back`, the staging is renamed to `C` instead. A failure renames the aside back. On Windows, renaming a directory with a file open inside it is refused; the error says the repo is in use and that a rerun resumes the copy.
7. *Check through the link.* `relocated_target(C)` is the destination, and a walk through `C` matches what was copied. A mismatch undoes the swap as in step 6.
8. *Drop or keep.* The drop removes the aside: a directory, or for a link the guarded `T` and then the link. `--keep-original` renames a directory aside to `<cache>/.hf-fm-move/<folder>`, or, for a link, removes it and says where `T` stays.

*Recovery.* The next `cache move` of the same repo finds what an interrupted one left. An aside with `C` missing, or with `C` a link that does not resolve, means the crash came before the swap was complete: the aside is put back, and the move starts again with the staged files counted as copied. An aside with `C` resolving to a complete destination means it came during the drop, which is finished. Either is reported.

| Item | Scope | Origin |
|---|---|---|
| 1. Library | `cache::plan_move(repo_type, repo_id, dir)`, `cache::plan_move_back(repo_type, repo_id)`, `cache::apply_move(&plan, keep_original)` and `cache::apply_move_with_progress(…, on_event)` (the `verify_cache_with_progress` shape), in a private `cache/relocate.rs` re-exported as `dedupe` is. `MovePlan`, `MoveReport`, `MoveKind`, `MoveEvent`, all `#[non_exhaustive]`. One `create_dir_link` for both platforms; a volume identity (Unix `st_dev`, Windows the volume serial number through `winapi-util`) for the same-volume warning. | Report finding 5. |
| 2. `cache move` | The command above, with a byte progress bar on a terminal and one line per file otherwise. | Report finding 5. |
| 3. Tests | Temp caches, as the dedupe tests do. Relocate, keep, move again and back; a hard-linked pointer stays one file (runs for real here, as hard links need no privilege); symlinked pointers are recreated (`skipped` here, run on `windows-latest` and Linux); refusals (a shared-store link, an existing destination, a destination inside the cache, a partial download, a `T` not named like the folder); resume (a trusted file, a same-length stale one, an extra one, a leftover `.tmp`); a blob not matching its name moves and is reported; both recovery states; a swap that fails is undone. The CLI: `--dry-run` writes nothing, a move and its `--back` in a temp `HF_HOME`, the `<DIR>`/`--back` conflict, an index. | `CLAUDE.md`'s CI blind spots. |
| 4. `du` sees what is set aside | `du`'s footer names the bytes in `<cache>/.hf-fm-move/` (a kept original, or what an interrupted move left), which no listing counts, and `du --json` gains `move_leftover_bytes`. A 159 GiB kept original must not be invisible. | The v0.12.2 lesson: totals disagree for a stated reason, never a silent one. |
| 5. Docs | The cache tutorial gains the walkthrough (captured from the built binary on a throwaway repo), with `cli-reference.md`, the README's command table, an FAQ entry ("move a model to another disk": junction or symlink, what `huggingface_hub` sees, its `scan_cache_dir` warning about `.hf-fm-move/` while it exists) and `--help`. | Every figure and sentence the change touches. |

**Implementation order.** The library and its tests first; the command and `du`'s line next; the docs follow the binary.

**Acceptance.**
- On a throwaway repo in a temp `HF_HOME` on `C:`, moved to `D:`: the cache entry is a junction (`dir /AL`), `du` marks it with its target and splits the volumes, `huggingface_hub`'s `scan_cache_dir` and `try_to_load_from_cache` read it through the junction, `cache verify` passes, and `C:`'s free space grows by the repo's bytes within cluster slack. `--back` restores a directory with the same files and modification times, and frees `D:`.
- An interrupted copy (the process killed mid-file) resumes and copies only what was missing; a killed swap is recovered by the next run.
- A deduplicated repo moves with its hard links (`du`'s `DUP` stays 0 and its total is unchanged).
- The `cfg(unix)` arms run on the WSL2 mirror of `ci.yml`.

**Implementation notes (2026-11-07, before release).** What the code settled where the design left it open, and what it measured.
- *Where the code lives.* `src/cache/relocate.rs`, a private submodule of `cache` re-exported as `dedupe` is, which reuses `physical_id`, `scan_partials`, `dir_bytes` and three helpers `dedupe.rs` now shares (`read_full`, `rename_error`, and a download-lock check keyed by folder name, since a moved repo's `parent()` is not the cache). `apply_move` plans again after dealing with what an interrupted move left, and refuses to go on if the move it finds is not the one previewed. The guard on a link's target repeats the checks of the binary's `checked_link_target`, since a library cannot call into its binary.
- *Found by the end-to-end run, fixed before release.* The maintainer's `C:` and `D:` report the same volume serial number (`84AB-E302`, a cloned disk), so the first build called a move from `C:` to `D:` a same-volume move. On Windows the volume identity is now the serial number together with the drive the canonical path names (`dc4894d`). The same coincidence could in principle make `physical_id` match two files on the two drives, but every walk that compares identities stays inside one repo, which a move keeps on one volume, so no figure is affected today. And the `--back` preview measured the destination's free space through the link it was about to replace, on the other disk; it now measures the cache.
- *Not in the roadmap:* `du --tree` reports the `.hf-fm-move/` bytes too; the result line states the change in free space as well as both figures, since a rounded figure hides a small move; the emptied `.hf-fm-move/` directories are removed; an empty `<DIR>` that `--back` leaves is not (the user named it).
- *Measured on this machine* (release build, `HF_HOME` in a temp directory on `C:`, destination `D:\hf-fm-move-test`; the real cache was not moved). `julien-c/dummy-unknown`: 18 files, of which 15 copied and 3 recreated as hard links (the links v0.12.6's prevention step made at download); `dir /AL` shows the junction; `du` marks it and prints `By volume: D: 278.9 KiB · C: 0 B`; `huggingface_hub` 1.19's `scan_cache_dir` reports no warning and `try_to_load_from_cache` resolves to `D:`; `cache verify` passes (3 LFS files); `download-file` reads `Cached at`; a pointer deleted on `D:` is downloaded again through the junction and lands on `D:`; `--back` restores the directory and frees `D:`. With an original kept, `scan_cache_dir` gives one warning, naming `.hf-fm-move` as "not a valid HuggingFace cache directory", and still reads the repo. A staged 3 × 1 GiB repo, killed 5 s into its move, left two files at their final names, the third as a `.tmp`, and the cache untouched; the dry run then counted 2.00 GiB already copied, and the resumed run copied 1.00 GiB in 2.0 s and `C:` gained 3.00 GiB; `--back` copied 3.00 GiB in 4.9 s and `D:` gained 3.00 GiB, about 0.6 GiB/s of payload with every byte written once and read twice. A `--dry-run` of `mntss/clt-gemma-2-2b-2.5M` on the real cache (159.05 GiB, 54 files) read only and wrote nothing.
- *The real move* (2026-11-07, release build of `1082479`, after the audit fixes). `mntss/clt-gemma-2-2b-2.5M`, 159.05 GiB in 54 files with no blobs or links (its files sit in `snapshots/`), moved from `C:` (Samsung 990 PRO, NVMe) to `D:\hf-cache` (Intel SSDPEKNU010TZ, NVMe) with `--keep-original` in 14 min 19 s, about 190 MiB/s of payload with each byte written once and read twice. `dir /AL` shows the junction, and `du` marks the repo and splits `By volume: C: 449.50 GiB · D: 159.56 GiB`. `cache verify` then read the copy from `D:` (159 GiB, more than the machine's 64 GB of memory, so from the disk) in 2 min 27 s: 52 SHA-256 OK, 0 mismatch; its 27 "missing" are `features/*.bin` never downloaded, absent from the original too. The kept original was then deleted by hand, and `C:` gained the 159 GiB. The run also showed `du`'s leftover line with a run of spaces mid-sentence, three string literals having lost their line continuations to a scripted edit (`63a0ddc`, with tests that now assert the sentences whole).
- *Audit follow-up (2026-11-07, before release).* A fresh-eyes consistency audit after the last commit found the recovery too trusting, and the fixes followed in two commits. A move cut short between setting the entry aside and linking it back left the aside as the only copy while `du` advised deleting `.hf-fm-move/`, and `--back` refused to put it back. Now the entry counts as swapped only when it reads as a repo (`blobs/` or `snapshots/`), so the empty directory `junction::create` leaves when cut short is put back rather than taken for a finished swap. A link to a volume that is not there (a drive unplugged) is refused, never restored over. An original is renamed to `<folder>.drop` before it is deleted, so a `.swap` is always whole. An interrupted drop is finished only once the entry holds every file the original holds, and an original still in the way stops the next move before it copies. `--back` puts a set-aside directory back and does nothing more. `cache::stranded_moves` names what is set aside, `du` warns about it, and `du --json` lists it under `stranded_moves`. The probe now links the cache to the staging directory and reads a file through it, then removes the cache's emptied `.hf-fm-move/`: a junction to a share is created without complaint and only fails when followed (error 4392), which the first probe could not see. On Windows a network destination is also refused at plan time, so `--dry-run` says so. The check through the new link compares with the staged tree rather than the source's times, which a FAT32 or exFAT volume rounds; a staged file's time is trusted to within two seconds for the same reason. A sharing violation, a lock violation or a mapped file gets the "in use" message, as `ACCESS_DENIED` did, now worded as possibly a permission problem too. Plus conventions: `# Errors` sections in bullet form, `BORROW` annotations, `failed to <verb>: {e}` wording, a doc comment `MoveFlags` had split off `run_cache_path`, and the help text's `datasets/` given for Spaces.
- *Measured by the audit follow-up.* A move to `\\localhost\C$\…` (the admin share, a real UNC destination) from the build before the plan-time refusal copied everything, then failed the check through the link and was undone, with the cache entry whole and the copy kept for a resume; with the new probe it fails before copying, and with the plan-time refusal the dry run refuses it. (Git Bash's MSYS layer turns a leading `\\` into `\`, so a UNC path typed there reaches hf-fm as `\localhost\…`, which Windows reads as a folder on the current drive; PowerShell and cmd pass it intact.)
- *Where acceptance stands.* Measured: the junction, the tools reading through it, `cache verify`, the free space within slack, `--back`, an interrupted copy resuming, and hard links surviving a move. The `cfg(unix)` arms ran on the WSL2 mirror of `ci.yml`, all steps green, with the symlink tests running for real (they print `skipped` here). Covered by unit tests only, not on real disks: a swap cut short and recovered (each state, including the empty directory of a cut-short junction and a link to a missing volume, is staged by hand in the tests), a swap that fails and is undone, and a volume that cannot hard-link (no such volume here). Not tested at all: a FAT32 or exFAT destination. Run: the real 159 GiB move (above).

**Out of scope:** several repos per call; repos linked into `huggingface_hub`'s cache-wide blob store (refused, not rewritten); moving the whole cache, which `HF_HOME` already does; a destination on a network share (refused at plan time on Windows, and by the probe as a backstop); and anything in the [v0.15.0 multi-GPU plan](multi-gpu-roadmap.md).

---

### v0.13.1 — `du` names the links that do not resolve (the 2026-12-05 SSD swap) ✓

**Status: shipped** as v0.13.1 on 2026-12-05 (tag `v0.13.1`), the day of the note it answers.

Asked for by the [SSD-swap note](../dogfooding-feedbacks/hf-fm-dogfooding-ssd-migration-dangling-junctions.md). The disk behind `D:` was replaced, and the two repos that v0.13.0's `cache move` had put there were copied to the new disk by robocopy. While the new disk was still `E:`, both junctions pointed at a `D:` that did not exist. `hf-fm du` then listed 71 repos and 459.29 GiB, exited 0 and said nothing; with `D:` back it listed 73 repos and 618.86 GiB. A user would conclude that `gpt2` and the 159 GiB CLT had never been downloaded, or had been deleted.

The cause is one line. `du_listing` (in the binary) keeps a repo only if it has bytes, files or a partial download. A link whose target is gone walks to zero of each, so it is dropped. That list feeds `du`, `du --tree`, `du --json` and every `<N>` index. `cache gc` is already safe: `relocated_target` falls back to `read_link`, so the dangling repo still counts as relocated, and gc skips it.

The note has four findings. This patch takes finding 1 (`du`), finding 4 (an outside copy flattens hard links: documented) and the wording point (`MISSING` reads as "lost"). Findings 2 and 3, the drive letter a junction stores and re-pointing a link at a copy already in place, change how `cache move` writes links, and are [v0.14.0](#v0140--cache-move---relink-and-junctions-that-follow-their-disk).

**Command.**

```
hf-fm du [--strict]
```

**Compatibility.** A patch, additive throughout:
- `du` text gains rows and one footer line. `--json` gains one per-repo key, written only when true. `--strict` is new and opt-in.
- `cache verify`'s text changes one word, `MISSING` to `not cached`. There is no `--json` for verify, so no machine-readable value changes.
- The Rust API gains two functions. `CachedModelSummary` is not `#[non_exhaustive]`, so it gains no field.

**Decisions** (confirmed by the maintainer on 2026-12-05).

1. *Detection follows the link.* A cache entry is dangling when `symlink_metadata` says it is a link and `Path::exists` on the entry, which follows the link from where it sits, is false. A check on `symlink_metadata` alone would repeat the mistake the note found in PowerShell's `Test-Path`, which reports True for a dangling junction.
2. *Dangling rows sort last.* `du_listing`'s sort is by size and stable, so a 0-byte row lands after every repo with bytes, and the readable repos keep the indices 0.13.0 gave them (the plan said "no existing index moves"; compared with the disk present, the repos below the missing one's real size move up one, since that size cannot be read). The rows count in `total (N repos)`, so the footer's count matches the indices.
3. *The exit code changes only under `--strict`.* By default `du` still exits 0 and reports; `du --strict` exits non-zero after its normal output when a link does not resolve. `status --strict` is a v0.14.0 candidate.
4. *`status` keeps its `MISSING`.* There it is the "still to download" column of a Hub listing, with the JSON state `"missing"`. Only `cache verify`, where the note read it as "lost", says `not cached`.

| Item | Scope | Origin |
|---|---|---|
| 1. Library | `cache::relocated_target_missing(repo_dir) -> bool` and its ID-addressed twin `cache::repo_relocated_target_missing(repo_type, repo_id)`, shaped like `relocated_target` and `repo_relocated_to`. | Decision 1. |
| 2. `du` lists the row | The row prints `—` for its size and files, then `→ <target>  TARGET MISSING`. The footer adds one line, `N repos behind links that do not resolve; their bytes are not counted`, with what to do: reconnect the disk under the same letter, or remove the link with `cache delete <N>`. `du --tree` gets the same, `du --json` gets `"target_missing": true` on such a repo, and `du <REPO|N>` says that the link does not resolve, instead of "No cached files found". | Finding 1. |
| 3. `du --strict` | Exits non-zero, naming the count, when any link in the listing does not resolve; with `du <REPO>`, when that repo's does. Text, `--tree` and `--json` print in full first. | Finding 1 ("a `--strict` mode … could exit non-zero for scripts"). |
| 4. Honest messages elsewhere | `cache path` and `cache verify` on such a repo say that its cache entry is a link to `<target>`, which does not resolve, not that it "is not cached". `status` without an argument shows `TARGET MISSING` instead of `ok`; `status <repo>` names the dangling link instead of listing every file as missing. | Finding 1. |
| 5. `cache verify` wording | `not cached` replaces `MISSING`, on each line and in the summary. The library's `VerifyStatus::Missing` keeps its name. | The note's wording point. |
| 6. Docs: moving the disk itself | One section, at `cache move` in `cli-reference.md`, with a pointer from `cache dedupe`, plus the FAQ and the cache tutorial. (a) robocopy, Explorer, `cp` without `-a` and `rsync` without `-H` copy a hard link as two files, so a repo `cache dedupe`'d before the copy is inflated again: rerun `cache dedupe`. (b) A junction or symlink stores a path with its drive letter, so give the new disk the old letter **before** reconnecting the old disk; otherwise the links silently resolve to the old copy. (c) Check with `du` (no `TARGET MISSING`, or `--strict`) and `cache verify <repo>`. (d) Until v0.14.0, a letter that cannot be kept means `cache delete <repo>` (which removes only the link) and a link made by hand. Also the `du --json` schema in `cli-reference.md`, which lacks `stranded_moves` today. | Finding 4. |
| 7. Tests | The CLI tests stage a relocated repo with `mklink /J` (no privilege needed, so they run here) and delete or rename its target. They check: the row and the footer sentence, asserted whole; the row's place and the indices before it; the JSON key and its absence on a live link; `--tree`; `--strict` on a dangling and on a live link; `status`; the `cache path` and `cache verify` errors; and a target renamed back. Unit tests cover item 1 on a plain directory, a missing path, a live link and a dangling one. | `CLAUDE.md`'s CI blind spots. |

**Implementation order.** The library function, then `du` and `--strict`, then the other messages and the verify wording, the docs last, from the built binary.

**Acceptance.**
- A release build in a temp `HF_HOME` on `C:` reproduces the note. A small repo is moved by `cache move` to `D:`, and its target is renamed away. `du` lists it last as `TARGET MISSING` with the footer, `--json` flags it, `--strict` exits non-zero, `du <N>`, `cache path`, `cache verify` and `status` say why, and `cache delete <N>` removes the link. Once the target is renamed back, everything is as before, and `--strict` exits 0.
- On the maintainer's real cache, `du` is unchanged (73 repos, 618.86 GiB), and `cache verify gpt2` reports `10 not cached`.

**Implementation notes (2026-12-05, before release).** What the code settled, and what it measured.
- *Where the code lives.* `cache::relocated_target_missing` sits beside `relocated_target` in `src/cache.rs`; the binary's `target_missing` applies it to a listed repo, `print_target_missing_footer` serves `du` and `du --tree`, `strict_verdict` those two and `du <repo>`, and `unreadable_repo_error` gives `cache path`, `cache verify` and `status <repo>` one wording.
- *Found while writing it, not in the plan.* A bare name such as `gpt2` was accepted only when `is_dir` held, which follows the link, so `du gpt2` on the note's own repo would have said it was not a valid repo ID; `is_cache_entry` now accepts a dangling link too. The `cache delete` preview of such a repo said "its 0 B stay at", and now says that whatever is behind the link cannot be reached and is not touched. The FAQ's table of contents lacked v0.13.0's "How do I move a model…" entry, added with the new one.
- *Found by the end-to-end run, fixed before release* (`d9ac39b`). `cache gc`'s list of skipped relocated repos printed `0 B` for a dangling one; it reads `TARGET MISSING`, a display change only, so the out-of-scope line below holds for what gc does. And decision 2's "no existing index moves" holds only against 0.13.0, which left the repo out: with the disk present, the repos below the missing one's real size sit one place lower, since that size cannot be read while it is gone.
- *Measured* (release build of `a2ca481`, temp `HF_HOME` on `C:`). `julien-c/dummy-unknown` was moved by `cache move` to `D:\hf-fm-e2e`, and that directory renamed away. `du` listed it as row 2 of 2 with `—`, its target and `TARGET MISSING`, `1.4 KiB  total (2 repos, 1 file)` and the footer, exit 0; `du --json` set `target_missing` on it alone; `du --strict` exited 1 with `1 repo behind a link that does not resolve (--strict)` (since reworded `1 repo is behind …`, as the footer is); `du --tree`, `du 2`, `cache path 2`, `cache verify`, `status`, `status 2`, `cache delete 2 --dry-run` each gave the new wording, and `cache gc --dry-run` skipped it (its `0 B` there led to `d9ac39b`, whose label the CLI test checks). With the directory renamed back, `du --strict` exited 0, `cache verify` passed (3 SHA256 OK, 5 skipped, 0 not cached), and `--back` brought the repo home. On the real cache, `du` printed byte for byte what the installed 0.13.0 prints (73 repos, 618.86 GiB) and `du --strict` exited 0; `cache verify gpt2`, read through its junction from the new 4 TB disk, reported `26 files: 1 SHA256 OK, 0 mismatch, 15 skipped, 10 not cached`, the note's figures.
- *Consistency pass (2026-12-05, before release).* A fresh-eyes review of the whole change set found, and the release commit fixes: `status --json` had no flag where `status` printed `TARGET MISSING` (it now writes `target_missing`, tested); the "moving the disk itself" section had swallowed the `cache path` and `cache verify` examples in `cli-reference.md` (it is now a section of its own, in the table of contents); a forward-looking v0.14.0 for the multi-GPU flags in a `Cargo.toml` comment; the CHANGELOG's "the other commands" claim, which `inspect --cached` does not meet (narrowed, and that gap stated); and "listed last", which holds against repos with bytes, while `du_listing` also keeps a relocated repo whose link resolves to an empty directory, now a `0 B` row (stated in the CHANGELOG and the CLI reference). Item 2's footer shipped as `TARGET MISSING = N repos are behind links that do not resolve, so their bytes are not counted above.`, followed by what to do. Item 7's "absence on a live link" is now checked once the link resolves again; acceptance's `cache delete <N>` removing the link was measured as a dry run and is covered for real by `cache_delete_with_target_on_a_dangling_link_points_at_the_flagless_form`.
- *Not tested:* a real unplugged disk (renaming the target stands in for it: either way the target cannot be read, which is all `Path::exists` asks); the `cfg(unix)` path, which is plain `std` with no new `cfg` code, beyond the Linux CI lane; `inspect --cached` and `diff --cached` on a dangling link, which keep their 0.13.0 messages.

**Out of scope:** re-pointing a link (v0.14.0); volume-GUID link targets (v0.14.0); any change to `cache gc`, which already skips such a repo; `status --strict`.

---

### v0.14.0 — `cache move --relink`, and junctions that follow their disk ✓

**Status: shipped** as v0.14.0 on 2026-12-07 (tag `v0.14.0` on `9dbc9cc`), after the maintainer relinked the two repos of the note on the real cache (below). Implemented the same day along the *Implementation plan* below, with the notes and measurements after it. v0.13.1 shipped on 2026-12-05. The design was reviewed on 2026-12-07 against the code and the tools it depends on, and the maintainer confirmed its decisions the same day (below). The spike (item 3) passed the same day, so item 2 is in: its results are under *Spike results*, and the fixes they call for are part of item 2.

The [SSD-swap note](../dogfooding-feedbacks/hf-fm-dogfooding-ssd-migration-dangling-junctions.md)'s findings 2 and 3:
- *A junction stores a drive letter.* The new disk had to be re-lettered `E:` to `D:` before the old one was reconnected. Otherwise the old disk would have taken `D:` back, the junctions would have resolved again to the old copy, and every check would have passed on the wrong bytes.
- *Nothing re-points a link at a copy already in place.* `cache move` copies again (159 GiB here), and needs a readable source, which a dangling link does not have.

It is a minor release because it adds a mode to a command that replaces links, and because it changes the link format that `cache move` writes.

**Command.**

```
hf-fm cache move <REPO_ID|N> <DIR> --relink [--dry-run] [--yes]
hf-fm status [<REPO_ID|N>] --strict
```

`--relink` is a flag on the same `<DIR>` positional as a plain move, so `<DIR>` keeps its meaning: the parent, the repo being at `<DIR>/<folder>`. It conflicts with `--back` and `--keep-original`: a relink copies nothing and deletes nothing, so it has no original to keep.

**Compatibility.** A minor release, additive except for the link format:
- *New links name the volume, not the letter* (decision C). A tool that reads a junction's raw target (`read_link`, `fsutil reparsepoint query`, PowerShell's `Target`) sees `\\?\Volume{GUID}\…` instead of `D:\…`. Windows, `hf-hub` and `huggingface_hub` follow the link either way (the spike shows it). Links that v0.13.0 wrote keep working unchanged.
- *`cache move` gains `--relink`, `status` gains `--strict`;* both are opt-in, and no existing output changes.
- *The Rust API* gains `cache::plan_relink` and a `MoveKind::Relink` variant, additive because `MoveKind` is `#[non_exhaustive]`. `relocated_target` keeps its signature; for a dangling link with a GUID target it returns the `\\?\Volume{…}` path, since no letter can be read for a volume that is not there.

**Decisions** (confirmed by the maintainer on 2026-12-07).

- **A. `--relink` checks the copy offline.** Each file is checked against the SHA-256 that names it, with no Hub call: it works on a dangling link, with no network, and for a gated repo without a token, and it checks every blob, not only those one revision lists. The Hub check stays with `cache verify`, which the result points to for the files this check cannot reach (item 1).
- **B. hf-fm learns a volume's GUID from `mountvol <X>:\ /L`, run as a subprocess.** No new dependency and no `unsafe`; shown to work unprivileged on this machine. The program is invoked directly, never through `cmd /c`; only a line of the form `\\?\Volume{…}\` is parsed, and on failure only the exit code is trusted, never the (localized) text. A safe-wrapper crate or a companion crate holding the one `unsafe` call stays the fallback if `mountvol` proves unreliable.
- **C. GUID targets for new links only.** `cache move` (a relocation or a move again) and `--relink` write a GUID target; `--back` writes no link. A v0.13.0 lettered junction is migrated by `--relink` onto the directory it already points at. There is no pass that migrates every lettered junction at once: it is one `--relink` per repo, and few caches hold more than a handful. There is no `--by-letter` escape hatch either: a GUID link follows a replaced disk once `--relink` adopts the copy on it, and item 2's fallback already writes a lettered target for a volume with no GUID.
- **D. `--relink` accepts only a link, live or dangling.** It is the case the note asks for. A plain cache directory is refused, with a pointer to `cache move` (which copies) or `cache move --keep-original`: adopting a copy over a real directory would be a move without a copy, overlapping those two. Accepting it later stays additive.
- **E. `status --strict` is in v0.14.0** (item 4).
- **F. A copy whose snapshot links became files is accepted** (confirmed on 2026-12-07, with the implementation plan). Copy tools that follow links (robocopy without `/SL`, Explorer, `cp -rL`) turn a snapshot symlink into a file of the same length. Against a readable old target, such a file matches the link; it is still hashed when it pairs with a blob, and the result counts these and points to `cache dedupe`.

**Design** (the author's, on the decisions above).

| Item | Scope | Origin |
|---|---|---|
| 1. `--relink` | Adopts `<DIR>/<folder>`, a copy already in place, on Windows and Unix alike. *Preflight:* the cache entry is a link (decision D); the copy is not inside the cache, and reads as a repo (`blobs/` or `snapshots/`) whose final component is the repo's folder name, as `checked_link_target` requires of any target; no download is in progress. *Check, offline* (decision A), over `blobs/` and `snapshots/` only, empty files skipped: each blob named by 64 hex digits is hashed against its name; a snapshot regular file of the length of a hex-named blob is hashed, and is checked when its digest is one of the hex names of that length, a mismatch when it is none of them and no blob of that length has a git name, and unchecked otherwise (the `du --verify-duplicates` method, made safe for a git-stored file that happens to share an LFS file's length); a file hard-linked to one already read is not read again (`physical_id`). A git-stored blob, named by a git hash, and a snapshot file with no blob behind it are counted as unchecked. Where the old target is still readable, the two trees must also agree on path and length (not modification time, which an outside copy may not keep; a link that became a file of the same length matches, decision F). The copy is walked again after hashing and must be unchanged. A mismatch refuses the relink and names the file; against a readable old target, the error names finding 2's trap (a stale copy back on its letter). *Swap*, in an order where the name `.relink` never holds the old link: the new link is created at `<cache>/.hf-fm-move/<folder>.relink` and a walk through it must match the copy, then the old link is removed, which never touches what it pointed at, and the new one is renamed onto the entry. An interrupted relink leaves the entry present (the `.relink` link is deleted) or missing (the `.relink` link, already checked, is renamed into place); no step deletes a target. A relink is refused while an interrupted ordinary move's `.swap` is pending, since finishing that is `cache move`'s job. The old target, when readable and different, is left where it is, and the result says so. The preview names the old target (and whether it resolves), the new one, the files and bytes to hash, and the free space it does not need. Where the copy holds duplicated copies (an outside copy flattens hard links, finding 4), the result says so and points to `cache dedupe`. | Finding 3 (proposal 2); decisions A and D. |
| 2. Volume-GUID targets | Windows only. `cache move` and `--relink` resolve the destination's volume (its drive letter after `canonicalize`, which also resolves a `SUBST` drive), ask `mountvol` for its GUID (decision B), and hand `junction::create` `\\?\Volume{GUID}\<rest of the path>`. When no GUID can be had, the link is lettered as in v0.13.0 and the result says so, with the reason. A live GUID link displays by its volume's current letter with no mapping code (`canonicalize`). The spike adds four fixes. (a) `strip_verbatim_prefix` strips `\\?\` before a drive letter only, so a GUID path read by `read_link` is never turned into the relative `Volume{…}\…`. (b) For a link that `canonicalize` cannot resolve, `relocated_target` returns `read_link`'s `\\?\Volume{…}\…` whole, and `volume_label` labels it by that prefix. (c) `du`'s per-volume totals give such a repo its own label, where `volume_totals` now counts it on the cache's volume. (d) A dangling GUID link says which of two things happened: its volume is connected (`\\?\Volume{GUID}\` exists) and the folder is missing, or the volume is not connected; the footer drops "under the same drive letter" for it. A destination under a folder-mounted volume needs that volume's own mount point, not the letter of the folder it is mounted in: `mountvol` is asked for each ancestor of the canonical path, deepest first, and the first that answers names the volume. | Finding 2 (proposal 3); decisions B and C; the spike. |
| 3. The spike, before item 2 (done on 2026-12-07: *Spike results*) | Show, on this machine, that a junction to `\??\Volume{GUID}\…` resolves the same way for Windows itself (Explorer, `dir`, opening a file: mounted folders already use such paths), `std::fs::canonicalize` and `read_link`, `hf-hub`, and `huggingface_hub` (`scan_cache_dir`, `try_to_load_from_cache`). Show that it survives a re-lettering, and that the old disk taking the letter back no longer captures it (finding 2's trap, staged with a second volume or a VHD). Show what `canonicalize` and `read_link` return when its volume has no letter and when it is not connected, and that v0.13.0's checks (`relocated_target`, the destination check of the swap, `checked_link_target`, `volume_label`, the same-volume warning) read a GUID target correctly. Pin down `mountvol`: its output on this machine, a `SUBST` drive, and a destination under a folder-mounted volume. If Windows, `hf-hub` or `huggingface_hub` cannot follow such a link, item 2 becomes a candidate entry and v0.14.0 ships items 1 and 4. | The note's "to check first". |
| 4. `status --strict` | Exits non-zero after its usual output when a listed repo's cache entry is a link that does not resolve. With a repo argument the dangling case already exits non-zero (since v0.13.1, before any Hub call), so the flag changes nothing there. The same meaning as `du --strict` and the same wording (`strict_verdict`); a repo merely incomplete against the Hub does not trip it, since that is what `status` reports, not a fault. | v0.13.1, decision 3; decision E. |
| 5. Tests | Temp caches, as the move tests do. `--relink`: onto a copy with the old target gone (the note's case), and readable; onto the directory the link already points at (the migration); refusals (a plain directory, a copy not named like the folder, a copy inside the cache, a blob that does not match its name, a tree that differs from a readable old target); an interrupted swap recovered, including an aside that is itself a dangling link; the duplicated-copies line. Junction tests run here (no privilege needed); symlink tests run on Linux and `windows-latest`. GUID targets: the `mountvol` parser on captured output, including failures; `strip_verbatim_prefix` and `volume_label` on `\\?\Volume{…}` paths; a GUID link to a volume that does not exist (`junction::create` accepts one), for the not-connected wording; a link created with a GUID target and read back through each helper the spike names. `status --strict` on a dangling and a live link, with and without a repo argument. The CLI: `--dry-run` writes nothing, `--relink` conflicts with `--back` and `--keep-original`. | `CLAUDE.md`'s CI blind spots. |
| 6. Docs | The "moving the disk itself" section of `cli-reference.md` replaces its "until v0.14.0" step with `--relink`, and says that links made from v0.14.0 on follow their disk. The FAQ and the cache tutorial follow, from the built binary, as do `--help` and the `status --json` description. | Every figure and sentence the change touches. |

**Implementation plan** (2026-12-07, after a review of the design against the code; recorded in a draft PR before any code lands). Commits on `main`, each passing every `ci.yml` step locally and following `CONVENTIONS.md`; the `cfg(unix)` arms also on the WSL2 mirror of `ci.yml`.

| # | Commit | Scope |
|---|---|---|
| 1 | `fix(cache)`: fixes (a) and (b) | `strip_verbatim_prefix` keeps a `\\?\Volume{…}` path whole (by `Prefix::VerbatimDisk`, not by text), so `relocated_target` and `relocate.rs`'s `link_destination` stay absolute. |
| 2 | `fix(du)`: fixes (c) and (d) | `volume_totals` labels a target that exists but cannot be canonicalized by its own prefix; a dangling target stays as today, so an unplugged lettered disk adds no `0 B` volume. A new `cache::relocated_volume_connected` answers for a GUID target only (a lettered drive root that exists can be another disk, finding 2), and the GUID wording changes; every lettered message stays byte for byte. |
| 3 | `feat(status)`: `status --strict` | Item 4. |
| 4 | `feat(cache)`: library relink | Item 1 in `src/cache/relocate/relink.rs`: `cache::plan_relink`, `MoveKind::Relink`, `MoveRecovery::FinishRelink`, `MoveEvent::Checking`, new `MovePlan`/`MoveReport`/`StrandedMove` fields (all those types are `#[non_exhaustive]`). Its own planner, apply and recovery: it never calls the move's swap, check or drop, whose undo paths rename the destination and whose drop deletes a set-aside link's target. `plan_in` and `stranded_in` learn `.relink`. Lettered targets. |
| 5 | `feat(cli)`: `cache move <REPO> <DIR> --relink` | Its own preview, progress (the hashing) and result; `du`'s stranded-move warning tells a `.relink` link from a set-aside copy. |
| 6 | `feat(cache)`: volume-GUID targets | Item 2: `mountvol` run by its full path under `%SystemRoot%\System32` (a bare name would also find a `mountvol.exe` beside `hf-fm.exe`), its output parsed by a pure function tested on every OS, the path's rest rebuilt from components; the probe, the swap and `--relink` share one letter-to-volume mapping; the reason for a lettered fallback is in the plan and the report. |
| 7 | `docs` | README, `cli-reference.md`, FAQ, the cache tutorial, `configuration.md`, `architecture.md`, the ecosystem survey, `lib.rs`; output captured from the built binary. |
| 8 | `chore(release)` | Version 0.14.0, the CHANGELOG section, the README banner, this section's notes and measurements. No tag. |
| 9 | Consistency pass | A fresh-eyes review of the whole range; the tag, later, goes on this commit, as v0.13.1's did. |

End to end, before commit 8, with a release build in a temp `HF_HOME`: the note replayed (a moved repo's target copied by robocopy, the original renamed away, then `--relink`), the lettered-to-GUID migration, and the refusal against a stale old target.

**Implementation notes** (2026-12-07).
- *Fix (a) tests the text, not `Prefix::VerbatimDisk`.* `strip_verbatim_prefix` strips `\\?\` only when a letter and a colon follow it, which is the form `VerbatimDisk` parses; read as text, the rule and its tests behave the same on Linux, where `Path::components` parses no Windows prefix.
- *The resolver is a module of its own,* `src/cache/relocate/volume.rs`, beside `relink.rs`, rather than more code in `relocate.rs`: `VolumeMap` (the mount it is reached by, the volume root), `resolve`, the ancestor walk with an injectable resolver for the tests, the full-path `mountvol` runner and its pure parser.
- *An existing link is never downgraded.* When `mountvol` names no volume, a relink onto the directory a link already leads to is "nothing to relink", whatever the link's form: rewriting a GUID link to a letter would bring finding 2 back. A migration keeps no `MoveOriginal::Kept`, since the old target is the copy.
- *Three commits beyond the plan,* found by the end-to-end run and the documentation captures, between commits 6 and 7. `du`'s footer told an unplugged volume from a directory gone from a connected one only in its row, so its advice said "Reconnect the disk" while the disk was there; it now tallies the three cases (drive-letter links, volumes not connected, directories gone) and every form of it names `cache move <N> <DIR> --relink`, since a copy made elsewhere is what relink is for. The migration's preview said the old target "is left where it is" when the old target is the copy; it now says the entry "is written again to name the same copy". The stale-copy refusal said "1 difference(s)".
- *Two more after the consistency pass,* found by the acceptance run on the real cache, before the tag. A relink with nothing to hash said "Checked first, offline: 0 files (0 B)" and "Checked 0 files (0 B) in 0.0 s", which read like a failure; it now says "Nothing here can be checked offline" and prints no "Checked" line (`4a22929`). And `cache verify` counted a small git-stored file that was never downloaded as `no LFS hash` (skipped) rather than `not cached`, against `verify_cache`'s own doc, since the command's first version (`9dbc9cc`, on which the tag went).
- *One after the tag* (`9a42084`, in `[Unreleased]`). Piped output, which prints one line per file instead of a progress bar, still printed "Hashing 0 B in 0 files" for a relink with nothing to hash.

**Measured end to end** (2026-12-07, release build of the tip before commit 8; `julien-c/dummy-unknown`, 18 files, 278.9 KiB; the real cache untouched).
- *The note, replayed* (temp `HF_HOME` on `C:`). `cache move` to `D:\hf-fm-e2e-a` wrote a junction to `\\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\hf-fm-e2e-a\…` and said so. robocopy (`/E`, no `/SL`) copied it to `D:\hf-fm-e2e-b`; with an extra file in the copy and the old target readable, `--relink` refused, naming the stale-copy trap. With the original renamed away, `du --strict` and `status --strict` exited 1, and `du`'s footer said the volume is connected and the directory gone. `--relink --dry-run` previewed 6 files (548.6 KiB) to hash and 10 git-stored files it cannot check; the real run hashed them in 0.1 s, counted 3 snapshot files flattened into copies (pointing to `cache dedupe`), and wrote a GUID junction to the copy. Then `du --strict` and `status --strict` exited 0, `cache verify` gave 3 SHA256 OK, 0 mismatch, 5 skipped, and `huggingface_hub` 1.19.0's `scan_cache_dir` read the repo with no warning while `try_to_load_from_cache` resolved `config.json` through the link.
- *The migration.* A lettered junction made with `mklink /J` onto the same copy: the preview printed `at <copy>  (the link already leads there; only how it is written changes)`, the relink rewrote it to name the volume, copying nothing, and a second relink was refused as "nothing to relink".
- *The documentation captures* were made the same way on a cache at `D:\hf-fm-e2e-cache` (one volume stands in for the two disks, which the docs say).
- *Not done here:* the re-letter and trap steps on virtual disks with the built binary (the spike showed them with the library; they need elevation).
- *The real cache* (run by the maintainer with the installed 0.14.0 binary). `gpt2` and `mntss/clt-gemma-2-2b-2.5M` were each relinked onto the copy their link already led to, and both junctions now name `D:`'s volume; a second relink of `gpt2` was refused as "nothing to relink", and `du --strict` and `status --strict` exit 0. The acceptance estimate below (about 2.5 minutes of hashing for the 159 GiB repo) did not apply: neither repo holds a blob named by a SHA-256. Both were downloaded on Windows without symlink rights, before hf-fm linked the copies it writes to their blobs, so their `blobs/` held only empty `.lock` files (as a repo that never left `C:` shows) and their weights are plain snapshot files; the relink hashed nothing, named the 53 and 7 files it could not check, and swapped the link at once. `cache verify gpt2` then gave 1 SHA256 OK, 0 mismatch. The tutorial [Replace the disk your moved models live on](../tutorials/replace-the-disk-your-moved-models-live-on.md) is built from these captures.

**Acceptance.**
- The note, replayed. A release build in a temp `HF_HOME` on `C:` moves a small repo to `D:` with `cache move`; the target is copied by robocopy to another directory and renamed away. `du` flags `TARGET MISSING`, `status --strict` exits non-zero, and `cache move <repo> <copy's parent> --relink` adopts the copy without copying, hashing what it can and naming what it cannot; `du`, `cache verify` and `status --strict` are then clean.
- Finding 2, gone. A repo moved to a second volume and that volume re-lettered: the link still resolves, and `du` shows the new letter. The old volume given the letter back does not capture the link (shown on virtual disks by the spike; to be shown again on real disks with the built binary).
- The migration. A v0.13.0 lettered junction relinked onto its own target becomes a GUID junction, with nothing copied and `cache verify` unchanged.
- On the maintainer's real cache, `du` is unchanged, and the two repos the note concerns are migrated by `--relink` (a hash of their bytes, about 2.5 minutes for the 159 GiB one, at the `cache verify` rate measured in v0.13.0).

**Spike results** (2026-12-07, on this machine: a release build of `2137780`, a scratch program calling `junction` 2.1.0 and hf-fm's library, a temp `HF_HOME`, and two 64 MB virtual disks for the steps that need elevation). The GUID half passes, and v0.14.0 keeps item 2.
- *Writing and following.* `junction::create` given `\\?\Volume{GUID}\…` stores it as is; `dir /AL` and PowerShell show a junction to `Volume{GUID}\…`, and listing and reading through it work. `junction::create` does not check that the volume exists.
- *Reading it back.* `read_link` returns `\\?\Volume{GUID}\…`. `canonicalize` returns the volume's current letter (`\\?\D:\…`), so `relocated_target`, `volume_label`, `du`, `cache path`, `cache verify`, `status`, `cache delete --with-target` and the `--back` and move-again previews read a live GUID link exactly as a lettered one.
- *The other tools.* hf-fm's download (through `hf-hub`) put a file deleted behind the link back on the right disk. `huggingface_hub` 1.19's `scan_cache_dir` reads the repo with no warning, and `try_to_load_from_cache` resolves through it.
- *Finding 2.* Disk 1 re-lettered from `V:` to `W:`: the GUID link follows it and `du` shows `W:`, while a lettered link dangles. A second disk then given `V:`: the lettered link silently reads the impostor's files, and the GUID link still reads disk 1's. The SSD swap's trap is reproduced, and closed.
- *A volume with no letter.* Windows still follows the link, but `canonicalize` fails (os error 3: it asks for a path with a drive letter). hf-fm then falls back to `read_link`, and `strip_verbatim_prefix` turns `\\?\Volume{…}\…` into the relative `Volume{…}\…`, which `du` prints and whose bytes it counts on the cache's volume. `huggingface_hub`'s `scan_cache_dir` drops the repo with a "broken symlink" warning, though `try_to_load_from_cache` still resolves. So a GUID link survives a change of letter, but not, for Python's scan, the loss of every letter: the docs will say to keep a letter, any letter, on the volume. A lettered link fares worse in both cases.
- *Not connected.* Disk 1 detached: `Path::exists` is false, `du` flags `TARGET MISSING`, `du --strict` exits 1, and the commands that need the bytes refuse, as on a dangling lettered link; the row and the footer show the relative path and the letter advice that fixes (a) and (d) replace. Reattached (still with no letter), the link resolves again with nothing to do. `\\?\Volume{GUID}\` exists exactly when the volume is connected (a missing folder on a connected volume gives os error 2, an absent volume os error 3), which is how fix (d) tells the two apart without `mountvol`.
- *`mountvol`.* Prints the GUID of a lettered volume, unprivileged, and exits 1, with a localized message, for a drive that does not exist, a `SUBST` drive and a plain folder. A `SUBST` destination needs no special case: `canonicalize` resolves it to the real drive first.
- *Also found.* The relative path of fix (a) is a latent bug in 0.13.x, which writes lettered links only: a GUID junction made by hand shows it today.
- *Not tested:* a destination under a folder-mounted volume; `hf-hub` and `cache move` themselves on a volume with no letter (the steps above read through the link with `std` and Python only); a real unplugged USB disk (a detached virtual disk stands in for it).

**Already settled** (review of 2026-12-07, from source and on this machine).
- *`junction` 2.1.0 writes a GUID target as it is.* `junction::create` passes the target through `GetFullPathNameW`, strips a leading `\\?\` and writes `\??\` plus the rest as the substitute name, so `\\?\Volume{GUID}\hf-cache\models--org--name` is stored as `\??\Volume{GUID}\hf-cache\models--org--name`, the form mounted folders use. No change to how `cache move` creates the link beyond the path it hands over. (`get_target` strips `\??\` on the way back, so it returns `Volume{GUID}\…` without a prefix; hf-fm reads targets through `canonicalize` and `read_link`, not `get_target`.)
- *Display comes for free while the volume has a letter* (confirmed by the spike). hf-fm's `relocated_target` reads a live link's target with `canonicalize`, which on Windows asks the system for the final path with a drive letter (`\\?\D:\…`, then `strip_verbatim_prefix`), so a GUID junction displays as `D:\…` with no mapping code. The review expected a volume with no letter to keep its `\\?\Volume{…}` prefix; the spike found instead that `canonicalize` fails there, which item 2's fixes (a) to (c) handle.
- *Learning a GUID is the real constraint.* Writing a GUID target needs the destination volume's GUID (`GetVolumeNameForVolumeMountPointW`). `unsafe_code = "forbid"` rules out calling it, and nothing in the dependency graph wraps it safely: `winapi-util` exposes a volume's serial number, not its GUID. `mountvol <X>:\ /L` (shipped with Windows) prints the bare `\\?\Volume{GUID}\` without elevation on this machine, and exits non-zero (with a localized message) for a drive that does not exist. It has to be invoked directly, never through `cmd /c`, which is what ruled out `mklink /J` in v0.13.0 (`%VAR%` expansion inside quoted paths).
- *A volume serial number is not a substitute.* Recording the destination's serial at move time cannot catch finding 2's trap: the old disk that takes the letter back IS the volume the move wrote to, so its serial matches. Only a target that names the volume itself fixes it.

**Out of scope:** GUID targets on Unix (a symlink names a mount point, and remounting a disk at the same path is the system's job), though `--relink` itself works there; migrating every lettered junction in one pass (decision C); a `--by-letter` option (decision C); adopting a copy over a plain cache directory (decision D); a Hub check inside `--relink` (decision A: `cache verify` does it); several repos per call, as in v0.13.0.

---

### v0.14.1 — Offer the post-quantum hybrid `X25519MLKEM768` first ✓

**Theme.** Have every TLS connection hf-fm makes use the hybrid key exchange `X25519MLKEM768` (classical `X25519` plus ML-KEM-768) wherever the server supports it. Every published lockfile from v0.11.3 to v0.14.0 pins `rustls` 0.23.43 to 0.23.47, where the provider `reqwest` builds every client from (hf-fm's, hf-hub's and hf-xet's; one `rustls` in the graph, no process-wide provider installed) offered the groups as `X25519, secp256r1, secp384r1, X25519MLKEM768`. Putting the hybrid first took `rustls`'s `prefer-post-quantum`, one of its default features, and no crate in the graph enables those (hf-fm's v0.12.4 floor, `reqwest`, `hyper-rustls`, `tokio-rustls` and `rustls-platform-verifier` all turn them off).

**What was measured (2026-12-19).** A scratch probe on the exact `rustls` build, `aws_lc_rs::default_provider()` and `rustls-platform-verifier` 0.7.0, as `reqwest` 0.13 uses them, against the hosts a download reaches today: `huggingface.co`, the Xet CAS `cas-server.xethub.hf.co` (from the `xet-read-token` response) and the CDN `us.aws.cdn.hf.co` (the `resolve` redirect and the Xet reconstruction's fetch URLs, for `gpt2` and `julien-c/dummy-unknown`), plus four older names.

| Host | 0.23.47 (v0.14.0's lock) | 0.23.47 + `prefer-post-quantum` | 0.23.49 (v0.14.1) |
|---|---|---|---|
| `huggingface.co`, `cas-server.xethub.hf.co`, `us.aws.cdn.hf.co`, `cdn-lfs-us-1.hf.co`, `cas-bridge.xethub.hf.co`, `transfer.xethub.hf.co` | `X25519MLKEM768`, after a HelloRetryRequest | `X25519MLKEM768`, one round trip | `X25519MLKEM768`, one round trip |
| `cdn-lfs.hf.co` | `X25519` | `X25519` | `secp384r1` |

So the servers already asked for the hybrid, and got it; what changes is that hf-fm offers it, so any server that supports it gets it without asking, and the retry goes. The retry cost one round trip on the first handshake with each host per client (rustls then keeps the server's group as a per-host hint in the client's session store, so later handshakes through the same client skip it). Medians of 30 handshakes, each on a fresh session store, two passes: `huggingface.co` 26.4 → 12.3 ms, `us.aws.cdn.hf.co` 29.0 → 15.3 ms, `cas-server.xethub.hf.co` 182.4 → 92.0 ms (ping ~11 ms to `huggingface.co` and the CDN). 0.23.49's second key share (`secp384r1`, where 0.23.47 sent `X25519`) costs nothing measurable here: against 0.23.47 with the feature, alternating, its medians stayed within the run-to-run spread on all three hosts (`huggingface.co` 16.8 and 12.5 ms against 13.2 and 13.0; `cas-server` 92.7 and 92.7 against 92.8 and 92.3).

**How, and a change of course.** The first commit (`9c073a9`, pushed, CI green) enabled `prefer-post-quantum` on the existing 0.23.46 floor. Preparing the release then showed that `rustls` 0.23.48 (2026-12-03) makes the `aws-lc-rs` provider prefer the hybrid whatever the features, the feature now only enabling `aws_lc_rs`, because, its release notes say, it "was easily lost when using `default-features = false`", hf-fm's case exactly; and that 0.23.49 (2026-12-11) sends a `secp384r1` key share beside the hybrid and ranks P-384 above `X25519`. The maintainer chose the floor over the feature: a requirement reaches every graph containing hf-fm, and the feature would only have restated a default.

| Item | Scope |
|---|---|
| The floor | `rustls = { version = "0.23.49", default-features = false }`, the feature dropped. `rustls` 0.23.49 needs Rust 1.71, so the MSRV (1.91) is unchanged. It still accepts `rustls-webpki` from 0.103.14, so that floor stays. |
| `Cargo.lock` | Dependabot's [#41](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/pull/41) byte for byte: `rustls` 0.23.49, `anamnesis` 0.7.12 (`float8` leaves the lock), `tokio` 1.54.2, `tracing` 0.1.45, `tracing-attributes` 0.1.32, `tracing-subscriber` 0.3.24. A targeted `cargo update --precise` of the same five moved three `windows-sys` users from 0.61.2 back to 0.52.0, so the PR's lock was taken instead. |
| `tests/tls.rs` | Asserts the default provider offers `X25519MLKEM768` first and keeps `X25519`; it failed with the feature removed on 0.23.47. |
| Docs | CHANGELOG (Changed); a FAQ entry, "Are hf-fm's connections post-quantum?", and the TLS-pinning entry's floor versions; `SECURITY.md`'s floor and a key-exchange bullet (and its supported line, 0.12.x → 0.14.x, stale since 0.13.0); the shared-client section of `docs/configuration.md`; the stack in `docs/architecture.md`. |

**Library users** get the order through the floor: any graph containing hf-fm 0.14.1 resolves `rustls` 0.23.49 or later, candle-mi included. A program that installs its own process-wide `CryptoProvider`, or hands `reqwest` its own `rustls` configuration, keeps its own order.

**Out of scope:** post-quantum certificates (the servers' are classical), the pure `MLKEM768` group, `SECP384R1MLKEM1024` (new in 0.23.49, not in the defaults), and a `rustls` `ClientConfig` of hf-fm's own.

**Status: shipped** as v0.14.1 on 2026-12-19 (tag `v0.14.1`, published through Trusted Publishing).

---

### v0.14.2 — The post-quantum order checked on the wire, and a minimum Rust version that holds ✓

**Theme.** A patch of follow-ups to v0.14.1, each found by checking a claim rather than by a report.

| Item | Scope |
|---|---|
| The order, on the wire | `tests/tls.rs` reads, on a loopback listener, the `ClientHello` that `build_client`, `hf-hub`'s two clients and `hf-xet`'s send (`hf-xet` through a mock Hub, in a child process with a scratch `HF_HOME`), and fails unless `X25519MLKEM768` comes first. v0.14.1's test read only the provider's list. |
| One TLS stack, in `deny.toml` | One `reqwest`, one `rustls`; `ring`, `native-tls`, `openssl` and `openssl-sys` banned; the `fips` features of `rustls` and `aws-lc-rs`, and `rustls`'s `ring`, denied. |
| `anamnesis` 0.7.13 | `inspect` opens a `GGUF` holding `PTQ1_0` (`ggml_type` 143): `prism-ml/Ternary-Bonsai-2-27B-gguf` failed with `unknown ggml_type discriminant 143`, and now lists its 851 tensors. |
| `rustix` 1.1.6 | RUSTSEC-2026-0486 (informational, unsound), Unix only through `tempfile`; the lockfile edited by hand so that `windows-sys` stays at 0.61.2. |
| The error message | `FetchError::SafetensorsHeader` reads `failed to inspect <file>: <reason>` for every format, no longer `safetensors header error for` (the 2026-10-01 dogfooding note, section 1). |
| MSRV 1.91 → 1.95 | 1.91 held only with this repository's lockfile: a fresh resolve takes `hf-xet` 1.8.2, whose `sysinfo` 0.39 needs 1.95, and `hf-xet` declares no `rust-version`. Found by building a fresh resolve while reviewing the organisation page. |
| `hf-xet` 1.6.0 → 1.8.2 | Now that 1.95 allows it, CI tests what a new install gets. 1.8.2 drops `chrono` and `humantime` (xet-core#1107), so `deny.toml`'s `ignore` list is empty again. Checked by a real Xet download against its SHA-256. |
| Dogfooding notes published | Fourteen notes in `docs/dogfooding-feedbacks/`, with a README giving each one's status, so the CHANGELOG's and this roadmap's links to them resolve. The package leaves the folder out. |

**Status: shipped** as v0.14.2 on 2026-12-20 (tag `v0.14.2`, published through Trusted Publishing).

---

### v0.14.3 — Repo-level reads follow `model.safetensors.index.json` ✓

**Theme.** A correctness fix, found by rereading our own figures in [candle #3530](https://github.com/huggingface/candle/issues/3530) after a maintainer's measurement there disagreed with them.

| Item | Scope |
|---|---|
| The index decides | `inspect <repo>`, `diff` and `quants`'s safetensors sizes read only the shards `model.safetensors.index.json` names. `openai/gpt-oss-20b` keeps a second copy of its weights in `original/`, so reading every file doubled it: 25.63 GiB instead of 12.82 GiB. With no index, or none of its shards present, every file is still read. |
| The index, only when needed | A complete root `model-NNNNN-of-MMMMM` set needs no index (it is all one can name), so the index, which can be large (27 MiB for `nvidia/Qwen3-Next-80B-A3B-Instruct-NVFP4`), is fetched only when the names leave the question open. gpt-oss numbers its shards from `00000`, so its 35.5 KiB index is read. |
| Said on stderr | `inspect` and `diff` name the files left out on stderr, three at most with their total size, so stdout stays pure `JSON` under `--json`. `quants` leaves them out of `QuantCandidate::files` without a note. |
| `_detailed` functions | `inspect_repo_safetensors_detailed`, its `_with_config` twin and `inspect::inspect_repo_safetensors_cached_detailed` return `RepoSafetensors { shards, left_out }`; the existing functions keep their signatures. |
| Figures corrected | The README and FAQ `diff` captures, the `diff --collapse` CLI test's pinned counts (408 → 228 only-B tensors, 31 → 19 patterns), and the v0.12.0 validation note, which had read the `original/` copy's `block.{N}` names as a second convention in the same model. |

**Status: shipped** as v0.14.3 on 2026-12-29 (tag `v0.14.3`, published through Trusted Publishing).

---

### v0.14.4 — Read what the loader would read: variants, pipelines, subfolder indexes, `--preset safetensors` ✓

**Theme.** v0.14.3 fixed one case of a wider class: a repo-level figure that adds up every `.safetensors` file of a repo, where the library that loads the model reads only some of them. The rest of the class, found while reviewing the v0.14.3 fix on 2026-12-29:

| Case | Real repo | What hf-fm does today |
|---|---|---|
| Precision variants | [`stabilityai/stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0): each of its five component folders holds `X.safetensors` and its `X.fp16.safetensors` twin | adds both |
| Single-file checkpoints beside a pipeline | the same repo's root `sd_xl_base_1.0.safetensors` and `sd_xl_base_1.0_0.9vae.safetensors` (6.46 GiB each) and a LoRA; [`black-forest-labs/FLUX.1-schnell`](https://huggingface.co/black-forest-labs/FLUX.1-schnell)'s root `flux1-schnell.safetensors` (22.15 GiB, the `transformer/` shards again) and `ae.safetensors` (the `vae/` again) | adds them to the pipeline's components |
| Subfolder indexes | FLUX.1-schnell's `transformer/` and `text_encoder_2/` indexes | never reads them; today each names exactly its folder's shards, so nothing is doubled yet |
| `--preset safetensors` | `openai/gpt-oss-20b`: the dry run plans 25.66 GiB, `original/model.safetensors` (12.82 GiB) included, where `transformers` fetches about 12.84 GiB | its `*.safetensors` glob matches every folder, as Python's `allow_patterns` does |

**Plan (2027-01-01, approved by the maintainer).** The cases in the table stand; checking them against the code and the Hub changed the following.

#### What the check changed

Sources: `diffusers` main at `360dfa0a` and `transformers` main, read on 2027-01-01; file listings of 2,544 popular repos.

1. **Loading and downloading differ, even in `diffusers`.** It downloads SDXL's `vae_1_0/` (the weight name matches) but never loads it (not in `model_index.json`). Reports follow loading; the preset follows downloading.
2. **The root-index rule is unsafe for downloads.** 89 of those repos have a root index plus other safetensors files. Many of the extras are real parts: Kimi-Audio's `whisper-large-v3/`, Ming-omni's `vae/` and `talker/`, Breeze-TTS-2's `audio_tokenizer/`, many `mtp.safetensors`. Roadmap item (d), as written, would have broken those downloads without an error.
3. **Trap: `model.safetensors-00001-of-00002.safetensors`** (the Qwen 3.5 repos). A naive `X.<variant>` rule reads `safetensors` as a variant.
4. **Flat pipelines.** `google/diffusiongemma-26B-A4B-it` and `google/ddpm-cifar10-32` have a `model_index.json` but keep a component at the root; `diffusers` loads a component from the root when its folder is missing.
5. **A case the roadmap missed.** `mistralai/Voxtral-Mini-4B-Realtime-2602` has `consolidated.safetensors` beside a single `model.safetensors`, 8.25 GiB each, and no index.
6. **Variants are not only `fp16`:** also `fp32` (Whisper, sharded beside a single file), `bf16`, `non_ema` (SD 1.5), and the older `X-00001-of-00002.fp16.safetensors` form (AuraFlow). 108 repos have a variant beside its plain file.
7. **`model_index.json` can be unreadable** where the listing is public: gated repos (FLUX.1-schnell, SD 3.5) answer 401 without a token, and one repo's file is malformed JSON.

#### Decisions

- **A.** Leaving second copies out is the default of `--preset safetensors`, in the CLI and in `Filter::safetensors()`. `--filter "*.safetensors"` brings every file back.
- **B.** `--variant <name>` behaves as in `diffusers`: a folder without the variant uses its plain file and is named; no folder with it is an error that lists the variants present.
- **C.** `quants`, `status` and `list-files --preset safetensors` use the same selection. `search --show size` stays the repo's full size.
- **D.** JSON outputs that are objects gain `left_out`. The plain `inspect --json` array is unchanged, and the docs say so.
- **E.** In the `du` captures the private row becomes `…`; a small new capture from a throwaway cache covers what row 4 illustrated. The real cache is not read.

#### Design

##### One pure module, `src/select.rs` (`pub(crate)`)

It takes a listing of `(name, size)` and returns what is kept and what is left out, each with a reason. No I/O, so every rule is tested offline. `split_by_index` and `is_complete_shard_set` move here from `src/inspect.rs`.

**Weight names.** Only the loaders' own stems: `model` and `diffusion_pytorch_model`, plain (`S`, `S-NNNNN-of-NNNNN`) or variant (`S.V`, `S.V-NNNNN-of-NNNNN`, `S-NNNNN-of-NNNNN.V`). `V` is never `safetensors`. Other names, such as `tokenizer_head_v9.bf16.safetensors`, are never treated as variants.

| Rule | Reports (`inspect`, `diff`, `quants`) | Preset (download, dry run, `status`, `list-files`) |
|---|---|---|
| Variant beside its plain file, same folder | left out | left out |
| Pipeline (`model_index.json`) | components it names; standard names at the root only if a component has no folder | as `diffusers` downloads: standard weight names in any folder |
| Root index (v0.14.3) | unchanged | **not used** (finding 2) |
| A subfolder's own index | within that folder, only the shards it names | **not used** |
| Second copy: root `consolidated*.safetensors`, or `original/` | left out | left out |

- **A second copy needs both the name and the size:** its total is within 1% of the root weights'. Otherwise it is kept.
- **Nothing is hidden by accident.** A variant with no plain file is kept. A component folder with no standard weight name is kept whole. If a rule would keep nothing, it does not apply.
- **An unreadable `model_index.json`** (401, 403 or malformed) does not fail a command that works today: the repo is treated as having none, and a note says so. Network failures are still errors, except in `quants`, which keeps the whole listing as now.
- **With `--filter`,** a file matching a filter the user added is always kept; `--exclude` still wins. `warn_redundant_filters` must stop calling `*.safetensors` redundant.

##### Public API: additions only

`DownloadPlan` and `Snapshot` are not `#[non_exhaustive]`, so they gain no field.

```rust
impl FetchConfigBuilder {
    pub fn follow_loader(self, follow: bool) -> Self; // set by Filter::safetensors()
    pub fn variant(self, name: &str) -> Self;
}
#[non_exhaustive] pub enum LeftOutReason { NotInIndex, Variant, NotInPipeline, SecondCopy }
// LeftOutFile gains `reason`; RepoSafetensors gains `variant_missing: Vec<String>`
#[non_exhaustive] pub struct DetailedPlan { pub plan: DownloadPlan, pub left_out: Vec<LeftOutFile>, pub variant_missing: Vec<String> }
pub async fn download_plan_detailed(repo_id: &str, config: &FetchConfig) -> Result<DetailedPlan, FetchError>;
pub fn inspect_repo_safetensors_cached_detailed_with_config(..) -> ..;     // takes the variant
pub async fn cache::repo_status_with_config(..) -> ..;                     // left-out files are Excluded
pub fn cache::write_snapshot_with_variant(..) -> ..;  pub fn cache::read_snapshot_variant(..) -> ..;
```

The sidecar records the variant as an extra JSON key, which older versions ignore, so `status` needs no flag to judge an fp16 download correctly.

##### Files

- **Code:** `src/select.rs` (new), `src/inspect.rs`, `src/discover.rs` (`drop_unindexed_safetensors`), `src/config.rs`, `src/plan.rs`, `src/download.rs` (`download_all_files_map`), `src/cache.rs` (`repo_status`), `src/lib.rs`, `src/bin/main.rs`.
- **Tests:** the modules' own, `tests/cli.rs`, `tests/filter.rs`.
- **Reused:** `left_out_note`, `fetch_json_cache_first`, `preset_globs`, and the test helpers `cache_file_at`, `safetensors_named`, `stage_twin_copy_repo`.

#### Commits

1. `docs(roadmap): plan v0.14.4`: this plan, in the roadmap section. Then the **probe** below, before any code.
2. `chore(deps): refresh reqwest and aws-lc-rs`: 0.13.6 and 1.20.0. Read the lock diff for `windows-sys` drift; `tests/tls.rs` must still see `X25519MLKEM768` first.
3. `fix(inspect): count each weight once in pipelines, variants and subfolders`: `src/select.rs`, used by `inspect`, `diff` and `quants`.
4. `feat(inspect): --variant for inspect and diff`.
5. `feat(download): --preset safetensors leaves second copies out`: with `--variant`, the dry run, the notes and the sidecar.
6. `feat(status): judge a preset download by what it selected`: and `list-files --preset safetensors`.
7. `feat(json): report left_out`.
8. `docs: v0.14.4 selection rules`: README, `docs/cli-reference.md`, `docs/configuration.md`, `docs/FAQ.md`, `docs/upstream-differences.md`, crate docs, CHANGELOG.
9. `docs: remove a private dataset name from the du captures`: README and four tutorial lines, the prose about row 4, and the capture log.
10. `docs(security): post-quantum status against CNSA 2.0`: FAQ and `SECURITY.md`. Cites RFC 10024 and the nine-host measurement of 2027-01-01; says plainly that hf-fm is not CNSA 2.0 compliant, and why (ML-KEM-768 rather than 1024, classical server certificates, AES-128 accepted).
11. Consistency pass by a fresh subagent, given the `diffusers` and `transformers` sources as the reference.
12. `chore(release): bump version to v0.14.4`: CHANGELOG, README banner, version.

A small commit then adds the PR number. Every commit passes the full pre-commit list in `CLAUDE.md`, with independent lanes run in parallel.

**Stopping points:** after 3 (reports correct, downloads untouched), after 7 (feature complete), after 10. If the weekend is short, commits 1 to 3 plus 8 to 12, with 8 cut down to match, make a consistent smaller release.

**Size:** 12 commits, the gates run before each.

#### Risks

1. **The preset leaves out something a model needs.** The whole plan rests on this, so the probe comes first. A throwaway script applies both columns of the table to the same 2,544 listings and must show no component folder left empty and no file left out of a download unless it is a variant, a second copy, or something `diffusers` would not fetch. Every download exclusion outside pipelines is read by hand. If it fails, the plan is revised. **Measured on 2027-01-01: it holds.** Over 376 pipelines (28 with an unreadable `model_index.json`) no component folder is left empty, by either column. Outside pipelines the preset leaves files out of 63 repos, all of them variants beside their plain file or second copies of matching size.
2. **A changed default in a patch release.** Mitigated by naming every file left out, the `--filter` way back, and a CHANGELOG entry under Changed.
3. **Size equality is not proof of a copy.** `webAI-Official/TwIL-8B` has a `verbose/` folder exactly as large as its root, and it may be a different model. Hence the name test as well.
4. **`aws-lc-sys` is C code.** CI covers Ubuntu and Windows; the WSL mirror is run before the push.

#### Verification

**Offline tests.** One per row of the table and per safeguard, with the real file names above, the Qwen 3.5 trap included. Also "nothing changed" tests: a plain sharded repo, a single-file repo, a sentence-transformers repo with `2_Dense/`, and gpt-oss-20b's v0.14.3 figures.

**Against the Hub, release build, headers and dry runs only:**

| Repo | Command | Expected | Today |
|---|---|---|---|
| SDXL base 1.0 | `inspect` | 12.92 GiB | 32.82 GiB |
| SDXL base 1.0 | `inspect --variant fp16` | 6.46 GiB | no such flag |
| SDXL base 1.0 | preset dry run | 13.23 GiB of weights (`vae_1_0/` included, as `diffusers`) | 32.82 GiB |
| gpt-oss-20b | preset dry run | about 12.84 GiB | 25.66 GiB |
| whisper-large-v3 | `inspect` | 2.88 GiB | 8.63 GiB |
| Voxtral-Mini-4B-Realtime | `inspect` | 8.25 GiB | 16.5 GiB |
| Kimi-Audio-7B-Instruct | preset dry run | unchanged, `whisper-large-v3/` kept | same |

FLUX.1-schnell is checked too: with a token that has access, 31.40 GiB; without one, the note and no failure.

**One real download** in a throwaway `HF_HOME`: a small pipeline with fp16 twins, with and without `--variant fp16`. Then `status` shows no MISSING file. If Python with `diffusers` is available, its own file selection is compared with ours.

**Consumers:** every example builds; `candle-mi` compiles against the branch from a separate worktree. It does not use the safetensors preset, so no change is expected there.

#### Not in this change

- `search --show size`, and the plain `inspect --json` array (decisions C and D).
- `.bin`, `.pth` and GGUF selection.
- `inspect --list` and `--pick`, and `list-files` without the preset: they list what is there.
- TLS behaviour: no ML-KEM-1024 first, no forced AES-256, and the classical fallback stays, because `cdn-lfs.hf.co` needs it.

**Process.** Run with the `plan-in-a-pr` skill, as v0.14.3 was not: this section is the first commit of a pull request from the `plan/v0.14.4` branch, with one commit per planned step and a fresh-eyes consistency pass as its own commit. The maintainer merges, tags and approves the publish job.

#### As implemented

The plan held, with these differences:

- **One commit more: tensor names shared by two components.** `diff` and `inspect --tree` keyed tensors by name alone, so SDXL's two text encoders hid 196 of its 2,641 tensors. Folders that share names now put theirs in front. Found while checking commit 4, and fixed right after it.
- **The documentation commits landed in the order 10, 9, 8.** `DetailedPlan` also carries `pipeline_unread`, the reason a `model_index.json` could not be read.
- **The README's `list-files` and dry-run examples were not real output,** and now are.

**The review** (commit 11, by a fresh subagent with the `diffusers` and `transformers` sources as the reference) found five defects, all fixed in that commit:

1. **A `model_index.json` that is not a `diffusers` one still made the repo a pipeline,** so the preset left out real files: two LoRAs of `meituan-longcat/LongCat-Video`, and the decoder of `GensPI/Vidu-S3`. Eight of the sampled repos have such a file. A pipeline now needs a `_class_name` and at least one component. The probe missed this: it counted the files left out of pipelines as correct because `diffusers` would not fetch them, and never asked whether `diffusers` could load the repo at all.
2. **Any word between the dots counted as a variant,** so a `model.mtp.safetensors` would have been left out. Only precisions and `EMA` names do now. No sampled repo had such a file.
3. **A component folder with both weight names was counted twice in reports** (`Lightricks/LTX-2`'s `text_encoder/`). The component's library now says which one is read.
4. **Plain `inspect` printed the root shard index of a pipeline as the whole repo** (`nvidia/Cosmos3-Edge`, without its `vae/`). Older than this release.
5. **A variant recorded by a download made `status` fail** on a revision without it. It is now a note.

Smaller findings were fixed too, in the help, the docs and the annotations, with three left as they are: the `pytorch_model` and `weights` prefixes, which `diffusers` accepts but no sampled pipeline uses for `.safetensors`; a single file beside its own shards, which is still downloaded in both forms, since the names do not say they match; and `transformers` trying `model.safetensors` before the index, which changes which copy a report reads, not the count. `status` and `list-files` with the preset, and the second listing a download requests for sizes, have no offline test of their own: they go through the same `choose_files` as the plan, which has, and were run against the Hub.

**Against `diffusers` 0.44.0,** the preset's file selection was compared repo by repo: 89 plain pipelines and 57 variants, 146 of 146 identical, run again after the fixes. Repos `diffusers` refuses are not in the count. The Hub table above came out as expected. FLUX.1-schnell is gated: with access, the preset plans 31.41 GiB instead of 53.87, leaving out `flux1-schnell.safetensors` and `ae.safetensors` (22.46 GiB), and `inspect` reads 31.40 GiB. Without a token (401), and with one whose account has not accepted the license (403), the dry run prints the note and does not fail.

**Status: shipped** as v0.14.4 on 2027-01-01 (tag `v0.14.4`, published through Trusted Publishing), from [#44](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/pull/44).

---

### v0.14.5 — Repos whose files have no SHA-256: Xet V2, and SHA-256 git ✓

**Theme.** The Hub is gaining two repo formats, and hf-fm's checks assume neither. An **Xet V2** repo (`storageVersion` 2, in `huggingface_hub` 2.9.0: [#5608](https://github.com/huggingface/huggingface_hub/pull/5608), [#5609](https://github.com/huggingface/huggingface_hub/pull/5609)) tracks its large files by Xet hash, and the Hub gives no SHA-256 for them. A **SHA-256 git** repo (`hashAlgorithm` `sha256`) names its commits and git-stored files with 64 hex digits instead of 40. Found while re-surveying the [ecosystem](../rust-ecosystem-comparison.md) for January 2027.

**How urgent.** Not yet: on 2027-01-01, 80 public models (40 trending, 40 of the newest with safetensors) were all `storageVersion` 1 and `sha1`. What follows comes from reading the code. hf-fm has not been run on either format.

| What hf-fm assumes | What would happen |
|---|---|
| A file without an LFS SHA-256 is a small git-stored one | `cache verify` skips a V2 weight file of several GiB as `no LFS hash`, and still exits 0. The check after a download is skipped as well. |
| A blob named with 64 hex digits is named by the SHA-256 of its content | In a SHA-256 git repo, a `config.json` blob is named by its git object ID, so an intact file looks corrupt to `cache move`, `cache move --relink`, `cache dedupe --verify` and `du --verify-duplicates`. The same would happen to V2 weights if the Hub names them by Xet hash, which is not known yet. |
| The blob of a download is found through its SHA-256 | On Windows, a V2 file keeps its second copy until `cache dedupe` is run, and `status` no longer shows how far a partial download got. |
| A commit hash has 40 digits | A 64-digit `--revision` is not recognised as a commit. `hf-hub` 1.0.0 has the same limit, lifted on its `main` branch. |

The second row matters most: a skipped check is a gap, but a false report of corruption could make someone delete a good file.

#### First step: a probe

Before any code, find out what the Hub sends for a V2 file: its etag, `X-Linked-Etag`, `X-Linked-Size` and `X-Xet-Hash` headers; its entry in the `?blobs=true` listing hf-fm reads, and whether that entry carries the size and the Xet hash; and whether `hf-hub` 1.0.0 and the chunked path each download it. This needs a public V2 repo. `huggingface_hub`'s own tests create theirs on the Hub's staging server.

#### Planned

| Item | Scope | Needs the probe |
|---|---|---|
| No false corruption | A 64-digit blob name that is not the content's SHA-256 is compared with the file's SHA-256 git object ID before hf-fm calls it a mismatch. Only a file that fails the first comparison is read again. | no |
| Say what was not checked | `cache verify` tells a large file without a SHA-256 from a small git-stored one, and its summary counts such files and their bytes. The exit code does not change: nothing is known to be wrong with them. | no |
| 64-digit commits | `is_commit_hash` accepts 40 or 64 digits; `hf-hub` is updated once it does too. | no |
| Check by Xet hash | `cache verify`, the check after a download and the blob-name checks compare the Xet hash, if V2 blobs turn out to be named by it. `hf-xet` 1.8.2, already in the dependency tree, computes it from a local file without a network call (`hash_files_async`), but from its `legacy` module and with a context type it does not re-export, so hf-fm would depend on its internal crates. | yes |
| Blobs found by etag | The Windows link and the partial-download figures use the file's etag when there is no SHA-256. | yes |

**When.** The three items that need no probe make a release on their own. The other two wait for a public V2 repo and move to a later patch if none has appeared by then.

**Out of scope:** creating or uploading to V2 repos; writing to `huggingface_hub`'s shared blob store; checking git-stored files against their git object ID in `cache verify`, as `hf cache verify` does.

#### Plan for the three items that need no probe

Agreed on 2027-01-01, and run with the `plan-in-a-pr` skill: this section is the first commit of [#45](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/pull/45), from the `plan/v0.14.5` branch.

**What checking the entry against the code changed.** The comparison with the Xet hash moved to the items that wait, for the reason in the table. Until then, a file that matches neither hash is reported as corrupt or belonging to a Xet V2 repo, which hf-fm cannot check yet. And "large" has a natural limit, 10 MiB: in 193 public repos read on 2027-01-01, 3,345 files had no LFS entry and the largest was 9.52 MiB.

**A blob name is checked against both hashes it can be,** by one `pub(crate)` helper in `src/checksum.rs`. The SHA-256 is compared first, as before, so an ordinary cache is read no more than it was.

| Where | In a SHA-256 git repo, before | After |
|---|---|---|
| `cache move` | warns that intact files are corrupt | no warning |
| `cache move --relink`, blobs and snapshot copies | refuses an intact copy | accepts it |
| `cache dedupe --verify` | skips intact pairs as corrupt | links them |
| `du --verify-duplicates` | reports a copy that differs | identical |

**`cache verify` says what it could not check.** `VerifyStatus`, which is `#[non_exhaustive]`, gains one variant:

```rust
/// Present, over 10 MiB, and listed without a SHA-256: not checked.
NoSha256,
```

The summary counts those files and their bytes, and a warning goes to stderr. Files up to 10 MiB keep `no LFS hash`.

**64-digit commits.** `cache_layout::is_commit_hash` accepts 40 or 64 digits.

| # | Commit |
|---|---|
| 1 | `docs(roadmap): plan v0.14.5` |
| 2 | `fix(cache): recognise blobs named by a SHA-256 git object ID` |
| 3 | `feat(verify): say which large files could not be checked` |
| 4 | `fix(cache): accept 64-digit commit hashes` |
| 5 | `docs: v0.14.5` |
| 6 | Consistency pass by a fresh subagent, with `huggingface_hub`'s `_verification.py` and `_local_file_matches_sha256_etag` as the reference |
| 7 | `chore(release): bump version to v0.14.5` |

**Verification.**

- The git object ID, against `git hash-object` in a SHA-256 repository.
- For each of the four commands: an intact blob under each kind of name, and an altered one, which must still be reported.
- No SHA-256 at exactly 10 MiB, one byte over, and absent; 40 and 64 digits accepted as a commit, 63 and 65 refused.
- Nothing changed on an ordinary repo: `cache verify`, `du --verify-duplicates` and a `cache move` round trip in a throwaway `HF_HOME`, before and after.
- The test suite on macOS, run by the maintainer after the merge and before the tag.

#### As implemented

The plan held. One function, `checksum::names_content`, answers for `cache move`, `cache move --relink`'s blobs, `cache dedupe --verify` and `du --verify-duplicates`; a relink's snapshot files are compared with a set of names, so they have their own test of both hashes.

**End to end,** on `hf-internal-testing/tiny-random-gpt2` in a throwaway `HF_HOME`, v0.14.4 against this branch. On the repo as it is, the two gave the same output but for disk space and read speed. With its seven git-stored blobs renamed to their SHA-256 object IDs, v0.14.4 called all seven corrupt or different in `du --verify-duplicates`, `cache move` and `cache dedupe --verify`; this branch confirmed all ten files.

**The review** (commit 6, by a fresh subagent with `huggingface_hub`'s source as the reference) found no corruption newly missed, and four things to fix:

1. **The object ID was computed for a file of any size,** while `huggingface_hub` stops at 10 MiB, the most git holds on the Hub. A large blob that did not match would have been read a second time for nothing, with the progress bar still.
2. **Messages and docs sent the reader to `cache verify` for files it skips.** It checks the files listed with a SHA-256, not small git-stored ones. The claim was older than this release.
3. **A Xet V2 file of at most 10 MiB still reads `no LFS hash`.** The listing gives no way known yet to tell it from a git-stored one, so the docs say so.
4. **"Nothing is known to be wrong" was too strong** for a file whose content was not read.

Left as it is: a file listed at one size and cached at another is not reported as such when it has no SHA-256. That waits with the other Xet V2 items.

**Status: shipped** as v0.14.5 on 2027-01-01 (tag `v0.14.5`, published through Trusted Publishing), from [#45](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/pull/45): the three items that need no probe. The suite passed on macOS too (an M5 Pro, 1,043 tests). Checking by Xet hash and finding blobs by etag still wait for a public Xet V2 repo.
---

### v0.14.6 — The KV cache of MLA models ✓

**Theme.** `--check-gpu --context N` sizes the KV cache of every attention layout hf-fm knows but one. For multi-head latent attention (MLA: DeepSeek, Kimi K2, GLM-5) it prints `skipped` and judges the weights alone. `loadmaster`, `sift` and `xpeek` size it, which makes this hf-fm's clearest gap in the [ecosystem survey](../rust-ecosystem-comparison.md).

**The formula.** An MLA layer caches one compressed vector per token instead of a key and a value per head:

`layers × (kv_lora_rank + qk_rope_head_dim) × context × element size`

Models with DeepSeek's sparse attention also cache a key of `index_head_dim` values for the indexer that selects tokens, on each layer that has an indexer of its own. For DeepSeek-V3 at 32,768 tokens in 16-bit, the formula gives 61 × 576 × 32,768 × 2 = 2.30 GB.

#### Probe, before any code

Run on 2027-01-01 with `transformers` 5.27.1: a tiny random model of each architecture that declares `kv_lora_rank`, one forward pass, and every tensor in its cache counted.

| Model type | Cache measured |
|---|---|
| `deepseek_v2`, `deepseek_v3`, `glm4_moe_lite`, `axk1`, `mistral4`, `sarvam_mla`, `youtu` | the formula |
| `deepseek_v32`, `glm_moe_dsa`, `axk2`, `hy_v4` | the formula, plus the indexer key |
| `glm_moe_dsa` and `hy_v4` with `shared` entries in `indexer_types` | the indexer key on the `full` layers only: 21 of 78 in GLM-5.2 |
| `minicpm3` | the formula, but `llama.cpp` gives it a full KV cache |
| `mistral_large4_text` | less than the formula: some layers drop the `qk_rope_head_dim` part |
| `dots3_note_text` | more than the formula: some layers use a sliding window instead |
| `bailing_hybrid`, `kimi_linear`, `glm5_next_text`, `longcat_flash`, `hy_v4_vl_text` | not measured: the tiny model did not run. The first three mix in linear attention. |

**What it changed.** The plan was to apply the formula to every config with the two dimensions, except two models known to differ. That would have been wrong without a word for Ling-3.0 (`bailing_hybrid`), a hybrid that says so only through `layer_group_size`, a field of its own that hf-fm does not read. So hf-fm budgets the model types it has a reason to trust, and says why it skips the others.

**Which engines cache this.**

- `llama.cpp` (read at `7f5d680`) caches the same vector, with no separate value, and an indexer key on the same layers. A GGUF converted before it knew about MLA gets a full cache.
- vLLM sizes MLA as a single key head of `kv_lora_rank + qk_rope_head_dim`, unless `VLLM_MLA_DISABLE` is set.
- `transformers` has cached the vector only since 5.15, or 5.18 for the models with an indexer. Version 5.1.0 was measured caching every head in full, which for DeepSeek-V3 is 71 times more.

#### Plan

Run with the `plan-in-a-pr` skill: this section is the first commit of [#46](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/pull/46), from the `plan/v0.14.6` branch.

- **A new result, `KvCachePath::Mla`** (JSON `"path": "mla"`), with the vector's length, the indexer's length and the number of layers that have one.
- **A list of model types:** the eleven measured above to follow the formula, and `kimi_k2`, which engines run with DeepSeek-V3's code.
- **`MlaSkipped` stays, with a reason:** a model type not on the list, a missing dimension, or a layer layout the formula does not describe.
- **`ModelConfig` reads `index_head_dim` and `indexer_types`.** It is `#[non_exhaustive]`, so no caller breaks. `diff-config` compares them too.
- **The output names the method,** and the documentation says which engines it holds for.

| # | Commit |
|---|---|
| 1 | `docs(roadmap): plan v0.14.6` |
| 2 | `feat(check-gpu): budget the KV cache of MLA models` |
| 3 | `docs: v0.14.6` |
| 4 | Consistency pass by a fresh subagent, with the `llama.cpp` and `transformers` sources as the reference |
| 5 | `chore(release): bump version to v0.14.6` |

**Verification.**

- DeepSeek-V2-Lite, DeepSeek-V3, DeepSeek-V3.2, Kimi-K2.5 (whose dimensions are under `text_config`) and GLM-5.2, each against a figure worked out by hand.
- Every skipped case gives its reason; GQA, sliding-window and hybrid results do not change.
- `inspect --check-gpu --context 32768` on DeepSeek-V2-Lite, which reads headers only.
- On macOS, run by the maintainer after the merge and before the tag: the test suite, and `--check-gpu` on a real Apple GPU.

**Verdicts can change.** A model said to fit on its weights alone may now be said not to. That is the purpose, and the changelog says so.

**Out of scope:** the extra prediction layers (`num_nextn_predict_layers`), which engines cache only for speculative decoding; hybrid models that use MLA on some layers, and Mistral Large 4 (both in v0.14.7); quantized KV caches; and GGUF-only repos, which have no `config.json` to read.

#### As implemented

The plan held, with `index_topk_freq` read as well. **The review** (commit 4, by a fresh subagent with the sources as the reference and about 2,080 published configs) found the formula right for every official repo it checked, and these to fix:

1. **A cache counted too small, without a word,** for re-quantized repos whose `model_type` has no indexer but whose config does: a pruned DeepSeek-V3.2 and GLM-5.1 and 5.2 quants, published as `deepseek_v3` or `deepseek_v2`. Engines disagree on them, so they are skipped with that reason.
2. **The `transformers` version was wrong for the models with an indexer:** 5.18, not 5.15.
3. **An absent `indexer_types` does not always mean every layer.** Hy4 defaults to a period, and a config can state one. Both are skipped.
4. **`dtype`, the newer name of `torch_dtype`, was not read.** Older than this release; Sarvam-105B was sized at half its stated precision.
5. **No test held the list of model types.** One does now.

Left as it is: a config that gives its indexer layout only as `index_topk_pattern` is counted as if every layer had one, which overestimates.

**Status: shipped** as v0.14.6 on 2027-01-01 (tag `v0.14.6`, published through Trusted Publishing), from [#46](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/pull/46). On macOS (an M5 Pro), the suite passed, and `--check-gpu` on Youtu-LLM-2B gave the same weights and KV cache as on Windows.

---

### v0.14.7 — The KV cache, read from the weights

**Theme.** v0.14.6 sizes the cache of the MLA models on a checked list and skips the others. A skip is honest, but it does not help someone choosing a GPU. v0.14.7 reads what each layer caches from the weights' shapes, which `inspect` already has from the file headers. Planned for 2027-01-02.

**The idea.** A layer that caches a compressed vector has a matrix that produces it, and the output size of that matrix is the number of values cached per token. A layer without the matrix has no such cache of its own. No rule per model is needed, and the config's `model_type` does not matter.

**First look,** on 2027-01-01, from headers only, at the shapes of `kv_a_proj_with_mqa` and `indexer.wk`. Layers past `num_hidden_layers` are the extra prediction layer, and are not counted.

| Model | Vector | Indexer | Agrees with |
|---|---|---|---|
| DeepSeek-V2-Lite | 576 on 27 layers of 27 | none | v0.14.6 |
| GLM-5.2 | 576 on 78 of 78 | 128 on 21 | v0.14.6 |
| Ling-3.0-tiny | 576 on 6 of 24 | none | its `layer_group_size` |
| Kimi-Linear | 576 on 7 of 27 | none | its `linear_attn_config.full_attn_layers` |
| GLM-5.3-Flash | 512 on 11 of 45 | 128 on the same 11 | its `layer_types`; its `indexer_types` says all 45 |
| `cerebras/DeepSeek-V3.2-REAP-345B-A37B`, published as `deepseek_v3` | 576 on 61 of 61 | 128 on 61 | its architecture, not its `model_type` |

Mistral Large 4 was not read: it has no `model.safetensors.index.json`. Its source says that a layer reusing another's cache has no such matrix, and that one without rotary encoding has a narrower one.

**Three levels of answer,** instead of a figure or a skip:

1. **Checked:** the model type is on the list. The figure, as in v0.14.6.
2. **Read from the weights, not checked:** the figure, marked as an estimate in the text and in `--json`.
3. **Neither possible:** skipped, with the reason.

**The probe becomes a script,** run by the maintainer before a release: a tiny random model of each architecture `transformers` knows, its cache counted at two context lengths, which separates what grows from what does not. Its results are compared with hf-fm's figures, for MLA and for every other layout hf-fm sizes. hf-fm itself never runs Python or a repo's code.

**To settle before any code:**

- The names of these weights across architectures, and in GGUF files.
- Quantized files, where a weight's shape can be packed. A shape that cannot be trusted gives no estimate.
- What GLM-5.3-Flash's indexer caches: it groups its keys (`index_kpool` 4), so 128 values per token is not established.
- Where `llama.cpp` and vLLM differ from the estimate. MiniCPM3 is the known case: `llama.cpp` and `transformers` cache it differently.
- The fixed state of linear-attention layers, which does not grow with context: on its own line, as for the Mamba hybrids, computed or `excluded`.

**What headers cannot tell:** a sliding window still comes from the config.

---

### v0.15.0 — Multi-GPU + multi-context `--check-gpu` matrix

Renumbered from v0.14.0 on 2026-12-05, when v0.14.0 took `cache move --relink`. Moved to the [multi-GPU roadmap](multi-gpu-roadmap.md) on 2026-10-31: its theme is GPU reach, not cache management, and it waits on hardware (a second GPU) rather than on anything in the v0.12.x line. `--check-gpu all`, `--check-gpu --context-sweep`, `--check-gpu --processes` and the gated-repo estimated verdict are all there, with the reference analysis for the RTX 5050 in the PCIEX2 slot.

---

### `inspect` pickle-safety verdict — candidate (post-v0.15, gated on anamnesis)

Surfaced by the June 2026 [Rust-ecosystem survey](../rust-ecosystem-comparison.md) (the `llm_hunter` entry): no Rust tool gives an *offline, load-safety* verdict on a PyTorch `.pth`, and the one forensic tool adjacent to the space explicitly disclaims pickle-opcode analysis. anamnesis already understands pickle safety — its `.pth` parser enforces a strict GLOBAL allowlist (weights-only-equivalent) and the v0.6.6 pickle-VM hardening means a crafted file can't DoS the parser. The only missing piece is *surfacing* it.

**October 2026 re-check** (the survey's v0.12.2 revision): `llm_hunter`'s README and source no longer contain the disclaimer quoted above, and the survey no longer cites it. The gap is also narrower: [`assay`](https://github.com/mlab-sh/assay), a GitHub-only scanner first seen in June 2026, describes offline pickle code-execution checks for safetensors / GGUF / pickle files; that is verified from its README only.

**December 2026 re-check** (the survey's v0.13.1 revision): the gap this entry was opened for is closed. [`xpeek`](https://github.com/samehaisaa/xpeek) 0.2.0 (2026-11-29, on crates.io, PyPI and Homebrew) ships `xpeek check`, a non-executing pickle VM with an opcode audit, nested `_load_from_bytes` included; it exits 1 on dangerous opcodes and 2 on non-allowlisted globals, locally and over HTTP Range (verified from its README only). An offline, Rust-native CLI verdict therefore exists, and the "Why it fits" paragraph below no longer argues for novelty of any kind. What would remain for hf-fm is integration: the verdict printed by the `inspect` hf-fm users already run, on the `--cached` path and remotely, from the same allowlist anamnesis enforces, and available to library consumers such as candle-mi. That is a smaller case than the one this entry was opened on; reweigh it against the queue when the anamnesis scan API lands, and consider pointing users at `xpeek check` instead.

| Feature | Scope |
|---------|-------|
| `inspect <repo> file.pth --cached` safety line | After the tensor table, print a pickle-safety verdict from anamnesis's GLOBAL scan: `Pickle: N globals, all tensor-reconstruction (safe to load)` or `⚠ references os.system / posix — arbitrary-code-execution risk under torch.load(weights_only=False)`. `--json` gains a `pickle_safety` object (`globals` / `disallowed` / `verdict`). Binary-side rendering only — no new library API on hf-fm's side. |
| Gated on anamnesis | Needs anamnesis to expose a *non-failing* enumerate-globals scan (today it fails closed on the first disallowed global). Tracked under anamnesis [ROADMAP → Future Directions](../../../anamnesis/ROADMAP.md) ("Pickle GLOBAL safety scan"). Until then hf-fm only gets pass/fail (parse succeeds → safe; parse errors → unsafe-or-malformed) without the itemised list. |

**Why it fits, and where it stops.** It extends "inspect before you download" to "is it safe to *load*" — on-mission, leveraging capability already built, and differentiated from candle's own pickle reader (no allowlist, no signal). Deliberately a *thin surface over what the parser already knows* — **not** a malware-DB scanner or entropy/forensic profiler (that is `llm_hunter` / `modelscan`'s lane, consciously passed on). Prior art exists (`picklescan`, Protect AI `modelscan`, HuggingFace's server-side upload scanning), so the value is the **offline, Rust-native CLI verdict** for consumers outside the Python tooling path (e.g. a candle-mi pipeline), not novelty. *(Since November 2026 `xpeek check` provides that verdict too; see the December re-check above.)*

**Provisional placement:** a small v0.15.x patch or the v0.16 opener once the anamnesis scan API lands; the version is deliberately unassigned until then.

---

### Cache-only inspect under a custom cache directory — candidate (minor-version boundary)

Left out of v0.12.3 by its decision 1, which gave `_with_config` twins to the eight functions that can reach the network and to no others. The ten below read only the local cache, and they find it with `cache::hf_cache_dir()`, never `FetchConfig::output_dir`. A caller who downloads into a custom cache directory therefore cannot read those files back through them: they look in the default cache, not the one the files went into. `resolve_cached_path`, the public primitive under most of them, has the same limit, and keeps its signature.

| Family | Functions |
|---|---|
| Cached header inspection | `inspect_safetensors_cached`, `inspect_gguf_cached`, `inspect_npz_cached`, `inspect_pth_cached`, `inspect_repo_safetensors_cached` |
| Cached config and index reads | `fetch_model_config_cached`, `fetch_adapter_config_cached`, `fetch_shard_index_cached` |
| Cached file listings | `list_cached_safetensors`, `list_cached_tensor_files` |

**Two shapes, to choose between when this is picked up.** Ten more `_with_config` twins, uniform with v0.12.3's eight; or one type built from `&FetchConfig` whose methods mirror all eighteen functions (v0.12.3's option (c)), which would then take in the eight twins as well.

**Belongs with** the cache-directory environment variables (`HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `XDG_CACHE_HOME`). They settle the same question for the default case, namely which cache these functions read, and they also wait for a minor-version boundary, because honouring them moves where hf-fm looks for some users.

**Provisional placement:** unassigned. Nothing presses today: candle-mi, hf-fm's one library consumer, leaves `output_dir` unset (the NPZ report's finding 2 notes it). It goes to the first minor-version boundary where a consumer needs these paths under a custom cache directory, or to the one that takes the environment variables, whichever comes first.
