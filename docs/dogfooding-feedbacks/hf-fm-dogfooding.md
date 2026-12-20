# hf-fm Dogfooding Report — GemmaScope Investigation

**Date:** 2026-04-18
**hf-fm version:** 0.9.6
**Context:** Used hf-fm to investigate the `mntss/gemma-scope-transcoders` format for anamnesis Phase 4.1 scoping. Three subcommands exercised: `list-files`, `download-file`, `inspect`, `info`.

---

## Summary

hf-fm handled the investigation workflow smoothly. The one clear gap: `inspect` is safetensors-only and produces a technically-correct but ecosystem-unfriendly error when fed an NPZ file. Everything else worked as expected.

---

## What worked well

### `hf-fm list-files <repo>`

Clean tabular output with size, SHA256 (for LFS files), total count, and a legend for non-LFS entries. Zero downloads — perfect for reconnaissance.

```text
  File                         Size  SHA256
  ────────────────────────────────────────────────
  config.yaml               2.5 KiB  —
  features/index.json.gz   1.64 MiB  c666ed423c21
  features/layer_0.bin   154.27 MiB  7ea9b5a94a74
  ...
  ────────────────────────────────────────────────
  29 files, 3.71 GiB total
  — = not an LFS file (no SHA256 tracked by the Hub)
```

Discovered immediately that (a) there are no safetensors, (b) the repo has a `config.yaml` separate from weights, and (c) `features/index.json.gz` exists (a strong hint at a custom index format). That alone was enough to plan the investigation.

### `hf-fm download-file <repo> <path> --output-dir . --flat`

Single-file fetch with live progress output (`10%`, `20%`, ...). Saved having to download the full 3.71 GiB just to inspect metadata files. Crucial for iterative investigation — we only downloaded 411 MiB total out of a 3.7 GiB repo.

### `hf-fm info <repo>`

Returned `(no README.md found)` cleanly. That's itself a useful investigation signal — the repo is undocumented, so we had to reverse-engineer. No failure, just honest reporting.

---

## What could be improved

### Gap 1 — `hf-fm inspect` is safetensors-only, errors cryptically on NPZ

**What happened:**

```bash
$ hf-fm inspect google/gemma-scope-2b-pt-transcoders layer_11/width_16k/average_l0_5/params.npz
error: safetensors header error for layer_11/width_16k/average_l0_5/params.npz:
       failed to parse header JSON: expected value at line 1 column 1
```

The error is technically accurate — `inspect` read the first bytes expecting safetensors JSON, got an NPZ ZIP signature, and the JSON parser choked. But:

- The file extension is clearly `.npz`, a well-known format
- The error message implies the file is corrupt, when in fact `inspect` simply doesn't support this format
- A user encountering this for the first time will think their download is broken

**Suggested fix (minimal):** check file extension before attempting to parse. If not `.safetensors`, emit a clearer error:

```text
error: hf-fm inspect supports .safetensors only (got .npz).
       Try `amn inspect <local-file>` after downloading.
```

**Suggested fix (ambitious):** delegate to anamnesis for non-safetensors formats. `hf-fm inspect` could download a small range (e.g. last 64 KiB of a ZIP to read the central directory, or the NPY header of a bare `.npy`) and display tensor metadata without a full download — exactly the pattern already implemented for safetensors. This would be deep cross-crate dogfooding.

### Gap 2 — `--flat` collapses nested paths, risking name collisions

GemmaScope Google weights use the path pattern:

```
layer_11/width_16k/average_l0_5/params.npz
layer_12/width_16k/average_l0_6/params.npz
...
```

With `--flat`, all 26 files would become `params.npz` in the target directory, overwriting each other. This is technically documented ("Copy downloaded files to flat layout: `{output-dir}/{filename}`") but the name-collision risk is non-obvious.

**Suggested fix:** when `--flat` is used with multiple matches (or a glob expansion), detect potential collisions and either (a) emit a warning and use a disambiguation scheme, or (b) refuse and require explicit `--flat-rename` / `--flat-unsafe`.

For single-file downloads this is a non-issue, but a user tempted to do `hf-fm download-file <repo> "layer_*/*.npz" --flat` would silently lose 25 of 26 files.

### Gap 3 — no `--preset` for non-safetensors weight formats

The help text mentions presets: `safetensors`, `gguf`, `pth`, `config-only`. Missing: `npz`. For a repo like `google/gemma-scope-2b-pt-transcoders` (hundreds of NPZ files + config), there's no one-shot command to download "just the weights + config". You have to use glob filters manually.

**Suggested fix:** add `--preset npz` that matches `*.npz` + common config file patterns (`config.yaml`, `config.json`).

### Gap 4 — no visible way to inspect per-file metadata without full download for non-safetensors

Within this investigation we *could* download entire files (sizes were 2.5 KiB to 288 MiB — manageable). But for genuine "scout before downloading" work on, say, a 10 GiB NPZ, we'd be stuck. Safetensors has HTTP-range inspection already; extending the same pattern to NPZ (ZIP central directory is at file-end) and GGUF (fixed header) would close this gap entirely.

This is effectively Gap 1's "ambitious fix" restated — it's the same underlying capability.

### Gap 5 — minor: the version-mismatch hint we added locally to anamnesis has no equivalent in hf-fm

Not really a gap in hf-fm itself, just an observation: in our anamnesis work this week we added a stale-binary guard to CLI integration tests. hf-fm's own CLI tests (if any) might benefit from the same pattern, but I didn't check its repo. Flagging for awareness, not as a bug.

---

## Suggested hf-fm issues to file

If these gaps resonate, they map to discrete GitHub issues:

1. ✅ **Resolved 2026-04-20** — **"`inspect` should give a clear error on unsupported file types"** — Gap 1 minimal fix. 30-min change. See *Resolution log* below.
2. **"`inspect` should delegate to anamnesis for NPZ / GGUF / PTH via HTTP-range reads"** — Gap 1 ambitious fix. 1-2 day feature. *Still open.*
3. **"`--flat` should warn or refuse when multiple files would collide"** — Gap 2. 1-hour change. *Still open.*
4. ✅ **Resolved 2026-04-20** — **"Add `--preset npz` for NumPy-based weight repos like GemmaScope"** — Gap 3. 30-min change. See *Resolution log* below.

Gap 4 is covered by issue 2 (they're the same work).

---

## What we would have loved (out of scope, wish-list)

- **`hf-fm cat <repo> <path>`** — print small text files (< 1 MiB) to stdout without materializing them on disk. `config.yaml` was 2.5 KiB; piping it to `less` would have been ideal.
- **`hf-fm inspect --size-distribution <file>`** — for variable-chunk formats, a quick distribution summary of chunk sizes would have shortcut our Python-assisted analysis of `layer_11.bin`'s offsets.

Both are niche; flagging them as "would have been delightful" rather than "should be prioritized."

---

## Conclusion

hf-fm did its job. The investigation succeeded on four subcommands, three of which were flawless. The one gap (`inspect` on NPZ) is small and has a clear fix path. Continuing to dogfood `hf-fm` for this kind of format spelunking seems like a sound strategy — each investigation surfaces one or two actionable improvements.

---

## Resolution log — 2026-04-20

Addressing issues #1 and #4 from the list above, plus discoverability work that grew organically from the Gap 1 discussion.

### Issue #4: `--preset npz` shipped

New `Npz` variant on the `Preset` enum; new `Filter::npz()` helper; four dispatch sites updated (`download`, `dry-run`, `list-files` glob expansion, `warn_redundant_filters`). Patterns: `*.npz`, `*.npy`, `config.yaml`, `*.json`, `*.txt` — matches GemmaScope, bare `.npy` repos, and their configs. Verified against `google/gemma-scope-2b-pt-transcoders` — the glob correctly filters to hundreds of `.npz` files.

### Issue #1: unsupported-type error shipped

New `FetchError::UnsupportedInspectFormat { filename, extension }` variant + extension guard at the top of `run_inspect_single`. The previous misleading error —

```text
error: safetensors header error for <path>: failed to parse header JSON: expected value at line 1 column 1
```

— is replaced with:

```text
error: hf-fm inspect supports .safetensors only (got .npz for <path>)
```

Retry classification updated so the new variant is non-retryable (parallel to `SafetensorsHeader`).

### Additional discoverability work: `inspect --list` + numeric indices

The resolution of #1 surfaced a deeper UX question — "if a newbie doesn't know which file to pass, how do they find out?" Addressed with a coordinated suite:

- **`inspect --list`** — numbered table of `.safetensors` files (filename + size), sorted alphabetically so shard orderings are natural. Header shows `Repo:` and `Rev: <commit-sha> (<ref>)` so the user sees which snapshot they are looking at. No header parsing.
- **Numeric index as `filename`** — `hf-fm inspect <repo> 3` resolves against the same alphabetical listing. Literal filenames continue to work; only bare integers are re-interpreted.
- **Transparency line** — index-based runs print `Resolving index 3 → <name> (repo rev: <short-sha>)` to stderr before proceeding, so the user can Ctrl-C if the resolved name isn't what they expected.
- **Composes with `--cached`** — lists from the local snapshot; immune to remote changes.
- **Composes with `--revision`** — locks both `--list` and the follow-up `inspect <n>` run to the same commit. The `--list` footer advertises the exact SHA to pass for reproducibility when no `--revision` was supplied.
- **Clear bounds error** — `index 5 is out of range (repository has 4 .safetensors files — use 1..4; run \`hf-fm inspect <repo> --list\` to see them)`.
- **`after_help` examples block** on `hf-fm inspect --help` — four concrete invocations plus a note on index stability.

Two new public APIs came out of this: `repo::list_repo_files_with_commit` (returns files + SHA) and `inspect::list_cached_safetensors` (cheap name-and-size enumeration of a cached snapshot). The existing `list_repo_files_with_metadata` is now a thin wrapper over the new one — zero breaking changes for the seven existing callers.

### Known narrow gap uncovered: `--cached --revision <full-sha>` does not resolve

While building the `--revision` hardening for `inspect --list`, we surfaced a pre-existing limitation of every `--cached` code path in the crate. Worth recording for a follow-up PR.

**How the HF cache indexes things.** On disk, a cached repo looks like:

```text
<cache>/models--<org>--<name>/
  refs/
    main                 ← file, contents: "abc123def…" (a commit SHA)
    v1.0.0               ← file, contents: "fed321abc…"
  snapshots/
    abc123def…/          ← directory per commit
      model.safetensors
    fed321abc…/
      …
```

The `refs/` directory holds named pointers (branches, tags). Each file's *content* is the commit SHA it resolves to. The `snapshots/` directory is keyed by the SHA itself.

**What `read_ref` does.** Given `revision = "main"`, it reads the file `refs/main` → gets the SHA → returns it. Given `revision = "v1.0.0"`, same — reads `refs/v1.0.0`. But given `revision = "abc123def…"` (a raw SHA), it tries to read a file `refs/abc123def…` — which does **not** exist, because SHAs live in `snapshots/`, not `refs/`. `read_ref` returns `None`; the `--cached` path concludes "nothing cached"; `--list` prints `Rev: (unknown)` and an empty table.

**Why this is pre-existing, not a regression.** Every `--cached` path in the crate (`inspect_safetensors_cached`, `inspect_repo_safetensors_cached`, `resolve_cached_path`, and now `list_cached_safetensors`) uses the same `cache::read_ref` lookup and has the same limitation. The `--list` feature just made the failure mode newly *visible* because it prints `Rev:` prominently — previously the mismatch silently returned "no data".

**The fix (future PR).** In `read_ref` (or a small wrapper), when the ref-file lookup fails, additionally try: does `revision` look like a hex SHA, and does `snapshots/<revision>/` exist as a directory? If yes, treat `revision` as the commit hash directly. ~10 lines in [`src/cache.rs`](../../src/cache.rs), benefits every cached path, deserves its own tests.

**Why it is narrow in practice.** 99% of users pass branch/tag names (`main`, `v1.0.0`) or nothing (defaults to `main`). Raw-SHA pinning is primarily a reproducibility tool for scripts, and scripts usually target the remote path (no `--cached`), where passing a SHA works fine (verified in this session against `lightonai/LightOnOCR-2-1B --list --revision <full-sha>`).

### Suggested issue for the follow-up PR

5. **"`--cached` should accept a raw commit SHA as `--revision`"** — Known narrow gap. ~10-line fix in `cache::read_ref` + a small test. Affects every `--cached` path. Low risk, narrow scope.
