# hf-fm Dogfooding Report: MDLM-OWT Remote-Inspect Session

**Date:** May 29, 2026 | **hf-fm version:** 0.10.3 | **Target:** v0.10.4

---

## Context

While reverse-engineering the architecture of `kuleshov-group/mdlm-owt` (a masked
diffusion language model) for the candle-mi diffusion backend, we drove `hf-fm`
end-to-end on the **inspect-before-downloading** path: list files, inspect the
single `.safetensors` remotely, and pull only the small Python / config / README
sources needed to read the forward math — all without downloading the 647 MiB
weights. The architecture was fully pinned from this session alone (bidirectional
12-block DiT, fused QKV, rotary on q/k, GELU-tanh MLP, constant adaLN conditioning,
GPT-2 BPE tokenizer).

This was primarily a **success report** — the dogfooding path worked as designed —
with three minor usability notes, none of them bugs.

---

## What worked

| Command | Result |
|---------|--------|
| `hf-fm list-files kuleshov-group/mdlm-owt` | 6 files, 647 MiB. Clean table; correctly flagged non-LFS files with the `—` legend (`— = not an LFS file`). |
| `hf-fm inspect …` (no filename) | Per-file rollup: 131 tensors, 169.6M params. |
| `hf-fm inspect … model.safetensors --tree` | The winner. Full layout via HTTP Range — `Source: remote (2 HTTP requests)`, 13.4 KiB header. Collapsed the 12 repeated blocks to `blocks.[0..11] (×12)` with dtype/shape/size per tensor. |
| `hf-fm download-file … "*.py" --flat` / `config.json` / `README.md` | Glob + flat copy worked; pulled the source so the exact forward math could be read. |

The whole investigation ran remotely without downloading the weights — exactly the
dogfooding path `inspect --tree` was built for.

> **Note:** the one error hit during the session — an `I/O error at :TEMP/...` — was
> a user-side mistake (PowerShell `$env:TEMP` used inside the Bash tool, not
> expanded). hf-fm's error message was clear and surfaced the bad path correctly.
> Not an hf-fm issue.

---

## Findings

All three were validated against the v0.10.3 source before filing. Findings 1 and 2
land in [v0.10.4](../roadmaps/cache-management-roadmap.md) as a render-path
"dogfooding polish" thread alongside the `--check-gpu` budgeting work; finding 3 was
already on the roadmap.

### 1. Bare `inspect <repo>` hides tensor names, no nudge to per-tensor views (MEDIUM)

A bare `inspect <repo>` with no rendering flag resolves to the per-file rollup
(`print_multi_file_summary`), which prints only `File / Tensors / Params` columns and
the `N files, N tensors, … params` summary — **no tensor names**, and no hint that
`--tree`, `--dtypes`, a literal `<filename>`, or the v0.9.7 numeric index would show
per-tensor detail. The user landed on `131 tensors, 169.6M params` and had to already
know to append `--tree`.

**Proposed:** a one-line footer hint after the summary, special-cased for the common
single-`.safetensors` repo where the rollup is least informative (one row, a param
count, nothing else). Render-path only. → **v0.10.4.**

### 2. Repo-level `Source: mixed` is opaque — and hardcoded (LOW; correctness smell)

The user read `Source: mixed` as opaque and suggested a legend. Investigation
confirmed it is worse than opaque: on the network repo-inspect path the label is the
**hardcoded constant `"mixed"`** ([src/bin/main.rs:5643](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.3/src/bin/main.rs#L5643)),
not derived from anything — the per-file source returned by `inspect_repo_safetensors`
is discarded at the `.map(|(name, info, _source)| (name, info))` site
([src/bin/main.rs:5624](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.3/src/bin/main.rs#L5624)). So `mixed` prints even when
every file was range-fetched remotely. It is a constant masquerading as computed state.

**Proposed:** thread the discarded `_source` through and compute the label honestly —
`cached` (all local), `remote` (all range-fetched), or `mixed (N cached, M remote)` for
a genuine split — bringing the repo-level header into line with the per-file inspect's
already-accurate `cached` / `remote (2 HTTP requests)` label
([src/bin/main.rs:5351-5355](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.3/src/bin/main.rs#L5351)). → **v0.10.4.**

### 3. No `cat`-style content view for small text files (LOW — already planned)

`download-file` writes to disk and the file is then `Read` back — fine for a
downloader, but there is no stdout dump for small text files (config / modeling
source), a common inspect-before-build need. The user pulled `*.py`, `config.json`,
and `README.md` to disk only to read them.

**Already on the roadmap** as
[v0.11.5 `hf-fm peek`](../roadmaps/cache-management-roadmap.md#v0115--hf-fm-peek-arbitrary-small-file-fetch-no-anamnesis-dispatch)
("with no `--head`/`--tail` flag, behaves like `cat` over the substrate"). This
session independently corroborates that feature's dogfooding origin (the
candle-mi `index.json.gz` peek case) from the opposite direction. **Not**
duplicated into v0.10.4. → **v0.11.5** (renumbered from the original v0.11.4
target once PTH inspect grew into its own release).

---

## Impact on This Session

None of the three blocked the work — the architecture was fully pinned from the
remote inspect path. The notes are friction, not failure: finding 1 cost one extra
"oh, I need `--tree`" round-trip; finding 2 was a moment of confusion over an
uninformative label; finding 3 was the minor annoyance of disk round-trips for files
that only needed to be read once. The session's headline is that
`inspect --tree` + `download-file --flat` made a 647 MiB model fully legible without
downloading the weights.
