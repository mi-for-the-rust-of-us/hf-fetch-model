# hf-fm Dogfooding Report — anamnesis Phase 5 BnB encode validation

**Date:** 2026-05-17
**hf-fm version:** 0.10.2
**Context:** Used `hf-fm` to support `anamnesis` Phase 5 ("Lethe" — BnB encode kernels: `NF4` / `FP4` / `INT8`). After landing the encode kernels with a sign-of-zero preservation rule (a deliberate narrow divergence from `bitsandbytes`' Python decode that lets the encode round-trip recover the original nibble byte-exactly on `FP4`), the task was to *harden* the validation by adding cross-architecture fixtures — answering "does the sign-of-zero rule generalise beyond a single Llama-arch fixture from one HF org?". `hf-fm` was the entire investigation surface: cache introspection, Hub search, candidate inspection, and tensor-layout compatibility checks — no shell scripting, no direct `~/.cache/huggingface/hub` walks. **Ten distinct top-level subcommands exercised across two sessions** (`list-families`, `du`, `search`, `list-files`, `inspect`, `diff`, `info`, `status`, `cache path`, `discover`). Not exercised: `download-file` (no actual download attempted in this session) and the other `cache` sub-subcommands (`clean-partial` / `delete` / `gc` / `verify`).

---

## Summary

`hf-fm` v0.10.2 covers the full HF-cache lifecycle end-to-end, with consistent tabular output and tasteful composition (`inspect --filter --dtypes`, `diff --cached --filter`, `cache path` as bare shell-substitutable text). The biggest **single win** was `diff --cached --filter` — it surfaced the BnB `quant_state.bitsandbytes__{nf4,fp4}` companion-tensor naming convention in two commands, exactly the "are these two pipelines compatible" question I needed answered before adding a Qwen3 fixture. The biggest **single gap** is **inline metadata enrichment** — `search` results already show `[library, pipeline]` inline (good) but not full **tags** (e.g. `bitsandbytes`, `4-bit`) or **size**, and `discover` shows neither — forcing per-candidate round-trips to `search --exact` / `list-files` / `inspect`. Closing that gap would compress the typical "find a candidate matching X criteria" workflow from many commands to one.

---

## Subcommands exercised

| Subcommand | Purpose served | Outcome |
|---|---|---|
| `list-families` | "What model architectures do I already have cached?" | Immediate answer, grouped by family |
| `du` | "What's the size breakdown of my cache?" | Sorted-by-size table with total footer |
| `search "bnb fp4" --limit 30` | "What BnB-FP4 models exist on HF?" | 13 hits, sorted by download count |
| `search "qwen bnb-4bit" --limit 25` | "Cross-architecture NF4 candidates?" | 25 unsloth variants |
| `search <repo> --exact` | "Is this candidate actually bitsandbytes-quantized?" | Full tag list surfaced `bitsandbytes` / `4-bit` / arch tag (`Model Optimizer` rejections happened earlier via regular `search`'s inline `[library, pipeline]` annotation) |
| `list-files <repo>` | "How big is this model before I download?" | Per-file table with SHA256 |
| `inspect <repo> --filter --limit` | "Does this remote model use the same tensor naming as my fixtures?" | Header range-fetch, answered without download |
| `inspect <repo> --dtypes` | "What's the quant structure?" | One-shot histogram of U8 / F32 / F16 buckets |
| `diff <A> <B> --cached --summary` | "How similar are these two quant variants?" | One-line bucket counts |
| `diff <A> <B> --cached --dtypes` | "What's the dtype-bucket-level delta?" | Side-by-side per-dtype histograms with Δ Size column |
| `diff <A> <B> --cached --filter` | "What specifically differs?" | **Surfaced `quant_state.bitsandbytes__nf4` vs `__fp4` naming** |
| `info <repo>` | "What does the README say?" | Pipeline / Library / Tags + N README lines |
| `status <repo>` | "Is this cached fixture complete?" | Per-file completion table |
| `cache path <repo>` | "Where is this on disk?" | Bare path, `$(...)`-substitutable |
| `discover --limit 60` | "What architectures don't I have yet?" | Top-model-per-family list |

---

## What worked very well

### `list-families` + `du`: the right two-command answer

For "what BnB models do I have cached", these two together replaced what would otherwise have been `find ~/.cache/huggingface/hub -name '*.json' | xargs grep -l bnb` + `du -sh`. The `Family` axis on `list-families` is exactly the right grouping for the cross-architecture question. `du`'s sorted-descending-with-total table is genuinely better than `du -sh ... | sort -hr`.

### `search`'s inline `[library, pipeline]` bracket already filters out wrong pipelines

```text
hf-fm BitPhinix/DeepSeek-V3-0324-FP4 (2 downloads)  [Model Optimizer, text-generation]
```

The `[library, pipeline]` annotation that regular `search` appends to every row was enough to reject `BitPhinix/DeepSeek-V3-0324-FP4` on sight — its `Model Optimizer` library tag meant NVIDIA TensorRT, not `bitsandbytes`. Different codebook entirely. Without that inline visibility I would have downloaded ~10 GB before discovering the mismatch. This is the right shape for the "is this candidate worth a closer look" first-pass — no `--exact` round-trip needed in this case.

### `search --exact` was still required to confirm `bitsandbytes` for the survivors

```bash
hf-fm search "ema1234/qwen_mcqa_bnb_fp4" --exact
# Tags: transformers, safetensors, qwen3, ..., 4-bit, bitsandbytes, region:us
```

Once `search` narrowed to candidates tagged `[transformers, text-generation]`, I could not tell from the inline annotation alone which of them was specifically `bitsandbytes`-quantized — every bitsandbytes model carries the generic `transformers` library tag. `--exact` exposes the full tag list, which is what surfaced the definitive `bitsandbytes` confirmation (and the `qwen3` architecture, and the `4-bit` granularity). This is the right tool when you need the *full* picture — but it should be the *second* command, not the first.

### `search` rows are prefixed with `hf-fm` for copy-paste affordance

```text
hf-fm unsloth/Qwen2.5-7B-Instruct-bnb-4bit            (231,299 downloads)  [transformers, text-generation]
```

Each row begins with the literal `hf-fm ` prefix, so the row is the exact command to run next. Tasteful — and one of those small choices that compounds.

### `inspect <remote> --filter --limit`: validates a candidate without downloading

```bash
hf-fm inspect ema1234/qwen_mcqa_bnb_fp4 --filter gate_proj --limit 6
```

One HTTP-range request told me:
- Tensor naming is `model.layers.{N}.mlp.gate_proj.weight.{absmax,quant_map}` — **identical** to our existing Llama fixtures, so the fixture-generator template ports as-is.
- `--dtypes` confirmed the FP4 structure: 392×U8 (packed nibbles) + 392×F32 (absmax + quant_map) + 114×F16 (passthrough).

This is the killer feature for the "candidate fixture model" workflow. The header range-fetch design is exactly the "1 MiB to validate a 533 MiB file" pattern the README sells, and it works.

### `diff --cached --filter`: surfaces compatibility-relevant differences instantly

```bash
hf-fm diff medmekk/Llama-3.2-1B-Instruct-bnb-nf4 \
            HF-Quantization/Llama-3.2-1B-BNB-FP4 \
            --cached --filter "model.layers.0.mlp.gate_proj"
```

Returned in one screen:

```text
Only in A (1 tensor):
    model.layers.0.mlp.gate_proj.weight.quant_state.bitsandbytes__nf4  U8  [82]

Only in B (1 tensor):
    model.layers.0.mlp.gate_proj.weight.quant_state.bitsandbytes__fp4  U8  [81]

Matching: 3 tensors identical
```

This answered "do all BnB orgs use the same companion-tensor naming convention?" in two commands. The byte-length difference (82 vs 81) even hinted at format-name string encoding inside the quant_state blob — worth a follow-up in `anamnesis`.

### `cache path` is a tasteful CLI primitive

Bare path output, no labels, no quoting decoration. `cd $(hf-fm cache path ...)` works in any shell. The kind of small choice that compounds.

---

## What could be improved

### Gap 1 — `search` results lack inline full tags + size (HIGH)

**What happened:** `search "bnb fp4"` returned 13 results. Regular `search` already shows `[library, pipeline]` inline (genuinely useful — see the BitPhinix `Model Optimizer` example above), but it does **not** show the full tag list or file size. To filter to "actually `bitsandbytes`-tagged, actually <1 GiB", I had to:

1. Run the search (13 results; `[library, pipeline]` annotations let me drop one `Model Optimizer` repo on sight → 12 plausible)
2. For each of ~5 plausible candidates that all showed `[transformers, text-generation]` (i.e., not visibly distinguished by the inline annotation), run `search --exact <repo>` to confirm the `bitsandbytes` tag (~5 commands)
3. For each survivor, run `list-files <repo>` to see file sizes (~3–5 commands)

That's roughly **9–11 commands** to filter 13 results. The shape that would close the loop is one command per filtering question — *not* per candidate.

**Suggested fix (minimal):** add a `--show <columns>` flag that opts in to inline metadata columns beyond the existing `[library, pipeline]`:

```bash
hf-fm search "bnb fp4" --show=tags,size
```

```text
  Repo                                             Downloads  Tags                            Size
  HF-Quantization/Llama-3.2-1B-BNB-FP4-BF16              5    transformers, bitsandbytes, …  1.5 GiB
  saxman/Qwen3-Coder-30B-A3B-Instruct-bnb-fp4            4    transformers, bitsandbytes, …  18.2 GiB
  ema1234/qwen_mcqa_bnb_fp4                              2    transformers, bitsandbytes, …  548 MiB
  ...
```

**Suggested fix (ambitious):** show full tags always (the tag list is in the same HF API response that already provides `[library, pipeline]` — zero extra round-trip). Show approximate size as an opt-in flag (`--show size`) since that requires one extra API call per result.

---

### Gap 2 — `search` doesn't compose free-text query with `--tag` filter (HIGH)

**What happened:** the help text shows `--tag <TAG>` exists, but I couldn't form the right mental model for `hf-fm search "fp4" --tag bitsandbytes`. The natural reading is "models matching 'fp4' AND tagged 'bitsandbytes'", which would have cut my 13 results to ~6 instantly. I'm not sure whether this works today and I didn't try — that itself is a discoverability issue.

**Suggested fix:** if `--tag` already composes with the positional query, an example in `--help` would close the gap:

```text
Examples:
  hf-fm search "fp4" --tag bitsandbytes      # text-match AND tag-match
  hf-fm search --tag gguf --limit 50         # tag-only
```

If it doesn't compose, make it compose — this is the textbook "first filter I'd reach for".

---

### Gap 3 — `list-families` doesn't surface quantization format (MEDIUM)

**What happened:** to answer "what BnB models do I have cached", I scanned the `list-families` output's repo names manually for `bnb` / `BNB` / `4bit` / `INT8` / `FP4`. This works because the convention is well-established in repo names, but it doesn't generalise to `GPTQ` / `AWQ` / `GGUF` formats whose presence is less reliably encoded in the name.

**Suggested fix:** a `--show quant` column read from cached snapshots' `config.json` (HF cards typically include `quantization_config.quant_method` for transformers models) — or from filename heuristics for GGUF (`*.gguf` → `gguf` quant). Even an approximate inference would be better than name-scanning.

Or a complementary `hf-fm list-cached --tag bitsandbytes` subcommand — same conceptual axis as `discover --tag ...` (Gap 7 below).

---

### Gap 4 — `info`'s default `--lines 40` wastes screen real-estate on templated READMEs (LOW)

**What happened:** `info ema1234/qwen_mcqa_bnb_fp4 --lines 12` showed 12 lines of pure HuggingFace template (`# Model Card for Model ID`, `<!-- Provide a quick summary -->`, `## Model Details`, `### Model Description`, `<!-- Provide a longer summary -->`, …). Zero information density. The default 40 lines for templated cards is mostly noise.

**Suggested fix:** detect templated cards heuristically (e.g., high fraction of `<!-- -->` HTML comments in the first N lines) and surface a `README appears to be the HuggingFace default template (run --lines 0 for full)` warning above the dump. Cheap heuristic, big readability win.

---

### Gap 5 — `status` says `MISSING` for files deliberately filtered out by `--preset` (LOW)

**What happened:** for a fixture downloaded with `--preset safetensors`, `status` reports:

```text
  .gitattributes  MISSING
  README.md       MISSING
  config.json     complete
  model.safetensors  complete
```

The "MISSING" wording is alarming on first read — the files aren't broken, they were deliberately excluded by the preset. A user investigating a cached repo will reach for `hf-fm download-file <repo> README.md` to "fix" what's not actually broken.

**Suggested fix:** introduce a third status `excluded` (or `filtered`), or add a `--show incomplete-only` flag that defaults to hiding deliberately-skipped files. The current status set (`complete` / `MISSING` / `partial`) lacks the "intentionally not requested" state.

---

### Gap 6 — `inspect`'s count line packs three numbers into one triple (LOW)

**What happened:**

```text
6/112/898 tensors shown, 147.5K/45.4M/382.5M params (filter: "gate_proj", limit: 6)
```

The number triples are `shown / matching-filter / total`, but the reader has to recover that mapping from the trailing `(filter: ..., limit: ...)` qualifier. Doable, but cognitive overhead per glance.

**Suggested fix:** expand to labelled form:

```text
Showing 6 of 112 filter matches (898 tensors total in repo).
Param counts: 147.5K shown, 45.4M matching filter, 382.5M total.
```

Same information, no mental Sudoku.

---

### Gap 7 — `discover` can't filter by tag (MEDIUM)

**What happened:** my real question was "find me a different-architecture BnB-quantized model that's not in my cache". `discover --limit 60` returned families like `bert`, `clip`, `vit`, `whisper` — none of which have BnB-4bit variants, because they're not LLM architectures. The top-by-downloads-per-family ranking is a sensible default but composed poorly with my quantization-shaped question.

**Suggested fix:** add `--tag <TAG>` to `discover`, mirroring the proposed Gap 2 composition on `search`:

```bash
hf-fm discover --tag bitsandbytes --limit 100
```

The implementation surface is small (HF API supports tag filtering); the workflow value is large (closes the "find me a candidate matching X criteria" loop in one command).

---

### Gap 8 — no "search local cache" subcommand (LOW)

**What happened:** to find "all BnB models in my cache", I scanned `du` output manually. This is a *cache-side* version of the `discover --tag` gap (Gap 7).

**Suggested fix:** `hf-fm list-cached --tag bitsandbytes` (or similar). Same axis, but answering "what do I already have matching X criteria" without needing to grep the `du` output.

Together with `discover --tag X`, this would give a clean symmetry:

| | Local | Remote |
|---|---|---|
| **List all** | `list-families` | `discover` |
| **Filter by tag** | `list-cached --tag X` *(new)* | `discover --tag X` *(new — Gap 7)* |
| **Inspect one** | `cache path` / `status` | `info` / `inspect` |

---

### Gap 9 — `cache path` resolves `main` ref only (LOW, acknowledged)

The help text already flags this as a planned `--revision` flag. For our `anamnesis` fixture pipeline we occasionally lock to specific revisions; when that flag lands we'd consume it immediately. Not a blocker today.

---

## Things I almost missed (discoverability observations)

These didn't cost me anything in this session — I caught them on a second pass — but they're worth flagging for future users:

1. **`inspect` is the right tool for the "candidate fixture model" question, not `list-files`.** My first instinct was `list-files <remote>` (which I did use, and it worked) — but `inspect <remote> --filter --dtypes` answers a *richer* question (does this model use the tensor naming I expect?) with the same number of HTTP round-trips. The `inspect --tree` and `inspect --check-gpu` flags I didn't even try are clearly designed for this workflow. Surfacing `inspect` more prominently in the README's "investigating a model before downloading" section would help.

2. **`diff` was an afterthought.** I would have used it earlier in the workflow if it had been suggested by `inspect`'s "See also:" footer. Adding `diff` to that footer (mutual cross-link with `inspect`) would close the loop.

3. **`search --exact` and `info` both surface the same `Tags:` row.** This is *useful* redundancy (multiple paths to the same fact) — but the mental model isn't clear. `info` is the natural place to look for "tell me about this repo", and `search --exact` is the natural place to look for "is this repo what I think it is". A `See also: hf-fm info` cross-link on `search --exact` output would help users find the longer-form view.

---

## Net assessment

`hf-fm` is the right tool for the entire HF-cache lifecycle, and v0.10.2 covers it with consistent ergonomics. The work to improve isn't *additive features* — the subcommand surface is complete and well-named — it's **closing the metadata-enrichment loop** so users don't need to round-trip to `--exact` / `list-files` / `inspect` for every candidate. Three flags would do most of it:

| Flag | Subcommand | What it closes |
|---|---|---|
| `--show=tags,size` (library + pipeline already shown) | `search` | Gap 1 (highest ROI) |
| `--tag <TAG>` composing with positional query | `search` + `discover` | Gaps 2, 7 |
| Filter-aware `list-cached` (or `list-families --tag <TAG>`) | new / `list-families` | Gaps 3, 8 (symmetry with `discover`) |

Plus one heuristic (`info` template-card detection — Gap 4), one wording fix (`status excluded` — Gap 5), and one count-line clarification (`inspect` — Gap 6). Together these would compress the typical investigation workflow from ~9–11 commands to ~3 for the same end-to-end answer.

The end-to-end task — finding `ema1234/qwen_mcqa_bnb_fp4` as a viable cross-architecture FP4 fixture, validating its tensor naming matched our Llama fixtures, confirming its bitsandbytes pipeline tag, and confirming the `quant_state.bitsandbytes__{nf4,fp4}` naming divergence between two BnB orgs — was completable in `hf-fm` alone. That's a strong endorsement.

---

## Addendum — v0.10.3 verification (2026-05-19)

Closing the loop on this report. `hf-fm` v0.10.3 shipped two days after the v0.10.2 dogfooding session and was re-validated against the original 9-gap punch list plus the new `anamnesis` Phase 5 Step 1c double-quant fixture set (Qwen2.5 + Phi-3.5).

### Original 9-gap punch list: all closed

| Gap | v0.10.3 fix | Verified empirically |
|---|---|---|
| 1 — `search` lacked inline tags + size (HIGH) | `search --show tags,size` | `hf-fm search "bnb fp4" --tag bitsandbytes --show tags,size --limit 10` returns 10 candidates with sizes and tags in one command. `karinerafla/bnb_4bit_fp4_dq` and its 529 MiB size even surface the DQ phenomenon in the result table directly. The 9–11-command workflow collapses to one. |
| 2 — `search` docs missing `--tag` composition (HIGH) | `--help` examples landed; positional query + `--tag` compose | confirmed via the Gap 1 invocation above |
| 3 — `list-families` couldn't show quant (MEDIUM) | `list-families --show quant` reads `quantization_config.quant_method` | resolves `bitsandbytes` / `awq` / `gptq` / `compressed-tensors` across the whole cache without name-scanning |
| 4 — `info` wastes screen on templated READMEs (LOW) | template-card heuristic + `Note:` line | shipped |
| 5 — `status` says MISSING for filtered files (LOW) | new `FileStatus::Excluded` variant + `.hf-fm-snapshot.json` sidecar + `status --preset` override | shipped |
| 6 — `inspect` count-line packed three numbers (LOW) | labelled two-line form: `Showing N of M tensors …` + `Param counts: …` | confirmed on a BnB-NF4-DQ cached inspect |
| 7 — `discover` can't filter by tag (MEDIUM) | `discover --tag <TAG>` | shipped |
| 8 — no "search local cache" (LOW) | `list-families --tag <TAG>` | shipped |
| 9 — `cache path` ref locked to `main` (LOW, acknowledged) | `cache path --revision <REV>` | shipped |

Plus the three "Things I almost missed" cross-link suggestions all landed (`inspect --help` and `search --exact` now cross-link `diff` / `info`).

### One new bug surfaced during v0.10.3 verification

v0.10.3's headline Phase C feature — `Format: <scheme>` + `Size: <stored> stored -> <deq> (BF16)` lines on cached safetensors — shipped silently no-op for `Bnb4` / `BnbInt8` / `Gptq` / `Awq`. FP8 worked correctly.

Root cause: hf-fm's `anamnesis` dependency in `Cargo.toml` was declared as `features = ["gguf", "npz", "pth"]` and was missing `"bnb"`, `"gptq"`, `"awq"`. Without those flags, anamnesis's `classify_tensor` routes `.qweight`, `.scales`, `.quant_map`, `.absmax`, `.SCB` etc. to `TensorRole::Passthrough` — see `anamnesis::parse::safetensors` lines 214 (GPTQ/AWQ gate) and 234 (BnB gate). With every quantized tensor classified as passthrough, `detect_scheme` returns `Unquantized`, and the Phase C renderer skips its two new lines. The four schemes the changelog explicitly listed as supported (`Bnb4` / `BnbInt8` / `Gptq` / `Awq`) all sat behind the missing feature gates; only FP8 lit up because its detection is dtype-driven (line 271 of the same file), not feature-gated.

Surfaced empirically while validating Step 1c's pre-download DQ-detection workflow on `medmekk/Llama-3.2-1B-Instruct-bnb-nf4-double-quant`. The inspect command returned a normal tensor table but no Format: / Size: lines, and `--json` showed `quant_info: None` despite `#[serde(skip_serializing_if = "Option::is_none")]` being designed to *fire* on `Some` for quantized files. The same shape repeated on a GPTQ cache (`iproskurina/Llama-3.2-1B-gptqmodel-8bit`); FP8 (`RedHatAI/Llama-3.2-1B-Instruct-FP8`) printed both lines correctly, which narrowed the diagnosis to the feature-flag axis.

Fix is purely additive on hf-fm's side — the three flags are pure code-gates in `anamnesis` (`bnb = []` / `gptq = []` / `awq = []`, no extra transitive deps). After enabling, both lines fire on every quantized scheme the changelog listed:

```text
Format:    BitsAndBytes NF4/FP4 (4-bit, per-block absmax)
Size:      979.99 MiB stored -> 2.30 GiB (BF16)
```

And the DQ-vs-plain distinction now resolves in one inspect command:

```bash
hf-fm inspect <repo> model.safetensors --cached --filter nested_absmax --limit 1
# Showing 0 of 482 tensors matching "nested_absmax".  → plain
# Showing 1 of 112 tensors matching "nested_absmax".  → DQ
```

### What changed in this addendum's commit

1. `Cargo.toml` — `features = ["gguf", "npz", "pth", "bnb", "gptq", "awq"]`.
2. `CHANGELOG.md` — `Fixed` bullet under `[Unreleased]`.
3. `tests/cli.rs` — new helper `find_cached_bnb_safetensors_repo` (keys on `.weight.quant_map` / `.SCB` tensor names — stronger than the existing `__metadata__`-only helper, which silently matched unquantized files and let the original regression through) + two regression tests `inspect_cached_bnb_renders_format_and_size_lines` and `inspect_cached_bnb_json_carries_quant_info`. The existing `inspect_cached_quantized_renders_format_line` was kept as-is for its conditional-shape check; the new pair is the strict regression guard.

### What this means for the broader pattern

The hypomnesis-adoption note ("every external-crate adoption gets its own feedback doc so the upstream maintainer learns from real downstream wear-and-tear") composes here in an unusual direction: `anamnesis` is the upstream, `hf-fm` is the downstream, and the dogfooding session that started this report is what *forced* the v0.10.3 work — but the same session also surfaced an integration bug on hf-fm's side of the dep declaration. The lesson is feature-flag axis: when a downstream crate adopts an upstream's *runtime API* without enabling the matching *parser features*, every detection-driven code path silently fails closed. A future check could be a `cargo doc --all-features --no-deps` companion that asserts every public `QuantScheme` variant has at least one feature-flag combination that can produce it through the public API — but that's `anamnesis` territory, not a hf-fm gap.

The report is closed: 9 of 9 original gaps shipped, 1 new bug found-and-fixed, 2 regression tests added. The Step 1c BnB DQ candidate hunt is now a one-command workflow end-to-end.
