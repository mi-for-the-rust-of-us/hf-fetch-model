# CLI Reference

hf-fetch-model installs two binaries: `hf-fetch-model` (explicit) and `hf-fm` (short alias).

```sh
cargo install hf-fetch-model --features cli
```

## Table of contents

- [Subcommands](#subcommands)
- [Download examples](#download-examples)
- [Dry-run example](#dry-run-example)
- [List-files examples](#list-files-examples)
- [Search examples](#search-examples)
- [Quants examples](#quants-examples)
- [Info examples](#info-examples)
- [Inspect examples](#inspect-examples)
- [Peek examples](#peek-examples)
- [Diff examples](#diff-examples)
- [Disk usage examples](#disk-usage-examples)
- [Du flags](#du-flags)
- [Other commands](#other-commands)
- [Cache commands](#cache-commands)
- [Cache clean-partial flags](#cache-clean-partial-flags)
- [Cache dedupe flags](#cache-dedupe-flags)
- [Cache delete flags](#cache-delete-flags)
- [Cache gc flags](#cache-gc-flags)
- [Cache move flags](#cache-move-flags)
- [Cache verify flags](#cache-verify-flags)
- [Moving the disk itself](#moving-the-disk-itself)
- [Diff flags](#diff-flags)
- [Download flags](#download-flags)
- [List-files flags](#list-files-flags)
- [Search flags](#search-flags)
- [Quants flags](#quants-flags)
- [List-families flags](#list-families-flags)
- [Status flags](#status-flags)
- [Info flags](#info-flags)
- [Inspect flags](#inspect-flags)
- [Peek flags](#peek-flags)
- [General flags](#general-flags)

## Subcommands

| Command | Description |
|---------|-------------|
| *(default)* | Download a model: `hf-fm <REPO_ID>` |
| `diff <REPO_A> <REPO_B>` | Compare tensor layouts between two models |
| `discover` | Find new model families on the Hub not yet cached locally |
| `info <REPO_ID>` | Show model card metadata and README text |
| `download-file <REPO_ID> <FILENAME>` | Download a single file (or glob pattern) and print its cache path |
| `du [REPO_ID\|N]` | Show cache disk usage — per-repo breakdown (by name or `#` index), or cache-wide summary of models, datasets and Spaces, with the duplicated copies named |
| `cache clean-partial [REPO_ID\|N]` | Remove interrupted downloads' temp files (`.chunked.part`, and `hf-hub` / `huggingface_hub`'s `.incomplete`) |
| `cache dedupe [REPO_ID\|N]...` | Reclaim the duplicated copies: replace each snapshot file that equals its blob with a hard link to it (every cached model when no repo is given), `--dry-run` to preview |
| `cache delete <REPO_ID\|N>...` | Delete cached repos (each `models--org--name/` directory): several per call, `--dry-run` to preview, a repo moved behind a link loses the link only |
| `cache move <REPO_ID\|N> <DIR>` | Move a cached repo to another disk and leave a link to it in the cache (copy, verify by SHA-256, link, delete or keep the original); `--back` brings it back, `--relink` points the link at a copy already at `<DIR>`, `--dry-run` to preview |
| `cache path <REPO_ID\|N>` | Print the snapshot directory path for scripting |
| `cache verify <REPO_ID\|N>` | Re-verify SHA256 digests of cached files against HuggingFace LFS metadata |
| `inspect <REPO_ID> [FILENAME]` | Inspect `.safetensors` / `.npz` / `.gguf` / `.pth` headers (remote or cached) — tensor names, shapes, dtypes; auto-detects PEFT adapter config |
| `list-families` | List model families (`model_type`) in local cache |
| `list-files <REPO_ID>` | List files in a remote repo (filenames, sizes, SHA256) without downloading |
| `peek <REPO_ID> <FILENAME>` | Print a small file's content — `config.yaml`, `README.md`, `.gz` sidecars — without downloading. No tensor formats (use `inspect`); no anamnesis dispatch |
| `quants <REPO_ID>` | Aggregate a base model's quant sibling repos into one sorted table; `--fits <SIZE> [--reserve <SIZE>]` adds an offload-aware VRAM fit plan |
| `search <QUERY>` | Search the HuggingFace Hub for models (by downloads) |
| `status [REPO_ID\|N]` | Show download status — per-repo detail (by name or `du` index), or cache-wide summary (`--strict` exits non-zero on a link that does not resolve) |

`<ARG>` = required, `[ARG]` = optional.

## Download examples

```sh
# Download all files
hf-fm google/gemma-2-2b-it

# Download safetensors + config only
hf-fm google/gemma-2-2b-it --preset safetensors

# Custom filters
hf-fm google/gemma-2-2b-it --filter "*.safetensors" --filter "*.json"

# Download to a specific directory
hf-fm google/gemma-2-2b-it --output-dir ./models

# Download a single file
hf-fm download-file mntss/clt-gemma-2-2b-426k W_dec_0.safetensors

# Download sharded PyTorch files by glob pattern
hf-fm download-file org/model "pytorch_model-*.bin"

# Preview which files / how many bytes a glob would pull, without downloading
hf-fm download-file org/model "pytorch_model-*.bin" --dry-run

# Download to flat layout (files directly in target directory)
hf-fm google/gemma-2-2b-it --preset safetensors --flat --output-dir ./models

# Download a single file to flat layout
hf-fm download-file org/model config.json --flat --output-dir ./configs

# Download with diagnostics
hf-fm google/gemma-2-2b-it -v
```

After a successful download, a summary line shows total size, elapsed time, and throughput:

```
Downloaded to: ~/.cache/huggingface/hub/models--google--gemma-2-2b-it/snapshots/...
  4.89 GiB in 114.9s (43.5 MiB/s)
```

In non-TTY contexts (pipes, CI), periodic progress lines are emitted to stderr instead of progress bars:

```
[hf-fm] model-00002-of-00002.safetensors: 22.96 MiB/229.54 MiB (10%)
[hf-fm] model-00001-of-00002.safetensors: 475.71 MiB/4.65 GiB (10%)
```

A warning is emitted when `--filter` duplicates a pattern already included by `--preset`:

```
warning: --filter "*.json" is redundant with --preset safetensors
```

### What `--preset safetensors` leaves out

Many repos hold the same weights more than once. Since v0.14.4 the preset leaves out the copies it can recognise, and names them on stderr:

- **Another precision.** `model.fp16.safetensors` beside `model.safetensors`, in the same folder; also `fp32`, `bf16`, `8bit`, `non_ema` and the like, but not a word that could name a part of the model, such as `mtp`. `--variant fp16` takes that file and leaves the plain one.
- **What a `diffusers` pipeline does not use.** In a repo whose `model_index.json` names components, the files without a standard weight name (`model*`, `diffusion_pytorch_model*`), such as the single-file checkpoints at the root. `diffusers` does not download them either. A component folder that holds only other names is kept whole.
- **A second copy of the root weights.** A root `consolidated*.safetensors`, or the `original/` folder, when its total size is within 1% of the root weights'.

```sh
# 13.24 GiB; every .safetensors file would be 32.82 GiB
hf-fm stabilityai/stable-diffusion-xl-base-1.0 --preset safetensors --dry-run

# 6.62 GiB: the fp16 files
hf-fm stabilityai/stable-diffusion-xl-base-1.0 --preset safetensors --variant fp16 --dry-run

# Every .safetensors file, as before v0.14.4
hf-fm stabilityai/stable-diffusion-xl-base-1.0 --preset safetensors --filter "*.safetensors" --dry-run
```

A file that matches a `--filter` of your own is always downloaded, so `--filter "original/*"` brings back that folder alone; `--exclude` still wins over everything. A shard index is not consulted: many repos keep real parts of the model beside an index that does not name them, such as `mtp.safetensors`, and those are downloaded. When `model_index.json` cannot be read (a gated repo without a token), a note says so and the pipeline rule is skipped.

`--variant` behaves as it does in `diffusers`: a folder without the variant keeps its plain file, which a note says, and a repo with no such file at all is an error that lists the variants it has.

## Dry-run example

Preview what would be downloaded before committing:

```sh
hf-fm google/gemma-2-2b-it --preset safetensors --dry-run
```

Output shows per-file status (cached / to download), total and download sizes, and a recommended config based on the file size distribution.

## List-files examples

```sh
# List all files in a repo
hf-fm list-files google/gemma-2-2b-it

# List what `--preset safetensors` would download; what it leaves out is named on stderr
hf-fm list-files google/gemma-2-2b-it --preset safetensors

# Custom filter
hf-fm list-files google/gemma-2-2b-it --filter "*.safetensors"

# Hide SHA256 column
hf-fm list-files google/gemma-2-2b-it --no-checksum

# Show which files are already in local cache
hf-fm list-files google/gemma-2-2b-it --show-cached

# Emit JSON for scripting (size budgeting, checksum manifests)
hf-fm list-files google/gemma-2-2b-it --json | jq '.total_bytes'

# A repo holding N mutually-exclusive .gguf quant files shows a size range,
# not a misleading sum of files nobody would download together
hf-fm list-files bartowski/gemma-2-2b-it-GGUF --preset gguf
#   11 files, 1.30 GiB to 9.74 GiB (mutually exclusive quants)
```

## Search examples

See [Search](search.md) for the full feature set.

```sh
# Basic search
hf-fm search RWKV-7

# Multi-term filtering
hf-fm search mistral,3B,instruct

# Exact match with model card
hf-fm search mistralai/Ministral-3-3B-Instruct-2512 --exact

# Filter by library
hf-fm search llama --library peft

# Filter by pipeline task
hf-fm search mistral --pipeline text-generation

# Filter by tag (useful for GGUF models without a library_name)
hf-fm search llama --tag gguf

# Combine a free-text query with a tag filter (text-match AND tag-match)
hf-fm search fp4 --tag bitsandbytes

# Enrich result rows with inline tag list (free) and total repo size (one extra HTTP request per row)
hf-fm search fp4 --tag bitsandbytes --show tags,size

# Find a private repo (or size a gated one) with an auth token
# (without --token, hf-fm uses HF_TOKEN, else the token file `hf auth login` writes)
hf-fm search my-private-model --token hf_xxxxxxxxxxxxxxxxxxxx --show size
```

Common quantization synonyms are normalized automatically: `8bit`, `8-bit`, `int8`, and `INT8` all produce the same results. Same for `4bit`/`4-bit`/`int4` and `fp8`/`float8`.

## Quants examples

```sh
# Aggregate a base model's quant siblings into one sorted table
hf-fm quants poolside/Laguna-XS-2.1

# Offload-aware fit plan against a 16 GiB card with 2.5 GiB reserved for KV/runtime
hf-fm quants poolside/Laguna-XS-2.1 --fits 16GiB --reserve 2.5GiB

# For scripting
hf-fm quants poolside/Laguna-XS-2.1 --json
```

Discovery has two signals, combined: a naming match (any repo whose ID contains the base model's short name) decides the candidate pool, and — for `.gguf` candidates — the file's own `general.source.url` / `general.base_model.*.repo_url` metadata backlink raises confidence when present and checkable. There is no dedicated Hub endpoint for "sibling repos", so naming matches can include false positives (a full-precision mirror, an unrelated fine-tune sharing the base name) — the `BITS` column reading `?` and a low verified count in the stderr summary line are the signal to double-check a row before trusting it.

`--fits <SIZE>` never inspects a candidate that already fits under `SIZE` minus `--reserve` — those render `full GPU` with no header fetch. Only candidates over budget are inspected, and only `.gguf` files can receive an offload plan (`--n-cpu-moe N`) — computed against the internal `blk.*.*_exps.weight` `MoE` expert-tensor pattern, the same rollup `inspect --group-by` exposes directly. A non-`MoE` file, or one where offloading every expert still leaves it over budget, renders `does not fit (<reason>)` instead.

## Info examples

```sh
# Show metadata and first 40 lines of README
hf-fm info mistralai/Ministral-3-3B-Instruct-2512

# Show full README
hf-fm info mistralai/Ministral-3-3B-Instruct-2512 --lines 0

# JSON output
hf-fm info mistralai/Ministral-3-3B-Instruct-2512 --json

# Specific revision
hf-fm info mistralai/Ministral-3-3B-Instruct-2512 --revision v1.0
```

## Inspect examples

For a narrative walkthrough using a real 4-shard model, see the [Inspect tutorial](tutorials/inspect-before-downloading.md). `inspect` covers all four tensor formats remote or cached: `.safetensors` (remote since v0.11.1 via the same `HttpRangeReader` substrate as `.npz`, typically 3–4 total requests: a fixed 2-request access probe plus one or two header fetches, since the header is sequential at the start of the file), NumPy `.npz` (remote since v0.11.0 — a handful of HTTP Range requests fetch the `ZIP` directory and array headers, typically 100–200 KiB even on multi-hundred-MiB archives), `.gguf` (remote since v0.11.2: the front-loaded metadata and tensor-info table, mostly the tokenizer's vocabulary, fetch in under 20 range requests even for a 12 MiB header since v0.12.3's growing read-ahead, with at most the last window, under 1 MiB, running past it), and `.pth` (remote since v0.11.4 — only the `data.pkl` pickle stream inside the `ZIP` archive is fetched via the central directory, e.g. 9 range requests / 132.0 KiB fetched on a 364 MiB `PyTorch` checkpoint). The `Source:` line reports the exact request/byte cost for every format. An unsupported extension is rejected with a clear error.

A repo-level read of `.safetensors` (`inspect <repo>`, `diff`, and `quants`'s safetensors candidates) counts each weight once. It reads the files `transformers` or `diffusers` would load, and `inspect` and `diff` name the others on stderr, so stdout stays pure `JSON` under `--json`. Left out are:

- files the shard index does not name (v0.14.3): a root `model.safetensors.index.json` speaks for the whole repo, and since v0.14.4 a subfolder's index speaks for that folder. `openai/gpt-oss-20b` keeps a second copy of its weights in `original/`, so reading every file gave 25.63 GiB instead of 12.82 GiB;
- a precision variant beside its plain file, unless `--variant` asks for it (v0.14.4);
- in a `diffusers` pipeline, every file outside the components `model_index.json` names (v0.14.4). SDXL base 1.0 reads as 12.92 GiB, not 32.82;
- a second copy of the root weights with no index to say so, recognised by name and size (v0.14.4).

A rule that would leave nothing to read does not apply. Without `--variant` or another option, `inspect <repo>` on a sharded repo prints its shard index as it is, with no header read and no note. A report is narrower than a [download](#what---preset-safetensors-leaves-out): SDXL's `vae_1_0/` is downloaded, as `diffusers` does, but no pipeline loads it, so `inspect` leaves it out.

With `--json`, every output that is an object lists them in `left_out` (filename, size, and a `reason`: `not_in_index`, `variant`, `not_in_pipeline` or `second_copy`): `--dtypes`, `--tree`, `--group-by`, `--check-gpu`, and `diff`, which has one list per side (`left_out.a`, `left_out.b`). Plain `inspect <repo> --json` is an array of files, which has no room for them: there, read stderr.

Gated repos (Meta Llama, Google Gemma, …) need an accepted license plus a token for `inspect`'s Range requests; on a 401/403 the error names the gate and the license URL instead of the raw status (v0.10.5). Note that a gated repo's file *listing* is public — `--list` or `list-files` succeeding does not prove content access. See the [FAQ entry on tokens and gated models](FAQ.md#how-do-i-pass-a-huggingface-token-why-does-a-gated-model-fail).

```sh
# Inspect a single safetensors file (cache-first, falls back to HTTP Range requests)
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors

# Inspect from cache only (no network)
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --cached

# JSON output for programmatic consumption
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --json

# Inspect all safetensors in a repo (uses shard index fast path when available)
hf-fm inspect google/gemma-2-2b-it

# The fp16 weights of a pipeline instead of the full-precision ones (v0.14.4)
hf-fm inspect stabilityai/stable-diffusion-xl-base-1.0 --variant fp16 --dtypes

# Repo-level filter: list the matched tensor names nested under each shard/file
# (case-insensitive substring; add --limit N to cap a broad match)
hf-fm inspect google/gemma-2-2b-it --filter "layers.0."

# List the repo's tensor files (.safetensors / .gguf / .npz / .pth) — no headers read
hf-fm inspect google/gemma-2-2b-it --list

# Inspect file #2 from the --list numbering (1-based, alphabetical)
hf-fm inspect google/gemma-2-2b-it 2

# Pick the file interactively (numbered prompt on stderr; v0.10.5+)
hf-fm inspect google/gemma-2-2b-it --pick

# Narrow the picker by case-insensitive substring first; a unique match skips the prompt
hf-fm inspect little-lake-studios/demoncore-flux fluxV13 --pick --dtypes

# Suppress metadata line
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --no-metadata

# Per-dtype summary (tensor count, params, size per dtype)
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --dtypes

# Dtype summary for a subset of tensors
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --dtypes --filter "layers.0"

# Dtype summary as JSON (for scripting / cross-model aggregation)
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --dtypes --json

# Hierarchical tree view (numeric sibling groups auto-collapsed to [0..N])
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --tree

# Tree view of a subset of tensors
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --tree --filter "embed"

# Tree as JSON (tagged enum: leaf / branch / ranged)
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --tree --json

# Show only the first 10 tensors (useful when you just want to peek)
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --limit 10

# First 5 tensors matching a filter (JSON adds a `truncated` field so consumers detect the cap)
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --filter "layers.0" --limit 5 --json

# Inspect a PEFT adapter repo (auto-detects adapter_config.json)
hf-fm inspect some-user/llama-2-7b-lora-adapter

# Will it fit on my GPU? (device 0 by default; pass --check-gpu N to pick another)
hf-fm inspect meta-llama/Llama-3.2-1B --cached --check-gpu

# Multi-GPU box: check device 1 instead of 0
hf-fm inspect meta-llama/Llama-3.2-1B --cached --check-gpu 1

# JSON composition: gpu_check rides alongside the existing header schema
hf-fm inspect meta-llama/Llama-3.2-1B --cached --check-gpu --json

# Will it fit *with* a 32K context? Folds the KV cache into the verdict (weights + KV)
hf-fm inspect meta-llama/Llama-3.2-3B --cached --check-gpu --context 32768

# Inspect a .gguf file (remote or cached, anamnesis-powered)
hf-fm inspect bartowski/Mistral-7B-Instruct-v0.3-GGUF Mistral-7B-Instruct-v0.3-Q4_K_M.gguf

# MoE expert-byte rollup: what fraction of this GGUF is expert weights?
hf-fm inspect poolside/Laguna-XS-2.1-GGUF Q4_K_M.gguf --group-by 'blk.*.ffn_*_exps.weight'

# Group-by rollup as JSON (for scripting — e.g. hf-fm quants --fits's offload math)
hf-fm inspect poolside/Laguna-XS-2.1-GGUF Q4_K_M.gguf --group-by 'blk.*.ffn_*_exps.weight' --json

# Inspect a PyTorch .pth checkpoint (remote or cached, since v0.11.4 — reads
# only the data.pkl pickle stream, never the tensor-data files)
hf-fm inspect RWKV/RWKV7-Goose-World-PTH RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth --dtypes

# Cache the parsed header locally: a repeat call within the hour makes no
# request at all; after that, 2 requests check the file's etag
hf-fm inspect bartowski/gemma-2-2b-it-GGUF gemma-2-2b-it-Q4_K_M.gguf --cache-headers
```

## Peek examples

`peek` reuses the same `HttpRangeReader` substrate as `inspect`, but for everything `inspect` doesn't cover — `config.yaml`, `README.md`, license texts, `.gz`-compressed sidecars — with no anamnesis dispatch. `inspect` continues to reject tensor-format files with a pointer here for anything else. Remote-only by design; the cached equivalent is `cat $(hf-fm cache path <REPO_ID>)/<FILE>` (`Get-Content` on PowerShell).

```sh
# cat-like: stream the whole file (bounded by --max, default 10 MiB)
hf-fm peek julien-c/dummy-unknown README.md

# First N lines (default) or bytes (--bytes)
hf-fm peek julien-c/dummy-unknown config.json --head 3
hf-fm peek julien-c/dummy-unknown merges.txt --head 10 --bytes

# Last N lines (backward chunk scan) or bytes (single Range-from-end request)
hf-fm peek julien-c/dummy-unknown README.md --tail 1
hf-fm peek julien-c/dummy-unknown README.md --tail 3 --bytes

# .gz sidecar: --gunzip is on by default for a .gz-suffixed filename
hf-fm peek bluelightai/clt-qwen3-1.7b-base-20k features/index.json.gz --head 5 --bytes

# Explicit --gunzip (redundant here, but needed for a .gz-less filename that's
# actually gzip-compressed); composes with --head, not with --tail (gzip is
# sequential — decompress with --head instead and pipe through `tail`)
hf-fm peek bluelightai/clt-qwen3-1.7b-base-20k features/index.json.gz --gunzip --head 2

# Footgun guard: peeking a large file with no bound is rejected before any
# content byte is fetched, not truncated to raw (possibly binary) output
hf-fm peek some-org/some-model model.safetensors
# error: some-org/some-model model.safetensors is 15.40 GiB (exceeds --max 10.00 MiB); use `hf-fm inspect` for tensor files

# Raise the cap for a genuinely large text file
hf-fm peek some-org/some-model CHANGELOG.md --max 50MiB
```

## Diff examples

Gated repos get the same 401/403 diagnosis as `inspect` (v0.10.5): each side is fetched separately, so the error names exactly which repo needs its license accepted. Each side reads only the files a loader would (see [Inspect examples](#inspect-examples)), and a file left out is named on stderr with the repo it belongs to.

Tensors are matched by name. When two folders of a repo use the same names, as SDXL's two text encoders do, those folders put theirs in front on both sides: `text_encoder_2/text_model.final_layer_norm.weight` (v0.14.4; until then one of the two was dropped). `inspect --tree` does the same.

```sh
# Compare tensor layouts between two model variants (cache-first)
hf-fm diff RedHatAI/Llama-3.2-1B-Instruct-FP8 casperhansen/llama-3.2-1b-instruct-awq

# Cache-only (no network)
hf-fm diff RedHatAI/Llama-3.2-1B-Instruct-FP8 casperhansen/llama-3.2-1b-instruct-awq --cached

# Filter to specific layers
hf-fm diff RedHatAI/Llama-3.2-1B-Instruct-FP8 casperhansen/llama-3.2-1b-instruct-awq --filter "layers.0"

# Quick summary (counts only, no tensor listing)
hf-fm diff RedHatAI/Llama-3.2-1B-Instruct-FP8 casperhansen/llama-3.2-1b-instruct-awq --cached --summary

# Per-dtype histograms side-by-side, with Δ Size column (ideal for scaled-sibling pairs)
hf-fm diff openai/gpt-oss-20b openai/gpt-oss-120b --dtypes

# Numeric-segment pattern grouping — collapses layer-indexed tensors like
# model.layers.0.mlp.gate_proj.weight into model.layers.{N}.mlp.gate_proj.weight
hf-fm diff openai/gpt-oss-20b openai/gpt-oss-120b --collapse

# The plain weights of a repo against its fp16 variant (v0.14.4)
hf-fm diff stabilityai/stable-diffusion-xl-base-1.0 stabilityai/stable-diffusion-xl-base-1.0 --variant-b fp16 --dtypes

# Cap each section (only-A / only-B / differ) to the first 5 rows, like inspect --limit
hf-fm diff openai/gpt-oss-20b openai/gpt-oss-120b --cached --limit 5

# JSON output for programmatic consumption (includes byte_count on every tensor entry)
hf-fm diff RedHatAI/Llama-3.2-1B-Instruct-FP8 casperhansen/llama-3.2-1b-instruct-awq --cached --json
```

## Diff-config examples

Field-by-field comparison of `config.json`'s architecture fields — complements `diff`'s tensor-level view.

```sh
# Compare architecture fields between two model variants (differences only)
hf-fm diff-config openai/gpt-oss-20b openai/gpt-oss-120b

# Show every field, including ones that match on both sides
hf-fm diff-config openai/gpt-oss-20b openai/gpt-oss-120b --all

# Cache-only (no network)
hf-fm diff-config openai/gpt-oss-20b openai/gpt-oss-120b --cached

# JSON output — always carries every field (with a differs flag), regardless of --all
hf-fm diff-config openai/gpt-oss-20b openai/gpt-oss-120b --json
```

## Disk usage examples

```sh
# Show all cached repos sorted by size (numbered)
hf-fm du

# Drill into the 2nd largest repo by index
hf-fm du 2

# Show per-file breakdown for a specific repo
hf-fm du google/gemma-2-2b-it

# Show last-modified age column
hf-fm du --age

# Hierarchical tree of every cached repo + its files
hf-fm du --tree

# Tree view with last-modified column on each repo branch
hf-fm du --tree --age

# Put the repos with the most duplicated copies (Windows) first
hf-fm du --sort dup

# Hash every duplicated copy against its blob (slow: reads each copy once)
hf-fm du --verify-duplicates
hf-fm du microsoft/Phi-3.5-mini-instruct --verify-duplicates

# A root-level repo by its bare name, a dataset behind its Hub prefix
hf-fm du gpt2
hf-fm du datasets/wikitext

# Fail (after the listing) when a repo's link does not resolve: a disk unplugged
hf-fm du --strict
```

## Du flags

| Flag | Description | Default |
|------|-------------|---------|
| `--age` | Show a last-modified age column (e.g., `2 days ago`, `3 months ago`) | off |
| `--json` | Output disk usage as JSON. Flat: `{cache_dir,repos:[{repo_id,repo_type,size,shared_bytes?,duplicated_bytes,relocated_to?,target_missing?,file_count,has_partial,last_modified,quant_alternatives,size_min,size_max}],total_bytes,duplicated_bytes,total_files,repo_count,shared_store_bytes?,volume_bytes?,move_leftover_bytes?,stranded_moves?,verification?}` (`last_modified` is Unix epoch seconds, regardless of `--age`; `quant_alternatives`/`size_min`/`size_max`, with the same meaning as in `list-files --json`, are present per repo whether flat or `--tree`); `--tree` nests a `files` array per repo; `du <REPO_ID> --json` emits the per-file drill-down `{cache_dir,repo_id,repo_type,files[{filename,size}],total_bytes,listed_bytes,duplicated_bytes,orphan_blob_bytes,partial_bytes,bookkeeping_bytes,relocated_to?,target_missing?,shared_bytes?,file_count,has_partial,quant_alternatives,size_min,size_max,verification?}` with the same quant-range fields. A repo's `size` and `total_bytes`, and the flat view's top-level `total_bytes`, are **bytes on disk**: everything in the repo's directory (`blobs/`, `snapshots/`, `refs/`, hf-fm's sidecars), each physical file counted once, plus the payloads the repo links to in `huggingface_hub`'s shared blob store (see below), so the flat view's `size` equals `du <REPO_ID> --json`'s `total_bytes` for the same repo. Per-file `size`, and so `size_min`/`size_max`, is each file's own size, and `listed_bytes` (since v0.12.2) is the sum of `files[].size`. It is smaller than `total_bytes` where snapshot entries are copies of their blobs, as files `hf-hub` writes on Windows were until v0.12.6 (and are until `cache dedupe`, for a cache filled before it), and larger where symlinked entries share one blob, as across several cached revisions. Before v0.12.2, `total_bytes` was that sum ([#16](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/16)). | off |
| `--sort KEY` | Order the summary (and `--json`'s `repos`) by `size` (the default) or `dup`, the bytes stored twice as duplicated copies. The `#` column stays each repo's rank by size, which is what `du <N>` takes. Conflicts with a repo argument and with `--tree`. | `size` |
| `--verify-duplicates` | Hash every duplicated copy and compare it with its blob's name (the SHA-256 of an LFS file's content, or a git-stored file's object ID in a repo whose git hash is SHA-256). Reads each copy, so it takes minutes on tens of GiB, and reports each repo on stderr as it starts. Copies that differ are listed (in a Xet V2 repo they may be files hf-fm cannot check yet); git-stored files, whose blob is named by a 40-digit git hash in most repos, are counted as unverifiable; copies that cannot be read (locked, permissions) are counted as unreadable and the rest are still checked. In `--json`, a `verification` object: `{identical,identical_bytes,unreadable,unreadable_bytes,differs,differs_bytes,unverifiable,unverifiable_bytes,differing[],unreadable_repos[]}`. The exit status stays 0; `unreadable` and `differs` are what a script checks. Conflicts with `--tree`. | off |
| `--strict` | Exit non-zero when a repo's cache entry is a link that does not resolve (`TARGET MISSING`, below), after printing the usual output (text, `--tree` or `--json`). With a repo argument, only that repo is checked. New in v0.13.1. | off |
| `--tree` | Hierarchical tree view: repos as branches, files as leaves, using box-drawing connectors. Composes with `--age` and `--json`; conflicts with the positional repo argument (the per-repo view is already covered by `du <REPO_ID>`). | off |

Since v0.12.5 `du` lists every repo the cache holds: models, datasets and Spaces, so its total is the cache's. A dataset or Space is addressed behind its Hub prefix (`datasets/<org>/<name>`, `spaces/<org>/<name>`), which the `REPO` column prints, and a `#` index works for any of them; a bare name (`gpt2`) resolves when it names a cached model. `repo_type` in `--json` is `model`, `dataset` or `space`.

**Duplicated copies.** Where a snapshot file is stored again beside its blob (what `hf-hub` leaves on Windows, which never tries a symlink), `du` adds a `DUP` column beside `SIZE` and a footer, `154.16 GiB of 763.22 GiB are duplicated copies (21 repos)`. The column appears only when some repo has copies, so a cache of symlinks prints as it always did. A blob counts when a snapshot file of the same length that is neither a link nor the blob itself exists in the same repo, each blob pairing with one file; a blob that a symlink or hard link points at does not. `du <REPO_ID>` ends with the gap in figures, `duplicated copies 7.12 GiB · orphan blobs 0 B · partial downloads 0 B · bookkeeping 140 B`, which with the listed bytes add up to `total on disk` (where the listing is the larger, as for symlinked entries sharing one blob across revisions, it keeps the note that names the possibilities). [`cache dedupe`](#cache-dedupe-flags) reclaims the copies; the footer, `du <REPO_ID>` and `cache gc --dry-run` point to it where a model repo holds some. Since v0.12.6 a hard-linked pointer is recognised on Windows too (by volume serial number and file index), so it is counted once and is not a duplicate.

**Relocated repos.** A repo whose cache entry is a symlink or a Windows junction to a directory elsewhere (moved to another disk) is marked with `→` and its target, reported as `relocated_to` in `--json`, and named in `du <REPO_ID>`. Every figure still counts it; when the bytes sit on more than one volume the footer adds `By volume: C: 762.71 GiB · D: 525.44 MiB` (`volume_bytes` in `--json`). A volume with no drive letter, reached only through a link that names it, has a cell of its own labelled `\\?\Volume{GUID}` (since v0.14.0). `cache move` makes such a repo.

**Links that do not resolve.** Since v0.13.1, a relocated repo whose link leads nowhere (the disk it was moved to is unplugged or has another drive letter, or the target was deleted or renamed) is listed after every repo with bytes, with `—` for its size and files and `TARGET MISSING` after its target, instead of being left out: until then a disk swap made such repos vanish from `du` without a word. A footer line counts them, says that their bytes are not in the total, and names what to do: reconnect the disk under the same drive letter or mount point, point the link at a copy made elsewhere with `cache move <N> <DIR> --relink` (since v0.14.0), or remove the link with `cache delete <N>`, which leaves whatever is behind it alone. Since v0.14.0 a link that names its volume (`\\?\Volume{GUID}\…`, what `cache move` writes on Windows) is printed whole, and tells the two causes apart: the footer asks for the disk under any drive letter when the volume is not connected, and says the directory was deleted, renamed or moved when it is; `du <REPO_ID>` and the errors below say the same. A drive-letter link cannot tell them apart, since a disk now at that letter may not be the one it was moved to. `--json` sets `"target_missing": true` on such a repo (absent otherwise), and `--strict` turns the exit status non-zero. `du <REPO_ID>` says that the link does not resolve, `status` shows `TARGET MISSING` instead of `ok` (`"target_missing": true` in `status --json`), and `status <REPO_ID>`, `cache path` and `cache verify` fail with an error naming the link and its target, rather than calling the repo not cached. `cache gc` already skipped every relocated repo, so it never touches one; its preview lists such a repo as `TARGET MISSING` rather than `0 B`. Since the same release a relocated repo is listed whatever its size, so a link to an empty directory shows as a `0 B` row rather than being left out. See [Moving the disk itself](#moving-the-disk-itself).

**Set aside by `cache move`.** Since v0.13.0, bytes in the cache's `.hf-fm-move/` directory (an original kept by `cache move --keep-original`, or what an interrupted move left) are counted by no listing, so `du` and `du --tree` add a line, `Not counted above: 159.05 GiB in <cache>/.hf-fm-move (...)`, and `--json` reports `move_leftover_bytes`, outside `total_bytes`. Both are absent when the directory is empty. A repo that a move cut short left set aside there is not counted as removable: `du` prints a warning naming it and the command that puts it back (`cache move <repo> --back`), the line advises putting it back before deleting anything there, and `--json` lists it under `stranded_moves` (`repo_id`, `repo_type`, `aside`). Since v0.14.0 a relink cut short (`cache move --relink`) can leave its new link there, `<folder>.relink`: it holds none of the repo's bytes, the warning says so, and its entry carries `"new_link": true` (absent otherwise); rerunning the relink, or any `cache move` of the repo, renames it into place.

A repo with an in-progress or interrupted download carries a `●` at the end of its row in the `du` listing, explained by a `● = partial downloads` line under the total. Its size includes the download's temp files: hf-fm's `.chunked.part` temp blobs at the full length they are preallocated to (on Windows that is what they occupy, while filesystems that keep the unwritten part sparse, such as ext4, allocate less until the download finishes), and the `.incomplete` files of `hf-hub` / `huggingface_hub` at what they hold so far (marked since v0.12.2). Run `hf-fm status <REPO_ID>` for the per-file progress.

Since `huggingface_hub` 1.32, wherever symlinks are available (Linux, macOS), the Python tools keep each Xet file once for the whole cache, in a shared blob store at `<cache>/blobs/`, and a repo's own `blobs/<etag>` is a symlink into it. Since v0.12.2 `du` charges each repo the payloads it links there, so its row is the repo's real footprint, and counts the store once in the total; a note under the total gives the store's size. In `--json`, a repo's `shared_bytes` is the part of its `size` in the store and the top-level `shared_store_bytes` the store itself, both omitted when zero. `cache delete` frees a repo's size less its `shared_bytes`: the payloads stay, possibly linked by other repos, and `hf cache prune` reclaims what no repo links to. `cache gc` budgets the same way.

## Other commands

```sh
# Check download status (per-repo or entire cache)
hf-fm status RWKV/RWKV7-Goose-World3-1.5B-HF
hf-fm status

# Fail (after the listing) when a cached repo's link does not resolve
hf-fm status --strict

# Re-evaluate "MISSING" through a preset: `.gitattributes`, `README.md` and the files
# `--preset safetensors` leaves out read `excluded` instead of `MISSING`.
hf-fm status RWKV/RWKV7-Goose-World3-1.5B-HF --preset safetensors

# Scriptable JSON (jq-pipeable): disk budget and per-repo completeness
hf-fm du --json | jq '.total_bytes'
hf-fm du --tree --json                     # nested: files[] per repo
hf-fm status --json | jq '.repos[] | select(.has_partial)'
hf-fm status RWKV/RWKV7-Goose-World3-1.5B-HF --json

# List model families in local cache
hf-fm list-families

# Discover new families from HuggingFace Hub
hf-fm discover

# Discover families restricted to a specific tag (e.g. bitsandbytes, gguf)
hf-fm discover --tag bitsandbytes
```

## Cache commands

```sh
# Remove all partial downloads (interactive prompt)
hf-fm cache clean-partial

# Remove partials for a specific repo (by name or index)
hf-fm cache clean-partial meta-llama/Llama-3.2-1B
hf-fm cache clean-partial 29

# Preview what would be removed
hf-fm cache clean-partial --dry-run

# Skip confirmation prompt
hf-fm cache clean-partial --yes
```

## Cache clean-partial flags

Removes hf-fm's `.chunked.part` temp blobs with their `.state` sidecars, and since v0.12.2 the `.incomplete` files that `hf-hub` and `huggingface_hub` download into. An `.incomplete` file whose download lock (`.locks/<repo>/<etag>.lock`) is still held belongs to a running download: it is listed as skipped and left alone. hf-fm's own chunked downloads take no such lock, so make sure no `hf-fm` download is running before cleaning.

| Flag | Description | Default |
|------|-------------|---------|
| `--dry-run` | Preview what would be removed without deleting | off |
| `--yes` | Skip confirmation prompt | off |

```sh
# Reclaim the duplicated copies of every cached model (preview, then prompt)
hf-fm cache dedupe

# Preview only: what each repo could reclaim, nothing read or changed
hf-fm cache dedupe --dry-run

# Some repos, by name or index; also hash each copy against its blob's name
hf-fm cache dedupe microsoft/Phi-3.5-mini-instruct 2 --verify
```

## Cache dedupe flags

Replaces each snapshot file that holds the same bytes as one of its repo's blobs with a hard link to that blob (new in v0.12.6, [#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21)): the model keeps every file, and the second copy that `hf-hub` left on Windows (`du`'s `DUP`) goes. With no argument it covers every cached model; models only, as `cache gc`. Arguments resolve as `cache delete`'s do, except that a dataset or Space is refused, and every index prints the repo it resolved to, `--yes` or not.

The preview pairs each snapshot file that holds bytes of its own with the blobs of its length and reads nothing, so it says `up to`. The run then compares each file with those blobs byte for byte, stopping at the first difference, and links it to the one it equals; the link is made under a temporary name and renamed over the file, so the file is never missing. It reports what it reclaimed (what the volume gains, to within one cluster per file), the bytes it read and how fast, and every file it left alone with the reason: its blob is a symlink into `huggingface_hub`'s shared store (a hard link to it would dangle), no blob of its length holds the same bytes, the file is in use by another process or read-only (on Windows, a file opened without delete-sharing, as Python and most programs outside Rust open one, counts as in use), or the volume cannot hard-link (FAT32, exFAT). A repo with a partial download, or a download lock another process holds, is skipped whole, and checked again before each file; the skip line says to run `cache clean-partial` for a partial download, or to wait for a running one. A file left alone does not fail the command. A temporary link an interrupted run left beside a pointer (`<name>.hf-fm-link.<pid>.tmp`, a second name of its blob) is named in the preview and removed by the run.

The reclaimed figure can be larger than `DUP`, which counts a blob once, where two cached revisions both copy it: both copies go. A copy that is itself hard-linked under several names is reclaimed once, when its last name goes. The preview can be larger than both where a repo holds more files of one length than blobs of that length: the files without a blob of their own are compared and left alone, by this run and every later one (which then says `Nothing reclaimed`). On the maintainer's cache, 154.16 GiB in 228 files across 21 repos were reclaimed out of a preview of 155.00 GiB, comparing 309.23 GiB in 1 min 34 s.

Hard-linked names share their bytes: editing one of them in place changes the other, as editing a file behind a symlink always did on Unix. No download tool writes through one: `hf-hub` and `huggingface_hub` remove a pointer before they rewrite it, and hf-fm renames a new blob into place. All three read a hard-linked pointer as cached.

A copy of the cache made outside hf-fm (robocopy, Explorer, `cp` without `-a`, `rsync` without `-H`) turns each hard link back into two files, so a deduplicated repo is inflated again on the copy; run `cache dedupe` there. See [Moving the disk itself](#moving-the-disk-itself).

| Flag | Description | Default |
|------|-------------|---------|
| `--dry-run` | Print what could be reclaimed, without reading any file, linking or prompting | off |
| `--yes` | Skip confirmation prompt | off |
| `--verify` | Also hash each copy while comparing it, and check the digest against the SHA-256 its blob is named by (LFS files, and git-stored ones in a repo whose git hash is SHA-256). A pair whose bytes are equal but do not hash to that name (both corrupt alike, or from a Xet V2 repo, which hf-fm cannot check yet) is left alone and reported; a git-stored file whose blob is named by a 40-digit git hash is linked and counted as linked without a hash check. Byte equality alone already refuses a copy that differs from its blob | off |

```sh
# Delete a cached model (interactive prompt)
hf-fm cache delete EleutherAI/pythia-1.4b

# Delete by numeric index from du output
hf-fm cache delete 3

# Skip confirmation prompt
hf-fm cache delete 3 --yes

# Several at once: every argument is resolved first, so one bad one removes nothing
hf-fm cache delete EleutherAI/pythia-1.4b 7 datasets/wikitext --dry-run

# A repo moved behind a link: remove the link only (default), or the bytes too
hf-fm cache delete gpt2
hf-fm cache delete gpt2 --with-target
```

## Cache delete flags

Takes one or more repos, by ID or by `du` index; a dataset or Space is `datasets/<org>/<name>` or `spaces/<org>/<name>`. The arguments are resolved and checked first, then de-duplicated (an index and an ID can name one repo), then deleted: one uncached or unknown argument removes nothing. A numeric index is the `#` of the last `du` and shifts after each deletion, so every index prints the repo it resolved to, `--yes` or not. A deletion that fails does not stop the others; the command fails at the end if any did.

| Flag | Description | Default |
|------|-------------|---------|
| `--yes` | Skip confirmation prompt | off |
| `--dry-run` | Print what would be deleted and what it frees, without deleting or prompting | off |
| `--with-target` | For a repo moved to another disk behind a link, delete the bytes at the link's target too. By default only the link is removed and the bytes stay, which the output says and reports as freeing nothing here. The target must be a directory named like the repo's cache folder (`models--org--name`) that holds a `blobs/` or `snapshots/` directory, it is checked for every argument before any is deleted (`--dry-run` included), and `--yes` does not skip the prompt | off |

Two limits of `--with-target`. **It is not atomic.** It deletes the bytes at the target and then the link, so a failure in between (a file held open by another process, a permission error, a full unplug) can leave the link pointing at a partly emptied directory. Run the same command again: if the directory still holds `blobs/` or `snapshots/` it finishes the job; if not, or if the target is gone, it is refused with a message saying so. Then `cache delete <repo>` without the flag removes the link, and whatever is left at the target is removed by hand. **Only the last link of a chain is followed.** A link that points at another link resolves to the real directory at the end, and that directory is what `--with-target` deletes; only the outermost link is removed, and a middle one is left dangling. Keep a relocated repo's link pointing straight at its directory, as `mklink /J` or `ln -s` to the real path does.

```sh
# Evict every repo last touched more than 30 days ago
hf-fm cache gc --older-than 30

# Trim the cache to fit under a budget (oldest-first)
hf-fm cache gc --max-size 20GiB

# Combined: age first, then trim further if still over budget
hf-fm cache gc --older-than 30 --max-size 20GiB

# Protect specific repos from eviction (repeatable)
hf-fm cache gc --max-size 20GiB --except google/gemma-2-2b-it

# Preview without deleting; show every kept repo for transparency
hf-fm cache gc --older-than 30 --dry-run --list-kept

# Skip the confirmation prompt
hf-fm cache gc --older-than 30 --yes
```

## Cache gc flags

`gc` selects among models only. Its preview ends with the cache's duplicated bytes, the figure `du`'s footer prints (a budget-driven eviction deletes whole models to recover space that deduplication would recover without losing any; `gc` does not deduplicate), and says how many dataset and Space repos it leaves out. A relocated repo (moved behind a link) is skipped with a note, since evicting one frees nothing on the cache's own disk; its bytes still count in the size a `--max-size` budget is measured against, so a budget can be unreachable for a reason `gc` cannot fix (it warns, as it does when protected repos exceed the cap).

| Flag | Description | Default |
|------|-------------|---------|
| `--older-than DAYS` | Evict repos with mtime older than this many days | unset |
| `--max-size SIZE` | Hard cap on total cache size (`B`, `KiB`, `MiB`, `GiB`, `TiB`) | unset |
| `--except REPO_ID` | Repository to protect from eviction (repeatable) | none |
| `--dry-run` | Preview the eviction plan without deleting anything | off |
| `--yes` | Skip the confirmation prompt | off |
| `--list-kept` | List every kept repo in the preview (default: hidden for terseness) | off |

At least one of `--older-than` or `--max-size` is required. When both are set, age eviction runs first; if the cache is still over budget, oldest non-protected repos are evicted next, oldest first. A repo's age is the newest modification time among its snapshot files, or, for a repo with none (an interrupted first download, or only `inspect --cache-headers` entries), among its other files. Repos with active partial downloads (mtime within the last hour) are skipped to avoid racing with `hf-fm download`; run `cache clean-partial` first to clear stale partials.

Decimal-prefixed size suffixes (`KB`, `MB`, `GB`, `TB`) are rejected — `hf-fm` reports sizes in binary units everywhere else and silent reinterpretation would mislead. Use `KiB`, `MiB`, `GiB`, `TiB`.

```sh
# Preview: where from and to, what is copied, the destination's free space
hf-fm cache move mntss/clt-gemma-2-2b-2.5M D:\hf-cache --dry-run

# Move it (prompts once), by name or du index
hf-fm cache move mntss/clt-gemma-2-2b-2.5M D:\hf-cache
hf-fm cache move 4 D:\hf-cache --yes

# Keep the original under <cache>/.hf-fm-move/ until you have checked the copy
hf-fm cache move mntss/clt-gemma-2-2b-2.5M D:\hf-cache --keep-original

# Move a repo already moved to another disk, or bring it back into the cache
hf-fm cache move mntss/clt-gemma-2-2b-2.5M E:\models
hf-fm cache move mntss/clt-gemma-2-2b-2.5M --back

# Its bytes were copied to E:\hf-cache by other means (robocopy, a new disk):
# check that copy offline and point the link at it, copying nothing
hf-fm cache move mntss/clt-gemma-2-2b-2.5M E:\hf-cache --relink --dry-run
hf-fm cache move mntss/clt-gemma-2-2b-2.5M E:\hf-cache --relink
```

## Cache move flags

Moves one cached repo to another disk and leaves a link to it in the cache (new in v0.13.0), which is how one cache can span several disks: `hf-hub`, `huggingface_hub` and every hf-fm command follow the link. The repo lands in `<DIR>/<folder>` (`D:\hf-cache\models--org--name`), and `<DIR>` is created if missing. Arguments resolve as `cache delete`'s do: a dataset or Space is `datasets/<org>/<name>` or `spaces/<org>/<name>`, and an index prints the repo it resolved to, `--yes` or not.

The preview gives the source and the destination, the bytes and files, the hard links and symlinks kept as they are, what an interrupted run already copied, the destination's free space, and what becomes of the original. The copy is made in `<DIR>/.hf-fm-move/<folder>.partial`. Each file is hashed with SHA-256 as it is copied, flushed to disk, read back and hashed again, and gets its final name, modification time and permissions only when the two digests agree. Hard links inside the repo (what `cache dedupe` makes) stay hard links. When everything is copied, the source is checked again for changes, and the cache entry is swapped for a link: a junction on Windows, which needs no administrator rights or Developer Mode, a symlink elsewhere. The tree is read back through the link, and only then is the original deleted. The result states the source volume's free space before and after.

**The link names the volume (Windows, since v0.14.0).** A junction holds a path, and until v0.14.0 that path began with the drive letter (`D:\hf-cache\models--org--name`): a disk that came back under another letter left the link dangling, and an old disk that took the letter back captured it silently, every check then passing on the wrong bytes. The junction now holds `\\?\Volume{GUID}\hf-cache\models--org--name`, the volume's own name, so it follows the disk under any drive letter (or none) and never leads to another disk; `hf-hub`, `huggingface_hub` and Windows itself follow it. The GUID comes from `%SystemRoot%\System32\mountvol.exe`, which needs no elevation; a volume mounted in a folder is found through that folder. The preview and the result say how the link is written:

```
  The link names the volume, \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\, so it follows the disk under any drive letter.
```

Where `mountvol` names no volume, the link holds the drive letter as before, and that line gives the reason instead. Links made before v0.14.0 keep their drive letter until relinked (below). On Linux and macOS a symlink holds the path, as before, and no such line is printed.

What it refuses, before copying anything: a repo with a download in progress or interrupted (a partial download, or a download lock another process holds); a repo holding a link that points outside it, as `huggingface_hub`'s cache-wide blob store makes them, since such a link would dangle once the repo is elsewhere; a destination inside the cache or inside the repo; a `<DIR>/<folder>` that already exists, which is never merged into; a destination without the free space the copy needs; and, on Windows, a destination on a network share (a UNC path, or a drive letter mapped to one), which a junction cannot lead to. Then, before the first byte is copied, a test link is made from the cache to the staging directory and a file is read through it, so a destination the link cannot reach fails at once rather than after the copy. A destination on the source's own volume is allowed, with a note that the move frees nothing there. A FAT32 volume cannot hold a file over 4 GiB, so a copy of a larger one fails partway and keeps what it copied; exFAT has no such limit, and the checks allow for the coarser timestamps of FAT32 and exFAT (not yet tried on such a volume). On Windows, a repo with a file open inside it (a model a program has loaded) cannot be swapped; the error says it is in use, and a rerun resumes.

**Interrupted moves resume.** Nothing in the cache changes until the copy is complete and verified, so stopping a move (Ctrl+C, a crash, a full disk) leaves the repo where it was. A staged file with the source's length and modification time is trusted by the next run, which copies only the rest. The swap itself is two renames and a link. If it is cut short after the cache entry was set aside (`<cache>/.hf-fm-move/<folder>.swap`) and before the link took its place, the repo is out of the cache until the next `cache move` of it puts the entry back; `du` warns about it meanwhile, naming the command, and never counts it among what may be deleted. `cache move <repo> --back` then puts the entry back and does nothing more; rerunning the move puts it back and resumes. A link to a drive that is not connected is never restored over: the command stops and says so. If the swap was complete and only the original's deletion was cut short, the next run finishes it, once it has seen that the new entry holds every file the original holds.

A blob whose content does not hash to the SHA-256 it is named by is moved as it is and reported on stderr: the cache's own copy was already corrupt, or the repo is a Xet V2 one, which hf-fm cannot check yet. `cache verify` checks the repo's LFS files against the Hub, not its small git-stored ones. A repo whose git hash is SHA-256 names its small git-stored files by a 64-digit object ID, which is checked as well (since v0.14.5; until then an intact file was reported as corrupt). A blob an earlier, interrupted run already copied is not hashed again, so it is not reported.

| Flag | Description | Default |
|------|-------------|---------|
| `--back` | Bring a repo moved earlier back into the cache, replacing its link; takes no `<DIR>` | off |
| `--keep-original` | Keep the original instead of deleting it. A repo moved out of the cache keeps it at `<cache>/.hf-fm-move/<folder>`, where `du` reports it apart; a repo moved again, or back, keeps the copy it moved from where it was | off |
| `--relink` | Point the repo's link at a copy already at `<DIR>/<folder>`, copying nothing (below). Conflicts with `--back` and `--keep-original`. New in v0.14.0. | off |
| `--yes` | Skip confirmation prompt | off |
| `--dry-run` | Print what would be copied and changed, without copying, changing or prompting (with `--relink`, without hashing either) | off |

A repo already behind a link moves again to a new `<DIR>`, and its old copy is deleted (or kept): before deleting it, `cache move` checks it as `cache delete --with-target` does, a directory named like the repo's cache folder holding `blobs/` or `snapshots/`. Moving a repo to the directory it is already in is refused as nothing to do. When the disk that holds moved repos is itself replaced, see [Moving the disk itself](#moving-the-disk-itself).

**`--relink`: a copy already in place (new in v0.14.0).** When a moved repo's bytes were copied to `<DIR>/<folder>` by other means (robocopy, Explorer, `cp`, a restored backup), `--relink` points its link there instead of copying them again. It works on a link that still resolves and on one that no longer does, which a plain `cache move` cannot read from; a repo that is not behind a link is refused, since a relink only points a link elsewhere. Before anything changes, the copy is checked offline: every blob named by a SHA-256 (or by a SHA-256 git object ID, since v0.14.5) is hashed and must match its name, and every snapshot file of such a blob's length must match one of the names of that length. In most repos, git-stored files (`config.json`, `README.md`) carry no SHA-256 name; they are counted as not checked. `hf-fm cache verify <repo>` checks the LFS files against the Hub. When the old link still resolves, the copy must also hold what it leads to, path for path and length for length: a copy that differs is refused, since the old target may be a stale disk back on its old drive letter (the error says so, and names the first difference). A snapshot link that the outside copy turned into a file of the same length still matches; the result counts such files and points to `cache dedupe`. The copy must be a directory named like the repo's cache folder, holding `blobs/` or `snapshots/`, outside the cache, not on a network share, with no link inside it that leads outside it or nowhere, and with no download into the repo in progress.

The new link is made beside the entry, at `<cache>/.hf-fm-move/<folder>.relink`, read through, and only then put in the entry's place, so a relink cut short leaves either the old link or a new one to rename into place, which the next relink or move of the repo does (`du` warns meanwhile). Nothing is copied, so no free space is needed, and **nothing is deleted**: the old target, when it still resolves, is left where it is, and the result says where. Relinking a repo onto the copy its link already leads to rewrites a link that holds the drive letter so that it names the volume, which is how a link made before v0.14.0 is brought up to date; one already in that form is "nothing to relink". See [Moving the disk itself](#moving-the-disk-itself) for a full run.

```sh
# Print snapshot path for shell substitution
hf-fm cache path google/gemma-2-2b-it

# By numeric index from du output
hf-fm cache path 2

# Use in shell scripts
cd $(hf-fm cache path google/gemma-2-2b-it)

# Pin to a specific branch / tag / commit SHA
hf-fm cache path google/gemma-2-2b-it --revision v1.0
```

```sh
# Re-verify SHA256 digests of cached files (requires network)
hf-fm cache verify google/gemma-2-2b-it

# By numeric index from du output
hf-fm cache verify 2

# Verify a specific revision
hf-fm cache verify google/gemma-2-2b-it --revision v1.0
```

## Cache verify flags

| Flag | Description | Default |
|------|-------------|---------|
| `--revision` | Git revision (branch, tag, SHA) | main |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes) | — |

`cache verify` fetches the expected SHA256 digests from the HuggingFace API and recomputes each cached file's digest locally. Per-file outcomes:

- `SHA256 OK` — the cached file matches the expected digest.
- `SHA256 MISMATCH` — the cached file's digest differs (corruption); both expected and actual hashes are printed for forensics.
- `no LFS hash` — the file is cached but has no LFS metadata, and holds at most 10 MiB: a small git-stored file such as `config.json`, or a small file of a Xet V2 repo, which hf-fm cannot tell from one. Verification is skipped.
- `NOT CHECKED (no SHA-256 from the Hub)` — the file is cached and larger than the 10 MiB a git-stored file can be, but the Hub lists no SHA-256 for it, as in a Xet V2 repo (new in v0.14.5; `no LFS hash` until then). hf-fm cannot check such a file yet. The summary counts these files and their bytes, and a warning on stderr repeats it.
- `not cached` — the file is listed remotely but not present in the local snapshot: it was never downloaded, which is not a fault (`MISSING` until v0.13.1). This holds for a small git-stored file too; until v0.14.0 one that was never downloaded read `no LFS hash`.

Exit code is non-zero only when at least one file mismatched; `skipped`, `not cached` and `not checked` alone are non-failures (a partial cache is a legitimate state, and an unchecked file is not known to be wrong: its content was not read). A script that needs every file over 10 MiB checked can look for `NOT CHECKED` in the output. This makes the command safe to compose into CI / cron-style integrity checks.

## Moving the disk itself

`cache move` moves a repo between disks. Replacing the disk that holds moved repos (copying it to a new one with robocopy, Explorer, `cp` or `rsync`, or restoring a backup) happens outside hf-fm, and two things do not follow the bytes:

- **Hard links.** An outside copy turns each hard link into two files (except `cp -a`, `rsync -H` and other tools that preserve hard links), so a repo `cache dedupe` had deduplicated takes its duplicated bytes back on the new disk. Run `hf-fm cache dedupe` afterwards; `du`'s `DUP` column shows what it can reclaim.
- **The links in the cache.** Each link leads to the old disk, not to the new one. On Windows, a link made by v0.14.0 or later names the old disk's volume, so it dangles once that disk is gone, and follows it if it comes back, under any letter: it never leads to the new disk by accident. A Windows link made before v0.14.0 stores a path, drive letter included (`D:\hf-cache\models--gpt2`): until it is relinked, an old disk that takes its letter back, say in a USB case, captures it, every check then passing on the wrong bytes. So relink before you reconnect the old disk, or give the new disk the old one's letter (or mount it where the old one was) and keep the old disk disconnected. On Linux and macOS a symlink always holds a path, relinked or not: whatever is mounted there is what it reads, so mount the old disk elsewhere.

The links are then pointed at the new disk with `cache move <repo> <DIR> --relink`, one repo at a time, which checks each copy before it changes anything (see [Cache move flags](#cache-move-flags)). With robocopy, a copy of `D:\hf-cache` on a new disk `E:` (keep the default, which copies what a link leads to; `/SL` would copy a link as a link):

```
robocopy D:\hf-cache E:\hf-cache /E
```

Then, for each moved repo, a dry run and the relink. Captured from a `--release` build of v0.14.0 on a test cache (`HF_HOME=D:\hf-fm-e2e-cache`), its repo moved to `D:\hf-fm-e2e-old`, copied with robocopy to `D:\hf-fm-e2e-new`, and the old folder renamed away; one volume stands in for the two disks:

```
$ hf-fm du
    #  SIZE  REPO                                             FILES
    1     —  julien-c/dummy-unknown                               —  → \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\hf-fm-e2e-old\models--julien-c--dummy-unknown  TARGET MISSING
  ─────────────────────────────────────────────────────────────────
  0 B  total (1 repo, 0 files)
  → = relocated: the repo's directory is a link to where its bytes are
  TARGET MISSING = 1 repo is behind a link that does not resolve, so its bytes are not counted above. Its volume is connected, so the directory was deleted, renamed or moved on it; `hf-fm cache move <N> <DIR> --relink` points the link at a copy made elsewhere, and `hf-fm cache delete <N>` removes only the link.

$ hf-fm cache move julien-c/dummy-unknown D:\hf-fm-e2e-new --relink --dry-run
  Relink julien-c/dummy-unknown  (553.2 KiB, 18 files, already in place)
    from  \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\hf-fm-e2e-old\models--julien-c--dummy-unknown  (does not resolve)
    to    D:\hf-fm-e2e-new\models--julien-c--dummy-unknown
  The link names the volume, \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\, so it follows the disk under any drive letter.
  Checked first, offline: 6 files (548.6 KiB) hashed against their SHA-256 names; 10 files no SHA-256 name can check.
  Then D:\hf-fm-e2e-cache\hub\models--julien-c--dummy-unknown is pointed at the copy. Nothing is copied or deleted, so no free space is needed.
  Dry run: nothing was hashed or changed.
```

The same command without `--dry-run` asks once, hashes, and reports (the per-file progress lines are left out):

```
  Checked; swapping the link.
  Checked 6 files (548.6 KiB) in 0.0 s against their SHA-256 names.
  Not checked: 10 files no SHA-256 name covers, such as git-stored files; `hf-fm cache verify julien-c/dummy-unknown` checks the repo against the Hub.
  Note: 3 snapshot files hold a separate copy of their blob; `hf-fm cache dedupe julien-c/dummy-unknown` reclaims the space.
  Relinked: D:\hf-fm-e2e-cache\hub\models--julien-c--dummy-unknown now links to D:\hf-fm-e2e-new\models--julien-c--dummy-unknown.
  The link names the volume, \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\, so it follows the disk under any drive letter.
```

Had the old folder still been readable with different contents, the relink would have been refused: `error: the copy at D:\hf-fm-e2e-new\models--julien-c--dummy-unknown differs from D:\hf-fm-e2e-old\models--julien-c--dummy-unknown, where the link of julien-c/dummy-unknown leads now (1 difference, first: snapshots\extra.txt; if D:\hf-fm-e2e-old\models--julien-c--dummy-unknown is a stale copy, as when an old disk takes its drive letter back, disconnect or rename it and run again)`.

Then check: `hf-fm du` lists no `TARGET MISSING` (or `hf-fm du --strict` and `hf-fm status --strict` exit 0), and `hf-fm cache verify <repo>` hashes each moved repo's files against the Hub (`cache verify` reads through the link, so it reads the new disk). Keep a drive letter, any letter, on the new disk if Python reads the cache: `huggingface_hub`'s `scan_cache_dir` and `try_to_load_from_cache` follow a link that names the volume (checked with 1.19.0), as Windows does, but on a volume with no letter at all `scan_cache_dir` drops the repo with a "broken symlink" warning, though `try_to_load_from_cache` still resolves it. `hf-fm cache delete <repo>` removes only a dangling link, for a repo you no longer want. The tutorial [Replace the disk your moved models live on](tutorials/replace-the-disk-your-moved-models-live-on.md) follows these steps through a real swap.

## Diff flags

| Flag | Description | Default |
|------|-------------|---------|
| `--cached` | Cache-only mode: fail if files are not cached locally | off |
| `--collapse` | Group only-A / only-B / dtype-shape-differences by numeric-segment pattern (`model.layers.{N}.mlp.gate_proj.weight`) into a `Pattern / Tensors / Bytes` table instead of the per-tensor body (conflicts with `--summary` and `--dtypes`); the built-in counterpart to the `jq` recipe in the [FAQ](FAQ.md#how-do-i-compare-two-huggingface-models-structurally). `--json` adds a purely additive `collapsed: { only_a, only_b, differ }` field — the flat `only_a`/`only_b`/`differ` arrays stay populated exactly as without `--collapse`. Under `--collapse`, `--limit` caps grouped rows per section instead of raw tensors. | off |
| `--dtypes` | Show side-by-side per-dtype histograms instead of the per-tensor body (conflicts with `--summary` and `--collapse`) | off |
| `--filter` | Show only tensors whose name contains this substring (case-insensitive) | — |
| `--json` | Output the full diff as JSON (per-tensor entries include `byte_count`; `--dtypes` adds a `dtype_histograms` field; `--collapse` adds a `collapsed` field; `--limit` adds a `truncated` object) | off |
| `--limit` | Show only the first N tensors **per section** (only-A / only-B / differ), applied after `--filter`; the summary keeps true counts and `--json` adds a per-section `truncated {shown, total}` object | — |
| `--revision-a` | Git revision for model A | main |
| `--revision-b` | Git revision for model B | main |
| `--summary` | Show only the summary line (counts per category; conflicts with `--dtypes` and `--collapse`) | off |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes) | — |

## Diff-config flags

| Flag | Description | Default |
|------|-------------|---------|
| `--all` | Also show fields that match on both sides; the default is differences only. Text-mode only — `--json` always carries every field regardless of `--all` | off |
| `--cached` | Cache-only mode: fail if `config.json` is not cached locally | off |
| `--json` | Output the full diff as JSON — every `ModelConfig` field, each with a `differs` flag, regardless of `--all` | off |
| `--revision-a` | Git revision for model A | main |
| `--revision-b` | Git revision for model B | main |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes) | — |

## Download flags

These flags apply to the default download command (`hf-fm <REPO_ID>`). `download-file` shares the performance and timeout flags (`--chunk-threshold-mib`, `--concurrency`, `--connections-per-file`, `--timeout-per-file-secs`, `--timeout-total-secs`), `--flat`, and `--dry-run`, but not `--filter` or `--preset`. `download-file` also accepts glob patterns (e.g., `"pytorch_model-*.bin"`) as the filename argument; with `--dry-run` it previews the matched file(s) and byte totals (a non-matching explicit filename errors; a non-matching glob prints a notice and exits 0) without downloading.

| Flag | Description | Default |
|------|-------------|---------|
| `-v`, `--verbose` | Enable download diagnostics (plan, per-file decisions, throughput) | off |
| `--dry-run` | Preview what would be downloaded (no actual download) | off |
| `--chunk-threshold-mib` | Min file size (MiB) for multi-connection download | auto-tuned |
| `--concurrency` | Parallel file downloads | auto-tuned |
| `--connections-per-file` | Parallel HTTP connections per large file | auto-tuned |
| `--exclude` | Exclude glob pattern (repeatable) | none |
| `--filter` | Include glob pattern (repeatable) | all files |
| `--flat` | Copy files to flat layout: `{output-dir}/{filename}` | off |
| `--output-dir` | Custom output directory (or flat copy target with `--flat`) | HF cache |
| `--preset` | Filter preset: `safetensors`, `gguf`, `npz`, `pth`, `config-only`. `safetensors` also [leaves out repeated weights](#what---preset-safetensors-leaves-out) (v0.14.4) | — |
| `--revision` | Git revision (branch, tag, SHA) | main |
| `--timeout-per-file-secs` | Per-file transfer timeout, in seconds. The ceiling on any single file. Raise it for large files on slow links — at ~10 MiB/s the 300 s default caps progress at roughly 3 GiB, so try `1800` for files in the 5–15 GiB range. | 300 |
| `--timeout-total-secs` | Overall wall-clock budget for the whole invocation, in seconds (including retries and, since v0.10.5, in-flight files — not just a between-files check). Independent of `--timeout-per-file-secs`; the effective cap on any file is whichever of the two elapses first. Applies to `download-file`'s single file too. | no limit |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes) | — |
| `--variant NAME` | Download this precision variant, such as `fp16`, where the repo has it. Requires `--preset safetensors`. Recorded in `.hf-fm-snapshot.json`, so `status` knows. New in v0.14.4 | — |

## List-files flags

| Flag | Description | Default |
|------|-------------|---------|
| `--exclude` | Exclude glob pattern (repeatable) | none |
| `--filter` | Include glob pattern (repeatable) | all files |
| `--json` | Output the file list as JSON: `{repo_id, files[{filename, size, sha256}], total_bytes, file_count, quant_alternatives, size_min, size_max}` — full (untruncated) SHA256 regardless of `--no-checksum`; adds per-file `cached` and a `cached_count` with `--show-cached`, and `left_out` (filename, size, reason) with `--preset safetensors`, not counted in the totals. `total_bytes` stays a well-defined sum always; when the listed `.gguf` files are mutually-exclusive quant alternatives rather than shards of one file, `quant_alternatives` is `true` and `size_min`/`size_max` give the honest range (both `null`/absent otherwise) | off |
| `--no-checksum` | Suppress the SHA256 column (human table only; `--json` always carries the full digest) | off |
| `--preset` | Filter preset: `safetensors`, `gguf`, `npz`, `pth`, `config-only`. `safetensors` also [leaves out repeated weights](#what---preset-safetensors-leaves-out) (v0.14.4) | — |
| `--revision` | Git revision (branch, tag, SHA) | main |
| `--show-cached` | Show cache status: complete (✓), partial, or missing (✗) | off |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes) | — |

## Search flags

| Flag | Description | Default |
|------|-------------|---------|
| `--exact` | Match a full repository ID exactly and show its metadata card | off |
| `--library` | Filter by library framework (e.g., `transformers`, `peft`, `vllm`) | — |
| `--limit` | Maximum number of results | 20 |
| `--pipeline` | Filter by pipeline task (e.g., `text-generation`, `text-classification`) | — |
| `--tag` | Filter by model tag (e.g., `gguf`, `conversational`, `imatrix`) | — |
| `--show` | Comma-separated columns to add: `tags` (free; from the existing API payload), `size` (one extra HTTP request per result, bounded to 8 concurrent) — a repo whose `.gguf` files are mutually-exclusive quant alternatives renders a `min to max` range instead of a misleading sum. | — |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes). A gated repo is typically still visible without one (gating restricts content downloads, not search visibility or file-size metadata) — mainly matters for finding a private repo the token has access to, and for sizing it under `--show size`. | — |

## Quants flags

| Flag | Description | Default |
|------|-------------|---------|
| `--cache-headers` | Cache the GGUF headers `--fits` inspects in each candidate repo's `.hf-fm-header-cache/` sidecar, as `inspect --cache-headers` does, so a repeat run skips their range requests and reports `N of M read from the header cache` on stderr. An entry under an hour old costs no request; an older one costs 2, to confirm the file's etag. Discovery's search and listings still run. Requires `--fits`. | off |
| `--fits SIZE` | VRAM budget to fit within (e.g. `16GiB`). Adds `RESIDENT`/`PLAN` columns. Candidates already under `SIZE` minus `--reserve` are never inspected. | — |
| `--json` | Output the full table as JSON: `{repo_id, artifacts[{artifact, size_bytes, repo, bits, verification, verification_note, fit}]}` | off |
| `--reserve SIZE` | Bytes reserved out of `--fits` for KV cache / runtime overhead. Requires `--fits`. | none |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes) | — |

## List-families flags

| Flag | Description | Default |
|------|-------------|---------|
| `--show` | Comma-separated columns to add. Currently only `quant` — reads `quantization_config.quant_method` from each repo's cached `config.json`, falling back to `gguf` when any cached file ends in `.gguf`. | — |
| `--tag` | Filter cached repos by a HuggingFace tag (case-insensitive). Tags are fetched at query time via the HF model_info API, bounded to 8 concurrent requests. Per-repo fetch failures silently drop the row from the filter result. Empty families are pruned from the output. | — |

## Status flags

`status` takes a repo ID or, since v0.12.5, a `du` index (`hf-fm status 60`); the resolved ID goes to stderr, so `--json` stays clean.

| Flag | Description | Default |
|------|-------------|---------|
| `--json` | Output the status report as JSON. All-repos: `{cache_dir,repos:[{repo_id,file_count,size,has_partial,target_missing?}],model_count}`. Per-repo: `{repo_id,revision,commit_hash,cache_path,files:[{filename,state,local_size?,expected_size?}],summary:{total,complete,partial,missing,excluded}}`, where `state` is `complete` / `partial` / `missing` / `excluded`. | off |
| `--preset` | Re-evaluate which remote files are deliberate skips. Files the preset (`safetensors`, `gguf`, `npz`, `pth`, `config-only`) would not download are reported as `excluded` instead of `MISSING`, including those [`safetensors` leaves out](#what---preset-safetensors-leaves-out). Overrides the value persisted in `.hf-fm-snapshot.json` by `download --preset`. The `--variant`, `--filter` and `--exclude` recorded there count too when the preset is the recorded one (v0.14.4). | sidecar value (or none) |
| `--revision` | Git revision (branch, tag, SHA) | main |
| `--strict` | Exit non-zero when a listed repo's cache entry is a link that does not resolve (`TARGET MISSING`), after printing the usual output, text or `--json`; the same check as `du --strict`, for the listing of every cached model. With a repo argument it changes nothing: `status <REPO_ID>` already exits non-zero, before asking the Hub, when that repo's link does not resolve. New in v0.14.0. | off |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes) | — |

## Info flags

| Flag | Description | Default |
|------|-------------|---------|
| `--json` | Output metadata and README as JSON | off |
| `--lines` | Maximum lines of README to display (0 = all) | 40 |
| `--revision` | Git revision (branch, tag, SHA) | main |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes) | — |

## Inspect flags

| Flag | Description | Default |
|------|-------------|---------|
| `--cache-headers` | Persist the parsed remote header to a `.hf-fm-header-cache/` sidecar keyed on `(repo, revision, filename, etag)`, so a repeat inspect of the same file skips the header's range requests. An entry under an hour old is used with no request at all (`Source: cached header (age: ..., not rechecked)`), so it works through a rate limit or offline; an older one is used once a 2-request probe confirms the file's etag (`..., 2 requests to check it is current`), then trusted for another hour. A file replaced upstream within the hour is read from its old header until the hour ends. Saving an entry removes the one it supersedes (an older etag of the same file and revision). `du` counts the sidecar with the rest of the repo's directory. Off by default — a plain remote inspect never touches local disk without this flag. A changed etag is a cache miss, not a stale hit. Applies to the single-file inspect path only (a specific `FILENAME`, or an index resolved from `--list`); the whole-repo aggregation path does not cache per-shard yet. Conflicts with `--cached` (which never does a remote fetch to cache in the first place). | off |
| `--cached` | Cache-only mode: fail if the file is not cached locally | off |
| `--check-gpu [N]` | Append a one-line GPU-fit verdict comparing model weight bytes against free VRAM on device `N` (default `0`). Reads device info via [`hypomnesis`](https://crates.io/crates/hypomnesis) (NVML on Linux/Windows, DXGI on Windows, Metal on macOS; falls back to `nvidia-smi`). Where no backend can read the device, prints `GPU N: unavailable — <reason>` and skips the verdict (exit code stays `0` — the command is informational, not a gate). Uses the **unfiltered** model totals (so `--filter` / `--limit` affect only the printed table). On success, also prints a `Spilling:` line reporting whether this platform *can* detect `WDDM` VRAM spilling at all (`hypomnesis::is_spill_measurable`) — a capability check, not a live observation; `hf-fm` does not sample over time. Composes with `--json`: a `gpu_check` object is added to the per-file schema, the `--tree --json` schema, and the `--dtypes --json` schema (gaining a `spill_measurable` boolean alongside `device`/`fits`); the repo-level plain `--json` schema becomes `{"files": [...], "left_out": [...], "gpu_check": {...}}` when `--check-gpu` is passed (the array schema is preserved when it is absent). At the whole-repo level, forces shard aggregation so the verdict reflects the total weight bytes across every shard. Conflicts with `--list` (no headers are read in `--list` mode). | off |
| `--context N` | KV-cache context length for the `--check-gpu` verdict (**requires `--check-gpu`**). Reads the model's `config.json`, computes the KV cache at sequence length `N`, and measures fit against `weights + KV` instead of weights alone — adding `KV cache @ ctx=N` and `Total` lines. Parameter-driven and architecture-aware: GQA, sliding-window (Gemma / Mistral, with mixed local/global blended), and hybrid Mamba/attention (Granite-4, Nemotron-H, Bamba, Qwen3-Next — a separate `Recurrent state` line for the Mamba2 state). MLA (DeepSeek, Kimi K2, GLM-5 and others) is sized by its compressed cache since v0.14.6, and the line gives the values cached per token and layer; an MLA model type hf-fm has not checked is **skipped** with the reason. An absent / dimension-less `config.json` prints `KV cache: unavailable` and falls back to weights-only (exit code stays `0`). KV element size is the activation dtype (`torch_dtype` or `dtype`, bf16/fp16 = 2 B). Composes with `--json` (the `gpu_check` object gains a `kv_cache` sub-object and `model.total_bytes`). | — |
| `--dtypes` | Show a per-dtype summary (tensor count, params, size) instead of individual tensors. Composes with `--json` to emit `{ dtypes: [...], total_tensors, total_params }`. | off |
| `--filter` | Show only tensors whose name contains this substring (case-insensitive) | — |
| `--group-by PATTERN` | Roll tensors up into a MATCHED (name matches the `globset` glob `PATTERN`) / OTHER byte split instead of per-dtype or per-tensor output — e.g. `--group-by 'blk.*.ffn_*_exps.weight'` isolates GGUF MoE expert weights. Adds a `per-MoE-layer expert cost` line when exactly one numeric tensor-name segment varies among matched tensors (the layer index); omitted when zero or more than one position varies (ambiguous). Composes with `--filter` and `--limit` the same way `--dtypes` does — both narrow the tensor list before the rollup is computed. Composes with `--json` to emit `{ pattern, matched: {...}, other: {...}, total_tensors, total_params, total_bytes, layer_count, per_layer_bytes }`. Conflicts with `--dtypes` and `--tree`. | — |
| `--json` | Output the full header as JSON instead of a human-readable table | off |
| `--limit` | Show only the first N tensors (applied after `--filter`). JSON output gains a `truncated` field when the cap is reached. | — |
| `--list` | List the repo's supported tensor files (`.safetensors` / `.gguf` / `.npz` / `.pth`) as a numbered table (filename + size) and exit — no headers read. The `#` column doubles as the `FILENAME` argument on a follow-up run (`hf-fm inspect <repo> 3`); indices are alphabetical and stable while the repo does not change remotely (pin `--revision <sha>` on both sides to lock the view). Conflicts with `FILENAME`, the rendering flags, and `--pick`. | off |
| `--no-metadata` | Suppress the `Metadata:` line in human-readable output | off |
| `--pick` | Pick the file to inspect interactively from a numbered list (v0.10.5+). With no `FILENAME`, offers every supported tensor file; with a `FILENAME`, treats it as a **case-insensitive substring** filter — a unique match auto-resolves (with a `Resolving to <name>` note on stderr), several matches prompt `Pick [1..N]:` on stderr. Under `--pick` the positional is never a numeric index. Requires an interactive terminal (stdin + stderr); the prompt goes to stderr, so `--json` stdout can be redirected. Empty input cancels with a non-zero exit. Composes with every rendering flag; conflicts with `--list`. | off |
| `--tree` | Show a hierarchical tree view grouped by dotted namespace prefix; numeric sibling groups with identical sub-structure collapse to `[0..N]`, tolerating up to 3 structurally-different siblings at each edge of the range (raised from 1 in v0.12.0, motivated by DeepSeek-V3's `first_k_dense_replace=3`; the original v0.11.4 tolerance of 1 covered e.g. a first block that fuses an extra input-embedding `LayerNorm`), each outlier rendered standalone next to the collapsed majority. Composes with `--filter` and `--json`. Conflicts with `--dtypes`, `--group-by`, and `--limit`. | off |
| `--revision` | Git revision (branch, tag, SHA) | main |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes). Required for gated repos, together with an accepted license — each gated family (Llama 3.1 vs 3.2, …) is licensed separately. | — |
| `--variant NAME` | Read this precision variant of the weights, such as `fp16`, in the whole-repo view. A folder without it keeps its plain file and is named on stderr; a repo with no such file is an error that lists the variants it has. Conflicts with `FILENAME`, `--list` and `--pick`. New in v0.14.4 | — |

## Peek flags

| Flag | Description | Default |
|------|-------------|---------|
| `--bytes` | Count `--head`/`--tail` in bytes instead of lines. Requires `--head` or `--tail`. | off (lines) |
| `--gunzip` | Transparently gzip-decode the stream via `flate2::read::GzDecoder`. Default on when the filename ends in `.gz` (case-insensitive); pass explicitly to decode a differently-named gzip stream. Composes with `--head`; conflicts with `--tail` (gzip is sequential — decompress with `--head` and pipe through `tail` instead) and with `--no-gunzip`. | auto (`.gz` suffix) |
| `--head N` | Print only the first `N` lines (or bytes, with `--bytes`). A bound satisfied before `--max` is reached exits cleanly; hitting `--max` first prints what was read and notes the truncation on stderr. Conflicts with `--tail`. | — |
| `--max SIZE` | Safety cap on content read (post-decompression when gunzip is active). A bare `peek` (no `--head`/`--tail`) whose known size exceeds the cap is **rejected before any content byte is fetched** — pointing at `hf-fm inspect` for a recognized tensor extension, at raising `--max` otherwise — rather than dumping partial, possibly binary, output to the terminal. Same binary-unit parser as `cache gc --max-size` (`KiB`/`MiB`/`GiB`/`TiB`). | `10MiB` |
| `--no-gunzip` | Disable gzip auto-detection for a `.gz`-suffixed filename (read the raw compressed bytes). Conflicts with `--gunzip`. | off |
| `--revision` | Git revision (branch, tag, SHA) | main |
| `--tail N` | Print only the last `N` lines (backward chunk scan, doubling the window each round, bounded by `--max`) or bytes (`--bytes`; a single Range-from-end request). A short file's fewer-than-`N` lines print in full with no truncation note. Conflicts with `--head` and `--gunzip`. | — |
| `--token` | Auth token (default: `HF_TOKEN`, else the token file `hf auth login` writes). Required for gated repos, same as `inspect`. | — |

No `--cached` flag — the cached equivalent is `cat $(hf-fm cache path <REPO_ID>)/<FILE>` (`Get-Content` on PowerShell), which doesn't need duplicating. No `--json`: `peek` prints raw file content, not structured data.

## General flags

| Flag | Description |
|------|-------------|
| `-h`, `--help` | Print help |
| `-V`, `--version` | Print version |

Subcommands accept their own flags. Run `hf-fm <command> --help` for details.
