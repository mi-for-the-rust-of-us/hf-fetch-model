# hf-fm Dogfooding Report: Filtered repo-level `inspect` hides matched tensor names (and silently drops `--json`)

**Date:** June 13, 2026 | **hf-fm version:** 0.10.5 | **Target:** v0.10.6

---

## Context

While inspecting a model's first block — `hf-fm inspect <repo> --filter "blocks.0."`,
**without** `--json` / `--dtypes` / `--tree` — the repo-level (no-`FILE`) form
printed only the per-file match *count*, not the matching tensors' names or
shapes. Seeing the names required switching to `--json` (which worked because the
originating repo was not shard-indexed — see *Two paths* below). Two distinct
issues fell out of validating that:

1. the human-readable filtered repo-level view discards names it already holds, and
2. `--json` is **silently ignored** on that same code path for sharded repos.

---

## Symptom 1 — names are hidden behind a count

```
$ hf-fm inspect google/gemma-2-2b-it --cached --filter "layers.0."
  Repo:   google/gemma-2-2b-it
  Source: shard index (model.safetensors.index.json)

  File                              Tensors
  model-00001-of-00002.safetensors       11
  ──────────────────────────────────────────
  1 shard, 11/288 tensors (filter: "layers.0.")
  Hint: use `hf-fm inspect google/gemma-2-2b-it <filename>` for per-tensor detail
```

The filter matched 11 tensors, but the only way to learn *which* 11 (in
human-readable mode) is to re-run against a specific shard file:

```
$ hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --cached --filter "layers.0."
  Tensor                                           Dtype    Shape              Size     Params
  model.layers.0.input_layernorm.weight            BF16     [2304]          4.5 KiB       2.3K
  model.layers.0.mlp.down_proj.weight              BF16     [2304, 9216]  40.50 MiB      21.2M
  …
```

## Symptom 2 — `--json` produces non-JSON on sharded repos

```
$ hf-fm inspect google/gemma-2-2b-it --cached --filter "layers.0." --json
  Repo:   google/gemma-2-2b-it
  Source: shard index (model.safetensors.index.json)

  File                              Tensors          ← human text, NOT json
  model-00001-of-00002.safetensors       11
  …
```

A consumer piping `--json` from a shard-indexed repo (without an aggregation
flag) gets the human rollup, not JSON. Non-sharded repos are unaffected.

---

## Root cause

Both symptoms originate in the **shard-index fast path** of
[`run_inspect_repo`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/bin/main.rs). When the user passes no aggregation
flag — `needs_aggregation = dtypes || tree || limit.is_some() || check_gpu.is_some()`
([src/bin/main.rs:5908](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/bin/main.rs#L5908)) is `false` — and a
`model.safetensors.index.json` exists, the function calls
[`print_shard_index_summary`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/bin/main.rs) and **returns before the
`json` branch is ever consulted**, on both the cached path
([src/bin/main.rs:5917-5923](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/bin/main.rs#L5917-L5923)) and the network path
([src/bin/main.rs:5970-5983](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/bin/main.rs#L5970-L5983)):

```rust
if !needs_aggregation {
    if let Some(index) = inspect::fetch_shard_index_cached(repo_id, revision)? {
        print_shard_index_summary(repo_id, &index, filter); // ignores `json`
        print_adapter_config_if_present(repo_id, revision, None, true, json);
        return Ok(());                                       // <-- before `if json`
    }
}
// …
if json {
    print_multi_file_json(&results, filter)?;               // <-- never reached for sharded repos
    return Ok(());
}
```

`print_shard_index_summary` takes no `json` parameter — it only ever prints the
human table — which is **Symptom 2**.

### The names are already in hand (the cheap-fix insight)

`print_shard_index_summary` ([src/bin/main.rs:6484](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/bin/main.rs#L6484))
iterates `index.weight_map`, a `HashMap<tensor_name, shard_name>`
([src/inspect.rs:253](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/inspect.rs#L253)) populated straight from
`model.safetensors.index.json` — i.e. **every tensor name is right there, with no
header reads**. The loop already binds `tensor_name` and applies the filter to it,
then throws the name away to increment a per-shard counter
([src/bin/main.rs:6493-6502](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/bin/main.rs#L6493-L6502)):

```rust
for (tensor_name, shard_name) in &index.weight_map {
    if let Some(pattern) = filter {
        if !tensor_name.contains(pattern) {  // name matched here…
            continue;
        }
    }
    *by_shard.entry(shard_name.clone()).or_default() += 1;  // …then discarded for a count
    filtered_total += 1;
}
```

So **Symptom 1** is not a "we'd have to read headers" limitation: the matched
*names* are free (the index maps them). Only shapes / dtypes / sizes need header
reads — which is the legitimate reason the per-file `Hint:` exists and should stay.

### Two paths hide names; only one drops `--json`

Symptom 1 is not unique to the shard-index path. A multi-file repo **without** a
`model.safetensors.index.json` skips the fast path and renders via
[`print_multi_file_summary`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/bin/main.rs#L6695), which likewise prints a
per-**file** rollup (`File` / `Tensors` / `Params`), filtering tensors only to
compute each file's match *count*
([src/bin/main.rs:6724-6732](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/bin/main.rs#L6724-L6732)) — never their
names. So **both** repo shapes hide names in human mode.

The two paths diverge on `--json`, and that divergence reconciles this report's
*Context* with Symptom 2: the non-indexed path *does* reach
`if json { print_multi_file_json(…) }` and emits proper per-tensor JSON, so on a
non-shard-indexed repo `--json` surfaces the names — which is exactly what the
originating session saw. Only the **shard-indexed** path returns early and drops
`--json`. **Symptom 1 spans both paths; Symptom 2 is shard-index-only.**

---

## Recommended fix

Two changes, both small, both v0.10.6-sized:

1. **List matched names in the human path (Symptom 1).** When `filter.is_some()`,
   print the matched tensor names (grouped by file, or flat and sorted) instead
   of — or in addition to — the per-file count. This touches **both** rollup
   renderers: `print_shard_index_summary` (names from `weight_map`, no header
   reads) and `print_multi_file_summary` (names already in the parsed
   `info.tensors` it walks). Names only; keep the `Hint:` pointing at the
   per-file form for shapes/dtypes.

2. **Honor `--json` on the shard-index path (Symptom 2).** `--json` must always
   emit JSON. Options, cheapest first: (a) thread `json` into
   `print_shard_index_summary` and emit a JSON shard-summary
   (`{ files: [...], weight_map_matches: [...] }`) built from the index; or
   (b) when `json` is set, skip the fast path and fall through to the
   header-reading `print_multi_file_json` so the output carries full per-tensor
   detail (costs the header reads, but `--json` callers generally want the data).
   Option (a) preserves the no-header-read cheapness and is the closer match to
   the current fast-path intent.

**While here (tertiary, optional):** the filter at
[src/bin/main.rs:6495](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.5/src/bin/main.rs#L6495) is a **case-sensitive**
`tensor_name.contains(pattern)`, unlike the case-insensitive substring contract
`inspect --pick` adopted in v0.10.5. Not part of this report's two findings, but
worth aligning if the names-listing fix touches this function anyway.

---

## Impact

- **Symptom 1** is UX/discoverability: the repo-level filtered view is honest
  (it shows accurate counts and hints at the per-file form) but makes the user
  take a second step to see names the tool already has. Low severity, high
  annoyance for the common "what's in block N?" question.
- **Symptom 2** is a correctness/contract bug: `--json` silently yielding
  non-JSON breaks any script that pipes a sharded repo's filtered inspect into
  `jq`. Higher severity because it fails *silently* — the consumer gets text
  where it expects JSON, with no error. Scope is narrow (sharded repo +
  `--filter`/no-FILE + no aggregation flag), which is why it survived to now.

No data-integrity implication — `inspect` is read-only.

---

## Repro

```
# Symptom 1 — names hidden behind a count (any cached sharded repo):
hf-fm inspect google/gemma-2-2b-it --cached --filter "layers.0."
#   → per-shard count only; no tensor names

# Symptom 2 — --json ignored on the shard-index fast path:
hf-fm inspect google/gemma-2-2b-it --cached --filter "layers.0." --json
#   → prints the human rollup, not JSON

# Workarounds that already exist:
hf-fm inspect google/gemma-2-2b-it model-00001-of-00002.safetensors --cached --filter "layers.0."   # per-file: full rows
hf-fm inspect google/gemma-2-2b-it --cached --filter "layers.0." --dtypes                            # forces aggregation (histogram)
hf-fm inspect google/gemma-2-2b-it --cached --filter "layers.0." --tree                              # forces aggregation (structure)
```
