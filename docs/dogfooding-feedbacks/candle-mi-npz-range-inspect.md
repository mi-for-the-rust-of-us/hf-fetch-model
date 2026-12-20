# candle-mi Adoption Report: NPZ range inspect (hf-fm v0.12.1)

**Date:** 2026-09-21
**hf-fm version:** 0.12.1
**anamnesis version:** 0.7.7
**candle-mi version:** 0.1.24 at writing; the work shipped in candle-mi v0.2.0, tagged the same day
**Context:** candle-mi's `CrossLayerTranscoder::open()` needed `(d_model, n_features_per_layer)` out of a GemmaScope `params.npz`. It was downloading the whole 288 MiB archive to read two integers. This report is the record of replacing that with hf-fm's remote inspect, written for the upstream maintainer.

**Validated 2026-09-25** against hf-fm 0.12.1 at [`c9b9179`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/commit/c9b9179), by the maintainer, on the receiving side. Every line citation, signature, quoted doc string and arithmetic claim was re-checked against the source, and the headline measurement was re-run. All five findings hold. Four corrections and two strengthenings were folded back into the text below and are marked **Correction** / **Strengthened on validation** inline, so this file stays the single record rather than needing a companion erratum.

## Summary

**It worked, and the win is large: 3512x fewer bytes and 17x faster, measured on the same file minutes apart.** The byte figure was reproduced independently on validation. One call did the whole job. No workarounds in the numeric path, no `spawn_blocking` dance in candle-mi's code, no retry logic.

The findings are not about the capability, which is complete and correct. They are about **getting to it**. Three separate attempts by three separate sessions failed to find `inspect::inspect_npz`, and two of them wrote a plausible wrong API into candle-mi's source as a TODO. Two further findings concern composability with `FetchConfig` and a token-resolution asymmetry that would bite on a gated repo.

Five findings: one discoverability (the loudest), one composability, one auth asymmetry, one doc phrasing, and one confirmation of an estimate anamnesis made in its own docs.

## The measurement

Same file, same machine, same link, minutes apart. `google/gemma-scope-2b-pt-transcoders`, `layer_0/width_16k/average_l0_115/params.npz`, uncached in both cases at the start.

| path | bytes | wall clock |
|---|---|---|
| `download_file_blocking` | 302,131,416 | 61.97 s |
| `inspect::inspect_npz` | 86,037 | 3.63 s |

`RangeStats { requests: 8, bytes_fetched: 86037 }`. That is **0.028%** of the file to recover `W_enc [2304, 16384]`.

The cached path, for completeness: 8.3 ms, zero network, `stats: None`.

**Reproduced on validation (2026-09-25).** The remote path was re-run on the maintainer's machine against a throwaway `HF_HOME`, to force the uncached branch on a file that is now cached:

```
Source:   remote (8 range requests, 84.0 KiB fetched)
Size:     288.13 MiB
W_enc     F32      [2304, 16384]
```

8 requests and 84.0 KiB (86,037 bytes renders as 84.02 KiB), identical to the original measurement, and it repeats unchanged on a sibling `average_l0_76/params.npz`. `curl -sIL` confirms `X-Linked-Size: 302131416` and that the file is Xet-backed, so the re-resolution path in *What worked well* below is the one actually exercised here. The 61.97 s full download was not replayed (302 MB of traffic to re-confirm one number); the 4.9 MB/s it implies is unremarkable for this link. Derived figures all re-check: 3511.6 → "3512x", 0.0285% → "0.028%", 17.07 → "17x".

## What worked well

### `inspect::inspect_npz` is exactly the right shape for a library consumer

One call, four arguments, and it handles every branch a caller would otherwise have to write:

- cache-first, so an already-downloaded file costs no network and the caller does not have to check
- `HttpRangeReader::open` plus the `spawn_blocking` handoff, internally
- typed errors, so a gated repo surfaces as `FetchError::Http` rather than a mid-parse `io::Error`
- `RangeStats` returned rather than logged

candle-mi's entire integration is one `rt.block_on(...)` and a `.find(|t| t.name == "W_enc")`. That is the right amount of code for a consumer to write.

### Returning `RangeStats` instead of logging it

This deserves calling out separately, because it is the kind of decision that is easy to get wrong in the other direction. Because the cost comes back as a value:

- candle-mi logs it as provenance in its own `tracing` format, at its own level, without hf-fm having an opinion about either
- **candle-mi's regression test asserts on it.** The test pins `bytes_fetched < 1 MiB`, which is a guard no amount of dimension-checking would give: if the reader ever regressed to pulling the data segment, the dimensions would still be correct and only the byte count would show it

A `log::info!` inside hf-fm would have given the first and made the second impossible.

### The `HttpRangeFetcher` docs on per-request re-resolution

The paragraph explaining that Xet-backed repos sign each CDN URL for the exact `Range` header that minted it, so a stored CDN URL can never serve another range, is the sort of thing a downstream integrator would otherwise discover through a confusing afternoon. Being told up front that re-resolution is *required* rather than merely tidy is worth a lot. The "(v0.11.0 dogfooding)" attribution also told us the path had been exercised against the exact repo family we were pointing at, which raised our confidence before we ran anything. (Precisely: the docs at `http_range.rs:448-454` cite `google/gemma-scope-2b-pt-res`, a sibling of the `-transcoders` repo used here, not the same repo. Validation confirmed our file is in fact Xet-backed (the `/resolve` redirect lands on `us.aws.cdn.hf.co/xet-bridge-us/...` with a `ByteRange`-conditioned policy in the signed URL), so this paragraph describes the path actually taken, and the confidence it gave was warranted.)

### Defaults needed no tuning

`inspect_npz` uses `MAX_RANGE_REQUESTS` / `MAX_TRANSFER_BUDGET`, and we never reached for `open_with_limits`. 8 requests against a cap of 256. Nothing to configure.

## Findings

### 1. `inspect::inspect_npz` is undiscoverable from the problem a caller has (loudest finding)

**Three sessions, three misses, two of them written into source as fact.**

The history is recorded in candle-mi's git log, so this is a witness rather than a recollection:

1. The original TODO named `hf_fetch_model::range_reader(repo, file)`. **That function does not exist**; the name was invented wholesale from reading the docs and concluding the capability was there.
2. A later pass corrected it to `HttpRangeReader::open(repo_id, revision, filename, token)`. Real, re-exported at the crate root, and **still the wrong level**: it is the substrate, and a consumer using it directly has to reimplement the cache check, the `spawn_blocking` handoff and the error preference that `inspect_npz` already contains. That corrected TODO was committed.
3. Only a third pass, grepping `src/inspect.rs` for `fn inspect_npz` rather than reading the docs, found the actual entry point.

The information is not missing. `lib.rs:121-129` says plainly that `inspect::inspect_npz` drives an anamnesis reader-based parser over an `HttpRangeReader`. The problem is **where** it says it: inside a paragraph organised around release history, whose subject is the format matrix closing. It opens "Remote inspect via HTTP Range (without going through the cache) shipped incrementally: `NPZ` in v0.11.0, safetensors in v0.11.1, `GGUF` in v0.11.2, `PTH` in v0.11.4" and the four function names appear inside that sentence as a parenthetical. A library consumer arriving with "I have a repo id and a filename and I want the header without the file" does not read a release-history paragraph looking for their entry point.

**Correction (validation).** The original draft of this finding asked for "a task-shaped heading" in the crate docs as though none existed. One does: `lib.rs:44` opens `## Inspect Before Downloading`, and that section already advertises this exact capability, "`NumPy` `.npz` archive directories — via HTTP Range requests, no weight data downloaded". So the diagnosis above is aimed slightly wrong, and the real shape of the defect is worse than a misplaced sentence:

- The task-shaped section **exists, is correctly titled, and is where a caller does look.** It names the capability and never names the function. Its worked example is `inspect::inspect_repo_safetensors`; `inspect_npz` appears nowhere in it.
- `inspect_npz` appears **zero times in `README.md`** and **zero times in `docs/tutorials/inspect-before-downloading.md`** — the narrative walkthrough that section links, by name, as the place to go next.
- The only place in the crate's public prose that names `inspect::inspect_npz` at all is the release-history parenthetical at `lib.rs:121-129`.

So all three surfaces a caller would naturally consult advertise the capability and withhold the entry point. That is precisely the failure mode observed: a reader who found the *right* section, and correctly concluded the capability was there, still had to invent a function name. `hf_fetch_model::range_reader` was not a careless guess against the docs. It was a reasonable guess *licensed* by them.

Meanwhile `http_range`'s own module docs are excellent and detailed, which makes `HttpRangeReader` look like the intended public entry point. It is the more *documented* of the two, so it wins the reader's attention.

**Strengthened on validation.** There is a second, mechanical reason the substrate wins, which the original draft missed entirely: `HttpRangeReader` is **re-exported at the crate root** (`lib.rs:255`), and `inspect_npz` is **not** (`lib.rs:256` re-exports only `AdapterConfig` and `ModelConfig` out of `inspect`). A caller scanning the crate root's re-export list, the conventional first read of a Rust crate's public surface, finds the substrate and not the entry point. Attempt 2's own commit message records this as the reason it believed it had arrived: it cites `HttpRangeReader::open` as "the real entry point … re-exported at the crate root of hf-fetch-model >= 0.12.1".

**Recommendation, cheapest first:**

- **Re-export the four `inspect_*` functions at the crate root**, next to `HttpRangeReader`. This is the one structural fix, and it is the one the analogy below was resolved by. As long as the substrate is at the root and the entry point is a module deeper, prose will keep losing to structure.
- Name `inspect::inspect_npz` (and its three siblings) **inside `## Inspect Before Downloading`**, the section that already exists and already claims the capability. Not a new heading — the missing half of the one there.
- A "most callers want this instead" line at the top of `http_range`'s module docs, pointing at `inspect::inspect_*`. One sentence, and it intercepts the reader at exactly the moment they are about to make this mistake.
- Mention the `.npz` / `.gguf` / `.pth` entry points in `README.md` and in `docs/tutorials/inspect-before-downloading.md`, both of which currently describe only the safetensors path.
- Optionally, `#[doc(alias = "range_reader")]` on `inspect_npz`. Someone already searched for that exact string.

This is the same shape as a finding candle-mi received from its own consumer (`diakrisis-intervention-dogfood.md`, finding 1): a helper existed, was not surfaced where the need arises, and the user reimplemented it. There, `position_delta` was not re-exported at `steering::`, and the consumer rebuilt it (one-hot times broadcast, reshaped), losing the helper's own bounds and shape checks in the process; the fix was to re-export it at the module root. (The original draft of this report put the cost at "20 duplicated lines"; that number is not in the diakrisis report and should not have been stated.) The parallel is exact down to the remedy, which is why re-export now leads the list above. Here it cost two committed-and-wrong TODOs.

### 2. `FetchConfig` withholds the fields the inspect path needs

`FetchConfig` is the crate's canonical "how to reach the Hub" object: token, revision, filters, concurrency. candle-mi builds one and passes it down through its loaders.

`inspect_npz(repo_id, filename, token: Option<&str>, revision: Option<&str>)` takes two of those fields loose. **There is no way to get them out of a `FetchConfig`.** Both fields are `pub(crate)` (`config.rs:40` and `:42`).

What makes this an omission rather than a policy is that the accessors already exist for the neighbouring fields. `impl FetchConfig` (`config.rs:112-137`) carries `concurrency()`, `connections_per_file()` and `chunk_threshold()`, all `pub const fn (&self)`. The three tuning knobs are readable; the two that `inspect_npz` asks for are not.

There is also no naming obstacle. `token(..)` and `revision(..)` are on `FetchConfigBuilder` (`impl` at `config.rs:157`), not on `FetchConfig`, so `FetchConfig::token(&self)` is a free name today.

So a caller holding the crate's own config object cannot use it with the crate's own inspect API. candle-mi's workaround:

```rust
// The token cannot be recovered from the `FetchConfig` this module was
// handed: `FetchConfig`'s fields are `pub(crate)` and it exposes no
// accessors, while `inspect_npz` takes a bare `Option<&str>`. Re-reading
// the environment mirrors what `fetch_config_builder()`'s
// `token_from_env()` did, and is correct for every call path candle-mi
// has today, but it would diverge from a token set explicitly through
// `FetchConfig::builder().token(..)`. Filed upstream; see [...]
let token = std::env::var("HF_TOKEN").ok();
```

That re-reads the environment, duplicating what `token_from_env()` already did, and **it silently diverges** from a token set explicitly via `FetchConfig::builder().token("hf_...")`. Correct for candle-mi's current call paths, wrong the moment anyone sets a token programmatically.

`RepoRef::revision(&self) -> Option<&str>` (`repo.rs:43`) is a third precedent for the shape.

**Recommendation:** add `pub fn token(&self) -> Option<&str>` and `pub fn revision(&self) -> Option<&str>` to `FetchConfig`, alongside the three accessors already there. Non-breaking, no name conflict, and it completes a pattern the type has started.

An alternative worth considering instead: `inspect_npz_with_config(repo_id, filename, &FetchConfig)`, so the two halves compose without the caller unpacking anything. That also removes the argument-order hazard in the current signature, where `token` and `revision` are adjacent `Option<&str>` and a transposition compiles.

**Strengthened on validation: the two accessors are not actually sufficient, and this changes which recommendation to take.** `FetchConfig` withholds a *third* field the inspect path needs, and that one cannot be fixed with an accessor at all. `inspect::resolve_cached_path` (`inspect.rs:390-391`) opens with

```rust
let cache_dir = cache::hf_cache_dir().ok()?;
```

It resolves the default `HuggingFace` cache unconditionally and never consults `FetchConfig::output_dir`. So a caller who configured a custom cache directory, a legitimate and documented `FetchConfig` option and the natural choice for a sandboxed or multi-tenant deployment, gets a **silent cache miss on every inspect**: the file is on disk where that caller put it, `resolve_cached_path` looks somewhere else, finds nothing, and the "cache-first" guarantee quietly degrades into a network fetch. Nothing errors, and the only visible symptom is `stats: Some(..)` where `None` was expected, which a caller not already asserting on `RangeStats` would never notice. (candle-mi does not hit this: it leaves `output_dir` unset. It would hit it the day it stopped doing so.)

The consequence for this finding: **prefer the `_with_config` variant over the two accessors.** Accessors let a caller pass `token` and `revision` through correctly and still get the wrong cache directory, which is a worse failure than the one this finding started with, because it is silent rather than a compile error. A function taking `&FetchConfig` can honour all three fields, and it is the only version of this fix that makes "the crate's own config object works with the crate's own inspect API" true rather than nearly true. The argument-order hazard it also removes is now the lesser of its two benefits.

### 3. The library's ambient token resolution is narrower than the download path's

This one we could not demonstrate live, because `google/gemma-scope-2b-pt-transcoders` turns out to be public. It is from reading the source, and flagged as such. But the setup that would trigger it is the setup on this machine.

- `~/.cache/huggingface/token` exists (from `huggingface-cli login`)
- `HF_TOKEN` is set nowhere: not in the session, not at Windows User scope

hf-hub 1.0 resolves the ambient token implicitly, from `HF_TOKEN` **or the token file**. Its docs list `HF_HUB_DISABLE_IMPLICIT_TOKEN` as the way to switch that off, which is only meaningful because it is on by default. So `download_file_blocking`, going through hf-hub, picks up that token file.

The range path does not. `HttpRangeFetcher::open` builds its client from the explicit `Option<&str>` it is handed, via `chunked::build_client(token)`, which turns a token into a `Bearer` header when given one and otherwise sends nothing.

**Correction (validation).** The original draft supported this with "in the whole library `HF_TOKEN` appears only in `src/bin/main.rs`". **That is wrong**, and it contradicts this report's own finding 2, which correctly cites `token_from_env()`. `HF_TOKEN` also appears at `config.rs:176` and `:179`, in `FetchConfigBuilder::token_from_env()` (a library API, not binary-only surface), and three times in `lib.rs` (the crate-level *Authentication* section, an error string, and a doc line).

The claim that survives, and it is the one that matters, is the **second** sentence: the token *file* appears nowhere in the crate. Not `~/.cache/huggingface/token`, not `HF_TOKEN_PATH`, not `HF_HUB_DISABLE_IMPLICIT_TOKEN`. Correcting the first sentence sharpens the finding rather than weakening it: the library *does* have exactly one ambient-token mechanism, and it is **env-var-only**, strictly narrower than the resolution hf-hub performs underneath it on the download path. The gap is not "the library has no ambient resolution"; it is "the library has a narrower one than the path it wraps, and the two disagree on precisely the credential `huggingface-cli login` writes".

**Confirmed on validation, end to end.** The mechanism was traced rather than inferred:

- `build_model_repo` (`lib.rs:292-295`) calls `builder.token(..)` **only** when `config.token` is `Some`.
- hf-hub's builder therefore reaches `build()` with `token: None`, where `client.rs:240` reads `self.token.or_else(resolve_token)`.
- `resolve_token` (`client.rs:558-597`) walks `HF_TOKEN` → `HF_TOKEN_PATH` → `$HF_HOME/token`, short-circuited by `HF_HUB_DISABLE_IMPLICIT_TOKEN` — the exact order this finding predicted, and `hf_home()` defaults to `~/.cache/huggingface`, so the third step is the `huggingface-cli login` file.
- The maintainer's machine matches the setup described above: the token file is present and no `HF_*` variable is set in the environment.

So the asymmetry is real and reachable, not theoretical. It remains undemonstrated only in the sense that no gated repo was involved.

**The consequence on a gated repo:** `download_file_blocking(...)` succeeds and `inspect_npz(..., None, ...)` returns 401, on the same machine, for the same file, in the same process. The diagnosis reads as "the repo is gated and you are not authorised" when the truth is "this API does not read the credential the other one reads".

That is a nasty one to debug from the outside, because the error is accurate about the symptom and silent about the cause.

**Recommendation:** either give the library the same implicit resolution (`HF_TOKEN`, then `HF_TOKEN_PATH`, then the token file, honouring `HF_HUB_DISABLE_IMPLICIT_TOKEN`), so the two paths agree; or state the asymmetry explicitly in the `inspect_*` docs, along the lines of "unlike the download path, this does not read an ambient token; pass one". Either is fine. The present state, where they differ and neither says so, is the one that costs a debugging session.

Making them agree is the better fix, since "the same credentials work for every call in this crate" is what a user assumes.

**Strengthened on validation: the documentation option has a precedent, and a home.** If the cheaper fix is taken, it does not need inventing. `error.rs:38-45` already documents a download-versus-inspect asymmetry in exactly the register this finding asks for, on `FetchError::Auth`:

> Returned by the gated-model pre-flight in `download` / `download_with_config` before any transfer starts; non-retryable. The library `inspect` functions instead surface the raw HTTP status as [`FetchError::Http`] (the `hf-fm` CLI upgrades those into this same diagnosis).

That is the *error-type* half of the same split, written down carefully, in the right place, and cross-referenced to the crate-level *Authentication* section. The *credential-resolution* half is the one nobody wrote down. Adding it beside this paragraph would cost a sentence and would put both halves of the download/inspect divergence in the one place a reader lands when they are holding the error. It also means the "state the asymmetry" option is stylistically pre-approved rather than a new convention — which, if the parity fix is judged too large for a patch release, makes it a genuinely cheap interim.

### 4. `open_with_limits`' budget wording reads as a cap

The doc says the defaults are

> tuned for archive-header parsing (`inspect`'s `.safetensors` / `.gguf` / `.npz` / `.pth` paths) — a handful of requests, well under 1 MiB

That describes **typical consumption**. The actual caps are `MAX_RANGE_REQUESTS = 256` and `MAX_TRANSFER_BUDGET = 32 MiB`, well above the figures in the sentence.

**Correction (validation).** The original draft said "two orders of magnitude above the figure in the sentence". It is **32x on both axes**: 32 MiB against "well under 1 MiB", and 256 against a "handful" of roughly 8, so about 1.5 orders, not two. The "two orders of magnitude" phrasing was borrowed from the crate's own comment on `MAX_TRANSFER_BUDGET` (`http_range.rs:75`), where it is measured against *actual* spend rather than against the 1 MiB figure, and where it is correct: 32 MiB over the ~84 KiB this inspect really used is nearer 390x. Borrowing it across that change of baseline overstated the gap. The finding does not depend on the multiplier, only on the sentence being readable as a cap, which it is.

We read it as the cap. The consequence is in candle-mi's git history: a TODO was committed warning that the budgets "are hard limits, and exceeding them surfaces as a misleading 'pathological archive layout' error", recommending the full download be kept as a fallback for that reason. The fallback was worth keeping anyway (proxies that strip `Range` headers are real), but the stated reason was wrong, and it was wrong because of this sentence.

For the record, that same commit message also cites the sentence as *corroboration* of the request estimate: "open_with_limits lists .npz among the archive-header paths its budgets are tuned for, 'a handful of requests, well under 1 MiB', which independently corroborates the ~7-request estimate". So the sentence was read twice in one sitting, once as a cap and once as an expectation, which is the ambiguity in miniature.

In fairness to the docs, both numbers are one hop away and rustdoc-linked: the sentence immediately above names `MAX_RANGE_REQUESTS` and `MAX_TRANSFER_BUDGET` as links (`http_range.rs:532-533`), and each constant's own doc comment states its value and calls it a "Default cap". A reader who follows either link cannot stay confused. The failure is that nothing in the prose *prompts* the click, because the sentence already reads as a complete and self-consistent statement of the limits.

**Recommendation:** name both numbers. "The defaults (256 requests, 32 MiB) are generous for archive-header parsing, which typically spends a handful of requests and well under 1 MiB." One clause, and the reader cannot conflate the budget with the expected spend.

Small note on the same paragraph: the "pathological archive layout" error is mentioned as what a caller hits when their own byte budget outgrows the transport budget. Given that error text is what a user will search for, it may be worth having the message itself name the budget that was hit and the knob that raises it.

**Correction (validation).** Half of that note was already satisfied and should not have been asked for. Both messages already name the budget that was hit (`http_range.rs:275-289`):

```
range request cap exceeded (256 requests): pathological archive layout
  or seek storm; refusing further fetches
range transfer budget exceeded (N bytes fetched, M more requested, cap
  33554432): metadata inspection should never read this much; refusing
  further fetches
```

What neither names is the **knob** — nothing in either string points at `open_with_limits` / `RangeReader::with_limits` as the way to raise it. So the surviving half of the ask is narrower and cheaper than stated: append the override to each message, not the value. A caller who trips the request cap legitimately, which is exactly the `peek --max` case the doc paragraph is warning about, currently reads "refusing further fetches" with no indication that refusing is configurable.

### 5. anamnesis's own estimate is confirmed, which is worth recording

`anamnesis::inspect_npz_from_reader`'s docs predict, for a 5-array GemmaScope `params.npz`:

> ~7 small range requests covering well under 100 KiB instead of the full ~300 MiB download

Measured against exactly that: **8 requests, 86,037 bytes, against a 302,131,416 byte file.** The estimate was accurate to one request.

Both halves of the premise check out too, which is what makes the agreement meaningful rather than lucky: the file really does hold exactly **5 arrays** (`W_enc`, `W_dec`, `b_enc`, `b_dec`, `threshold`), so it is the "5-array GemmaScope `params.npz`" the estimate is written about; 86,037 bytes is 84.0 KiB, inside "well under 100 KiB"; and 302,131,416 bytes is 288.13 MiB, which is the "~300 MiB" of the estimate read as decimal MB (302.1 MB). Re-verified on validation, including the byte count against the Hub's own `X-Linked-Size` header.

Recording it because that doc paragraph also says "Anamnesis does not ship an HTTP transport itself — the network layer belongs in downstream crates (e.g., `hf-fm`'s safetensors range-reader extended to `NPZ`). This function defines the I/O contract such an adapter must satisfy." That contract has now been satisfied by hf-fm and exercised by a third party. The two crates' docs describe the same system from both ends and both are right, which is worth knowing before either is changed.

## What candle-mi shipped

For reference, in case the shape is useful for a doc example:

- `probe_gemmascope_npz_shape(rt, repo_id, relpath)`, calling `inspect_npz` inside the tokio runtime `open()` had already built for the repo listing
- the full download retained as a fallback on any probe error, since a probe can fail for reasons that say nothing about whether the weights are reachable
- on the probe path, the layer-0 path cache is left empty, so the 288 MiB file is fetched lazily and only if that layer is actually used. On this workload it usually never is
- a regression test asserting `bytes_fetched < 1 MiB` when `stats` is `Some`, conditional because the file is cached on any machine that has run the examples

## Asks, ranked

Revised on validation, where two of the four recommendations changed shape:

1. **Finding 1** — **re-export the four `inspect_*` functions at the crate root**, then name them in the `## Inspect Before Downloading` section that already exists, in `README.md`, and in the inspect tutorial; plus the one-line pointer from `http_range`'s module docs. Cheapest, and the one that actually cost us time. The re-export leads because the crate root currently advertises the substrate and not the entry point, which is a structural fact that no amount of prose outranks.
2. **Finding 3** — ambient token parity, or document the asymmetry beside `FetchError::Auth`'s existing note at `error.rs:38-45`. Highest severity, because it will present as a false gated-repo diagnosis. The mechanism is now confirmed end to end through hf-hub's `resolve_token`, so this is not a "might".
3. **Finding 2** — **prefer `inspect_*_with_config(.., &FetchConfig)` over the two accessors.** Upgraded from "an alternative worth considering": accessors alone leave `output_dir` unreachable, and `resolve_cached_path` ignoring it means a caller with a custom cache directory silently loses cache-first behaviour. Accessors would fix the token and leave a quieter bug behind.
4. **Finding 4** — name both numbers in the `open_with_limits` doc, and add the override knob to the two budget-exceeded messages (they already name the budget, so this is the smaller half of what was originally asked).

Nothing here blocked the integration. It shipped and it works.

## Validation record (2026-09-25)

Kept because a report that corrects itself should say how far the checking went, and because the parts that held up are as useful to know as the parts that did not.

**Verified exact, no change needed:** every line citation (`lib.rs:121-129`, `config.rs:40`/`:42`/`:112-137`/`:157`, `repo.rs:43`, `http_range.rs:535-537`); `inspect_npz`'s four-argument signature and the adjacent-`Option<&str>` transposition hazard; `MAX_RANGE_REQUESTS = 256` and `MAX_TRANSFER_BUDGET = 32 MiB`; the `open_with_limits` and anamnesis quotations, both verbatim; `RangeStats`' two field names; that `impl FetchConfig` carries exactly the three named accessors and that `FetchConfig::token` is a free name (only two `impl` blocks exist); that `inspect_npz` reaches the network through `HttpRangeReader::open` and therefore the defaults; hf-hub 1.0's implicit-token order; and the whole three-attempt history in candle-mi's git log, including commit [`a5e6a62`](https://github.com/mi-for-the-rust-of-us/candle-mi/commit/a5e6a62), whose message independently records both the invented `range_reader` name and the budget misreading of finding 4.

**Re-measured:** 8 range requests and 84.0 KiB, reproduced against a throwaway `HF_HOME` on the original file and again on a sibling; file size confirmed at 302,131,416 bytes against the Hub's `X-Linked-Size`; all derived figures re-computed.

**Not re-verified:** the 61.97 s full download, deliberately (302 MB to re-confirm one number, and the ratio does not hinge on it). The 401-on-a-gated-repo consequence in finding 3 remains reasoned from source rather than observed, as the original draft was careful to flag — though every step of the mechanism has now been traced.

**Corrected:** the `HF_TOKEN`-only-in-`main.rs` claim (finding 3, wrong, and self-contradicting); "two orders of magnitude" (finding 4, actually 32x); the "task-shaped heading" framing (finding 1, the heading exists and the defect is sharper than described); the "20 duplicated lines" attributed to the diakrisis report (not in it); the request that budget-exceeded messages name their budget (they already do). The truncated candle-mi code comment in finding 2 is now quoted in full.

**Added:** the crate-root re-export asymmetry (finding 1); `resolve_cached_path` ignoring `output_dir`, which reverses finding 2's recommended fix; the `FetchError::Auth` documentation precedent (finding 3).

None of the corrections invalidates a finding. All five stand, two are now sharper, and one recommendation is reversed.

## Resolution (2026-10-12, hf-fm v0.12.3)

All four asks are closed: finding 3 by v0.12.2, the other three by v0.12.3, which reopened the v0.12.x line for them rather than wait for v0.13.0's multi-GPU work. The plan, with its five design decisions, is the v0.12.3 section of the [cache-management roadmap](../roadmaps/cache-management-roadmap.md).

**Finding 1, discoverability** ([`17958ef`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/commit/17958ef)). All five recommendations were taken. The eight `inspect` entry points that can reach the network, and their `_with_config` twins, are re-exported at the crate root beside `HttpRangeReader`, so `hf_fetch_model::inspect_npz` now resolves. The crate docs' `## Inspect Before Downloading` names `inspect_safetensors`, `inspect_gguf`, `inspect_npz` and `inspect_pth`, with an example on this report's own file. The README's library quick start, the inspect tutorial, the configuration guide and the FAQ name them too. `http_range`'s module docs open by sending callers to them, and `inspect_npz` carries `#[doc(alias = "range_reader")]`.

**Finding 2, composability** ([`dc4e74e`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/commit/dc4e74e)). Taken in the shape validation recommended: `_with_config` twins, not accessors alone. `inspect_npz_with_config(repo_id, filename, &FetchConfig)` and its seven siblings read three of the config's settings: the token, the revision, and `output_dir` as the root of the cache-first lookup. That last one closes the `resolve_cached_path` gap found on validation. The accessors came too, beside the twins: `FetchConfig::token()`, `revision()` and `output_dir()`. The ten cache-only functions (`inspect_*_cached`, `fetch_*_cached`, `list_cached_*`) still read the default cache; that is a recorded decision, and the roadmap tracks them by name.

**Finding 3, the auth asymmetry** ([`4379846`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/commit/4379846), v0.12.2). Closed by the parity option, as a consequence of v0.12.2's token work rather than a dedicated fix. `auth::resolve_token` now gives every client in the crate, the inspect path's included, the implicit resolution `hf-hub` performs: `HF_TOKEN`, then the token file, with `HF_HUB_DISABLE_IMPLICIT_TOKEN` honoured. `inspect_npz(.., None, ..)` sends the token `hf auth login` wrote, as the download path does, so the false gated-repo diagnosis cannot occur.

**Finding 4, budget wording** ([`deaffe8`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/commit/deaffe8)). `open_with_limits`' doc now reads "The defaults (256 requests, 32 MiB) are generous for archive-header parsing …, which typically spends a handful of requests and well under 1 MiB: they are caps, not the expected spend." Both budget-exceeded errors now end with `a caller can raise it with HttpRangeReader::open_with_limits or RangeReader::with_limits`. A guard test keeps the doc's numbers equal to the two constants.

**Finding 5, re-measured.** Through the new `inspect_npz_with_config`, called from an external crate with `output_dir` pointing at an empty directory to force the remote path, the same file took `RangeStats { requests: 8, bytes_fetched: 86037 }`. That is identical to the original measurement and to the 2026-09-25 validation, so anamnesis's estimate still holds under v0.12.3.

On candle-mi's side, `probe_gemmascope_npz_shape`'s re-read of `HF_TOKEN` can become a call to `inspect_npz_with_config` with the `FetchConfig` it already builds, once candle-mi adopts v0.12.3.
