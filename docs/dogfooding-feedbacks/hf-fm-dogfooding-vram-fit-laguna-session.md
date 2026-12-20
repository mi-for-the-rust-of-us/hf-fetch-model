# hf-fm Dogfooding Report: "Will it fit in my VRAM?" (Laguna XS 2.1 session)

**Date:** 2026-08-24
**hf-fm version:** 0.11.5
**Context:** A pure consumer-side question, not a fixture hunt: *"I want to run
`poolside/Laguna-XS-2.1` on an RTX 5060 Ti with 16 GiB. Which quantization fits,
can anamnesis produce it, and has someone already published it?"* No local cache
existed for this family, so **every command in the session was remote**. Five
subcommands exercised (`info`, `list-files`, `peek`, `search`, `inspect`); the
whole investigation ran through `hf-fm`, with no browser and no manual Hub
scraping.

This is a different workload from the earlier reports. Those sessions asked
*"which candidate matches these structural criteria"*. This one asks **"which
artifact fits in a fixed byte budget"**, which turns out to be a distinct query
shape that `hf-fm` answers well per-repo and not at all across repos.

---

## Summary

`hf-fm` answered the hard part of the question outright. The standout was
`inspect` on a remote 12.06 GiB GGUF: **59 range requests, 3.56 MiB fetched**,
returning full metadata plus all 678 tensor rows. That single call produced the
fact the whole recommendation hinged on, that the MoE expert tensors are ~93 %
of the file bytes, which is what makes CPU expert offload viable on a 16 GiB
card. Downloading to learn that would have cost 12 GiB, roughly 3400x the bytes.

The gap is equally clear, and it is **aggregation across sibling repos**.
Answering "which quant fits in 16 GiB" required `list-files` against six
separate repos, then reading sizes off six separate tables and assembling them
by hand. `hf-fm` has every input needed for that table and no command that emits
it. **Seven calls that should have been one.**

A second-order finding, which arrived while writing up the proposed fix and
changed it: for an MoE model, **"does it fit" is not a scalar**. 93.6 % of a
Laguna quant's bytes are expert tensors that can live in system RAM, so a build
40 % over the VRAM budget is still runnable, and a naive `--fits 16GiB`
comparison would have rejected the very build this session recommends. The fit
filter has to emit an offload *plan*, which it can only do given a byte rollup
keyed on tensor name. Gaps 1 and 3 are therefore one feature, and Gap 3 is
promoted to HIGH accordingly.

---

## Subcommands exercised

| Subcommand | Purpose served | Outcome |
|---|---|---|
| `info <repo>` | "What is this model, and what does its card claim?" | Card text surfaced poolside's own line advertising FP8 / NVFP4 / INT4 variants, pre-answering the "does this exist" question |
| `list-files <repo>` | "How big is this, before I download anything?" | Per-file table with sizes and a total footer; run against 6 repos |
| `peek <repo> config.json` | "What is the architecture?" | 4 KiB JSON returned directly: 256 experts, 8 active, 40 layers, `sliding_window` 512, per-layer `layer_types` |
| `search "<model>"` | "Has anyone published a small format?" | 20 quant repos ranked by downloads in one call |
| `inspect <repo> <file.gguf>` | "What is actually inside this quant?" | Remote header parse, 3.56 MiB for a 12.06 GiB file, full KV metadata plus 678 tensor rows |

Not exercised: `download-file`, `diff`, `discover`, `du`, `list-families`,
`status`, `cache *`. The session never downloaded a byte of weight data, which
is itself the result.

---

## What worked very well

### `inspect` on a remote GGUF is the whole value proposition in one line

```text
Source:   remote (59 range requests, 3.56 MiB fetched)
Size:     12.06 GiB
```

This is the number to put in the README. A 3400x reduction, and it is not a
metadata-only convenience: the per-tensor rows it returned were load-bearing for
the actual recommendation.

```text
blk.38.ffn_down_exps.weight  IQ3_XXS  [512, 2048, 256]  98.00 MiB  268.4M
blk.38.ffn_gate_exps.weight  IQ3_XXS  [2048, 512, 256]  98.00 MiB  268.4M
blk.38.ffn_up_exps.weight    IQ3_XXS  [2048, 512, 256]  98.00 MiB  268.4M
blk.38.attn_output.weight    IQ3_S    [8192, 2048]       6.88 MiB   16.8M
```

294 MiB of expert weight against ~14 MiB for everything else in the layer. That
ratio is the entire basis for recommending `--n-cpu-moe`, and `hf-fm` produced
it from a remote file without downloading it.

### The GGUF KV block answered architecture questions the config alone did not

`laguna.expert_count=256`, `laguna.expert_used_count=8`,
`laguna.attention.sliding_window=512`, `laguna.leading_dense_block_count=1`,
plus the full `quantize.imatrix.*` provenance block (chunk count, dataset,
source imatrix file). Being able to confirm *from the artifact itself* that a
third-party quant is imatrix-calibrated, rather than trusting the repo name, is
exactly the kind of check that belongs in a tool and not in a README.

### `peek` is correctly scoped

The help text says "remote-only, no anamnesis dispatch", and for a 4 KiB
`config.json` that is the right call. Routing a small JSON through the tensor
parser would have been the wrong abstraction. The boundary is documented at the
point of use, which is why I reached for it without hesitating.

### `search` ranking by downloads is the right default for this question

The top result was a community quant repo with 1.2M downloads whose name I would
not have guessed. Sorting by downloads is a decent proxy for "which of these 20
repos is actually maintained", and the `hf-fm ` row prefix meant the next command
was already typed.

---

## What could be improved

### Gap 1 (HIGH): no cross-repo quant view, and no offload-aware fit planning

This is the session's defining gap. The user question was "what fits in 16 GiB",
and answering it looked like this:

```bash
hf-fm search "Laguna-XS-2.1"                      # 20 repos, no sizes
hf-fm list-files poolside/Laguna-XS-2.1-NVFP4     # -> 20.11 GiB
hf-fm list-files poolside/Laguna-XS-2.1-INT4      # -> 22.27 GiB
hf-fm list-files poolside/Laguna-XS-2.1-FP8       # -> 32.90 GiB
hf-fm list-files bartowski/Laguna-XS-2.1-GGUF     # -> 27 rows, 8.76 to 36.83 GiB
hf-fm list-files mradermacher/...-i1-GGUF         # -> 26 rows
hf-fm list-files noctrex/...-MXFP4_MOE-GGUF       # -> 2 rows
```

Seven calls, then manual transcription into one table. Every byte of that table
was already inside `hf-fm`. Two proposals, either of which closes it:

```bash
# A: aggregate a base model's quant siblings into one sorted table
hf-fm quants poolside/Laguna-XS-2.1
#   ARTIFACT                         SIZE       REPO          BITS
#   Laguna-XS-2.1.i1-IQ3_XS.gguf     12.80 GiB  mradermacher  ~3.2
#   Laguna-XS-2.1-Q3_K_S.gguf        13.87 GiB  bartowski     ~3.5
#   ...

# B: a byte-budget filter, composable with the above and with search
hf-fm quants poolside/Laguna-XS-2.1 --fits 16GiB --reserve 2.5GiB
```

**`--fits` must emit a plan, not a boolean.** This is the correction that makes
Gap 1 and Gap 3 one feature rather than two. A naive size comparison against a
16 GiB budget rejects `Q4_K_M` at 18.88 GiB, yet `Q4_K_M` is the build this
session ended up recommending, because 93.6 % of its bytes sit in expert tensors
that can be pushed to system RAM. A scalar answer would have contradicted the
session's own conclusion. The useful output is:

```text
ARTIFACT                  SIZE       RESIDENT   PLAN
...i1-IQ3_XS.gguf         12.80 GiB  12.80 GiB  full GPU
...i1-Q3_K_S.gguf         13.53 GiB  13.53 GiB  full GPU (tight)
...Q4_K_M.gguf            18.88 GiB  12.54 GiB  --n-cpu-moe 14  (6.34 GiB -> RAM)
...i1-Q4_K_S.gguf         17.77 GiB  12.66 GiB  --n-cpu-moe 11  (5.11 GiB -> RAM)
```

The arithmetic is a two-liner once the rollup exists: with `E` expert bytes over
`L` MoE layers, offloading `N` layers leaves `W - N*(E/L)` resident, so the
minimum viable `N` is `ceil((W - budget + reserve) / (E/L))`. Every input comes
from the header parse `hf-fm` already does. **Which is why Gap 3 is not a
separate MEDIUM nicety: it is the mechanism this HIGH feature runs on.**

The sibling-discovery half is tractable: quant repos overwhelmingly either name
themselves `<base>-<SCHEME>` or carry `general.source.url` / a `base_model` tag
pointing at the original. This session's `inspect` output contained
`general.source.url=https://huggingface.co/poolside/Laguna-XS-2.1` verbatim, so
the backlink already exists in the artifacts.

`--fits` is the sharper feature of the two. Fixed VRAM is the single most common
constraint a local-inference user has, and it is currently the one question the
tool makes you do arithmetic for.

### Gap 2 (HIGH): `search` rows omit size

```text
hf-fm bartowski/Laguna-XS-2.1-GGUF  (24,101 downloads)  [text-generation]
```

For a *quant* search, size is the only decision-relevant attribute, and it is
the one field missing. The phase-5 report already filed this against the
fixture-hunting workload; this session is independent evidence from a different
angle, which probably promotes it. A repo-level total is admittedly the wrong
number for a multi-quant repo (see Gap 4), so the useful form is likely a range:
`8.76 to 36.83 GiB (27 files)`.

### Gap 3 (HIGH, promoted): `inspect` has no rollup by tensor-name class

Originally filed as MEDIUM. Promoted after working through Gap 1's `--fits`
semantics: this rollup is what makes offload-aware fit computable at all, so the
two gaps stand or fall together.

`--dtypes` gives a dtype histogram. What MoE offload planning needs is a
**name-pattern rollup**, because the actionable question is "how many bytes sit
in the expert tensors, versus everything else".

```bash
hf-fm inspect <repo> <file> --group-by 'blk.*.ffn_*_exps'
#   MATCHED  blk.*.ffn_*_exps   17.68 GiB  (93.6 %)  117 tensors over 39 MoE layers
#   OTHER                        1.20 GiB   (6.4 %)  561 tensors
#   TOTAL                       18.88 GiB            678 tensors
#
#   per-MoE-layer expert cost: 0.453 GiB
```

Those numbers are real, from `poolside/Laguna-XS-2.1-GGUF`'s `Q4_K_M`, but I got
them by piping `inspect` output through a hand-written `awk` script that sums the
size column and buckets on a name regex. That script is ~15 lines and it is
reimplementing something the tool is one flag away from providing. The trailing
`per-MoE-layer expert cost` line is the single number offload planning consumes.

Worth recording that the estimate this replaced was close: I had extrapolated
93 % and 0.456 GiB/layer from eyeballing one layer's rows, against a measured
93.6 % and 0.453 GiB. So the shortcut was not wrong here. It was still an
unverified extrapolation being used to size a 16 GiB budget, and the difference
between "close enough this time" and "checked" is exactly what a tool contract
is for.

This is not niche any more. `--n-cpu-moe` and `-ot` offload planning is now the
standard way people run large MoE models on consumer cards, and the input it
needs is precisely a name-keyed byte rollup.

### Gap 4 (LOW): the `list-files` total footer is misleading for quant repos

```text
31 files, 509.16 GiB total
```

Nobody downloads 509 GiB. For a repo holding N alternative quantizations of one
model, the total is a category error: the files are mutually exclusive choices,
not parts of a whole. Contrast the sharded base repo, where `62.30 GiB total` is
exactly right because you do need all 14 shards. Detecting the difference is easy
(multiple self-contained `.gguf` files versus an `index.json` shard set), and the
quant case would read better as min / median / max, or with the total simply
suppressed.

### Gap 5 (MEDIUM): remote headers are not cached between invocations

I inspected the same file three times across the session (once for metadata, once
for the tensor tail, once to re-verify). All three reported:

```text
Source:   remote (59 range requests, 3.56 MiB fetched)
```

Identical cost every time, so nothing was retained. 3.56 MiB is cheap enough that
this never hurt, but the pattern it penalises is exactly the one the tool
encourages: iterative narrowing over the same handful of candidates. Caching the
parsed header keyed on `(repo, revision, filename, etag)` under the existing cache
root would make repeat inspection free, and `--cached` already establishes the
vocabulary for controlling it. The 59 sequential range requests also look
parallelizable.

---

## Things worth noting for discoverability

- `inspect`'s help text spelling out the per-format fetch strategy (`.npz`
  fetches the archive directory, `.pth` fetches only `data.pkl` via the ZIP
  central directory, "never the weight data in any case") is the sentence that
  makes a user trust the command against a 60 GiB repo. It belongs in the README,
  not only in `--help`.
- `list-files` printing SHA256 only for LFS files, with the "not an LFS file"
  footnote, avoided a wrong inference about missing hashes.

---

## Net assessment

`hf-fm` did the entire session and the download counter stayed at zero. On the
"inspect one artifact deeply, remotely, cheaply" axis it is genuinely excellent,
and the 3.56 MiB against 12.06 GiB figure deserves top billing in the README.

The consistent shape of the gaps is that **`hf-fm` is strong per-artifact and
absent per-decision**. A local-inference user does not have an artifact in hand;
they have a byte budget and twenty candidates, and the tool currently makes them
do the join by hand. Gaps 1, 2 and 3 are one feature seen from three directions:
gather the candidates, show their sizes, and compute what each would take to run.
Together they would have collapsed this seven-call session into one.

The sequencing matters, though. Gap 3 is the one to build first, because it is
the only one that is purely local to a single header parse, and both of the
others become straightforward once a byte rollup exists.

### Session outcome

For the record, the recommendation this session produced, on a 16 GiB card:

- **Full residency:** `mradermacher/Laguna-XS-2.1-i1-IQ3_XS`, 12.80 GiB, leaving
  roughly 0.9 GiB of headroom after a 32k q8_0 KV cache, compute buffers, and the
  Windows desktop.
- **Better quality via offload:** `poolside/Laguna-XS-2.1-GGUF`'s `Q4_K_M`,
  18.88 GiB, with `--n-cpu-moe 14`. Measured expert bytes are 17.68 GiB over 39
  MoE layers, so 14 layers moves 6.34 GiB to system RAM and leaves 12.54 GiB
  resident. Viable because the tensors that dominate the file are also the ones
  touched only 8-in-256 times per token.

The second recommendation is the one a `--fits` flag would have had to surface,
and the one a scalar size filter would have hidden.
