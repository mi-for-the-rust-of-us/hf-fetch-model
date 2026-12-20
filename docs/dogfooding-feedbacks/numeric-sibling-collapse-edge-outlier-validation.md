# hf-fm Dogfooding Report — `--tree` edge-outlier collapse, validated beyond RWKV

**Date:** 2026-08-18
**hf-fm version:** 0.11.3 (working tree, pre-v0.11.4 tag)
**Context:** v0.11.4's remote-PTH smoke test against `RWKV/RWKV7-Goose-World-PTH`
surfaced a real gap: `--tree`'s numeric-sibling collapse refused to collapse
`blocks.[0..11]` at all because `blocks.0` fuses an extra input-embedding
`LayerNorm` (`ln0.*`) that blocks 1–11 don't have — one outlier defeated the
whole all-or-nothing collapse rule, even though 11 of 12 blocks were
identical. `try_collapse_range` (`src/bin/main.rs`) was extended to tolerate
one structurally-different sibling per edge before giving up. The natural
follow-up question — asked directly by the user — was whether this was a
RWKV-specific curiosity or a real, recurring pattern. This report is the
empirical answer: two real HuggingFace repos, one confirming, one refuting,
found by actually running `hf-fm inspect --tree` / `--dtypes` against live
candidates rather than reasoning from architecture docs alone.

---

## Summary

**Confirmed on a second, unrelated model family, at dramatically larger
scale than RWKV.** `ModelCloud/DeepSeek-V2-Lite-gptq-4bit` — a GPTQ-quantized
MoE model with `first_k_dense_replace=1` (layer 0 is a dense FFN; layers
1–26 are MoE, each with 64 experts + a router) — is exactly the edge-outlier
shape the fix targets, and it is real production content, not a contrived
case. Before this fix, `--tree` on this repo would have printed **20,834
individual tensor lines**. After it: **109 lines total**, with layer 0
rendered standalone next to `[1..26]   (×26)`, and the nested
`experts.[0..63]   (×64)` range collapsing *inside* that — the fix composing
recursively exactly as designed.

**Also confirmed a plausible-but-wrong hypothesis, by testing it and being
proven wrong.** The working theory going in was that mixed-precision
GPTQ/AWQ quantization (keeping the first/last block at higher precision)
would be a second common source of edge outliers. Live-checked against
`Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4`: it does have a genuine `I32`/`F16`
dtype split (packed weights vs. scale/norm tensors) — but the split is
**identical across all 28 layers**, so `layers.[0..27]   (×28)` still
collapses fully, no outlier anywhere. The dtype-mix intuition was correct in
kind but wrong in this instance; recorded here so the next person doesn't
re-litigate the same guess without re-checking it.

---

## Case 1 (confirms): `ModelCloud/DeepSeek-V2-Lite-gptq-4bit`

```
$ hf-fm inspect ModelCloud/DeepSeek-V2-Lite-gptq-4bit --tree
  Repo:   ModelCloud/DeepSeek-V2-Lite-gptq-4bit
  Source: aggregated across 1 shard

  ├── lm_head.weight  BF16  [102400, 2048]  400.00 MiB
  └── model.
      ├── embed_tokens.weight  BF16  [102400, 2048]  400.00 MiB
      ├── layers.
      │   ├── 0.
      │   │   ├── ... (dense mlp.{gate,up,down}_proj, standard self_attn)
      │   └── [1..26].   (×26)
      │       ├── input_layernorm.weight           BF16  [2048]  4.0 KiB
      │       ├── mlp.
      │       │   ├── experts.[0..63].   (×64)
      │       │   │   ├── down_proj. / gate_proj. / up_proj.  (GPTQ qweight/g_idx/qzeros/scales each)
      │       │   ├── gate.weight  BF16  [64, 2048]  256.0 KiB   ← the MoE router
      │       │   └── shared_experts.
      │       │       └── ...
      │       ├── post_attention_layernorm.weight  BF16  [2048]  4.0 KiB
      │       └── self_attn. ...
      └── norm.weight          BF16  [2048]  4.0 KiB
  20834 tensors, 2.48B params
```

Why layer 0 is structurally different: DeepSeek-V2's architecture reserves
its first `first_k_dense_replace` layers (1, for the Lite variant) as plain
dense FFN blocks before the MoE routing kicks in — a deliberate,
documented, training-stability design choice, not an accident. Layer 0
therefore has `mlp.{gate,up,down}_proj` (three tensors); layers 1–26 each
have `mlp.experts.{0..63}.{gate,up,down}_proj` (192 tensors), `mlp.gate.weight`
(the router), and `mlp.shared_experts.*` — a completely different tensor
*set*, not just a dtype difference. `try_collapse_range`'s
`branches_structurally_equal` check (which compares child *count* before
anything else) correctly refuses to lump layer 0 in with the rest, and the
edge-tolerance loop correctly renders it standalone while still collapsing
the 26 uniform MoE layers.

**Scale, for context.** `--dtypes` on the same repo: `20834 tensors, 2.48B
params` across `I32` (1.93B, the packed GPTQ weights), `F16` (119.4M, GPTQ
scales), and `BF16` (423.0M, embeddings/norms/router). Counting the actual
tree output: **109 lines** with the fix, vs. what would have been on the
order of 20,000+ individual leaf lines (one per tensor, before even counting
branch headers) without it — a case where the fix is not a cosmetic nicety
but the difference between `--tree` being usable at all on this repo and
not.

---

## Case 2 (refutes the dtype-edge hypothesis): `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4`

```
$ hf-fm inspect Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 --dtypes
  Dtype  Tensors       Params       Size
  I32        588       823.2M   3.07 GiB
  F16        339        1.14B   2.13 GiB
  927 tensors, 1.96B params

$ hf-fm inspect Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 --tree
  ...
  ├── layers.[0..27].   (×28)
  │   ├── input_layernorm.weight           F16  [3584]  7.0 KiB
  │   ├── mlp.
  │   │   ├── down_proj.
  │   │   │   ├── g_idx    I32  [18944]  74.0 KiB
  │   │   │   ├── qweight  I32  [2368, 3584]  32.38 MiB
  │   │   │   ├── qzeros   I32  [148, 448]  259.0 KiB
  │   │   │   └── scales   F16  [148, 3584]  1.01 MiB
  │   │   ...
```

There *is* a real `I32`/`F16` split here — but it's the ordinary GPTQ
per-tensor-role split (`qweight`/`g_idx`/`qzeros` packed as `I32`,
`scales`/norms/biases as `F16`), applied **identically to every one of the
28 layers**. No layer is quantized differently from any other, so the range
collapses fully — the same all-or-nothing path this feature has used since
`v0.9.6`, unaffected by the edge-tolerance addition. TheBloke- and
Qwen-official-style GPTQ/AWQ conversions of dense (non-MoE) models appear to
follow this uniform pattern; the "keep the first/last block at higher
precision" technique I'd hypothesized either isn't common in the
repos checked, or manifests differently (e.g. as a top-level `modules_to_not_convert`
naming a whole *submodule* rather than an edge *layer index* — which would
already render as its own named branch, not a numeric sibling, and so was
never in scope for this collapse logic regardless).

---

## What this changes about the fix's scope assessment

The original fix was motivated and justified by one live case (RWKV). This
report upgrades that to two independent live cases across genuinely
different architecture families (a linear-attention RNN vs. a GPTQ-quantized
MoE transformer) and one real disconfirmation of a plausible-sounding but
untested hypothesis. Net: **edge-outlier collapse is validated as a
recurring, real-world-relevant pattern, not a one-off accommodation for a
single model.** The `first_k_dense_replace` MoE shape in particular is worth
naming explicitly, since it's shared by an entire model family
(DeepSeek-V2/V2.5/V3, and MoE architectures that copy the same convention)
— every one of them will hit this exact `--tree` improvement.

**One boundary worth flagging for the future, not fixing now:** DeepSeek-V3
(unlike V2-Lite) uses `first_k_dense_replace=3` — three dense layers, not
one. `try_collapse_range` tolerates at most **one** outlier per edge by
design (see its doc comment), so a `first_k_dense_replace=3` model would
still refuse to collapse at all — correctly falling back to full expansion
rather than doing something silently wrong, but not benefiting from the
fix either. Raising the tolerance to "up to K outliers per edge" is a
natural, bounded extension if a real `--tree` user hits this — not
speculative scope creep, since the DeepSeek-V3 family is exactly this
shape — but it wasn't verified live in this session (DeepSeek-V3-class
checkpoints are 670B+ params / 160+ shards, too large for a quick
`--dtypes`/`--tree` round-trip) and is deliberately left as a documented,
not-yet-needed follow-up rather than spent unverified.

**Resolved in v0.12.0:** the tolerance was raised from exactly one outlier
per edge to `MAX_EDGE_OUTLIERS = 3` (`try_collapse_range`,
`src/bin/main.rs`), matching `first_k_dense_replace=3` exactly. Live
verification against a real DeepSeek-V3-class checkpoint remains
impractical for the same reason noted above — the change ships
unverified-but-bounded, covered by unit tests instead (a synthetic
3-leading-outlier fixture collapses; a 4-leading-outlier fixture correctly
refuses).

---

## Further validation sweep (same session, continued)

The user asked to keep checking a couple more models. Five more real repos,
chosen to stress two different axes — *is this a general MoE trait or
DeepSeek-specific?* and *does the boundary (edge-only, never the middle)
actually hold on a real non-edge case?*

**MoE lineage breadth (all negative — and that's the informative result):**

| Repo | Layers | Result |
|---|---|---|
| `Qwen/Qwen3-30B-A3B-GPTQ-Int4` | 48, 128 experts/layer, 74,739 tensors | `layers.[0..47]   (×48)` — collapses fully, no outlier |
| `shuyuej/OLMoE-1B-7B-0924-GPTQ` (AI2, unrelated lineage) | 16, 64 experts/layer | `layers.[0..15]   (×16)` — collapses fully |
| `Qwen/Qwen2-57B-A14B-Instruct-GPTQ-Int4` (older Qwen MoE gen) | 28, 64 experts/layer | `layers.[0..27]   (×28)` — collapses fully |
| `TechxGenus/DeepSeek-Coder-V2-Lite-Instruct-AWQ` (DeepSeek lineage, AWQ not GPTQ) | 27 | Reconfirms: layer 0 standalone, `[1..26]` — quant-method-independent |

Conclusion: `first_k_dense_replace` (a dense-then-MoE first layer) is a
**DeepSeek-specific** architectural choice, not a general MoE convention —
Qwen's and AI2's MoE families route every layer identically. The original
report's Case 1 generalizes to "the DeepSeek-V2/V2.5/V3 family and anything
that copies its convention," not "MoE models in general" — a materially
narrower and more precise claim than the first draft implied.

**Negative control for the edge-only boundary:** `ai21labs/Jamba-tiny-dev`
(hybrid Mamba + Attention). `--filter self_attn` shows attention layers only
at indices `4` and `12` of 16 — a *periodic*, non-edge pattern, the kind
`try_collapse_range`'s doc comment explicitly says is out of scope. `--tree`
correctly falls back to full expansion rather than forcing a false collapse.
Working as designed — but reading that fallback output closely surfaced a
second, independent bug (below).

---

## Addendum — a real bug found and fixed, same session

Reading the `Jamba-tiny-dev` fallback tree closely (16 uncollapsed numeric
siblings) showed them rendered in the order
`0, 1, 10, 11, 12, 13, 14, 15, 2, 3, 4, 5, 6, 7, 8, 9` — lexicographic string
order, not numeric. Root cause: `trie_to_tree`'s multi-child branch built its
`children: Vec<TreeNode>` directly from `node.children`'s
`BTreeMap<String, TrieNode>` iteration order, which sorts by string.
`try_collapse_range` already re-sorts numerically before checking
collapsibility, so this was invisible whenever a range collapsed (fully or
partially) — and invisible below 10 siblings, where string and numeric order
coincide. `Jamba-tiny-dev` is the first case in this whole investigation
with **both** ≥10 siblings **and** a full collapse failure at once, which is
exactly why five other real repos checked across two dogfooding sessions
never surfaced it.

**Fixed** in `trie_to_tree`: a purely-numeric-segmented sibling group is now
sorted by parsed index once, at tree-build time, before any collapse is
attempted — fixing the collapse-success path (already correct, now
redundant-but-harmless) and the collapse-failure path (the actual bug) at
one shared source instead of two independently-derived orderings. New
regression test `tree_children_sort_numerically_even_when_collapse_fails`
reproduces the exact `Jamba` shape (12 numeric siblings, two non-edge
indices structurally different) and was verified to fail on the pre-fix code
by temporarily reverting the fix and re-running it — the failure output
(`left: [0, 1, 10, 11, 2, 3, ...]`) reproduces the live bug byte-for-byte.
Live re-verified against the real repo after the fix:
`ai21labs/Jamba-tiny-dev`'s 16 layers now render `0, 1, 2, ..., 15`.
`RWKV/RWKV7-Goose-World-PTH` and `ModelCloud/DeepSeek-V2-Lite-gptq-4bit`
(both from the original report) were re-checked after the fix too, to make
sure the shared code path didn't regress either — both still collapse
identically to before.

---

## Net assessment

Seven real repos checked across two sessions: two confirmations of the
edge-outlier collapse (one at dramatic scale), four honest negatives that
sharpened the claim from "MoE models" to "the DeepSeek `first_k_dense_replace`
family specifically," one deliberate negative control that behaved exactly
as designed, and — as a direct side effect of reading that last one's output
carefully — one independent, real, now-fixed rendering bug with its own
regression test. The fix generalizes beyond its motivating case in a way
that's now backed by live evidence rather than architectural speculation,
and the investigation paid for itself twice over: once confirming the
feature, once finding a bug the feature work never would have surfaced on
its own. The `K > 1` boundary (DeepSeek-V3's `first_k_dense_replace=3`) was
resolved in v0.12.0 — see the addendum above.
