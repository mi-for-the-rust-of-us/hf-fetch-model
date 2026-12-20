# hf-fm Dogfooding Report: unslothai/unsloth Issue-Tracker Scan

**Date:** August 29, 2026 | **hf-fm version:** 0.12.0 | **Target:** feature-gap discovery + candidate replies

---

## Context

Following the pattern established with [huggingface/candle](../issues/README.md) (a scan of an ecosystem repo's issue tracker for cases where `hf-fm`'s inspection features can help, and a rigorous dogfooding check for missing features), this session scanned [unslothai/unsloth](https://github.com/unslothai/unsloth/issues) — a fine-tuning/inference toolkit that downloads, quantizes, and serves the exact model formats (`.safetensors`, GGUF) `hf-fm` inspects.

**Method:** ~4,344 open+closed issues at time of scan. Ran ~20 targeted `gh api search/issues` queries (`state:open`, ranked by comment count) across keyword clusters matching hf-fm's actual surface area: `safetensors`, `disk space`, `checksum`, `resume download`, `xet`, `snapshot_download`/`hf_hub_download`, `corrupted`, `re-download`, `tensor shape`/`missing tensor`/`invalid tensor`, `size mismatch`, `does not fit` + GPU, `model card`. Every candidate with plausible hf-fm relevance was read in full (not just the search snippet) before triage.

## Triage summary

| # | Title | Verdict |
|---|---|---|
| [#6071](https://github.com/unslothai/unsloth/issues/6071) | Qwen3.5/3.6 GGUF export "truncates" trailing SSM tensors | **Actionable.** Remote `hf-fm inspect` against all 4 cited repo/quant pairs shows every file structurally complete; the "missing" tensor is explained by `full_attention_interval` layer interleaving (verified) or the MTP NextN head (verified). Draft reply: [unsloth-6071-p1.md](../issues/unsloth-6071-p1.md) (posted; see *Outcome*). |
| [#9094](https://github.com/unslothai/unsloth/issues/9094) | Studio: cached Qwen3.5-9B re-downloaded, stalls on Xet, fails after 14 min | Relevant but **not independently verifiable** — we did not find Studio's downloader code, so this can only be a hedged hypothesis (see below), not a verified finding like #6071. Not drafted as a reply. |
| [#3124](https://github.com/unslothai/unsloth/issues/3124) | gpt-oss-20b GGUF "invalid ggml type 39" | Checked with `hf-fm inspect`: tensor genuinely is `MXFP4` (valid dtype), corroborating the community's own diagnosis (old `llama.cpp` build predating MXFP4 support). Already resolved in-thread by the maintainer and community — posting would be redundant. |
| [#8513](https://github.com/unslothai/unsloth/issues/8513) | MiniMax-M3 GGUF missing indexer keys | OP already did thorough first-party diagnosis (checked metadata keys and tensor names directly). No verifiable gap for hf-fm to fill. |
| GPU/VRAM-fit cluster (#9033, #8178, #8872, #9801, #8497, #9550, #3411, #9861) | Studio's live memory planner during training/inference (KV cache, offload, multi-GPU) | Different problem domain from `hf-fm inspect --check-gpu`, which is a static pre-download estimate from tensor headers alone. Not a clean match. |

## Feature-gap finding: none this round

This is the honest result, not a hedge: across the strongest candidate (#6071), `hf-fm inspect`'s existing remote-GGUF path (shipped v0.11.2) was **sufficient as-is** — no new flag, no new subcommand, nothing missing was needed to fully verify or refute the report. That is itself useful signal: the GGUF header-only inspection investment (metadata KV table + per-tensor dtype/shape via range requests, no weight download even on a 20+ GiB file) earns its keep on exactly the kind of "is this GGUF actually broken or not" question this ecosystem asks often.

One soft observation, not rising to a proposed feature: `full_attention_interval`-style "why does layer N look different from layer N-1" reasoning was done by hand (grep across the raw tensor listing). If this pattern recurs across future issue scans, a `hf-fm inspect --by-block` or per-layer diff-of-tensor-sets view might be worth it — but one data point isn't enough to justify it, so no roadmap entry was added.

## Xet-stall hypothesis for #9094 (unverified, not posted)

`#9094`'s log shows a Xet download that stalls, gets killed, and falls back to HTTP, which itself then fails partway (`peer closed connection ... received 913201896 bytes, expected 5335092639`), followed by "Unsafe partial ... forcing a clean HTTP re-download instead of an unsafe resume." This is consistent with — but not proof of — the exact failure class documented in `hf-fm`'s own [Xet range-bound URL finding](../../src/http_range.rs): Xet's CAS bridge signs each CDN URL for the *exact* `Range` header of the request that minted it (`"ByteRange": {"ExpectedHeader": "bytes=0-0"}`), so a cached/reused CDN URL served with a different range fails. `hf-fm` had to fix this itself in v0.11.0 (chunked downloads now re-resolve through `/resolve` per range request rather than reusing a stored CDN URL).

This is flagged here, not drafted as a GitHub reply, because we did not find Unsloth Studio's downloader code — there was no way to confirm the CDN-URL-reuse hypothesis against their actual code the way #6071 was confirmed against a public GGUF file. Posting an unverified guess about someone else's private codebase falls below this project's bar for issue replies (see [docs/issues/README.md](../issues/README.md)'s flagging practice). If useful, this note is here for a future session that gets more evidence (e.g., an OP who shares more of Studio's download logs).

## Outcome

[#6071](https://github.com/unslothai/unsloth/issues/6071): three replies were posted ([p1](../issues/unsloth-6071-p1.md), [p2](../issues/unsloth-6071-p2.md), [p3](../issues/unsloth-6071-p3.md)). p3 bisected the report to a stale `llama.cpp` build (fixed in `b9180`, 2026-05-16) and corrected p2's framing. The issue was closed as completed on 2026-09-15, adopting the findings. #9094's hypothesis stays unposted.
