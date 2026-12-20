# hf-fm Dogfooding Report: GGUF Errors Labelled "safetensors", a Wall-Clock Download Timeout, `du` Undercounting on Windows, and the anamnesis 0.7.10 Bump

**Date:** October 1, 2026 | **hf-fm version:** 0.12.1 (binary `-V`; `Cargo.toml` pins anamnesis `0.7.8`) | **Target:** the release that adopts anamnesis 0.7.10

---

## Context

Answering whether an `NVFP4` build of `zed-industries/zeta-2` exists, I pointed
`hf-fm inspect` at `distaste447/zeta-2.1-NVFP-GGUF`. anamnesis refused the file
(`ggml_type` 40 was unknown to it), which became
[anamnesis issue #15](https://github.com/mi-for-the-rust-of-us/anamnesis/issues/15)
and anamnesis Phase 7.10 (`NVFP4`, `Q1_0`, `Q2_0`, shipping as v0.7.10).

Three things on the hf-fm side surfaced along the way, plus the work the
anamnesis bump will need. None of them is a crash; all are about what the user
is told, and one (section 3) is a disk-usage total that leaves out 189 GiB of this cache.

---

## 1. GGUF and NPZ failures are reported as "safetensors header error"

### Symptom

```
$ hf-fm inspect distaste447/zeta-2.1-NVFP-GGUF zeta-2.1-NVFP4.gguf
error: safetensors header error for zeta-2.1-NVFP4.gguf: failed to parse GGUF: unsupported format `GGUF`: unknown ggml_type discriminant 40
```

The file is a `GGUF`; nothing about it is a safetensors header. The inner
message is right, but the prefix sends a reader looking in the wrong place. For
comparison, `amn inspect` on the same file prints only
`error: unsupported format GGUF: unknown ggml_type discriminant 40`.

### Root cause

There is one error variant for every format's header:

```rust
// src/error.rs:118
#[error("safetensors header error for {filename}: {reason}")]
SafetensorsHeader { filename: String, reason: String },
```

and `src/inspect.rs` reuses it for the other formats, for instance
`anamnesis::parse_gguf(&cached_path).map_err(|e| FetchError::SafetensorsHeader { .. })`
at `:714`, the remote `GGUF` path at `:891`, and `anamnesis::inspect_npz(..)` at
`:950`. The doc comments say so too ("Returns `FetchError::SafetensorsHeader` if
anamnesis rejects the GGUF ...", `:694`).

### Suggested fix

- **Smallest:** make the message format-neutral, for example
  `#[error("{format} header error for {filename}: {reason}")]` with a `format`
  field filled at each call site, or simply `"header error for {filename}: ..."`.
  Display-only, but it still leaves the variant's *name* misleading for library
  callers who match on it.
- **Cleaner:** a format-neutral variant (`FetchError::Header { format, filename,
  reason }`) used by every format, keeping `SafetensorsHeader` for safetensors
  only (or deprecating it). `FetchError` is `#[non_exhaustive]`
  (`src/error.rs:12`), so adding the variant is not a breaking change.
- Either way, add one test per format asserting the rendered message names the
  right format, so a new format cannot inherit the safetensors label silently.

**Resolved in v0.14.2:** the smallest fix. The message is now
`failed to inspect <file>: <reason>`, the reason naming the format, and the
variant keeps its name; `parse_errors_name_their_own_format`
(`src/inspect.rs`) checks `.gguf`, `.npz` and `.pth`. The format-neutral
variant was not added: the reason already carries the format.

---

## 2. The per-file timeout caps *duration*, so large files fail mid-transfer

### Symptom

```
$ hf-fm download-file distaste447/zeta-2.1-NVFP-GGUF zeta-2.1-NVFP4.gguf \
    --revision 3cb915940e83fede1fb4e961df81d901acd71773 --flat --output-dir <dir>
[hf-fm] zeta-2.1-NVFP4.gguf: 1.91 GiB/5.18 GiB (36%)
[hf-fm] zeta-2.1-NVFP4.gguf: 1.95 GiB/5.18 GiB (37%)
error: timeout downloading zeta-2.1-NVFP4.gguf after 300s
```

Bytes were flowing the whole time (about 6.6 MiB/s on 8 connections); the
download was not stalled, it was just longer than 300 seconds.

### Root cause

`DEFAULT_TIMEOUT_PER_FILE = Duration::from_secs(300)` (`src/download.rs:28`)
bounds the file's *total* duration. The `--timeout-per-file-secs` help text
already explains the arithmetic ("at 10 MiB/s effective throughput the default
300 s caps progress at roughly 3 GiB. Try 1800 for files in the 5-15 GiB range"),
so the limit is documented; it is the default and the failure message that bite.

### What went right

Re-running with `--timeout-per-file-secs 2400` **resumed** from the
`.chunked.part` / `.chunked.part.state` pair (the state file records per-chunk
progress for the 8 connections) and finished; the result's SHA-256 matched the
Hub's content hash. The resume is excellent. The user just is not told it exists.

### Suggested fixes, smallest first

1. **Say what to do.** On this timeout, print that the partial download is kept
   and resumable, and suggest `--timeout-per-file-secs` with a value derived from
   the observed rate and the remaining bytes (here: ~3.2 GiB left at ~6.6 MiB/s
   is about 500 s more).
2. **Time out on stalls, not on duration.** Reset the clock whenever bytes
   arrive (an idle timeout), and keep a duration cap only as an explicit opt-in
   (`--timeout-total-secs` already exists for that).
3. Or, if a duration cap must stay the default, size it from the file's known
   length and a conservative floor rate rather than a constant 300 s.

---

## 3. `hf-fm du` does not count `blobs/`: 189 GiB missing from this cache's total

**Filed as [hf-fetch-model #16](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/16)** (archived in `docs/issues/hf-fetch-model-16-p1.md`). Note that `cache delete` removes the whole repo directory, so it *frees* the blobs too; only the size it reports is wrong.

### Symptom

After the download above, two answers disagree about the same repo:

```
$ hf-fm du distaste447/zeta-2.1-NVFP-GGUF
    #        SIZE  FILE
    1    5.18 GiB  zeta-2.1-NVFP4.gguf
    5.18 GiB  total (1 file)

$ du -sh ~/.cache/huggingface/hub/models--distaste447--zeta-2.1-NVFP-GGUF
11G
```

`du --tree` and `du --json` give the same 5.18 GiB (`"size": 5561543232`), so
the three outputs share one accounting.

### Root cause

`du` sums the files under `snapshots/` and ignores `blobs/`. On this Windows
machine no snapshot file is a link: a scan of the whole cache found **933
snapshot files, every one a full copy** (neither symlink nor hard link;
`fsutil hardlink list` prints a single path for each). For zeta, the
content-addressed blob (`blobs/e853bfbc...`, 5.18 GiB) and the snapshot copy
(5.18 GiB) are both on disk, 10.36 GiB in all, and `du` reports one of them.

Across the whole cache (76 repos, measured 2026-10-01):

| | GiB |
|---|---:|
| snapshot files (what `du` reports as its total) | 636.16 |
| `blobs/` (not counted) | 189.25 |
| **real bytes on disk** | **825.41** |

So the footer's claim, *"The total above still reflects real bytes on disk
across every cached file"*, is off by 189 GiB (23 %) here. Per repo the error
runs from nothing (snapshot files with no blob behind them) to 2x (files kept
as blob + copy, as the chunked downloader left zeta).

(`--flat --output-dir` adds a third copy outside the cache, which `du` cannot
know about; that one is the user's choice and is fine.)

### Why it matters

`du` is the command a user runs to decide what to delete, and `cache gc` with a
size budget presumably uses the same accounting, in which case it frees less
than it thinks it needs to. The error is always in the direction that makes the
cache look smaller than it is.

### Suggested fixes

1. **Count bytes on disk:** every regular file under `blobs/` and `snapshots/`,
   each physical file once (a snapshot entry that is a symlink or hard link to a
   blob adds nothing). On Unix, where snapshots are symlinks, totals are
   unchanged. Then make the footer's "real bytes on disk" true, or reword it.
2. **Stop storing two copies:** when symlinks are unavailable, hard-link the
   snapshot entry to the blob (NTFS supports hard links without developer
   mode), falling back to a copy only if that fails; or delete the blob once
   the snapshot copy is verified. Either halves the footprint of every future
   download on Windows.
3. **Reclaim the existing duplicates:** a `cache` subcommand (or a `gc` option)
   that replaces a snapshot copy with a hard link to its blob after checking
   they are byte-identical, which would recover most of the 189 GiB above.
4. Make `gc --size` budget against the corrected figure, and add a test that
   builds a cache with a blob plus a snapshot copy and checks `du`'s total.

---

## 4. Adopting anamnesis 0.7.10

hf-fm pins anamnesis `0.7.8`. Bumping to `0.7.10` (once published) changes what
`hf-fm inspect` can read and report:

- **`GGUF` `NVFP4` / `Q1_0` / `Q2_0` (`ggml_type` 40, 41, 42) parse.** The
  `zeta-2.1-NVFP-GGUF` command above should then succeed; `amn inspect` on the
  file reports 740 tensors, 5.17 GB, `Dtypes: NVFP4, F32, BF16`.
- **`NVFP4`'s per-tensor `<stem>.scale` is folded into the weight** by
  anamnesis's `remember` / `convert`, and those scale tensors are left out of the
  output, so `GgufInspectInfo::dequantized_size` no longer counts them. Any hf-fm
  output that echoes a tensor count or a dequantised size for an `NVFP4` file
  will move accordingly.
- **safetensors scale-named parameters are no longer dropped.** anamnesis used to
  treat any `*_scale` tensor as a quantisation companion; a plain model's own
  `logit_scale` (SigLIP, CLIP) or `layer_scale` vanished from `remember` output
  and from `dequantized_size`. Repos like `google/siglip-base-patch16-224` will
  report a slightly larger dequantised size after the bump. That is the fix,
  not a regression.
- **NVIDIA ModelOpt `NVFP4` safetensors** (`nvidia/Llama-3.1-8B-Instruct-FP4`
  and similar) were reported by anamnesis as "Fine-grained FP8" with half the
  true size; 0.7.10 recognises them as the new `QuantScheme::Nvfp4`. hf-fm does
  not match on the variants: it stores the scheme's `Display` string
  (`src/inspect.rs:488`), so after the bump it will print "NVIDIA NVFP4
  (ModelOpt), not yet supported" with no code change. (The field's doc at
  `src/inspect.rs:151` gives `"FineGrainedFp8"` and `"Bnb4"` as examples, which
  are the `Debug` names, not the `Display` strings it actually stores; worth a
  one-line correction while there.)
- `ConvertStats` gains `folded_scales`; worth surfacing if hf-fm prints convert
  statistics.

**Suggested checks when bumping:** re-run `hf-fm inspect` on
`distaste447/zeta-2.1-NVFP-GGUF` (header only), on
`google/siglip-base-patch16-224`, and on `nvidia/Llama-3.1-8B-Instruct-FP4`, and
compare against `amn inspect` on the same files.
