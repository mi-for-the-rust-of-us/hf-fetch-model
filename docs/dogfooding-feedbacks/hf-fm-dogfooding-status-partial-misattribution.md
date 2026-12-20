# hf-fm Dogfooding Report: `status` Misattributes Partial Size + Over-reports Partial

**Date:** June 10, 2026 | **hf-fm version:** 0.10.4 (binary `-V` and source) | **Target:** v0.10.5

---

## Context

While downloading `microsoft/Phi-3.5-mini-instruct` (`--preset safetensors`, two
LFS shards of 4.63 + 2.49 GiB) for a candle-mi longrope validation, I ran
`hf-fm status microsoft/Phi-3.5-mini-instruct` mid-download to check progress.
The per-file table was clearly wrong, and disagreed with `du`.

---

## Symptom

`hf-fm status <repo>` printed, for **every** not-yet-finalized file, the same
"downloaded" size — `2.49 GiB` — regardless of the file's real size:

```
configuration_phi3.py              2.49 GiB / 10.9 KiB    PARTIAL
data_summary_card.md               2.49 GiB / 4.1 KiB     PARTIAL
model-00001-of-00002.safetensors   2.49 GiB / 4.63 GiB    PARTIAL
model-00002-of-00002.safetensors   2.49 GiB / 2.49 GiB    PARTIAL
tokenizer.model                    2.49 GiB / 488.0 KiB   PARTIAL
...
7/20 complete, 13 partial, 0 missing
```

Two things are obviously wrong:
- A 4.1 KiB `data_summary_card.md` cannot have **2.49 GiB** downloaded.
- `data_summary_card.md`, `modeling_phi3.py`, `sample_finetune.py` are **excluded
  by the `safetensors` preset** — they should never be `PARTIAL`.

Meanwhile `du` on the repo reported a truthful ~7.2 GiB on disk; the per-file
numbers in `status` did not even sum to that.

---

## Root Cause

Partial detection in [`repo_status`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.4/src/cache.rs) is **repo-level, not
per-file**. For a remote file absent from the snapshot dir (`cache.rs:502-508`):

```rust
} else if has_any_partial {                              // true if ANY *.chunked.part exists
    let part_size = find_partial_blob_size(&blobs_dir);  // size of the FIRST chunk found
    FileStatus::Partial { local_size: part_size, expected_size }
}
```

[`find_partial_blob_size`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.4/src/cache.rs) (`cache.rs:719`) *"returns the size
of the **first** `.chunked.part` file found"* — it `read_dir`s the blobs directory
and returns on the first match, with **no mapping to a specific file**.
[`has_partial_blob`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.4/src/cache.rs) (`cache.rs:714`) says so in its own doc:
*"it cannot map a specific filename to its blob without full LFS metadata, so it
checks for any `.chunked.part` file. A `true` result means **some** file in the
repo has a partial download."*

That single repo-level value produces **two distinct defects:**

### ① Wrong per-file `local_size` (the displayed "2.49 GiB")
Every absent file is assigned `local_size = ` the *first* chunk's size, so the
`{:>10} /` column in [`run_status`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.4/src/bin/main.rs) (`bin/main.rs:6611`)
shows the same figure for every row. There is no per-file attribution.

### ② Over-broad `PARTIAL` classification
The `else if has_any_partial` arm sits **before** the `Excluded` and `Missing`
arms (`cache.rs:509-517`). So while *any* download is in flight, **every** absent
file is reported `Partial` — including preset-excluded files and genuinely-missing
ones. This also inflates [`partial_count`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.4/src/cache.rs) (`cache.rs:376`).

---

## Why the chunk *can* be mapped per-file (the fix is feasible — and the data is already there)

Two facts make the per-file mapping straightforward, with **no new plumbing**:

1. The chunk temp files are named **per file, by the file's sha256/LFS oid**:
   [`download_chunked`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.4/src/chunked.rs) (`chunked.rs:360`) writes to
   `temp_blob_path(repo_dir, range_info.etag)` → `blobs/<etag>.chunked.part`.  For
   the LFS files that take the chunked path, that etag *is* the content sha256 —
   verified from the actual temp files on disk, whose names are the 64-hex oids
   (e.g. `41246eed…344.chunked.part`).
2. `repo_status` already has each file's sha256. The remote list it iterates
   (`remote_files = repo::list_repo_files_with_metadata(...)`, `cache.rs:454`) is
   `Vec<`[`RepoFile`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/v0.10.4/src/repo.rs)`>` (`repo.rs:16`), and `RepoFile` carries
   `pub sha256: Option<String>` (`repo.rs:22`).

So `status` already has, per file, exactly the key needed to find that file's own
chunk — it just isn't using it.

### Recommended fix
In `repo_status`, replace the repo-level `has_any_partial` / `find_partial_blob_size`
fallback with a **per-file** lookup keyed on `RepoFile.sha256`:

1. For each absent remote file with a known sha256, check **its own**
   `blobs/<sha256>.chunked.part`; if present, build
   `Partial { local_size = that chunk's size, expected_size }`.
2. If the file has **no** chunk of its own (or no sha256), fall through to the
   existing `Excluded` (preset) / `Missing` arms — so excluded/missing files are
   no longer swallowed by the partial short-circuit.

This fixes the size **and** the classification, and lets `find_partial_blob_size`
/ the repo-level `has_any_partial` short-circuit be retired from this path (note
`has_partial_blob` is also used by `repo_has_partial` at `cache.rs:632` — leave
that repo-level helper in place).

---

## Impact

Mostly cosmetic for `status` output, but defect ② means anything keying off
`partial_count()` / `has_partial` during an active download sees inflated partials
— e.g. the `du` GC's protection of *"active partial downloads"*
(`bin/main.rs:531-532`) would treat preset-excluded and missing files as active
partials. No data loss; the download itself finalized correctly (exit 0, all
shards verified), so this is a reporting bug, not a transfer bug.

---

## Repro

```
hf-fm <large-LFS-repo> --preset safetensors      # start; let a *.chunked.part exist
hf-fm status <large-LFS-repo>                     # mid-download, in another shell
# → every absent file shows the same multi-GiB "downloaded" size,
#   and preset-excluded files show PARTIAL instead of excluded
```
