# hf-fm Dogfooding Report: `du` Counts the Windows Duplicates but Never Names Them

**Date:** October 30, 2026 | **hf-fm version:** 0.12.3 (binary `-V`; source at `5044f02`) | **Target:** the
release that takes [#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21)

---

## Context

Cleaning the maintainer's Windows cache (`%USERPROFILE%\.cache\huggingface\hub`), during an askesis session,
with `hf-fm du` as the instrument. The question was the ordinary one: what can go, and what does it free? `du --age`
gave 816.32 GiB in 76 repos. A per-repo review (which projects still reference each repo) proposed deleting about
58 GiB and moving about 200 GiB. The largest saving was found outside hf-fm: **184.1 GiB of the 816 are a second copy
of bytes already in the cache**. No hf-fm command reports that figure.

This report adds evidence to #21 (reclaiming the copies) and makes one claim #21 does not: **reporting the
duplicates needs none of #21's prerequisites**, and can ship before the reclaim command.

---

## Findings

### 1. `du` counts the duplicated bytes and never says they are duplicates (the main finding)

Since v0.12.2 (#16) every repo-level figure is bytes on disk, so the copies are **in** the totals: the 816.32 GiB
summary, each repo's `SIZE`, and `du <repo>`'s "total on disk". What `du` does not do is attribute them:

- **The summary (`hf-fm du`)** shows one size per repo. Nothing distinguishes 46.09 GiB of distinct content from
  23 GiB of content stored twice. A reader sorting by size to decide what to delete is looking at the right bytes and
  the wrong question.
- **The drill-down (`hf-fm du <repo>`)** shows the gap, and says it can be any of three things:

  ```
  23.68 GiB  listed above (88 files)
  46.09 GiB  total on disk

  Note: the repo holds more on disk than the files listed above: a second copy of each (as on Windows), blobs
  that no snapshot points at, or bookkeeping such as refs/ and hf-fm's header cache.
  ```

  (`bluelightai/clt-qwen3-0.6b-base-20k`.) The note is correct, but it leaves the attribution to the reader, one repo
  at a time, out of 76.
- **`--json`** has `total_bytes` and `listed_bytes` per repo (drill-down) but no duplicate field, and the summary's
  JSON has only `size`.

The user's own words, which are the finding in one line: *"duplicates obviously are disk usage (i.e. du)"*. The
tool measures them and should name them.

### 2. The duplicates, measured: 23 repos, 184.1 GiB, confirmed by content

An independent scan (Python, `os.walk` + `os.stat`; a blob counted as duplicated when a snapshot file of the same
size, > 1 MB, exists and is not the same file by `st_ino`):

| repo | duplicated |
|---|---|
| `bluelightai/clt-qwen3-1.7b-base-20k` | 38.30 GiB |
| `bluelightai/clt-qwen3-0.6b-base-20k` | 22.42 GiB |
| `mntss/transcoder-Llama-3.2-1B` | 16.13 GiB |
| `bluelightai-dev/clt-Qwen3-0.6B-Base-16k-test` | 15.60 GiB |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | 14.96 GiB |
| `NousResearch/Meta-Llama-3.1-8B` | 14.96 GiB |
| `meta-llama/Llama-3.2-3B` | 11.97 GiB |
| `bartowski/Mistral-7B-Instruct-v0.3-GGUF` | 9.69 GiB |
| `google/gemma-4-E2B-it` | 9.54 GiB |
| `microsoft/Phi-3.5-mini-instruct` | 7.12 GiB |
| 13 more | 23.4 GiB |
| **23 repos** | **184.1 GiB** (22.6 % of the cache) |

- **Same content, not only the same size:** `sha256sum` of the snapshot copy
  `Mistral-7B-Instruct-v0.3-IQ1_S.gguf` (1,615,319,264 bytes, 4.8 s) is `638ca17a…fa198`, the name of the blob of
  that size in `blobs/`.
- **Not hard links:** `fsutil hardlink list` on a snapshot file lists that one path only; PowerShell's `LinkType` is
  empty on all 146 snapshot files of three repos checked.
- **Not every repo:** `mntss/clt-gemma-2-2b-2.5M` (159.05 GiB, the largest) has 0 bytes in `blobs/` and 159.1 GiB in
  `snapshots/`: one copy, consistent with how the Python `huggingface_hub` writes when it cannot symlink (not
  checked in its source here). The duplicated layout is the one hf-fm's own source attributes to `hf-hub` on Windows
  (`cache.rs`, `RepoUsage::total_size`: "always for files `hf-hub` writes on Windows, which never tries a symlink
  there").

### 3. Reporting the duplicates does not need Windows hard-link recognition

#21 puts one constraint first: once hf-fm *creates* hard links, `du` must recognise them on Windows, which needs the
unstable `windows_by_handle`, an `unsafe` Win32 call, or the `same-file` crate. That constraint is real for the
reclaim, and it does not touch the report. The duplicates in this cache are **copies**, two distinct files, and are
recognisable with stable `std` alone:

- **By name and size:** a snapshot file whose size equals a blob's, in the same repo, where the snapshot's `refs/` and
  the file's LFS metadata (already fetched by `cache verify`) name that blob.
- **By content, on demand:** for LFS files the blob's name is the SHA-256 of its content (#21's own observation), so
  `--verify-duplicates` can hash the copy and compare it with the name, as `cache verify` already does against the Hub.

What breaks without hard-link recognition is only the *after*: once the reclaim has hard-linked a pointer, `du` would
count it twice again (`physical_id` returns `None` off Unix, `cache.rs:1256`). So the order is: report now, reclaim
together with recognition.

### 4. A consequence for anyone reclaiming by hand today

Because `physical_id` is `None` on Windows, a user who hard-links the copies with a script (the obvious workaround,
and what this session first proposed) frees 184 GiB on the volume while `hf-fm du` keeps reporting 816 GiB, and
`cache delete` keeps promising to free the double. The tool would then be wrong in the other direction. This is the
strongest argument for doing the reclaim inside hf-fm, together with recognition, and for not doing it by hand
before then.

### 5. `du` omits dataset repos: 34.5 GiB missing from the total

The cache directory holds 851 GiB (GNU `du -sh`); `hf-fm du` reports 816.32 GiB. The difference is three `datasets--`
repos, none of them listed:

| dataset repo | on disk |
|---|---|
| a private dataset repo of the maintainer's | 34.54 GiB (1,952 files, all in `snapshots/`, no blob copies) |
| `datasets--wikitext` | 7.5 MiB |
| `datasets--biglam--gutenberg-poetry-corpus` | 13 KiB |

`du --help` mentions no datasets, and the summary's "total" reads as the cache's. The roadmap already cites the
missing dataset scan as a gap of the Python tooling (`huggingface_hub` #2218); hf-fm has the same gap. Here it hid
the single largest dataset the maintainer owns, which is also a candidate for removal if its archive on `D:` covers it (to check).

### 6. `cache gc` cannot help with this kind of saving

`cache gc` selects whole models by age and size budget. In a cache where 22.6 % is duplication, its budget mode
would delete models to recover space that deduplication would recover without losing any. Until the reclaim exists,
`gc --dry-run` could at least print the duplicated bytes beside its proposal.

---

## Proposals

In the order they can ship:

1. **`du` names the duplicates (stable `std`, no new dependency).**
   - The summary gains a column, or a footer line: `184.10 GiB of 816.32 GiB are duplicated copies (23 repos);
     see #21`. A `DUP` column sorted beside `SIZE` would let the user sort by what can be reclaimed.
   - The drill-down replaces the three-way note with figures: `duplicated copies 23.68 GiB · orphan blobs 0 B ·
     bookkeeping 412 KiB`. The three causes the note lists are exactly the three numbers it can compute.
   - `--json`: `duplicated_bytes`, `orphan_blob_bytes`, `bookkeeping_bytes` per repo, and `duplicated_bytes` in the
     summary. Additive, so a patch.
   - Detection by name and size; content verification behind a flag, reusing `cache verify`'s hashing.
2. **`du` includes `datasets--` (and `spaces--`) repos**, with a `TYPE` column or a separate section, so the total is
   the cache's. Additive in text; the JSON gains a `repo_type`.
3. **`cache dedupe` (#21's proposal 2), with Windows hard-link recognition in the same release.**
   - `--dry-run` first (the default), printing what proposal 1 prints, per file.
   - Checks content (SHA-256 against the blob's name for LFS files; byte comparison for the small non-LFS ones, as
     #21 says), then replaces the copy with a hard link to the blob.
   - Recognition: of #21's three options, the `same-file` crate is the only one available now on stable; it is small
     and already reviewed by the ecosystem (it is what `walkdir` uses).
   - #21's open question, whether `huggingface_hub` tolerates a hard-linked pointer, can be checked on this machine:
     its `scan_cache_dir` and `try_to_load_from_cache` on a dedupe'd repo, before and after.
4. **Prevention (#21's proposal 1):** hf-fm's own writes try a hard link before copying. `hf-hub`'s writes stay
   copies; a post-download "link the copy" step in hf-fm's wrapper around `hf-hub` would cover them too, and would be
   worth a measurement (does every download path go through hf-fm's wrapper?).

**Acceptance, for 1 and 2:** on this cache, `hf-fm du` reports 184.1 GiB duplicated in 23 repos (± the > 1 MB
cut-off used here), lists the three dataset repos, and its total equals GNU `du -sh` of the cache (851 GiB). For 3:
after `cache dedupe`, the volume's free space grows by the reported figure, `hf-fm du`'s totals drop by the same
amount, `cache verify` passes on every touched repo, and `huggingface_hub` loads one of them.

---

## Impact

No data at risk: nothing here is a transfer or integrity defect. The cost is disk (184 GiB, a fifth of this cache)
and wrong decisions: sorted by `SIZE`, the cache invites deleting models that a reclaim would have kept, and a
hand-made reclaim today would leave `du` reporting the old figures. For hf-fm's positioning the finding is worth
more than the bytes: no other cache tool tells a Windows user that a fifth of their cache is stored twice, and hf-fm
is one release away from doing it.

---

## Addendum, 22:50: `cache delete` on real data (seven repos, 87.65 GiB)

On the maintainer's go, the seven repos no project references were deleted with `hf-fm cache delete <REPO_ID> --yes`,
one at a time, by **repo ID** (not by `du` index: indexes shift after each deletion, so a list of indexes taken from
one `du` would delete the wrong repos from the second call on). Each call was gated on its exit code and on the repo
directory being gone; the volume's free space was read before and after each call.

| repo | `du` size (bytes) | freed on the volume | rc |
|---|---|---|---|
| `bonginn/Llama-3-8B-w8-g128-awq_applied` | 16,077,841,817 | 16,077,864,960 | 0 |
| `anhbn/SeaLLMs-v3-7B-Chat-AWQ-INT8` | 5,582,372,482 | 5,582,397,440 | 0 |
| `cyankiwi/Qwen3-4B-Instruct-2507-AWQ-8bit` | 5,432,681,088 | 5,432,713,216 | 0 |
| `PruningVSQuantization/Llama-3.2-1B-Instruct-awq-bits8-seed0` | 2,488,911,409 | 2,488,930,304 | 0 |
| `jbloom/Gemma-2b-Residual-Stream-SAEs` | 268,642,918 | 268,660,736 | 0 |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | 32,130,274,803 | 32,130,310,144 | 0 |
| `NousResearch/Meta-Llama-3.1-8B` | 32,130,274,283 | 32,130,314,240 | 0 |

- **Exact.** Every deletion freed its `du` size plus 18-40 KB, the cluster slack of its files (logical sizes against
  allocated clusters). v0.12.2's "what `cache delete` frees is bytes on disk" holds on the Windows copy layout,
  including the five repos that held both blobs and copies.
- **Consistent afterwards:** `du` lists 69 repos (the seven gone, none new), its total falls 816.32 -> 728.67 GiB
  (exactly the sum, 94,110,998,800 bytes), no other repo's size changed, and C: gained 94,111,207,424 bytes.
- **Fast:** under 0.1 s per repo.
- **Two small asks:**
  1. **`--dry-run`** (or `cache delete A B C --dry-run`): print what would go and what it frees, without deleting.
     Here the check was done by hand with `du <repo> --json` before each call.
  2. **Several IDs in one call**, which also removes the index-shift trap above: resolve every argument first,
     then delete. With a numeric index, warn that indexes are those of the last `du`.

## What the session did instead

Nothing was moved or linked; the seven unreferenced repos were deleted (addendum above). The session proposed, for
the maintainer's decision: deleting the repos no project references (~58 GiB after deduplication; done), moving three large CLTs used only by `candle-mi` examples to `D:`
(~200 GiB), and deferring the 184 GiB to hf-fm's own reclaim, for finding 4's reason.

AI usage disclosure: this report was drafted with Claude Opus 5.5 during the askesis session of 2026-10-30. The
figures come from `hf-fm du` / `du <repo>` 0.12.3, `hf-fm du --json`, an independent Python scan, `sha256sum`,
`fsutil` and GNU `du` on the cache described; the source references are to `5044f02`.

---

## Addendum 2, 2026-10-31 15:13: a repo moved to another disk behind a junction (hf-fm 0.12.4)

**Why.** Before moving the large CLTs off C:, one small repo was moved first to see what every tool does. The safe way
to keep ONE cache while the bytes live elsewhere is a directory junction per repo: `models--gpt2` copied to
`D:\hf-cache\models--gpt2` (robocopy; 11 files, sha256 identical file for file), the original moved out of the cache
as a backup, and `mklink /J` left at the old path (no admin rights needed).

**Results.**

| tool | through the junction |
|---|---|
| `hf-fm du` (summary, `--json`) | identical to before: 525.44 MiB, 550,959,901 bytes, 7 files; the cache total unchanged (782,404,929,136 bytes) |
| `hf-fm du <index>`, `hf-fm cache path <index>` | identical; the path printed is the C: one, which resolves to D: |
| `hf-fm cache delete` (on a throwaway junctioned copy of `julien-c/dummy-unknown`) | **refuses**: "cache entry is a symlink; refusing to delete", exit 1; the junction and all 19 files on D: intact |
| `huggingface_hub` 1.19 (`scan_cache_dir`, `try_to_load_from_cache`, `hf_hub_download(local_files_only=True)`) | finds the repo, full size, files resolve to D: |

**Findings.**
1. **Legacy repo IDs are rejected.** `hf-fm du gpt2` and `hf-fm cache path gpt2`: '"gpt2" is not a valid repo ID
   (expected "org/model")', although the summary lists `gpt2` (and the Hub still serves org-less IDs: `gpt2`,
   `bert-base-uncased`, ...). Only the numeric index works.
2. **`status` takes no index:** `hf-fm status 60` answers "repository not found: 60", where `du` and `cache path`
   accept it.
3. **`du` counts a junctioned repo as cache usage on C:.** Right as cache usage, misleading for the question that
   motivated the move (what frees C:). A marker on repos whose directory is a junction or symlink, with the target's
   volume, and per-volume totals in the footer, would answer it.
4. **`cache delete` refuses junctions.** Safe (it never follows the link), but such a repo can then only be removed by
   hand. Proposal: recognise a junction explicitly; by default remove the link only and say where the bytes are;
   `--with-target` to remove both, after confirmation.
5. **A `cache move <repo> <dir>` command** would do this whole procedure: copy, verify by hash, junction, keep or drop
   the original. It is what the next step here (the 159 GiB `mntss/clt-gemma-2-2b-2.5M`) needs, and it composes with
   `cache dedupe` (the blob and its snapshot copy move together, so a hard link between them stays possible on D:).

**State left:** `gpt2` lives on D: behind the junction; the original is kept as a backup
(`%LOCALAPPDATA%\Temp\hfjunction\models--gpt2.bak`, 525 MiB) until the maintainer decides to keep or undo the move.
