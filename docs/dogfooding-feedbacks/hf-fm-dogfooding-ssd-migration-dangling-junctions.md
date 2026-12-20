# hf-fm Dogfooding Note: a Disk Swap Behind Two Junctions (`du` Hides Dangling Links)

**Date:** December 5, 2026 | **hf-fm version:** 0.13.0 (binary `--version`) | **Target:** a patch after v0.13.0

---

## Context

Two repos live outside the cache behind directory junctions, the setup of
[Addendum 2 of the duplicates report](hf-fm-dogfooding-du-duplicates-cache-cleaning.md#addendum-2-2026-10-31-1513-a-repo-moved-to-another-disk-behind-a-junction-hf-fm-0124):
`models--gpt2` and `models--mntss--clt-gemma-2-2b-2.5M` (159 GiB), both pointing into `D:\hf-cache\`. On 2026-12-05 the
disk holding D: (Intel 660p 1 TB) was replaced by a new one (Samsung 990 EVO Plus 4 TB). The board has two M.2
slots, both used, so the new disk REPLACES the old one, and the old one becomes a cold backup in a USB case.

Procedure: the new disk was formatted as E: (in the USB case), `D:\hf-cache` was copied to `E:\hf-cache` with robocopy
(65 files, 171,331,482,307 bytes) and checked file by file with SHA-256 (0 different), the disks were swapped, the
new disk was re-lettered E: -> D:, and the junctions resolved again without being touched.

## What was seen

1. **With D: missing, `du` drops the junctioned repos without a word.** After the swap, before the re-lettering, the
   new disk was E: and D: did not exist, so both junctions were dangling. `hf-fm du` exited 0 and listed **71 repos,
   459.29 GiB**. Once D: was back it listed **73 repos, 618.86 GiB**, the two repos at `#1` and `#60` with their
   `→ D:\hf-cache\...` targets. Nothing in the first output says that two cache entries exist and cannot be read: a
   user would conclude that `gpt2` and the 159 GiB CLT were never downloaded, or that something deleted them.
2. **The junction stores a drive letter, so the move depends on that letter.** The re-lettering had to happen BEFORE
   the old disk was plugged back in (in its USB case). Otherwise the old disk takes D: back, both junctions resolve
   again, silently, to the OLD copy, and every check (`du`, `cache path`, a model load) passes on the wrong bytes. Here
   it was caught by a written procedure. Nothing in hf-fm would have flagged it.
3. **There is no way to re-point a link at a copy already in place.** `cache move <repo> <DIR>` moves a repo that has
   been moved before to a new `<DIR>` by copying it again (159 GiB here), and it needs a readable source. Had the new
   disk had to stay E:, the two junctions would have had to be rebuilt by hand (`mklink /J`), and the copy checked with
   our own script.
4. **An OS-level copy drops hard links.** robocopy (like Explorer, `cp`, `rsync` without `-H`) copies a hard link as two
   files. A repo `cache dedupe`'d before a disk copy is inflated again on the new disk. Here neither moved repo had
   duplicates, so nothing grew, but nothing warns about it either.

## What worked well

- **`du` now marks a junctioned repo with its target** (`→ D:\hf-cache\models--gpt2`). Addendum 2's finding 3 asked for
  this, and today it turned the check after the swap into reading one line per repo.
- **Legacy repo IDs are accepted** (`hf-fm cache verify gpt2`, Addendum 2's finding 1).
- **`cache verify` closed the migration on its own**, without any journal or state of hf-fm's to restore:
  `gpt2` 1 SHA256 OK (`model.safetensors`), 0 mismatch; `mntss/clt-gemma-2-2b-2.5M` **52 SHA256 OK, 0 mismatch**, 159 GiB
  in 170 s (~1 GB/s) from the new disk. Because the cache is only files plus links, the files plus their LFS hashes are
  the whole truth, and that is what made this check easy.
- **The "missing" lines are honest**: `cache verify` lists the repo's files that were never downloaded (gpt2's
  `pytorch_model.bin`, `tf_model.h5`, `onnx/...`; the CLT's 27 `features/` files) as `MISSING`, separate from mismatches,
  and still exits 0. One possible wording improvement: "not cached" says that a file was never fetched, where "MISSING"
  can read as "lost".

## Proposals

1. **Report dangling links in `du`.** List a cache entry whose link does not resolve as a row, e.g.
   `gpt2  —  → D:\hf-cache\models--gpt2  TARGET MISSING`, and add one footer line ("2 repos behind links that do not
   resolve; their bytes are not counted"). A `--strict` mode, or the same check in `status`, could exit non-zero for
   scripts. The detection has to read the link's target and test THAT path: on Windows, PowerShell's `Test-Path` returns
   True for a dangling junction (it tests the reparse point, not its target), and only listing the directory fails
   ("Could not find a part of the path"). A Rust `Path::exists()` on the link follows it and is fine. A
   `symlink_metadata`-only check would repeat PowerShell's mistake.
2. **`cache move --relink <repo> <DIR>` (or `cache relink`): adopt a copy already in place.** Check `<DIR>/<folder>`
   (tree identical to what the cache entry should hold, each LFS file's SHA-256 against the Hub, as `verify` does), then
   replace the link, without copying. This covers a disk swap, a re-lettering, and a copy made by other means (robocopy,
   a backup restore). It must work when the old target is gone, which is exactly the dangling case.
3. **Consider volume-GUID targets** (`\\?\Volume{...}\hf-cache\...`) for the junctions `cache move` creates, so that a
   moved repo follows its disk and not its letter. That would have made the re-lettering unnecessary AND ruled out the
   "old disk takes the letter back" trap in finding 2. To check first: that `huggingface_hub` (Python), `hf-hub` (Rust)
   and Windows itself resolve such a junction target the same way, and that `du` can still print a readable target
   (map the GUID back to its current letter for display).
4. **Document, at `cache move` and `cache dedupe`, what an outside copy does**: it turns the hard links into copies
   (re-inflating a dedupe'd repo), and it leaves the junctions pointing at the old letter. A one-paragraph "moving the
   disk itself" section would have replaced this session's written procedure.

## Commands, for the record

```
hf-fm du                                        # D: absent: 71 repos, 459.29 GiB, rc 0, no warning
# (re-lettering E: -> D: in an elevated PowerShell, by disk model + volume label)
hf-fm du                                        # 73 repos, 618.86 GiB; #1 and #60 show → D:\hf-cache\...
hf-fm cache verify gpt2                         # 1 SHA256 OK, 0 mismatch, 15 skipped, 10 missing
hf-fm cache verify mntss/clt-gemma-2-2b-2.5M    # 52 SHA256 OK, 0 mismatch, 2 skipped, 27 missing; 170 s
```

AI usage disclosure: this note was drafted with Claude Opus 5.5 during the askesis session of 2026-12-05, from the
measurements above (`hf-fm du` / `cache verify` 0.13.0, robocopy logs, a SHA-256 comparison script, PowerShell
`Get-Volume` / `Test-Path` / `Get-ChildItem`).
