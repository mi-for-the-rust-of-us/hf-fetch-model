# hf-fm Dogfooding Note: `cache dedupe` Reclaims Bytes the Volume Never Shows

**Date:** November 1, 2026 | **hf-fm version:** 0.12.6 (binary `-V`) | **Target:** a patch after v0.12.6

---

## Context

The first real use of `cache dedupe` on the maintainer's Windows cache, the follow-up of the
[duplicates report](hf-fm-dogfooding-du-duplicates-cache-cleaning.md) (184 GiB of blob + snapshot copies in 23 repos,
measured 2026-10-30).

## What was seen

- **The reclaim worked.** An independent scan (Python, `os.stat` `st_ino`) finds 154.2 GiB of snapshot files that are
  now hard links to their blobs, and 0.84 GiB of copies left. The cache's unique bytes on C: are 608.55 GiB, exactly
  what `hf-fm du` reports ("By volume: C: 608.55 GiB · D: 525.44 MiB"). The v0.12.5-v0.12.6 accounting is right.
- **The volume did not show it.** C:'s free space was 868.0 GiB on 2026-10-31 08:29 and 867.2 GiB on 2026-11-01 after
  the reclaim. The maintainer reasonably asked where the space went.
- **Where it went: a build directory.** `hf-fetch-model/target/` had grown to 439 GiB (72.9 GiB written in the last
  30 hours, during the v0.12.5-v0.12.6 work). `cargo clean` removed 511,559 files, 439.0 GiB, in 231 s, and C:'s free
  space rose from 931,003,482,112 to 1,380,217,073,664 bytes (+449.2 GB, 1,285.4 GiB free).

The tool did nothing wrong. But a user who runs `cache dedupe`, then looks at Explorer, sees nothing happen, and
cannot tell whether the reclaim worked.

## Proposals

1. **Say where the bytes were freed.** After a reclaim, print the cache's volume and its free space before and after
   (for example `C: free <before> -> <after>`), or at least "reclaimed on C:" next to the figure. A reclaim the volume does not
   reflect, because something else wrote meanwhile, is then visible as such, not as a failed dedupe.
2. **The dry run re-lists pairs already proven distinct.** On `google/gemma-scope-2b-pt-transcoders`, three
   `params.npz` snapshot files match a blob's LENGTH but not its bytes ("no blob of its length holds the same bytes";
   144 MiB compared in 0.2 s). Every later `cache dedupe --dry-run` still reports "Up to 864.40 MiB in 3 files across
   1 repo". Two options: label such candidates "same length, not compared" in the dry run, or remember the verdict
   (keyed on the pair's sizes and mtimes) so the next dry run leaves them out. The 0.84 GiB above is these three files:
   the cache is in fact fully deduplicated.
3. **Optional, outside the cache:** a one-line hint in `du`'s footer when the cache's volume is nearly full, pointing at
   the other big consumers is out of scope for hf-fm; the build directory is cargo's. No proposal here, only the
   observation that the duplicates and the build directory were found by the same question ("where did the space go?").

## Commands, for the record

```
hf-fm cache dedupe --dry-run                                            # before: up to 864.40 MiB, 3 files, 1 repo
hf-fm cache dedupe google/gemma-scope-2b-pt-transcoders --verify --yes  # nothing reclaimed: 3 files left alone
cargo clean                                                             # in hf-fetch-model: 439.0 GiB
```

AI usage disclosure: this note was drafted with Claude Opus 5.5 during the askesis session of 2026-11-01, from the
measurements above (`hf-fm du` / `cache dedupe` 0.12.6, an independent Python scan, PowerShell `Get-PSDrive`).
