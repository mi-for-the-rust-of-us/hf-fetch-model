# Replace the disk your moved models live on

*Repos moved with `cache move` live on another disk behind links. Swap that disk for a new one, and have every link lead to the new copy, checked, without copying anything twice.*

*~1,620 words · about 6 min read*

<!-- Last updated: 2026-12-07, hf-fm v0.14.0 -->

<!--
STYLE CONVENTIONS for editing this tutorial — keep growth consistent.

1. Tone: match the FAQ and the other tutorials. Conversational, address
   the reader as "you", short paragraphs over bullet lists where prose
   works.
2. Reproducibility: the cache is machine-local, so output blocks come from
   two capture sessions on the same machine, both on 2026-12-07 with hf-fm
   0.14.0.
   a) The maintainer's real cache (73 repos, 624 GiB), whose gpt2 and
      mntss/clt-gemma-2-2b-2.5M sit behind junctions into D:\hf-cache: moved
      there with cache move 0.13.0, and carried across the disk swap of
      2026-12-05 by robocopy and a re-lettering. Captured from the 0.14.0
      binary installed from the tagged commit, by a pwsh script that piped
      each command into a file: the junction listing before and after, the
      CLT relink dry run and real run, the second relink of gpt2, and
      cache verify gpt2. gpt2 had been relinked interactively minutes
      before, which is why the first listing shows it already naming the
      volume. pwsh decoded the piped UTF-8 as the OEM codepage; the verify
      block's `—` and `✓` markers are restored. The real run's piped output
      had one more line, "Hashing 0 B in 0 files against their SHA-256
      names", which a terminal does not print (it draws a progress bar
      there, cleared before "Swapping the link.") and which piped output no
      longer prints after 0.14.0; it is left out.
   b) A throwaway cache (HF_HOME=D:\hf-fm-e2e-cache): julien-c/dummy-unknown
      moved to D:\hf-fm-e2e-old, copied with robocopy to D:\hf-fm-e2e-new,
      and the old folder renamed away, one volume standing in for two disks;
      a --release build of v0.14.0. The du block, the relink dry run, its
      result and the refusal are the same captures as the CLI reference's
      "Moving the disk itself".
   The 2026-12-05 figures (robocopy's byte count, du's 71 repos with D:
   absent, the CLT's verify in 170 s) are quoted from that day's
   dogfooding note, taken with hf-fm 0.13.0.
3. Safety: the real cache is only relinked, never deleted from. Keep it so.
4. Output blocks: paste exact output, do not paraphrase. Trim only when a
   block runs longer than ~20 lines and the trimmed lines are
   representative repetition (note the trim with `…`).
5. Length budget: under 300 lines total, including embedded outputs.
   Update the word count + reading-time line at the top whenever the
   prose changes non-trivially (250 wpm).
6. Word count = total words in this file excluding code blocks and
   HTML comments. Reading time = word count / 250, rounded to the
   nearest minute, minimum 1.
-->

The [cache tutorial](clean-up-before-your-disk-fills.md) ends with `cache move`: a repo too big for `C:` goes to another disk, and a link takes its place in the cache. This one starts on the day that other disk has to go, because it is full, failing, or simply too small. It follows a real swap: on 2026-12-05 the disk behind this machine's `D:` was replaced by a larger one, with two moved repos on it, `gpt2` and the 159 GiB `mntss/clt-gemma-2-2b-2.5M`. That day it took hf-fm 0.13.0, a written procedure and a checksum script. Since 0.14.0 hf-fm does the checking itself, a few commands per repo. The commands are Windows ones; Linux and macOS differ where noted. If an output looks different from yours, please open an issue on [GitHub](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues).

## Contents

- [What follows the bytes, and what does not](#what-follows-the-bytes-and-what-does-not)
- [Step 1: write the old links by volume](#step-1-write-the-old-links-by-volume)
- [Step 2: copy the disk](#step-2-copy-the-disk)
- [Step 3: swap the disks, and look](#step-3-swap-the-disks-and-look)
- [Step 4: point each link at the new copy](#step-4-point-each-link-at-the-new-copy)
- [Step 5: check, and take the hard links back](#step-5-check-and-take-the-hard-links-back)
- [What you've learned](#what-youve-learned)

## What follows the bytes, and what does not

Copying a disk, with robocopy, Explorer, `cp`, `rsync` or a backup restore, moves the files. Two things stay behind. The links in the cache still lead to the old disk. And the copy turns each hard link into two files (except with `cp -a`, `rsync -H` and other tools that keep them), so a repo `cache dedupe` had deduplicated takes its duplicated bytes back.

How a link leads to the old disk matters more than it seems. A link made by `cache move` before v0.14.0 stores a path, drive letter included. Since v0.14.0, on Windows, it names the volume instead, `\\?\Volume{…}\`, which stays with the disk under any letter. PowerShell shows which form each link has:

```powershell
foreach ($n in 'models--mntss--clt-gemma-2-2b-2.5M', 'models--gpt2') {
    $i = Get-Item -LiteralPath "$HOME\.cache\huggingface\hub\$n"
    "$n  $($i.LinkType)  $($i.Target)"
}
```

```
models--mntss--clt-gemma-2-2b-2.5M  Junction  D:\hf-cache\models--mntss--clt-gemma-2-2b-2.5M
models--gpt2  Junction  Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\hf-cache\models--gpt2
```

The first holds a letter; the second names the volume (PowerShell leaves out the `\\?\` in front). A link that holds `D:` leads to whatever disk has `D:` today. That is how the 2026-12-05 swap was done: the new disk was given `D:` and both links resolved again, untouched. It is also a trap. Plug the old disk back in, in a USB case as a backup, before the new one has its letter, and the old disk can take `D:` back: every lettered link then reads the old copy, and every check, `du`, `cache path`, a model load, passes on the wrong bytes. That day only the written procedure prevented it. A link that names a volume cannot be captured this way: it follows the disk it was made for, and it dangles when that disk is gone.

Hence five steps: write the old links by volume, copy the disk, swap and look, point each link at the new copy, then check.

## Step 1: write the old links by volume

`cache move <repo> <DIR> --relink` points a repo's link at a copy already in `<DIR>`, without copying it. Given the copy the link already leads to, it changes only how the link is written. Preview it:

```sh
hf-fm cache move mntss/clt-gemma-2-2b-2.5M D:\hf-cache --relink --dry-run
```

```
  Relink mntss/clt-gemma-2-2b-2.5M  (159.05 GiB, 54 files, already in place)
    at    D:\hf-cache\models--mntss--clt-gemma-2-2b-2.5M  (the link already leads there; only how it is written changes)
  The link names the volume, \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\, so it follows the disk under any drive letter.
  Nothing here can be checked offline: 53 files no SHA-256 name can check.
  Then C:\Users\Eric JACOPIN\.cache\huggingface\hub\models--mntss--clt-gemma-2-2b-2.5M is written again to name the same copy. Nothing is copied or deleted, so no free space is needed.
  Dry run: nothing was hashed or changed.
```

Before it touches a link, a relink checks the copy offline: it hashes every blob named by a SHA-256, and every snapshot file of such a blob's length, against those names. This repo has none to hash. It was downloaded on Windows without symlink rights, before hf-fm linked the copies it writes to their blobs, so its `blobs/` held only empty `.lock` files and its weights live as plain files in `snapshots/`. Nothing is missing, and a quick look at a repo that never left `C:` shows the same layout; `cache verify` checks those files against the Hub in step 5. On a repo that has such blobs, the line reads `Checked first, offline: 6 files (548.6 KiB) hashed against their SHA-256 names`, as in step 4.

The real run prints the same preview, asks once (`--yes` skips the question), then:

```
  Swapping the link.
  Not checked: 53 files no SHA-256 name covers, such as git-stored files; `hf-fm cache verify mntss/clt-gemma-2-2b-2.5M` checks the repo against the Hub.
  Relinked: C:\Users\Eric JACOPIN\.cache\huggingface\hub\models--mntss--clt-gemma-2-2b-2.5M now links to D:\hf-cache\models--mntss--clt-gemma-2-2b-2.5M.
  The link names the volume, \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\, so it follows the disk under any drive letter.
```

Not a byte of the 159 GiB moved. The new link is made beside the old one and renamed into place, so an interrupted relink leaves either link, and the next `cache move` of the repo finishes it. Both links now name the volume:

```
models--mntss--clt-gemma-2-2b-2.5M  Junction  Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\hf-cache\models--mntss--clt-gemma-2-2b-2.5M
models--gpt2  Junction  Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\hf-cache\models--gpt2
```

Running it again on a link already in that form changes nothing, and says so with exit code 1:

```
error: gpt2 already links to D:\hf-cache\models--gpt2 (nothing to relink)
```

On Linux and macOS a symlink always holds a path, so there is nothing to rewrite, and this is the answer you get. There, keep the old disk from coming back at the mount point the links name: mount it elsewhere.

## Step 2: copy the disk

Copy the folder that holds the moved repos to the new disk, here plugged in as `E:`. With robocopy, keep the default, which copies what a link leads to (`/SL` would copy a link as a link):

```
robocopy D:\hf-cache E:\hf-cache /E
```

On 2026-12-05 that was 65 files, 171,331,482,307 bytes, then compared file by file with a SHA-256 script of our own. From 0.14.0 on, the relink and `cache verify` do that comparison. Neither repo held hard links, so neither grew; step 5 covers a repo that did.

## Step 3: swap the disks, and look

Once the old disk is out, every link that names it dangles. hf-fm 0.13.0 hid such repos: with `D:` absent, `du` listed 71 repos and 459.29 GiB, exit code 0, with nothing to say that two entries, 159 GiB of them, could not be read. Since 0.13.1 `du` lists each one last, with `TARGET MISSING`. Here on the throwaway cache, where the old folder was renamed away rather than its disk unplugged:

```sh
hf-fm du
```

```
    #  SIZE  REPO                                             FILES
    1     —  julien-c/dummy-unknown                               —  → \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\hf-fm-e2e-old\models--julien-c--dummy-unknown  TARGET MISSING
  ─────────────────────────────────────────────────────────────────
  0 B  total (1 repo, 0 files)
  → = relocated: the repo's directory is a link to where its bytes are
  TARGET MISSING = 1 repo is behind a link that does not resolve, so its bytes are not counted above. Its volume is connected, so the directory was deleted, renamed or moved on it; `hf-fm cache move <N> <DIR> --relink` points the link at a copy made elsewhere, and `hf-fm cache delete <N>` removes only the link.
```

Because the link names its volume, the footer can tell the two causes apart. With the disk unplugged, it says instead to reconnect the disk, under any drive letter, since the link names the volume and not its letter. A lettered link cannot tell: a disk now at its letter may not be the one it was moved to. For a script, `hf-fm du --strict` exits non-zero while any link dangles, and so does `hf-fm status --strict`, which lists models only.

Should the old disk come back before step 4, under any letter, the links that name its volume follow it and read the old copy: the copy they were made for, not an impostor. Step 4 still works then, and checks the new copy against the old one.

## Step 4: point each link at the new copy

Give the new disk any letter you like; the links will name its volume. Then, one repo at a time, a dry run and the relink:

```sh
hf-fm cache move julien-c/dummy-unknown D:\hf-fm-e2e-new --relink --dry-run
```

```
  Relink julien-c/dummy-unknown  (553.2 KiB, 18 files, already in place)
    from  \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\hf-fm-e2e-old\models--julien-c--dummy-unknown  (does not resolve)
    to    D:\hf-fm-e2e-new\models--julien-c--dummy-unknown
  The link names the volume, \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\, so it follows the disk under any drive letter.
  Checked first, offline: 6 files (548.6 KiB) hashed against their SHA-256 names; 10 files no SHA-256 name can check.
  Then D:\hf-fm-e2e-cache\hub\models--julien-c--dummy-unknown is pointed at the copy. Nothing is copied or deleted, so no free space is needed.
  Dry run: nothing was hashed or changed.
```

The same command without `--dry-run` asks once, hashes with a progress bar, and reports:

```
  Checked; swapping the link.
  Checked 6 files (548.6 KiB) in 0.0 s against their SHA-256 names.
  Not checked: 10 files no SHA-256 name covers, such as git-stored files; `hf-fm cache verify julien-c/dummy-unknown` checks the repo against the Hub.
  Note: 3 snapshot files hold a separate copy of their blob; `hf-fm cache dedupe julien-c/dummy-unknown` reclaims the space.
  Relinked: D:\hf-fm-e2e-cache\hub\models--julien-c--dummy-unknown now links to D:\hf-fm-e2e-new\models--julien-c--dummy-unknown.
  The link names the volume, \\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\, so it follows the disk under any drive letter.
```

A file whose hash does not match its name refuses the relink, naming the file, and nothing changes. So does a copy that differs from the old one while the old one is still readable, since the old disk may be back with stale bytes:

```
error: the copy at D:\hf-fm-e2e-new\models--julien-c--dummy-unknown differs from D:\hf-fm-e2e-old\models--julien-c--dummy-unknown, where the link of julien-c/dummy-unknown leads now (1 difference, first: snapshots\extra.txt; if D:\hf-fm-e2e-old\models--julien-c--dummy-unknown is a stale copy, as when an old disk takes its drive letter back, disconnect or rename it and run again)
```

A relink never deletes anything, on any path: the old copy, if readable, stays where it was.

## Step 5: check, and take the hard links back

First, `hf-fm du --strict` and `hf-fm status --strict` exit 0: no link dangles. Then let the Hub have the last word. `cache verify` reads through the link, so it hashes the new disk:

```sh
hf-fm cache verify gpt2
```

```
gpt2 (main @ 607a30d783dfa663caf39e06633721c8d4cfcd7e)
Cache: C:\Users\Eric JACOPIN\.cache\huggingface\hub

  ! .gitattributes                         445 B  not cached
  ! 64-8bits.tflite                   119.36 MiB  not cached
  …
  — config.json                            665 B  no LFS hash
  …
  ✓ model.safetensors                 522.71 MiB  SHA256 OK
  …
  — vocab.json                        1017.9 KiB  no LFS hash

26 files: 1 SHA256 OK, 0 mismatch, 6 skipped, 19 not cached
```

`gpt2` holds 7 files: its one LFS file matches the Hub, and the 6 small git-stored ones have no LFS hash to check. `not cached` is not a fault: those files were never downloaded. The 159 GiB CLT took 170 s on 2026-12-05, 52 files SHA256 OK and 0 mismatch, read from the new disk at about 1 GB/s.

If the relink printed a `Note:` about separate copies, as in step 4, the outside copy turned hard links into files: `hf-fm cache dedupe <repo>` (with `--dry-run` first) links them to their blobs again, keeping every model. `du`'s `DUP` column shows what it can reclaim.

Two last points. If Python reads the cache too, keep a drive letter, any letter, on the new disk: `huggingface_hub` follows a link that names the volume, as Windows does, but its `scan_cache_dir` drops a repo on a volume with no letter at all. And the old disk is now a cold backup in the full sense: no link names it, so plugging it in under any letter changes nothing.

## What you've learned

| Question | Command |
|----------|---------|
| Which form does each link have? | PowerShell's `Get-Item <link>` (`LinkType`, `Target`), or `cache move <repo> <DIR> --relink --dry-run` |
| Rewrite an old lettered link to name its volume | `cache move <repo> <DIR> --relink`, with `<DIR>` where the link already leads |
| Which repos lost their disk? | `du` (`TARGET MISSING`, with the cause), `du --strict` / `status --strict` for a script |
| Point a link at a copy made outside hf-fm | `cache move <repo> <DIR> --relink` (`--dry-run` first; checks offline, copies and deletes nothing) |
| Is the new copy right? | `cache verify <repo>` against the Hub |
| Did the copy undo a dedupe? | the relink's `Note:` line, `du`'s `DUP` column, then `cache dedupe` |

One rule in one sentence: relink before the old disk can come back, and let `cache verify` have the last word.

The [CLI reference](../cli-reference.md#moving-the-disk-itself) gives the same checklist in brief, and every flag of [`cache move`](../cli-reference.md#cache-move-flags). The [cache tutorial](clean-up-before-your-disk-fills.md) covers how repos get moved in the first place.
