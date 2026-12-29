# Dogfooding notes

hf-fm is built by using it, and these notes record what that use found. Each was written during a real task:
looking for a fixture model, cleaning a cache, swapping a disk, or answering an issue on another project. They were
written for the maintainer, and later releases worked from them.

They are **dated records, not current documentation**:

- Each note describes hf-fm **at the version named in its header**. Command output, flags and error messages may
  have changed since, and most of the gaps a note reports have been closed. The table below gives each note's status
  as of 2026-12-20.
- Source citations (`src/cache.rs:502`, `main.rs#L5643`) refer to that version too. Where a note links a line, the
  link is pinned to that release's tag.
- A note is not edited to match later releases. When something is resolved, a short marker or a closing section says
  so, and the original text stays as written.

For how hf-fm works today, read the [README](../../README.md), the [CLI reference](../cli-reference.md) and the
[tutorials](../tutorials/). For what changed and when, read the [CHANGELOG](../../CHANGELOG.md).

Some notes stay unpublished because they describe private repositories or conversations. Where another document
mentions one, it does so in plain text, without a link.

## Notes

| Date | hf-fm | Note | Status on 2026-12-20 |
|---|---|---|---|
| 2026-04-18 | 0.9.6 | [GemmaScope investigation](hf-fm-dogfooding.md) | The unsupported-format error and `--preset npz` shipped with the note (0.9.7). Remote inspect of `.npz`, `.gguf` and `.pth` shipped in 0.11.0 to 0.11.4, and `--cached --revision <sha>` in 0.12.3. The `--flat` collision warning is still open. |
| 2026-05-12 | 0.10.1 | [`cargo install` skips an upgrade silently](cargo-install-silent-skip.md) | The README and FAQ `--force` note shipped with it. The note also proposes an update check and prebuilt binaries. |
| 2026-05-12 | 0.10.1 | [Adopting hypomnesis for `--check-gpu`](hypomnesis-adoption.md) | An adoption report addressed to hypomnesis, with five asks. |
| 2026-05-17 | 0.10.2 | [anamnesis Phase 5: BnB encode validation](hf-fm-dogfooding-anamnesis-phase5.md) | All nine gaps closed in 0.10.3, as its addendum records, plus a feature-flag bug found and fixed. |
| 2026-05-29 | 0.10.3 | [MDLM-OWT remote inspect](hf-fm-dogfooding-mdlm-owt-session.md) | Findings 1 and 2 shipped in 0.10.4, finding 3 as `hf-fm peek` in 0.11.5. |
| 2026-06-10 | 0.10.4 | [`status` misattributes partial downloads](hf-fm-dogfooding-status-partial-misattribution.md) | Fixed in 0.10.5: a partial download is attributed to its own file. |
| 2026-06-13 | 0.10.5 | [Filtered repo-level `inspect` hides names](inspect-filtered-repo-level-names.md) | Both fixed in 0.10.6: the names are listed, and `--json` emits JSON on sharded repos. |
| 2026-08-18 | 0.11.3 | [`--tree` edge-outlier collapse](numeric-sibling-collapse-edge-outlier-validation.md) | Shipped in 0.11.4. The tolerance went up to three outliers per edge in 0.12.0. |
| 2026-08-24 | 0.11.5 | [Will it fit in my VRAM? (Laguna XS 2.1)](hf-fm-dogfooding-vram-fit-laguna-session.md) | `inspect --group-by`, `hf-fm quants --fits` and the quant size ranges shipped in 0.12.1. Gap 5, caching remote headers between runs, is `--cache-headers` on single-file `inspect` and on `quants --fits`; whole-repo `inspect` does not cache per shard yet. |
| 2026-08-28 | 0.11.5 | [`diff --collapse` and `diff-config` validation](v0.12.0-diff-collapse-diff-config-validation.md) | The validation record for 0.12.0, including the error-handling bug it found. Its gpt-oss figures counted each weight twice; the correction it carries gives the right ones (0.14.3). |
| 2026-08-29 | 0.12.0 | [unsloth issue-tracker scan](hf-fm-dogfooding-unsloth-issue-scan.md) | No feature gap. unsloth #6071 was closed as completed, adopting the findings. |
| 2026-09-21 | 0.12.1 | [candle-mi adopts NPZ range inspect](candle-mi-npz-range-inspect.md) | All four asks closed in 0.12.2 and 0.12.3, as its resolution section records. |
| 2026-10-01 | 0.12.1 | [GGUF errors labelled "safetensors", and more](hf-fm-dogfooding-anamnesis-issue-15-nvfp4.md) | §1 fixed in 0.14.2, §3 in 0.12.2 ([#16](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/16)), §4 (anamnesis 0.7.10) in 0.12.2. §2, the per-file timeout that caps duration rather than stalls, is still open. |
| 2026-10-30 | 0.12.3 | [`du` counts the Windows duplicates but never names them](hf-fm-dogfooding-du-duplicates-cache-cleaning.md) | `du` names the duplicates and lists dataset repos (0.12.5). `cache delete` takes several repos and `--dry-run` (0.12.5). `cache dedupe` shipped in 0.12.6, `cache move` in 0.13.0. |
| 2026-11-01 | 0.12.6 | [`cache dedupe` reclaims bytes the volume never shows](hf-fm-dogfooding-dedupe-reclaimed-vs-volume.md) | An observation. Its two proposals (free space before and after, remembering pairs already compared) are open. |
| 2026-12-05 | 0.13.0 | [A disk swap behind two junctions](hf-fm-dogfooding-ssd-migration-dangling-junctions.md) | `du` names dangling links (0.13.1). `cache move --relink`, links by volume GUID and `status --strict` shipped in 0.14.0. |
