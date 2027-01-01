# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.6] — The KV cache of MLA models

### Added

- **`ModelConfig` reads `index_head_dim`, `indexer_types` and `index_topk_freq`**, the sparse-attention fields of DeepSeek-V3.2 and GLM-5. `diff-config` compares them.

### Changed

- **`inspect --check-gpu --context N` sizes the KV cache of MLA models** instead of skipping it: DeepSeek-V2, V3, R1 and V3.2, Kimi K2 and K2.5, GLM-4.7-Flash, GLM-5 to 5.2, Mistral Small 4, Hy4, A.X-K1 and K2, Sarvam-105B and Youtu-LLM. The verdict now counts that cache, so a model said to fit on its weights alone may be said not to. The figure is what `llama.cpp`, vLLM and recent `transformers` releases cache, where they support the model (`transformers` since 5.15, or 5.18 for DeepSeek-V3.2, GLM-5, Hy4 and A.X-K2); an engine that expands the cache to full heads needs far more. Other MLA models are still skipped, and the line says why. In `--json`: `"path": "mla"` with `latent_dim`, `indexer_dim` and `indexer_layers`, and a `reason` beside `"mla_skipped"`.

### Fixed

- **The KV cache is sized at the config's `dtype` when it has no `torch_dtype`,** the older spelling and the only one hf-fm read. A model that states `"dtype": "float32"`, such as Sarvam-105B, was sized at 2 bytes per value instead of 4. `ModelConfig::torch_dtype` and `diff-config` follow.

## [0.14.5] — No false corruption reports

### Added

- **`cache verify` says which large files it could not check.** In a Xet V2 repo, a new kind of Hub repo, large files have no SHA-256. They were skipped as `no LFS hash`, like a small `config.json`. A file over 10 MiB without one now reads `NOT CHECKED (no SHA-256 from the Hub)`, and the summary and a warning on stderr count such files and their bytes. The exit code is unchanged. In the library: `VerifyStatus::NoSha256`.

### Fixed

- **Intact files are no longer reported as corrupt in repos whose git hash is SHA-256.** In such a repo the cache names a small git-stored file by its git object ID, which has 64 hex digits like an LFS file's SHA-256, and hf-fm took it for one: `cache move` warned, `cache move --relink` refused the copy, `cache dedupe --verify` skipped the pair, and `du --verify-duplicates` said the copy differed. Both hashes are now tried. A file that matches neither is still reported, with a message that names the other possibility: a Xet V2 repo, whose files hf-fm cannot check yet.
- **The docs no longer say that `cache verify` checks every blob.** It checks the files the Hub lists a SHA-256 for, and skips small git-stored ones.
- **A commit of 64 hex digits is recognised as one,** as a repo whose git hash is SHA-256 has. Given as `--revision`, it now finds its snapshot in the cache without a `refs/` file, as a 40-digit one does.

### Changed

- **`docs/rust-ecosystem-comparison.md` re-surveyed for January 2027, at
  v0.14.4.** Three claims of uniqueness are narrower: deduplicating the
  cache (`pirateface-rs` does it on Linux and macOS, for another kind of
  duplicate), gathering quantized siblings (`loadmaster`'s unreleased
  0.4.0), and remote inspection (`xpeek` 0.3). New: how each tool decides
  which files are the model, and which TLS stacks can offer a post-quantum
  key exchange, in the light of the NSA's December 2026 advisory. The FAQ's
  summary follows.

## [0.14.4] — Each model downloaded and counted once

### Added

- **`inspect --variant <NAME>`, and `diff --variant-a` / `--variant-b`,** read
  a precision variant of the weights, such as `fp16`. As in `diffusers`, a
  folder without the variant keeps its plain file, which a note says, and a
  repo with no such file is an error naming the variants it has. Giving
  `diff` the same repo twice compares its plain weights with a variant. In
  the library: `FetchConfigBuilder::variant`,
  `RepoSafetensors::variant_missing`, and
  `inspect::inspect_repo_safetensors_cached_detailed_with_config`.
- **`--variant <NAME>` with `--preset safetensors`** downloads that precision
  variant, such as `fp16`, under the same rules. The `.hf-fm-snapshot.json`
  sidecar records it (`cache::write_snapshot_with_variant`,
  `cache::read_snapshot_variant`); older versions ignore the extra key.
- **`download_plan_detailed` returns a `DetailedPlan`:** the
  `DownloadPlan`, the files left out with the reason for each, the folders
  without the variant asked for, and why a `model_index.json` could not be
  read. `FetchConfigBuilder::follow_loader` turns the selection on or off.
- **`cache::repo_status_with_config`** compares the cache with what a
  download under that config would fetch.
- **`--json` reports `left_out`** (filename, size and reason) in every
  output that is an object: `inspect <repo>` with `--dtypes`, `--tree`,
  `--group-by` or `--check-gpu`, `diff` (one list per side), and
  `list-files --preset safetensors`. Plain `inspect <repo> --json` is still
  the bare array of files it has always been, so the notes stay on stderr
  there.
- **`LeftOutFile::reason` says why a file was left out** (`LeftOutReason`:
  `NotInIndex`, `Variant`, `NotInPipeline`, `SecondCopy`), and
  `RepoSafetensors::pipeline_unread` says when a `model_index.json` could
  not be read.

### Changed

- **`--preset safetensors`, and `Filter::safetensors()` in the library, no
  longer download the second copies they can recognise.** They leave out,
  and the CLI names on stderr:
  - another precision (`fp16`, `bf16`, `8bit`, `non_ema` and the like)
    beside its plain file, or the plain file with `--variant`;
  - in a `diffusers` pipeline, files without a standard weight name, such as
    the single-file checkpoints at the root, which `diffusers` does not
    download either;
  - a root `consolidated*.safetensors`, or an `original/` folder, whose size
    matches the root weights'.

  SDXL base 1.0 is 13.24 GiB instead of 32.82, and gpt-oss-20b 12.84 instead
  of 25.66. Nothing is left out for being absent from a shard index, since
  many repos keep real parts of the model there. **To download every file as
  before, add `--filter "*.safetensors"`** (in the library, that filter or
  `.follow_loader(false)`): a file that matches a filter of your own is
  always downloaded, and `--exclude` still wins. The other presets, and
  downloads without a preset, are unchanged.
- **`status` judges a preset download by what it selected.** A file
  `--preset safetensors` left out is `excluded`, not `missing`, and after
  `--variant fp16` the plain files are the excluded ones. The `--filter` and
  `--exclude` given with the preset, which the sidecar has recorded since
  v0.10.3, now count as well. If the recorded variant is not in the revision
  asked about, a note says so and the plain files are compared. `list-files --preset safetensors` lists the same files
  the download would fetch, and names the others on stderr.
- **The lockfile moves the HTTP and TLS stack to its current releases:**
  `reqwest` 0.13.6, `aws-lc-rs` 1.20.0 and `aws-lc-sys` 0.48.0. The
  `ClientHello` is unchanged: `tests/tls.rs` still reads `X25519MLKEM768`
  first from every client.
- **The FAQ and `SECURITY.md` say how hf-fm stands against CNSA 2.0:** it is
  not compliant, and why. The FAQ cites RFC 10024 for the hybrid key
  exchange, and a new measurement of nine HuggingFace hosts.

### Fixed

- **A repo-level read counts each weight once in the cases v0.14.3 left
  open.** `inspect <repo>`, `diff`, and the sizes `quants` gives safetensors
  candidates now read what `transformers` or `diffusers` would load:
  - a precision variant beside its plain file, such as
    `model.fp16.safetensors` beside `model.safetensors`, is left out;
  - in a `diffusers` pipeline (a repo with a `model_index.json`), only the
    components it names are read, not the single-file checkpoints at the
    root;
  - a subfolder's own shard index is followed within that folder;
  - a root `consolidated*.safetensors`, or an `original/` folder, whose size
    matches the root weights' is a second copy, even without an index.

  Each file left out is named on stderr with the reason.
- **Plain `inspect <repo>` no longer shows one component of a pipeline as
  the whole repo.** When a pipeline also has a root shard index, as the
  `nvidia/Cosmos3` repos do, it printed that index alone and missed the
  `vae/`. It now reads the components `model_index.json`
  names, as `--dtypes` does.
- **`diff` and `inspect --tree` no longer lose tensors when two components
  of a pipeline use the same names.** SDXL's two text encoders share 196
  names, so `diff` compared 2,445 of its 2,641 tensors and the tree showed
  as many. Folders that share names now put theirs in front, as in
  `text_encoder_2/text_model.final_layer_norm.weight`, on both sides of a
  `diff`. When two files of one folder share a name, `--tree` shows both,
  and `diff` compares the last copy, as before, and now says so.

## [0.14.3] — Repo-level reads follow the shard index

### Added

- **`inspect_repo_safetensors_detailed`, its `_with_config` twin and
  `inspect::inspect_repo_safetensors_cached_detailed`** return the shards
  in a `RepoSafetensors`, beside the `.safetensors` files the index left
  out (`LeftOutFile`, with the file's size where known). The existing
  functions keep their signatures and return the shards alone.

### Changed

- **`QuantCandidate::files` leaves out the `.safetensors` files a
  safetensors candidate's `model.safetensors.index.json` does not name**,
  so that its size counts each weight once (see Fixed). A GGUF candidate's
  listing is unchanged, and so is the listing of a candidate whose index
  cannot be read.
- **A repo-level read now reads the index when it needs it.** An index
  that cannot be fetched or parsed, where the file names do not settle
  which shards to read, fails `inspect <repo>` and `diff` with the error
  that says so, rather than letting them count every file.

### Fixed

- **A repo-level read of `.safetensors` follows the shard index.** When a
  repo has a `model.safetensors.index.json`, `inspect <repo>` (its
  `--dtypes`, `--tree`, `--group-by`, `--limit`, `--check-gpu` and `--json`
  views), `diff`, and the sizes `quants` gives safetensors candidates read
  only the shards the index names. Until now they read every `.safetensors`
  file, so a repo keeping a second copy of its weights counted each weight
  twice: `openai/gpt-oss-20b`, whose `original/model.safetensors` repeats
  its three shards under other tensor names, showed 822 tensors and
  25.63 GiB instead of 459 and 12.82 GiB, and `openai/gpt-oss-120b`
  121.54 GiB instead of 60.77 GiB. `inspect` and `diff` name the files left
  out on stderr, so stdout stays pure `JSON` under `--json`. A repo with no
  index is read whole, as before, and so is one where none of the indexed
  shards is present. The index is fetched only when the file names leave
  the question open: a complete `model-NNNNN-of-MMMMM` set at the root is
  all an index can name. The README, FAQ and the v0.12.0 `diff --collapse`
  validation note carried the doubled figures, and are corrected.

## [0.14.2] — The post-quantum order checked on the wire, and a minimum Rust version that holds

### Added

- **The post-quantum order is now checked on the wire, and the TLS stack
  is pinned in `deny.toml`.** `tests/tls.rs` gains three tests that read
  the `ClientHello` sent to a loopback listener (nothing leaves the
  machine): by `build_client`; by both clients `hf-hub` builds for itself,
  its main one and the no-redirect one behind a download's first `HEAD`;
  and by `hf-xet`'s, which a mock Hub on loopback reaches as a download
  does (an `x-xet-hash` on the `HEAD`, then a read token whose CAS address
  is the listener), in a child process whose `HF_HOME` and `HF_XET_CACHE`
  point at a scratch directory, since `hf-xet` writes to its cache before
  connecting. Each fails unless `X25519MLKEM768` is offered first, so a
  `reqwest`, `hf-hub` or `hf-xet` release that picked another provider, or
  set up its own `rustls`, would be caught, where the 0.14.1 test only read
  the provider's list. `deny.toml` now allows a single `reqwest` and a
  single `rustls`, bans `ring`, `native-tls`, `openssl` and `openssl-sys`,
  and denies the `fips` features of `rustls` and `aws-lc-rs` (and
  `rustls`'s `ring`), so CI's `deny` job names the cause.

### Changed

- **`hf-xet` 1.6.0 → 1.8.2 in `Cargo.lock`, so CI tests what a new
  install gets, and `deny.toml` ignores nothing again.** The lockfile had
  stayed on 1.6.0 because 1.8 needs Rust 1.95; with the minimum now 1.95
  (below), a fresh resolve takes 1.8.2, and so does CI. `hf-xet` 1.8.2
  replaces `chrono` and `humantime` with `jiff`
  ([xet-core#1107](https://github.com/huggingface/xet-core/pull/1107)), so
  the two "unmaintained" advisories that were the last entries of
  `deny.toml`'s `ignore` list,
  [RUSTSEC-2026-0542](https://rustsec.org/advisories/RUSTSEC-2026-0542)
  (`humantime`) and
  [RUSTSEC-2026-0543](https://rustsec.org/advisories/RUSTSEC-2026-0543)
  (`chrono`), no longer apply, and `cargo audit` reports no warning. The
  update moves the `xet-*` crates, `sysinfo` 0.38 → 0.39 and `hyper`
  1.11 → 1.13; `windows-sys` did not move. The wire test still finds
  `X25519MLKEM768` first in `hf-xet`'s `ClientHello`, and a real Xet
  download was checked against its SHA-256.

- **Minimum Rust version 1.91 → 1.95.** 1.91 held only with this
  repository's lockfile: a fresh resolve, which is what `cargo add
  hf-fetch-model` and `cargo install hf-fetch-model` without `--locked`
  do, takes `hf-xet` 1.8.2 through `hf-hub` 1.0, which needs `sysinfo`
  0.39, and every `sysinfo` 0.39.x requires Rust 1.95. Built from a fresh
  resolve, `cargo +1.91 check` stopped with `sysinfo@0.39.6 requires rustc
  1.95`, and `cargo +1.95 check --all-targets --all-features` passes.
  `hf-xet` declares no `rust-version`, so cargo's MSRV-aware resolver
  cannot steer around it, and the CI lane, which built `--locked` against
  `hf-xet` 1.6.0 and `sysinfo` 0.38 until the lockfile moved (above), could
  not see it. Found while
  reviewing the organisation page; candle-mi, hf-fm's one library
  consumer, already requires 1.95 for this reason, so it loses nothing.
  The CI `MSRV` lane, the README badge and the FAQ move to 1.95, and the
  lane's comment says how to re-check from a fresh resolve.

- **`anamnesis` bumped `0.7.12` → `0.7.13`**, and `Cargo.toml` now requires
  it (from `0.7.11`). One pickup for hf-fm: a `GGUF` holding a `PTQ1_0`
  tensor (`ggml_type` 143, ternary weights with one `f16` scale per 128, at
  1.75 bits per weight, added to ggml on 2026-12-14) used to be refused
  while anamnesis read its tensor-info table, so `inspect` could not open
  the file at all. `hf-fm inspect prism-ml/Ternary-Bonsai-2-27B-gguf
  Ternary-Bonsai-2-27B-PTQ1_0.gguf` failed with `unknown ggml_type
  discriminant 143`; it now lists the 851 tensors (402 of them `PTQ1_0`,
  26.90B params), each at 28 bytes per 128 elements. `GgufType` is
  `#[non_exhaustive]` and hf-fm only prints a dtype's name, so no code
  changes here. anamnesis's other changes are dequantisation, which hf-fm
  does not call, and a `serde_json` floor hf-fm already has. anamnesis
  0.7.13 declares Rust 1.88, below hf-fm's minimum.
- **`Cargo.lock`: `rustix` 1.1.4 → 1.1.6**, for
  [RUSTSEC-2026-0486](https://rustsec.org/advisories/RUSTSEC-2026-0486)
  (informational, unsound: its `xattr` functions mark unwritten bytes as
  initialised when given a zero-length buffer). It arrives on Unix only,
  through `tempfile`, and hf-fm calls none of those functions;
  `cargo audit` only warned. A targeted `cargo update` moved seven
  `windows-sys` users from 0.61.2 back to 0.52.0, so the lockfile was edited
  by hand to move `rustix` alone.
- **The dogfooding notes are published in the repository.** Fourteen notes
  in [`docs/dogfooding-feedbacks/`](docs/dogfooding-feedbacks/README.md),
  written between April and December 2026 while using hf-fm for real work,
  are now tracked, so the CHANGELOG's and roadmap's links to them resolve.
  A README there says they are dated records of the version each names,
  and gives each note's status today. Line links are pinned to the tag of
  that version. The package leaves the folder out (`exclude` in
  `Cargo.toml`).

### Fixed

- **A file that fails to parse is no longer called a safetensors header
  error.** `FetchError::SafetensorsHeader` is returned for every format
  `inspect` reads, and for malformed `config.json`, `adapter_config.json`
  and shard index files, but its message began `safetensors header error
  for`, so a `.gguf` that `anamnesis` refuses read as `safetensors header
  error for model.gguf: failed to parse GGUF: …`. The message is now
  `failed to inspect <file>: <reason>`, and the reason already names the
  format. The variant keeps its name, so code that matches on it is
  unaffected; a new test checks that `.gguf`, `.npz` and `.pth` failures
  name their own format. Reported in
  [the NVFP4 dogfooding note](docs/dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-issue-15-nvfp4.md),
  section 1.

## [0.14.1] — Post-quantum key exchange first

### Added

- **A tutorial, [Replace the disk your moved models live on](docs/tutorials/replace-the-disk-your-moved-models-live-on.md)**,
  from the maintainer's own disk swap of 2026-12-05 and the v0.14.0
  relinks that followed: rewrite old lettered links to name their volume,
  copy the disk, read `du`'s `TARGET MISSING`, point each link at the new
  copy with `cache move --relink`, then `cache verify` and `cache dedupe`.
  It also says why a relink finds nothing to check offline in a repo
  downloaded on Windows without symlink rights. Linked from the README,
  the cache tutorial and the CLI reference.

### Changed

- **Every HTTPS connection now offers the post-quantum hybrid
  `X25519MLKEM768` first** (classical `X25519` plus ML-KEM-768, against
  "record now, decrypt later"). The `rustls` floor in `Cargo.toml` rises
  from 0.23.46 to 0.23.49: from 0.23.48 the `aws-lc-rs` provider that the
  Hub API, `hf-hub` and Xet downloads are all built on puts the hybrid
  first. Up to 0.23.47 that took `rustls`'s `prefer-post-quantum` feature,
  which no crate in hf-fm's graph enabled, so the builds of 0.11.3 to
  0.14.0 from their published lockfiles offered it last: a server that
  supports the hybrid without insisting on it got classical `X25519`.
  Most of HuggingFace's servers insisted, through a HelloRetryRequest, at
  the cost of one round trip on the first handshake with each host, per
  HTTP client: about 14 ms to `huggingface.co` and the CDN and 90 ms to
  `cas-server.xethub.hf.co` from the maintainer's machine. Now all of them
  get the hybrid in one round trip. A server without it gets a classical
  group, P-384 first since 0.23.49 (the legacy `cdn-lfs.hf.co` does).
  Library users get this through the floor, with no code change, unless
  their program installs its own process-wide `CryptoProvider` or gives
  `reqwest` its own `rustls` configuration; a new test fails if the
  order is ever lost.
- **`Cargo.lock`: `rustls` 0.23.49, `anamnesis` 0.7.12, `tokio` 1.54.2,
  `tracing` 0.1.45 and `tracing-subscriber` 0.3.24**, Dependabot's
  [#41](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/pull/41),
  taken byte for byte. `anamnesis` 0.7.12 moved `float8` to its
  dev-dependencies, so it leaves the lockfile.

### Fixed

- **`cache move --relink` no longer prints "Hashing 0 B in 0 files" when
  nothing can be checked offline.** In 0.14.0 the preview and the result
  already said so plainly, but when output is piped, the progress still
  printed that line, which reads like a failure. It is now printed only when
  there is something to hash. On Windows without symlink rights this is the
  common case: a repo downloaded before hf-fm linked copies to their blobs
  holds plain snapshot files and no blob named by a SHA-256, and
  `hf-fm cache verify <repo>` checks it against the Hub.

## [0.14.0] — `cache move --relink`, and links that follow their disk

### Security

- **A floor on `serde_json`: 1.0.157**, in `Cargo.toml` (the runtime and
  the dev entry) and in `Cargo.lock` (from 1.0.154). It fixes
  [RUSTSEC-2026-0649](https://rustsec.org/advisories/RUSTSEC-2026-0649)
  (a `RawValue` deserialized from a `Map` skips JSON validation) and
  [RUSTSEC-2026-0650](https://rustsec.org/advisories/RUSTSEC-2026-0650)
  (a crafted `RawValue` key overflows the stack while a `Value` is parsed),
  both published 2026-12-06. Neither reaches hf-fm's own build: hf-fm uses no
  `RawValue`, and every path either advisory names sits behind
  `serde_json`'s `raw_value` feature, which nothing in hf-fm's graph enables.
  The floor is for library consumers such as candle-mi: Cargo unifies
  features, so a graph that enables `raw_value` elsewhere would parse the
  Hub's JSON through hf-fm on the affected path, and only a requirement, not
  a lockfile, reaches that graph. A library user whose lockfile is older runs
  `cargo update -p serde_json`.

### Added

- **`hf-fm status --strict`.** The listing of every cached model now has
  the exit code `du --strict` gave `du` in 0.13.1: it is printed in full,
  text or `--json`, and the command then fails when a model's cache entry
  is a link that does not resolve (`TARGET MISSING`), naming how many. A
  script can now check the cached models through either command (`du
  --strict` also covers datasets and Spaces). With a repo
  argument nothing changes: `status <repo>` already fails, before asking
  the Hub, when that repo's link does not resolve.
- **`hf-fm cache move <REPO> <DIR> --relink`: adopt a copy already in place.**
  After a repo's bytes were copied to another disk by other means
  (robocopy, Explorer, `cp`), as when a disk is replaced, `--relink` points
  the repo's link at `<DIR>/<folder>` without copying 159 GiB again, and
  works on a link that no longer resolves, which a plain `cache move`
  cannot read from. The preview names the old target and whether it
  resolves, the new one, and what the check will hash; `--dry-run` stops
  there. The result says how many files were checked against their SHA-256
  names, how many could not be (pointing to `hf-fm cache verify`), how many
  snapshot files are separate copies of their blob (pointing to
  `hf-fm cache dedupe`, since an outside copy flattens hard links), and
  where the old target is left: a relink deletes nothing. It conflicts with
  `--back` and `--keep-original`. `du` tells a relink cut short (its new
  link left in `.hf-fm-move/`, holding no bytes) from a move cut short, and
  `du --json` marks it `"new_link": true` in `stranded_moves`. `du`'s
  `TARGET MISSING` footer now names `hf-fm cache move <N> <DIR> --relink`
  beside `cache delete`.
- **Library: relink a repo to a copy already in place, `cache::plan_relink`.**
  For a repo behind a link, live or dangling, whose bytes were copied by
  hand (robocopy, Explorer, `cp`) to `<DIR>/<folder>`, `plan_relink` plans
  pointing the link there and `apply_move` performs it, copying nothing and
  deleting nothing. The copy is checked offline: every blob named by a
  SHA-256 is hashed against its name, and every snapshot file of such a
  blob's length against the names of that length; git-stored files are
  counted as unchecked. Where the old link still resolves, the copy must
  also hold what it leads to, so a stale copy back on its old drive letter
  is refused instead of trusted (a snapshot link that the copy turned into a
  file of the same length still matches). The new link is made beside the
  entry and read through before the old one is removed, and a relink cut
  short is finished by the next relink or move of the repo. New:
  `MoveKind::Relink`, `MoveRecovery::FinishRelink`, `MoveEvent::Checking`,
  `MovePlan::{link_target, files_to_hash, bytes_to_hash, unchecked_files}`,
  `MoveReport::{link_target, hashed_files, hashed_bytes, unchecked_files,
  flattened_links, duplicated_copies}` and `StrandedMove::new_link`, all on
  `#[non_exhaustive]` types.
- **`cache move` and `--relink` say how the new link is written.** On
  Windows, the preview and the result add a line: the link names the volume
  (`\\?\Volume{…}\`) and follows the disk under any drive letter, or it holds
  the drive letter, with the reason (for instance, `mountvol` could not name
  the volume). Library: `MovePlan::link_fallback` and
  `MoveReport::link_fallback` carry that reason, and `MovePlan::link_target`
  is the path the link will hold.
- **`cache move --relink` migrates a link made before 0.14.0.** Relinking a
  repo onto the copy its link already leads to rewrites a link that holds the
  drive letter so that it names the volume. Nothing is copied; the copy is
  checked as for any relink. A link already in that form is refused, with a non-zero
  exit, as "nothing to relink".

### Changed

- **On Windows, a link made by `cache move` or `--relink` names the volume,
  not the drive letter.** Through 0.13.1 the junction held a path such as
  `D:\hf\models--…`, so a disk that came back under another letter left it
  dangling, and an old disk that took the letter back captured it silently
  (finding 2 of the
  [2026-12-05 dogfooding note](docs/dogfooding-feedbacks/hf-fm-dogfooding-ssd-migration-dangling-junctions.md)).
  The junction now holds `\\?\Volume{GUID}\hf\models--…`, from
  `%SystemRoot%\System32\mountvol.exe`, the volume being found through any
  folder mount on the way, so the link follows its disk under any letter,
  or none, and never leads to another disk. The probe made before any copy
  reads through a link of that form. Where `mountvol` cannot name the
  volume, the link holds the drive letter as before, and the output says
  why. Links made before 0.14.0 are not
  rewritten except by `--relink`. Other platforms are unchanged: a symlink
  holds the path.
- **The docs replace the hand-made link with `--relink`.** The CLI
  reference's "Moving the disk itself" walks through a relink with output
  captured from the release build (the dangling link, the dry run, the
  result, the refusal of a stale copy), says what a link that names the
  volume changes, and keeps the drive-letter advice for links made before
  0.14.0; its `cache move` section documents `--relink`, the link form and
  the check, and `du`'s and `status`'s sections the new footer, the
  `\\?\Volume{GUID}` cell, `new_link` and `status --strict`. The FAQ's
  `mklink /J` recipe and its "planned for v0.14.0" become `--relink`; the
  README, the cache tutorial (with a captured relink dry run), the library
  guide (`plan_relink`, `relocated_volume_connected`), `architecture.md`, the
  ecosystem comparison (hf-fm's own entries) and the crate docs follow.
  `du --strict`'s help no longer says that a new drive letter leaves a link
  dangling, since a link that names the volume follows it.

- **The crate now introduces itself by what sets it apart.** The crates.io
  description, the README's opening paragraph and the crate docs' first
  lines named downloading and inspecting only; they now name managing the
  HuggingFace cache too (verify against the Hub, deduplicate, move across
  disks); no other Rust or Python tool found deduplicates or relocates
  that cache (`docs/rust-ecosystem-comparison.md`). The keywords
  change from `download`, `model`, `machine-learning` to `safetensors`,
  `gguf`, `cache`, `download` (beside `huggingface`), and the categories
  gain `command-line-utilities` and `filesystem`. crates.io shows the new
  metadata from the next publish.
- **`hypomnesis` requirement raised from 0.2.15 to 0.2.16.** 0.2.16 adds a
  `HypomnesisError::Rocm` variant, and `--check-gpu` now names it ("ROCm SMI
  backend reported: …") instead of falling through to the generic
  "hypomnesis error" text. hf-fm still leaves `hypomnesis`'s `rocm` feature
  off, so no ROCm backend is compiled in. `Cargo.lock` also takes clap 4.6.10,
  globset 0.4.22, rustls 0.23.47 and sha2 0.11.3.
- **`docs/rust-ecosystem-comparison.md` re-baselined from v0.12.2 to
  v0.13.1**, with every competitor re-checked and a 14th axis, DiskLayout,
  for what v0.12.5 to v0.13.1 added (duplicate copies, `cache dedupe`,
  `cache move`, links that do not resolve). No other Rust or Python tool
  found does any of it. Two October claims of uniqueness are withdrawn:
  `xpeek` diffs two Hub repos remotely, and `loadmaster` models KV (MLA
  included) and plans `--n-cpu-moe` offload from real headers. Remote
  four-format inspection is narrower, since `xpeek` reads safetensors, GGUF
  and PyTorch over HTTP Range.
- **The other documents now agree with the survey.** The README links it
  from its documentation table. The FAQ's comparison with `huggingface-cli`
  names the cache work as a fourth difference, a new entry says what
  `xpeek`, `loadmaster`, `sift` and `llmfit` each do better and where hf-fm
  stands alone, and the `.pth` safety answer points to `xpeek check` for a
  load-safety verdict, which `inspect` does not give. The roadmap's
  pickle-safety candidate records that `xpeek check` closed the gap it was
  opened for. `architecture.md` lists the disk work (`cache dedupe`,
  `cache move`, dangling links).

### Fixed

- **`cache verify` says `not cached` for a small file you never
  downloaded.** A file with no LFS hash (`.gitattributes`, `README.md`,
  `config.json`) was reported as `no LFS hash` and counted as skipped
  before anyone looked for it, so a repo downloaded in part showed files it
  does not hold as skipped: on the maintainer's `gpt2`, 15 skipped where 6
  are cached. The file's presence is now checked first, as
  `cache::verify_cache` always documented: an absent file is
  `VerifyStatus::Missing` (`not cached`), and `VerifyStatus::Skipped` means
  a cached file with no hash to check. The exit code is unchanged, since
  neither is a failure.
- **A link that names a volume instead of a drive letter is reported as an
  absolute path.** Windows can store a junction's target as
  `\\?\Volume{GUID}\…`, the form `cache move` writes from this release on and
  one a user can make by hand today. When such a link did not resolve, or its
  volume had no drive letter, `du`, `du --json` (`relocated_to`) and the
  errors of `cache path`, `cache verify` and `status` printed
  `Volume{GUID}\…`, a relative path, because the `\\?\` that only a drive
  path should lose was stripped from it too. `cache::relocated_target` now
  returns it whole; a live link still shows its volume's current drive
  letter.
- **A link that names a volume is counted on that volume, and a dangling
  one says why.** `du`'s `By volume:` line counted a repo whose link names a
  volume with no drive letter on the cache's own volume; it now has a cell
  of its own, labelled `\\?\Volume{GUID}`. A target that cannot be reached
  still adds no cell, so an unplugged disk does not show up as `0 B`. When
  such a link does not resolve, `du <repo>` and the errors of `cache path`,
  `cache verify` and `status <repo>` say whether the volume is not
  connected or the directory is missing from it, and so does `du`'s
  footer, which asks for the disk under any drive letter or says that the
  directory is gone from a volume that is connected. A new library
  function, `cache::relocated_volume_connected`, tells the two apart. Every
  message about a drive-letter link says what it said in 0.13.1 (the footer
  only gains the `--relink` pointer): there, a letter that is back may
  belong to another disk, so nothing more can be said.

## [0.13.1] — `du` names the links that do not resolve

### Added

- **`hf-fm du --strict` exits non-zero when a repo's cache entry is a link
  that does not resolve**, after printing its usual output (text, `--tree` or
  `--json`); with a repo argument, only that repo is checked. Without the
  flag `du` reports such repos (below) and still exits 0.
- **`cache::relocated_target_missing(repo_dir)` and
  `cache::repo_relocated_target_missing(repo_type, repo_id)`** tell a link
  whose target cannot be reached from an empty repo. They follow the link
  (`Path::exists`), since on Windows a dangling junction still opens as a
  reparse point. `CachedModelSummary` gains no field.
- **Docs: moving the disk itself** ([CLI reference](docs/cli-reference.md#moving-the-disk-itself),
  FAQ, cache tutorial). An outside copy (robocopy, Explorer, `cp` without `-a`,
  `rsync` without `-H`) turns hard links back into copies, so rerun
  `cache dedupe`. The links in the cache store a drive letter, so give the new
  disk the old letter before reconnecting the old one, or every link resolves
  to the old copy again.

### Changed

- **`cache verify` says `not cached` instead of `MISSING`** for a file on the
  Hub that was never downloaded, on each line and in the summary
  (`… 15 skipped, 10 not cached`). "MISSING" read as "lost". The exit status
  is unchanged, and `status` keeps its `MISSING` column.
- **`du` lists every relocated repo, whatever its size**, so a link to an
  empty directory shows as a `0 B` row instead of being left out.
- **`Cargo.toml` drops `homepage`**, which repeated `repository`; Rust 1.100's
  cargo warns that `package.homepage is redundant with package.repository`.
  crates.io still links the repository.

### Fixed

- **`du` left out every repo behind a link that does not resolve**, so a disk
  swap made repos vanish without a word: with `D:` unplugged, the maintainer's
  cache listed 71 repos and 459.29 GiB instead of 73 and 618.86 GiB, and `du`
  exited 0 (the [roadmap entry for the SSD-swap note](docs/roadmaps/cache-management-roadmap.md#v0131--du-names-the-links-that-do-not-resolve-the-2026-12-05-ssd-swap-)).
  Such a repo is now listed after every repo with bytes (its size cannot be
  read), so those keep the indices 0.13.0 gave them, with `—` for its size
  and files and `TARGET MISSING` after its target. A footer line says that
  its bytes are not counted and what to do. `--json` sets
  `"target_missing": true` on it (in `du`, `du --tree` and `du <repo>`), and
  `du --tree` and `du <repo>` say the same.
- **`cache path`, `cache verify` and `status <repo>` no longer call such a
  repo uncached**: they fail with an error naming the link and its target.
  `status` shows `TARGET MISSING` instead of `ok` (`"target_missing": true`
  in `status --json`), and so does the list of relocated repos `cache gc`
  skips, instead of `0 B`. The `cache delete` preview gives no `0 B` size
  and says that whatever is behind the link is not touched. A root-level
  repo behind such a link is accepted by its bare name (`du gpt2` said it
  was not a valid repo ID). `inspect --cached` still reports such a repo as
  having no cached files.
- **`Cargo.lock` picks up the dependency updates made since 0.13.0**, which
  reach `cargo install --locked`: among them `url` 2.5.9
  ([RUSTSEC-2026-0592](https://rustsec.org/advisories/RUSTSEC-2026-0592)) and
  `pin-project-lite` 0.2.19 (every earlier release was yanked). `quinn-udp`
  0.5.16 ([RUSTSEC-2026-0538](https://rustsec.org/advisories/RUSTSEC-2026-0538))
  is locked too, though it is never compiled into hf-fm.

## [0.13.0] — `cache move` relocates a repo to another disk

### Added

- **`hf-fm cache move <REPO_ID|N> <DIR> [--dry-run] [--yes] [--keep-original]`
  moves a cached repo to another disk and leaves a link to it in the cache**,
  in one command instead of `robocopy`, `sha256` and `mklink /J` by hand (the
  [junction addendum](docs/dogfooding-feedbacks/hf-fm-dogfooding-du-duplicates-cache-cleaning.md),
  finding 5). The repo lands in `<DIR>/<folder>` (`D:\hf-cache\models--org--name`),
  every file verified by SHA-256 on both sides. The cache entry becomes a
  junction on Windows, which needs no administrator rights, or a symlink
  elsewhere; `hf-hub`, `huggingface_hub` and every hf-fm command follow it.
  The original is deleted once the link is checked, or kept under
  `<cache>/.hf-fm-move/` with `--keep-original`.
  - **`--back`** brings a moved repo back into the cache and replaces the link;
    a repo already moved can move again to a new `<DIR>`, its old copy
    deleted (or kept).
  - The preview names the source and the destination, the bytes, the hard
    links and symlinks kept as they are, what an interrupted run already
    copied, the destination's free space, and what becomes of the original;
    `--dry-run` stops there, and otherwise it prompts once unless `--yes`. A
    numeric index prints the repo it resolved to, `--yes` or not; datasets and
    Spaces are addressed behind their Hub prefix (`datasets/org/name`,
    `spaces/org/name`).
  - A byte progress bar on a terminal, a line per file otherwise. The result
    states the source volume's free space before and after, and the change.
  - Interrupted, it resumes when run again, copying only what is missing;
    nothing in the cache changes until the copy is complete and verified.
    A move cut short during its swap is finished or undone by the next
    `cache move` of the repo; when it left the entry set aside, `--back`
    puts it back and does nothing more.
  - `du` and `du --tree` print a line for the bytes in `<cache>/.hf-fm-move/`
    (a kept original, or what an interrupted move left), which no listing
    counts, and their `--json` gains `move_leftover_bytes` (omitted when
    there are none). A 159 GiB kept original must not be invisible. A repo
    a move cut short left set aside there, which may be its only copy, gets
    a warning naming the command that puts it back instead of the advice to
    delete, and `--json` lists it under `stranded_moves`.
- **`cache::plan_move`, `cache::plan_move_back` and `cache::apply_move`
  (`apply_move_with_progress`): move a cached repo to another disk behind a
  link, and back.** The library half of `cache move`, asked for by the
  [junction addendum](docs/dogfooding-feedbacks/hf-fm-dogfooding-du-duplicates-cache-cleaning.md)
  (finding 5); the design and the maintainer's decisions are in the
  [cache roadmap](docs/roadmaps/cache-management-roadmap.md#v0130--cache-move-repo_id-dir-relocate-a-repo-to-another-disk).
  `plan_move` reads only: it refuses a repo with a download in progress, a
  repo holding a link that points outside it (`huggingface_hub`'s shared blob
  store), a destination inside the cache or already present, a destination on
  a network share (which a Windows junction cannot lead to), and a volume
  without room, and it counts what an interrupted earlier run already copied.
  `apply_move` first links the cache to its staging directory and reads a
  file through that link, so a destination the link cannot reach fails before
  any byte is copied; then it copies into `<DIR>/.hf-fm-move/<folder>.partial`.
  Each file is hashed with SHA-256 as it is copied, flushed, read back and
  hashed again, and gets its final name, modification time and permissions
  only when the digests agree. Hard links inside the repo stay hard links, so
  a deduplicated repo stays deduplicated. Then it swaps the cache entry for a
  link to `<DIR>/<folder>`, checks the tree through the link against the
  staged one (so a volume with coarse timestamps, such as FAT32 or exFAT,
  cannot fail the check), and drops the original, or keeps it with
  `keep_original`. On Windows the link is a junction, which needs no
  privilege, and a cache entry that cannot be set aside because a file inside
  it is open (a sharing or lock violation, a mapped file) is reported as in
  use, with what to do; on Unix the link is a symlink. A repo already behind
  a link moves again, and `plan_move_back` brings its bytes back into the
  cache.
  - **Interruptible.** A staged file with the source's length and
    modification time is trusted, so a rerun copies only what is missing. The
    cache entry set aside during the swap (`<cache>/.hf-fm-move/<folder>.swap`)
    is always whole, since an original is renamed away from that name before
    it is deleted. The next move of the repo puts it back, or finishes its
    drop once the new entry holds every file it holds; a link to a drive that
    is not connected is refused rather than restored over. Any failure before
    the swap leaves the cache untouched, and a swap that fails or does not
    read back is undone.
  - `cache::stranded_moves` names each repo an interrupted move left set
    aside and not put back (`StrandedMove`), which may be its only copy.
  - A blob whose content does not hash to the SHA-256 it is named by is moved
    as it is and reported (`MoveReport::name_mismatches`): the cache's copy
    was already corrupt.
  - `cache::move_leftover_bytes` totals what `.hf-fm-move/` holds in the
    cache (a kept original, or what an interrupted move left), which no
    listing counts.
  - New Windows dependency: `junction` 2.1.0 (MIT, MSRV 1.85), with default
    features off, so it never asks for the backup and restore privileges.
    Its `windows-sys` 0.61 was already locked; it adds `scopeguard`.

### Changed

- **`anamnesis` bumped `0.7.10` → `0.7.11`.** One pickup for hf-fm: a `GGUF`
  holding an `F8_E4M3` tensor (`ggml_type` 43, which llama.cpp's converter
  writes for a per-tensor-scaled `FP8` weight) used to be refused while
  anamnesis read its tensor-info table, so `inspect` could not open the file
  at all; it now lists it, with `F8_E4M3` as the dtype and one byte per
  element. `GgufType` is `#[non_exhaustive]` and hf-fm only prints a dtype's
  name, so no code changes here. anamnesis's other changes (dequantisation,
  and folding the per-tensor scale into the weight on `remember` and
  `convert`) are on paths hf-fm does not call. anamnesis 0.7.11 declares
  Rust 1.88, below hf-fm's 1.91.

## [0.12.6] — `cache dedupe` reclaims the duplicated Windows copies

### Added

- **`hf-fm cache dedupe [REPO_ID...] [--dry-run] [--yes] [--verify]`** reclaims
  the duplicated copies that `du`'s `DUP` column has named since v0.12.5
  ([#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21)):
  each snapshot file that holds the same bytes as its blob is replaced with a
  hard link to that blob, so every model stays and its second copy goes. With
  no argument it covers every cached model (models only, as `cache gc`); a
  numeric index is the `#` of the last `du`, and the repo each index resolved to
  is printed, `--yes` or not. It previews per repo the most it can reclaim
  (`up to`, since the plan pairs by length), prompts once unless `--yes`, then
  compares every copy with its blob byte for byte before replacing it, and
  reports what it reclaimed, the bytes it read and how fast, and every file it
  left alone with the reason. `--dry-run` previews without reading any file.
  `--verify` also hashes each copy against the SHA-256 its blob is named by and
  leaves a pair alone if they disagree; a git-stored file's blob, named by a git
  hash, is linked and counted as unchecked.
  - A repo with a partial download, or a download lock another process holds,
    is skipped whole, checked again before each file. The skip line points to
    `cache clean-partial` for a partial download, and says to run again later
    for a held lock.
  - A file another process has open is left alone as "in use by another
    process, or read-only". On Windows that includes a file opened without
    delete-sharing (how Python and most programs outside Rust open one), whose
    replacement Windows answers with "access denied".
  - The reclaimed figure can exceed `DUP` where two cached revisions copy one
    blob: `DUP` counts the blob once, and dedupe frees both copies. A copy that
    is itself hard-linked under several names is counted once, when its last
    name goes. The preview can exceed both where snapshot files share a length
    with fewer blobs than files: a file with no blob of its own is compared,
    left alone ("no blob of its length holds the same bytes"), and compared
    again by a later run, which then says "Nothing reclaimed".
  - A temporary link that an interrupted run left in `snapshots/`
    (`<name>.hf-fm-link.<pid>.tmp`) is listed by the next run and removed.
- **`du`, `du <repo>` and the `cache gc` preview point to `cache dedupe`** where
  a model repo holds duplicated copies. The footer's link to issue #21 is gone;
  copies in dataset and Space repos get no pointer, since the command takes
  models only.
- **`cache::plan_dedupe` and `cache::apply_dedupe`**
  ([#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21)):
  the library side of reclaiming the duplicated copies. `plan_dedupe(repo_id)`
  pairs every snapshot file that holds bytes of its own with the blobs of its
  length, reading no file, so `DedupePlan::reclaimable_bytes` is an upper
  bound. `apply_dedupe(&plan, verify)` compares each pair byte for byte and
  replaces the copy with a hard link to the blob that equals it (made under a
  temporary name and renamed over the copy, so the file is never missing), and
  returns a `DedupeReport`: what it linked and reclaimed, and each file it
  skipped with its reason (`DedupeSkipReason`: the blob is a symlink into
  `huggingface_hub`'s shared store, the bytes differ, the file is in use or
  read-only, the volume cannot hard-link, a download is in progress, or, with
  `verify`, the bytes do not hash to the blob's name). A repo with a partial
  download or a held download lock is left alone, checked again before each
  file. The plan and report types are `#[must_use]` and `#[non_exhaustive]`.

### Changed

- **A download on Windows no longer leaves an LFS file stored twice.** Where a
  symlink is refused (no Developer Mode, no elevation), the chunked path now
  makes a hard link to the blob, and falls back to a copy when that fails too,
  which in practice means a volume that cannot hard-link (FAT32, exFAT).
  `hf-hub`'s own path still writes a copy; after the download, the copy is
  replaced with a hard link to `blobs/<sha256>` when the listing names the
  file's SHA-256 and the two are byte-equal: never by name or length alone, so
  a blob of that name holding other bytes is not trusted. The step runs after
  the download is logged and outside the download timeouts, so
  it never turns a finished download into a timeout nor counts toward its
  throughput, and only for files the call fetched, never for cache hits.
  Non-LFS files (named by a git hash) may stay copies, for `cache dedupe`. On a
  fresh `julien-c/dummy-unknown`, the `hf-hub` path now leaves 2.2 KiB of
  copies instead of 276.5 KiB, and the chunked path none. The on-disk layout of
  new Windows downloads is therefore a hard link where it was a copy; `hf-hub`,
  `huggingface_hub` and candle-mi read it as before. Hard-linked names share
  their bytes: editing one in place changes the other, as a symlink always did
  on Unix. One copy can still appear: when a new revision's download fetches
  an etag an older revision already holds, the chunked path renames a new blob
  into place, and the older revision's pointer keeps the old file, now a copy,
  until the next `cache dedupe`.
- **The docs reclaim the copies instead of warning against it.** The cache
  tutorial gains a `cache dedupe` walkthrough captured from a `--release` build
  of `main` on the maintainer's cache (the dry run, the run of that very
  preview, and `du` after it: 763.22 GiB down to 609.07 GiB), the README a
  reclaim example and a command-table row, the CLI reference a *Cache dedupe
  flags* section, and the FAQ an entry on getting the space back. The v0.12.5
  warning against hard-linking the copies by hand is gone from the README, the
  tutorial, the FAQ and the CLI reference, since a hand-made hard link is now
  counted once, and the statements that Windows downloads hold every file twice
  (`upstream-differences.md`, `configuration.md`, the tutorial's two totals)
  now say until when. The v0.12.5 `du` and `gc` captures still show the cache
  before the reclaim; only their pointer lines were updated to v0.12.6's text.
- **New Windows-only dependency: `winapi-util` 0.1.11** (`Unlicense OR MIT`),
  for the file identity below. `std` exposes it only behind the unstable
  `windows_by_handle` feature, and this crate forbids `unsafe`. It was already
  in `Cargo.lock`, so no package is added; other platforms' builds are
  unchanged.

### Fixed

- **A hard-linked snapshot file is counted once on Windows**
  ([#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21)).
  `du`, its `DUP` column, `cache delete`'s figure and `cache gc` recognised one
  physical file under two names only on Unix, so on Windows a pointer
  hard-linked to its blob was counted twice (6.00 MiB for a 3 MiB file) and
  reported as a duplicated copy. They now read the file's volume serial number
  and file index there too. The identity also carries the file's length, on
  every platform, because a 64-bit file index is not guaranteed unique on ReFS.
  The price is one more open per file on Windows (with no access rights, so a
  file another process holds exclusively is still identified): on the
  maintainer's cache (72 repos, 2,839 files, 763 GiB) `du` takes 980 ms instead
  of 700 ms, warm, with identical output.

## [0.12.5] — `du` names the duplicates and lists dataset repos

### Added

- **`du` names the duplicated copies.** Since v0.12.2 every repo-level figure is
  bytes on disk, which put the second copy that `hf-hub` leaves on Windows
  (a snapshot file stored again beside its blob) inside the totals without
  saying so. On the maintainer's cache that was 154.16 GiB of 763.22 GiB, in 21
  repos, and no command reported it. `du` now has a `DUP` column beside `SIZE`,
  a footer (`154.16 GiB of 763.22 GiB are duplicated copies (21 repos)`) and
  `--sort dup`. The column appears only when some repo has copies, so a cache of
  symlinks (the usual Linux and macOS layout) prints exactly as before; under
  `--sort dup` the `#` stays each repo's rank by size, which is what `du <N>`
  takes. A blob counts as duplicated when a snapshot file of the same length
  that is neither a link nor the blob itself exists in the same repo, each blob
  pairing with one file; a blob that a symlink or hard link points at is not.
  No size floor: the figure matches the maintainer's independent scan (which
  used one above 1 MB) to 0.01 GiB.
- **`du --verify-duplicates`** hashes every duplicated copy and compares it with
  its blob's name, which for an LFS file is the SHA-256 of its content. It is
  slow by design (every copy is read once), reports each repo on stderr as it
  starts (a repo with an unreadable copy is warned about and the rest still
  counted), and says which copies differ (paired by length, not duplicates) and
  how many cannot be checked (git-stored files, whose blob is named by a git
  hash). On `bartowski/Mistral-7B-Instruct-v0.3-GGUF` it confirms the report's
  `sha256sum` of `Mistral-7B-Instruct-v0.3-IQ1_S.gguf`.
- **`du <repo>` attributes the gap in figures.** Where a repo holds more on disk
  than it lists, the three-way note ("a second copy of each, blobs that no
  snapshot points at, or bookkeeping") becomes the numbers it was naming:
  `duplicated copies 7.12 GiB · orphan blobs 0 B · partial downloads 0 B ·
  bookkeeping 140 B`. With the listed bytes they add up to `total on disk`; the
  fourth figure, partial downloads, is a branch the old note handled in a
  sentence of its own. Where they do not add up (symlinked entries sharing one
  blob across revisions, so the listing exceeds the disk), the old note stays.
- **`du` lists `datasets--` and `spaces--` repos**, so its total is the cache's
  (a cache holding 34.55 GiB of datasets had read 34.55 GiB short). They are
  addressed as `datasets/<org>/<name>` and `spaces/<org>/<name>`, the Hub's URL
  prefix, because a model and a dataset can share an `org/name`; the prefix is
  printed in the `REPO` column, so what you read is what you type. A `#` index
  works for them. `cache delete` accepts them; the other `cache` commands are
  for models and say so. `--json` gains `repo_type` per repo. `cache gc` still
  selects among models only, and its preview says how many dataset and Space
  repos, and how many bytes, it leaves out.
- **Root-level repos are addressable.** `du gpt2` and `cache path gpt2` were
  refused ("expected org/model") although `du` listed `gpt2` and the Hub serves
  it. A bare name now resolves when it names a cached model (`gpt2`,
  `bert-base-uncased`); a typo keeps today's error, and a name that only a
  dataset has says to ask for `datasets/<name>`. A repo argument is refused if it
  holds an empty or `.`/`..` segment, a backslash or a colon (on Windows a
  backslash separates path components, so `gpt2\..\..` would otherwise have named
  the directory above the cache), and `cache delete` re-checks that what it
  removes is a direct child of the cache. It applies to every command that
  takes a cached repo: `du`, `cache path`, `cache delete`, `cache verify` and
  `cache clean-partial`. The download commands, which go to the Hub and not to
  the cache, still require `org/model`; that is a separate gap.
- **`status` takes a `du` index**, as `du` and `cache path` do, instead of asking
  the Hub for a repo named `60`. The resolved ID goes to stderr.
- **`cache delete` takes several repos, and `--dry-run`.** Every argument is
  resolved first, then the repos are deleted, so one bad argument removes
  nothing; the list is de-duplicated (an index and an ID can name one repo).
  Every numeric index prints the repo it resolved to, with `--yes` too, which
  has no prompt to carry the safeguard: indexes are those of the last `du`, and
  they shift after each deletion. `--dry-run` prints what would go and what it
  frees without deleting or prompting. A deletion that fails does not stop the
  others; the command fails at the end if any did.
- **Relocated repos.** A repo moved to another disk and linked back (a junction
  on Windows, a symlink elsewhere) is marked in `du` with an arrow and its
  target, reported as `relocated_to` in `--json`, and shown in `du <repo>`.
  When the cache's bytes sit on more than one volume the footer says how many
  are on each (`By volume: C: 762.71 GiB · D: 525.44 MiB`; `volume_bytes` in
  `--json`). Every existing figure is unchanged: a relocated repo is still cache
  usage, and the volume line answers the other question, what frees the cache's
  own disk.
- **`cache delete` on a relocated repo removes the link and keeps the bytes**,
  saying where they are and that it frees none of them here. It used to refuse
  ("cache entry is a symlink; refusing to delete"), leaving such a repo to be
  removed by hand. `--with-target` deletes the bytes too: only from a directory
  named like the repo's cache folder (`models--org--name`) that holds a `blobs/`
  or `snapshots/` directory, checked for every argument before any is deleted,
  and always after a prompt that `--yes` does not answer. It is not atomic (bytes, then link: a failure
  between them leaves the link pointing at a partly emptied directory, which a rerun
  finishes or the flag-less form clears), and it follows a link chain to its end, removing only the
  outermost link. A link whose target has gone can now be
  removed. `cache gc` skips relocated repos, with a note: evicting one frees
  nothing on the cache's volume.
- **`cache gc` prints the duplicated bytes beside its proposal**, the figure
  `du`'s footer prints for the same cache, so a budget-driven eviction is not
  chosen blind: it deletes whole models to recover space that deduplication
  would recover without losing any. `gc` does not deduplicate.
- **Library:** `cache::cache_summary_all` (models, datasets and Spaces),
  `cache::verify_duplicates`, `cache::repo_usage_in`, `cache::cache_repo_usage_in`,
  `cache::repo_has_partial_in`, `cache::relocated_target`,
  `cache::repo_relocated_to` and `cache::volume_label`; `cache::RepoType` and, in
  `cache_layout`, `repo_folder_name_for`, `repo_dir_for`, `parse_repo_folder_name`
  and `split_repo_address`. `cache::RepoUsage` gains `duplicated_bytes`,
  `orphan_blob_bytes`, `partial_bytes` and `bookkeeping_bytes`.

### Changed

- **`du`'s total and `--json` values change** (`repo_count`, `total_bytes`,
  `total_files`, `repos[]`), because dataset and Space repos are now in them, as
  `du --json`'s values did in v0.12.2. `--json` also gains `duplicated_bytes`,
  `repo_type`, and for `du <repo>` the four figures above; no existing key
  changes meaning. A number that tracked `du`'s total for a model-only cache is
  now that of the whole cache.
- **`CachedModelSummary` gains `repo_type`, `duplicated_bytes` and
  `relocated_to`**, and has no `#[non_exhaustive]`, so code that builds one by
  hand needs the new fields, as in v0.12.2 (none of hf-fm's consumers does).
  `RepoUsage` is `#[non_exhaustive]` and gains its fields without a break.
  `cache_summary()` is unchanged: it lists models only, so `gc`, `status` and
  `clean-partial` cannot reach a dataset or let one resolve to the model of the
  same name.
- **The command line parses and runs on a 16 MiB worker thread.** The `clap`
  derive's command builder keeps every subcommand's arguments in one frame, and
  in a debug build on Windows it had come within two flags of the main thread's
  1 MiB: adding `du`'s two new flags overflowed the stack before `--version`
  could print. Release builds were not affected, but their margin is not
  something to depend on.

### Fixed

- **`du <N>` could name a different repo than the `#` printed.** The index was
  resolved against a list that, unlike `du`'s, kept zero-byte repos. `du`,
  `du --tree` and every index-taking command now share one listing.
- **Documentation:** `cache delete` and `cache gc` no longer leave the
  by-hand-hard-link trap unsaid. On Windows `du` cannot yet tell a hard-linked
  pointer from a copy, so a user who hard-links the copies with a script frees
  the bytes on the volume while `du` keeps reporting them and a later `cache
  delete` keeps promising to free them twice. Do not do that before the reclaim
  (v0.12.6, [#21](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/21))
  lands: the copies are reported now, and reclaimed there.

## [0.12.4] — TLS stack floors and advisory clean-up

### Security

- **Floors on the TLS stack: `rustls` 0.23.46 and `rustls-webpki` 0.103.16.**
  Two direct requirements in `Cargo.toml`, each with `default-features =
  false`, so they enable nothing beyond what `reqwest` already selects and
  no source file names either crate. Their only effect is that no
  dependency graph containing hf-fm can resolve below them, which a
  lockfile cannot do for a library consumer such as candle-mi: Cargo never
  reads a dependency's `Cargo.lock`. `rustls` 0.23.46 fixes
  RUSTSEC-2026-0346 to -0349; of those, -0349 (an unauthenticated
  ServerHello downgrading a resuming client's later connections to classical
  key exchange) applies to hf-fm, -0346 only if a session is formatted with
  `{:?}`, and -0347 (ECH) and -0348 (Brotli certificate compression) not at
  all, since neither feature is enabled. `rustls` 0.23.46 still accepts
  `rustls-webpki` from 0.103.14, so the second floor is not redundant:
  0.103.16 fixes RUSTSEC-2026-0382, certificate verification that may
  accept distrusted intermediates, which reaches every connection hf-fm
  makes. A library user whose lockfile is older runs `cargo update -p
  rustls -p rustls-webpki`.
- **Lockfile refreshed for three advisories no hf-fm build reaches.**
  `quinn-proto` 0.11.16 -> 0.11.19 (RUSTSEC-2026-0338 to -0342; recorded in
  `Cargo.lock` but in no graph hf-fm builds, which is why `cargo audit`,
  which reads the lockfile, reported it and `cargo deny`, which walks the
  graph, did not), `webpki-root-certs` 1.0.9 -> 1.0.11 (RUSTSEC-2026-0383; a
  `wasm32`-only dependency of `rustls-platform-verifier`) and `tokio` 1.53.2
  -> 1.54.1 (RUSTSEC-2026-0386, an `unsound` warning about `AsyncFd`, which
  hf-fm does not use). Lockfile only, with no requirement, because there is
  nothing to protect a consumer from.

### Changed

- **The `zip` dev-dependency is gone** (RUSTSEC-2026-0367 to -0369, fixed
  only in `zip` 9). It served one test helper, `make_in_memory_npz`, which
  now writes its `STORED` archive by hand, with the CRC-32 from `flate2::Crc`
  (already a direct dependency); an archive from the new writer passes
  Python's `zipfile.testzip()` and loads with `numpy.load`. Test-only: no
  effect on the published crate or on the binary.

- **`[profile.dev]` keeps line tables, not full debug info.** With full debug
  info the `basic` and `bench` examples failed to link with MSVC on Windows
  (`LNK1140: program database limit exceeded`) once the lockfile took
  `serde_json` 1.0.154, so a local `cargo test` could not finish; the examples'
  PDB is 2.4 GiB even at line-table level, so there was little room left.
  Backtraces keep function names and line numbers and breakpoints work; a
  debugger no longer shows local variables. Development only: no effect on
  the published crate or on a release build.

- **`hypomnesis` bumped `0.2.14` → `0.2.15`**, in the runtime and the dev
  entry alike (the `cli` feature's one GPU dependency). One change reaches
  `inspect --check-gpu`: when `NVML` loads but cannot start or count (for
  example `NVML_ERROR_LIB_RM_VERSION_MISMATCH` after a driver upgrade
  without a reboot), `device_info` now returns `HypomnesisError::Nvml`, naming
  the call and the code, where 0.2.14 returned `NoGpuSource` and the check
  read as "no GPU". On Windows, a `DXGI` count of zero no longer stands in for
  a broken `NVML` either, which matters for `TCC`-mode datacenter GPUs. The
  existing `NVML backend reported: …` rendering already prints it. The rest
  of 0.2.15 (`process_name`, `hmn ps` and `hmn watch` on multi-GPU nodes, a
  fake `NVML` for CI) is `hmn` surface that this crate's
  `default-features = false` pin never compiles.

### Fixed

- **`--check-gpu`'s no-GPU message named `DXGI` on Linux.** `NoGpuSource`
  read `no NVIDIA device detected (NVML / DXGI / nvidia-smi not usable)` on
  every platform but macOS, though `DXGI` exists only on Windows, so a Linux
  node that lost its GPU read as though a Windows backend had been tried.
  `hypomnesis` 0.2.15 corrected its own text for the same reason. The
  message now names the backends of the platform it runs on: `NVML /
  nvidia-smi` on Linux and elsewhere, `NVML / DXGI / nvidia-smi` on Windows
  (unchanged), `Metal / NVML / nvidia-smi` on macOS (unchanged). A test pins
  each platform's text.

## [0.12.3] — Inspect API ergonomics and growing read-ahead

### Added

- **`_with_config` twins for the eight cache-first `inspect` entry points
  that take a repo id**: `inspect_safetensors_with_config`,
  `inspect_gguf_with_config`, `inspect_npz_with_config`,
  `inspect_pth_with_config`, `inspect_repo_safetensors_with_config`,
  `fetch_model_config_with_config`, `fetch_adapter_config_with_config` and
  `fetch_shard_index_with_config`, all in `inspect`. Each takes the same
  `repo_id` (and `filename`) as its original, then a `&FetchConfig`, and
  reads three of its settings: the token, the revision, and `output_dir` as
  the root of the cache-first lookup, so a file downloaded with that same
  config is found where the download put it. The originals look only in the
  default cache, so a caller downloading into a custom `output_dir` silently
  lost cache-first inspection and paid range requests for files already on
  disk; and a caller holding a `FetchConfig` could not hand its token to
  `inspect`, its fields being crate-private, which is why candle-mi re-read
  `HF_TOKEN` itself (finding 2 of the
  [NPZ adoption report](docs/dogfooding-feedbacks/candle-mi-npz-range-inspect.md)).
  A twin also has no adjacent `token` / `revision` arguments for a
  transposition to swap; the originals keep theirs. The config's other
  settings have no meaning for a header read and are ignored. The cache-only functions
  (`inspect_*_cached`, `fetch_*_cached`, `list_cached_*`) still read the
  default cache; the roadmap tracks them by name.

- **`FetchConfig::token()`, `revision()` and `output_dir()`**, beside the
  existing `concurrency()`, `connections_per_file()` and
  `chunk_threshold()`. `token()` returns only an explicit token: `None`
  means a request resolves one implicitly, as it has since v0.12.2.

- **The `inspect` entry points at the crate root, and named where a caller
  looks.** The eight cache-first entry points and their eight twins are
  re-exported beside `HttpRangeReader`, which had been the only
  remote-inspect item at the root, so `hf_fetch_model::inspect_npz` works
  as well as `hf_fetch_model::inspect::inspect_npz`. The crate docs'
  *Inspect Before Downloading* section, the README's library quick start,
  the inspect tutorial and the configuration guide now name them, with a
  measured example: reading a 288 MiB GemmaScope `params.npz` that is not
  cached took 8 range requests and 84 KiB. `http_range`'s module docs open
  by pointing at them, and `inspect_npz` answers to the rustdoc search
  alias `range_reader`. Three candle-mi sessions had missed `inspect_npz`,
  and two wrote a wrong API into its source (finding 1 of the NPZ report).

### Changed

- **Growing read-ahead: a large `.gguf` header inspects in under 20 range
  requests.** `RangeReader` now doubles its window while a read continues
  exactly where the last window ended, from the caller's size up to the new
  `MAX_READAHEAD_BYTES` (1 MiB), and starts again at the caller's size after
  any seek. anamnesis reads a GGUF header through a 64 KiB buffer, so its
  tokenizer arrays had cost one range request per 64 KiB: 201 of the 256
  allowed for `gpt-oss-20b`'s 12.4 MiB header and 202 for
  `Llama-4-Scout`'s, so a vocabulary about a quarter larger would have
  failed with `range request cap exceeded`. Measured on the real files
  (median of three runs, v0.12.2 against this build; eleven files in all in
  [the case study](docs/case-studies/remote-gguf-read-ahead.md)):

  | GGUF | before | after | speed-up |
  |---|---|---|---|
  | `ggml-org/gpt-oss-20b-GGUF` | 201 requests, 74.1 s | 18 requests, 6.8 s | 11.0× |
  | `unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF` | 202 requests, 76.0 s | 18 requests, 6.5 s | 11.7× |
  | `unsloth/Qwen3.5-4B-GGUF` | 170 requests, 61.6 s | 16 requests, 5.9 s | 10.4× |
  | `bartowski/zed-industries_zeta-2-GGUF` (Q4_K_M) | 98 requests, 35.3 s | 12 requests, 4.5 s | 7.9× |
  | `bartowski/SmolLM2-135M-Instruct-GGUF` (Q2_K) | 30 requests, 11.2 s | 7 requests, 2.3 s | 4.8× |

  The last window reads at most 1 MiB past the header (0.94 MiB at most
  above). The 32 MiB byte budget is now the limit that binds: a header up
  to about 31.9 MiB inspects, two and a half times the largest measured,
  and a larger one fails with `range transfer budget exceeded` (the FAQ
  says what to do then). A grown window never spends budget a fixed one
  would not have: near the limit it falls back to the caller's size.
  `.npz`, `.pth` and safetensors headers, which seek or arrive in one read,
  are unchanged; `hf-fm peek`'s forward scans and `quants --fits`' header
  reads take fewer requests too.

- **Every `inspect` listing ends with the same labelled footer.** v0.10.2
  gave the single-file listing a labelled two-line footer (`Showing 6 of
  112 tensors matching filter "gate_proj" (898 tensors total, limit: 6).`
  then `Param counts: …`), because the terse slash form left the reader
  to map `6/112/898` back to shown, matching and total. The multi-shard
  table, `--tree` and the multi-file summary kept the slash form
  (`5/291 tensors shown, 811.6M/8.25B params (limit: 5)`). All four now
  print their footer through one helper, so they cannot drift apart again.
  The unfiltered, untruncated footer (`291 tensors, 8.25B params`) is
  unchanged, and a filtered multi-file summary names its file count
  (`(in 4 files)`). A script that parsed the slash form needs the labelled
  one; `--json` output is unaffected.

- **The two range-budget errors name how to raise the cap.**
  `range request cap exceeded (…)` and `range transfer budget exceeded (…)`
  already stated the cap they hit; both now end with `(a caller can raise the
  cap with HttpRangeReader::open_with_limits or RangeReader::with_limits)`, so a
  library caller who trips a cap legitimately learns that refusing is
  configurable. `HttpRangeReader::open_with_limits`' doc now states the
  defaults as numbers (256 requests, 32 MiB) and calls them caps, not the
  expected spend: its old wording, "a handful of requests, well under
  1 MiB", was read as the cap during candle-mi's NPZ adoption (finding 4 of
  [its report](docs/dogfooding-feedbacks/candle-mi-npz-range-inspect.md)).
  That wording was also wrong for `.gguf`, whose header carries the
  tokenizer's vocabulary and took tens to a couple of hundred requests
  before growing read-ahead (above); the docs now give the spend per
  format.
  Code matching either message on its text keeps working if it matches the
  start, which is unchanged.

### Fixed

- **A commit-hash revision finds its cached snapshot.** `hf-hub` and
  Python's `huggingface_hub` write no `refs/<sha>` file when the revision is
  itself a commit hash, since it already names its snapshot directory, and
  hf-fm resolved every revision through that file alone. A snapshot pinned
  that way therefore read as not cached: `inspect --cached`, the cache-first
  lookup of every `inspect` entry point (the new twins included), `status`,
  `list-files`, `cache path`, `cache verify` and the download plan all
  missed files already on disk when given `--revision <sha>`. A snapshot
  hf-fm's own multi-connection path had touched was found, because that
  path writes the ref itself. `cache::read_ref` now resolves a
  40-hex-digit revision to itself when `snapshots/<sha>/` exists, as
  `hf-hub` does; a refs file, when present, still wins. Found by the
  v0.12.3 consistency pass.

- **No panic on stderr after a failed multi-shard read.** When one shard of
  `inspect_repo_safetensors` failed (for instance `diff` over the network,
  on a transient connection error), the others were aborted, but aborting a
  task does not stop the blocking thread its header read runs on. Those
  reads kept sending requests, and once the runtime began shutting down
  they panicked inside `tokio`'s timer, printing "A Tokio 1.x context was
  found, but it is being shutdown" after the real error. Now no further
  shard starts after the first error, and the ones already running are
  awaited before it is returned.

- **`inspect --tree` lines up its leaf columns.** Within each sibling group
  the leaf rows padded their names and dtypes, but printed shapes unpadded
  and sizes ragged, so `8.00 MiB` and `32.00 MiB` ended in different
  columns. Shapes are now padded and sizes right-aligned to the group's
  widest, as the README's `--tree` example had shown since v0.9.6: that
  block had been aligned by hand, and the tool never printed it so. The
  README's two `inspect` examples and every `inspect` capture in the
  inspect tutorial are re-captured from this build; several also predated
  the current footers, and both `--check-gpu` blocks are now taken back to
  back so their verdicts compare on one GPU state.

- **No trailing spaces in the multi-shard `--limit` table.** Its last
  column, `Shard`, was padded to the longest shard name, so the header row
  (and any row with a shorter name) ended in spaces. It now takes no
  padding.

## [0.12.2] — Honest disk accounting

### Added

- **`quants --fits --cache-headers`**, the header cache for `--fits`'s
  offload plans. `--fits` reads the GGUF header of every over-budget
  candidate, and narrowing down means rerunning it: against
  `poolside/Laguna-XS-2.1` at `--fits 16GiB --reserve 2.5GiB`, that is 76
  headers from 48 sibling repos, and one measured at 59 range requests and
  3.56 MiB, so some 4,500 requests per run.
  Run anonymously, a second run a few minutes later, still contacting the
  Hub for every one of those headers, was refused with `429 Too Many
  Requests` on every row. With the flag, each header goes
  through the same cache `inspect --cache-headers` uses, so the two share
  entries, and stderr reports `N of M read from the header cache`. Measured:
  the second run read 76 of 76 from the cache and printed the same table,
  its only requests being discovery's search and listings. The 76 entries
  took 5.77 MiB, which `du` shows as 12 header-only repos. Off by default,
  like `inspect`'s flag, and it requires `--fits`. A CLI test checks the
  `--fits` requirement and the help text; the end-to-end runs were done by
  hand, being too heavy for the test suite.

- **`auth::resolve_token(explicit)`**, the token a request carries: the
  explicit one, or else the implicit one the Python tools would use (see
  Changed below). Every client in the crate resolves its token through it,
  so it answers "which token will hf-fm send?" exactly; downstream code that
  reads `HF_TOKEN` itself can call it instead.

### Changed

- **`anamnesis` bumped `0.7.7` → `0.7.10`.** Three releases, and not a routine
  refresh: 0.7.9 is the Phase 7.9 security-audit remediation and 0.7.10 adds
  three `GGUF` block types plus NVIDIA `NVFP4`. Two items change the numbers
  this crate prints, and one changes which files it can read at all.
  - **`inspect`'s dequantised size for `GPTQ` / `AWQ` was 8x too small** at
    4-bit (4x at 8-bit). Upstream counted the `I32` elements of `.qweight`
    rather than the `32 / bits` weights packed into each. `QuantInfo`'s
    `dequantized_bytes` reads that figure straight through
    (`inspect.rs:491`), so `inspect`'s `Size:` line, and any budget a user
    sized from it, understated every 4-bit `GPTQ` / `AWQ` checkpoint by 8x.
    The figure is now correct, and upstream holds it equal to the bytes
    `remember` actually writes for every reference fixture. **Anyone who
    recorded a `Size:` figure for a 4-bit model from an earlier hf-fm should
    re-read it.**
  - **safetensors tensors merely *named* like a scale are no longer dropped.**
    A tensor ending `_scale` (or `.scales`, `.weight.absmax`, `.SCB` under
    their features) was treated as a quantisation companion by name alone, and
    companions are consumed by dequantisation rather than reported, so a
    model's own `logit_scale` or `layer_scale` vanished from `inspect`'s
    tensor list and its size. `google/siglip-base-patch16-224` lost its
    `logit_scale` this way. A scale now counts as a companion only when a
    quantised tensor exists for it under a name its scheme uses, so tensor
    counts and sizes rise slightly for affected models. Real `FP8` / `GPTQ` /
    `AWQ` / `BnB` checkpoints are unaffected.
  - **`GGUF` `NVFP4`, `Q1_0` and `Q2_0` (`ggml_type` 40, 41, 42) now parse.**
    Before, any file holding one was refused while reading the tensor-info
    table (`unknown ggml_type discriminant 40`), so `inspect` could not run on
    it at all, remote or cached. `NVFP4` is already on 100+ Hub repositories,
    this cache among them. Upstream cross-validated all three against
    `ggml-quants.c` itself at 0 `ULP`, and now has a weekly job diffing its
    type table against llama.cpp `master`, which is the drift that caused this.
  - **NVIDIA `ModelOpt` `NVFP4` safetensors are no longer misread.** With the
    `bnb` feature this crate enables, they reported as fine-grained `FP8` at
    half their real size. 0.7.10 adds a zero-dependency `nvfp4` feature for
    them; **this crate does not enable it yet**, so such a checkpoint is now
    recognised and refused by name instead. A clear refusal beats a confident
    wrong number, and enabling the feature is a candidate for this release
    (see the `bnb` / `gptq` / `awq` rationale in `Cargo.toml`, which applies
    unchanged).

  The 0.7.9 hardening lands on every path this crate drives, at no cost here
  because all of it is validation: `GGUF` overlapping tensor ranges and a
  non-power-of-two `general.alignment` are refused; a `.pth` zero-stride view
  that materialised 4 EiB from a 380-byte file, an uncapped tensor rank, an
  uncharged pickle `MARK` stack and a tied-storage materialisation ratio are
  all bounded; an `NPZ` `STORED` entry must declare equal compressed and
  uncompressed sizes, and a declared size is no longer allocated before the
  bytes exist. Two further items are outright wins: every `AnamnesisError`
  now renders through one helper that escapes control and bidi characters and
  cuts at 2048 characters, which closes the same terminal-rewriting and
  log-forging vector in **this** crate's output, since `hf-fm` prints those
  messages; and safetensors header processing is no longer quadratic in the
  tensor count (40 000 tensors go from 1.85 s to 80 ms), which the repo-level
  `inspect` aggregation pays per shard.

  Inert here: the `ParseLimits` materialisation bounds and
  `max_item_count` now counting safetensors tensors, because this crate calls
  the limit-free entry points and `ParseLimits::default()` is unbounded on
  every axis; and the `amn` CLI's `--force`, atomic writes, `0600` output
  modes, input-as-output refusal and thread-pool changes, because this crate
  never writes through anamnesis. `QuantScheme::Nvfp4` is additive and cannot
  reach us: `QuantInfo.scheme` deliberately stores `QuantScheme`'s `Display`
  string rather than matching variants.

  One local fix was required. 0.7.9 cross-checks a `.pth`'s pickle storage
  keys against the archive's entries at parse time, which the offline
  `pth_front_matter_over_range_reader_reads_metadata_not_data` fixture did not
  satisfy: its synthetic `ZIP` carried one `archive/data/bulk` entry while the
  real `data.pkl` inside it views storages `0` and `1`. The fixture now
  declares `archive/data/0` and `archive/data/1`, with a comment recording
  that the names are load-bearing. The test's actual property, that
  front-matter parsing transfers metadata and not tensor data, is unchanged
  and still asserted.

- **`hypomnesis` bumped `0.2.11` → `0.2.14`.** 0.2.12 is largely the remediation of
  upstream's 2026-09-26 duplicate-code audit, verified behaviour-preserving
  there (outputs byte-identical, `DXGI` / `NVML` debug traces identical to the
  previous commit), plus `hmn watch --filter` / `--min` and a `start` record on
  `hmn watch --json`, all of which are `hmn` CLI surface that this crate's
  `default-features = false` pin excludes and never compiles. One item is a
  genuine fix for `hf-fm`: the `DXGI` per-index lookups (`query`,
  `adapter_name`, `adapter_luid`, `adapter_dedicated_video_memory`) no longer
  abort the whole adapter walk when one adapter earlier in the raw enumeration
  order fails its `IDXGIAdapter` cast or `GetDesc`. v0.2.10 had fixed that for
  two other walks and missed these four, so on a Windows machine with, say, an
  iGPU carrying a half-installed driver ahead of a healthy NVIDIA card,
  `inspect --check-gpu` could silently lose the reading, the friendlier adapter
  name and the dedicated-capacity figure for the card it should have found.
  `HypomnesisError::Pdh`'s `Display` text also changes to the `<noun>
  <problem> (<context>)` form; nothing here matches on it (checked).
  `Snapshot::ram_mb` becoming a `const fn` is additive and uncalled here, and
  `test-helpers` still exposes the `GpuDeviceInfo::builder()` that this crate's
  fit / miss `JSON` fixtures use. Both the runtime and the dev-dependency
  entries move together, as the `test-helpers` comment in `Cargo.toml`
  requires.

  **The floor moves to 0.2.14, and this time it must.** 0.2.14 adds a known
  variant, `ProcessListDenied`, to the `#[non_exhaustive]` `HypomnesisError`.
  This crate denies `clippy::wildcard_enum_match_arm`, so the `_` arm in
  `gpu_check.rs`'s `friendly_error` now caught a known variant, and
  `--all-features` clippy failed on stable and on 1.91 alike. The default
  pass cannot see it, since `gpu_check.rs` compiles only into the `cli`
  binaries. It was never a user-facing break, being a lint: `cargo install`
  already resolves 0.2.14 and builds and runs correctly. `ProcessListDenied`
  now joins `Ram` / `Io` / `Pdh` in the arm for errors that should not
  surface from `device_info`; hypomnesis returns it only from
  `gpu_processes` / `gpu_process_listing`, only on macOS, and this crate
  calls neither. Naming the variant is what makes the floor raise mandatory
  rather than tidy: against 0.2.13 or 0.2.12, both admitted by the old
  floor, this crate no longer compiles (`E0599`, checked), so a downstream
  lockfile holding either would have broken on the next release instead of
  being moved up to 0.2.14.

  Otherwise 0.2.13 and 0.2.14 are additive here, checked against the library
  diff between their tags rather than their changelogs. 0.2.13 adds
  `process_exists`; 0.2.14 adds `gpu_process_listing` /
  `GpuProcessListing`, a sandbox-aware macOS process walk (a new `kinfo.rs`,
  with no `unsafe`) and a Metal arm in `bounds_check`, while its `nvml.rs`,
  `pdh.rs` and `spill.rs` changes are test-only. That Metal arm reaches
  `inspect --check-gpu` on Apple Silicon: an out-of-range index now reads
  `index 1 out of range (have 1 device)` where it fell through to
  `NoGpuSource`. On Windows and Linux every path this crate calls is
  unchanged after `cfg` removal, and measured on an RTX 5060 Ti,
  `--check-gpu` reports the same name, total, device count and
  `spill_measurable` before and after, the total matching `hmn` 0.2.14's own
  reading to the MiB.

  One gap remains, and it predates this bump: `friendly_error` renders
  `NoGpuSource` with its own `"no NVIDIA device detected (NVML / DXGI not
  usable)"`, which names backends a Mac does not have, so 0.2.14's
  platform-correct `NoGpuSource` text does not reach `hf-fm` users.

  `cargo update` touched exactly the named packages and nothing else, in both
  steps. Full local CI is green for the bumps together on **rustc 1.99.0**:
  `cargo fmt --check`, `cargo clippy --all-targets` and
  `--all-targets --all-features`, `cargo test` and `cargo test --all-features`
  (641 results over nine suites, of which 485 distinct: the dual-bin
  `src/bin/main.rs` runs its 156 once per binary target), `cargo +1.91 clippy`
  in both feature sets, and the two release-time gates run early because new
  dependency versions are what they exist for: `cargo audit` clean, and
  `cargo deny check` reporting advisories, bans, licences and sources all ok.

- **`dirs` requirement raised from `6` to `7`** ([#15](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/pull/15)).
  The whole difference between the two releases is one Windows line:
  `preference_dir()` moved from the local to the roaming application-data
  folder. hf-fm calls only `dirs::home_dir()`, which resolves the HF cache
  directory and is unchanged, so no cache moves. `dirs` 6 stays in the
  dependency tree all the same, because `hf-hub` → `hf-xet` → `xet-runtime`
  → `shellexpand` still requires it; the two copies share `dirs-sys` 0.5.

- **`hypomnesis` is now an optional dependency, enabled by the `cli`
  feature.** Its one caller, the `inspect --check-gpu` verdict in
  `src/gpu_check.rs`, is compiled into the binary only, yet every library
  build compiled `hypomnesis` and its GPU bindings too. Library consumers
  (candle-mi builds hf-fm with `indicatif` only) no longer do: on Windows
  that drops `hypomnesis` and `libloading` from their build. No public API
  changes, since no library item exposed a `hypomnesis` type, and
  `Cargo.lock` is unchanged.

- **Without a token, requests now carry the one the Python tools would
  use.** When no token is given (`--token`, `FetchConfigBuilder::token`),
  the token comes from `HF_TOKEN`; else the legacy `HUGGING_FACE_HUB_TOKEN`;
  else the token file, which is `HF_TOKEN_PATH`, or `token` under `HF_HOME`
  (default `$XDG_CACHE_HOME/huggingface`, then `~/.cache/huggingface`), where
  `hf auth login` writes it. `HF_HUB_DISABLE_IMPLICIT_TOKEN` set to
  `1`/`on`/`yes`/`true` turns the lookup off; an explicit token is still
  sent. These are `huggingface_hub`'s rules, read in its 2.2.0 source, minus
  its OIDC, Colab and OAuth-refresh sources (`auth` module docs).
  - **Why.** hf-fm used to hand `hf-hub` no token when none was given, and
    `hf-hub` 1.0 then looked for one with rules of its own while hf-fm's own
    clients stayed anonymous. One download could therefore mix authenticated
    `hf-hub` requests (the listing, single-connection downloads) with
    anonymous ones (metadata, chunked downloads, inspect). A gated download
    was refused up front, since the pre-flight saw no token, even with a
    stored `hf auth login` token. A *private* repo, on Linux and macOS,
    downloaded only by accident: hf-fm's anonymous metadata request failed,
    which turned chunked downloads off, and every file then went through
    `hf-hub`, which had found the token file. On Windows `hf-hub` never
    found the token file at all, since it looks under `HOME`. `hf-hub` 1.1,
    merged upstream but not yet released and accepted by `hf-hub = "1.0"`,
    reads no environment whatsoever, which would have turned that accident
    into failed downloads.
  - **Now** the token is resolved once by these rules and given to every
    client, `hf-hub`'s included, and `hf-hub`'s endpoint is pinned to
    `https://huggingface.co`, where hf-fm's own requests go: `HF_ENDPOINT`
    no longer redirects half of a download to a mirror. The gated-model
    pre-flight and the CLI's gated-repo diagnosis judge the token that will
    actually be sent, and suggest `hf auth login` alongside `HF_TOKEN` and
    `--token`.
  - **What changes for a user:** with a stored `hf auth login` token and no
    `HF_TOKEN`, hf-fm is now authenticated where it used to be anonymous,
    which also lifts the anonymous rate limit. Library callers that pass no
    token now send one whenever one is configured, as the Python library
    does. `token_from_env()` keeps reading `HF_TOKEN` explicitly, which
    matters only under `HF_HUB_DISABLE_IMPLICIT_TOKEN`. The CLI, which used
    to read `HF_TOKEN` itself and pass it on as an explicit token, now
    passes only `--token` and leaves `HF_TOKEN` to this lookup, so
    `HF_HUB_DISABLE_IMPLICIT_TOKEN` makes a CLI run anonymous too, as in
    Python. The three requests that bypassed every token, with a bare
    client (`discover::fetch_model_card`, behind `info` and the gated-model
    checks; `discover::discover_new_families`; the legacy
    `discover::fetch_repo_sizes_concurrent`), now use the crate's client,
    with its token, connect timeout and `User-Agent`. An explicit token is
    sent exactly as given, never cleaned, so a malformed one still fails
    loudly. Eleven unit tests pin every rule, with the environment
    injected, since changing the process environment needs `unsafe`, which
    this crate forbids.

### Fixed

- **`du`, `status`, `cache gc` and `cache delete` all under-reported disk
  usage, because the walk behind them counted `snapshots/` and never
  `blobs/`** ([#16](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/16)).
  The `HuggingFace` layout stores each file's bytes once under
  `blobs/<etag>` and puts a pointer at `snapshots/<commit>/<filename>`;
  `walk_repo_files` opened the snapshots directory alone, so the bytes the
  blobs hold were invisible to every surface built on it. On the reporting
  machine, a 76-repo cache read as **636.16 GiB against 825.41 GiB actually
  on disk**, with 189.25 GiB uncounted. The error always made the cache look
  smaller than it is, which is the wrong direction for a number people use to
  decide what to delete.

  It was wrong in **two different ways**, by different amounts, depending on
  what the pointer is:
  - Where the pointer is a **copy** of its blob (on Windows, where `hf-hub`
    always copies, never trying a symlink, and this crate's `symlink_or_copy`
    falls back to `std::fs::copy` when a symlink is refused, as it is without
    `SeCreateSymbolicLinkPrivilege`), the repo holds the same bytes
    twice and only one copy was counted, so it reported about half. A 5.18 GiB
    model in a directory holding 10.36 GiB read as 5.18 GiB.
  - Where the pointer is a **symlink**, the usual Unix layout, it was far
    worse and the issue did not catch this half. The size came from
    `DirEntry::metadata`, which `std` documents as "equivalent to calling
    `symlink_metadata`", so it returned the length of the link's *target
    path* rather than the file's size, and the blob holding the real bytes
    went uncounted as well. Measured on Linux: a 1 MB file reported **20
    bytes**, the length of `../../blobs/deadbeef`. A symlinked cache
    therefore reported a rounding error, not half.

  `walk_repo_files` now walks `blobs/` first, recording each blob's identity,
  then `snapshots/`, where a symlink contributes none of its own bytes and a
  hard link to an already-counted blob contributes none either. The result is
  what `cache delete`'s `remove_dir_all` actually frees, so its preview and
  its `Freed ...` line finally agree with what leaves the disk — previously
  it would free 10.36 GiB and print `Freed 5.18 GiB`.

  **No public API changed.** `CachedModelSummary::total_size` was already
  documented as "Total size on disk in bytes" and `repo_disk_usage` is already
  named for it; the fix makes both true rather than altering either
  signature. `du`'s own footer already promised that "the total above still
  reflects real bytes on disk across every cached file", which now holds.
  Note that the per-file listing and the total no longer sum to each other on
  a copy layout, deliberately: the listing shows the repo's *logical* files
  and the total shows *physical* bytes, and on Windows those genuinely differ
  by the duplication. Both docs say so. An interrupted download's
  `.chunked.part` temp blobs, which live in `blobs/`, now count as well, at
  the full length they are preallocated to. On Windows that length is
  allocated (measured: extending a file to 4 GiB took 4 GiB of free space),
  so it is what they occupy and what `cache delete` frees; on filesystems
  that keep the unwritten part sparse, such as ext4, the figure runs ahead
  of real usage until the download finishes. Before, they did not count at
  all, so a repo mid-download read as its finished files alone. A dedicated
  test pins this.

  Fixed alongside, from the same root cause: the per-file sizes
  `cache_repo_usage` reports are now resolved through the pointer, so on a
  symlinked cache `du <repo>` listed every file at a few dozen bytes and now
  lists what they hold. That also fed `discover::gguf_size_range`, whose
  `min to max` quant-alternative ranges were computed from symlink lengths on
  those caches and are now computed from real sizes.

  **One documented limitation.** Hard links are deduplicated on Unix via
  `(st_dev, st_ino)`, and not on Windows, where `nFileIndex` is reachable only
  behind the unstable `windows_by_handle` feature or through an `unsafe` Win32
  call that this crate's `unsafe_code = "forbid"` rules out absolutely
  (`forbid` cannot be lifted by an inner `allow`). This costs nothing today:
  nothing in the stack creates a hard link, since `symlink_or_copy` here and
  `hf-hub`'s own pointer writer each only ever symlink or copy, so a hard link
  can exist only if someone made one by hand, and it would then be counted
  twice. `physical_id`'s docs say so, and say to revisit this
  alongside any change that starts creating hard links (such as #16's own
  suggestion of hard-linking pointers to halve this cache's footprint).

  **Eight new tests, verified to discriminate.** Four run everywhere (a
  snapshot copy plus its blob; blobs with no snapshot, the interrupted-download
  case; an empty repo; nested snapshot paths) and four are `#[cfg(unix)]` (a
  symlinked pointer counted once at its resolved size; a hard-linked pointer
  counted once; a dangling pointer tolerated at zero; a symlink *inside*
  `blobs/` not followed, so a crafted cache cannot charge a repo for bytes
  outside it). The existing cache tests missed all of this because every
  fixture was built with plain `File::create` writes (regular files, usually
  no `blobs/` at all), so they encoded the same assumption the code made
  instead of the layouts the filesystem actually produces.

  Because the dev machine is Windows and `CLAUDE.md`'s *Known CI Blind Spots*
  notes that `#[cfg(unix)]` code cannot even be type-checked there, the four
  Unix tests were not left to CI: the four walk functions were extracted
  verbatim into a dependency-free harness and **compiled and run on real
  Linux (ext4) through WSL2**, where all eight pass. The same harness built
  against the pre-fix code from `git HEAD` fails **7 of the 8**, which is what
  shows the tests discriminate rather than decorate. The eighth, the
  hard-link case, passes on the old code by coincidence: counting the
  snapshot entry and ignoring the blob happens to give the right answer there.
  That is a fair illustration of why the set matters and no single case would
  have done.

  **Found by a consistency pass over this same fix: the root cause had two
  more expressions, both user-visible, neither in the issue.** Reading a
  file's size with `DirEntry::metadata().len()` is wrong anywhere a snapshot
  tree is walked, and three places did it:
  - `inspect::collect_matching_names_sizes`, behind the **public**
    `list_cached_tensor_files` / `list_cached_safetensors` and so behind
    `inspect --list`, its numeric-index and `--pick` flows, and any downstream
    consumer of those two functions. On a symlinked cache every tensor file
    was listed at the length of its pointer's target path.
  - `walk_dir_size`, behind the post-download summary line at three call
    sites. Measured on Linux: a 1 MB download reported **7 bytes**, the length
    of `../blob`. In practice the line usually printed nothing at all, being
    guarded on `total_bytes > 0`, which is presumably why it went unnoticed.

  Both now go through one documented primitive, `cache::resolved_file_size`
  (new, `pub` so the binary can reach it, the same reason
  `discover::fan_out_bounded` and `inspect::resolve_cached_path` are public).
  Its docs carry the reason, so the next snapshot walk does not repeat this.
  `walk_repo_files` deliberately keeps its own richer logic and says why it
  does: it needs each entry's link status, mtime and physical identity, not
  just its size. The two remaining `DirEntry::metadata()` size reads are
  correct and now say so, both being `.chunked.part` temp blobs this crate
  wrote itself, which are never pointers.

  Nine more tests came with that, bringing the fix to **seventeen** (nine
  portable, eight `#[cfg(unix)]`): five pinning `resolved_file_size` itself
  (regular file, directory, missing path, followed symlink, dangling symlink),
  two for the `inspect --list` path and two for the download summary. The
  Unix half was again compiled and run on real Linux through WSL2, and again
  checked against `git HEAD` to confirm it discriminates: the two new Unix
  cases fail on the old code, with `walk_dir_size` returning 7 where 1 000 000
  was on disk.

  What that harness could not do was *lint* the Unix code, and CI found the
  one thing it missed: `clippy::unnecessary_wraps` on the `#[cfg(unix)]` arm
  of `physical_id`. That arm always returns `Some`, so clippy reads its
  `Option` as an unnecessary wrap, while the Windows arm, always `None`, is
  never linted for it. It failed the `Clippy` and `MSRV (1.91)` jobs on
  `ubuntu-latest` and nothing else. The `Option` is required by the signature
  the two cfg arms share, so it is now allowed, with a comment saying why. The
  failure also stopped cargo before it checked either binary, so CI's report
  could not be trusted to be complete. The fix was therefore verified by
  running every `ci.yml` step on Linux itself, through WSL2 on the same rustc
  1.99.0 and 1.91.1 builds CI resolves: first at the failing commit, where it
  reproduced CI's error exactly at the same line, then on the fix, where all
  seven steps passed with the binaries included and the eight Unix tests ran
  inside the real crate.

  **Found by a consistency pass over the reply drafted for #16: the issue's
  own example command was still wrong.** The single-repo view `du <repo>`
  computed its `total` line by adding up its per-file listing, and that
  listing deliberately shows each file's logical size. So on a copy layout it
  still printed `5.18 GiB total` for a 10.36 GiB directory, and disagreed with
  the whole-cache `du` about the same repo by up to a factor of two (measured
  on `mntss/gemma-scope-transcoders`: 123.29 MiB "total" against 244.94 MiB
  on disk, which is also what `du` reports). Its total is now the repo's bytes
  on disk, from `cache::repo_disk_usage`. When that differs from the
  listing's sum, both are shown, `123.29 MiB  listed above (3 files)` and then
  `244.94 MiB  total on disk`, followed by a one-line note saying why. The
  gap runs either way. Windows copies, an unfinished download's temp files
  (which count on any platform), blobs that no snapshot points at, or the
  repo's bookkeeping (`refs/`, hf-fm's header cache) put more on disk than
  the listing holds. Symlinked revisions sharing one blob make the listing
  the larger, since it names the same bytes twice. The note names whichever
  applies. Where the two print the same, a single `total` line is printed,
  as before; `--json` keeps the exact figures either way. A
  quant-alternatives repo states its bytes on disk under its range, with the
  same note when they differ, and a repo holding blobs but no snapshot files
  now says how much they occupy instead of `No cached files found`. Seven new
  CLI tests pin these cases on an isolated cache: five portable ones, each
  failing against the previous code (one covers the note's partial-download
  wording, one pins every line of a single-total table), and two Unix ones,
  guarding that the symlinked output keeps its single total line and that
  two revisions sharing a blob get the right note; unit tests cover every
  branch of the note on every platform. The existing
  `du_json_repo` test's invariant moves from `total_bytes` to `listed_bytes`;
  it no longer asserts that the total is at least the listing, which the
  shared-blob case disproves.

  **For scripts reading `du --json`:** both repo-level figures now mean bytes
  on disk. Whole-cache `du --json`'s per-repo `size` changed with the fix
  above, and `du <repo> --json`'s `total_bytes` changes with this one, so the
  two agree for every repo. The previous meaning of `total_bytes`, the sum of
  `files[].size`, survives as a new field, `listed_bytes`. No Rust API
  changed, and this makes the documented meaning true ("Output disk usage as
  JSON"), so it ships in a patch release rather than 0.13.0.

- **`du`'s total line drifted right whenever a `GGUF` size range was
  listed, and the size columns and footers of the `du` views still used
  fixed widths.** The flat view (and `--age`) padded its `total` line to the
  width of the SIZE column, which a `min to max` range cell widens, up to 24
  characters (`460.74 MiB to 731.47 MiB`), so the total floated between the
  margin and the column, aligned with neither. The total is a footer, not a
  cell of that column, and now takes its own width. In the usual case,
  where the total is as wide as the widest size, the output is unchanged.
  The same pass removed the fixed widths that v0.9.6's dynamic-width
  convention had missed in the `du` views' sizes: the tree's footer (a fixed
  10) and `du <repo>`'s SIZE column and footer lines (a fixed 10). They only
  padded small figures, since a size fits in 10 characters (always, with the
  `format_size` fix below). `du <repo>`'s SIZE column is
  now as wide as its widest cell, so its table is slightly narrower, and its
  two footer figures align to the wider of the two. The flat view's rule
  also ran 6 characters past its rows, from a miscounted comment, and now
  spans them exactly, as the tree's and `du <repo>`'s rules do. Column
  minimums are kept: the flat view's REPO column is at least 48 wide, the
  tree's repo and size columns at least 10 and 8, and AGE at least 15 in
  both.
  New CLI tests pin the footer in all three whole-cache views beside a
  range, and every line of a single-total `du <repo>` table; two existing
  `du <repo>` tests now pin the column and two-line footer widths. `status`,
  `cache verify`, `quants` and `inspect` still use fixed size widths, which
  are out of this change's scope.

- **`du --tree`'s dotted leaders touched a full-width size and stopped
  short of a narrower one.** The leader between a repo id and its size ran
  only up to the size column, its last dot flush against the column's edge,
  and sizes are right-aligned in that column. So a size filling the column,
  such as a quant range, read `.360.18 MiB` or `.4.0 KiB to 8.0 KiB`, and a
  narrower one sat after a blank run as wide as the difference (on this
  machine's cache, 15 spaces before `19.52 GiB`). The leader now spans the
  whole gap to each size. Its dots stay on one 3-column grid shared by every
  branch line, so they still line up down the tree, and stop two to four
  spaces before the size, depending on where the size falls on that grid
  (a leader too short to hold a dot, six columns at most, stays blank).
  Four unit tests cover the leader, including the grid and the gap over 114
  line shapes, and a CLI test checks both cases in a rendered tree; it fails
  against the previous renderer with the dot touching the size.

- **`inspect --cache-headers`'s sidecar was invisible to `du` and grew
  without bound, and a cache hit was reported as free.** `du` counted a
  repo's `blobs/` and `snapshots/` only, so `.hf-fm-header-cache/` (like
  `.hf-fm-snapshot.json` and `refs/`) was never counted, and a repo that
  held nothing but the sidecar, from inspecting a repo never downloaded, was
  hidden from `du` altogether. `status` listed it as `0 B`, and `cache gc`
  never evicted it, having no snapshot files to give it an age. Entries are
  keyed by etag, so every upstream change of a file left its previous entry
  behind for good.
  - **`du` now counts everything in the repo's directory**, each physical
    file once, which is exactly what `cache delete` frees. A repo holding
    only header-cache entries is listed at its sidecar's size, which is
    where a user finds it; this reverses v0.12.1's hiding, added when such
    a repo showed as a phantom `0 B`. Since every repo now has a few bytes
    no file lists (`refs/main` alone is 40), `du <repo>` shows its second
    figure and its note only when the two print differently; `--json`
    keeps the exact numbers. **For scripts:** `du --json` sizes grow by
    those bytes.
  - **Saving an entry removes the ones it supersedes**: the same file and
    revision under another etag, which can never hit again. Entries for
    other revisions stay, so alternating a pinned revision and `main` never
    thrashes. A removal failure is a warning, never an error.
  - **A recent hit makes no request; an older one reports its real cost.**
    Every hit used to spend the reader's 2-request probe, which is how it
    reads the file's current etag, before it could use its entry, so under
    the Hub's rate limit a hit failed exactly like a miss. An entry younger
    than an hour (`header_cache::TRUST_WINDOW`) is now used with no request
    at all, and the `Source:` line reads `cached header (age: 2m, not
    rechecked)`. An older entry is used once the probe confirms the etag,
    reads `cached header (age: 2h, 2 requests to check it is current)`, and
    is re-saved so it is trusted for another hour. The cost of the window
    is that a file replaced upstream within it is read from its old header
    until the hour ends; published quant files rarely change. Measured on an
    isolated cache, an 84 MiB GGUF shard went from 30 range requests and
    1.75 MiB to none, and its entry took 29,649 bytes.
  - The `--help` text ("free on later calls"), the FAQ and the CLI reference
    ("skips the range requests entirely") and the module doc ("free on the
    second and third call") said otherwise and are corrected. v0.12.1's
    entry below said the same and is left as released.

  New tests: three CLI tests on an isolated cache (everything in the
  directory counted, a header-only repo listed, one total when the gap does
  not print), two unit tests for pruning, one for the trust window's
  lookup, and the existing `--cache-headers` CLI test, rewritten to check
  the `du` size, a hit inside the window (no request), a hit past it (the
  probe, then trusted again), and that a forced miss prunes a planted
  superseded entry. Each fails
  against the previous code; the pruning check also fails with only the
  prune call disabled.

- **A repo with no snapshot files had no age, so `cache gc --older-than`
  never selected it, and `--max-size` evicted it first, even mid-download.**
  `cache gc` reads a repo's age from its snapshot files. A repo holding only
  `inspect --cache-headers` entries, or a first download that so far has
  only `.chunked.part` temp blobs, has none, so its age was unknown.
  `--older-than` skips unknown ages, and `--max-size` evicts them first. The
  guard that spares a partial download modified within the last hour also
  needs an age, so it could not see a first download in progress, and
  `--max-size` removed that download before anything else. Such a repo now
  takes the newest modification time among its other files (blobs,
  sidecars, `refs/`); a downloaded repo keeps its snapshot-based age, as
  documented. Three unit tests cover a header-only repo, a downloaded repo
  with a newer sidecar, and a first download in progress. Two CLI tests
  show `cache gc --older-than 30` selecting a 100-day-old header-only repo
  and `--max-size 0` sparing a fresh first download; both fail against the
  previous code.

- **`du`'s count columns had fixed widths, and the tree printed a blank
  line before its rule.** The flat view's `#` (3 wide) and FILES (5 wide)
  columns and `du <repo>`'s `#` (3 wide) were fixed, so a cache of 1,000 or
  more repos, or a repo of 1,000 or more files, pushed rows out of line
  under a rule that no longer matched them, and a repo of 100,000 files
  would do the same to FILES. Both now size from their counts, with the old
  widths as floors, so anything smaller prints exactly as before. The tree,
  unlike the flat and `du <repo>` views, left a blank line between its last
  leaf and its rule; it no longer does. A unit test covers the width
  helper, two CLI tests render 1,000 repos and a 1,000-file repo, and the
  tree test checks for the blank line; all three CLI tests fail against the
  previous code.

- **A size just below a unit boundary printed as a four-digit figure in the
  smaller unit, and sizes from 1000 TiB up had no unit to move to.** The
  CLI's `format_size` picked the unit from the raw byte count and then
  rounded, so 1 byte short of 1 MiB printed `1024.0 KiB`, and the counts
  that round up to the next threshold printed `1000.00 MiB`, `1000.00 GiB`
  or `1000.00 TiB`. That contradicted its own doc ("up to 999.99 MiB") and
  overflowed the 10-character columns that `status`, `cache verify`,
  `quants` and `inspect` still use. With TiB the top unit, `u64::MAX`
  printed `16777216.00 TiB`. The unit is now chosen after rounding, decided
  on the very string that is printed, and PiB and EiB follow TiB, so every
  `u64` prints in at most 10 characters (`u64::MAX` is `16.00 EiB`). Only
  those boundary counts, and counts from 1000 TiB up, print differently:
  everything else prints exactly as before. The library keeps a private
  copy for `peek`'s messages (`peek::format_bytes_approx`, deliberately not
  promoted to public API), whose body must stay identical to
  `format_size`'s. It is now a verbatim copy of the new body, and its
  cross-check test carries the same new samples and the same 10-character
  sweep. Three new tests pin the boundary values, the units above TiB,
  and the 10-character bound over every power of two and every unit's
  `999`/`1000`/`1023`/`1024` multiples with their neighbours; all three
  fail against the previous code. The pre-download disk check
  (`Disk: 13.88 GiB to fetch, …`) prints in GiB only, by design, and is
  unchanged.

- **`clippy::assert_is_empty`, new in Rust 1.99, failed the `-D warnings`
  gate in three places.** The lint's point is sound: `assert!(x.is_empty())`
  prints only "assertion failed" when it trips, saying nothing about what the
  value actually held. All three are test assertions, in `discover.rs`,
  `peek.rs` and `src/bin/main.rs`. Rather than take clippy's suggested
  `assert_eq!(x, [] as [T; 0])` or silence the lint, each now passes the
  failure message the lint is asking for, which satisfies it while keeping the
  `is_empty()` reading and giving a useful diagnostic on failure. Taking the
  `#[allow]` route would also have cost an `unknown lint` warning on the MSRV
  1.91 lane, where `assert_is_empty` does not exist yet, the way
  `clippy::duration_suboptimal_units` already does.

  Worth recording how the third one surfaced: `discover.rs` and `peek.rs` fail
  the plain `cargo clippy --all-targets` pass, but the `src/bin/main.rs` site
  is behind the `cli` feature and appears **only** under
  `--all-targets --all-features`. That is exactly the split `CLAUDE.md`'s
  pre-commit item 2 exists for, and running one pass would have shipped it.

- **docs.rs never documented `progress::IndicatifProgress`.** docs.rs builds
  a crate with its default features, this crate has none, and the type is
  gated on the `indicatif` feature, so every published version's docs left it
  out while the `progress` module's own docs pointed readers to it. A new
  `[package.metadata.docs.rs]` section in `Cargo.toml` asks for `indicatif`.
  `cli` is not requested: it gates only the binaries' dependencies, and
  docs.rs documents the library. Checked locally with the docs.rs build
  (`cargo doc --no-deps --features indicatif`, warnings denied), which now
  emits `struct.IndicatifProgress.html`; the default-feature build does not.

- **`--check-gpu`'s texts left out macOS.** `inspect --check-gpu` has read
  Metal on macOS since the `hypomnesis` 0.2.3 bump, but when no backend could
  read the device it still reported `no NVIDIA device detected (NVML / DXGI
  not usable)`, and its `--help`, the README, the CLI reference and the FAQ
  named only NVML and DXGI. The message now names the backends of the
  platform it runs on (`no GPU detected (Metal / NVML / nvidia-smi not
  usable)` on macOS, `nvidia-smi` added elsewhere), chosen with `cfg!` so
  that both texts compile, and are linted, on every platform. The four
  documents name all three backends.

- **Documentation that had fallen behind the code.** Each document below was
  checked against the code it describes, or against a real run.
  - `docs/configuration.md`: two snippets did not compile. The progress
    channel's receiver must be `mut`, and `inspect_safetensors` has returned a
    triple since v0.11.1. Every snippet was then compiled against the crate.
    The page also gains the `npz` preset, the other three formats'
    `inspect_*` functions, the 3–4 requests a remote read really takes, and a
    note that `cache_summary`'s `total_size` is bytes on disk since this
    release.
  - `docs/diagnostics.md`: rebuilt from a real `-v` run. The old example
    showed a summary event with `files_failed` and `total_elapsed_secs`
    fields that does not exist. The table now lists every event the library
    emits.
  - `docs/architecture.md`, unchanged since v0.8: the stack gains `hf-hub` 1.0,
    `anamnesis` and `hypomnesis`; candle-mi depends on hf-fm directly, through
    no `fast-download` feature; the module table lists every module.
  - `docs/upstream-differences.md`: re-reviewed against `huggingface_hub`
    2.2.0, `hf_transfer` 0.1.9 and `hf-hub` 1.0.0, reading each one's source.
    - The CDN-expiry entry described code removed in July 2026, which
      per-chunk URL resolution replaced.
    - The temp-file entry had flipped on both sides: hf-fm keeps partials to
      resume, and `huggingface_hub` deletes them since 1.18.0.
    - Three entries are removed as no longer differences; one of them was
      wrong when written.
    - The connect-timeout entry now says that single-connection downloads,
      which go through `hf-hub`'s client, have none.
  - `docs/rust-ecosystem-comparison.md`: re-baselined from v0.10.6 to v0.12.2,
    with every competitor re-verified. Several June claims were already wrong,
    and four of the "gaps unique to hf-fm" are now narrower:
    - `safetensors-browser` reads Hub headers over HTTP Range;
    - `apr diff` compares model files;
    - `mistral.rs` lists and deletes cache entries;
    - anamnesis was never a consumer of hf-fm.
    New peers, `sift` among them, are scored too.
  - `SECURITY.md`: the supported line still read `0.10.x`. The threat model
    now covers remote parsing and the caps on remote reads, and the hardening
    list gains `cargo-deny`, Trusted Publishing and SHA-pinned actions.
  - README: `.pth` added to the remote-inspect list; 3–4 requests per remote
    safetensors file instead of 2; `--cache-headers` in the Commands table;
    the quant tutorial in the Documentation table. Since `d2069d6` the README
    badge and the FAQ also give the MSRV as 1.91; they had said 1.88 since
    v0.11.3.
  - The inspect tutorial no longer calls the quantization lines cached-only;
    they have been remote since v0.11.1.
  - Rustdoc: `TensorInfo` and two neighbours named anamnesis as a consumer of
    this crate; the dependency runs the other way.

- **The repo listing and single-connection downloads had no connect
  timeout.** They go through `hf-hub`, whose default `reqwest` client sets
  none, so a dead peer stalled them until the operating system gave up
  (two minutes or more on Linux). hf-fm now gives `hf-hub` a client with
  the same 30-second connect timeout as its own clients. One `hf-hub` request
  still goes without: the `HEAD` it sends through a second, internal client
  before a single-connection download, which callers cannot replace; the
  per-file timeout (300 s by default) bounds that download as a whole. Every
  request also now identifies itself as `hf-fetch-model/<version>`
  (previously a bare `hf-fetch-model`, and `hf-hub/1.0.0` for `hf-hub`'s).

- **A mistyped repo or revision read as "this repo has no `config.json`".**
  The optional-file fetches behind `diff-config`, `inspect --check-gpu
  --context`, sharded aggregation and adapter detection (`config.json`,
  `model.safetensors.index.json`, `adapter_config.json`) took every `404`
  for a missing file. The Hub says which is missing in its `X-Error-Code`
  header, as checked on 2026-10-11: `EntryNotFound` for a file,
  `RevisionNotFound` for a revision (so a mistyped `--revision` was
  misreported even anonymously), and `RepoNotFound` for a repo. That last
  one only an authenticated request receives; an anonymous one gets a
  `401`, which already failed loudly. Since requests now carry a stored
  token, a mistyped repo would have been misreported too; a CLI test caught
  it the first time it ran authenticated. Now only `EntryNotFound` (or a
  `404` with no code, as before) means the file is absent; `RepoNotFound`
  returns `FetchError::RepoNotFound` and `RevisionNotFound` an error naming
  the revision.

- **Partial downloads by `hf-hub` and `huggingface_hub` were invisible.**
  Both download into `blobs/<etag>.incomplete` (`huggingface_hub` 1.18 and
  later into `blobs/<etag>.<attempt>.incomplete`), and `hf-hub` leaves the
  file behind when a download fails or is aborted, including hf-fm's own
  single-connection downloads, which go through it. hf-fm knew only its
  `.chunked.part`. These files are now partials everywhere hf-fm looks:
  - `du` marks the repo with `●`, and `status` reports the file as
    `Partial` with the bytes downloaded so far (matched on its LFS
    `sha256`, read in one pass per call).
  - `cache clean-partial` removes them, skipping any whose download lock
    (`.locks/<repo>/<etag>.lock`, held by `hf-hub` and `huggingface_hub`
    while they write) is still held, and lists what it skipped. The new
    `PartialFile::is_in_use` makes that check. hf-fm's own chunked
    downloads take no such lock, so `clean-partial` still cannot tell a
    running hf-fm download from an abandoned one.
- **`cache gc` could evict a repo in the middle of a download.** Its guard
  spares a repo with a partial written in the last hour, but it read the
  repo's `last_modified`, which is the age of its snapshot files. A new
  download into a repo whose existing files were old therefore looked
  stale. The guard now reads the new `CachedModelSummary::partial_modified`,
  the newest partial temp file's mtime. Unit tests cover both `.incomplete`
  namings, the lock check (holding a real OS lock), the scan and the gc
  case; two CLI tests run `clean-partial --yes` against a held lock and
  `du` against an `.incomplete`-only partial.

- **`du`, `cache delete` and `cache gc` mis-measured repos in
  `huggingface_hub`'s shared blob store.** Since `huggingface_hub` 1.32.0
  (2026-09-17), on Linux and macOS (anywhere symlinks are available), each
  Xet file is stored once for the whole cache at
  `<cache>/blobs/<2 hex>/<hash>`, and a repo's own `blobs/<etag>` becomes a
  symlink to it. This release's bytes-on-disk walk skipped every symlink in
  `blobs/`, on the stated assumption that "a blob is always a real file":
  - such a repo counted almost nothing in `du`, and the store, which is
    no `models--*` directory, counted nowhere;
  - `cache delete` announced it freed bytes it did not;
  - `cache gc --max-size` planned with both errors.

  Now:
  - A blob symlink that resolves *into that store* is charged at its
    payload's size, once per repo however many of its blobs link it. Any
    other symlink is still skipped, so a crafted cache still cannot charge a
    repo for bytes outside the cache.
  - The part in the store is reported as the new
    `CachedModelSummary::shared_size` (and `RepoUsage::shared_size` from the
    new `cache::repo_usage`). Cache-wide totals count each repo's own bytes
    plus the store once (the new `cache::shared_store_size`), so a payload
    several repos share, or one none links to any more, is counted exactly
    once.
  - `du` (flat, tree and `<repo>`) explains the store in a note, and
    `--json` gains `shared_store_bytes` and per-repo `shared_bytes`, both
    omitted when zero; `total_bytes` counts the store once.
  - `cache delete` reports as freed only the repo's own bytes, and says what
    stays in the store. hf-fm never deletes shared payloads itself:
    `huggingface_hub` guards them with locks of its own, and a payload can
    be momentarily unlinked while a concurrent download publishes it, so
    the note points to `hf cache prune`.
  - `cache gc` plans its budget with the store counted once and each
    eviction freeing only the repo's own bytes.

  Verified on Linux, where four unit tests and two CLI tests build
  `huggingface_hub`'s exact layout with relative symlinks. On Windows
  without Developer Mode, where Python does not use the store, they skip.

### Security

- **Release pipeline hardened against registry-token theft**, the root cause
  of the 2026-03-24 LiteLLM supply-chain compromise. Releases now publish
  through crates.io Trusted Publishing (OIDC), so no long-lived
  `CARGO_REGISTRY_TOKEN` exists to steal. The publish job needs maintainer
  approval through a `release` environment and runs only from a `v*` tag. Every
  third-party GitHub Action is pinned to a full commit SHA, which the existing
  Dependabot config keeps current. A new `deny` CI job runs `cargo-deny`
  against `deny.toml` (permissive licences plus per-crate exceptions for
  `colored` / `option-ext` (MPL-2.0) and `webpki-root-certs`
  (CDLA-Permissive-2.0), crates.io as the only source; advisories stay with
  the `audit` job).
- **No dependency code runs while the release job can mint a publish token.**
  The first Trusted Publishing workflow ran the tests (and so every
  dependency's build scripts and proc-macros) in the job that held
  `id-token: write`. `publish.yml` is now two jobs: `verify` builds, tests and
  packages with a read-only token, and `publish` holds `id-token: write` and
  runs `cargo publish --no-verify`, which compiles nothing. Every cargo command
  in `publish.yml` and `ci.yml` that builds, packages or publishes uses
  `--locked`, except a plain `cargo test` that each workflow keeps beside its
  `--locked --all-features` run.
- **Names the Hub sends are checked before they become cache paths.** An
  etag and a commit hash from response headers name `blobs/<etag>`, the
  chunked download's temp files, the header-cache entry and
  `snapshots/<commit>/`, and a filename from a repo listing is joined to that
  snapshot directory. None was checked, so a value such as `../../x`, or an
  absolute path, which `Path::join` lets replace the base outright, would
  have named a path outside the repo directory.
  - Etags and commit hashes must now be one plain name: letters, digits,
    `.`, `-` and `_`, starting and ending with a letter or digit, at most
    200 bytes (`cache_layout::is_safe_hub_name`).
  - A listed filename must stay inside the snapshot directory: no empty, `.`
    or `..` component, no leading `/`, no backslash, colon or NUL
    (`cache_layout::is_safe_repo_filename`).
  - A download, or a `download-file`, holding such a name stops with the new
    `FetchError::UnsafeName` before anything is written. A refs file holding
    one reads as no ref wherever it is read (a download then re-resolves the
    commit and rewrites the file), and `status`, `cache verify` and
    `inspect`'s cache lookup treat such a filename as absent without
    touching the path.

  The Hub only ever sends hex digests and git paths, which always pass, and
  the endpoint is `https://huggingface.co` over TLS, so this is defence in
  depth rather than the fix of an exploitable flaw.

## [0.12.1] — Quant-aware fit planning

### Added

- **`inspect --group-by <PATTERN>`.** New rollup mode alongside `--dtypes`: buckets tensors into MATCHED (name matches the `globset` glob `PATTERN`) / OTHER, printing byte totals and percentages, plus a `per-MoE-layer expert cost` line when the matched tensor names carry a single, unambiguous numeric layer index (derived locally from the tensor names themselves — no extra `config.json` fetch — so the rollup stays "purely local to a single header parse", as the [v0.12.1 roadmap](docs/roadmaps/cache-management-roadmap.md) framed it). Composes with `--json` (`{ pattern, matched: {...}, other: {...}, total_tensors, total_params, total_bytes, layer_count, per_layer_bytes }`) and with `--filter`/`--limit` the same way `--dtypes` already does. Conflicts with `--dtypes` and `--tree` at clap parse time. First of the v0.12.1 quant-aware fit-planning line: closes Gap 3 of the [Laguna VRAM-fit dogfooding session](docs/dogfooding-feedbacks/hf-fm-dogfooding-vram-fit-laguna-session.md), which had to pipe `inspect` output through a hand-written `awk` script to compute the same MoE-expert-byte rollup. Sequenced first per the roadmap's own dependency note — `hf-fm quants --fits`'s offload-plan arithmetic (next) reads this rollup directly.

- **`hf-fm quants <REPO_ID>` + `--fits <SIZE> [--reserve <SIZE>]`.** New subcommand, closing Gap 1 (the dogfooding session's defining gap) of the v0.12.1 line: aggregates a base model's quant sibling repos into one sorted table (artifact / size / repo / approximate bits-per-weight). Discovery has no dedicated Hub endpoint to lean on, so it combines two signals — a naming match (any repo whose ID contains the base model's short name) builds the candidate pool, and, for `.gguf` candidates, the file's own `general.source.url` / `general.base_model.*.repo_url` metadata backlink raises confidence where present and checkable. A candidate is excluded only on an explicit backlink *mismatch*; no backlink, or the backlink check itself failing (network error, a gated repo), still lists the candidate rather than hiding it behind a transient failure. `--fits <SIZE>` swaps in `RESIDENT`/`PLAN` columns and turns the filter into a plan, not a boolean: rows already under `SIZE` minus `--reserve` render `full GPU` with **no header inspection at all** (the cost bound this design was built around), and only over-budget `.gguf` files are inspected — against the fixed internal `blk.*.*_exps.weight` `MoE` expert-tensor pattern (never a user-supplied one) — to compute the minimum `--n-cpu-moe N` that brings the resident footprint under budget, reusing `--group-by`'s rollup directly. The over-budget inspection loop is bounded-concurrent (new `compute_fit_verdicts_concurrent`, 8 permits via `tokio::sync::Semaphore`, same bound as every other per-repo network fan-out in this release) rather than sequential — caught by this release's own consistency pass, since discovery's own fan-outs already used this pattern and the offload-plan loop was the odd one out. Verdicts stay index-aligned to the input rows regardless of completion order, covered by a new offline unit test. A second consistency-pass finding: backlink verification always inspected the *smallest* `.gguf` file's header, but a genuinely sharded file (see the `list-files`/`du` fix below) carries its metadata `KV` table — and any backlink key — in the *first* split only, per `llama.cpp`'s own convention; picking the smallest shard (often the last, not the first) could inspect a header with no backlink at all and misreport a real sibling as unverified. New `discover::pick_backlink_representative` classifies the candidate's `.gguf` set first and picks shard index 1 when `Sharded`, keeping smallest-by-size for the (unaffected) quant-alternatives case; covered by new offline unit tests for both branches. A third pass (reuse/duplication-focused) found two more: `compute_fit_verdicts_concurrent` hand-rolled its own `Semaphore`+`JoinSet` fan-out instead of reusing `discover::fan_out_bounded`, structurally impossible before now since that helper had no `pub` visibility for a separate binary crate like `hf-fm` to reach. `fan_out_bounded` is now `pub`, order-preserving (`Vec<Option<R>>` instead of a map keyed by `T: Eq + Hash`, since `--fits` needs every row's verdict including the absent ones, in row order), and shared by every bounded fan-out in the crate — `compute_fit_verdicts_concurrent` now also partitions rows up front so a trivially-fitting row never spawns a task at all, not just never fetches a header. And `pick_backlink_representative` re-derived "is this sharded, and which file is shard 1" via its own separate scan instead of reading it off `classify_gguf_files`'s own answer; `GgufFileSetKind::Sharded` now carries `first_shard: String` directly, so classification and shard selection can't drift apart. `build_quant_candidate`/`build_quant_rows` also switched their one remaining inline `.gguf`-extension checks to the existing `discover::is_gguf_filename` helper. Live-verified end to end against `google/gemma-2-2b-it` (8 real sibling repos discovered across bartowski/MaziyarPanahi/unsloth/etc., correct `full GPU` and `does not fit (no MoE experts to offload)` verdicts for this dense, non-`MoE` model); the `--n-cpu-moe` offload arithmetic itself is covered by unit tests with hand-verified ceiling-division and clamping cases, since reproducing the dogfooding session's own multi-GiB `MoE` capture on every CI run is impractical. New third tutorial, [`docs/tutorials/pick-a-quant-that-fits.md`](docs/tutorials/pick-a-quant-that-fits.md).

- **`inspect --cache-headers`.** Closes Gap 5 of the v0.12.1 line: persists a parsed remote header to a new `.hf-fm-header-cache/` sidecar (new `header_cache` module) keyed on `(repo, revision, filename, etag)`, so repeat inspection of the same remote file — the iterative-narrowing pattern `hf-fm quants` encourages — reports `Source: cached header (age: ...)` on a hit and skips the range requests entirely. Off by default, preserving the existing invariant that a plain remote `inspect` never touches local disk. Applies to the single-file inspect path only; the whole-repo aggregation path does not cache per-shard yet. `SafetensorsHeaderInfo`/`TensorInfo`/`QuantInfo` gain `Deserialize` (additive; all four formats already normalize into `SafetensorsHeaderInfo`, so one set of derives covers `.safetensors`/`.gguf`/`.npz`/`.pth`). `InspectSource` gains a `CachedHeader { age }` variant (additive on the already-`#[non_exhaustive]` enum). `HttpRangeFetcher` now threads the probe-time etag through (`HttpRangeReader::probe_etag()`) instead of discarding it — previously only the per-request self-consistency etag was kept. A cache **write** failure degrades to a stderr warning rather than failing the inspect; a header was still fetched successfully either way. Found and fixed along the way: a repo directory created solely by a header-cache write (never downloaded) was showing up in `du`'s whole-cache summary as a phantom `0 B` entry. The first fix (filtering it inside `cache::cache_summary` itself) was caught as a regression by this release's own consistency pass — `cache_summary` backs `status` and `cache gc`'s eviction planning too, so hiding the entry there made it unreachable by bulk cleanup, meaning a fast-moving repo inspected repeatedly with `--cache-headers` (a fresh etag per revision, never garbage-collected) could grow its sidecar directory with no way to reclaim it short of `cache delete` by an exact repo ID nothing would ever surface. Corrected to filter only at `du`'s own display layer (`run_du`/`build_cache_tree`, covering both the flat and `--tree` views), leaving `cache_summary` itself — and everything else that reads it — complete. A second regression from the same pass: the cache-miss path re-dispatched through `dispatch_inspect_remote`, which opened a brand-new `HttpRangeReader` over the same file the etag probe just opened — a genuine remote fetch paid for the probe's two requests twice over. New `inspect_*_from_reader` counterparts (`inspect_safetensors_from_reader`, `inspect_gguf_from_reader`, `inspect_npz_from_reader`, `inspect_pth_from_reader`) split each format's parse step out from its own `HttpRangeReader::open` call, so a caller that already has a reader — the etag-probe path here — can parse through it directly; `dispatch_inspect_remote_from_reader` mirrors `dispatch_inspect_remote`'s four-way format dispatch for this reader-accepting shape. A third: `HeaderCacheEntry::save_atomic`'s write-tmp-then-rename was a near-verbatim third copy of `ChunkedState::save_atomic`'s durability pattern (the `.chunked.part.state` sidecar this same release's own `du`/`status` regression was about). New private `atomic_write::write_atomic(path, tmp, contents)` holds the write+rename mechanics once; each caller keeps its own JSON serialization and `FetchError` variant choice for a serialize failure (a deliberate, pre-existing difference between the two — not touched), and now also gets `ChunkedState`'s sidecar directory created up front for free, which it never needed before but does no harm. A fourth: the reader-reuse fix above introduced its own regression, caught by a second consistency pass — on a genuine header-cache miss, the reused-reader path skipped the local-hf-hub-cache check every `inspect_*` entry point otherwise runs first, so `--cache-headers` against a file that was *also* already fully downloaded locally would issue a full set of remote range requests instead of an instant local read. `inspect::resolve_cached_path` is now `pub` and checked up front, before ever opening a reader for the etag probe, falling through to the ordinary `dispatch_inspect_remote` (itself local-cache-aware) exactly as the `cache_headers`-off path already does. Covered by a new integration test asserting `Source:` reports `cached`, not `remote`, for a locally-cached file's first-ever `--cache-headers` call, and that no header-cache sidecar gets created in that case. A third pass caught two more: `cache::write_snapshot` (the `.hf-fm-snapshot.json` sidecar `--preset`/`--filter` write) was a fourth hand-rolled write-tmp-then-rename, left out of the `atomic_write` consolidation because it writes from a synchronous call site with no `tokio` runtime handy; new `atomic_write::write_atomic_sync` (`std::fs` instead of `tokio::fs`, otherwise identical mechanics) covers it, and it now also gets its parent directory created first, matching the other two sidecars. And the four new `inspect_*_from_reader` functions' doc comments were missing a `# Errors` bullet for the `spawn_blocking` join-failure path, and two had un-backticked `GGUF`/`PTH` mentions — both fixed, along with `write_atomic`'s own `# Errors` section, which had merged three distinct failure sites into one bullet. Live-verified end to end against `hf-internal-testing/tiny-random-gpt2` (first call: genuine remote fetch through the reused reader; second call: cache hit, identical tensor table; `du` hides the header-cache-only repo, `status` still sees it).

### Changed

- **`hypomnesis` bumped `0.2.10` → `0.2.11`.** Purely additive upstream release (its own changelog carries only an `### Added` section, no `Changed`/`Fixed`), and additive in the part `hf-fm` does not even compile: three of the four new features are `hmn` CLI surface (`ps`'s `SPILL` column and `--min`, a new `fits` exit-code predicate, `watch --json`'s `wall_clock` field), which the `default-features = false` pin here deliberately excludes. The one new library entry point, `hypomnesis::snapshot_is_spilling(device_index) -> Option<bool>`, is a single-snapshot PDH approximation of the spill co-condition and is **not** what `inspect --check-gpu`'s v0.12.0 `Spilling:` line reads — that still calls `is_spill_measurable()`, whose contract 0.2.11 cites as the existing honesty pattern its new `Option<bool>` returns were made to match, and which is unchanged here. Adopting `snapshot_is_spilling` for a live verdict would need its own design pass (upstream is explicit it is not equivalent to `hmn watch`'s verdict for the same instant), so it stays deferred, as the v0.12.0 entry left it. Both the runtime and dev-dependency entries move together, as the `test-helpers` comment in `Cargo.toml` requires. `cargo update -p hypomnesis` touched one package and nothing else; full local CI (fmt, both clippy feature sets, both test commands, and `cargo +1.91` MSRV clippy) is green.

### Fixed

- **`list-files` / `du` claimed a misleading "N files, X total" for repos holding mutually-exclusive `.gguf` quant alternatives instead of shards of one file.** Closes Gap 4 of the v0.12.1 line. New `discover::classify_gguf_files` detects the shape via `llama.cpp`'s official `*-NNNNN-of-MMMMM.gguf` split convention: every `.gguf` file matching it with a shared prefix, a consistent total, and indices covering `1..=total` exactly is `Sharded` (sum stays correct — you need every shard); anything else with two or more `.gguf` files is `QuantAlternatives`. Every affected surface now prints a `min to max (mutually exclusive quants)` range instead: `list-files`, `du <repo>`, and — closing a gap this release's own consistency pass caught, since the first pass only fixed the single-repo views — the whole-cache `du` and `du --tree` summaries too (both gain a dynamically-widened SIZE column plus a footer note, since a range's per-repo meaning differs slightly there: the files are genuinely all present on disk, so the grand total stays a true byte count, but the *reason* to look twice at that repo is the same). Scoped to `.gguf` only — safetensors quant variants (`FP8`/`INT4`/`NVFP4`) are separate repos in practice, not multiple files in one repo, so the existing sum stays correct there. `--json` on every surface is additive: `total_bytes`/`size` keep their existing sum-of-everything meaning (avoids a breaking change for existing consumers, including downstream `candle-mi`/`anamnesis`), with new `quant_alternatives`/`size_min`/`size_max` fields alongside it. The per-call-site min/max computation (previously copy-pasted at each of the four surfaces) is now the single shared `discover::gguf_size_range`. Live-verified against `bartowski/gemma-2-2b-it-GGUF` (11 real quant files, correctly ranged `1.30 GiB to 9.74 GiB`) and against a genuinely sharded safetensors repo (unaffected, still sums); the whole-cache `du`/`du --tree` path is covered by a synthetic-fixture integration test (no network needed). Found by a second consistency pass over this same fix: `gguf_size_range`'s remote-listing callers (`list-files`, `search --show size`) filtered out files with an unknown `size` — a legitimate, documented possibility for `repo::RepoFile`, whose `size` is `Option<u64>` — *before* classification, so a genuinely sharded repo missing just one shard's reported size could lose that shard's filename from the count `classify_gguf_files` checks against the parsed `-of-NNN` total, misclassifying the whole set as `QuantAlternatives` and rendering a bogus `min to max` range for a file where every part is actually required. `gguf_size_range` now takes `(filename, Option<u64>)` pairs and classifies on every filename regardless of whether its size is known, using only the size-known subset for the min/max itself; all six call sites (the two above, `du`, `du --tree`, `du <repo> --json`, and `cache::cache_summary`) updated accordingly — the local-cache call sites already always know every size, so this is a no-op for them beyond the type change. Covered by four new offline unit tests, including the exact one-shard-unsized regression case. A third pass found `cache::cache_summary` walking each cached repo's snapshot tree twice per iteration — once (pre-existing) for `file_count`/`total_size`/`last_modified`, once more (added for the `gguf_size_range` classification above) just for the raw filenames — doubling `read_dir`/`metadata` syscalls per repo on every `du`/`status` invocation. Both walks are now one: `cache::walk_repo_files` collects `CacheFileUsage` entries and accumulates the running total and newest mtime in the same recursive pass, with one `metadata()` call per file instead of two. `cache_repo_usage` and `repo_disk_usage` (which only need a subset of the result) share the same walk rather than their own separate ones.

- **`search --show size` summed every file in a repo, the same category error for a multi-quant repo — and, caught by this release's own consistency pass, never sent an auth token at all.** Closes Gap 2 of the v0.12.1 line — filed independently by two dogfooding reports; the "missing field" framing of the more recent one didn't hold up against the code (`--show size` already shipped in v0.10.4), but the summation defect it also named was real. New `discover::fetch_repo_size_summary`/`fetch_repo_size_summaries_concurrent` reuse the same `classify_gguf_files` detection and render a `min to max` range for a quant repo instead of one meaningless total. Added alongside (not replacing) the existing `fetch_repo_total_size`/`fetch_repo_sizes_concurrent`, which keep their current `u64`-returning signatures for existing callers/downstream consumers. Separately: `search` gains a `--token`/`HF_TOKEN` flag it never had — without one, `--show size` silently failed to size a private repo (rendering `—`), and the search itself never found one to begin with (gated repos are typically visible without a token, since gating restricts content downloads, not search visibility; private repos are not). `search_models` and `fetch_repo_size_summaries_concurrent` both now build an authenticated client via `chunked::build_client` instead of a bare `reqwest::Client::new()` — the same latent gap existed in `quants`' own `discover_quant_siblings`, which already had a `token` parameter in scope but never passed it to its internal `search_models` call; fixed alongside. `search_models`'s signature gains the new `token` parameter (a deliberate, scoped exception to this project's usual additive-only policy — narrow surface, two in-crate callers, one of them added this same release). The two near-identical bounded-concurrency fan-out functions (`fetch_repo_sizes_concurrent`, `fetch_repo_size_summaries_concurrent`) now share one `discover::fan_out_bounded` scaffold. Live-verified against `bartowski/gemma-2-2b-it-GGUF` via `search --exact --show size` (with and without `--token`); `fan_out_bounded`'s concurrency bound and failure-dropping are covered by new offline unit tests. `fetch_repo_size_summaries_concurrent` also shares the `gguf_size_range` classification fix above, and now returns `Result<HashMap<...>, FetchError>` instead of an unconditional `HashMap`: a token too malformed to become an HTTP header (an embedded newline, say) previously degraded to a silently empty map — every row rendering `—` with nothing to distinguish "bad token" from "every repo genuinely failed to size" — found by the same consistency pass, by contrast with `search_models`, which already surfaces the identical `build_client` failure as a real error. Per-repo failures still drop silently into the map exactly as before; only the whole-client-build failure is now loud. Covered by a new offline unit test. A third pass generalized `discover::fan_out_bounded` itself into the crate's one `pub` bounded-fan-out primitive (see the `quants`/`--fits` entry above for why and how); `fetch_repo_sizes_concurrent` and `fetch_repo_size_summaries_concurrent` build their `repo_id`-keyed maps by zipping the ids back onto the now order-preserving result, and `fetch_tags_concurrent` (pre-existing, a fourth independent copy of the identical `Semaphore`+`JoinSet` scaffold, predating this release) was folded in too while the pattern was already open. `docs/search.md`'s `search_models` library-API examples, still showing the pre-`--token` five-argument form, are updated to match.

- **`cargo doc --all-features --no-deps` (the pre-release check, never triggered by any of the individual commits above) failed with 10 broken/redundant intra-doc links across three passes of fixing and re-running it.** Three were introduced by this same fix series (`header_cache::HeaderCacheEntry::save_atomic` and `cache::write_snapshot`'s doc comments both linked to the private `atomic_write::write_atomic`/`write_atomic_sync`/`chunked_state::ChunkedState::save_atomic`, and `GgufFileSetKind::Sharded`'s new doc linked to the private `pick_backlink_representative`); the rest predate it (`classify_gguf_files`→`parse_gguf_split_name`, `discover_quant_siblings`→`build_quant_candidate` in two places, `header_cache`'s `SCHEMA_VERSION`, two redundant explicit-target links, and one in `main.rs`'s age formatter). Links to items outside the crate's public doc tree are now plain code-formatted text instead of `[...]` intra-doc links; the redundant explicit targets (`[`Duration`](std::time::Duration)`-style, where the label alone already resolves) dropped their target. No functional change — doc-only.

## [0.12.0] — Backlog cleaning

### Added

- **`hf-fm diff-config <REPO_A> <REPO_B>`.** New subcommand: field-by-field diff over `config.json`'s architecture fields (`model_type`, `num_hidden_layers`, `hidden_size`, GQA/sliding-window/hybrid-layout fields, ...), complementing `diff --dtypes`'s tensor-level view. Deferred from v0.10.4 ("v0.11 scope") and never revisited until now. Default text view shows only differing fields (footer: `N of 23 fields differ`); `--all` adds matching fields too. `--json` always emits every field with a `differs` flag, regardless of `--all` — consistent with `diff --json` always being complete regardless of its rendering flags. Live-verified against `openai/gpt-oss-20b` vs `openai/gpt-oss-120b`: `num_hidden_layers` (24 vs 36) and `layer_types` differ, 21 fields match. Long list-valued fields (`layer_types`, `attn_layer_indices`) that scale with model depth are truncated to 60 characters with an ellipsis in the *text* table only — `--json` always carries the full, untruncated value, and the differing-field detection is always computed against the full value so a difference past the display cap is never hidden. No `--filter`/`--limit`/`--summary` — the ~23-field set is small and fixed, unlike `diff`'s open-ended tensor names. Calls `inspect::fetch_model_config`/`fetch_model_config_cached` directly (not the best-effort wrapper `--check-gpu --context` uses internally), so a genuine `Ok(None)` — no `config.json`, or a `--cached` cache miss — reports a clear message, while a real fetch failure (network error, a gated repo needing `--token`, a nonexistent repo) surfaces as an error like the sibling `diff` command already does, instead of being misreported as "no config.json". `--token`'s `HF_TOKEN` env var fallback (already promised by the flag's own `--help` text) is now actually applied. Both repos' configs fetch concurrently on one `tokio` runtime instead of two sequential runtime-per-side fetches. When either or both sides have no `config.json`, both are named (not just the first), and `--json` stays valid JSON either way — a new `missing: [repo_id, ...]` field replaces the plain-text hint, with `fields: []` and `differing_count: 0`.

- **`hf-fm diff --collapse`.** Numeric-segment collapsing for `diff`'s per-tensor output — the tool-side counterpart to the `jq` recipe shipped in `docs/FAQ.md` since v0.10.2. Replaces every run of digits in a tensor name with `{N}` (e.g. `model.layers.3.mlp.gate_proj.weight` → `model.layers.{N}.mlp.gate_proj.weight`) and groups only-A / only-B / dtype-shape-differences independently by the resulting pattern into a `Pattern / Tensors / Bytes` table (`differ` additionally shows `A Bytes / B Bytes / Δ Bytes`). Validated against the two real diff pairs already referenced in `README.md`/`docs/FAQ.md` before implementation, per the v0.10.2 deferral note's own gate: `RedHatAI/Llama-3.2-1B-Instruct-FP8` vs `casperhansen/llama-3.2-1b-instruct-awq` collapses 337 only-A tensors to 22 patterns, and `openai/gpt-oss-20b` vs `openai/gpt-oss-120b` collapses 408 only-B tensors to 31 patterns and 384 differing tensors to 13 patterns with signed byte deltas immediately showing the MoE expert-weight growth. Conflicts with `--summary` and `--dtypes` at clap parse time (one coherent output shape per invocation, matching the existing `--summary`/`--dtypes` mutual exclusion). `--json` gains a purely additive `collapsed: { only_a, only_b, differ }` field alongside the unchanged flat arrays, so the shipped `jq` recipe keeps working unmodified. No new dependency — the digit-run substitution is a ~15-line pure function, not `regex`.

- **`inspect --check-gpu` reports whether this platform can detect VRAM spilling at all.** A new `Spilling:` line (text) / `spill_measurable` key (`--json`) reads hypomnesis's `is_spill_measurable()` capability flag — `true` on Windows with the `pdh` feature and a registered `GPU Adapter Memory` counter set, `false` elsewhere. Present on both the success and failure paths (e.g. no NVIDIA GPU detected, or an out-of-range device index): it's a platform check independent of whether this particular device probe succeeded, unlike `Fit:` and the `device`/`fits` JSON fields, which need an actual device reading. This is a platform-capability check, not a live spilling observation: hypomnesis's `SpillTracker` needs a sampling window over time to say anything about *actual* spilling, which a single-shot `--check-gpu` probe doesn't have — wiring in real-time detection is deliberately out of scope here to avoid adding latency or new flags to what has always been an instant verdict. Closes the gap named in the v0.11.0 changelog ("spilling detection; verdict-side adoption deferred") — hypomnesis's spill API has been available, unused by `--check-gpu`, since 0.2.5.

### Changed

- **`hypomnesis` bumped `0.2.9` → `0.2.10`.** Audit/bugfix release upstream (NVML process-cap, DXGI enumeration abort, macOS clippy fixes) — confirmed API-identical to `0.2.9` for everything `hf-fm` reads.

- **`anamnesis` bumped `0.7.5` → `0.7.7`.** User-visible pickup for `hf-fm inspect <repo> file.npz`: `anamnesis` 0.7.6 fixed `.npz` archives holding Fortran-order arrays (`fortran_order: True`, written by any transposed `NumPy` array — e.g. `np.savez("w.npz", w=x.T)`) to parse instead of being rejected as `Unsupported`, which `inspect_npz`/`inspect_npz_cached` inherit unchanged. Everything else in 0.7.6/0.7.7 (broadened panic-freedom/fuzz coverage, `InspectOptions` gaining a `limits` field, `NPZ`'s summary `inspect` entry points accepting a caller `ParseLimits`) is internal to `anamnesis` or not on a path `hf-fm` calls. **Breaking upstream, internal-only here**: every `anamnesis` return type (`NpzInspectInfo`, `NpzTensorInfo`, `GgufTensorInfo`, `GgufMetadataValue`, ...) became `#[non_exhaustive]` in 0.7.6, which only broke `hf-fm`'s own unit tests — they hand-constructed these types via struct literals to test `npz_info_to_header_info`/`gguf_front_matter_to_header_info`'s mapping logic. Both tests now build real minimal `.npz`/`GGUF` byte fixtures and parse them through `anamnesis::inspect_npz_from_reader`/`parse_gguf_front_matter_from_reader` — the same entry points the production code calls — instead of constructing parsed structs directly; `zip` (`STORED`-only, no compression backend) added as a new dev-dependency to build the `.npz` fixture, since unlike `flate2` it was not already transitively resolved (confirmed via `cargo tree`; `anamnesis` declares its own `zip` dev-dependency only, which "ships to nobody"). This is also what closes [Dependabot PR #11](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/pull/11), which was failing all four relevant CI jobs against the same `#[non_exhaustive]` breakage.

- **`inspect --tree`'s numeric-sibling collapse now tolerates up to 3 structurally-different siblings per edge (`MAX_EDGE_OUTLIERS`), up from exactly 1 (`v0.11.4`).** Motivated by DeepSeek-V3's `first_k_dense_replace=3` — three dense layers before the MoE layers begin, one more edge outlier than the previous tolerance allowed, so a `first_k_dense_replace=3` checkpoint fell back to full expansion with no benefit from the `v0.11.4` fix at all. `try_collapse_range`'s literal 4-case candidate list is now a generated sequence over `0..=MAX_EDGE_OUTLIERS` per edge (verified to reproduce the exact `v0.11.4` preference order at `K=1`); no rendering changes were needed, since outliers already render as ordinary standalone nodes beside the collapsed range regardless of how many there are. Live verification against a real DeepSeek-V3-class checkpoint remains impractical (670B+ params, 160+ shards) — same unverified-but-bounded posture the `v0.11.4` tolerance had before its own live check; see [`docs/dogfooding-feedbacks/numeric-sibling-collapse-edge-outlier-validation.md`](docs/dogfooding-feedbacks/numeric-sibling-collapse-edge-outlier-validation.md).

### Fixed

- **`hf-fm diff --json` against a repo with no `.safetensors` files printed a plain-text hint instead of JSON, breaking `| jq` pipelines despite exiting 0.** Found during `diff-config`'s own error-handling fix, by the same code-review pass, in the sibling `diff` command: the empty-repo check ran (and returned) before the `--json` branch, and only checked repo A before repo B, so fixing A just revealed the identical message for B on the next run. `--json` now skips the early text hint entirely — an empty repo flows through the normal classification into a valid, if unremarkable, `DiffResult` — while text mode (including `--summary`/`--dtypes`/`--collapse`) still gets the friendly hint, now for every empty side, not just the first.

- **Three order-dependent `tests/cli.rs` tests now have self-sufficient, isolated cache setup, and `cargo test --all-features` is restored to the MSRV CI lane.** `dry_run_cached_repo_shows_zero_download`, `cache_delete_nonexistent_repo`, and `list_files_show_cached_marks_complete_files` (the third found by a follow-up code-review pass, same race pattern, missed in the initial fix) previously read the real shared global HF cache and assumed some other test had already populated it — a race under parallel test execution, and the reason the MSRV lane ([0.11.3] below) was restricted to lints only. All three tests now set `HF_HOME` to a fresh, per-test temp directory and populate exactly the state they need before asserting on it, via a shared `run_isolated` helper. A second, distinct latent bug was found along the way: `cache_delete_nonexistent_repo` could silently pass without ever exercising its own assertion path, because `run_cache_delete` early-returns success ("No HuggingFace cache found") whenever the whole hub directory is absent — which the shared-cache version of the test could hit by accident depending on scheduling. A new regression test, `cache_delete_no_cache_at_all_reports_and_succeeds`, locks in that early-return branch explicitly. `tempfile` (already transitively present) is promoted to a direct dev-dependency for the isolation helper.

## [0.11.5] — `hf-fm peek`

### Added

- **`hf-fm peek <REPO_ID> <FILE>`.** Small-file inspection outside the tensor-format matrix — `config.yaml`, `README.md`, license texts, `.gz`-compressed sidecars. Reuses the v0.11.0 `HttpRangeReader` substrate `inspect` rides, but does **no anamnesis dispatch**: peek never parses tensor headers, and `inspect` continues to reject `.safetensors`/`.gguf`/`.npz`/`.pth` with a pointer back to `peek` for everything else. With no `--head`/`--tail`, behaves like `cat`, streaming the whole file to stdout. `--head N` / `--tail N` (lines by default, `--bytes` switches to raw byte counts) bound the read; `--tail --bytes` is a single Range-from-end request, `--tail` lines does a backward chunk scan (doubling the window each round) bounded by `--max`. `--gunzip` transparently decodes a gzip stream via `flate2::read::GzDecoder` (default on when the filename ends in `.gz`, overridable with `--no-gunzip`); composes with `--head` but not `--tail` (gzip is sequential — rejected at clap parse time for the explicit combination, at runtime for the implicit `.gz`-suffix case). `--max <SIZE>` (default `10 MiB`, reusing the `cache gc --max-size` parser) is the footgun guard: a bare `peek` of a file whose known size exceeds the cap is **rejected before a single content byte is fetched** (pointing at `hf-fm inspect` for a recognized tensor extension, at raising `--max` otherwise) rather than dumping partial — possibly binary — output to a terminal; a `--head`/`--tail`-bounded read that hits the cap before satisfying its count instead prints what it has and notes the truncation on stderr (never stdout, so piped output stays exactly the peeked bytes). No `--cached` flag — the cached equivalent is `cat $(hf-fm cache path <REPO_ID>)/<FILE>` (`Get-Content` on PowerShell), which doesn't need duplicating. New public library module `hf_fetch_model::peek` (`PeekMode`/`PeekUnit`/`PeekOptions`/`PeekOutcome`, `resolve_mode`, `resolve_gunzip`, `stream_peek`, `peek`) — the generic `stream_peek` core operates on any `Read + Seek` source and is unit-tested entirely offline (26 tests) via `std::io::Cursor` and the existing `RangeReader`/`InMemoryFetcher` harness from `http_range.rs`; the async `peek` entry point mirrors `inspect_npz`'s shape (probe, `spawn_blocking`, prefer the reader's typed transport error on failure) so a gated repo's `README.md` gets the same license-link diagnosis a gated `.safetensors` inspect does. Closes the v0.11.x remote-inspection line — every `HttpRangeReader` consumer is a tensor-format `inspect` path or `peek` now.

  Concrete dogfooding origin: the candle-mi v0.1.11 / COLM 2026 rebuttal investigation needed to read `bluelightai/clt-qwen3-1.7b-base-20k`'s `features/index.json.gz` (a 2.33 MiB gzipped JSON sidecar) without a cache-polluting `download-file` detour; a second, independent mdlm-owt dogfooding session hit the same gap from the opposite direction. Both sample sessions in the roadmap's write-up were live-verified against real repos while implementing this: `hf-fm peek julien-c/dummy-unknown README.md` and `hf-fm peek bluelightai/clt-qwen3-1.7b-base-20k features/index.json.gz --gunzip --head 5 --bytes`.

### Fixed

- **`inspect`'s `HttpRangeReader` substrate silently failed on any non-Git-LFS file with a "builder error" and no further detail.** `chunked::probe_range_support` took the HTTP `Location` header from HF's redirect response and passed it straight to `reqwest::Client::get`, which requires an absolute URL. Every tensor format `inspect` targets is Git-LFS-tracked, and Git-LFS redirects are always absolute CDN URLs (`cdn-lfs.huggingface.co` or the Xet CDN) — so this path was never exercised until `peek` (above) became the first feature to Range-fetch an arbitrary, often non-LFS, file: `README.md`/`config.json`-class files redirect through a **relative** `/api/resolve-cache/...` path per HF's `resolve-cache` mechanism, which `reqwest` cannot resolve on its own (`url::ParseError::RelativeUrlWithoutBase`, surfaced as the unhelpful `HTTP error: builder error`). Fixed with a new `resolve_redirect_url` helper that joins the `Location` header against the original request URL via `Url::join` — per RFC 9110 §10.2.2, `Location` may be relative, and a correct client resolves it against the request's effective URI; `Url::join` also passes an already-absolute location through unchanged, so the existing Git-LFS/CDN path is untouched. Purely latent since the v0.11.0 substrate shipped — no `inspect` invocation across v0.11.0–v0.11.4 could have hit it. Live-verified against `julien-c/dummy-unknown/README.md` (the exact failure and fix); 3 new regression tests (relative location, already-absolute location, invalid base).

- **Two bugs caught by a dedicated multi-angle code-review pass before release** (the two above shipped as part of the initial `peek` work; these two were found on a deliberate follow-up consistency pass and fixed in the same `[Unreleased]` window — no released version was ever affected):

  - **`peek --tail N` (lines mode) could silently splice a partial line into the output with no truncation note.** `stream_tail_lines`'s stop condition (`newline_count >= count`) and `last_n_lines`'s trim condition (`m > count`, strict) disagreed at the exact boundary `newline_count == count`: the scan would stop the moment it found exactly enough newlines, but couldn't yet tell whether its window's own start had landed on a genuine line boundary or mid-line, and `last_n_lines` then returned the *whole* window uncut rather than guessing wrong. Fixed by requiring *strictly more* than `count` newlines (or having scanned back to the true start of the file) before trusting the boundary; an ambiguous stop — enough newlines found, but only because the byte budget ran out before confirming the leading edge — now correctly reports `truncated: Some(...)` instead of silent success. Caught via an offline reproduction (a 3-line, ~15 KiB synthetic file where the first backward-scan window lands mid-second-line with exactly 2 newlines) rather than live, since the bug needs a specific scan-window alignment; kept as a permanent regression test.

  - **`peek`'s transport budget was hardcoded to `inspect`'s archive-header tuning, capping `--max` well below what it promises.** `HttpRangeReader::open` always built its `RangeReader` with the fixed `MAX_TRANSFER_BUDGET` (32 MiB) and `MAX_RANGE_REQUESTS` (256) — sized for `inspect`'s handful-of-requests, well-under-1-MiB archive parsing — regardless of `peek`'s own, user-facing `--max`. Two compounding effects: `bounded_copy`'s 4 KiB fixed read chunks (`--head`/`--tail` lines mode) cost one HTTP request each with no window reuse, hitting the 256-request ceiling at ≈1 MiB of forward scan — well under the 10 MiB *default* `--max`; and any `--max` raised past 32 MiB (`docs/cli-reference.md` explicitly documents `--max 50MiB` for a large text file) failed mid-transfer instead of succeeding. Fixed with a new `HttpRangeReader::open_with_limits` constructor that `peek` now always uses, sizing both budgets to `--max` (transfer budget: `2 × --max`, headroom for the backward-scan's per-round window re-fetch and the gzip `Cat` path's `max_bytes + 1` buffering probe; request count: one per `READ_CHUNK` of forward scan plus slack), each floored at `inspect`'s existing defaults so a small/default `--max` keeps today's safety margins unchanged. `READ_CHUNK` itself also moved from 4 KiB to 64 KiB (matching the substrate's own `TAIL_PREFETCH_BYTES` tuning), reducing the request count for the same forward span by 16×. Live-verified: `--tail <35 MiB> --bytes --max 40MiB` against a real 720 MB repo file — a transfer that would have failed under the old hardcoded 32 MiB cap — now succeeds with an exact byte count.

- **`peek`'s `format_bytes_approx` rendered sizes differently than `du`/`cache gc`'s `format_size` for the same byte count** — different KiB decimal precision, a different MiB→GiB/GiB→TiB flip threshold, and no TiB tier at all. Rewritten to match `format_size`'s buckets and precision exactly (`docs/cli-reference.md`/`FAQ.md` size examples are unaffected — all well under the threshold where the two previously disagreed), with a cross-check test asserting both formatters agree on the same sample values.

### Changed

- **`flate2` promoted from a transitive to a direct dependency.** Already resolved via `anamnesis`'s vendored ZIP handling (`cargo tree -i flate2` confirmed `flate2 v1.1.9` before this change); `peek --gunzip` now uses `flate2::read::GzDecoder` directly. Default features (the pure-Rust `miniz_oxide` backend) — no new C toolchain dependency, no version change, no `Cargo.lock` churn beyond the direct-dependency edge.

## [0.11.4] — Remote PTH inspect

### Added

- **Remote `.pth` inspect.** `hf-fm inspect <repo> file.pth` (no `--cached`) now rides the same `HttpRangeReader` substrate as `.safetensors` / `.npz` / `.gguf` — the fourth and last tensor format anamnesis supports is remotely inspectable, closing the matrix opened in v0.11.0. Wired through the new `inspect::inspect_pth` (cache-first, `HttpRangeReader::open` + `spawn_blocking` running `anamnesis::parse_pth_front_matter_from_reader` on a miss), mirroring `inspect_npz` / `inspect_gguf`'s exact shape so `Source:` renders identically across all four formats. Live-verified against `RWKV/RWKV7-Goose-World-PTH`'s uncached `RWKV-x070-World-0.1B-v2.8-20241210-ctx4096.pth` (364.49 MiB, 399 tensors): `Source: remote (12 range requests, 113.7 KiB fetched)` — every rendering flag (`--tree` / `--dtypes` / `--filter` / `--limit` / `--json`) composes unchanged, and `--list` / the v0.9.7 numeric index / `--pick` already covered `.pth` uniformly since v0.10.5.
- **`inspect --tree` tolerates a single structurally-different sibling at each edge of a numeric-sibling range.** Surfaced by the `RWKV/RWKV7-Goose-World-PTH` live-verification above: `blocks.0` fuses the input-embedding `LayerNorm` (`ln0.*`, absent from every other block) and lacks the `att.v0`/`v1`/`v2` value-residual-mixing tensors blocks `1`–`11` all share — a real architectural first-block special case, not an edge case in the data. The previous all-or-nothing collapse rule (`v0.9.6`) refused to collapse `blocks.[0..11]` at all once a single sibling didn't match, silently falling back to 12 fully-expanded blocks even though 11 of them were identical. `try_collapse_range` now tries, in order, no outliers / a leading outlier / a trailing outlier / one of each, rendering `blocks.0` standalone and `[1..11]   (×11)` as a nested range instead. Deliberately does not search for a mismatch anywhere but the two edges (a middle outlier is a materially bigger rendering problem for a shape real tensor-naming conventions don't produce). No change to the fully-uniform case — 7 new unit tests cover the full-range regression guard, each edge case, the both-edges case, the middle-outlier refusal, and aggregate-total correctness under partial collapse. Validated on a second, unrelated model family at far larger scale (a GPTQ-quantized MoE checkpoint, 20,834 tensors → 109 tree lines) — see [`docs/dogfooding-feedbacks/numeric-sibling-collapse-edge-outlier-validation.md`](docs/dogfooding-feedbacks/numeric-sibling-collapse-edge-outlier-validation.md).

### Fixed

- **`inspect --tree` rendered ≥10 numeric siblings in `BTreeMap`'s lexicographic string order (`0, 1, 10, 11, ..., 2, 3, ...`) instead of numeric order whenever the range failed to collapse at all.** Found live-verifying the edge-outlier collapse above against `ai21labs/Jamba-tiny-dev` — a hybrid Mamba/Attention model whose `self_attn` layers appear only at indices `4` and `12` (periodic, not edge-bounded), which `try_collapse_range` correctly refuses to collapse (middle outliers are out of scope by design). But the fallback path rendered the 16 uncollapsed layers in the trie's raw `BTreeMap<String, _>` iteration order, which is lexicographic — invisible below 10 siblings (where string and numeric order coincide) and invisible whenever collapse succeeds (`try_collapse_range` already re-sorts numerically before checking collapsibility), so this had gone unnoticed. `trie_to_tree` now sorts a purely-numeric-segmented sibling group by parsed index once, at tree-build time, before any collapse attempt — fixing both the collapse-success and collapse-failure paths at the source. New regression test `tree_children_sort_numerically_even_when_collapse_fails` reproduces the exact `Jamba` shape (verified to fail without the fix, by temporarily reverting it and re-running); live re-verified against the real repo.
- **`inspect --check-gpu` (repo level, no `--tree` / `--dtypes` / `--limit`) dumped every tensor before printing the four-line GPU verdict.** `--check-gpu` alone forces `run_inspect_repo`'s aggregation path (correctly — it needs precise per-tensor byte sums across shards), but `run_inspect_repo_aggregated` had no compact branch for "aggregation was forced by `--check-gpu` alone" — it fell through to the full `print_multi_shard_table` dump, same as `--limit`'s table. Harmless on the small dense models `--check-gpu` was validated against in v0.10.1–v0.10.4, but on a many-tensor MoE checkpoint (`ModelCloud/DeepSeek-V2-Lite-gptq-4bit`, 20,834 tensors — found while cross-version-testing the `--tree` fixes above) it printed 20,848 lines before the verdict. `run_inspect_repo_aggregated` now routes the `!tree && !dtypes && limit.is_none()` case (with or without `--filter`) through the same compact `print_multi_file_summary` rollup the non-aggregation bare/`--filter`-only path already used — `--check-gpu`'s presence no longer changes which rollup shape the rest of the flags produce. `--limit` is deliberately excluded (kept on the existing table path, unchanged) since the compact rollup has no truncation support. New regression test `inspect_cached_sharded_check_gpu_shows_compact_rollup_not_full_table` (verified to fail without the fix). Confirmed present in v0.11.2 and v0.11.3 via `git worktree` — not a new regression, a pre-existing gap since `--check-gpu` shipped in v0.10.1.
- **`inspect --check-gpu --context` silently mis-budgeted every `ai21labs/Jamba` model's KV cache by 8× (the model counted every layer instead of only its real attention layers — 2 of 16 on `Jamba-tiny-dev`, 4 of 32 on the full-scale `Jamba-v0.1`) — no warning, a confident-looking wrong number.** `gpu_check::classify_hybrid_layers` recognized four hybrid-layout signals (`layer_types`, `hybrid_override_pattern`, `attn_layer_indices`, `full_attention_interval`) shipped in `[0.10.4]` — but Jamba's real `config.json` uses a fifth convention, `attn_layer_offset` + `attn_layer_period` (attention at layer `offset`, then every `period`-th layer after — `offset: 4, period: 8` on every real Jamba checkpoint checked), which none of the four recognized. So Jamba fell through to the standard (non-hybrid) formula, which multiplies by `num_hidden_layers` instead of the true attention-layer count — confirmed by hand: the buggy formula on `Jamba-tiny-dev` at `ctx=8192` gives exactly 67,108,864 bytes (`64.00 MiB`, the live-observed figure); the correct 2-attention-layer figure is `8.00 MiB`. The `[0.10.4]` entry explicitly named "Jamba Mamba1" as a covered family, but Jamba's real config was apparently never checked against the four signals that shipped — this has been silently wrong since v0.10.4. Added `attn_layer_offset` / `attn_layer_period` as a fifth `ModelConfig` signal (closed-form arithmetic, same shape as the other four); Jamba's Mamba1-style recurrent state (`mamba_dt_rank`, no `mamba_n_heads`/`mamba_d_head`) already correctly degrades to the existing `Recurrent state: excluded (small, constant; non-Mamba2 recurrent)` line once the layers classify correctly — no new code needed there. 3 new unit tests (the new signal, an out-of-range-offset guard, and an integration test through `kv_cache_bytes` encoding the exact 64→8 MiB arithmetic as a permanent regression guard — verified to fail without the fix). Live re-verified against both `ai21labs/Jamba-tiny-dev` (`8.00 MiB, 2 attn layers`) and the full-scale `ai21labs/Jamba-v0.1` (`128.00 MiB, 4 attn layers`, 51.57B params, config confirms the same `offset: 4, period: 8` convention).

### Changed

- **`anamnesis` `0.7.3` → `0.7.5`.** 0.7.5 adds the reader-generic `PthFrontMatter` type + `parse_pth_front_matter_from_reader(_with_limits)` — the full per-tensor list `.pth`'s remote inspect needs, direct counterpart to 0.7.1's `GgufFrontMatter`. Requested via a dogfooding report written from this repo before the release shipped; anamnesis's `inspect_pth_from_reader` stays byte-for-byte unchanged (now a thin wrapper over the same core).

## [0.11.3] — Edition 2024 & dependency hygiene

No new user-facing features. This release moves the crate onto Rust edition 2024, fixes a dependency defect that was leaking a CLI-only feature into every downstream consumer, and takes the long-deferred `hf-hub` 1.0 / `reqwest` 0.13 port now that `hf-hub` 1.0 has reached stable.

### Changed

- **Rust edition 2021 → 2024.** hf-fetch-model was the last of the three co-developed crates still on 2021; anamnesis and hypomnesis have both been on 2024 for some time. The migration was mechanically clean: running the full `rust-2024-compatibility` lint group over `--all-targets --all-features` surfaced exactly one category, `tail_expr_drop_order`, across 19 sites. Each was inspected individually; all are `while let Some(x) = <expr>.await` loops over `JoinSet::join_next` / `Stream::next` / `Response::chunk`, or async-fn tail expressions. None holds a lock, a `TempFileGuard`, or a semaphore permit across the changed drop point, so there is no behaviour change, and the lint is allow-by-default in edition 2024. Confirmed absent: `unsafe_attr_outside_unsafe`, `impl_trait_overcaptures`, `rust_2024_incompatible_pat`, `keyword_idents_2024`, `static_mut_refs`, `if_let_rescope` (`#![forbid(unsafe_code)]` rules out the unsafe-related migrations by construction). Edition 2024 also makes **resolver v3** (MSRV-aware dependency resolution) the default for this package.

- **28 nested `if` blocks collapsed into let-chains**, the one real work item the edition flip created (`clippy::collapsible_if` fires only once let-chains are available). A previous audit counted 16; that is the lib-only figure — the true total across all targets is 16 library, 11 binary, 1 test. Three sites in `src/download.rs` collapse a triple nesting (`if verify_checksums` / `if let Some(meta)` / `if let Some(expected_sha)`) into one chain. `cargo fmt` additionally applied the 2024 style edition: use-statement reordering, short `if`/`else` bodies on one line, and corrected indentation on several trailing `// BORROW:` / `// INDEX:` annotation comments that the 2021 style edition had been mis-anchoring.

- **`hf-hub` 0.5 → 1.0 and `reqwest` 0.12 → 0.13.** `hf-hub` 1.0 requires `reqwest ^0.13`, so the two moved together — which was exactly the condition the `reqwest` bump had been waiting on. This is a port, not a bump: `hf_hub::api::tokio` is gone (`HFClient` / `HFRepository<T>` replace `Api` / `ApiRepo`), repositories are addressed by `(owner, name)` rather than one `"org/name"` string, the `tokio` feature is gone (async is unconditional), request parameters moved to `bon`-generated builders, the per-backend error types collapsed into one `HFError`, and `ModelInfo::siblings` became `Option<Vec<RepoSibling>>`. The revision also moved off the repo handle onto each call; the new `repo::ModelRepo` pairs a repository with its revision so the download pipeline's signatures are unchanged. The three `*_with_config` entry points, which had carried three byte-identical copies of the client-construction block, now share one `build_model_repo` helper.

- **Minimum supported Rust version 1.88 → 1.91.** A direct consequence of `hf-hub` 1.0, which takes a mandatory `hf-xet` dependency. Worth recording *how* the floor was found, because `cargo`'s own MSRV check **under-reports** it: cargo sees only declared `rust-version` fields, which pointed at 1.89 (`konst ^0.4` and `redb ^3.1`, reached via `xet-runtime` / `xet-client`; every published version of both requires 1.89, so there is no pinnable escape). But `xet-core-structures` declares no `rust-version` at all and calls `str::floor_char_boundary`, stable only since 1.91 — so builds at 1.89 and 1.90 fail with an `E0658` cargo never predicted. The floor was therefore established by **bisection**: 1.90 fails, 1.91 passes. CI's MSRV lane moves to 1.91 and its comment records the method so the next person re-bisects rather than trusting the declarations.

- **`clippy::duration_suboptimal_units` allowed with a reason** (`Cargo.toml`). Raising the MSRV to 1.91 — the release that stabilised `Duration::from_mins` — activated this lint on 32 sites. Allowed rather than applied: every timeout in this crate is *specified* in seconds (the CLI flags are `--timeout-per-file-secs` / `--timeout-total-secs`, and `FetchError::Timeout` carries a `seconds` field), so `from_secs` matches the surface users actually type, and 26 of the 32 sites are tests asserting exactly those second-valued flags.

- **`anamnesis` 0.7.1 → 0.7.3** (Phase 7.2 GGUF-reader parallelisation, Phase 7.3 caller-chosen output dtype). Neither touches an API hf-fm calls — the inspect paths are metadata-only and never reach the dequantisation surface. Plus 119 semver-compatible transitive updates via `cargo update` (`tokio` 1.53.1, `clap` 4.6.6, `hyper` 1.11, `http` 1.5, `zerocopy` 0.8.56, `webpki-roots` 1.0.9, and others).

### Fixed

- **hf-fm no longer force-enables `hypomnesis`'s `cli` feature on every downstream consumer.** The dependency was declared bare (`hypomnesis = "0.2.5"`), and **hypomnesis 0.2.8 made `cli` a default feature** so that `cargo install hypomnesis` ships the `hmn` binary. Cargo unions features across the whole graph, so the bare declaration silently pulled `clap` + `ctrlc` into everything downstream — **overriding candle-mi's own `default-features = false` opt-out**. The defect was latent rather than newly introduced: `^0.2.5` already admitted 0.2.9 and only the lockfile held it back, so any `cargo update` in any consumer would have tripped it.

  The worst of it landed on hf-fm's **library** build, where `clap` is declared `optional = true` precisely so library consumers never pay for it: the no-default-features tree had grown from 180 to 196 crates, pulling in the entire clap stack (`clap`, `clap_builder`, `clap_derive`, `clap_lex`, `anstream`, `anstyle` and its four siblings, `colorchoice`, `heck`, `strsim`, `is_terminal_polyfill`, `once_cell_polyfill`, `utf8parse`) plus `ctrlc`.

  Fixed with `default-features = false` and an explicit feature list on **both** the runtime and dev-dependency entries (dev- and normal dependencies unify in the test build, so a bare dev entry would re-introduce the union). hf-fm calls only `device_info`, for `inspect --check-gpu`, so it now selects just the GPU *source* features it reads. Measured: library build 196 → 180 crates, CLI build 203 → 202 (`clap` stays, since the binary declares its own). `pdh` and `metal` are deliberately retained — `pdh` is Windows-only and shares the `windows` crate `dxgi` already pulls, and `metal` keeps the Apple-Silicon `device_info` path alive (verified that `objc2` / `objc2-metal` / `objc2-foundation` still resolve for `aarch64-apple-darwin`).

- **Downloads always target hf-fm's own cache directory, never `hf-hub`'s default resolution — which is wrong on Windows.** `hf-hub` 1.0 derives its default cache root from the **`HOME`** environment variable alone, falling back to `/tmp`. Windows does not set `HOME` (it uses `USERPROFILE`), so the 1.0 default resolves to `C:\tmp\.cache\huggingface\hub`, while every other command in this crate — `du`, `status`, `cache path`, `cache delete`, `inspect --cached` — reads `cache::hf_cache_dir()` at `C:\Users\<name>\.cache\huggingface\hub`. Left alone, a Windows `hf-fm <repo>` would have written where nothing else could find it, and where Python's `huggingface_hub` (which honours `USERPROFILE`) would not look either.

  `build_model_repo` now always passes an explicit `cache_dir` — the configured `output_dir` when set, otherwise `cache::hf_cache_dir()` — so downloads and cache introspection point at the same directory on every platform, and `hf_cache_dir()` remains the single source of truth it already was for every other command. Caught by the `cache_layout_matches_hf_hub` integration test on the Windows CI runner; the local live-download checks had all passed `HF_HOME` or `--output-dir` explicitly and so never exercised the default path.

- **`list_repo_files` detects a missing repository by type rather than by string.** `hf-hub` 1.0 reports it as a typed `HFError::RepoNotFound` variant, so the old `msg.contains("404")` sniff is gone.

### Removed

- **`cache_layout::repo_folder_name` no longer delegates to `hf-hub`.** `hf-hub` 0.5 exposed the naming through `Repo::folder_name()`; the 1.0 rewrite made its equivalent `pub(crate)`, so there is no upstream function left to call and hf-fm constructs `models--org--name` directly. The algorithm is identical across both versions, and the behaviour-based `cache_layout_matches_hf_hub` integration test still pins it to what `hf-hub` actually writes on disk — which was always the guarantee that mattered.

### Breaking

- `FetchError::Api` now wraps `hf_hub::HFError` instead of `hf_hub::api::tokio::ApiError`.
- `download::download_all_files`, `download::download_all_files_map`, `download::download_file_by_name`, and `repo::list_repo_files` take `repo::ModelRepo` instead of `hf_hub::api::tokio::ApiRepo`.
- Minimum supported Rust version is now 1.91.

Checked against the in-tree consumer: candle-mi calls only `download_with_config`, `download_file_blocking`, `download_files_with_config_blocking`, `FetchConfig`, `build_client`, `repo::list_repo_files_with_metadata`, and `range_reader` — none of which names an `hf-hub` type, so it is unaffected apart from the MSRV floor.

### Verification

A dependency swap underneath a download library is not proven by unit tests, so beyond `cargo fmt --check`, `clippy --all-targets --all-features -- -D warnings`, 429 tests, and the 1.91 MSRV lane:

- **Cold-cache live download** (fresh `HF_HOME`): 276.5 KiB in 1.5 s, written to `models--julien-c--dummy-unknown/snapshots/<sha>/` — cache layout unchanged.
- **Chunked multi-connection download**, forced via `--chunk-threshold-mib 0 --connections-per-file 4`: completed with per-chunk progress and correct cache placement.
- **Remote Range inspect on `reqwest` 0.13**: `hf-internal-testing/tiny-random-gpt2` reads as `remote (4 range requests, 8.0 KiB fetched)` — byte-identical to the figure v0.11.1 recorded.

### Added

- **CI now has an MSRV lane** (`.github/workflows/ci.yml`). The manifest had declared `rust-version = "1.88"` all along, but every CI job ran rolling `stable`, so the claim was never actually tested. Adding the lane immediately found that the crate did **not** compile clean on 1.88 (see *Fixed* below). The sibling crates anamnesis and hypomnesis have run an MSRV lane since their first release; this closes the last gap in the eco-system. The lane landed at 1.88 and moves to **1.91** later in this same release, when the `hf-hub` 1.0 port raised the floor (see *Changed*).

  **The lane is lint-only, deliberately:** `clippy --all-targets --all-features -- -D warnings`, with no `cargo test`. `--all-targets` still type-checks the test code, so compile coverage of the MSRV claim is complete and only test *execution* is omitted; the suite continues to run on `stable` across `ubuntu-latest` and `windows-latest`. See *Known issue* below for why.

### Known issue

- **Two tests in `tests/cli.rs` depend on each other's cache state and pass only by scheduling luck.** `dry_run_cached_repo_shows_zero_download` says so in its own comment (`julien-c/dummy-unknown` "should already be cached from other tests"), and `cache_delete_nonexistent_repo` reads the same shared HF cache directory. Rust's harness runs tests in parallel in nondeterministic order, so neither is self-sufficient. Adding a second concurrent full-suite job surfaced this immediately: the MSRV lane lost a race the `test` job won, on identical commands and the same OS. **The flake is pre-existing and has nothing to do with the toolchain; it can still fail the `test` job on any push.** Restricting the MSRV lane to lints reduces exposure but is not a fix. The fix is to give the tests self-sufficient cache setup and serialise the ones that share a cache directory (`serial_test` is not yet a dev-dependency here), after which `cargo test` can be restored to the MSRV lane.

### Fixed

- **`clippy::similar_names` failed the build on Rust 1.88** (`src/discover.rs`). In `fetch_repo_sizes_concurrent` and `fetch_tags_concurrent`, the per-task binding `sem` was flagged as too similar to the enclosing `JoinSet` binding `set`. The lint was relaxed in a later clippy release, so current `stable` is silent and only the new MSRV lane surfaces it. Renamed the binding to `limiter`, which satisfies both toolchains without an `#[allow]` and says what the semaphore is actually for. No behavior change.

## [0.11.2] — Remote GGUF inspect

### Added

- **Remote `GGUF` inspect — `hf-fm inspect <repo> file.gguf` no longer needs `--cached` or a prior download.** `.gguf` joins `.safetensors` / `.npz` as a remote-inspectable format over the same v0.11.0 [`HttpRangeReader`](src/http_range.rs) substrate. `GGUF` is front-loaded (magic + version + counts, the metadata KV table, and the tensor-info table all live before the tensor-data section), so the parser reads that front matter in a single linear scan and never touches the weight data. Verified offline via a synthetic fixture (`src/http_range.rs`'s `gguf_front_matter_over_range_reader_reads_metadata_not_data`): a 2-tensor / 600 KiB-payload `GGUF` inspects in **1 range request, 64 KiB fetched**, out of the file's ~600 KiB total. Live-verified against a real repo: `bartowski/SmolLM2-135M-Instruct-GGUF`'s uncached `SmolLM2-135M-Instruct-IQ3_XS.gguf` (84.12 MiB, 272 tensors) reads as `Source: remote (30 range requests, 1.75 MiB fetched)` (2% of the file), with `--tree` and `--dtypes` rendering identically to the cached path. Cache-first like the other three formats. New library API: `inspect::inspect_gguf` (async, cache-first, returns `(SafetensorsHeaderInfo, InspectSource, Option<RangeStats>)`, matching `inspect_npz` / `inspect_safetensors`'s shape). `inspect_gguf_cached` and the new remote path now share one `gguf_front_matter_to_header_info` mapping function, so the cached and remote renders cannot drift.

### Changed

- **`anamnesis` `0.6.9` → `0.7.1`.** Needed for the new `parse_gguf_front_matter_from_reader<R: Read + Seek>` reader-generic entry point (anamnesis 0.7.1) that the remote `GGUF` inspect above depends on. anamnesis's earlier `inspect_gguf_from_reader` (0.4.5) turned out to be summary-only (no per-tensor list) — insufficient for hf-fm's `--tree` / `--dtypes` / `--filter` / tensor-table rendering, which needs full parity with the cached path and with remote NPZ/safetensors. See the [cache-management roadmap](docs/roadmaps/cache-management-roadmap.md#v0112--remote-gguf-inspect) for the full design-decision writeup.

## [0.11.1] — Remote safetensors via anamnesis

### Changed

- **Remote `.safetensors` inspect now goes through anamnesis, like the cache-hit path.** `hf-fm inspect <repo> file.safetensors` (no `--cached`) drops its bespoke two-Range-request fetcher (`fetch_header_bytes` + an in-tree JSON parser) in favor of feeding the v0.11.0 [`HttpRangeReader`](src/http_range.rs) directly into `anamnesis::parse_safetensors_header_from_reader` — the same primitive the cache-hit path has used since v0.10.3, and the two paths now share a single `safetensors_header_to_info` mapping so they cannot drift. No new anamnesis work was needed: the reader-generic primitive has shipped since anamnesis 0.4.4, well before this phase. **User-facing:** the `Source:` line now reports honest transfer stats (`remote (N range requests, X fetched)`, matching NPZ's v0.11.0 wording) instead of a hardcoded `remote (2 HTTP requests)` — live-verified at `remote (4 range requests, 8.0 KiB fetched)` against a small `hf-internal-testing/tiny-random-gpt2` shard (2 of those are the substrate's fixed access probe; the rest fetch the length prefix and header, one or two depending on header size relative to the reader's 4 KiB read-ahead window). Remote safetensors inspect also gains quantization detection (`Format:` / `Size:` lines) for free, previously cached-only. Library API: `inspect::inspect_safetensors` now returns a `(SafetensorsHeaderInfo, InspectSource, Option<RangeStats>)` triple (was a pair), matching `inspect_npz`'s shape.

### Fixed

- **`NPZ` / `PTH` `inspect` no longer prints the misleading `Header: 0 B (JSON)` prefix.** Extends the v0.10.3 GGUF fix (`format_header_line`'s headerless branch) to the other two formats with no discrete header block — live-verified against a cached `google/gemma-scope-2b-pt-res` `.npz`, which now reports `Size:` instead of `Header: 0 B (JSON), 72.04 MiB total`.

## [0.11.0] — Remote NPZ inspect, HTTP Range substrate & Xet fixes

### Added

- **Remote NPZ inspect — `hf-fm inspect <repo> file.npz` no longer needs `--cached` or a prior download.** The v0.11 line's opening feature: `.npz` joins `.safetensors` as a remote-inspectable format. A handful of HTTP Range requests fetch the `ZIP` central directory and per-entry `NPY` headers — typically 100–200 KiB against archives of hundreds of MiB (live-measured: 136.0 KiB in 6 requests against a 72 MiB GemmaScope `params.npz`) — and the standard tensor table (plus `--tree` / `--dtypes` / `--filter` / `--limit` / `--json` / `--check-gpu`, and the `--list` / numeric-index / `--pick` flows) works unchanged. The `Source:` line reports honest transfer stats (`remote (6 range requests, 136.0 KiB fetched)`) — on-screen proof that the inspect read metadata, not weights. Cache-first like safetensors: a cached copy is read from disk with zero network requests. Closes the original GemmaScope dogfooding loop that motivated anamnesis's reader-based NPZ primitive. New library API: `inspect::inspect_npz` (async, cache-first, returns the info + source + optional `RangeStats`).
- **`http_range` module — the reusable `Read + Seek` substrate over HTTP Range requests** that the rest of the v0.11 line (remote safetensors / GGUF / PTH, `peek`) builds on. Public surface: `HttpRangeReader` / `RangeReader<F: RangeFetcher>` / `RangeStats`. Safety-first design: one authenticated redirect-free probe classifies access eagerly (file size, gated 401/403, no-Range-support), then **each range request targets the HF `/resolve` URL and follows the redirect to a freshly-signed CDN URL** — `reqwest` strips the `Authorization` header on the cross-host redirect, so the `Bearer` token is never sent to the CDN host. Per-request re-resolution is *required*, not just convenient: Xet-backed repos sign each CDN URL for the exact `Range` header that minted it (`ByteRange` policy condition), so a stored CDN URL cannot serve a second range — discovered live against `google/gemma-scope-2b-pt-res`, and it also makes signed-URL expiry a non-issue. Every response is validated: `206` required (a `200` from a Range-ignoring server is rejected *without reading the body*); `Content-Range` must match the request and probed size; bodies are streamed under a hard cap; the response `ETag` must stay identical across requests, so a file replaced upstream mid-inspect aborts cleanly. Hard budgets — 256 requests / 32 MiB per reader — stop pathological or adversarial archives from degenerating into a full download. Efficiency: 64 KiB tail prefetch (the `ZIP` end-of-central-directory scan costs one request), 4 KiB read-ahead coalescing, cached extents never re-fetched.

### Fixed

- **Chunked downloads of Xet-backed files no longer fail with `403 Forbidden` on every chunk.** The multi-connection download path reused the CDN URL resolved by its `bytes=0-0` probe for **all** chunk requests — but Xet-backed repos sign each CDN URL for the exact `Range` header that minted it (a `ByteRange` policy condition in the signed URL), so every chunk 403'd and the download hard-failed with no fallback. This hit any file at or above the 100 MiB default `chunk_threshold` in a Xet-backed repo (the class HF has been migrating repos to); it was confirmed live against `google/gemma-scope-2b-pt-res` after the same binding broke the v0.11.0 remote-inspect prototype. Chunk requests now target the HF `/resolve` URL and follow the redirect, minting a per-request signature bound to each chunk's own range — verified live: the exact failing command completes at full multi-connection speed (72.04 MiB over 4 connections in 6.0 s, SHA256-verified). The token-never-reaches-CDN guarantee is unchanged (`reqwest` strips `Authorization` on the cross-host redirect). The v0.9.5 `X-Amz-Expires` pre-check / mid-download re-probe machinery is removed as moot — every chunk request now carries a fresh signature regardless of download duration, which makes long-download URL expiry structurally impossible rather than heuristically mitigated. Resume sidecars are unaffected (their invariants key on etag/size/connections, not the URL).

### Changed

- **`anamnesis` `0.6.7` → `0.6.9`.** Picks up the Phase 6.14 convert-matrix completion (a `BF16` conversion hub, `amn convert` coverage, lower convert peak heap). Inert for hf-fm's inspect-only usage — the `inspect_*_from_reader` / `inspect_*_cached` API surface hf-fm drives is unchanged; the full test suite passes untouched. Keeps the dependency current ahead of the v0.11.0 remote-NPZ work, which builds directly on `anamnesis::inspect_npz_from_reader`.
- **`hypomnesis` `0.2.3` → `0.2.5`.** Picks up the new spilling-detection surface (VRAM over-commit reporting). Additive upstream — hf-fm's `--check-gpu` verdict path (`device_info` / `device_count` / `GpuDeviceInfo`) compiles and tests unchanged; adopting the spilling signal in the fit verdict is future work, not part of this bump.
- **Remote GGUF / PTH rejection now names each format's planned release.** `inspect <repo> file.gguf` without `--cached` says `planned for v0.11.2` (PTH: `v0.11.3`) instead of the generic `planned for v0.11`, and `.npz` no longer appears in the rejection at all (it works remotely now — see Added).

## [0.10.7] — CLI parity & scriptability

### Added

- **`download-file --dry-run` previews the matched file(s) and byte totals without downloading.** The default `download` command has had `--dry-run` since v0.9, but `download-file` rejected it ([CLI reference](docs/cli-reference.md) documented the gap) — so for a glob like `"pytorch_model-*.bin"` there was no way to see *which* files / *how many bytes* a transfer would pull before committing it. `download-file <repo> <file-or-glob> --dry-run` now resolves the file list (treating the positional `FILENAME` as the lone include filter, so it mirrors exactly what a real `download-file` would fetch) and prints the same file table / byte summary / recommended-config block as `download --dry-run`, behind a tailored `Repo` / `Revision` (+ `Flat`) header. A non-matching explicit filename errors (cleaner than the real path's raw HTTP 404, since the listing is in hand); a non-matching glob prints `No files matched pattern …` and exits 0 — mirroring the real single-file vs glob paths. Binary-side only; the renderer is the existing `download --dry-run` table, factored into a shared helper (no behavior change to `download --dry-run`).
- **`du --json` and `status --json` — the v0.10 `--json` parity set is now complete.** `du` and `status`, the two cache-introspection commands most likely to feed cron / CI (*"am I over budget?"*, *"is this repo complete?"*), printed only human tables while every sibling read command (`inspect` / `diff` / `info` / `list-files`) was already `jq`-pipeable. `du --json` emits `{cache_dir, repos[{repo_id, size, file_count, has_partial, last_modified}], total_bytes, total_files, repo_count}` (sorted by size; `last_modified` is Unix epoch seconds, always present); `du --tree --json` nests a per-repo `files` array; `du <repo> --json` is the per-file drill-down. `status --json` emits `{repos[{repo_id, file_count, size, has_partial}], model_count}` for the all-repos view, and per-repo `{repo_id, revision, commit_hash, cache_path, files[{filename, state, local_size?, expected_size?}], summary{total, complete, partial, missing, excluded}}` where `state` ∈ `complete`/`partial`/`missing`/`excluded`. `--json` emits valid JSON even on an empty cache. Binary-side only.
- **`diff --limit N` caps each section, mirroring `inspect --limit`.** `diff` printed the **entire** only-A / only-B / differ bodies with no cap — hundreds of rows on scaled-sibling comparisons (`gpt-oss-20b` vs `120b`), while `inspect` has had `--limit` since v0.9.5. `diff --limit N` now shows the first N tensors **per section** (only-A / only-B / differ independently), applied after `--filter`; `matching` is count-only and unaffected, and the summary line keeps the true counts (only the rendered body is capped). Each capped section prints a `… showing N of T (limit N)` note. `diff --json` gains a `truncated` object mirroring the `inspect --json` `{shown, total}` shape — present only when `--limit` cuts at least one section, and when present listing all three sections (each `{shown, total}`, untruncated ones reporting `shown == total`) for a stable schema. Binary-side only.
- **`list-files --json` emits a scriptable JSON object.** `list-files` carries the richest scriptable payload in the tool (filename, size, SHA256, cache status) yet was the only "list remote facts" command without `--json` — `inspect` / `diff` / `info` all had it — forcing pre-download scripts (size budgeting, checksum-manifest generation) to parse the aligned human table. `list-files <repo> --json` now prints `{repo_id, files[{filename, size, sha256}], total_bytes, file_count}`; the per-file `sha256` is the **full** (untruncated) digest, emitted as `null` for non-LFS files and **always present regardless of `--no-checksum`** (which stays a human-table-only declutter flag). With `--show-cached`, each file gains a `cached` word (`complete` / `partial` / `missing`) and the object gains a `cached_count`; `total_bytes` equals the sum of `files[].size` for budgeting. The per-file cache-state classification is now a typed `FileCacheState` enum shared by the human table (rendered as a glyph) and the JSON (as a word), so the two can't drift. Binary-side only.

## [0.10.6] — Dogfooding polish & onboarding

### Changed

- **README onboarding callout is now an intention-based, two-tutorial list.** The above-the-fold "New to hf-fm?" callout previously pointed only at the inspect tutorial; the v0.10.5 cache tutorial existed but surfaced solely in the Documentation table, so a newcomer reading the top of the README never saw it. It is now a two-bullet **"I want to…"** intention list — *"I want to know which model to download"* → [Inspect before you download](docs/tutorials/inspect-before-downloading.md), *"I want to manage the models on my disk"* → [Clean up before your disk fills](docs/tutorials/clean-up-before-your-disk-fills.md) — lifecycle-ordered (choose → manage), with the FAQ / CLI-reference pointers kept below. Both tutorials now surface at the same tier.
- **`inspect` / `diff` `--filter` is now case-insensitive.** v0.10.5 made `inspect --pick`'s substring matching case-insensitive, but `--filter` everywhere stayed case-sensitive (`name.contains(pattern)`), so `--filter "Layers.0"` silently matched nothing against `model.layers.0.*` for a user who had internalised the `--pick` contract. All eight `--filter` call sites across `inspect` (single-file, repo aggregate, shard-index summary, multi-file summary, both JSON paths) and `diff` (name set, dtype histograms) now route through one shared `matches_filter` predicate that lowercases both operands. **Behavior change** — it only *widens* matches (a case-sensitive match is still a match), so it cannot drop a result a script previously relied on; no library API change (binary-side only). Help text and the [CLI reference](docs/cli-reference.md) note the case-insensitivity.
- **Repo-level `inspect` rollups now give a consistent per-tensor-detail hint.** The shard-index summary printed a terse `Hint: use hf-fm inspect <repo> <filename> for per-tensor detail`, while the non-sharded multi-file summary printed a richer "this rollup hides tensor names — run … `--tree` (or `--dtypes`) for per-tensor detail." The two paths now share the richer wording, so a sharded vs non-sharded repo gives the same-quality nudge.
- **Doc clarifications across the reference docs.** The [CLI reference](docs/cli-reference.md) now documents the `du` `●` partial-download marker (legended in the README but previously absent from the reference) and adds a repo-level `inspect --filter` example; the README `status` row now distinguishes the per-repo four-state view (complete / partial / missing / excluded) from the all-repos table (`ok` / `PARTIAL`); and the [FAQ](docs/FAQ.md) "see a model's tensor names" entry covers the repo-level `--filter` name listing.
- **`FetchError::Auth` documentation corrected.** The variant's rustdoc claimed it was "reserved for future use" and that auth failures surface as `FetchError::Api`, but the gated-model pre-flight in `download` / `download_with_config` has actively returned `Auth` (no token, or token rejected on 401/403) since v0.9.3. The doc-comment now describes the real semantics, so library consumers (candle-mi, anamnesis) can rely on matching `Auth`. Doc-comment only; no behavior change.

### Fixed

- **`list-files` no longer prints "1 files".** The summary footer hardcoded the word `files`, so a single-match repo read `1 files, 3.68 GiB total` — the lone rollup in the binary that skipped the existing `pluralize()` helper every other summary uses. Now `1 file` / `N files`.
- **`inspect --json` now emits JSON on sharded repos instead of silently printing the human rollup.** On a sharded repo, `inspect <repo> --json` (and `--filter … --json`) with no aggregation flag (`--dtypes` / `--tree` / `--limit` / `--check-gpu`) returned early through the shard-index fast path, whose renderer (`print_shard_index_summary`) takes no `json` parameter — so it printed the human shard table, breaking any `jq` pipeline that fed it. `--json` now bypasses the shard-index fast path and falls through to the header-reading `print_multi_file_json`, emitting full per-tensor JSON (it reads the shard headers, which a `--json` caller wants). Higher severity than a cosmetic gap because it failed *silently*; the narrow scope (sharded repo + `--json` + no aggregation flag) is why it survived. The non-sharded repo path was already correct.
- **Filtered repo-level `inspect` now lists the matched tensor names.** `inspect <repo> --filter X` with no `FILE` (and no aggregation flag) printed only a per-file / per-shard match *count*, so learning *which* tensors matched meant re-running against a specific file. Both repo rollups now list the matched names, nested under each file / shard row, when a filter is active: the shard-index summary reads them straight from `model.safetensors.index.json`'s `weight_map` (no header reads), and the multi-file summary from the already-parsed headers. Names only — the `Hint:` points at the per-file `--tree` / `--dtypes` form for shapes/dtypes/sizes, and at `--limit N` to cap a broad match (which routes to the aggregated per-tensor table). Unfiltered output is unchanged. Completes the v0.10.6 `inspect --filter` repo-level pair alongside the `--json`-on-shard-path fix above.

### Security

- **`anamnesis` `0.6.5` → `0.6.7` — picks up the Phase 6.11 (pickle-VM) and 6.12 (vendored-ZIP) parser hardening that protects hf-fm's `inspect --cached` PTH / NPZ paths.** hf-fm hands untrusted on-disk files to anamnesis's parsers on every cached inspect, so anamnesis's untrusted-input hardening is hf-fm's hardening. 6.11 hardens the PTH pickle-VM interpreter and 6.12 the NPZ/ZIP archive path — exactly the `inspect_pth_cached` / `inspect_npz_cached` parsers hf-fm drives. Inert for hf-fm's metadata-only usage (it never calls `remember` / dequant); the `inspect_cached_*` integration suite passes unchanged, confirming identical inspect-path output. Continues the supply-chain-hygiene theme of the v0.10 line.

## [0.10.5] — Interactive inspect picker & the v0.10 security capstone

### Added

- **`hf-fm inspect <repo> [FILE] --pick` — interactive file selection** — collapses the v0.9.7 two-step `--list` → `inspect <repo> <n>` workflow into one command. With no positional, offers every supported tensor file (`.safetensors` / `.gguf` / `.npz` / `.pth` — multi-format from day one, sharing the unified listing described in the *Changed* entry below); with a positional, treats it as a **case-insensitive substring** filter over the repo-relative filename: a unique match auto-resolves (printing `Resolving to <name> (repo rev: <short-sha>)` on stderr, mirroring the numeric-index transparency line), several matches print a numbered table and prompt `Pick [1..N]:` on stderr. Under `--pick` the positional is never a numeric index — the picker *is* the selection mechanism; index resolution still applies without the flag. Composes with every rendering flag (`--dtypes`, `--tree`, `--filter`, `--limit`, `--check-gpu`, `--json`); conflicts with `--list` at clap parse time (it is the non-interactive form of the same listing). TTY safety: pre-flights `stdin.is_terminal() && stderr.is_terminal()` — stdout deliberately unchecked, so `--pick --json > out.json` keeps the picker on the terminal and JSON in the file; non-interactive contexts get a clear error pointing at the `--list` + index workflow. Cancellation: Ctrl-C exits via the standard interrupt path; Ctrl-D / empty input bails with `cancelled — no file picked` and a non-zero exit; invalid input (text, `0`, out-of-range) re-prompts without crashing. No new library API and no new dependencies — candidate narrowing and input parsing are pure binary-side helpers (`narrow_pick_candidates`, `parse_pick_input`) with seven new unit tests. Dogfooding origin: the typed-the-full-filename pain from candle [#3448](https://github.com/huggingface/candle/issues/3448) (`model.safetensors` in full for `--filter embed`) and candle [#2875](https://github.com/huggingface/candle/issues/2875) (50 exact characters of `transformer/demonCORESFWNSFW_fluxV13.safetensors` for a dtype histogram). Documented in the [FAQ](docs/FAQ.md) (new Discovery sub-question *"can I pick one interactively?"*), the [CLI reference](docs/cli-reference.md) (new `--pick` **and** `--list` flag rows — the latter had never been added — plus five new inspect examples), and the README.

- **First two case studies: [`docs/case-studies/`](docs/case-studies/)** — the long-deferred "first batch" the v0.10.0 docs effort reserved, now shipped. [Per-layer shape variation in Gemma 4](docs/case-studies/gemma4-per-layer-shape-variation.md) (from candle [#3448](https://github.com/huggingface/candle/issues/3448)) shows `inspect --tree` distinguishing a per-layer architecture change from a "constant" one — including the wrong first answer a single-layer `--filter` invited. [Reconstructing an OOM from a crash log](docs/case-studies/qwen3-next-memory-forensics.md) (from candle [#3530](https://github.com/huggingface/candle/issues/3530)) shows `inspect --dtypes` giving on-disk ground truth, and fingerprinting a model the reporter never named. Both are deliberately **honest about outcome** ("mitigated success" — correct diagnosis posted or drafted, but the upstream loop never closed), because the transferable lesson is in the workflow, not the issue's close state. Synthesized from the [`docs/issues/`](docs/issues/) reply archive; cross-linked from the README docs table and the archive README.
- **New tutorial: [Clean up before your disk fills](docs/tutorials/clean-up-before-your-disk-fills.md)** — the cache-management capstone of the v0.10 line, and the second entry in `docs/tutorials/`. Walks the full `du` → `status` → `cache` workflow on the maintainer's real 592 GiB / 66-repo cache: the `du` family for visibility (`--age`, `--tree`, numeric drill-down), `status` for per-file health (including the v0.10.5 per-file partial attribution and the `.chunked.part`-is-resume-state lesson), then `cache delete` / `clean-partial` / `gc` (both eviction budgets, `--except`, the last-accessed caveat, the active-download guard) / `verify` (legend semantics — `missing` is normal in quant repos, `mismatch` is the number that must be 0) / `path`. Every output block is an exact capture; every destructive command is shown with `--dry-run` or its confirmation prompt answered `n` — the tutorial's safety discipline, replacing the SHA-pinning convention of the inspect tutorial since cache contents are machine-local. Cross-linked from the README docs table, the FAQ's disk-full entry, and the inspect tutorial's closing section. Organizing idea: **`du` for seeing, `cache` for acting** (Docker's `df` / `prune` separation). The `status` / `clean-partial` / resume sections show real partial-download state, captured by deliberately interrupting a `--preset safetensors` download of the ungated `NousResearch/Meta-Llama-3.1-8B` mirror (license-free, reproducible) and re-capturing as it resumed from 56–67%: a genuine four-state `status` (`complete` / `PARTIAL` with per-file sidecar-true bytes / `MISSING` / `excluded`), the `du ●` marker, and the cache-wide `clean-partial --dry-run` preview.

### Changed

- **`hf-fm inspect --list` and the numeric-index argument now cover all four supported tensor formats** — the listing universe behind `inspect <repo> --list` and `inspect <repo> <n>` was still `.safetensors`-only (its v0.9.7 birth shape), even though the per-file dispatcher has handled `.gguf` / `.npz` / `.pth` (cached) since v0.10.3. Both now enumerate every supported tensor file, so a GGUF-only repo no longer answers `--list` with "No .safetensors files" and `inspect <repo> 2` can resolve to a `.npz`. One shared numbered universe also serves the new `--pick` flag, so `#N` means the same file in `--list`, `<n>`, and the picker. Note: in mixed-format repos, existing numeric indices shift (the alphabetical list now contains more files) — `--revision` pinning behaves as before. Picking a non-safetensors file without `--cached` produces the existing clear "remote <FMT> inspect not yet supported (planned for v0.11)" error. New library API (additive): [`inspect::list_cached_tensor_files`](src/inspect.rs), [`inspect::is_supported_tensor_file`](src/inspect.rs), [`inspect::SUPPORTED_TENSOR_EXTENSIONS`](src/inspect.rs), and the [`inspect::TensorFileListing`](src/inspect.rs) alias (`SafetensorsListing` is kept as an alias of it; `list_cached_safetensors` is unchanged). Four new unit tests cover the extension predicate (all four formats, case-insensitivity, nested paths, rejections).

### Fixed

- **`--timeout-total-secs` is now a hard wall-clock cap on in-flight downloads, not just a between-files check** — the overall budget was enforced only at file-spawn boundaries (`download_all_files_map`) and between completed join results, and was **ignored entirely** by `download-file` (`download_file_by_name` never referenced it). So a single dominant file ran to `--timeout-per-file-secs` (default 300 s) regardless: `hf-fm download-file openai-community/gpt2 model.safetensors --timeout-total-secs 3` downloaded the whole 522 MiB and exited 0. Both paths now bound the in-flight `dispatch_download` future by the total budget — the batch path via a shared absolute `tokio::time::timeout_at(overall_start + limit)` deadline (so a file spawned late gets only the remaining time), the single-file path via the new `bound_by_total_timeout` helper. The per-file timeout still applies inside; the effective cap is `min(per-file, remaining-total)`. Verified live: the same gpt2 command now aborts with `timeout downloading model.safetensors after 2s` (leaving a resumable partial, as designed). Three new `start_paused` virtual-time unit tests (budget-elapsed → `Timeout`, fast success passes through, `None` budget unbounded); `tokio`'s `test-util` dev-feature added for them. Surfaced while staging the cache-tutorial interrupts, where short budgets failed to interrupt single-file downloads. Docs caught up in the same release: `--timeout-per-file-secs` / `--timeout-total-secs` were **entirely undocumented** in the [CLI reference](docs/cli-reference.md) (now in the Download flags table and the `download-file` shared-flags note), the [configuration](docs/configuration.md) builder table's `timeout_total` description was clarified to "hard wall-clock cap on the whole batch including in-flight files," and the [FAQ](docs/FAQ.md) timeout entry's stale "bounds the entire batch when downloading many files" framing — the very framing the bug grew from — was corrected.
- **`hf-fm diff` gets the same gated-repo diagnosis as `inspect`** — `diff` issues the identical header Range requests against *two* repos and dumped the same raw `403 Forbidden` when either side was gated. Each side's tensor fetch is now wrapped separately with the shared upgrade helper (renamed `enrich_gated_inspect_error` → `enrich_gated_content_error`), so the error names exactly which repo needs its license accepted — no both-sides ambiguity, no combined message to parse. Sibling follow-up to the inspect fix below, closed in the same release.
- **`hf-fm inspect` now diagnoses gated repos instead of dumping a raw `403 Forbidden`** — `download` has had a gated-model pre-flight since v0.9.3, but `inspect`'s HTTP Range path surfaced the bare transport error (`Range request for model-00002-of-00004.safetensors returned status 403 Forbidden`), leaving the user to guess among missing token / unaccepted license / fine-grained-token permissions. The trap is sharpened by the Hub serving a gated repo's **metadata publicly**: `list-files` fills in sizes and SHA256s without any authorization, so everything *looks* accessible until the first content byte is requested. On a `returned status 401/403` inspect error, hf-fm now makes one best-effort metadata probe (`discover::fetch_model_card`, the same check the download pre-flight uses) and, when the repo is confirmed gated, replaces the raw error with an actionable `FetchError::Auth`: license URL + `HF_TOKEN`/`--token` guidance when no token was sent, or token-rejected guidance (noting that each gated family is licensed separately — a Llama 3.2 grant does not cover Llama 3.1 — and that fine-grained tokens need gated-repo read permission) when one was. Probe failures (network, private repo) fall back to the original error untouched; non-gated 403s pass through. Binary-side only — no library change. Three new unit tests cover the status classification and the pass-through. Dogfooding origin: this session's `inspect meta-llama/Llama-3.1-8B --check-gpu` 403 while provisioning the Goodfire geometric-calculator replication. Documentation aligned in the same release: the [FAQ's gated-model answer](docs/FAQ.md) is rewritten (it still claimed 401/403 surfaced as raw `FetchError::Api` / `RepoNotFound` — stale since the v0.9.3 pre-flight) and now names the three traps (public metadata, per-family licenses, fine-grained-token permission); the [CLI reference](docs/cli-reference.md) inspect section and `--token` row gain the gated note; the crate-level rustdoc `Authentication` section documents the download-pre-flight vs library-`inspect` error contract (`FetchError::Auth` vs `FetchError::Http`) and the CLI upgrade.
- **The `cache clean-partial` integration test no longer deletes real resume state from the developer's cache** — `tests/cli.rs` ran `cache clean-partial --yes` against the actual `~/.cache/huggingface/hub`, so any `cargo test` run silently destroyed the `.chunked.part` + `.state` resume files of genuinely-interrupted downloads on the machine (discovered when it wiped two deliberately-staged partials during the 2026-06-12 tutorial-capture session — exactly the "bytes on disk survive" contract v0.9.8 promises, broken by our own test suite). The test now runs `--dry-run` (same scan, same rendering, zero deletion) and accepts either the no-partials notice or the removal preview.
- **`hf-fm status <repo>` now attributes partial downloads per-file instead of repo-wide** — during any active (or interrupted) download, every file absent from the snapshot directory printed `PARTIAL` with the *same* downloaded size: the size of the first `.chunked.part` found in `blobs/`, regardless of which file it belonged to (a 4.1 KiB `data_summary_card.md` reported "2.49 GiB downloaded"). Worse, the repo-level short-circuit sat before the `Excluded` / `Missing` arms, so preset-excluded and genuinely-missing files were swallowed into `PARTIAL` too, inflating `partial_count()`. [`cache::repo_status`](src/cache.rs) now keys the lookup per-file: an absent file is `Partial` only when *its own* `blobs/<sha256>.chunked.part` exists (the chunked download path names temp blobs by the file's etag, which for LFS files **is** the content `SHA256` — the mapping was already on disk), with `local_size` read from that blob; files with no chunk of their own fall through to `Excluded` / `Missing` as designed. Non-LFS files (no `sha256` in the API listing) report `Missing` until finalized — they never take the chunked path's named temp blob anyway. The repo-level `find_partial_blob_size` helper stays for the `du` / GC paths (`CachedModelSummary.has_partial`, `repo_has_partial`), which are repo-scoped by design; the now-unused `has_partial_blob` wrapper is removed. Reporting-only fix (transfers were always finalized correctly). Three new unit tests cover own-chunk attribution, the another-file's-chunk regression, and the no-`sha256` case. Surfaced by the 2026-06-10 Phi-3.5-mini dogfooding session ([report](docs/dogfooding-feedbacks/hf-fm-dogfooding-status-partial-misattribution.md)). **Refined while staging the cache-tutorial captures (2026-06-12):** the chunked download preallocates its temp blob at full size, so the blob's file length reads as `total_size` from the first byte — meaning a freshly-interrupted 4.66 GiB shard with 2.85 GiB actually transferred would have shown `4.66 GiB / 4.66 GiB PARTIAL`. `local_size` now prefers the sum of per-chunk `completed` offsets from the v0.9.8 `.chunked.part.state` resume sidecar (the same numbers the resume path trusts), falling back to the blob length only when the sidecar is absent or unparseable (pre-v0.9.8 leftovers). Two more unit tests (sidecar-sum preference, corrupt-sidecar fallback).

### Changed

- **`inspect --check-gpu` now works on macOS / Apple Silicon** — via a `hypomnesis` `0.2.1` → `0.2.3` bump. 0.2.3 adds first-class macOS support, reading the device-wide GPU budget through `MTLDevice.recommendedMaxWorkingSetSize` — exactly the `device_info` figure `--check-gpu` consumes — so the fit verdict now resolves on a Mac instead of reporting no GPU. The new `objc2` / `objc2-metal` deps are `cfg(target_os = "macos")`-gated, so Linux/Windows builds compile byte-identical. hf-fm-side cost was one line: `gpu_check::friendly_error` now handles the `HypomnesisError::Pdh` variant (added in 0.2.2 alongside the Windows PDH per-process backend) explicitly, which `wildcard_enum_match_arm = "deny"` requires now that it is a known variant. Pulled forward from the originally-planned v0.12.x bump because the macOS `device_info` win was a `--check-gpu` benefit the deferral never contemplated (the deferral was about the *per-process* backend being unused weight — still true, and still gated until `--check-gpu --processes` in v0.12.x). Surfaced by the Dependabot grouped-update PR, which CI correctly rejected because its lock-only bump couldn't carry the one-line code fix.

### Security

- **`anamnesis` `0.6.1` → `0.6.5` — picks up the Phase 6.7 parser-hardening that protects hf-fm's `inspect --cached` paths.** hf-fm hands untrusted on-disk files to anamnesis's parsers on every cached inspect (`parse_gguf`, `inspect_npz`, `parse_pth`, `parse_safetensors_header_from_reader`), so anamnesis's untrusted-input hardening is hf-fm's hardening. The pinned 0.6.1 had only the Phase 6.6 unguarded-allocation caps; **0.6.2 (Phase 6.7)** adds the audit-and-fuzz pass against the [candle #3533](https://github.com/huggingface/candle/issues/3533) / [#3556](https://github.com/huggingface/candle/pull/3556) DoS class — NPZ rejects a shape-derived `data_bytes` exceeding the ZIP entry's honest uncompressed size *before* allocating; GGUF validates a declared string length against the remaining file bytes *before* allocating; a shared `checked_num_elements` removes a debug-panic / release-wrap on adversarial shapes; and a `cargo fuzz` harness ran ~1.5 M executions per parser with zero crashes. The intervening 0.6.4 / 0.6.5 changes are **dequant-path only** (BnB nibble order, AWQ interleave, `remember` output orientation) — `BREAKING` for dequantization consumers but **inert for hf-fm, which only inspects metadata and never calls `remember`/dequant**; the full `inspect_cached_*` integration suite (GGUF / NPZ / PTH / BnB / quantized / sharded) passes unchanged, confirming the inspect-path API and output are identical. The upgrade also drops a transitive dependency (`zopfli`), trimming the tree by one crate. Continues the supply-chain-hygiene theme below.
- **Supply-chain hardening — the v0.10 capstone.** Three additions close the gap a tool that parses untrusted tensor files and does network I/O should not have: a **`SECURITY.md`** with a private-disclosure path (GitHub Security Advisories), a documented threat model (malformed-file parser DoS, path traversal, credential leakage, TLS), and the existing hardening inventory; a **`cargo audit` CI job** (via `taiki-e/install-action`) that fails the build on any RUSTSEC advisory against a locked dependency; and a **`.github/dependabot.yml`** for weekly grouped cargo + github-actions updates (security updates exempt from grouping). Added Dependabot complements audit: audit fails CI, Dependabot opens the fix PR.
- **`rustls-webpki` `0.103.12` → `0.103.13`** ([RUSTSEC-2026-0104](https://rustsec.org/advisories/RUSTSEC-2026-0104) — reachable panic in certificate-revocation-list parsing), a transitive dependency via `reqwest` / `hyper-rustls`. **Caught by the new `cargo audit` job on its very first run** — exactly the class of latent CVE the manual-`cargo update` cadence was missing. `Cargo.lock`-only change; no source change, no API impact.
- **CI now runs the test suite on Windows as well as Linux** (`test` job matrixed over `ubuntu-latest` + `windows-latest`). Windows is a first-class hf-fm target — the `hypomnesis` DXGI GPU path, Windows path handling, and the very Defender/Authenticode concerns surfaced this release were previously never exercised in CI. `fail-fast: false` so a platform-specific failure doesn't mask the other platform's result.

## [0.10.4] — KV-cache & hybrid-Mamba GPU budgeting

### Added

- **`hf-fm inspect <repo> [FILE] --check-gpu --context N` — KV-cache memory budgeting** — the GPU-fit verdict now folds in the KV cache at a user-supplied context length and reports a real fit against `weights + KV`, replacing the v0.10.1 weights-only disclaimer. The estimate is **parameter-driven** — read from the model's `config.json`, not a per-family lookup table: `2 × num_hidden_layers × num_key_value_heads × head_dim × N × elem_bytes` (the `2` covers K and V, batch 1), with `num_key_value_heads` for GQA (falling back to `num_attention_heads` for MHA), an explicit `head_dim` when present (Gemma 256, Qwen3 128) else `hidden_size / num_attention_heads`, and `elem_bytes` from the activation `torch_dtype` (bf16 / fp16 = 2, **independent of weight quantization**). Architecture-aware where the naive formula breaks: sliding-window models cap at the window (Mistral / Phi uniform; Gemma-2 1:1 and Gemma-3 `sliding_window_pattern` 5:1 mixed local/global are blended), and multi-head latent attention (DeepSeek `MLA`, detected via `kv_lora_rank`) is **skipped with a note** rather than printing a ~10×-wrong number. When `config.json` is missing or lacks the attention dims, the verdict prints `KV cache: unavailable (<reason>)` and falls back to weights-only — `--check-gpu` never gates (always exits 0). `--context` requires `--check-gpu` (clap parse-time `requires`). `--json` gains a `kv_cache` object (`context`, `elem_bytes`, `bytes`, `path` ∈ {`exact`, `sliding_window_capped`, `sliding_window_partial`, `mla_skipped`, `unavailable`}, plus `window` / `reason` where applicable) and `model.total_bytes`; the top-level `fits` / `headroom_bytes` / `short_bytes` are measured against `weights + KV` when computable; without `--context` the JSON is byte-identical to prior releases. New library API: [`inspect::ModelConfig`](src/inspect.rs) (also re-exported at the crate root as `hf_fetch_model::ModelConfig`, parallel to `AdapterConfig`), [`inspect::fetch_model_config`](src/inspect.rs) / [`inspect::fetch_model_config_cached`](src/inspect.rs), [`inspect::torch_dtype_bytes`](src/inspect.rs). Validated on a real RTX 5060 Ti: Llama-3.2-3B (weights 5.98 GiB) reads ✓ at ctx 4096 (Total 6.42 GiB) but ✗ at ctx 131072 (KV alone 14.00 GiB, Total 19.98 GiB) — exactly the weights-fit-but-OOM-at-context case the weights-only verdict missed. **Known limitations** (to be surfaced in the user docs): `MLA` is skipped; mixed sliding-window is approximate (within a few percent); the KV element size is assumed equal to the activation dtype — a `--kv-dtype {fp16,bf16,fp8,q8,q4}` override is a planned fast-follow (the math fn is already parameterized on the element size). 16 new unit tests cover the math + JSON (MHA / GQA / explicit head_dim / uniform-SWA cap / partial-SWA blend / MLA-skip / unavailable / dtype mapping / fit-vs-total); 4 integration tests cover the CLI render, the `kv_cache` JSON object, the no-`--context` regression, and the clap rejection.
- **`--check-gpu --context` now budgets hybrid Mamba/attention models correctly** — for hybrids (Granite-4, Nemotron-H, Bamba, Qwen3-Next) only a *few* layers are attention (Nemotron-H: 4 of 52); KV applies only to those, while the recurrent (Mamba / linear-attention) layers hold a fixed state that does **not** grow with context. Budgeting KV over every layer overstates the cache ~13×. The verdict now counts attention-only layers via four `config.json` signals — `layer_types` (Granite-4), `hybrid_override_pattern` (Nemotron-H: `*`=attn / `M`=Mamba / `-`=FFN), `attn_layer_indices` (Bamba), `full_attention_interval` (Qwen3-Next) — and adds a fixed `Recurrent state` line for **Mamba2** families: `n_heads × d_head × d_state` (SSM) `+ conv_dim × d_conv` (conv), reading both key conventions (`mamba_n_heads` / `mamba_d_state` and `mamba_num_heads` / `ssm_state_size`). Non-Mamba2 recurrent layers (Qwen3-Next Gated `DeltaNet`, Jamba Mamba1) get a correct KV term but their state is labeled `excluded (small, constant)`. Output gains `KV cache @ ctx=N: X (A attn layers)` + `Recurrent state: Y (M Mamba2 layers, constant)` and `Total: weights + KV + state`; `--json`'s `kv_cache` gains `path: "hybrid"` with `attn_layers` / `recurrent_layers` / `kv_bytes` / `recurrent_bytes`. A pure transformer that merely lists `layer_types` (Gemma-3's all-attention list) is **not** misclassified as hybrid (the classifier requires ≥1 recurrent layer). New `gpu_check::KvCachePath::Hybrid` variant. Validated on a real RTX 5060 Ti: Granite-4-tiny (6.67B, 4 of 40 layers attention) at ctx 32768 budgets **256 MiB KV + 27.9 MiB recurrent** (vs ~2.5 GiB if all 40 layers held KV) — Total 12.70 GiB, fits with 694 MiB headroom. 11 new unit tests: the four detection mechanisms, pure-transformer-is-not-hybrid, Mamba2 state (both conventions + missing-dims), hybrid KV with recurrent included / excluded, and the `hybrid` JSON tag.
- **`hf-fm inspect <repo>` (no FILE) now prints a discoverability hint for single-`.safetensors` repos** — the bare repo rollup shows only `File` / `Tensors` / `Params` columns, hiding every tensor name, with no nudge toward the per-tensor views that exist. When the repo resolves to exactly one `.safetensors` file (the common case, where the rollup is a single row plus a param count), a footer line now points the way: `Hint: this rollup hides tensor names — run \`hf-fm inspect <repo> <file> --tree\` (or \`--dtypes\`) for per-tensor detail.` Suppressed under `--filter` (already a deliberate drill-down) and for multi-shard repos (whose per-file breakdown is itself useful) and in `--json` mode (the hint is human-readable only). Surfaced by the mdlm-owt dogfooding session, where the bare rollup (`131 tensors, 169.6M params`) gave no signal that `--tree` would reveal the layout.

### Security

- **`anamnesis` dependency bumped `0.5.0` → `0.6.1` to pick up its parser-hardening release** (anamnesis Phase 6.6, triggered by the [`candle #3533`](https://github.com/huggingface/candle/issues/3533) audit; CWE-770 / CWE-1284 / CWE-400). anamnesis 0.6.1 hardens every format parser against unguarded-allocation DoS: the PTH `mmap` path now enforces the 100 MiB `data.pkl` cap *before* slicing the mmap and running the pickle VM (previously bounded only by file size), NPZ `header_len` (a `u32` reachable up to 4 GiB) is rejected against a new 1 MiB cap before the header buffer is allocated, and a 64 MiB per-opcode cap bounds the `BINUNICODE` / `BINSTRING` / `BINBYTES` clones in both pickle entry points. This directly protects hf-fm's `inspect <repo> file.{pth,npz,safetensors} --cached` paths — the only place hf-fm hands an untrusted on-disk file to an anamnesis parser — so a malformed or malicious cached file now fails fast with an `AnamnesisError::Parse` instead of driving a multi-GiB allocation. Legitimate files are unaffected. No public API change in anamnesis and **no code change in hf-fm**: the intervening 0.6.0 (Phase 6 `amn convert` matrix) is API-additive and unused here, and the build compiles cleanly on 0.6.1 against the same `gguf` / `npz` / `pth` / `bnb` / `gptq` / `awq` feature set.

### Fixed

- **`hf-fm inspect <repo>` (no FILE) now reports an accurate repo-level `Source:` line** — the network repo-inspect path previously hardcoded `Source: mixed` regardless of provenance. `inspect_repo_safetensors` returns a per-file [`inspect::InspectSource`](src/inspect.rs), but it was discarded one line later (`.map(|(name, info, _source)| (name, info))`), so `mixed` printed even when every file had been fetched remotely — a constant masquerading as computed state. The label is now derived from the actual per-file sources: `cached` (all local), `remote` (all range-fetched), or `mixed (N cached, M remote)` for a genuine split (the network path resolves each file cache-first, so a partially-cached repo legitimately mixes the two). Brings the repo-level header into line with the per-file `inspect`'s already-accurate `cached` / `remote (2 HTTP requests)` label. New private helper `multi_file_source_label` in [src/bin/main.rs](src/bin/main.rs) with five unit tests (empty / all-cached / all-remote / mixed-counts / single-file). Surfaced by the mdlm-owt dogfooding session.
- **v0.10.3 Phase C `Format:` / `Size:` lines now fire on cached BnB / GPTQ / AWQ safetensors** — the `anamnesis` dependency in [Cargo.toml](Cargo.toml) was missing the `bnb`, `gptq`, and `awq` features, so anamnesis's tensor-name classifier (`classify_tensor` in `anamnesis::parse::safetensors`) routed `.qweight`, `.scales`, `.quant_map`, `.absmax`, `.SCB` etc. to `TensorRole::Passthrough`, `detect_scheme` returned `Unquantized`, and the Phase C renderer skipped the new lines. Surfaced empirically: `inspect medmekk/Llama-3.2-1B-Instruct-bnb-nf4-double-quant model.safetensors --cached` showed no Format/Size lines and `--json` returned `quant_info: None`, while the FP8 path (dtype-driven, no feature gate) worked correctly. Fix is purely additive on hf-fm's side — the three feature flags are pure code-gates in `anamnesis` (no extra transitive deps) — and unlocks the four schemes the changelog listed under v0.10.3 Phase C (`Bnb4`, `BnbInt8`, `Gptq`, `Awq`). Surfaced while validating v0.10.3 against the anamnesis Phase 5 Step 1c double-quant fixture set; the BnB DQ candidate-hunt workflow that motivated Phase C is now answerable in one inspect command (Format line + `nested_absmax` filter) instead of requiring tensor-table grepping.

## [0.10.3] — Cached-file format coverage

### Added

- **`hf-fm inspect <repo> file.safetensors --cached` now surfaces quantization detection** — Phase C of the [v0.10.3 plan](docs/roadmaps/cache-management-roadmap.md). Quantized safetensors files gain two new lines below the existing `Header:` line: `Format: <scheme>` (one of `FineGrainedFp8` / `PerChannelFp8` / `PerTensorFp8` / `Gptq` / `Awq` / `Bnb4` / `BnbInt8` per anamnesis's `QuantScheme`) and `Size: <stored> stored -> <dequantised> (BF16)` (the dequantised estimate is anamnesis's bf16-equivalent size: `byte_len × 4` for BnB-NF4/FP4 packed nibbles, `num_elements × 2` for FP8/GPTQ/AWQ/BnB-INT8 weight tensors, plus passthrough tensors copied as-is). Unquantized safetensors files render no new lines — the absence communicates "this is full precision". Pulled from anamnesis's `InspectInfo::from(&SafetensorsHeader)` (no extra I/O; the parse already happened on commit `26ef266`'s reader call). New library API: [`inspect::QuantInfo`](src/inspect.rs) (a hf-fm-owned struct holding `scheme: String, stored_bytes: u64, dequantized_bytes: u64`; the `scheme` field stores `QuantScheme`'s `Display` output rather than the enum directly so downstream library consumers aren't coupled to anamnesis's `#[non_exhaustive]` enum). Surfaced on the cached path only; the remote safetensors path's `quant_info` is `None` until v0.11.1 migrates that path to anamnesis. JSON output is additive — `quant_info` field gated by `#[serde(skip_serializing_if = "Option::is_none")]` so non-quantized + non-safetensors output stays byte-identical.
- **`hf-fm inspect <repo> file.pth --cached`** — Phase B commit 6 of the [v0.10.3 plan](docs/roadmaps/cache-management-roadmap.md). New `.pth` dispatch in the cached-inspect path via `anamnesis::parse_pth(path)` + the metadata-only `ParsedPth::tensor_info()` (new in anamnesis `0.5.0` — replaces the earlier `.tensors()` which would materialise each tensor's data via `Cow<'a, [u8]>`; the new method walks the parsed metadata only, no further I/O beyond the initial mmap). The new public helper [`inspect::inspect_pth_cached`](src/inspect.rs) mirrors `inspect_npz_cached`'s shape exactly. Same synthesised-offsets pattern as NPZ: anamnesis exposes per-tensor `byte_len`, hf-fm builds cumulative `(start, end)` pairs so `byte_len()` (= `end - start`) renders the correct size in the tensor table. `metadata: None`, `header_size: 0` (PTH has no metadata block analogous to safetensors's `__metadata__` or GGUF's KV table; the rare `big_endian` flag is not surfaced — can be added as a synthetic `pth.big_endian` key in a future patch if real users request it). Remote PTH inspect (no `--cached`) errors with the same "remote PTH inspect not yet supported (planned for v0.11): pass --cached after downloading..." wording. The `pth` feature is added to `anamnesis`'s feature list (was already enabled at registry-resolve time by commit a6ad095's bump; this commit toggles it on for hf-fm's build). New integration test `inspect_cached_pth_renders` in `tests/cli.rs` + new `find_cached_pth_repo()` helper.
- **`hf-fm inspect <repo> file.npz --cached`** — Phase B commit 5 of the [v0.10.3 plan](docs/roadmaps/cache-management-roadmap.md). New `.npz` dispatch in the cached-inspect path via `anamnesis::inspect_npz(path)`, which reads only the ZIP central directory + per-entry NPY headers (no tensor data is touched). The new public helper [`inspect::inspect_npz_cached`](src/inspect.rs) mirrors `inspect_gguf_cached`'s shape exactly: takes `(repo_id, filename, revision)`, returns the format-agnostic `SafetensorsHeaderInfo`. Per-tensor `(name, shape, dtype)` flow through directly; `data_offsets` is synthesised as cumulative `(start, end)` pairs from per-tensor `byte_len` (anamnesis doesn't surface real on-disk offsets for NPZ — they live inside ZIP entries — so the synthetic offsets preserve `byte_len()` correctness without claiming on-disk truth). `metadata: None` (NPZ has no metadata block analogous to safetensors' `__metadata__` or GGUF's KV table). Remote NPZ inspect (no `--cached`) errors with the same wording pattern v0.10.2 introduced for GGUF: `remote NPZ inspect not yet supported (planned for v0.11): pass --cached after downloading <file> with hf-fm download`. New integration test `inspect_cached_npz_renders` in `tests/cli.rs` + new `find_cached_npz_repo()` helper that mirrors `find_cached_gguf_repo` exactly so future NPZ tests share the same skip-pattern.
- **`hf-fm inspect <repo> file.gguf --cached --tree`** — extends `--tree` to GGUF. The tree pipeline (`build_tree` → `collapse_ranges` → `try_collapse_range` → `render_tree`) is format-agnostic by construction: numeric-sibling collapse parses segment names via `.parse::<usize>()` and verifies structural equality across siblings, so GGUF's `blk.<N>.<part>` naming collapses to `blk.[0..N]` exactly the way safetensors' `model.layers.<N>.<part>` collapses to `model.layers.[0..N]`. No production code change was needed; the new `inspect_cached_gguf_tree_renders` integration test and the new `find_cached_gguf_repo()` helper in `tests/cli.rs` confirm the end-to-end render works on any cached `.gguf`. Closes the v0.10.2 deferred-GGUF-rendering item (Phase A commit 2 of the [v0.10.3 plan](docs/roadmaps/cache-management-roadmap.md)).
- **`hf-fm inspect <repo> file.gguf --cached --dtypes`** — extends `--dtypes` to GGUF. The aggregator (`compute_dtype_groups`) already buckets by `t.dtype` string and sums per-tensor `t.byte_len()` directly — no `dtype_bytes()` lookup is involved — so GGUF quantization dtypes (`Q4_K_M`, `Q2_K`, `IQ4_NL`, `F32`, …) bucket transparently with the byte counts anamnesis populates at parse time. No production code change was needed; the new `inspect_cached_gguf_dtypes_renders` integration test in `tests/cli.rs` (reusing `find_cached_gguf_repo()` from commit 2) confirms the histogram renders end-to-end with the expected `Dtype` / `Tensors` / `Params` / `Size` columns and at least one GGUF-quantization row. Closes the v0.10.2 deferred-GGUF-rendering item (Phase A commit 3 of the [v0.10.3 plan](docs/roadmaps/cache-management-roadmap.md)).
- **`hf-fm list-families --show quant`** — opt-in column read from each cached repo's `config.json` `quantization_config.quant_method` field (the transformers-standard location). Falls back to `gguf` when any cached file in the newest snapshot directory has a `.gguf` extension. Closes [Gap 3 of the anamnesis Phase 5 dogfooding report](docs/dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-phase5.md) — the "what BnB models do I have cached" question no longer requires scanning repo names. New library API: [`cache::FamilyEntry`](src/cache.rs); [`cache::list_cached_families`](src/cache.rs) return type evolves from `BTreeMap<String, Vec<String>>` to `BTreeMap<String, Vec<FamilyEntry>>` (the only existing caller is `run_discover`, which uses `.into_keys()` and is unaffected).
- **`hf-fm list-families --tag <TAG>`** — filter cached repos by a HuggingFace tag (case-insensitive). Tags are fetched at query time via [`discover::fetch_model_card`](src/discover.rs), fanned out through a bounded `tokio::sync::Semaphore` (8 permits) — same pattern as `search --show size` from [`27199bf`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/commit/27199bf). Per-repo fetch failures silently drop the row from the filter result (the listing is not aborted). Empty families are pruned. Closes [Gap 8](docs/dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-phase5.md). New library API: [`discover::fetch_tags_concurrent`](src/discover.rs). No persistence change — `Snapshot` schema stays at v1 (tags are not cached locally; the user's design preference was query-time fetch over schema bump).
- **`hf-fm cache path <REPO_ID> --revision <REV>`** — the long-promised revision flag (the help text at [src/bin/main.rs:534-544](src/bin/main.rs#L534-L544) previously carried a "planned for a future `--revision` flag" note). When set, `cache path` resolves the snapshot directory for the named ref instead of `main`. The error wording also adapts: "repo X is cached but has no ref for `v2`" instead of `"main"`. Closes [Gap 9](docs/dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-phase5.md) — the last "acknowledged but unimplemented" item from the report.
- **`hf-fm search --show <COLUMNS>`** — opt-in result enrichment. `--show tags` appends the full tag list inline (free; already in the HF API payload — no extra round-trip). `--show size` adds a total-repo-size column (formatted via the existing [`format::format_size`](src/format.rs#L25-L54) helper) populated by one extra `/api/models/{repo_id}?blobs=true` request per result, fanned out through a bounded `tokio::sync::Semaphore` (8 permits) to stay friendly to the HF Hub on `--limit 100`-style invocations. Per-repo size lookups that fail render as `—`; the search itself is **not** aborted on a single failure. Closes [Gap 1 of the anamnesis Phase 5 dogfooding report](docs/dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-phase5.md) — the "filter 13 search results to actually-`bitsandbytes`-tagged + under 1 GiB" workflow that previously took 9–11 commands now takes one: `hf-fm search fp4 --tag bitsandbytes --show tags,size`. New library API: [`hf_fetch_model::discover::fetch_repo_total_size`](src/discover.rs) and [`hf_fetch_model::discover::fetch_repo_sizes_concurrent`](src/discover.rs).
- **`hf-fm status --preset <P>` + `.hf-fm-snapshot.json` sidecar** — closes [Gap 5 of the anamnesis Phase 5 dogfooding report](docs/dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-phase5.md). `download` now writes a tiny JSON sidecar at the repository's cache root (`{cache_root}/models--{org}--{name}/.hf-fm-snapshot.json`) recording the `--preset` used at download time (plus `--filter` and `--exclude` glob lists, reserved for a future patch — the schema is `version: 1` so consumers can negotiate). `status` reads the sidecar and reports files that don't match the recorded preset's glob list as `excluded` instead of `MISSING`, distinguishing intentional skips from incomplete downloads. `status --preset <P>` overrides the sidecar and **works retroactively** on caches that pre-date this feature (no sidecar required). New `FileStatus::Excluded { expected_size }` variant on the already-`#[non_exhaustive]` enum. New library API: [`hf_fetch_model::cache::Snapshot`](src/cache.rs), [`read_snapshot`](src/cache.rs), [`write_snapshot`](src/cache.rs), [`SNAPSHOT_FILENAME`](src/cache.rs), [`SNAPSHOT_VERSION`](src/cache.rs). Single source of truth for preset → glob mapping: new [`hf_fetch_model::config::preset_globs`](src/config.rs) consumed by both the `download` path (via [`Filter::safetensors`](src/config.rs) et al., refactored to share the same constants) and the `status` path. Sidecar write is best-effort — failures emit a `warning:` line on stderr but do not fail the download.
- **`hf-fm discover --tag <TAG>`** — filters the discovery results to model families whose representative top-by-downloads model carries the given HuggingFace tag (e.g. `bitsandbytes`, `gguf`, `conversational`). Mirrors the existing `hf-fm search --tag` flag and composes with `--limit`. Closes [Gap 7 of the anamnesis Phase 5 dogfooding report](docs/dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-phase5.md): the dogfooder's "find me a cross-architecture BnB-quantized model not in my cache" question was previously impossible to express in one command because `discover` returned only top-by-downloads families with no tag axis (so `bert`, `clip`, `vit`, `whisper` filled the top of the list even when looking for LLM quantization variants). Implementation in [src/discover.rs](src/discover.rs): `discover_new_families` gains an `Option<&str>` tag parameter, the inline `format!()` URL build is refactored to `reqwest::Client::get(HF_API_BASE).query(&query_params)` for symmetry with `search_models`, and a client-side `tags.iter().any(eq_ignore_ascii_case)` check verifies the tag is present on each returned model (defensive — the HF API may ignore the `filter` parameter when combined with other params). `discover` also gains a worked-examples `after_help` block (it had none before — only `search` did). Output header switches between `"New families with tag {t:?} not in local cache (top models by downloads):"` and the unfiltered wording based on whether `--tag` is set.

### Changed

- **`inspect::SafetensorsHeaderInfo` is now `#[non_exhaustive]` with a `quant_info` field + a public `new()` constructor** — Phase C side-effect. The new `quant_info: Option<QuantInfo>` field is technically a breaking change for external code that constructs `SafetensorsHeaderInfo` via struct-literal syntax. Marking the struct `#[non_exhaustive]` signals to downstream consumers (`candle-mi`, `anamnesis`) that the type may grow over time and forces them through a constructor path (or pattern-match with `..`). The codebase already uses this convention on `FileStatus` and `GateStatus`; `SafetensorsHeaderInfo` has been growing through v0.10.x (the field shape went from 4 to 5 in this commit alone) and will likely grow further in v0.11.x (when the format-agnostic rename lands). A new `pub fn new(tensors, metadata, header_size, file_size, quant_info) -> Self` constructor is the canonical way to build instances from outside the lib crate — the `hf-fm` binary crate's filter-render path is updated to use it. Existing field reads via `.tensors` / `.metadata` / `.header_size` / `.file_size` are unaffected — `#[non_exhaustive]` only restricts construction and exhaustive pattern matching.
- **`FetchError::UnsupportedInspectFormat` Display message now names all four supported formats** — Phase B commit 7 of the [v0.10.3 plan](docs/roadmaps/cache-management-roadmap.md). Wording lifts from `"hf-fm inspect supports .safetensors or .gguf (got .{extension} for {filename})"` to `"hf-fm inspect supports .safetensors, .gguf, .npz, or .pth (got .{extension} for {filename})"`. The cached-only constraint on `.gguf` / `.npz` / `.pth` lives in a separate dispatch-time error (`"remote {FORMAT} inspect not yet supported (planned for v0.11): pass --cached after downloading..."`), so the unsupported-extension message stays focused on the extension dimension. New unit test `unsupported_format_error_lists_all_four_formats` in `src/error.rs`'s `tests` module asserts every format appears in the Display output plus the unrecognised extension and filename are still surfaced.
- **`anamnesis` runtime dependency bumped `0.4.5` → `0.5.0`** — kicks off v0.10.3 Phase B. The two API entry points used by hf-fm so far are unchanged across the bump (`anamnesis::parse_gguf(path)` and `anamnesis::parse_safetensors_header_from_reader<R: Read>`), so the previous commit `26ef266` continues to compile cleanly. The bump also enables the `npz` feature in preparation for the next commit (`.npz` cached inspect). New 0.5.0 surface area used downstream this slice: `anamnesis::inspect_npz` (commit B; NPZ metadata) and `ParsedPth::tensor_info() -> Vec<PthTensorInfo>` (commit C; PTH metadata-only enumeration, *new* in 0.5.0 — the previously-only `.tensors()` materialised data via `Cow`, the new method gives a clean per-tensor `(name, shape, dtype, byte_len)` view with no I/O beyond the initial parse). Five new transitive deps land via the `npz` feature: `arbitrary`, `crossbeam-utils`, `derive_arbitrary`, `zip 2.4`, `zopfli`.
- **`hf-fm inspect --cached` on `.safetensors` files now uses `anamnesis::parse_safetensors_header_from_reader`** — Phase B commit 4 of the [v0.10.3 plan](docs/roadmaps/cache-management-roadmap.md). The cache-hit safetensors path replaces hf-fm's in-tree `serde_json` header parser with anamnesis's reader-based variant: hf-fm hands the open `std::fs::File` to anamnesis, which reads the 8-byte u64 length prefix + the JSON header bytes itself (bypassing `safetensors::SafeTensors::read_metadata`'s data-section requirement, capping the declared header length at 100 MiB internally). Same in/out behaviour — same tensors, same `__metadata__`, same `header_size`/`file_size` fields, and an explicit `sort_by_key(|t| t.data_offsets.0)` after the call preserves hf-fm's v0.10.2 file-order sort (anamnesis returns tensors sorted alphabetically by name; the inspect table has always been file-ordered so users can spot first/last tensors per shard at a glance). The remote path (`inspect_safetensors` → `fetch_header_bytes` → `parse_header_json`) stays bespoke until v0.11.1. Net diff in [src/inspect.rs:278-340](src/inspect.rs#L278-L340): the manual 8-byte-prefix + bounds-check + buffer-allocate logic disappears (anamnesis handles all three); `parse_header_json` stays as the remote path's parser. No public API change.
- **`hf-fm inspect <repo> file.gguf --cached` summary now uses GGUF-flavoured wording** — three cosmetic fixes against the safetensors-flavoured renderer that v0.10.2 commit 4b documented as "known cosmetic issues": (a) the misleading `Header: 0 B (JSON), <total> total` line is replaced for GGUF with `Size: <total>` — semantically accurate (GGUF has no length-prefixed JSON header, so the v0.10.2 wording printed a meaningless `0 B (JSON)` for every GGUF invocation), and `Size:` rather than `File:` avoids a label collision with the preceding `File: <filename>` line; (b) the one-line comma-separated `Metadata:` rendering switches to a tabular block (one `key=value` per indented line, keys sorted alphabetically so prefix groups — `general.*`, `<arch>.*`, `tokenizer.*`, `gguf.*` — cluster naturally) when the metadata has more than 6 keys; (c) multi-line values like `tokenizer.chat_template`'s Jinja templates get their own indented continuation lines under a `key=` header instead of wrapping awkwardly inline. Safetensors output is unchanged below the 6-key threshold and the `Header:` line keeps its `(JSON)` suffix. The new private renderers `format_header_line` and `format_metadata_lines` carry 9 new unit tests; the existing `inspect_cached_metadata_present` integration test is loosened to accept both inline and tabular renders. Closes the v0.10.2 deferred-GGUF-rendering item (Phase A commit 1 of the [v0.10.3 plan](docs/roadmaps/cache-management-roadmap.md)).
- **`hf-fm info` flags a HuggingFace default-template README** — adds a one-line `Note:` warning above the README dump when the body looks like an unmodified HF template. Heuristic: literal `# Model Card for Model ID` line in the first 20 body lines, or more than 30% of those lines being HTML comments (`<!--` after whitespace trim). Pure integer arithmetic, no float casts. Closes [Gap 4](docs/dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-phase5.md) — the default 40-line dump on templated cards no longer reads as "this model has no documentation" vs "this user kept the boilerplate". Four new unit tests in `tests::looks_like_default_template_*` cover the positive case (verbatim HF default), the negative case (a content-rich README excerpt), the blank-input edge case, and the high-comment-density branch.
- **`hf-fm inspect --help` now cross-links `hf-fm diff`** — addresses the "diff was an afterthought" observation from the dogfooding report's "Things I almost missed" section. The mutual cross-link in the other direction is already in place via `diff`'s help. The new line appears at the very end of `inspect`'s `after_help`: `See also: hf-fm diff <A> <B>    # compare two repos' tensor layouts`.
- **`hf-fm search <repo> --exact` now prints `See also: hf-fm info <repo>`** — addresses the "search --exact and info both surface the same Tags: row" observation from the same section. Users who reach `search --exact` and want the longer-form view (license, full README) now find it explicitly. Runtime println (not `after_help`) — it has access to the resolved `model_id` and therefore points at the concrete repo, not just the subcommand.
- **`hf-fm inspect` count line is now a labelled two-line form** — closes [Gap 6 of the anamnesis Phase 5 dogfooding report](docs/dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-phase5.md). The previous `6/112/898 tensors shown, 147.5K/45.4M/382.5M params (filter: "gate_proj", limit: 6)` triple-number form forced the reader to recover the `shown / matching-filter / total` mapping from the trailing qualifier. The three multi-number branches at [src/bin/main.rs:4986-5020](src/bin/main.rs#L4986-L5020) now produce explicit labels: `Showing 6 of 112 tensors matching filter "gate_proj" (898 tensors total, limit: 6).` on one line, followed by `Param counts: 147.5K shown, 45.4M matching filter, 382.5M total.` on the next. Same information; zero new code paths; the `(false, false)` no-filter no-truncation branch (`5 tensors, 147.5K params`) is unchanged since it has nothing to clarify. `--json` mode is unaffected (the count line is human-readable-only and never appears in JSON output). README, the [inspect-before-downloading tutorial](docs/tutorials/inspect-before-downloading.md), and the `inspect_cached_filter` integration test are updated to match. The archived candle issue snapshot at [docs/issues/candle-3448-p1.md](docs/issues/candle-3448-p1.md) is deliberately left with the old wording — it is a historical record of what was posted upstream and should not be retroactively rewritten.
- **`hf-fm search --help` and `hf-fm discover --help` now include worked examples** — closes [Gap 2 of the anamnesis Phase 5 dogfooding report](docs/dogfooding-feedbacks/hf-fm-dogfooding-anamnesis-phase5.md). The `--tag` flag has existed on `search` since the introduction of the discovery API but the help text only described what it does, not that it *composes* with the positional query. The dogfooder guessed correctly without testing, but the gap is real: `search "fp4" --tag bitsandbytes` is the textbook first filter to reach for and was invisible. The new `Examples:` block on `Search`'s `after_help` ([src/bin/main.rs](src/bin/main.rs)) demonstrates the composition explicitly. A parallel `Examples:` block lands on `Discover`'s `after_help` (showing `--tag` composing with `--limit`). [docs/cli-reference.md](docs/cli-reference.md) gains a paired tag-composition example in the search examples block (next to the existing `--tag gguf` example) and a `discover --tag bitsandbytes` example in the discover block.
- **`docs/cli-reference.md` updated for v0.10.2's GGUF inspect dispatch** — three corrective edits caught after the release. (a) Subcommands table's `inspect` row now reads "Inspect `.safetensors` file headers (remote or cached) or `.gguf` files (cached only, since v0.10.2)" instead of safetensors-only. (b) `## Inspect examples` section gains a one-sentence preamble flagging multi-format coverage. (c) A `hf-fm inspect <repo> <file>.gguf --cached` example added to the Inspect-examples block (using `bartowski/Mistral-7B-Instruct-v0.3-GGUF` as the worked example — same repo the v0.10.2 smoke test used). The corresponding README and FAQ entries were already correct as of [`a7e635e`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/commit/a7e635e); the cli-reference omissions slipped through the doc-rollout commit and only surfaced in the post-v0.10.2 audit.

## [0.10.2] — Ecosystem-adoption release

### Added

- **`hf-fm inspect <repo> file.gguf --cached`** — new dispatch path for inspecting GGUF tensor files from the local HuggingFace cache, delegating to [`anamnesis::parse_gguf`](https://docs.rs/anamnesis/) for the on-disk metadata parse. Tensor names, GGUF-native shape order, dtype names (e.g. `Q2_K`, `IQ1_S`, `IQ2_XXS`, `Q4_K`, `F32`), and per-tensor byte counts surface through the existing render path. GGUF metadata is surfaced through the `Metadata:` block: scalar values (strings, booleans, integers, floats) pass through verbatim, with synthetic keys `gguf.version` and `gguf.alignment` appended so the format-level info is visible alongside `general.architecture`, `general.name`, `llama.context_length`, etc.; large array values (e.g. `tokenizer.ggml.tokens` with 50K+ entries) are intentionally skipped to keep the line legible. Remote GGUF inspect (no `--cached`) returns a clear error pointing at v0.11 with a recovery hint (`Pass --cached after downloading the file with hf-fm download`). New library API: [`hf_fetch_model::inspect::inspect_gguf_cached`](src/inspect.rs). The previous `FetchError::UnsupportedInspectFormat` Display message updated from "supports .safetensors only" to "supports .safetensors or .gguf". The unused `has_safetensors_extension` helper in `src/bin/main.rs` is removed; the dispatch now classifies the extension inline (`.safetensors` / `.gguf` / unsupported). **Known cosmetic issues**, all v0.10.3 cleanup territory (none affect correctness): (a) the `Header:` line still reads `0 B (JSON), <total> total` for GGUF — the "(JSON)" suffix is safetensors-flavoured; (b) the one-line comma-separated `Metadata:` rendering is unwieldy when GGUF surfaces 30+ keys; (c) `tokenizer.chat_template` values are multi-line Jinja templates that don't render cleanly inline. `--tree` and `--dtypes` for GGUF are out of scope for this commit and arrive in commit 4c of v0.10.2.
- **`hf-fm diff <REPO_A> <REPO_B> --dtypes`** — new flag renders side-by-side per-dtype histograms instead of the per-tensor body. Six columns (Dtype, A Tensors, A Size, B Tensors, B Size, Δ Size) with dynamic widths (each column floors at its header width and grows to fit the widest data cell, mirroring `inspect --dtypes`'s convention). Em-dashes for dtypes only present in one side. Rows sorted by `max(A bytes, B bytes)` descending so the largest contributors surface first. Footer shows totals per side plus signed Δ tensors and Δ size. Conflicts at parse time with `--summary` (incoherent intents). Composes with `--filter` (histograms aggregate over filtered tensors only). Composes with `--json`: `DiffResult` gains a `dtype_histograms: { a, b }` field alongside the existing per-tensor diff (additive — JSON consumers that don't pass `--dtypes` see no change). Design target of 75 chars on a default terminal is documented in the new `DIFF_DTYPES_DESIGN_WIDTH` constant and guarded by `diff_dtypes_canonical_case_fits_design_width` so future column-format changes that blow past the budget on a 3-dtype scaled-sibling shape (BF16 / U8 / F32, GiB-range sizes — the canonical [candle #3530](docs/issues/candle-3530-p1.md) case) are caught at test time. **Direct enabler for the candle #3530 p2 reply** — once the OP shares the crashing 80B repo and the working 35B sibling, this flag lands the side-by-side dtype evidence in a single screenshot.
- **`byte_count` field on `DiffTensorSide` (JSON-only)** — every per-tensor entry in `diff --json`'s `only_a` / `only_b` / `differ` arrays now carries a `byte_count` field alongside `dtype` and `shape`. Populated from `TensorInfo::byte_len()`. Enables downstream `jq` recipes to sum bytes per name-pattern bucket — the JSON-first hook for the layer-index collapse analysis planned in commit 3 of v0.10.2 (FAQ entry). Additive to the schema; existing consumers see new fields, nothing breaks.
- **FAQ entry: *"How do I compare two HuggingFace models structurally?"*** — new entry under [Discovery](docs/FAQ.md#discovery--finding-what-to-inspect-or-download) walks through `diff` → `diff --dtypes` → `diff --json | jq`, with a worked example on the public scaled-sibling pair `openai/gpt-oss-20b` vs `openai/gpt-oss-120b` (the validation pair from v0.10.2 development) and a `jq` recipe that abstracts numeric segments in tensor names (`gsub("[0-9]+"; "{N}")`) and groups by the resulting pattern, summing the new `byte_count` field per group. The JSON-first approach lets users iterate on the collapse heuristic against their own pair before any of it becomes a built-in flag (a `--collapse` flag is deferred to v0.11, gated on real-world cases per the [cache-management roadmap](docs/roadmaps/cache-management-roadmap.md)). README's [Inspect & compare](README.md#inspect--compare) section gains a matching `diff --dtypes` example and a cross-link to the FAQ entry; [docs/cli-reference.md](docs/cli-reference.md) gets the new flag in the Diff flags table and a new example in the Diff examples block.

### Changed

- **New runtime dependency: `anamnesis = "0.4.5"` with the `gguf` feature enabled** — first adoption of [anamnesis](https://crates.io/crates/anamnesis), the framework-agnostic tensor-format-parsing crate. This is the foundation for the GGUF inspect cached dispatch path landing in subsequent v0.10.2 commits — `inspect <repo> file.gguf --cached` (delegates to `anamnesis::parse_gguf(path).inspect()`) plus `--tree` and `--dtypes` rendering for GGUF tensors. No user-visible behavior change from this commit alone; the dep is wired into `Cargo.toml` and `Cargo.lock` only. Adds five transitive deps to the build graph: `crunchy`, `float8`, `half`, `memmap2`, `safetensors` (the latter is anamnesis's parser source; hf-fm's in-tree safetensors header parser stays in place for now and is scheduled for retirement in v0.10.3 once the dispatch coverage is uniform). The roadmap line previously named `anamnesis = "0.4.3"` is bumped to `0.4.5` in the same commit — two patch releases happened upstream between the plan being written and the dep landing, both backward-compatible.
- **`hypomnesis` bumped 0.2 → 0.2.1; adopted `name_or_unknown()` and the `test-helpers` dev-feature builder** — closes the [hypomnesis-adoption.md](docs/dogfooding-feedbacks/hypomnesis-adoption.md) dogfooding loop. The inline `dev.name.as_deref().unwrap_or("unknown GPU")` at [src/gpu_check.rs:200](src/gpu_check.rs#L200) collapses to a single `dev.name_or_unknown()` call (exact same string surfaced, no behavior change for users). `hypomnesis = { version = "0.2.1", features = ["test-helpers"] }` is added under `[dev-dependencies]` so `GpuDeviceInfo::builder()` is available to tests without leaking into the runtime binary; the deferred-tests comment block at [src/gpu_check.rs:475-482](src/gpu_check.rs#L475-L482) is replaced by two real unit tests (`gpu_check_json_fit_path`, `gpu_check_json_miss_path`) exercising the `fits: true / headroom_bytes` and `fits: false / short_bytes` branches of `gpu_check_json` against synthetic `GpuDeviceInfo` fixtures. Pulled forward from the v0.10.4 line of the [cache-management roadmap](docs/roadmaps/cache-management-roadmap.md) into v0.10.2 so the dogfooding loop closes in the same patch that opens the anamnesis adoption loop.
- **README and FAQ install pages now document the `--force` requirement when upgrading** — without it, `cargo install hf-fetch-model --features cli` short-circuits whenever any prior version of the binary is in `~/.cargo/bin/` (cargo exits `0` with a low-priority "already installed" notice on stderr, leaving the binary on `PATH` unchanged). The README's [Install](README.md#install) section gains an [Upgrading from a previous version](README.md#upgrading-from-a-previous-version) subsection covering `cargo install … --force` plus a `hf-fm --version` verification step; the FAQ's [Installation and authentication](docs/FAQ.md#installation-and-authentication) section gains a matching Q — [*How do I upgrade hf-fm? Why does `cargo install` silently keep the old version?*](docs/FAQ.md#how-do-i-upgrade-hf-fm-why-does-cargo-install-silently-keep-the-old-version). Companion note at [`docs/dogfooding-feedbacks/cargo-install-silent-skip.md`](docs/dogfooding-feedbacks/cargo-install-silent-skip.md) captures the failure mode in full (reproduction, mis-diagnosis cost, and proposed `hf-fm --check-update` flag + `cargo-binstall` support as future patch-release candidates).

## [0.10.1] — inspect --check-gpu (hypomnesis adoption)

### Added

- **`hf-fm inspect <repo> [FILE] --check-gpu [N]`** — new flag adds a one-line GPU-fit verdict to the `inspect` output: model weight size compared against free VRAM on device `N` (default 0). Works on both the per-file path (`inspect <repo> file.safetensors --check-gpu`) and the whole-repo path (`inspect <repo> --check-gpu`, forces shard aggregation so the verdict reflects the total weight bytes across every shard). The verdict block lists the device name, total / free / used VRAM, and a ✓ / ✗ result with the headroom or shortfall — followed by a one-paragraph reminder that the figure is weights-only and large-context inference typically needs ~1.3–1.5× more for KV cache + activations. `--filter` and `--limit` continue to scope only the printed tensor table; the verdict always uses the unfiltered model totals. Composes with `--json`: a `gpu_check` object is added to the existing schema for the per-file path, the `--tree --json` schema, and the `--dtypes --json` schema; the repo-level plain `--json` schema switches from a `Vec<(filename, header)>` array to `{"files": [...], "gpu_check": {...}}` when `--check-gpu` is passed (the array schema is preserved when `--check-gpu` is absent). On systems with no NVIDIA GPU detected, an out-of-range device index, or where neither NVML nor DXGI is usable, the verdict line reports the failure verbatim and the command still exits 0 — `--check-gpu` is informational, never a gate. Backed by a new `hypomnesis = "0.2"` dependency (the framework-agnostic VRAM-measurement crate); hf-fm v0.10.1 is hypomnesis's *first external consumer*, validating the public `device_info` surface ahead of the candle-mi migration. Closes the v0.10.1 line of the [cache-management roadmap](docs/roadmaps/cache-management-roadmap.md).

- **`docs/dogfooding-feedbacks/hypomnesis-adoption.md`** — companion feedback note capturing concrete observations from the v0.10.1 adoption: testability gap of the `#[non_exhaustive] GpuDeviceInfo` (external crates cannot construct a test fixture, blocking unit tests of the fit / miss render paths), the missing `format_total` / `format_used` parity with the `report` feature's `format_free`, the suggestion of a `GpuDeviceInfo::name_or_unknown()` convenience, and notes on which error variants actually surface for `device_info` callers. Establishes the pattern: every external-crate adoption gets its own feedback doc so the upstream maintainer learns from real downstream wear-and-tear.

- **v0.10.4 line on the [cache-management roadmap](docs/roadmaps/cache-management-roadmap.md)** — captures the two follow-ups already identified for `--check-gpu`: `--check-gpu all` (multi-GPU verdict, iterates over `hypomnesis::device_count`) and `--check-gpu --context N` (KV-cache budgeting from the model's architectural config — replaces the v0.10.1 weights-only disclaimer with a real fit verdict against weights + KV + activations).

### Changed

- **`format_size` extracted to a dedicated [`src/format.rs`](src/format.rs) module** — was a private helper in `src/bin/main.rs` since v0.9.4; v0.10.1 promotes it to a binary-internal module via `#[path = "../format.rs"] mod format;` because the new `src/gpu_check.rs` verdict renderer needs the same formatter. No public API change (the module lives outside `src/lib.rs`'s module tree); call sites in `main.rs` are unchanged thanks to a top-level `use format::format_size;`. Five new unit tests cover the four bucket transitions (B / KiB / MiB / GiB / TiB).

## [0.10.0] — Cache maturity & first docs

### Fixed

- **`hf-fm inspect <repo> --dtypes` / `--tree` / `--limit` now work on sharded repos** — previously, when the user asked for tensor-level aggregation on a multi-shard repo (one with `model.safetensors.index.json`), the shard-index fast path silently swallowed the flag and printed only the per-shard tensor counts (e.g. `4 shards, 291 tensors`) — same output as the bare `inspect <repo>`. The `dtypes`, `limit`, and `tree` flags weren't even plumbed through to `run_inspect_repo`'s signature, so they had no chance of taking effect. Now: when any of the three flags is set, the fast path is bypassed; every shard's header is read (the existing `inspect_repo_safetensors`/`_cached` path, ~tens of KiB per shard via HTTP Range), tensors are flattened across shards, then the same renderers used by single-file `inspect` (`print_dtype_summary`, `print_tree_summary`, plus their `--json` variants) take over. Tree mode shows one consolidated tree with `[0..N]` collapsing across the whole model — confirms architecture, layer count, and tied-vs-untied `lm_head` at a glance. `--limit` on multi-shard adds a `Shard` column so the user can see which file each tensor came from. `--filter` continues to work as before, including its existing fast-path-internal filtering when no aggregation flag is set. Discovered while inspecting `zed-industries/zeta-2` (4 shards, 291 tensors, 8.25B BF16 params).

- **`hf-fm <repo>` no longer reports `Cached at:` when filtered files are missing on disk** — `download_all_files_map` previously called `try_resolve_repo_from_cache` *before* the network listing, which scanned the snapshot directory and applied the user's include/exclude filter to whatever happened to be on disk. A snapshot containing only `config.json` + `tokenizer.json` (both matching `--preset safetensors`'s `*.json` clause) was therefore reported as fully cached even with `model.safetensors` absent. The fast-path now runs *after* the remote file listing and verifies every filtered remote file resolves to a real path under the snapshot dir; any single missing file declines the fast-path, falling back to the regular dispatch pipeline. Cost: one cheap HTTP listing per `hf-fm <repo>` invocation when the cache happens to be complete (vs zero before). Discovered while dogfooding v0.9.8 against the gemma-4-E2B-it download.

### Added

- **First tutorial: ["Inspect before you download"](docs/tutorials/inspect-before-downloading.md)** — opens a new `docs/tutorials/` directory and lands the v0.10.0 docs effort with a 6-minute walkthrough on `inspect --list` / `--dtypes` / `--tree` / `--filter` / `--limit`, using `zed-industries/zeta-2` as the running example. The tutorial pins every command to a specific commit SHA (`1529be60…`) so embedded outputs stay reproducible across re-reads, and closes with the practical pivot from "15.37 GiB BF16 won't fit on a 5060 Ti" to "bartowski's Q4_K_M GGUF (4.87 GiB) fits with ~9 GiB headroom" — using `search --tag gguf` and `list-files` to find the community quant. A closing line tees up `inspect --check-gpu` as the v0.10.1 capability that will turn the manual fit math into a one-line verdict. Cross-linked from the README documentation table and from the FAQ's "How do I see a model's tensor names without downloading it?" answer. Establishes the pattern for tutorials #2 (broader workflow) and the case-studies series queued for the rest of v0.10.0.
- **Streaming progress for `cache verify`** — long verifications (multi-GiB safetensors) used to print everything in a single batch at the end; the user had no signal that hf-fm was alive, just a multi-minute pause. Now: an `indicatif` spinner with the classic ASCII rotating bar (`| / - \`) ticks at 100 ms intervals while each file is hashed (`[3/52] Verifying W_dec_0.safetensors (10.97 GiB)`), and result lines (`✓ <name> SHA256 OK`, `— <name> no LFS hash`, `! <name> MISSING`, `✗ <name> SHA256 MISMATCH`) are streamed via `bar.suspend(|| println!(...))` as each file completes — so the user gets progressive output and a steady liveness signal regardless of file size or count. Files are now processed in alphabetical order so the streamed output order matches the returned `Vec<FileVerification>` and stays stable across runs. New public API: `hf_fetch_model::cache::verify_cache_with_progress` plus a `VerifyEvent` enum (`Started` / `FileStart` / `FileComplete`) — the existing `verify_cache` is now a thin no-op-callback wrapper. Library consumers building GUIs / TUIs can drive their own progress display; the CLI uses it to power the spinner.

- **`hf-fm cache verify <REPO_ID|N>`** — new subcommand to re-check the on-disk integrity of an already-downloaded repo. Fetches the expected SHA256 digests from the HuggingFace API and recomputes each cached file's digest locally, reporting one of four states per file: `SHA256 OK` (digest matches), `SHA256 MISMATCH` (digest differs — corrupted file, expected and actual digests both printed for forensics), `no LFS hash` (small git-stored files such as `config.json` carry no SHA256 in the API response, so verification is skipped), or `MISSING` (the file is listed remotely but not present in the snapshot directory). Exit-code semantics: any mismatch returns non-zero so the command composes cleanly into CI / cron-style integrity checks; `skipped` and `missing` alone are non-failures since a partial cache is a legitimate state. Accepts both repo IDs (`google/gemma-2-2b-it`) and `du`-style numeric indices (`hf-fm cache verify 2`), and a `--revision` flag to pin verification to a specific branch/tag — the same revision plumbing as `inspect`/`status`. New public library API: `hf_fetch_model::cache::verify_cache` plus `FileVerification` and `VerifyStatus` types, mirroring the shape of the existing `repo_status` API. Closes the third and final cache-management feature in v0.10.0 (alongside `cache gc` and `du --tree`); the v0.10.0 vision — see, act, verify — is now complete.
- **FAQ entry: "Why didn't my pipeline catch a download failure?"** — `hf-fm download-file ... 2>&1 | tail -20` masks hf-fm's exit code with `tail`'s, hiding failures behind a successful pipeline result. The new FAQ entry under *Errors and unexpected output* explains the mechanic and gives copy-paste recipes for recovering the real exit code via `${PIPESTATUS[0]}` (bash/zsh) and `$LASTEXITCODE` after the producer (PowerShell). Not specific to hf-fm — but worth naming because long downloads invite the `| tail` reflex.
- **`hf-fm du --tree`** — new hierarchical view of the local cache: each cached repo renders as a branch (size + file count, optional `--age` column, partial-download marker) and its files render as leaves (sorted by size descending). Reuses the box-drawing connectors (`├──`, `└──`, `│   `) and dynamic-column alignment established by `inspect --tree` in v0.9.6. File-leaf name and size columns are computed *globally* across every file in every repo so leaf size columns line up vertically across the whole tree, with the name column capped at 60 characters — outliers like the deeply-nested `gemma_2b_blocks.0.…/sae_weights.safetensors` SAE paths overflow locally without dragging short-name repos to that width. Composes with `--age` to add a last-modified column on each repo branch; conflicts (clap parse-time) with the positional repo argument because the per-repo view is already covered by `du <REPO_ID>`. One command-and-flag combo to learn for both flat and tree-shaped cache visibility — no separate `cache list` subcommand. First v0.10.0 cache-management feature to land.
- **`hf-fm cache gc`** — new garbage-collect subcommand for cached models, by age (`--older-than DAYS`) and/or size budget (`--max-size SIZE`, binary units only — `KiB`/`MiB`/`GiB`/`TiB`). When both flags are given, age eviction runs first; if the cache is still over budget, oldest non-protected repos are evicted next, oldest first with `repo_id` ascending as a deterministic tiebreaker. `--except REPO_ID` (repeatable) protects specific repos from eviction. `--dry-run` previews without deleting; `--list-kept` shows every kept repo for transparency on small caches (default: hidden so the preview stays terse on 50+ repo caches). Repos with active partial downloads (mtime within the last hour) are skipped to avoid racing with `hf-fm download` — run `cache clean-partial` first to clear stale partials. Decimal-prefixed size suffixes (`KB`, `MB`, `GB`, `TB`) are rejected with a pointer to the binary spelling, since `hf-fm` displays binary throughout and silent reinterpretation would mislead. Per-repo deletion failures are collected so a single permission error doesn't abort the run; the command exits non-zero if any deletion failed. Deletion logic now lives in a shared `delete_repo_dir` helper that also refuses to follow symlinks (a hardening that benefits `cache delete` too — previously a symlinked `models--…` dir could redirect `remove_dir_all` to its target on Unix). Closes the action gap in v0.10.0's cache-management story: `du` for seeing, `cache` for acting.

## [0.9.8] — Download durability

### Added

- **`--timeout-per-file-secs <N>` and `--timeout-total-secs <N>` CLI flags** — plumb the existing `FetchConfigBuilder::timeout_per_file` / `timeout_total` builder methods through to the CLI. Default behaviour is unchanged when the flags are omitted (300 s per file, no total limit), so users on fast connections see no difference. Slow-connection users on multi-GiB files can now extend the budget — e.g. `--timeout-per-file-secs 1800` for a file in the 5–15 GiB range. Wired into the default download command, `download-file`, and the `download-file` glob path; a shared `apply_timeout_overrides` helper keeps the per-call-site plumbing DRY.
- **Resume after interrupted chunked downloads** — new `chunked_state` module records per-chunk completion offsets in a small `{etag}.chunked.part.state` JSON sidecar next to the existing `.chunked.part` partial. `prepare_or_resume_temp_file` reuses an existing pair when its `(schema_version, etag, total_size, connections)` quadruple matches the current download — bytes already downloaded are kept and each chunk sends `Range: bytes=<start+completed>-<end>` to skip them. On any invariant mismatch (upstream etag changed, different `--connections-per-file`), both files are removed and a fresh state is written. The sidecar is updated atomically (write-tmp + rename) every 16 MiB of per-chunk progress and removed on successful finalize. Verified end-to-end on the real Gemma 4 multimodal repo (9.54 GiB) in the slow-connection regime where the v0.9.7 binary was unable to complete.
- **`PartialFile::sidecar_paths()`** — new public method on `cache::PartialFile` returning the `.chunked.part.state` and `.chunked.part.state.tmp` siblings of a partial, so `cache clean-partial` can sweep the whole bundle and not leave kilobyte-sized orphans behind.

### Changed

- **`.chunked.part` files now persist across transient interruptions** (timeout-induced future drop, Ctrl-C, panic, retryable chunk error). Previously every interruption wiped the partial via the v0.9.5 `TempFileGuard` Drop, forcing a full restart on the next invocation; combined with the 300 s/file ceiling that left slow-connection users on large files in an unrecoverable loop. The guard now defaults to **keep on drop** and exposes a `mark_corrupt()` opt-in for the rare case where post-guard bytes are known to be unusable. The v0.9.5 audit-fix intent — clean removal of orphan partials — is preserved through `cache clean-partial`, which handles the whole partial-download bundle including the new sidecars.
- **`download_chunked` doc-comment refreshed** to describe the resume contract and clarify which corruption cases are handled where (etag/total-size/schema-version mismatch in `prepare_or_resume_temp_file`; future post-guard checks via `TempFileGuard::mark_corrupt`).

## [0.9.7] — Inspect discoverability & newbie-friendly UX

### Added

- **`--preset npz`** — new filter preset for NumPy-based weight repositories such as Google's GemmaScope transcoders (hundreds of `.npz` files + `config.yaml`). Matches `*.npz`, `*.npy`, `config.yaml`, `*.json`, `*.txt`. Available on the default download command, `--dry-run`, and `list-files`. Library users can call `Filter::npz()` directly.
- **`inspect --list`** — new discovery flag that prints a numbered `.safetensors` file table (filename + size) for the target repo and exits without reading any headers. Output starts with `Repo:` and `Rev: <commit-sha>` so the user sees which snapshot they are looking at. Each row is a 1-based index that can be used as the `filename` argument on a follow-up run (e.g. `hf-fm inspect <repo> 3`). Files are sorted alphabetically, so shard orderings (`model-00001-of-00016.safetensors`, …) are natural.
- **`inspect` accepts a numeric index as `filename`** — `hf-fm inspect <repo> 3` resolves index 3 against the alphabetically-sorted safetensors list, prints `Resolving index 3 → <name> (repo rev: <short-sha>)` to stderr, and then runs the normal inspect flow on the resolved name. Literal filenames continue to work exactly as before. Out-of-range indices produce a clear error pointing to `--list`.
- **`inspect --list` composes with `--cached` and `--revision`** — `--cached` lists safetensors in the local snapshot (immune to remote changes); `--revision <sha>` locks both `--list` and the follow-up `inspect <n>` run to the same commit for end-to-end reproducibility. When no `--revision` is given, the tip line in the `--list` footer shows the full commit SHA users can pass to lock the view — the full SHA is the only form the HF API contract formally guarantees, so the tip matches the `Rev:` header rather than recommending a 12-char prefix.
- **New public API in `hf_fetch_model::repo`: `list_repo_files_with_commit`** — returns `(Vec<RepoFile>, Option<String>)` where the second element is the resolved commit SHA. Callers who only need the files should keep using `list_repo_files_with_metadata` (now a thin wrapper).
- **New public API in `hf_fetch_model::inspect`: `list_cached_safetensors`** — cheap name-and-size enumeration of `.safetensors` files in a cached snapshot, paired with the snapshot's commit SHA. Does not parse headers.
- **`docs/FAQ.md`** — first entry in the v0.10.0 docs effort ahead of schedule. Fifteen entries across five sections (About / Installation & auth / Discovery / Cache / Errors), conversational tone, clickable table of contents, style conventions embedded as HTML comments so future growth stays consistent. Linked from the `README.md` documentation index.

### Fixed

- **`inspect` on unsupported file types now emits a clear error** — previously, passing a non-safetensors file (e.g. an `.npz`) produced `safetensors header error … failed to parse header JSON: expected value at line 1 column 1`, which misled users into thinking the download was corrupt. The new error names the mismatch explicitly: `hf-fm inspect supports .safetensors only (got .npz for <path>)`. Driven by a new `FetchError::UnsupportedInspectFormat` variant.
- **Redundant HTTP client rebuild in the single-file download path** — `download_file_by_name` was silently shadowing the `reqwest::Client` built at the top of the function with a second, structurally identical one before the dispatch call. The TLS session and connection pool established during the metadata fetch were thrown away, forcing a fresh handshake. The second `build_client` is gone; the first client flows through to chunked downloads and the 416 fallback.
- **`--list` tip no longer recommends a short commit SHA** — the footer tip in `inspect --list` used to print `Pass --revision <12-char-prefix>`, while the `Rev:` header printed the full 40-char SHA. Short-SHA resolution is accepted by the HF Hub in practice but not formally part of the API contract. The tip now prints the full SHA, matching the header — one atomic string to copy-paste, unambiguous against any API endpoint.

### Changed

- **`--help` now sorts subcommands alphabetically** — `hf-fm --help` and `hf-fm cache --help` list commands in alphabetical order at runtime via `display_order`, so new commands land in the right place automatically regardless of enum declaration order.
- **`list-families` wraps repo lists onto multiple lines** — each repo now prints on its own line, indented under the family column. The single run-on line for large families (e.g., `llama`) is gone, and the separator rule is sized to the widest single repo name rather than the widest joined list. The output now begins with a `Cache: <absolute path>` header so it is immediately clear which cache directory is being listed.
- **`indicatif` bumped `0.17` → `0.18`** — no source changes required; every API we call (`MultiProgress`, `ProgressBar`, `ProgressStyle`) is unchanged across the bump. The 0.18 break was internal (`console` crate 0.15 → 0.16). Concrete build-tree win: `hf-hub` already pulled in indicatif 0.18, so we were compiling indicatif twice; now we compile it once.
- **`sha2` bumped `0.10` → `0.11`** — one three-line source change in [`src/checksum.rs`](src/checksum.rs) to replace `format!("{digest:x}")` with a manual lowercase-hex loop, because `sha2` 0.11 returns `hybrid_array::Array<u8, _>` from `finalize()`, which (unlike the old `generic_array::GenericArray`) does not implement `fmt::LowerHex`. Verified against the existing known-value test (SHA256 of `"hello\n"` matches the canonical `5891b5…6be03` digest). Follow-on benefit: `generic-array`, `block-buffer 0.10`, `crypto-common 0.1`, and `typenum 1.19` all drop out of the build tree, and the recurring `cargo install` notice `"Adding generic-array v0.14.7 (available: v0.14.9)"` is silenced (a transitive `crypto-common 0.1.7` had pinned `generic-array = "=0.14.7"` — nothing in that chain could budge until `sha2` moved to the `digest` 0.11 wave).
- **Public sync functions in `hf_fetch_model::inspect` now document blocking I/O** — `inspect_safetensors_local`, `inspect_safetensors_cached`, `inspect_repo_safetensors_cached`, and the new `list_cached_safetensors` each gain a `# Blocking I/O` doc section warning async library consumers to wrap calls in [`tokio::task::spawn_blocking`]. Particularly relevant on network-mounted caches (NFS/CIFS) where a `stat`-per-file walk across a large sharded repo can take seconds. A future minor release may add companion `_async` wrappers so the `spawn_blocking` dance becomes transparent.
- **Regression tests for `cache_layout` path builders** — two small unit tests inside `src/cache_layout.rs` cover `blob_path` (basic `{repo_dir}/blobs/{etag}` shape) and `temp_blob_path` (the non-obvious edge case: etags containing periods must survive the `.chunked.part` suffix intact, which is why the function uses string concatenation rather than `Path::with_extension`). Rounds out the existing `cache_layout_matches_hf_hub` integration test, which validated `repo_folder_name` / `snapshot_dir` / `ref_path` against real `hf-hub` output but left the blob-path functions untested.

## [0.9.6] — Inspect discoverability

### Added

- **`inspect --dtypes` flag** — shows a per-dtype summary (tensor count, parameter count, byte size) instead of listing individual tensors. Composes with `--filter` to show dtype breakdown for a subset of tensors.
- **`inspect --dtypes --json` composition** — emits the dtype summary as JSON (`{ dtypes: [...], total_tensors, total_params }`) instead of silently falling back to the full-header JSON. Useful for scripts that aggregate dtype usage across a cache.
- **`inspect --tree` flag** — hierarchical tensor-name view grouped by dotted namespace prefix. Single-child chains collapse into dotted paths (e.g., `model.embed_audio.embedding_projection.weight` shown on one line); contiguous numeric sibling groups with structurally-identical sub-trees collapse to `layers.[0..27]   (×28)` with the template shown once. Solves *structural* discovery for newbies inspecting large models — pairs naturally with `--dtypes` (aggregation discovery). Composes with `--filter` (apply before tree building) and `--json` (separate schema with tagged-enum nodes: `leaf` / `branch` / `ranged`). Conflicts with `--dtypes` and `--limit`.
- **`inspect --limit N` flag** — caps the tensor list to the first N entries (applied after `--filter`). Solves the "wall of JSON" problem when peeking at a large model's schema. The human-readable footer shows `shown/total` or `shown/matched/total` when truncation occurs; the `--json` output gains a top-level `truncated: { shown, total }` field so downstream consumers can detect incomplete output. Non-truncated JSON output is schema-identical to v0.9.5.

### Fixed

- **Dynamic table column widths** — all CLI table outputs (`inspect`, `diff`, `list-files`, `status`, `du`, `search`, `list-families`, `discover`, `--dry-run`) now compute column widths from the actual data instead of using hardcoded values. Fixes misaligned columns when tensor names, filenames, or repo IDs exceed the previous fixed width (e.g., multimodal models with long tensor prefixes like `model.vision_tower.encoder.layers.*.mlp.*`).

## [0.9.5] — Library hardening

### Added

- **Watch-based progress channel** — `FetchConfigBuilder::progress_channel()` returns a `tokio::sync::watch::Receiver<ProgressEvent>` for async consumers. Call `.changed().await` to receive the latest progress update. Composes with the existing `on_progress()` callback — both can be active simultaneously.

### Fixed

- **Chunked download timeout** — chunked (multi-connection) downloads now respect `timeout_per_file` (default 300 s), matching the single-file download path. Previously, a silent network partition during a chunked download could stall indefinitely, holding the concurrency semaphore and blocking the entire batch.
- **TCP connect timeout** — both HTTP clients (`build_client`, `build_no_redirect_client`) now set a 30-second TCP connect timeout, bounding the connection handshake phase for all download, probe, inspect, and info operations that use these clients.
- **Windows blob corruption** — on Windows without symlink privileges, the pointer finalization step now copies the blob instead of renaming it. `rename` destroyed the `blobs/<etag>` entry, breaking cross-revision deduplication and causing full re-downloads when the same model was accessed at different revisions. Diverges from `hf-hub`'s `symlink_or_rename()` which has the same defect upstream.
- **POSIX symlink TOCTOU race** — `symlink_or_copy` now tolerates `EEXIST` on the POSIX `symlink()` call. Two concurrent downloaders racing to create the same pointer symlink no longer produce a spurious `FetchError::Io`.

### Changed

- **`parse_header_json` zero-clone iteration** — the safetensors header parser now consumes the intermediate `HashMap` via `into_iter()` instead of borrowing it, eliminating per-tensor `value.clone()` and `key.clone()` allocations.
- **`inspect_repo_safetensors` cancellation on failure** — replaced `Vec<JoinHandle>` with `JoinSet` and `abort_all()` on first error, preventing detached tasks from continuing HTTP requests after the function has already returned an error.
- **`check_disk_space` no longer walks the entire cache** — removed the `cache_summary()` call that scanned every cached model directory on the Tokio thread before every download. The disk space display now shows download size, available space, and projected remaining space — matching the Python `huggingface_hub` approach. Eliminates a multi-second blocking stall on large caches.
- **`try_resolve_repo_from_cache` moved to `spawn_blocking`** — the per-repo cache file scan (`collect_cached_files_recursive`) now runs on a blocking thread pool instead of the Tokio worker thread, preventing stalls on repositories with many files.
- **CDN URL expiry detection** — chunked downloads now parse `X-Amz-Expires` from the CDN signed URL to estimate when it will expire. If the estimated download time exceeds the remaining URL validity, a warning is logged and a fresh URL is probed before starting the download. Prevents silent failures on very large files over slow connections.
- **Temp file cleanup on abort** — chunked downloads now use an RAII `TempFileGuard` that removes the pre-allocated `.chunked.part` file on drop, including when tasks are aborted via `JoinSet::abort_all()`. Previously, aborted tasks left orphaned temp files consuming up to tens of GiB of disk space.
- **Shared HTTP client for `list_repo_files_with_metadata`** — the function now accepts a `&reqwest::Client` parameter instead of creating a disposable client per call. This reuses TCP connections and TLS sessions, eliminating redundant handshakes. `build_client` is now re-exported as a public API for library consumers. **Breaking:** callers must pass a `&reqwest::Client` (use `build_client(token)` to create one).
- **Cache layout centralization** — all hf-hub cache path construction (`models--org--name`, `snapshots/`, `blobs/`, `refs/`) is now centralized in a new `cache_layout` module. `repo_folder_name()` delegates to `hf_hub::Repo::folder_name()`. Replaces ~15 scattered `format!("models--{}", ...)` call sites and ~25 inline `.join("snapshots")` chains across 7 files. One module to audit when hf-hub bumps.

## [0.9.4] — Search tags, cache path & du age

### Added

- **`--tag` search flag** — `hf-fm search llama --tag gguf` filters models by tag (maps to the HF API `filter` parameter and applies client-side validation). Useful for GGUF models which typically lack a `library_name` but carry the `gguf` tag. `SearchResult` now includes a `tags` field.
- **`cache path <REPO_ID|N>`** — prints the snapshot directory path for a cached model. Output is a bare path for shell substitution: `cd $(hf-fm cache path google/gemma-2-2b-it)`. Accepts numeric index from `du` output. Currently resolves the `main` ref only.
- **`du --age`** — adds a last-modified age column (e.g., `"2 days ago"`, `"3 months ago"`) to the `du` summary. Uses the most recent file modification time in the snapshot directory. Sort order remains by size.
- **Em-dash legend in `list-files`** — when the SHA256 column shows `—` for non-LFS files, a footnote now explains: `— = not an LFS file (no SHA256 tracked by the Hub)`.
- **`search --help` cross-references** — search help text now mentions `list-families` and `discover` as related commands via a "See also" line.

### Changed

- **`--exact` help text** — reworded from "Return only the exact model ID match" to "Match a full repository ID exactly and show its metadata card" for clarity.
- **Binary name in usage line** — `--help` now shows `Usage: hf-fm [OPTIONS]` on all platforms (previously showed `hf-fm.exe` on Windows).
- **`format_size` TiB tier** — values >= 1000 GiB now display as TiB (e.g., `"2.00 TiB"`) instead of a four-digit GiB value.
- **`cache delete` targeted scan** — the deletion preview now scans only the target repo's snapshot directory instead of the entire cache, eliminating a full O(R) filesystem walk per delete.
- **`du <REPO>` targeted partial check** — the partial-download hint now checks only the target repo's blobs directory instead of rescanning the entire cache.
- **`repo_status` hoisted partial check** — partial-blob detection is now performed once before the per-file loop instead of re-scanning the blobs directory for every missing file.
- **`search` pre-normalized model IDs** — model IDs are now normalized once before client-side filtering instead of re-allocating per result per filter term.
- **`inspect --json --filter` filter-before-clone** — tensor filtering is now applied before cloning header metadata, avoiding O(T) clone-then-discard on large models.
- **`diff` uses `BTreeSet`** — tensor name deduplication now uses `BTreeSet` (sorted on insert) instead of `HashSet` → `Vec` → `sort`, eliminating the intermediate allocation and hashing overhead.

### Fixed

- **`format_age` future timestamps** — clock skew or future file timestamps now display `—` instead of the misleading `"< 1 hour"`.
- **`publish.yml` missing `--all-features` tests** — the publish workflow now runs `cargo test --all-features` (matching `ci.yml`), ensuring CLI-gated code is tested before crates.io release.
- **v0.8.2 CHANGELOG inaccuracy** — corrected the candle-mi auto-update entry which falsely claimed `publish.yml` automated the version bump (the step was implemented then removed; the process is manual per `CLAUDE.md`).

## [0.9.3] — Cache management, gated model detection & du numbered indexing

### Added

- **Gated model pre-flight check** — downloads now fail fast with a clear message when a repository is gated and either no token is configured or the token is rejected (invalid token or license not accepted), instead of producing per-file 401 errors.
- **`du` prints cache path** — `hf-fm du` and `hf-fm du <REPO_ID>` now display the absolute cache directory path as a header line.
- **`du` numbered indexing** — `hf-fm du` now shows a `#` column with 1-based numbering. `hf-fm du 2` drills into the 2nd largest cached repo (same as `hf-fm du org/model`). Partial downloads are marked with `●`, and the drill-down view hints to run `hf-fm status` for details.
- **`cache` subcommand group** — new `hf-fm cache` parent command for destructive cache operations. Future commands (`path`, `verify`, `gc`) will be added here.
- **`cache clean-partial`** — removes `.chunked.part` temp files from interrupted downloads. Supports whole-cache or single-repo scope (by repo ID or `#` index), `--yes` to skip confirmation, and `--dry-run` to preview.
- **`cache delete`** — deletes a cached model by repo ID or `#` index. Shows a size preview and prompts for confirmation (`--yes` to skip).
- **`candle_inspect` example** — runnable example showing how to inspect a model's tensor layout (names, shapes, dtypes) via HTTP Range requests before downloading weights. Run: `cargo run --example candle_inspect`.

### Fixed

- **`du` column alignment** — size values near 1 GiB (e.g., `1023.20 MiB`) no longer overflow the SIZE column; they are now displayed as GiB. The REPO column width adapts to the longest repo name.

## [0.9.2] — CLI ergonomics (dogfooding)

### Added

- **Version in `--help` output** — `hf-fm --help` now displays the version number in the header line (previously only available via `-V`/`--version`).
- **`--preset pth`** — filter preset for PyTorch `.bin` weight files (`pytorch_model*.bin` plus `*.json` and `*.txt`). Available on the download command and `list-files`.
- **Glob patterns in `download-file`** — `hf-fm download-file org/model "pytorch_model-*.bin"` now expands glob patterns against the remote file list and downloads all matches. Exact filenames are still supported (backward compatible).
- **`--flat` download flag** — copies downloaded files to a flat directory layout (`{output-dir}/{filename}`) after download. Defaults to the current directory when `--output-dir` is not set. Available on both the default download command and `download-file`.
- **`has_glob_chars()` public function** — detects glob metacharacters in a string, re-exported at the crate root.

## [0.9.1] — Search filtering, model card display & adapter config detection

### Added

- **`search --library` / `--pipeline` flags** — filter by library framework (e.g., `peft`, `transformers`) and pipeline task (e.g., `text-generation`). Filters are applied client-side for reliability (the HF search API does not honor them when combined with a search query). Search results now display library and pipeline metadata in brackets when available.
- **`SearchResult` now includes `library_name` and `pipeline_tag`** — populated from the HF API search response, enabling programmatic filtering.
- **`info` subcommand** — `hf-fm info <REPO_ID>` displays model card metadata (license, pipeline, library, tags, languages, gating status) and README text with YAML front matter stripped. Supports `--json`, `--lines` (default 40, 0 = all), `--revision`, and `--token` flags.
- **`fetch_readme()` API** — fetches raw README text from a `HuggingFace` repository. Returns `None` on 404.
- **Adapter config detection in `inspect`** — when inspecting a repository, `adapter_config.json` is automatically detected and its PEFT configuration (type, base model, rank, alpha, target modules, task type) is displayed alongside tensor metadata.
- **`AdapterConfig` type** — lightweight struct for parsed PEFT adapter configuration, re-exported at the crate root.
- **`fetch_adapter_config()` / `fetch_adapter_config_cached()` API** — fetches and parses `adapter_config.json` from a repository (cache-first or cache-only).

## [0.9.0] — Safetensors inspection, tensor diff & cache disk usage

### Added

- **`diff` subcommand** — compare tensor layouts between two models. Shows tensors only-in-A, only-in-B, dtype/shape differences, and matching count. Supports `--cached`, `--filter`, `--summary`, `--json`, and per-repo `--revision-a`/`--revision-b` flags.
- **`inspect` subcommand** — read safetensors tensor metadata (names, shapes, dtypes, offsets) from local cache or remote repos via HTTP Range requests, without downloading full files. Supports `--json`, `--no-metadata`, `--cached` flags. For sharded models, uses the shard index as a fast path (1 request instead of 2×N). Cross-validated against Python on 199 cached files (16,501 tensors, 0 discrepancies).
- **`inspect_safetensors()` / `inspect_safetensors_local()` / `inspect_safetensors_cached()` API** — single-file header inspection (cache-first, local-only, or cache-only).
- **`inspect_repo_safetensors()` / `inspect_repo_safetensors_cached()` API** — multi-file inspection with concurrent fetching.
- **`fetch_shard_index()` / `fetch_shard_index_cached()` API** — shard index parsing for sharded safetensors models.
- **`TensorInfo` / `SafetensorsHeaderInfo` / `ShardedIndex` types** — lightweight tensor metadata types with `Serialize` support for JSON output.
- **`FetchError::SafetensorsHeader` variant** — for malformed safetensors headers.
- **Disk space check before download** — shows current cache size, projected size after download, and available disk space. Warns if space is tight or insufficient.
- **`RepoNotFound` search hint** — when a repository is not found, suggests `hf-fm search <model-name>` to help find the correct name.
- **`inspect --filter <PATTERN>`** — show only tensors whose name contains the given substring. Works with all output modes (`--json`, shard index, multi-file summary). Summary line shows filtered/total counts.
- **`inspect` no-safetensors hint** — when a repo has no `.safetensors` files, suggests `hf-fm list-files <repo>` to see available file types.
- **`du` subcommand** — shows disk usage for cached models. Without arguments, lists all cached repos sorted by size. With a repo ID, shows per-file breakdown. Repos with incomplete downloads show a `PARTIAL` marker.
- **`cache_repo_usage()` API** — returns per-file disk usage for a specific cached repository.

## [0.8.2] — Download performance & observability

### Fixed

- **auto_plan never applied** — CLI default values for `--concurrency`, `--chunk-threshold-mib`, and `--connections-per-file` marked all three as explicit, preventing the data-driven download plan from optimizing settings. Now uses `Option` types so the plan optimizer applies automatically when flags are omitted.

### Added

- **Download summary line** — after a successful download, prints total size, elapsed time, and throughput (e.g., `923 MiB in 12.3s (75.0 MiB/s)`).
- **Non-TTY progress** — when stderr is not a terminal (pipes, CI), emits periodic progress lines to stderr every 5 seconds or 10% of total size.
- **Redundant filter warning** — warns when `--filter` globs duplicate patterns already included by `--preset`.
- **Search term normalization** — common quantization synonyms (`8bit`/`8-bit`/`int8`, `4bit`/`4-bit`/`int4`, `fp8`/`float8`) are normalized before searching the HuggingFace Hub API.

### Changed

- **CI: candle-mi post-publish step removed** — the `publish.yml` workflow originally included an automatic candle-mi version bump, but it was removed as the manual process (documented in `CLAUDE.md`) proved more reliable.
- **Download count formatting** — search results now display download counts with thousand separators (e.g., `1,234,567`) instead of abbreviated suffixes (`1.2M`).
- **Docs: auto-tuning** — updated rustdoc, CLI reference, and configuration docs to reflect that `concurrency`, `chunk_threshold`, and `connections_per_file` are now auto-tuned by the download plan optimizer when not explicitly set.

## [0.8.1] — Bug fixes, partial detection & CLI tests

### Added

- **CLI integration tests** — 16 tests exercising the `list-files` subcommand, `--dry-run` flag, help text, error handling, and output formatting. Includes a regression test for the chunk threshold display bug. CI now runs `cargo test --all-features` to include CLI tests.

### Fixed

- **Plan-to-config optimization** — the "many small files" strategy no longer triggers when large files (≥1 GiB) are present. A repo with 2 × 4 GiB safetensors + 8 small config files now correctly uses the mixed strategy (concurrency 4, 8 connections/file, 100 MiB chunk threshold) instead of disabling chunked downloads.
- **Dry-run display** — chunk threshold `u64::MAX` (disabled chunking) now displays as "disabled" instead of an astronomical MiB number.
- **`--show-cached` partial detection** — `list-files --show-cached` now compares local file size against expected size to detect partially downloaded files (shows "partial" instead of ✓). Previously, any existing file showed ✓ even if the download was interrupted.

## [0.8.0] — list-files, dry-run & download plan

### Added

- **`list-files` subcommand** — inspect remote repo contents (filenames, sizes, SHA256) without downloading. Supports `--filter`, `--exclude`, `--preset`, `--no-checksum`, and `--show-cached` flags.
- **`--dry-run` flag** — preview what would be downloaded, compare against local cache, and display recommended download settings. Available on the default download command (`hf-fm <REPO_ID> --dry-run`).
- **`DownloadPlan` type** — new public API (`download_plan()`) for computing a download plan (file list, sizes, cache status) without downloading. Includes `recommended_config()` for plan-based optimization of `FetchConfig`.
- **`FilePlan` type** — per-file entry within a `DownloadPlan`.
- **`download_with_plan()` / `download_with_plan_blocking()`** — execute a download using a precomputed plan and config.
- **`file_matches()` public function** — promoted from `pub(crate)` for use outside the download pipeline.
- **`compile_glob_patterns()` public function** — builds compiled glob filters from pattern strings.
- **`FetchConfig` accessors** — `concurrency()`, `connections_per_file()`, `chunk_threshold()` public const methods.

### Changed

- **Implicit plan optimization** — `download_with_config()` now internally computes a `DownloadPlan` and applies recommended settings for unset config fields. Every download benefits from plan-based tuning automatically.
- **Help text** — main command help now explains: "Downloads all files from a HuggingFace model repository. Use `--preset safetensors` to download only safetensors weights, config, and tokenizer files."
- **MSRV bumped to 1.88** — aligns with the actual dependency floor (`cookie_store`, `time` already require 1.88). Previously advertised 1.75 but compilation required 1.88 regardless.
- **Documentation** — README, CLI reference, configuration guide, and architecture doc updated for `list-files` and `--dry-run`. New download plan (dry-run API) section in configuration guide.

### Fixed

- **CI: upgrade `actions/checkout` from v4 to v5** — v4 runs on Node.js 20, which GitHub is deprecating in June 2026; v5 uses Node.js 24.

## [0.7.3] — Smarter Search & Documentation Overhaul

### Added

- **Search: slash normalization** — `/` in search queries is now replaced with a space before querying the HF API, so `hf-fm search mistralai/3B` works as expected.
- **Search: comma-separated multi-term filtering** — `hf-fm search mistral,3B,12` splits on `,`, sends the first term to the API, then filters results client-side to keep only models whose ID contains all terms.
- **Search: `--exact` flag** — `hf-fm search <model_id> --exact` returns only the exact match. On miss, shows "Did you mean:" suggestions from the fuzzy results.
- **Search: model card metadata** — when `--exact` finds a match, fetches and displays license, gating status, pipeline tag, library, tags, and languages from the HF model card API.
- `ModelCardMetadata` struct and `fetch_model_card()` function in `discover` module.
- `GateStatus` enum (`Open`, `Auto`, `Manual`) with `is_gated()` accessor and `Display` impl, re-exported at crate root.
- Re-exported `SearchResult`, `ModelCardMetadata`, and `GateStatus` at the crate root.

### Fixed

- Backtick hygiene: wrapped all `hf-hub` references in doc comments with backticks across `chunked.rs`, `download.rs`, and `error.rs` (14 occurrences).

### Changed

- Rewrote `README.md` as a short landing page (~70 lines) with install, try-it flow, and library quick start. Moved detailed content to topic-specific docs: `docs/cli-reference.md`, `docs/search.md`, `docs/configuration.md`, `docs/architecture.md`, `docs/diagnostics.md`.
- Added `homepage` and `documentation` fields to `Cargo.toml` for crates.io metadata links.
- Tailored `CONVENTIONS.md` for hf-fetch-model: removed candle-mi-specific sections (PROMOTE, CONTIGUOUS, Shape Documentation, Hook Purity Contract, Memory Doc Section, OOM-safe Decoder Loading Pattern), added Intra-Doc Link Safety rules, adapted all examples and error types to use `FetchError` instead of `MIError`.

## [0.7.2] — Cache Fallback & Download Refactor

### Fixed

- Downloads of gated models (e.g., `meta-llama/Llama-3.2-1B`) failed with "file(s) failed to download" even when the model was already cached. Root cause: hf-hub's `.high()` mode sends `Range: bytes=0-0` probes that fail for gated LFS files, and no cache check existed. Added full offline cache resolution: `download_all_files_map` now scans the local snapshot directory **before any network request** and returns immediately if all files are present. Single-file downloads (`download_file_by_name`) also check the cache first. Zero network calls for cached models.

### Added

- `DownloadOutcome<T>` enum (`Cached(T)` / `Downloaded(T)`) returned by all public download functions, so callers can distinguish cache hits from network downloads. Includes `into_inner()`, `inner()`, and `is_cached()` accessors. Re-exported from `hf_fetch_model::DownloadOutcome`.
- CLI now prints "Cached at:" when the model was resolved from local cache, and "Downloaded to:" when it was freshly downloaded.

### Changed

- Refactored `download_all_files_map` (291 → ~90 lines), `download_file_by_name` (162 → ~55 lines), and `download_chunked` (122 → ~80 lines) by extracting shared helpers:
  - `DownloadPlan` — resolved config parameters, avoiding repetitive option unpacking.
  - `dispatch_download()` — shared core download logic (method selection, 416 fallback, cache fallback, logging) used by both batch and single-file paths.
  - `collect_results()` — drains `JoinSet` with timeout checking and progress reporting.
  - `validate_download_results()` — checks for partial failures or empty file maps.
  - `build_shared_state()` — `Arc`-wrapped HTTP clients and cache paths for concurrent tasks.
  - `fetch_metadata_if_needed()` — conditional metadata fetching with logging.
  - `log_download_result()` — timing and throughput logging.
  - `prepare_temp_file()` — directory creation and temp file pre-allocation for chunked downloads.
  - `finalize_chunked_download()` — rename, symlink, and refs file creation.
- Made `cache::read_ref()` `pub(crate)` so `resolve_cached_file()` can look up commit hashes.
- Applied CONVENTIONS.md: fixed `# Errors` doc format on `download_file_by_name`, corrected CAST annotation in `progress.rs`.
- Fixed `// EXPLICIT:` → `// CAST:` annotations on 6 `as` casts in `main.rs` (`format_size`, `format_downloads`).
- Removed duplicate `cache_dir`/`repo_folder` resolution in `download_file_by_name` (was resolved twice: once for cache check, again for dispatch).
- All functions now pass `clippy::too_many_lines` (≤100 lines) under `clippy::pedantic`.

## [0.7.1] — Metadata & Progress Bar Fixes

### Fixed

- `list_repo_files_with_metadata()` did not pass `?blobs=true` to the HuggingFace API, so the response never included file sizes or LFS metadata. Without sizes, all files fell through to single-connection downloads regardless of the `chunk_threshold` setting. Now appends `?blobs=true` to the API URL, enabling chunked multi-connection downloads for large files as intended.
- `IndicatifProgress` overall file counter showed `9/9` instead of `8/8` for an 8-file repo with one chunked download: the 8-connection chunked download path fired a streaming event with `percent=100.0` when all chunks completed, then the orchestrator fired a second `completed_event` for the same file. Added a `completed_files` `HashSet` to deduplicate completion events.

### Changed

- `IndicatifProgress::handle()` now creates per-file progress bars for in-progress streaming events, showing bytes downloaded, throughput, and ETA. Previously it only tracked completed files via an overall counter, providing no visual feedback during large file downloads.

## [0.7.0] — Phase 7: Default Chunked Downloads & Download Diagnostics

### Changed

- `download()` and `download_files()` now delegate to their `_with_config` counterparts with a default `FetchConfig`, enabling multi-connection chunked downloads (≥100 MiB, 8 connections per file) by default. Previously, these functions bypassed `FetchConfig` entirely and used single-connection downloads via hf-hub's `.get()`, even though the multi-connection infrastructure existed.
- Eliminated duplicated `ApiBuilder` setup code in `download()` and `download_files()` — both are now 2-line delegating functions.

### Added

- `tracing` dependency (0.1) for structured download diagnostics at `debug` level:
  - **Download plan**: total files, concurrency, connections per file, chunk threshold, checksums enabled/disabled.
  - **Metadata fetch**: success with file count and size availability, or warning on failure (explains why chunked downloads may be disabled).
  - **Per-file decision**: whether each file uses chunked (multi-connection) or single-connection download, with file size and reason.
  - **Per-file completion**: elapsed time and throughput in Mbps (when file size is known).
  - **Overall summary**: total files downloaded, failures, and elapsed time.
- `--verbose` / `-v` CLI flag on the default download and `download-file` subcommands: initializes a `tracing-subscriber` at `debug` level for `hf_fetch_model`, printing download diagnostics to stderr. Respects `RUST_LOG` if set.
- Download diagnostics for single-file downloads (`download_file` / `download-file`): per-file chunked/single decision, elapsed time, and throughput.
- `tracing-subscriber` 0.3 dependency (optional, behind `cli` feature) with `env-filter` for `--verbose` support.

### Fixed

- `download()` and `download_files()` silently using single-connection downloads because they passed `config: None` to the internal orchestrator, which set `chunk_threshold = u64::MAX` — effectively disabling the chunked download path that was available since 0.5.0.
- `FetchError::RepoNotFound` was returned when a repository existed but had no files after filtering. Added `FetchError::NoFilesMatched` variant to distinguish "repo not found" from "repo exists but zero files matched".
- Single-file download (`download_file_by_name`) silently swallowed metadata fetch failures via `.unwrap_or_default()`. Now logs a `tracing::warn!` explaining that file size is unknown and chunked download is disabled.
- `search_models()` interpolated the query string directly into the URL without encoding. Now uses reqwest's `.query()` builder for proper URL encoding of special characters.
- `has_partial_blob()` accepted a `_filename` parameter it never used. Removed the unused parameter; added doc comment clarifying the repo-level heuristic.
- Public API docs on `download()`, `download_with_config()`, `download_files()`, and `download_files_with_config()` incorrectly promised `FetchError::Auth` for authentication failures. Auth errors currently surface as `FetchError::Api` via hf-hub; docs updated accordingly. The `Auth` variant is retained (reserved for future use).
- Added field-level documentation to all `pub(crate)` fields in `FetchConfig`.
- `retry_async()` used a `last_error` accumulator with an awkward synthetic fallback. Restructured with match guards so success and final-failure exits are explicit.
- Chunked download error message said "task panicked" for all `JoinError`s, which can also represent cancellation. Changed to "chunk task failed".
- `download_all_files()` used `.parent()` to derive the snapshot directory from a downloaded file path, which returned a wrong path for nested files (e.g., `subdir/file.bin` → `.../snapshots/<sha>/subdir` instead of `.../snapshots/<sha>`). Added `snapshot_root()` helper that strips the filename's path components to recover the true snapshot root. Also fixed `FetchError::PartialDownload.path` which stored a raw file path instead of the snapshot directory.
- `FileStatus::Partial` doc now notes that the `.chunked.part` detection is a repo-level heuristic (may not correspond to a specific file).
- Chunked downloads passed a fixed `total - 1` as `files_remaining` for every file's streaming progress events, regardless of how many files had actually completed. Replaced with a shared `AtomicUsize` counter incremented on each file completion, so in-flight tasks report an accurate remaining count.
- Examples (`basic.rs`, `bench.rs`, `progress.rs`) now return `Result` and use `?` instead of `.expect()`.

## [0.6.0] — Phase 6: Single-File Download API

### Added

- `download_file()` and `download_file_blocking()` public API for downloading a single named file from a HuggingFace repository and returning its cache path
- `download-file` CLI subcommand: `hf-fm download-file <REPO_ID> <FILENAME>` with `--revision`, `--token`, `--output-dir`, `--chunk-threshold-mib`, and `--connections-per-file` flags
- `download::download_file_by_name()` internal orchestration function reusing the existing download pipeline (chunked/standard, retry, checksum, 416 fallback) for a single file
- Single-file download integration tests (`tests/single_file.rs`)

## [0.5.0] — Phase 5: Multi-Connection Downloads, Search & Status

### Added

- Multi-connection HTTP Range-based parallel downloads for large files: files above `chunk_threshold` (default 100 MiB) are split into `connections_per_file` (default 8) concurrent Range requests for maximum throughput
- `--chunk-threshold-mib` and `--connections-per-file` CLI flags
- `FetchConfig::chunk_threshold()` and `FetchConfig::connections_per_file()` builder methods
- `search` subcommand: query the HuggingFace Hub for models matching a string (e.g., `hf-fm search RWKV-7`), sorted by downloads
- `status` subcommand: show per-file download state (complete / partial / missing) for a specific model (e.g., `hf-fm status RWKV/RWKV7-Goose-World3-1.5B-HF`), or scan the entire cache when no repo is given (`hf-fm status`)
- `cache::repo_status()` async API: cross-reference local cache against HF API for per-file status
- `cache::cache_summary()`: local-only scan of entire HF cache with file counts and sizes
- `cache::FileStatus` enum (`Complete`, `Partial`, `Missing`) with `#[non_exhaustive]`
- `cache::RepoStatus` and `cache::CachedModelSummary` structs
- `discover::search_models()` async API and `discover::SearchResult` struct
- `progress::streaming_event()` helper for mid-download progress reporting
- Direct HTTP GET fallback when hf-hub fails with HTTP 416 Range Not Satisfiable (small git-stored files)
- HF API commit hash resolution for fresh downloads (when `refs/main` does not yet exist)
- `futures-util` 0.3 dependency; `stream` feature on `reqwest`; `fs` feature on `tokio`

### Fixed

- Progress bar rendering twice on completion (shared via `Arc`, `AtomicBool` finish-once guard)
- Fresh download failure on first file when `refs/main` is absent (now resolved via HF API fallback)

## [0.4.0] — Phase 4: CLI & Publish

### Added

- CLI binary installed as both `hf-fetch-model` and `hf-fm` (behind `cli` feature)
- `--revision`, `--token`, `--filter`, `--exclude`, `--preset`, `--output-dir`, `--concurrency` CLI flags
- `list-families` subcommand: scan local HF cache, group models by `model_type`
- `discover` subcommand: query HF Hub API, show model families not yet cached locally
- `FetchConfig::output_dir()` builder method for custom download directory
- `cache` module: `hf_cache_dir()`, `list_cached_families()`
- `discover` module: `discover_new_families()`
- `examples/basic.rs`, `examples/progress.rs`, `examples/bench.rs`
- `benches/throughput.rs` benchmark placeholder
- `dirs` 6 dependency for cross-platform home directory resolution
- `serde_json` 1 dependency for `config.json` parsing
- `clap` 4 dependency (optional, behind `cli` feature)
- Full README with installation, usage, architecture, and configuration docs
- CI: `--all-features` clippy check; publish workflow: `cargo doc` check

### Changed

- `CONVENTIONS.md` renumbered to match upstream Grit (Rules 1–12); added Example column to annotation patterns table

## [0.3.1] — Concurrency & API Additions

### Added

- `download_files()` and `download_files_with_config()` async APIs returning a `HashMap<String, PathBuf>` (filename → path map)
- `download_files_blocking()` and `download_files_with_config_blocking()` sync wrappers
- Concurrent file downloads using `FetchConfig::concurrency` (default 4) via `tokio::task::JoinSet` + semaphore; previously files were downloaded sequentially
- `tokio` `sync` feature for semaphore-based concurrency limiting

### Fixed

- Broken rustdoc link to `IndicatifProgress` when building docs without the `indicatif` feature

## [0.3.0] — Phase 2: Reliability

### Added

- Retry with exponential backoff + jitter (base 300ms, cap 10s, configurable max retries, default 3)
- SHA256 checksum verification against `HuggingFace` LFS metadata via direct REST API call
- Per-file and overall timeout configuration on `FetchConfig`
- Structured error reporting: `FetchError::PartialDownload` with per-file `FileFailure` details (filename, reason, retryable flag)
- `FetchError::Checksum` variant for hash mismatches
- `FetchError::Timeout` variant for exceeded time limits
- `FetchError::Http` variant for direct API call failures
- `FileFailure` struct re-exported from public API
- `FetchConfig` builder methods: `timeout_per_file()`, `timeout_total()`, `max_retries()`, `verify_checksums()`
- `repo::list_repo_files_with_metadata()` for extended HF API metadata (file sizes, SHA256)
- New modules: `checksum.rs` (SHA256 verification), `retry.rs` (exponential backoff)
- `reqwest` 0.12, `serde` 1, `serde_json` 1, `sha2` 0.10 dependencies
- `tokio` `time` feature for timeout support
- Reliability integration tests (checksum, retry, timeout, nonexistent repo)

## [0.2.0] — Phase 1: Progress & Filtering

### Added

- `FetchConfig` builder with `revision`, `token`, `filter` (glob), `exclude` (glob), `concurrency`, and `on_progress` callback
- `download_with_config(repo_id, &config)` async API for configured downloads
- `download_blocking()` and `download_with_config_blocking()` sync wrappers for non-async callers
- `ProgressEvent` struct: `filename`, `bytes_downloaded`, `bytes_total`, `percent`, `files_remaining`
- `Filter` presets: `safetensors()`, `gguf()`, `config_only()`
- Optional `indicatif` feature gate with `IndicatifProgress` multi-bar helper
- `FetchError::InvalidPattern` variant for malformed glob patterns
- `globset` 0.4 dependency for file filtering
- Filter and progress integration tests

## [0.1.0] — Phase 0: Minimal Viable Download

### Added

- `download(repo_id)` async function — downloads all files from a HuggingFace model repository using high-throughput mode
- `FetchError` enum with `Api`, `Io`, `RepoNotFound`, and `Auth` variants (`#[non_exhaustive]`, `thiserror`-based)
- Repo file listing via `hf-hub`'s `info()` API (`repo::list_repo_files()`)
- Download orchestration using `hf-hub`'s `.get()` with `.high()` builder (`download::download_all_files()`)
- HuggingFace cache layout compatibility (`~/.cache/huggingface/hub/`)
- Authentication via `HF_TOKEN` environment variable (delegated to `hf-hub`)
- Integration test downloading `julien-c/dummy-unknown`
- CI pipeline: `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`
- Publish workflow with `workflow_dispatch` for manual re-runs
- Grit coding conventions enforced via `[lints]` in `Cargo.toml`
- SPDX headers (`MIT OR Apache-2.0`) on all `.rs` files
