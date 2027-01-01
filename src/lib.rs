// SPDX-License-Identifier: MIT OR Apache-2.0

//! # hf-fetch-model
//!
//! Download, inspect, and compare `HuggingFace` models from Rust, and manage
//! the cache they live in.
//!
//! An embeddable library for downloading `HuggingFace` model repositories
//! with maximum throughput, for reading their tensor metadata without
//! downloading weights, and for managing the local cache: verifying it
//! against the Hub, replacing the duplicated copies Windows leaves with hard
//! links, moving a repo to another disk behind a link, and pointing that link
//! at a copy made by other means (see [`cache`]).
//! Wraps [`hf_hub`] and adds repo-level orchestration.
//!
//! ## Quick Start
//!
//! ```rust,no_run
//! # async fn example() -> Result<(), hf_fetch_model::FetchError> {
//! let outcome = hf_fetch_model::download("julien-c/dummy-unknown".to_owned()).await?;
//! println!("Model at: {}", outcome.inner().display());
//! # Ok(())
//! # }
//! ```
//!
//! ## Configured Download
//!
//! ```rust,no_run
//! # async fn example() -> Result<(), hf_fetch_model::FetchError> {
//! use hf_fetch_model::FetchConfig;
//!
//! let config = FetchConfig::builder()
//!     .filter("*.safetensors")
//!     .filter("*.json")
//!     .on_progress(|e| {
//!         println!("{}: {:.1}%", e.filename, e.percent);
//!     })
//!     .build()?;
//!
//! let outcome = hf_fetch_model::download_with_config(
//!     "google/gemma-2-2b".to_owned(),
//!     &config,
//! ).await?;
//! // outcome.is_cached() tells you if it came from local cache
//! let path = outcome.into_inner();
//! # Ok(())
//! # }
//! ```
//!
//! ## Inspect Before Downloading
//!
//! Read tensor metadata from `.safetensors`, `NumPy` `.npz`, `GGUF` and
//! `PyTorch` `.pth` files via HTTP Range requests, with no weight data
//! downloaded. One call does it for one file of any of the four formats:
//! [`inspect_safetensors`], [`inspect_gguf`], [`inspect_npz`] and
//! [`inspect_pth`] each take a repo id and a filename, read the header from
//! the local cache when the file is there and over HTTP Range otherwise (a
//! handful of requests for most formats, and under 20 for even a large
//! `.gguf`, whose header carries the tokenizer's vocabulary), and return the
//! format-agnostic [`inspect::SafetensorsHeaderInfo`], where it came from,
//! and for a remote read what it cost ([`RangeStats`]).
//!
//! ```rust,no_run
//! # async fn example() -> Result<(), hf_fetch_model::FetchError> {
//! // A GemmaScope transcoder's 288 MiB `params.npz`, not yet cached: 8 range
//! // requests and 84 KiB fetched to read its five arrays' shapes.
//! let (header, _source, stats) = hf_fetch_model::inspect_npz(
//!     "google/gemma-scope-2b-pt-transcoders",
//!     "layer_0/width_16k/average_l0_115/params.npz",
//!     None, // token: resolved implicitly when `None`
//!     None, // revision: `main`
//! ).await?;
//! for t in &header.tensors {
//!     println!("{} {} {:?}", t.name, t.dtype, t.shape);
//! }
//! if let Some(s) = stats {
//!     println!("{} requests, {} bytes fetched", s.requests, s.bytes_fetched);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! Sharded repos (those with `model.safetensors.index.json`) work
//! transparently: [`inspect_repo_safetensors`] reads every shard's header in
//! parallel and returns a flat per-file result list, and
//! [`fetch_shard_index`] reads the index alone. A repo-level read counts each
//! weight once: it reads the files `transformers` or `diffusers` would load,
//! following the shard index (v0.14.3), a pipeline's `model_index.json` and
//! the plain file rather than a variant beside it (v0.14.4). The others, such
//! as the second copy of the weights `openai/gpt-oss-20b` keeps in
//! `original/`, are left out, and [`inspect_repo_safetensors_detailed`]
//! returns them in a [`RepoSafetensors`] beside the shards, each with its
//! [`LeftOutReason`]. These seven, and the
//! `config.json` / `adapter_config.json` readers [`fetch_model_config`] and
//! [`fetch_adapter_config`], each have a `_with_config` twin (v0.12.3; v0.14.3
//! for [`inspect_repo_safetensors_detailed`]) that
//! takes the token, the revision and the cache directory from a
//! [`FetchConfig`], so a caller that downloads into a custom
//! [`FetchConfigBuilder::output_dir`] inspects that same cache:
//!
//! ```rust,no_run
//! # async fn example() -> Result<(), hf_fetch_model::FetchError> {
//! let config = hf_fetch_model::FetchConfig::builder()
//!     .output_dir("/data/hf-cache".into())
//!     .build()?;
//! let (header, source, _stats) = hf_fetch_model::inspect_npz_with_config(
//!     "google/gemma-scope-2b-pt-transcoders",
//!     "layer_0/width_16k/average_l0_115/params.npz",
//!     &config,
//! ).await?;
//! println!("{} arrays ({source:?})", header.tensors.len());
//! # Ok(())
//! # }
//! ```
//!
//! The four single-file inspectors check the cache, open the reader, parse
//! the header and keep the typed error, and [`inspect_repo_safetensors`] does
//! the same for each shard; [`HttpRangeReader`], in [`http_range`], is the
//! substrate under them, for a reader-based parser of your own. The three
//! `fetch_*` readers fetch their small `JSON` file with one plain request
//! instead. See
//! [`examples/candle_inspect.rs`](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/main/examples/candle_inspect.rs)
//! for a runnable example, or the
//! [Inspect tutorial](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/blob/main/docs/tutorials/inspect-before-downloading.md)
//! for a narrative walkthrough.
//!
//! The CLI also exposes `hf-fm inspect <repo> [FILE] --check-gpu [N]` (v0.10.1)
//! to print a one-line GPU-fit verdict against device `N` (default 0) using
//! the `hypomnesis` crate (NVML on Linux/Windows, DXGI on Windows, Metal on
//! macOS since v0.10.5). Adding
//! `--context N` (v0.10.4) folds in the KV cache at a context length and
//! reports a real fit against `weights + KV` instead of weights alone — the
//! difference between "fits" and "out-of-memory at token 8000" on a consumer
//! card. The architecture parameters come from the model's `config.json`,
//! parsed by the library API that v0.10.4 exposes for downstream reuse:
//! [`ModelConfig`] plus [`fetch_model_config`] /
//! [`inspect::fetch_model_config_cached`] (cache-first or cache-only) and the
//! [`inspect::torch_dtype_bytes`] helper. The KV math itself — `GQA`,
//! sliding-window, `MLA`-skip, and hybrid Mamba/attention layer counting —
//! and the verdict rendering stay binary-only; depend on `hypomnesis`
//! directly for the raw device-info numbers.
//!
//! ## Cached-file Inspection
//!
//! Beside the remote-or-cached entry points above, the `_cached` variants
//! never touch the network: [`inspect::inspect_safetensors_cached`],
//! [`inspect::inspect_gguf_cached`] (v0.10.2), [`inspect::inspect_npz_cached`]
//! and [`inspect::inspect_pth_cached`] (both v0.10.3) read the file from the
//! local cache through the `anamnesis` parser crate, and fail when it is not
//! there. They read the default cache, not a [`FetchConfig`]'s output
//! directory. All four formats return the same format-agnostic
//! [`inspect::SafetensorsHeaderInfo`] shape, so downstream pipeline steps
//! (filter, tree, dtypes aggregation) work uniformly across formats.
//!
//! For `.safetensors` files, inspect also surfaces quantization detection
//! (cached since v0.10.3, remote since v0.11.1). When
//! [`inspect::inspect_safetensors_local`] sees a quantized
//! header (`FP8` variants, `GPTQ`, `AWQ`, `BnB-NF4`, `BnB-INT8`), it
//! populates the new [`inspect::QuantInfo`] field with the scheme name and
//! both stored + dequantised byte sizes. Unquantized safetensors and
//! non-safetensors formats leave `quant_info` as `None`.
//!
//! ```rust,no_run
//! # fn example() -> Result<(), hf_fetch_model::FetchError> {
//! use hf_fetch_model::inspect;
//! use std::path::Path;
//!
//! let header = inspect::inspect_safetensors_local(
//!     Path::new("/path/to/cached/file.safetensors"),
//! )?;
//! if let Some(q) = &header.quant_info {
//!     println!(
//!         "Quantized as {}: {} stored -> {} dequantised",
//!         q.scheme, q.stored_bytes, q.dequantized_bytes,
//!     );
//! }
//! # Ok(())
//! # }
//! ```
//!
//! Remote inspect shipped one format at a time: `NPZ` in v0.11.0,
//! safetensors in v0.11.1, `GGUF` in v0.11.2 and `PTH` in v0.11.4, each an
//! anamnesis reader-based parser driven over an [`HttpRangeReader`]. The
//! [`http_range`] module documents that substrate: tail prefetch,
//! read-ahead, hard transfer budgets, token-free CDN requests.
//!
//! For discovery — "what tensor files does this cached repo hold?" —
//! [`inspect::list_cached_tensor_files`] (v0.10.5) enumerates
//! `(filename, size)` pairs across all four formats without parsing any
//! headers, with [`inspect::is_supported_tensor_file`] /
//! [`inspect::SUPPORTED_TENSOR_EXTENSIONS`] as the shared extension
//! predicate. The `.safetensors`-only [`inspect::list_cached_safetensors`]
//! (v0.9.7) remains for callers that want exactly that subset. These back
//! the CLI's `inspect --list`, numeric-index, and `--pick` flows.
//!
//! ## Discovery, Small Files and Header Caching
//!
//! [`discover::search_models`] searches the Hub, and
//! [`discover::discover_quant_siblings`] (v0.12.1) gathers a base model's
//! quant sibling repos, the library side of the CLI's `hf-fm quants`.
//! [`peek::peek`] (v0.11.5) streams a small non-tensor file (a `config.yaml`,
//! a `README.md`, a `.gz` sidecar) over the same HTTP Range substrate, within
//! a size cap. [`header_cache`] holds the on-disk cache of parsed remote
//! headers behind `inspect --cache-headers` and `quants --fits
//! --cache-headers` (v0.12.1, extended in v0.12.2): entries are keyed on
//! `(repo, revision, filename, etag)`, used without a request for
//! [`header_cache::TRUST_WINDOW`], and pruned when superseded.
//!
//! ## `HuggingFace` Cache
//!
//! Downloaded files are stored in the standard `HuggingFace` cache directory
//! (`~/.cache/huggingface/hub/`), ensuring compatibility with Python tooling.
//!
//! ## Cache Management
//!
//! v0.10.0 adds library APIs for inspecting, verifying, and pruning the local
//! cache. [`cache::cache_summary`] enumerates every cached repo with size and
//! file counts; [`cache::repo_status`] gives a per-file `Complete` / `Partial` /
//! `Missing` / `Excluded` breakdown for one repo (since v0.10.5, partials are
//! attributed per-file via each file's own `blobs/<sha256>.chunked.part` temp
//! blob rather than a repo-level heuristic), and
//! [`cache::repo_status_with_config`] gives it for one download's
//! [`FetchConfig`] (v0.14.4); [`cache::verify_cache`] re-checks
//! `SHA256` digests of cached files against `HuggingFace` LFS metadata; and
//! [`cache::find_partial_files`] locates `.chunked.part` orphans from
//! interrupted downloads.
//!
//! Since v0.12.2, a repo's size ([`cache::CachedModelSummary::total_size`],
//! [`cache::repo_usage`]) is the bytes it occupies on disk: every physical
//! file in its directory, each counted once, plus the payloads it links to
//! in `huggingface_hub`'s shared blob store
//! ([`cache::CachedModelSummary::shared_size`]). Deleting the directory
//! frees all but those, which other repos may share; a cache-wide total
//! counts the store once, through [`cache::shared_store_size`]. Earlier
//! versions counted `snapshots/` alone, so a Windows cache, whose snapshot
//! entries are copies of their blobs, read as about half its size, and a
//! symlinked Unix cache as almost nothing
//! ([#16](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/16)).
//! The per-file listing from [`cache::cache_repo_usage`] keeps each file's
//! own size. Partial downloads are recognised whichever tool left them: this
//! crate's `.chunked.part`, or the `.incomplete` files of `hf-hub` and
//! `huggingface_hub` ([`cache::PartialFile::is_in_use`] tells whether one is
//! still being written).
//!
//! Since v0.12.5 the walk behind those sizes also says what the bytes are:
//! [`cache::RepoUsage`] splits a repo's footprint into the duplicated copies
//! `hf-hub` leaves on Windows (a snapshot file stored again beside its blob),
//! orphan blobs, partial downloads and bookkeeping, and
//! [`cache::verify_duplicates`] hashes the copies against their blobs. Since
//! v0.12.6 [`cache::plan_dedupe`] and [`cache::apply_dedupe`] reclaim them,
//! replacing each copy with a hard link to the blob it equals, and a download
//! on Windows leaves a hard link rather than a copy where it can.
//! [`cache::cache_summary_all`] lists datasets and Spaces beside the models
//! (each marked by [`cache::RepoType`]), where [`cache::cache_summary`] keeps to
//! models so that eviction and status never reach a dataset;
//! [`cache::relocated_target`] and [`cache::volume_label`] say where a repo
//! moved to another disk behind a link now lives. Since v0.13.0
//! [`cache::plan_move`] and [`cache::apply_move`] make that move (copy,
//! verify by `SHA256`, link back, drop or keep the original), and
//! [`cache::plan_move_back`] undoes it. Since v0.13.1
//! [`cache::relocated_target_missing`] tells such a link whose target cannot
//! be reached from a repo that is empty. Since v0.14.0 a link that
//! [`cache::apply_move`] writes on Windows names the volume
//! (`\\?\Volume{GUID}\…`) rather than its drive letter, so it follows its
//! disk under any letter; for such a link [`cache::relocated_volume_connected`]
//! tells an unplugged disk from a directory gone from a connected one. And
//! [`cache::plan_relink`] points a repo's link, live or dangling, at a copy of
//! its bytes made by other means, after checking it offline against the
//! `SHA256` names of its files; [`cache::apply_move`] performs it, copying and
//! deleting nothing.
//!
//! For long verifications (multi-GiB safetensors files), drive
//! [`cache::verify_cache_with_progress`] with an [`Fn`] callback that receives
//! [`cache::VerifyEvent`]s so a CLI or GUI can render a spinner or progress
//! bar without polling.
//!
//! ```rust,no_run
//! # async fn example() -> Result<(), hf_fetch_model::FetchError> {
//! use hf_fetch_model::cache::{self, VerifyStatus};
//!
//! let results = cache::verify_cache("google/gemma-2-2b-it", None, None).await?;
//! let ok = results
//!     .iter()
//!     .filter(|r| matches!(r.status, VerifyStatus::Ok))
//!     .count();
//! let mismatch = results
//!     .iter()
//!     .filter(|r| matches!(r.status, VerifyStatus::Mismatch { .. }))
//!     .count();
//! println!("{}/{} files verified, {} mismatches", ok, results.len(), mismatch);
//! # Ok(())
//! # }
//! ```
//!
//! ## Download Durability
//!
//! Multi-connection downloads survive interruption. When a download is
//! aborted by [`FetchConfigBuilder::timeout_per_file`] (default 300 s),
//! Ctrl-C, panic, or a transient chunk error, the partial `.chunked.part`
//! file plus a small per-chunk progress sidecar are kept on disk. The next
//! call to [`download_with_config`] for the same file picks up where it
//! stopped — each parallel chunk sends a fresh `Range` request that skips
//! the bytes it already has — provided the upstream etag still matches.
//! On etag change, schema-version mismatch, or a different
//! [`FetchConfigBuilder::connections_per_file`] count, the partial is
//! discarded and a fresh download starts.
//!
//! For slow connections on multi-GiB files, raise the per-file budget to
//! match real throughput:
//!
//! ```rust,no_run
//! # async fn example() -> Result<(), hf_fetch_model::FetchError> {
//! use std::time::Duration;
//! use hf_fetch_model::FetchConfig;
//!
//! let config = FetchConfig::builder()
//!     .timeout_per_file(Duration::from_secs(1800))
//!     .build()?;
//! # let _ = hf_fetch_model::download_with_config(
//! #     "google/gemma-4-E2B-it".to_owned(),
//! #     &config,
//! # ).await?;
//! # Ok(())
//! # }
//! ```
//!
//! ## Authentication
//!
//! Pass a token with [`FetchConfig::builder().token()`](FetchConfigBuilder::token)
//! to access private or gated models. Without one, every request carries the
//! token the Python tools would use (since v0.12.2): `HF_TOKEN`, else the
//! token file `hf auth login` writes; `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` turns
//! that off. [`auth::resolve_token`] gives the rules and tells which token
//! will be sent.
//!
//! Gated repos (Meta Llama, Google Gemma, …) additionally require accepting
//! the license on the model's `HuggingFace` page — once per gated family
//! (a Llama 3.2 grant does not cover Llama 3.1). [`download()`] /
//! [`download_with_config`] pre-flight the gate and return
//! [`FetchError::Auth`] with the license URL before any transfer starts.
//! The library-level [`inspect`] functions surface the underlying HTTP
//! `401` / `403` as [`FetchError::Http`] instead — note that the Hub serves
//! a gated repo's *metadata* publicly, so file listings succeed while
//! content requests fail. The `hf-fm` CLI upgrades such `inspect` / `diff`
//! failures into the same gated-model diagnosis the download pre-flight
//! emits (v0.10.5).

mod atomic_write;
pub mod auth;
pub mod cache;
pub mod cache_layout;
pub mod checksum;
mod chunked;
mod chunked_state;
pub mod config;
pub mod discover;
pub mod download;
pub mod error;
pub mod header_cache;
pub mod http_range;
pub mod inspect;
pub mod peek;
pub mod plan;
pub mod progress;
pub mod repo;
mod retry;
mod select;

pub use chunked::build_client;
pub use config::{
    FetchConfig, FetchConfigBuilder, Filter, compile_glob_patterns, file_matches, has_glob_chars,
};
pub use discover::{DiscoveredFamily, GateStatus, ModelCardMetadata, SearchResult};
pub use download::DownloadOutcome;
pub use error::{FetchError, FileFailure};
pub use http_range::{HttpRangeReader, RangeFetcher, RangeReader, RangeStats};
// The nine cache-first `inspect` entry points that take a repo id, and
// their `_with_config` twins, sit here beside `HttpRangeReader`, the
// substrate under the remote header reads: a caller scanning the crate root
// for "inspect a remote file" finds the entry point, not only the substrate
// (v0.12.3; finding 1 of the candle-mi NPZ adoption report, where three
// sessions missed `inspect_npz`).
pub use inspect::{
    AdapterConfig, ModelConfig, fetch_adapter_config, fetch_adapter_config_with_config,
    fetch_model_config, fetch_model_config_with_config, fetch_shard_index,
    fetch_shard_index_with_config, inspect_gguf, inspect_gguf_with_config, inspect_npz,
    inspect_npz_with_config, inspect_pth, inspect_pth_with_config, inspect_repo_safetensors,
    inspect_repo_safetensors_detailed, inspect_repo_safetensors_detailed_with_config,
    inspect_repo_safetensors_with_config, inspect_safetensors, inspect_safetensors_with_config,
};
// The result types of `inspect_repo_safetensors_detailed` (v0.14.3).
pub use inspect::{LeftOutFile, LeftOutReason, RepoSafetensors};
pub use plan::{DetailedPlan, DownloadPlan, FilePlan, download_plan, download_plan_detailed};
pub use progress::{ProgressEvent, ProgressReceiver};

use std::collections::HashMap;
use std::path::PathBuf;

use hf_hub::{HFClient, split_id};

use crate::repo::ModelRepo;

/// Builds an `hf-hub` client and resolves it to a [`ModelRepo`] handle.
///
/// Shared by the three `*_with_config` entry points, which differ only in
/// what they do with the resulting handle. Honours the config's token and
/// `output_dir` (used as the cache root) and carries the requested revision
/// on the handle.
///
/// **The cache directory is always set explicitly**, never left to `hf-hub`'s
/// own resolution. `hf-hub` 1.0 derives its default from the `HOME`
/// environment variable alone, falling back to `/tmp` — and Windows does not
/// set `HOME` (it uses `USERPROFILE`), so on Windows the default resolves to
/// `C:\tmp\.cache\huggingface\hub` while every other command in this crate
/// reads [`cache::hf_cache_dir`]. Pinning it here keeps downloads and cache
/// introspection pointed at the same directory on every platform, and keeps
/// [`cache::hf_cache_dir`] the single source of truth it already is for
/// `du` / `status` / `cache *` / `inspect --cached`.
///
/// **So are the endpoint, the token and the HTTP client**, for the same
/// reason: `hf-hub` 1.0 reads `HF_ENDPOINT`, `HF_TOKEN` and the token file by
/// rules of its own, and its unreleased 1.1 reads no environment at all.
/// Left to it, one download would mix requests to two hosts, or
/// authenticated and anonymous ones, with this crate's own clients. So:
///
/// - the endpoint is `https://huggingface.co`, where this crate's own
///   requests go too;
/// - the token is [`auth::resolve_token`]'s, the one every client of this
///   crate carries;
/// - the client is [`chunked::build_hf_hub_client`]'s, which has the same
///   30-second connect timeout as the crate's own clients.
///
/// One gap cannot be closed from here: when no token is found, the builder
/// gets none, and `hf-hub` 1.0 then runs its own lookup. It reads the same
/// sources, but sends a whitespace-only `HF_TOKEN` as is, where this crate
/// treats it as no token; the builder has no way to say "anonymous".
/// `hf-hub` 1.1 removes that lookup.
///
/// # Errors
///
/// Returns [`FetchError::Api`] if the `hf-hub` client cannot be constructed.
/// Returns [`FetchError::Http`] if its `reqwest` client cannot be built.
/// Returns [`FetchError::Io`] if the home directory cannot be determined and
/// no explicit `output_dir` was configured.
fn build_model_repo(repo_id: &str, config: &FetchConfig) -> Result<ModelRepo, FetchError> {
    let mut builder = HFClient::builder()
        .endpoint(chunked::HF_ENDPOINT)
        .client(chunked::build_hf_hub_client()?);

    // BORROW: explicit .as_deref() for Option<String> → Option<&str>
    if let Some(token) = auth::resolve_token(config.token.as_deref()) {
        builder = builder.token(token);
    }

    let cache_dir = match config.output_dir {
        // BORROW: explicit .clone() for owned PathBuf
        Some(ref dir) => dir.clone(),
        None => cache::hf_cache_dir()?,
    };
    builder = builder.cache_dir(cache_dir);

    let client = builder.build().map_err(FetchError::Api)?;

    // `hf-hub` 1.0 addresses repositories by (owner, name) rather than by a
    // single "org/name" string; `split_id` yields an empty owner for a
    // canonical-namespace repo such as `gpt2`, which is what the Hub expects.
    let (owner, name) = split_id(repo_id);
    Ok(ModelRepo::new(
        client.model(owner, name),
        config.revision.clone(),
    ))
}

/// Pre-flight check for gated model access.
///
/// Two cases, decided on the token the download will actually carry
/// ([`auth::resolve_token`]: the configured one, or else the implicit one):
/// - **No token**: checks the model metadata for gating status and rejects
///   with a clear message if gated.
/// - **Token present**: if the model is gated, makes one authenticated
///   metadata request to verify the token actually grants access. Catches
///   invalid tokens and unaccepted licenses before the download starts.
///
/// If the metadata request itself fails (network error, private repo),
/// the check is silently skipped so that normal download error handling
/// can take over.
async fn preflight_gated_check(repo_id: &str, config: &FetchConfig) -> Result<(), FetchError> {
    // Best-effort: if the metadata call fails, let the download proceed.
    let Ok(metadata) = discover::fetch_model_card(repo_id).await else {
        return Ok(());
    };

    if !metadata.gated.is_gated() {
        return Ok(());
    }

    // Model is gated — check auth.
    // BORROW: explicit .as_deref() for Option<String> → Option<&str>
    let Some(token) = auth::resolve_token(config.token.as_deref()) else {
        return Err(FetchError::Auth {
            reason: format!(
                "{repo_id} is a gated model — accept the license at \
                 {}/{repo_id}, then set HF_TOKEN, pass --token, \
                 or log in with `hf auth login`",
                chunked::HF_ENDPOINT
            ),
        });
    };

    // Token is present — verify it grants access with a lightweight probe.
    // BORROW: explicit .as_str() for String → &str conversion
    let probe_client = chunked::build_client(Some(token.as_str()))?;
    let probe = repo::list_repo_files_with_metadata(
        repo_id,
        Some(token.as_str()),
        config.revision.as_deref(),
        &probe_client,
    )
    .await;

    if let Err(ref e) = probe {
        // BORROW: explicit .to_string() for error Display formatting
        let msg = e.to_string();
        if msg.contains("401") || msg.contains("403") {
            return Err(FetchError::Auth {
                reason: format!(
                    "{repo_id} is a gated model and your token was rejected — \
                     accept the license at {}/{repo_id} \
                     and check that your token is valid",
                    chunked::HF_ENDPOINT
                ),
            });
        }
    }

    Ok(())
}

/// Downloads all files from a `HuggingFace` model repository.
///
/// Uses high-throughput mode for maximum download speed, including
/// auto-tuned concurrency, chunked multi-connection downloads for large
/// files, and plan-optimized settings based on file size distribution.
/// Files are stored in the standard `HuggingFace` cache layout
/// (`~/.cache/huggingface/hub/`).
///
/// Authentication is handled via the `HF_TOKEN` environment variable when set.
///
/// For filtering, progress, and other options, use [`download_with_config()`].
///
/// # Arguments
///
/// * `repo_id` — The repository identifier (e.g., `"google/gemma-2-2b-it"`).
///
/// # Returns
///
/// The path to the snapshot directory containing all downloaded files.
///
/// # Errors
///
/// * [`FetchError::Auth`] — if the repository is gated and access is denied (no token, invalid token, or license not accepted).
/// * [`FetchError::Api`] — if the `HuggingFace` API or download fails (includes auth failures).
/// * [`FetchError::RepoNotFound`] — if the repository does not exist.
/// * [`FetchError::InvalidPattern`] — if the default config fails to build (should not happen).
pub async fn download(repo_id: String) -> Result<DownloadOutcome<PathBuf>, FetchError> {
    let config = FetchConfig::builder().build()?;
    download_with_config(repo_id, &config).await
}

/// Downloads files from a `HuggingFace` model repository using the given configuration.
///
/// Supports filtering, progress reporting, custom revision, authentication,
/// and concurrency settings via [`FetchConfig`].
///
/// # Arguments
///
/// * `repo_id` — The repository identifier (e.g., `"google/gemma-2-2b-it"`).
/// * `config` — Download configuration (see [`FetchConfig::builder()`]).
///
/// # Returns
///
/// The path to the snapshot directory containing all downloaded files.
///
/// # Errors
///
/// * [`FetchError::Auth`] — if the repository is gated and access is denied (no token, invalid token, or license not accepted).
/// * [`FetchError::Api`] — if the `HuggingFace` API or download fails (includes auth failures).
/// * [`FetchError::RepoNotFound`] — if the repository does not exist.
pub async fn download_with_config(
    repo_id: String,
    config: &FetchConfig,
) -> Result<DownloadOutcome<PathBuf>, FetchError> {
    // BORROW: explicit .as_str() instead of Deref coercion
    preflight_gated_check(repo_id.as_str(), config).await?;

    // BORROW: explicit .as_str() instead of Deref coercion
    let repo = build_model_repo(repo_id.as_str(), config)?;
    download::download_all_files(repo, repo_id, Some(config)).await
}

/// Blocking version of [`download()`] for non-async callers.
///
/// Creates a Tokio runtime internally. Do not call from within
/// an existing async context (use [`download()`] instead).
///
/// # Errors
///
/// Same as [`download()`].
pub fn download_blocking(repo_id: String) -> Result<DownloadOutcome<PathBuf>, FetchError> {
    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;
    rt.block_on(download(repo_id))
}

/// Blocking version of [`download_with_config()`] for non-async callers.
///
/// Creates a Tokio runtime internally. Do not call from within
/// an existing async context (use [`download_with_config()`] instead).
///
/// # Errors
///
/// Same as [`download_with_config()`].
pub fn download_with_config_blocking(
    repo_id: String,
    config: &FetchConfig,
) -> Result<DownloadOutcome<PathBuf>, FetchError> {
    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;
    rt.block_on(download_with_config(repo_id, config))
}

/// Downloads all files from a `HuggingFace` model repository and returns
/// a filename → path map.
///
/// Each key is the relative filename within the repository (e.g.,
/// `"config.json"`, `"model.safetensors"`), and each value is the
/// absolute local path to the downloaded file.
///
/// Uses the same high-throughput defaults as [`download()`]: auto-tuned
/// concurrency and chunked multi-connection downloads for large files.
///
/// For filtering, progress, and other options, use
/// [`download_files_with_config()`].
///
/// # Arguments
///
/// * `repo_id` — The repository identifier (e.g., `"google/gemma-2-2b-it"`).
///
/// # Errors
///
/// * [`FetchError::Api`] — if the `HuggingFace` API or download fails (includes auth failures).
/// * [`FetchError::RepoNotFound`] — if the repository does not exist.
/// * [`FetchError::InvalidPattern`] — if the default config fails to build (should not happen).
pub async fn download_files(
    repo_id: String,
) -> Result<DownloadOutcome<HashMap<String, PathBuf>>, FetchError> {
    let config = FetchConfig::builder().build()?;
    download_files_with_config(repo_id, &config).await
}

/// Downloads files from a `HuggingFace` model repository using the given
/// configuration and returns a filename → path map.
///
/// Each key is the relative filename within the repository (e.g.,
/// `"config.json"`, `"model.safetensors"`), and each value is the
/// absolute local path to the downloaded file.
///
/// # Arguments
///
/// * `repo_id` — The repository identifier (e.g., `"google/gemma-2-2b-it"`).
/// * `config` — Download configuration (see [`FetchConfig::builder()`]).
///
/// # Errors
///
/// * [`FetchError::Auth`] — if the repository is gated and access is denied (no token, invalid token, or license not accepted).
/// * [`FetchError::Api`] — if the `HuggingFace` API or download fails (includes auth failures).
/// * [`FetchError::RepoNotFound`] — if the repository does not exist.
pub async fn download_files_with_config(
    repo_id: String,
    config: &FetchConfig,
) -> Result<DownloadOutcome<HashMap<String, PathBuf>>, FetchError> {
    // BORROW: explicit .as_str() instead of Deref coercion
    preflight_gated_check(repo_id.as_str(), config).await?;

    // BORROW: explicit .as_str() instead of Deref coercion
    let repo = build_model_repo(repo_id.as_str(), config)?;
    download::download_all_files_map(repo, repo_id, Some(config)).await
}

/// Blocking version of [`download_files()`] for non-async callers.
///
/// Creates a Tokio runtime internally. Do not call from within
/// an existing async context (use [`download_files()`] instead).
///
/// # Errors
///
/// Same as [`download_files()`].
pub fn download_files_blocking(
    repo_id: String,
) -> Result<DownloadOutcome<HashMap<String, PathBuf>>, FetchError> {
    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;
    rt.block_on(download_files(repo_id))
}

/// Downloads a single file from a `HuggingFace` model repository.
///
/// Returns the local cache path. If the file is already cached (and
/// checksums match when `verify_checksums` is enabled), the download
/// is skipped and the cached path is returned immediately.
///
/// Files at or above [`FetchConfig`]'s `chunk_threshold` (auto-tuned by
/// the download plan optimizer, or 100 MiB fallback) are downloaded using
/// multiple parallel HTTP Range connections (`connections_per_file`,
/// auto-tuned or 8 fallback). Smaller files use a single connection.
///
/// # Arguments
///
/// * `repo_id` — Repository identifier (e.g., `"mntss/clt-gemma-2-2b-426k"`).
/// * `filename` — Exact filename within the repository (e.g., `"W_enc_5.safetensors"`).
/// * `config` — Shared configuration for auth, progress, checksums, retries, and chunking.
///
/// # Errors
///
/// * [`FetchError::Auth`] — if the repository is gated and access is denied (no token, invalid token, or license not accepted).
/// * [`FetchError::Http`] — if the file does not exist in the repository.
/// * [`FetchError::Api`] — on download failure (after retries).
/// * [`FetchError::Checksum`] — if verification is enabled and fails.
pub async fn download_file(
    repo_id: String,
    filename: &str,
    config: &FetchConfig,
) -> Result<DownloadOutcome<PathBuf>, FetchError> {
    // BORROW: explicit .as_str() instead of Deref coercion
    preflight_gated_check(repo_id.as_str(), config).await?;

    // BORROW: explicit .as_str() instead of Deref coercion
    let repo = build_model_repo(repo_id.as_str(), config)?;
    download::download_file_by_name(repo, repo_id, filename, config).await
}

/// Blocking version of [`download_file()`] for non-async callers.
///
/// Creates a Tokio runtime internally. Do not call from within
/// an existing async context (use [`download_file()`] instead).
///
/// # Errors
///
/// Same as [`download_file()`].
pub fn download_file_blocking(
    repo_id: String,
    filename: &str,
    config: &FetchConfig,
) -> Result<DownloadOutcome<PathBuf>, FetchError> {
    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;
    rt.block_on(download_file(repo_id, filename, config))
}

/// Blocking version of [`download_files_with_config()`] for non-async callers.
///
/// Creates a Tokio runtime internally. Do not call from within
/// an existing async context (use [`download_files_with_config()`] instead).
///
/// # Errors
///
/// Same as [`download_files_with_config()`].
pub fn download_files_with_config_blocking(
    repo_id: String,
    config: &FetchConfig,
) -> Result<DownloadOutcome<HashMap<String, PathBuf>>, FetchError> {
    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;
    rt.block_on(download_files_with_config(repo_id, config))
}

/// Downloads files according to an existing [`DownloadPlan`].
///
/// A plan with nothing left to download returns at once. Otherwise this is
/// [`download_with_config()`]: `config`, not the plan, decides which files are
/// fetched, so give it the filters the plan was made with.
///
/// [`DownloadPlan::recommended_config()`] has no filters and fetches the
/// whole repository, files the plan leaves out included. Add yours through
/// [`DownloadPlan::recommended_config_builder()`].
///
/// # Errors
///
/// Returns [`FetchError::Io`] if the cache directory cannot be resolved.
/// Same error conditions as [`download_with_config()`] for the download itself.
pub async fn download_with_plan(
    plan: &DownloadPlan,
    config: &FetchConfig,
) -> Result<DownloadOutcome<PathBuf>, FetchError> {
    if plan.fully_cached() {
        // Resolve snapshot path from cache and return immediately.
        let cache_dir = config
            .output_dir
            .clone()
            .map_or_else(cache::hf_cache_dir, Ok)?;
        let repo_dir = cache_layout::repo_dir(&cache_dir, plan.repo_id.as_str());
        let snapshot_dir = cache_layout::snapshot_dir(&repo_dir, plan.revision.as_str());
        return Ok(DownloadOutcome::Cached(snapshot_dir));
    }

    // Delegate to the standard download path which will re-check cache
    // internally. The plan's value is the dry-run preview and the
    // recommended config computed by the caller.
    // BORROW: explicit .clone() for owned String argument
    download_with_config(plan.repo_id.clone(), config).await
}

/// Blocking version of [`download_with_plan()`] for non-async callers.
///
/// Creates a Tokio runtime internally. Do not call from within
/// an existing async context (use [`download_with_plan()`] instead).
///
/// # Errors
///
/// Same as [`download_with_plan()`].
pub fn download_with_plan_blocking(
    plan: &DownloadPlan,
    config: &FetchConfig,
) -> Result<DownloadOutcome<PathBuf>, FetchError> {
    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;
    rt.block_on(download_with_plan(plan, config))
}
