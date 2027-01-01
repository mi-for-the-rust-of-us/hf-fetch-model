// SPDX-License-Identifier: MIT OR Apache-2.0

//! Download orchestration for `HuggingFace` model repositories.
//!
//! This module coordinates the download of all files in a model
//! repository using `hf-hub`'s high-throughput mode, with concurrent
//! file downloads, filtering, progress reporting, retry, checksum
//! verification, and timeouts.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::checksum;
use crate::chunked;
use crate::config::{FetchConfig, ProgressCallback};
use crate::error::{FetchError, FileFailure};
use crate::progress;
use crate::repo::{self, ModelRepo, RepoFile};
use crate::retry::{self, RetryPolicy};

/// Default timeout per file when no config is provided (5 minutes).
const DEFAULT_TIMEOUT_PER_FILE: Duration = Duration::from_secs(300);

// ---------------------------------------------------------------------------
// DownloadOutcome — cache vs network result indicator
// ---------------------------------------------------------------------------

/// Indicates whether files were resolved from local cache or freshly downloaded.
///
/// Wraps the result value (a path or file map) so callers can distinguish
/// between a cache hit (zero network requests) and a network download.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum DownloadOutcome<T> {
    /// All requested files were found in the local cache (no network requests).
    Cached(T),
    /// Files were downloaded from the network (or a mix of cache and network).
    Downloaded(T),
}

impl<T> DownloadOutcome<T> {
    /// Returns the inner value regardless of cache/download origin.
    #[must_use]
    pub fn into_inner(self) -> T {
        match self {
            Self::Cached(v) | Self::Downloaded(v) => v,
        }
    }

    /// Returns `true` if the result came entirely from local cache.
    #[must_use]
    pub fn is_cached(&self) -> bool {
        matches!(self, Self::Cached(_))
    }

    /// Returns a reference to the inner value.
    #[must_use]
    pub fn inner(&self) -> &T {
        match self {
            Self::Cached(v) | Self::Downloaded(v) => v,
        }
    }
}

// ---------------------------------------------------------------------------
// DownloadSettings — resolved config parameters
// ---------------------------------------------------------------------------

/// Resolved download parameters extracted from [`FetchConfig`].
///
/// Groups all config-derived values controlling download behavior,
/// avoiding repetitive option unpacking in the download pipeline.
#[derive(Clone)]
struct DownloadSettings {
    /// Retry policy for transient failures.
    retry_policy: RetryPolicy,
    /// Per-file timeout.
    timeout_per_file: Duration,
    /// Overall timeout for the entire batch.
    timeout_total: Option<Duration>,
    /// Maximum concurrent downloads.
    concurrency: usize,
    /// Connections per chunked download.
    connections_per_file: usize,
    /// File size threshold for multi-connection chunked downloads.
    chunk_threshold: u64,
    /// Whether to verify SHA256 checksums after download.
    verify_checksums: bool,
}

impl DownloadSettings {
    /// Builds settings from optional config, using sensible defaults.
    fn from_config(config: Option<&FetchConfig>) -> Self {
        Self {
            retry_policy: RetryPolicy {
                max_retries: config.map_or(3, |c| c.max_retries),
                ..RetryPolicy::default()
            },
            timeout_per_file: config
                .and_then(|c| c.timeout_per_file)
                .unwrap_or(DEFAULT_TIMEOUT_PER_FILE),
            timeout_total: config.and_then(|c| c.timeout_total),
            concurrency: config.map_or(4, |c| c.concurrency).max(1),
            connections_per_file: config.map_or(8, |c| c.connections_per_file),
            chunk_threshold: config.map_or(u64::MAX, |c| c.chunk_threshold),
            verify_checksums: config.is_some_and(|c| c.verify_checksums),
        }
    }
}

// ---------------------------------------------------------------------------
// Public download entry points
// ---------------------------------------------------------------------------

/// Downloads all files from a repository and returns the cache directory.
///
/// Each file is downloaded via `hf-hub`'s `.get()` method, which respects
/// the `HuggingFace` cache layout (`~/.cache/huggingface/hub/`).
///
/// - **Concurrency**: downloads up to `concurrency` files in parallel (auto-tuned by the plan optimizer, or 4 fallback).
/// - **Resume**: `hf-hub` skips already-cached files automatically.
/// - **Retry**: transient failures are retried with exponential backoff + jitter.
/// - **Checksum**: SHA256 verification against `HuggingFace` LFS metadata.
/// - **Timeout**: per-file and overall time limits.
/// - **Structured errors**: partial failures reported via [`FetchError::PartialDownload`].
///
/// # Errors
///
/// Returns [`FetchError::PartialDownload`] if some files fail and others succeed.
/// Returns [`FetchError::Api`] if the file listing fails.
/// Returns [`FetchError::RepoNotFound`] if the repository does not exist.
/// Returns [`FetchError::NoFilesMatched`] if the repository is empty or all files were filtered out.
/// Returns [`FetchError::Timeout`] if the overall timeout is exceeded.
pub async fn download_all_files(
    repo: ModelRepo,
    repo_id: String,
    config: Option<&FetchConfig>,
) -> Result<DownloadOutcome<PathBuf>, FetchError> {
    // BORROW: clone before move into download_all_files_map for error context
    let repo_id_for_error = repo_id.clone();
    let outcome = download_all_files_map(repo, repo_id, config).await?;
    let was_cached = outcome.is_cached();

    // Extract the snapshot directory from any downloaded file path.
    // All files in a repo share the same snapshot directory.
    // hf-hub cache layout: .cache/huggingface/hub/models--org--name/snapshots/<sha>/<relative_path>
    let file_map = outcome.into_inner();
    let (filename, path) =
        file_map
            .into_iter()
            .next()
            .ok_or_else(|| FetchError::NoFilesMatched {
                repo_id: repo_id_for_error,
            })?;

    let root = snapshot_root(&filename, &path);
    if was_cached {
        Ok(DownloadOutcome::Cached(root))
    } else {
        Ok(DownloadOutcome::Downloaded(root))
    }
}

/// Downloads all files from a repository and returns a filename → path map.
///
/// Each key is the relative filename within the repository (e.g.,
/// `"config.json"`, `"model.safetensors"`), and each value is the
/// absolute local path to the downloaded file.
///
/// # Errors
///
/// Returns [`FetchError::PartialDownload`] if some files fail and others succeed.
/// Returns [`FetchError::Api`] if the file listing fails.
/// Returns [`FetchError::RepoNotFound`] if the repository does not exist.
/// Returns [`FetchError::NoFilesMatched`] if the repository is empty or all files were filtered out.
/// Returns [`FetchError::Timeout`] if the overall timeout is exceeded.
// EXPLICIT: orchestrates client setup, file listing, filtering, retry-policy
// construction, concurrent downloads via JoinSet, and result aggregation into
// a (filename → path) map. Sequential composition; splitting fragments the
// pipeline.
#[allow(clippy::too_many_lines)]
pub async fn download_all_files_map(
    repo: ModelRepo,
    repo_id: String,
    config: Option<&FetchConfig>,
) -> Result<DownloadOutcome<HashMap<String, PathBuf>>, FetchError> {
    let overall_start = tokio::time::Instant::now();

    // List files from the network first. Until v0.9.8 we tried a "no
    // network" cache fast-path before this listing, but that path scanned
    // the snapshot directory and applied the user's filter to whatever
    // happened to be on disk — so a snapshot containing only `config.json`
    // + `tokenizer.json` (both matching `--preset safetensors`'s `*.json`
    // clause) was incorrectly reported as fully cached even with
    // `model.safetensors` absent. The only way to know whether the cache
    // is complete *for this filter* is to compare against the remote
    // listing, which is one cheap HTTP call.
    tracing::debug!(repo_id = %repo_id, "listing repository files");
    // BORROW: explicit .clone() for the owned repo id the listing takes
    let all_files = repo::list_repo_files(&repo, repo_id.clone()).await?;
    let files = match config {
        // BORROW: explicit .as_str() instead of Deref coercion
        Some(config) => files_to_fetch(repo_id.as_str(), all_files, config).await?,
        None => all_files,
    };

    // Every selected name is joined to `snapshots/{commit}/` below, first by
    // the cache fast-path and then by the download itself, so the whole
    // download is refused before any of them becomes a path.
    for file in &files {
        // BORROW: explicit .as_str() instead of Deref coercion
        crate::cache_layout::ensure_safe_repo_filename(file.filename.as_str())?;
    }

    // Cache fast-path: every filtered remote file must exist on disk in
    // the snapshot directory. Returns `None` if any single file is
    // missing — partial caches fall through to the regular download
    // pipeline, which then fetches only the missing files (or all of
    // them, depending on which `dispatch_download` paths trigger).
    if let Some(file_map) =
        try_resolve_filtered_from_cache(config, repo_id.as_str(), files.as_slice()).await?
    {
        return Ok(DownloadOutcome::Cached(file_map));
    }

    // Build download settings and shared HTTP client.
    let mut settings = DownloadSettings::from_config(config);
    let on_progress = config.and_then(|c| c.on_progress.clone());
    let token_ref = config.and_then(|c| c.token.as_deref());
    let http_client = Arc::new(chunked::build_client(token_ref)?);

    // Fetch metadata using the shared client.
    let metadata_map = fetch_metadata_if_needed(
        config,
        repo_id.as_str(),
        settings.verify_checksums,
        settings.chunk_threshold,
        &http_client,
    )
    .await;

    // Build remaining shared state, reusing the HTTP client.
    let (chunked_client, cache_dir, repo_folder, revision, token) =
        build_shared_state(config, repo_id.as_str(), &settings, &http_client)?;

    // Implicit plan optimization: compute a lightweight plan from the
    // already-fetched metadata and merge recommended settings into any
    // fields the user did not explicitly set.
    merge_plan_recommended(
        &mut settings,
        config,
        &files,
        &metadata_map,
        &cache_dir,
        &repo_folder,
        &revision,
    );

    let total = files.len();
    tracing::debug!(
        total_files = total,
        concurrency = settings.concurrency,
        "download settings (after plan optimization)"
    );

    // Check available disk space before starting downloads.
    check_disk_space(
        &cache_dir,
        &files,
        &metadata_map,
        repo_folder.as_str(),
        revision.as_str(),
    );

    // Spawn concurrent download tasks.
    let repo = Arc::new(repo);
    let metadata_map = Arc::new(metadata_map);
    let semaphore = Arc::new(Semaphore::new(settings.concurrency));
    let completed = Arc::new(AtomicUsize::new(0));
    let mut join_set = JoinSet::new();

    // Absolute wall-clock deadline for the whole batch. Files spawn over time
    // (concurrency-limited), so each in-flight download is bounded by the
    // shared deadline rather than a fresh per-file copy of the budget — a file
    // spawned late gets only the remaining time. Without this the total budget
    // was merely a between-files check, letting a single dominant file run for
    // up to `timeout_per_file`. Both values are `Copy`, captured per task.
    let total_deadline = settings.timeout_total.map(|limit| overall_start + limit);
    let total_timeout_secs = settings.timeout_total.map_or(0, |d| d.as_secs());

    for file in files {
        if let Some(total_limit) = settings.timeout_total
            && overall_start.elapsed() >= total_limit
        {
            join_set.abort_all();
            return Err(FetchError::Timeout {
                filename: file.filename,
                seconds: total_limit.as_secs(),
            });
        }

        let permit = Arc::clone(&semaphore)
            .acquire_owned()
            .await
            .map_err(|e| FetchError::Http(e.to_string()))?;

        let task_repo = Arc::clone(&repo);
        let task_meta = Arc::clone(&metadata_map);
        let task_chunked_client = chunked_client.clone();
        let task_http_client = Arc::clone(&http_client);
        let task_cache_dir = cache_dir.clone();
        let task_repo_folder = Arc::clone(&repo_folder);
        let task_revision = Arc::clone(&revision);
        // BORROW: explicit .clone() for repo_id
        let task_repo_id = repo_id.clone();
        let task_token = Arc::clone(&token);
        let task_settings = settings.clone();
        let task_on_progress = on_progress.clone();
        let task_completed = Arc::clone(&completed);

        join_set.spawn(async move {
            let download_fut = dispatch_download(
                &task_repo,
                &file,
                &task_meta,
                task_chunked_client.as_deref(),
                &task_http_client,
                &task_cache_dir,
                &task_repo_folder,
                &task_revision,
                task_repo_id.as_str(),
                (*task_token).clone(),
                &task_settings,
                task_on_progress,
                total.saturating_sub(task_completed.load(Ordering::Relaxed) + 1),
            );
            // Bound the in-flight download by the shared batch deadline, so the
            // total budget caps work mid-file, not only at file boundaries.
            let result = match total_deadline {
                Some(deadline) => tokio::time::timeout_at(deadline, download_fut)
                    .await
                    .unwrap_or_else(|_elapsed| {
                        Err(FetchError::Timeout {
                            // BORROW: explicit .clone() for owned String
                            filename: file.filename.clone(),
                            seconds: total_timeout_secs,
                        })
                    }),
                // EXPLICIT: no overall budget — per-file timeout governs alone
                None => download_fut.await,
            };
            // Outside the deadline above: see `finish_fetch`.
            let result = match result {
                Ok(fetched) => Ok(finish_fetch(
                    fetched,
                    &file,
                    &task_meta,
                    &task_cache_dir,
                    task_repo_id.as_str(),
                )
                .await),
                Err(e) => Err(e),
            };
            drop(permit);
            (file, result)
        });
    }

    // Collect results and check for failures.
    let (file_map, failures) = collect_results(
        &mut join_set,
        settings.timeout_total,
        overall_start,
        on_progress.as_ref(),
        total,
        &completed,
    )
    .await?;

    let file_map = validate_download_results(file_map, failures, repo_id.as_str())?;
    tracing::debug!(files_downloaded = file_map.len(), "download complete");
    Ok(DownloadOutcome::Downloaded(file_map))
}

/// The files of a listing to download under `config`, which logs those left
/// out because a loader would not fetch them.
///
/// The plain listing has no sizes, so a second one is requested in the rare
/// case where a size decides: a file named like a second copy of the weights.
///
/// # Errors
///
/// As [`crate::plan::choose_files`].
async fn files_to_fetch(
    repo_id: &str,
    listed: Vec<RepoFile>,
    config: &FetchConfig,
) -> Result<Vec<RepoFile>, FetchError> {
    // BORROW: explicit .as_str() instead of Deref coercion
    let names = listed.iter().map(|f| f.filename.as_str());
    let listed = if config.follow_loader && crate::select::sizes_needed(names) {
        let client = chunked::build_client(config.token())?;
        repo::list_repo_files_with_metadata(repo_id, config.token(), config.revision(), &client)
            .await?
    } else {
        listed
    };
    let chosen = crate::plan::choose_files(repo_id, listed, config).await?;
    if let Some(reason) = chosen.pipeline_unread {
        tracing::warn!(repo_id, %reason, "model_index.json could not be read; not treated as a pipeline");
    }
    for file in &chosen.left_out {
        tracing::debug!(filename = %file.filename, reason = ?file.reason, "left out");
    }
    for folder in &chosen.variant_missing {
        tracing::debug!(%folder, "no file of the variant asked for; using the others");
    }
    Ok(chosen.files)
}

// ---------------------------------------------------------------------------
// Single-file download methods
// ---------------------------------------------------------------------------

/// Downloads a single file with retry and timeout, then optionally verifies its checksum.
async fn download_single_file(
    repo: &ModelRepo,
    file: &RepoFile,
    metadata_map: &HashMap<String, RepoFile>,
    verify_checksums: bool,
    retry_policy: &RetryPolicy,
    timeout: Duration,
) -> Result<PathBuf, FetchError> {
    // BORROW: explicit .clone() for owned String in closure
    let filename = file.filename.clone();

    // Download with retry.
    let path = retry::retry_async(retry_policy, retry::is_retryable, || {
        let fname = filename.clone();
        let timeout_dur = timeout;
        async move {
            // BORROW: explicit .as_str() instead of Deref coercion
            let download_fut = repo.download_file(fname.as_str());
            tokio::time::timeout(timeout_dur, download_fut)
                .await
                .map_err(|_elapsed| FetchError::Timeout {
                    filename: fname.clone(),
                    seconds: timeout_dur.as_secs(),
                })?
        }
    })
    .await?;

    // Verify SHA256 if enabled and metadata is available.
    // BORROW: explicit .as_str() instead of Deref coercion
    if verify_checksums
        && let Some(meta) = metadata_map.get(file.filename.as_str())
        && let Some(ref expected_sha) = meta.sha256
    {
        checksum::verify_sha256(&path, file.filename.as_str(), expected_sha.as_str()).await?;
    }

    Ok(path)
}

/// Downloads a large file using multi-connection chunked download with retry and checksum.
///
/// Every chunk request re-resolves through the `HF` `/resolve` URL and
/// follows the redirect to a freshly-signed CDN URL (required by Xet-backed
/// repos, whose signatures are bound to the exact `Range` header that
/// minted them — see `RangeInfo::resolve_url`), so no signed-URL expiry
/// management is needed regardless of download duration.
#[allow(clippy::too_many_arguments)]
async fn download_single_file_chunked(
    client: &reqwest::Client,
    file: &RepoFile,
    cache_dir: &std::path::Path,
    repo_folder: &str,
    revision: &str,
    repo_id: &str,
    token: Option<String>,
    metadata_map: &HashMap<String, RepoFile>,
    verify_checksums: bool,
    retry_policy: &RetryPolicy,
    connections: usize,
    // TRAIT_OBJECT: heterogeneous progress handlers from different callers
    on_progress: Option<ProgressCallback>,
    files_remaining: usize,
) -> Result<PathBuf, FetchError> {
    // Probe for Range support.
    // BORROW: explicit .as_str() for URL construction
    let url = chunked::build_download_url(repo_id, revision, file.filename.as_str());
    let range_info = chunked::probe_range_support(client.clone(), url, token).await?;

    let Some(range_info) = range_info else {
        // Range not supported — this shouldn't happen for LFS files, but fall back
        // gracefully. Return an error that will be caught and retried via the standard path.
        return Err(FetchError::ChunkedDownload {
            // BORROW: explicit .clone() for owned String
            filename: file.filename.clone(),
            reason: String::from("server does not support Range requests"),
        });
    };

    // No signed-URL expiry management is needed here: every chunk request
    // re-resolves through the `/resolve` URL and follows the redirect to a
    // freshly-signed CDN URL (see `RangeInfo::resolve_url`), so each request
    // carries its own new signature regardless of download duration.

    let path = chunked::download_chunked(
        client.clone(),
        range_info,
        // BORROW: explicit .to_path_buf() for owned PathBuf
        cache_dir.to_path_buf(),
        // BORROW: explicit .to_owned() for owned String
        repo_folder.to_owned(),
        // BORROW: explicit .to_owned() for owned String
        revision.to_owned(),
        // BORROW: explicit .clone() for owned String
        file.filename.clone(),
        connections,
        retry_policy.clone(),
        on_progress,
        files_remaining,
    )
    .await?;

    // Verify SHA256 if enabled and metadata is available.
    // BORROW: explicit .as_str() instead of Deref coercion
    if verify_checksums
        && let Some(meta) = metadata_map.get(file.filename.as_str())
        && let Some(ref expected_sha) = meta.sha256
    {
        checksum::verify_sha256(&path, file.filename.as_str(), expected_sha.as_str()).await?;
    }

    Ok(path)
}

/// Downloads a single named file from a repository and returns its cache path.
///
/// This is the single-file counterpart to [`download_all_files_map()`]. It reuses
/// the same download pipeline (chunked or standard, retry, checksum, 416 fallback)
/// via [`dispatch_download()`].
///
/// # Errors
///
/// Returns [`FetchError::Http`] if the file does not exist in the repository.
/// Returns [`FetchError::Api`] on download failure (after retries).
/// Returns [`FetchError::Checksum`] if verification is enabled and fails.
pub(crate) async fn download_file_by_name(
    repo: ModelRepo,
    repo_id: String,
    filename: &str,
    config: &FetchConfig,
) -> Result<DownloadOutcome<PathBuf>, FetchError> {
    // The name is joined to the snapshot directory below, so refuse it first.
    crate::cache_layout::ensure_safe_repo_filename(filename)?;

    // Check local cache first — return immediately if the file is present.
    let cache_dir = config
        .output_dir
        .clone()
        .map_or_else(crate::cache::hf_cache_dir, Ok)?;
    // BORROW: explicit .as_str() instead of Deref coercion
    let repo_folder = crate::cache_layout::repo_folder_name(repo_id.as_str());
    let revision_str = config.revision.as_deref().unwrap_or("main");
    if let Some(cached) =
        resolve_cached_file(&cache_dir, repo_folder.as_str(), revision_str, filename)
    {
        return Ok(DownloadOutcome::Cached(cached));
    }

    let settings = DownloadSettings::from_config(Some(config));
    // BORROW: explicit .clone() for Arc-wrapped callback
    let on_progress = config.on_progress.clone();
    let http_client = chunked::build_client(config.token.as_deref())?;

    let metadata_map = fetch_metadata_if_needed(
        Some(config),
        repo_id.as_str(),
        settings.verify_checksums,
        settings.chunk_threshold,
        &http_client,
    )
    .await;

    // Check disk space for the single file.
    if let Some(size) = metadata_map.get(filename).and_then(|m| m.size) {
        let single_file = RepoFile {
            filename: filename.to_owned(),
            size: Some(size),
            sha256: None,
        };
        check_disk_space(
            &cache_dir,
            &[single_file],
            &metadata_map,
            repo_folder.as_str(),
            revision_str,
        );
    }

    // Build a RepoFile for this filename from metadata (or with no metadata).
    let file_meta = metadata_map.get(filename);
    // BORROW: explicit .to_owned()/.clone() for owned String fields
    let file = RepoFile {
        filename: filename.to_owned(),
        size: file_meta.and_then(|m| m.size),
        sha256: file_meta.and_then(|m| m.sha256.clone()),
    };

    // Reuse the `http_client` built at the top of this function (used for the
    // metadata fetch) for chunked downloads and the 416 fallback — the
    // connection pool and TLS session established during metadata fetch are
    // preserved, avoiding a redundant handshake.
    //
    // Reuse cache_dir and repo_folder resolved above for the cache check.
    // BORROW: explicit .to_owned() for &str → owned String
    let revision = revision_str.to_owned();

    let chunked_client = if settings.chunk_threshold < u64::MAX {
        Some(&http_client)
    } else {
        None
    };

    let download_fut = dispatch_download(
        &repo,
        &file,
        &metadata_map,
        chunked_client,
        &http_client,
        &cache_dir,
        // BORROW: explicit .as_str() for String → &str conversions
        repo_folder.as_str(),
        revision.as_str(),
        repo_id.as_str(),
        // BORROW: explicit .clone() for owned Option<String>
        config.token.clone(),
        &settings,
        on_progress.clone(),
        0, // files_remaining: only one file
    );

    // Bound the single in-flight file by the overall budget too. Without this
    // wrapper `download-file` honored only `timeout_per_file` (default 300 s),
    // so `--timeout-total-secs 3` was silently ignored on a long single file.
    let result = bound_by_total_timeout(download_fut, settings.timeout_total, filename).await;

    // Outside the budget above: see `finish_fetch`.
    // BORROW: explicit .as_str() for String → &str conversion
    let path = finish_fetch(result?, &file, &metadata_map, &cache_dir, repo_id.as_str()).await;

    // Report progress for the completed file.
    if let Some(ref cb) = on_progress {
        let file_size = tokio::fs::metadata(&path).await.map_or(0, |m| m.len());
        let event = progress::completed_event(filename, file_size, 0);
        cb(&event);
    }

    Ok(DownloadOutcome::Downloaded(path))
}

/// Bounds an in-flight download future by the overall `timeout_total` budget.
///
/// `timeout_per_file` already caps how long any single file may take, but it
/// is a per-file ceiling: a long single file (the whole of `download-file`,
/// or the dominant file in a batch) could run for up to `timeout_per_file`
/// regardless of a much shorter `--timeout-total-secs`. This wraps the
/// download in a wall-clock deadline so the total budget is a hard cap on
/// in-flight work, not merely a between-files check. A `None` budget leaves
/// the future unbounded (per-file timeout still applies inside).
///
/// # Errors
///
/// Returns [`FetchError::Timeout`] if the budget elapses before the download
/// completes, or whatever error the download itself produced.
async fn bound_by_total_timeout<T>(
    download_fut: impl std::future::Future<Output = Result<T, FetchError>>,
    timeout_total: Option<Duration>,
    filename: &str,
) -> Result<T, FetchError> {
    match timeout_total {
        Some(limit) => tokio::time::timeout(limit, download_fut)
            .await
            .unwrap_or_else(|_elapsed| {
                Err(FetchError::Timeout {
                    // BORROW: explicit .to_owned() for &str → owned String
                    filename: filename.to_owned(),
                    seconds: limit.as_secs(),
                })
            }),
        // EXPLICIT: no overall budget set — per-file timeout governs alone
        None => download_fut.await,
    }
}

// ---------------------------------------------------------------------------
// Shared download helpers (factored from download_all_files_map and
// download_file_by_name to eliminate duplication)
// ---------------------------------------------------------------------------

/// Builds the shared `Arc`-wrapped state needed for concurrent downloads.
///
/// Accepts a pre-built HTTP client to reuse TCP/TLS connections from earlier
/// metadata requests. Returns `(chunked_client, cache_dir, repo_folder, revision, token)`.
///
/// # Errors
///
/// Returns [`FetchError::Io`] if the cache directory cannot be resolved.
#[allow(clippy::type_complexity)]
fn build_shared_state(
    config: Option<&FetchConfig>,
    repo_id: &str,
    settings: &DownloadSettings,
    http_client: &Arc<reqwest::Client>,
) -> Result<
    (
        Option<Arc<reqwest::Client>>,
        Arc<PathBuf>,
        Arc<String>,
        Arc<String>,
        Arc<Option<String>>,
    ),
    FetchError,
> {
    let chunked_client = if settings.chunk_threshold < u64::MAX {
        Some(Arc::clone(http_client))
    } else {
        None
    };

    let cache_dir = Arc::new(
        config
            .and_then(|c| c.output_dir.clone())
            .map_or_else(crate::cache::hf_cache_dir, Ok)?,
    );
    // BORROW: explicit .as_str() instead of Deref coercion
    let repo_folder = Arc::new(crate::cache_layout::repo_folder_name(repo_id));
    let revision = Arc::new(
        config
            .and_then(|c| c.revision.clone())
            .unwrap_or_else(|| String::from("main")),
    );
    let token = Arc::new(config.and_then(|c| c.token.clone()));

    Ok((chunked_client, cache_dir, repo_folder, revision, token))
}

/// Downloads a single file, choosing the best method and applying fallbacks.
///
/// This is the core download logic shared by [`download_all_files_map()`]
/// (batch) and [`download_file_by_name()`] (single-file). It:
///
/// 1. Returns immediately if the file exists in the local cache
/// 2. Chooses chunked (multi-connection) or single-connection download
/// 3. Falls back to direct HTTP GET on HTTP 416 Range Not Satisfiable
/// 4. Logs the result with timing and throughput
///
/// The callers then pass the result to [`finish_fetch`], outside their
/// timeouts.
#[allow(clippy::too_many_arguments)]
async fn dispatch_download(
    repo: &ModelRepo,
    file: &RepoFile,
    metadata_map: &HashMap<String, RepoFile>,
    chunked_client: Option<&reqwest::Client>,
    http_client: &reqwest::Client,
    cache_dir: &std::path::Path,
    repo_folder: &str,
    revision: &str,
    repo_id: &str,
    token: Option<String>,
    settings: &DownloadSettings,
    on_progress: Option<ProgressCallback>,
    files_remaining: usize,
) -> Result<Fetched, FetchError> {
    // Check local cache first — skip the network entirely if the file exists.
    if let Some(cached) =
        resolve_cached_file(cache_dir, repo_folder, revision, file.filename.as_str())
    {
        return Ok(Fetched {
            path: cached,
            fresh: false,
        });
    }

    let file_size = metadata_map
        .get(file.filename.as_str())
        .and_then(|m| m.size);
    let start = std::time::Instant::now();

    // Choose download method based on file size and chunked client availability.
    let result = if let (Some(size), Some(client)) = (file_size, chunked_client) {
        if size >= settings.chunk_threshold {
            tracing::debug!(
                filename = %file.filename,
                size_mib = size / 1_048_576,
                connections = settings.connections_per_file,
                "chunked download (multi-connection)"
            );
            let chunked_fut = download_single_file_chunked(
                client,
                file,
                cache_dir,
                repo_folder,
                revision,
                repo_id,
                token,
                metadata_map,
                settings.verify_checksums,
                &settings.retry_policy,
                settings.connections_per_file,
                on_progress,
                files_remaining,
            );
            tokio::time::timeout(settings.timeout_per_file, chunked_fut)
                .await
                .map_err(|_elapsed| FetchError::Timeout {
                    // BORROW: explicit .clone() for owned String
                    filename: file.filename.clone(),
                    seconds: settings.timeout_per_file.as_secs(),
                })?
        } else {
            tracing::debug!(
                filename = %file.filename,
                size_mib = size / 1_048_576,
                "single-connection download (below chunk threshold)"
            );
            download_single_file(
                repo,
                file,
                metadata_map,
                settings.verify_checksums,
                &settings.retry_policy,
                settings.timeout_per_file,
            )
            .await
        }
    } else {
        let reason = if file_size.is_none() {
            "file size unknown (metadata missing)"
        } else {
            "chunked downloads disabled"
        };
        tracing::debug!(
            filename = %file.filename,
            file_size = ?file_size,
            reason = reason,
            "single-connection download"
        );
        download_single_file(
            repo,
            file,
            metadata_map,
            settings.verify_checksums,
            &settings.retry_policy,
            settings.timeout_per_file,
        )
        .await
    };

    // Fall back to direct HTTP GET if hf-hub fails with 416 Range Not Satisfiable.
    // This happens for small git-stored files that don't support Range requests.
    let result = if is_range_not_satisfiable(&result) {
        chunked::download_direct(
            http_client,
            repo_id,
            revision,
            file.filename.as_str(),
            cache_dir,
        )
        .await
    } else {
        result
    };

    log_download_result(file.filename.as_str(), &result, file_size, start.elapsed());
    result.map(|path| Fetched { path, fresh: true })
}

/// What [`dispatch_download`] produced.
struct Fetched {
    /// The file's path in the snapshot.
    path: PathBuf,
    /// Whether this call fetched it from the network, rather than finding it
    /// already in the cache.
    fresh: bool,
}

/// Completes a file [`dispatch_download`] produced, and returns its path.
///
/// Prevention (v0.12.6, issue #21): `hf-hub` never tries a symlink on
/// Windows, so the pointer it has just written is a full copy of its blob.
/// For a file fetched by this call whose SHA-256 the listing names, the
/// pointer is linked to `blobs/<sha256>` when the two are byte-equal. The
/// callers run this after their timeouts and after the download is logged,
/// so the comparison neither turns a finished download into a timeout nor
/// counts toward its throughput. A file found in the cache is left alone:
/// relinking old copies on every run would re-read them, which is
/// `cache dedupe`'s job. A pointer the chunked path already linked is
/// recognised by identity, without a read.
async fn finish_fetch(
    fetched: Fetched,
    file: &RepoFile,
    metadata_map: &HashMap<String, RepoFile>,
    cache_dir: &std::path::Path,
    repo_id: &str,
) -> PathBuf {
    // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
    if fetched.fresh
        && let Some(sha256) = metadata_map
            .get(file.filename.as_str())
            .and_then(|m| m.sha256.as_deref())
    {
        link_pointer_to_blob(cache_dir, repo_id, sha256, &fetched.path).await;
    }
    fetched.path
}

/// Replaces a freshly downloaded pointer that is a copy of its blob with a
/// hard link to it, on a blocking thread: see
/// [`link_pointer_to_blob_blocking`]. Logs the outcome and never fails.
async fn link_pointer_to_blob(
    cache_dir: &std::path::Path,
    repo_id: &str,
    sha256: &str,
    pointer: &std::path::Path,
) {
    // BORROW: explicit .to_path_buf()/.to_owned() — owned values move into the blocking task
    let (cache_dir, repo_id, sha256, pointer_owned) = (
        cache_dir.to_path_buf(),
        repo_id.to_owned(),
        sha256.to_owned(),
        pointer.to_path_buf(),
    );
    let outcome = tokio::task::spawn_blocking(move || {
        link_pointer_to_blob_blocking(&cache_dir, &repo_id, &sha256, &pointer_owned)
    })
    .await;
    match outcome {
        Ok(Ok(Some(linked))) => {
            tracing::debug!(pointer = %pointer.display(), outcome = ?linked, "pointer is one file with its blob");
        }
        Ok(Ok(None)) => {} // EXPLICIT: nothing to link (a symlink already, no such blob, or other bytes)
        Ok(Err(e)) => {
            tracing::debug!(pointer = %pointer.display(), error = %e, "pointer left as a copy of its blob");
        }
        Err(e) => {
            tracing::debug!(pointer = %pointer.display(), error = %e, "linking task failed; pointer left as is");
        }
    }
}

/// The blocking core of [`link_pointer_to_blob`]: links `pointer` to
/// `blobs/<sha256>` in `repo_id`'s cache directory when the two hold the same
/// bytes (see `cache::link_copy_to_blob`, which compares them byte for byte
/// rather than trusting the name).
///
/// `Ok(None)` when `sha256` is not a plain name, the blob does not exist, or
/// there is nothing to link.
fn link_pointer_to_blob_blocking(
    cache_dir: &std::path::Path,
    repo_id: &str,
    sha256: &str,
    pointer: &std::path::Path,
) -> std::io::Result<Option<crate::cache::LinkOutcome>> {
    // The SHA-256 comes from the Hub's listing and names a path below.
    if !crate::cache_layout::is_safe_hub_name(sha256) {
        return Ok(None);
    }
    let repo_dir = crate::cache_layout::repo_dir(cache_dir, repo_id);
    let blob = crate::cache_layout::blob_path(&repo_dir, sha256);
    if !blob.is_file() {
        return Ok(None);
    }
    crate::cache::link_copy_to_blob(pointer, &blob)
}

/// Collects download task results into a file map and failure list.
///
/// Drains the [`JoinSet`], checking the overall timeout between results.
/// Reports per-file completion progress via the callback.
async fn collect_results(
    join_set: &mut JoinSet<(RepoFile, Result<PathBuf, FetchError>)>,
    timeout_total: Option<Duration>,
    overall_start: tokio::time::Instant,
    on_progress: Option<&ProgressCallback>,
    total: usize,
    completed: &Arc<AtomicUsize>,
) -> Result<(HashMap<String, PathBuf>, Vec<FileFailure>), FetchError> {
    let mut file_map: HashMap<String, PathBuf> = HashMap::with_capacity(total);
    let mut failures: Vec<FileFailure> = Vec::new();

    while let Some(join_result) = join_set.join_next().await {
        // Check overall timeout between result collections.
        if let Some(total_limit) = timeout_total
            && overall_start.elapsed() >= total_limit
        {
            join_set.abort_all();
            return Err(FetchError::Timeout {
                filename: String::from("(overall timeout exceeded)"),
                seconds: total_limit.as_secs(),
            });
        }

        let (file, download_result) =
            join_result.map_err(|e| FetchError::Http(format!("download task failed: {e}")))?;

        // Increment shared counter so in-flight tasks see updated remaining count.
        let completed_count = completed.fetch_add(1, Ordering::Relaxed) + 1;

        match download_result {
            Ok(path) => {
                // Report progress for completed file.
                let remaining = total.saturating_sub(completed_count);
                let file_size = tokio::fs::metadata(&path).await.map_or(0, |m| m.len());
                // BORROW: explicit .as_str() instead of Deref coercion
                let event = progress::completed_event(file.filename.as_str(), file_size, remaining);

                if let Some(cb) = on_progress {
                    cb(&event);
                }

                file_map.insert(file.filename, path);
            }
            Err(e) => {
                failures.push(FileFailure {
                    filename: file.filename,
                    reason: e.to_string(),
                    retryable: retry::is_retryable(&e),
                });
            }
        }
    }

    Ok((file_map, failures))
}

/// Checks download results for failures or empty file maps.
///
/// Returns the file map on success, or an appropriate error.
fn validate_download_results(
    file_map: HashMap<String, PathBuf>,
    failures: Vec<FileFailure>,
    repo_id: &str,
) -> Result<HashMap<String, PathBuf>, FetchError> {
    if !failures.is_empty() {
        let path = file_map
            .iter()
            .next()
            .map(|(filename, path)| snapshot_root(filename, path));
        return Err(FetchError::PartialDownload { path, failures });
    }
    if file_map.is_empty() {
        // BORROW: explicit .to_owned() for &str → owned String
        return Err(FetchError::NoFilesMatched {
            repo_id: repo_id.to_owned(),
        });
    }
    Ok(file_map)
}

/// Fetches extended file metadata if needed for checksums or chunked downloads.
///
/// Returns an empty map if neither checksums nor chunked downloads are enabled,
/// or if the metadata fetch fails (with a warning log).
async fn fetch_metadata_if_needed(
    config: Option<&FetchConfig>,
    repo_id: &str,
    verify_checksums: bool,
    chunk_threshold: u64,
    http_client: &reqwest::Client,
) -> HashMap<String, RepoFile> {
    let needs_metadata = verify_checksums || chunk_threshold < u64::MAX;
    if !needs_metadata {
        tracing::debug!("skipping metadata fetch (checksums disabled, chunk_threshold=MAX)");
        return HashMap::new();
    }

    tracing::debug!(
        "fetching extended metadata (checksums={verify_checksums}, chunk_threshold={chunk_threshold} bytes)"
    );
    match fetch_metadata_map(
        repo_id,
        config.and_then(|c| c.token.as_deref()),
        config.and_then(|c| c.revision.as_deref()),
        http_client,
    )
    .await
    {
        Ok(map) => {
            let with_size = map.values().filter(|f| f.size.is_some()).count();
            tracing::debug!(
                files_with_size = with_size,
                total_files = map.len(),
                "metadata fetch succeeded"
            );
            map
        }
        Err(e) => {
            tracing::warn!(
                error = %e,
                "metadata fetch failed; chunked downloads disabled for this run"
            );
            HashMap::new()
        }
    }
}

/// Logs the result of a file download with timing and throughput.
fn log_download_result(
    filename: &str,
    result: &Result<PathBuf, FetchError>,
    file_size: Option<u64>,
    elapsed: std::time::Duration,
) {
    match result {
        Ok(_) => {
            if let Some(size) = file_size {
                // CAST: u64 → f64, precision loss acceptable; value is a display-only throughput scalar
                #[allow(clippy::as_conversions, clippy::cast_precision_loss)]
                let mbps = (size as f64 * 8.0) / elapsed.as_secs_f64() / 1_000_000.0;
                tracing::debug!(
                    filename = %filename,
                    elapsed_secs = format_args!("{:.1}", elapsed.as_secs_f64()),
                    throughput_mbps = format_args!("{mbps:.1}"),
                    "download complete"
                );
            } else {
                tracing::debug!(
                    filename = %filename,
                    elapsed_secs = format_args!("{:.1}", elapsed.as_secs_f64()),
                    "download complete (size unknown)"
                );
            }
        }
        Err(e) => {
            tracing::debug!(
                filename = %filename,
                error = %e,
                "download failed"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

/// Checks available disk space before download.
///
/// Shows download size, available space, and projected remaining space.
/// Warns if space is tight (less than 10% margin) or insufficient.
fn check_disk_space(
    cache_dir: &std::path::Path,
    files: &[RepoFile],
    metadata_map: &HashMap<String, RepoFile>,
    repo_folder: &str,
    revision: &str,
) {
    use fs2::available_space;

    // Sum sizes of files that are NOT already cached.
    let mut download_bytes: u64 = 0;
    for file in files {
        // Skip files already in cache.
        if resolve_cached_file(cache_dir, repo_folder, revision, file.filename.as_str()).is_some() {
            continue;
        }
        // Use metadata size if available, otherwise the file's own size.
        let size = metadata_map
            .get(file.filename.as_str())
            .and_then(|m| m.size)
            .or(file.size)
            .unwrap_or(0);
        download_bytes = download_bytes.saturating_add(size);
    }

    if download_bytes == 0 {
        return;
    }

    let available = match available_space(cache_dir) {
        Ok(a) => a,
        Err(e) => {
            tracing::debug!(error = %e, "could not check available disk space");
            return;
        }
    };

    let after_available = available.saturating_sub(download_bytes);

    // CAST: u64 → f64, precision loss acceptable; display-only size scalars
    #[allow(clippy::cast_precision_loss, clippy::as_conversions)]
    let fmt_gib = |v: u64| -> String {
        let gib = v as f64 / (1024.0 * 1024.0 * 1024.0);
        format!("{gib:.2} GiB")
    };

    if available < download_bytes {
        eprintln!(
            "warning: insufficient disk space \u{2014} download needs {}, only {} available",
            fmt_gib(download_bytes),
            fmt_gib(available),
        );
        tracing::warn!(download_bytes, available, "insufficient disk space");
    } else {
        eprintln!(
            "  Disk: {} to fetch, {} available ({} after download)",
            fmt_gib(download_bytes),
            fmt_gib(available),
            fmt_gib(after_available),
        );

        // Warn if less than 10% margin.
        // CAST: u64 → f64, precision loss acceptable; ratio comparison
        #[allow(clippy::cast_precision_loss, clippy::as_conversions)]
        let ratio = available as f64 / download_bytes as f64;
        if ratio < 1.1 {
            eprintln!(
                "warning: disk space is tight \u{2014} only {} will remain after download",
                fmt_gib(after_available),
            );
            tracing::warn!(after_available, "disk space is tight after download");
        }
    }
}

/// Attempts to resolve a single file from the local `HuggingFace` cache.
///
/// Looks up: `<cache_dir>/<repo_folder>/snapshots/<commit_hash>/<filename>`.
///
/// Returns `Some(path)` if the file exists locally, `None` otherwise.
fn resolve_cached_file(
    cache_dir: &std::path::Path,
    repo_folder: &str,
    revision: &str,
    filename: &str,
) -> Option<PathBuf> {
    if !crate::cache_layout::is_safe_repo_filename(filename) {
        return None;
    }
    let repo_dir = cache_dir.join(repo_folder);
    let commit_hash = crate::cache::read_ref(&repo_dir, revision)?;
    let cached_path = crate::cache_layout::pointer_path(&repo_dir, &commit_hash, filename);
    if cached_path.exists() {
        tracing::debug!(
            filename = %filename,
            path = %cached_path.display(),
            "file resolved from local cache"
        );
        Some(cached_path)
    } else {
        None
    }
}

/// Attempts to resolve every file in `filtered_remote_files` from the local cache.
///
/// Returns `Some(file_map)` only when **every** file in the filtered remote
/// listing resolves to a real path under the snapshot directory — i.e. the
/// cache is complete *for the filter the user asked about*. Returns `None`
/// if the snapshot dir does not exist, the refs file is missing, or any
/// single filtered file is absent on disk.
///
/// This is the post-v0.9.8 replacement for the old `try_resolve_all_from_cache`,
/// which scanned the snapshot directory and applied the filter to on-disk
/// contents. That earlier approach was unsound: a snapshot containing only
/// `config.json` + `tokenizer.json` (matching `--preset safetensors`'s
/// `*.json` clause) reported as fully cached even with `model.safetensors`
/// absent — the function had no idea what files the remote actually
/// contained. Verifying against the remote-derived list closes that gap.
///
/// # Errors
///
/// Returns [`FetchError::Io`] if the cache directory cannot be resolved.
async fn try_resolve_filtered_from_cache(
    config: Option<&FetchConfig>,
    repo_id: &str,
    filtered_remote_files: &[repo::RepoFile],
) -> Result<Option<HashMap<String, PathBuf>>, FetchError> {
    if filtered_remote_files.is_empty() {
        return Ok(None);
    }

    let cache_dir = config
        .and_then(|c| c.output_dir.clone())
        .map_or_else(crate::cache::hf_cache_dir, Ok)?;
    let repo_folder = crate::cache_layout::repo_folder_name(repo_id);
    // BORROW: explicit .to_owned() for owned String sent to spawn_blocking
    let revision = config
        .and_then(|c| c.revision.as_deref())
        .unwrap_or("main")
        .to_owned();
    // BORROW: explicit .clone() for owned Vec<String> sent to spawn_blocking
    let filenames: Vec<String> = filtered_remote_files
        .iter()
        .map(|f| f.filename.clone())
        .collect();

    tokio::task::spawn_blocking(move || {
        check_all_filenames_present(
            &cache_dir,
            repo_folder.as_str(),
            revision.as_str(),
            &filenames,
        )
    })
    .await
    .map_err(|e| FetchError::Http(format!("cache resolution task failed: {e}")))
}

/// Synchronous worker for [`try_resolve_filtered_from_cache`]. Resolves the
/// snapshot directory for `(repo_folder, revision)` and verifies each of
/// `filenames` exists as a regular file under it.
///
/// Runs inside `spawn_blocking` because `read_ref` and the per-file
/// existence checks are synchronous filesystem I/O.
fn check_all_filenames_present(
    cache_dir: &std::path::Path,
    repo_folder: &str,
    revision: &str,
    filenames: &[String],
) -> Option<HashMap<String, PathBuf>> {
    let repo_dir = cache_dir.join(repo_folder);
    let commit_hash = crate::cache::read_ref(&repo_dir, revision)?;
    let snapshot_dir = crate::cache_layout::snapshot_dir(&repo_dir, &commit_hash);

    if !snapshot_dir.is_dir() {
        return None;
    }

    let mut file_map = HashMap::with_capacity(filenames.len());
    for filename in filenames {
        // An unsafe name is never joined; declining the fast-path hands it to
        // the download path, which refuses it with an error.
        // BORROW: explicit .as_str() instead of Deref coercion
        if !crate::cache_layout::is_safe_repo_filename(filename.as_str()) {
            return None;
        }
        // BORROW: explicit .as_str() instead of Deref coercion
        let path = snapshot_dir.join(filename.as_str());
        if !path.is_file() {
            // Any single missing file kills the fast-path. Falling back
            // to the network listing + dispatch is the correct behavior
            // — `dispatch_download` will skip files already on disk
            // and download the rest.
            tracing::debug!(
                missing = %filename,
                "cache fast-path declined: filtered file absent on disk"
            );
            return None;
        }
        // BORROW: explicit .clone() for owned String key
        file_map.insert(filename.clone(), path);
    }

    tracing::debug!(
        cached_files = file_map.len(),
        "all filtered files resolved from local cache (no download needed)"
    );
    Some(file_map)
}

/// Derives the snapshot root directory from a `(filename, downloaded_path)` pair.
///
/// `hf-hub` cache layout: `.../snapshots/<sha>/<relative_filename>`
/// For a nested file like `subdir/file.bin`, the downloaded path is
/// `.../snapshots/<sha>/subdir/file.bin`. Stripping the filename's
/// path components from the tail recovers `.../snapshots/<sha>/`.
fn snapshot_root(filename: &str, path: &std::path::Path) -> PathBuf {
    let depth = std::path::Path::new(filename).components().count();
    let mut root = path.to_path_buf();
    for _ in 0..depth {
        if !root.pop() {
            break;
        }
    }
    root
}

/// Returns whether a download result contains an HTTP 416 Range Not Satisfiable error.
///
/// `hf-hub`'s `.get()` internally sends `Range: bytes=0-0` for all files. Small git-stored
/// files (not LFS) may not support Range requests and return 416.
fn is_range_not_satisfiable(result: &Result<PathBuf, FetchError>) -> bool {
    match result {
        Err(e) => {
            let msg = e.to_string();
            msg.contains("416") || msg.contains("Range Not Satisfiable")
        }
        Ok(_) => false,
    }
}

/// Merges plan-recommended settings into `DownloadSettings` for fields the
/// user did not explicitly set.
///
/// This enables implicit plan optimization: every download benefits from
/// plan-based tuning automatically, without requiring `--dry-run`.
#[allow(clippy::too_many_arguments)]
fn merge_plan_recommended(
    settings: &mut DownloadSettings,
    config: Option<&FetchConfig>,
    files: &[RepoFile],
    metadata_map: &HashMap<String, RepoFile>,
    cache_dir: &std::path::Path,
    repo_folder: &str,
    revision: &str,
) {
    let Some(cfg) = config else {
        return;
    };

    // Build a lightweight plan from the already-fetched file list.
    let plan_files: Vec<crate::plan::FilePlan> = files
        .iter()
        .map(|f| {
            let size = metadata_map
                // BORROW: explicit .as_str() instead of Deref coercion
                .get(f.filename.as_str())
                .and_then(|m| m.size)
                .unwrap_or(0);
            let cached = resolve_cached_file(
                cache_dir,
                repo_folder,
                revision,
                // BORROW: explicit .as_str() instead of Deref coercion
                f.filename.as_str(),
            )
            .is_some();
            crate::plan::FilePlan {
                // BORROW: explicit .clone() for owned String field
                filename: f.filename.clone(),
                size,
                cached,
            }
        })
        .collect();

    let total_bytes: u64 = plan_files.iter().map(|f| f.size).sum();
    let cached_bytes: u64 = plan_files.iter().filter(|f| f.cached).map(|f| f.size).sum();

    let plan = crate::plan::DownloadPlan {
        repo_id: String::new(), // Not used by recommended_config_builder.
        revision: String::new(),
        files: plan_files,
        total_bytes,
        cached_bytes,
        download_bytes: total_bytes.saturating_sub(cached_bytes),
    };

    // Only override fields the user did not explicitly set.
    if let Ok(rec) = plan.recommended_config() {
        if !cfg.explicit.concurrency {
            settings.concurrency = rec.concurrency();
        }
        if !cfg.explicit.connections_per_file {
            settings.connections_per_file = rec.connections_per_file();
        }
        if !cfg.explicit.chunk_threshold {
            settings.chunk_threshold = rec.chunk_threshold();
        }

        tracing::debug!(
            concurrency = settings.concurrency,
            connections_per_file = settings.connections_per_file,
            chunk_threshold = settings.chunk_threshold,
            "merged plan-recommended settings"
        );
    }
}

/// Fetches extended metadata and builds a filename → `RepoFile` lookup map.
async fn fetch_metadata_map(
    repo_id: &str,
    token: Option<&str>,
    revision: Option<&str>,
    http_client: &reqwest::Client,
) -> Result<HashMap<String, RepoFile>, FetchError> {
    let files = repo::list_repo_files_with_metadata(repo_id, token, revision, http_client).await?;

    // BORROW: explicit .clone() for owned String HashMap key
    let map = files.into_iter().map(|f| (f.filename.clone(), f)).collect();

    Ok(map)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::panic,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::indexing_slicing
    )]

    use super::*;

    /// The prevention step, on the layout `hf-hub` leaves on Windows: the
    /// pointer is a copy of `blobs/<sha256>`, and becomes one file with it;
    /// a blob of that name holding other bytes of the same length is never
    /// linked; and a name that could leave the cache is not looked up.
    #[test]
    fn prevention_links_an_hf_hub_copy_to_the_blob_its_sha256_names() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_dir = crate::cache_layout::repo_dir(tmp.path(), "org/model");
        let sha = "9a3f7c1e0b2d4f6a8c0e1b3d5f7a9c1e3b5d7f9a1c3e5b7d9f1a3c5e7b9d1f3a";
        let blob = crate::cache_layout::blob_path(&repo_dir, sha);
        let pointer = crate::cache_layout::pointer_path(&repo_dir, "c0ffee", "model.bin");
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
        std::fs::write(&blob, vec![b'x'; 2048]).unwrap();
        std::fs::copy(&blob, &pointer).unwrap();

        let outcome = link_pointer_to_blob_blocking(tmp.path(), "org/model", sha, &pointer);

        assert_eq!(outcome.unwrap(), Some(crate::cache::LinkOutcome::Linked));
        assert!(crate::cache::same_physical_file(&pointer, &blob));

        // Same name, same length, other bytes: a stale blob is not trusted.
        let other = crate::cache_layout::pointer_path(&repo_dir, "c0ffe2", "model.bin");
        std::fs::create_dir_all(other.parent().unwrap()).unwrap();
        std::fs::write(&other, vec![b'y'; 2048]).unwrap();
        let outcome = link_pointer_to_blob_blocking(tmp.path(), "org/model", sha, &other);
        assert_eq!(outcome.unwrap(), None);
        assert_eq!(std::fs::read(&other).unwrap(), vec![b'y'; 2048]);

        // No such blob, or a name that is not one plain name: nothing to do.
        assert_eq!(
            link_pointer_to_blob_blocking(tmp.path(), "org/model", "feedface", &other).unwrap(),
            None
        );
        assert_eq!(
            link_pointer_to_blob_blocking(tmp.path(), "org/model", "../blobs/x", &other).unwrap(),
            None
        );
    }

    /// The step both download paths run after their timeouts: a file this
    /// call fetched is linked to its blob, and one found in the cache is left
    /// as it is, however it is stored.
    #[tokio::test]
    async fn finish_fetch_links_a_fresh_pointer_and_leaves_a_cached_one() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_dir = crate::cache_layout::repo_dir(tmp.path(), "org/model");
        let sha = "9a3f7c1e0b2d4f6a8c0e1b3d5f7a9c1e3b5d7f9a1c3e5b7d9f1a3c5e7b9d1f3a";
        let blob = crate::cache_layout::blob_path(&repo_dir, sha);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, vec![b'x'; 1024]).unwrap();
        let file = RepoFile {
            filename: "model.bin".to_owned(),
            size: Some(1024),
            sha256: Some(sha.to_owned()),
        };
        let metadata_map: HashMap<String, RepoFile> =
            std::iter::once(("model.bin".to_owned(), file.clone())).collect();

        for (commit, fresh) in [("c0ffee", true), ("c0ffe2", false)] {
            let pointer = crate::cache_layout::pointer_path(&repo_dir, commit, "model.bin");
            std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
            std::fs::copy(&blob, &pointer).unwrap();
            let fetched = Fetched {
                path: pointer.clone(),
                fresh,
            };

            let path = finish_fetch(fetched, &file, &metadata_map, tmp.path(), "org/model").await;

            assert_eq!(path, pointer);
            assert_eq!(
                crate::cache::same_physical_file(&pointer, &blob),
                fresh,
                "fresh: {fresh}"
            );
        }
    }

    /// Builds a fake hf-hub-style cache layout under `root`:
    /// `root/{repo_folder}/refs/main` (containing `commit_hash`) and
    /// `root/{repo_folder}/snapshots/{commit_hash}/{filenames...}` (each
    /// touched empty). Returns `(repo_folder_path, snapshot_dir_path)`.
    fn make_fake_cache(
        root: &std::path::Path,
        repo_folder: &str,
        commit_hash: &str,
        present_filenames: &[&str],
    ) -> (PathBuf, PathBuf) {
        let repo_dir = root.join(repo_folder);
        let refs_dir = repo_dir.join("refs");
        let snapshot_dir = repo_dir.join("snapshots").join(commit_hash);
        std::fs::create_dir_all(&refs_dir).unwrap();
        std::fs::create_dir_all(&snapshot_dir).unwrap();
        std::fs::write(refs_dir.join("main"), commit_hash).unwrap();
        for name in present_filenames {
            std::fs::write(snapshot_dir.join(name), b"").unwrap();
        }
        (repo_dir, snapshot_dir)
    }

    fn unique_temp_root(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "hf-fm-cache-check-{}-{}",
            label,
            std::process::id()
        ))
    }

    #[test]
    fn check_all_filenames_present_returns_some_when_complete() {
        let root = unique_temp_root("complete");
        std::fs::create_dir_all(&root).unwrap();
        let (_repo_dir, _snap) = make_fake_cache(
            &root,
            "models--org--model",
            "deadbeef",
            &["config.json", "tokenizer.json", "model.safetensors"],
        );

        let want: Vec<String> = ["config.json", "tokenizer.json", "model.safetensors"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let got = check_all_filenames_present(&root, "models--org--model", "main", &want);

        assert!(got.is_some(), "all files present, expected Some");
        let map = got.unwrap();
        assert_eq!(map.len(), 3);
        assert!(map.contains_key("model.safetensors"));

        std::fs::remove_dir_all(&root).ok();
    }

    /// The bug-for-bug regression: a snapshot directory holding only the
    /// small config files must NOT be reported as a complete cache when
    /// the user-filtered list also includes `model.safetensors`.
    /// Until v0.9.8 the equivalent logic returned a non-empty `file_map`
    /// here and led to a misleading "Cached at:" message.
    #[test]
    fn check_all_filenames_present_returns_none_when_one_file_missing() {
        let root = unique_temp_root("missing");
        std::fs::create_dir_all(&root).unwrap();
        // Snapshot has only the small files — model.safetensors is absent.
        let (_repo_dir, _snap) = make_fake_cache(
            &root,
            "models--org--model",
            "deadbeef",
            &["config.json", "tokenizer.json"],
        );

        let want: Vec<String> = ["config.json", "tokenizer.json", "model.safetensors"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let got = check_all_filenames_present(&root, "models--org--model", "main", &want);

        assert!(
            got.is_none(),
            "model.safetensors missing — fast-path must decline"
        );

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn check_all_filenames_present_returns_none_when_snapshot_dir_missing() {
        let root = unique_temp_root("nosnapshot");
        std::fs::create_dir_all(&root).unwrap();
        // Refs file present, but snapshots/<commit>/ does not exist.
        let repo_dir = root.join("models--org--model");
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::write(repo_dir.join("refs").join("main"), "deadbeef").unwrap();

        let want = vec!["config.json".to_owned()];
        let got = check_all_filenames_present(&root, "models--org--model", "main", &want);

        assert!(got.is_none());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn check_all_filenames_present_returns_none_when_refs_missing() {
        let root = unique_temp_root("norefs");
        std::fs::create_dir_all(&root).unwrap();
        // No refs/main → can't resolve the snapshot's commit hash.
        std::fs::create_dir_all(root.join("models--org--model")).unwrap();

        let want = vec!["config.json".to_owned()];
        let got = check_all_filenames_present(&root, "models--org--model", "main", &want);

        assert!(got.is_none());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn check_all_filenames_present_handles_nested_paths() {
        // Some HF repos have files in subdirectories (e.g. "checkpoints/x.bin").
        // The fast-path must still locate them under the snapshot root.
        let root = unique_temp_root("nested");
        std::fs::create_dir_all(&root).unwrap();
        let (_repo_dir, snap) = make_fake_cache(&root, "models--org--model", "deadbeef", &[]);
        std::fs::create_dir_all(snap.join("checkpoints")).unwrap();
        std::fs::write(snap.join("checkpoints").join("x.bin"), b"").unwrap();

        let want = vec!["checkpoints/x.bin".to_owned()];
        let got = check_all_filenames_present(&root, "models--org--model", "main", &want);

        assert!(got.is_some(), "nested file should resolve");

        std::fs::remove_dir_all(&root).ok();
    }

    // ---------- bound_by_total_timeout ----------
    // `start_paused` runs on virtual time: `sleep` auto-advances the clock
    // when the runtime is otherwise idle, so these fire instantly with no
    // real-world wait while still exercising the real `tokio::time::timeout`.

    #[tokio::test(start_paused = true)]
    async fn bound_by_total_timeout_fires_when_budget_elapses() {
        let slow = async {
            tokio::time::sleep(Duration::from_secs(60)).await;
            Ok(PathBuf::from("never reached"))
        };
        let result =
            bound_by_total_timeout(slow, Some(Duration::from_secs(3)), "model.safetensors").await;
        match result {
            Err(FetchError::Timeout { filename, seconds }) => {
                assert_eq!(filename, "model.safetensors");
                assert_eq!(seconds, 3);
            }
            other => panic!("expected Timeout, got {other:?}"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn bound_by_total_timeout_passes_fast_success_through() {
        let fast = async { Ok(PathBuf::from("done")) };
        let result = bound_by_total_timeout(fast, Some(Duration::from_secs(3)), "f").await;
        assert_eq!(result.unwrap(), PathBuf::from("done"));
    }

    #[tokio::test(start_paused = true)]
    async fn bound_by_total_timeout_none_budget_is_unbounded() {
        // No cap: even a long sleep completes (virtual time advances on idle).
        let slow_but_ok = async {
            tokio::time::sleep(Duration::from_secs(600)).await;
            Ok(PathBuf::from("eventually"))
        };
        let result = bound_by_total_timeout(slow_but_ok, None, "f").await;
        assert_eq!(result.unwrap(), PathBuf::from("eventually"));
    }
}
