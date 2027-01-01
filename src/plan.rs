// SPDX-License-Identifier: MIT OR Apache-2.0

//! Download plan: metadata-only analysis of what needs downloading.
//!
//! A [`DownloadPlan`] describes which files in a remote `HuggingFace`
//! repository need downloading and which are already cached locally.
//! Use [`download_plan()`] to compute a plan, then inspect it or pass
//! it to [`recommended_config()`](DownloadPlan::recommended_config) for
//! optimized download settings.

use std::collections::HashSet;

use crate::cache;
use crate::cache_layout;
use crate::chunked;
use crate::config::{self, FetchConfig, FetchConfigBuilder};
use crate::error::FetchError;
use crate::inspect::{self, LeftOutFile};
use crate::repo::{self, RepoFile};

/// Size threshold for "large" files (1 GiB).
const LARGE_FILE_THRESHOLD: u64 = 1_073_741_824;

/// Size threshold for "very large" files (5 GiB).
const VERY_LARGE_FILE_THRESHOLD: u64 = 5_368_709_120;

/// Size threshold for "small" files (10 MiB).
const SMALL_FILE_THRESHOLD: u64 = 10_485_760;

/// Default chunk threshold (100 MiB).
const DEFAULT_CHUNK_THRESHOLD: u64 = 104_857_600;

/// A download plan describing which files need downloading and which are cached.
///
/// Created by [`download_plan()`]. Contains per-file metadata and aggregate
/// byte counts. Use [`recommended_config()`](Self::recommended_config) to
/// compute an optimized [`FetchConfig`] based on the file size distribution.
#[derive(Debug, Clone)]
pub struct DownloadPlan {
    /// Repository identifier (e.g., `"google/gemma-2-2b-it"`).
    pub repo_id: String,
    /// Resolved revision (commit hash or branch name).
    pub revision: String,
    /// Per-file plan entries.
    pub files: Vec<FilePlan>,
    /// Total bytes across all files (cached + uncached).
    pub total_bytes: u64,
    /// Bytes already present in local cache.
    pub cached_bytes: u64,
    /// Bytes that need downloading.
    pub download_bytes: u64,
}

/// Per-file entry within a [`DownloadPlan`].
#[derive(Debug, Clone)]
pub struct FilePlan {
    /// Filename within the repository.
    pub filename: String,
    /// File size in bytes (0 if unknown).
    pub size: u64,
    /// Whether the file is already cached locally.
    pub cached: bool,
}

/// A [`DownloadPlan`], with the files the download will leave out.
///
/// Returned by [`download_plan_detailed()`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DetailedPlan {
    /// The files that will be downloaded, or are cached already.
    pub plan: DownloadPlan,
    /// The `.safetensors` files that pass the filters but that a loader would
    /// not fetch, in filename order, each with the reason. Empty unless the
    /// config [follows the loader](FetchConfigBuilder::follow_loader).
    pub left_out: Vec<LeftOutFile>,
    /// Folders with no file of the [variant](FetchConfigBuilder::variant)
    /// asked for, whose other weights are downloaded instead; `.` is the
    /// repository root.
    pub variant_missing: Vec<String>,
    /// Why `model_index.json` could not be read, when the repository has one
    /// and the Hub refused it, or it is malformed. The selection was then made
    /// as if the repository were not a pipeline.
    pub pipeline_unread: Option<String>,
}

/// The files of a listing a download should fetch, and those it leaves out.
#[derive(Debug, Default)]
pub(crate) struct ChosenFiles {
    /// The files to fetch.
    pub(crate) files: Vec<RepoFile>,
    /// The files left out; see [`DetailedPlan::left_out`].
    pub(crate) left_out: Vec<LeftOutFile>,
    /// See [`DetailedPlan::variant_missing`].
    pub(crate) variant_missing: Vec<String>,
    /// See [`DetailedPlan::pipeline_unread`].
    pub(crate) pipeline_unread: Option<String>,
}

/// Applies `config`'s glob filters to `listed`, then, when it follows the
/// loader, leaves out the files a loader would not fetch.
///
/// The one place that decides what a download holds, so that the plan, the
/// download and `status` cannot disagree.
///
/// # Errors
///
/// Returns [`FetchError::Http`] if `model_index.json` is needed and its
/// request fails.
/// Returns [`FetchError::RepoNotFound`] if the Hub reports the repo missing.
/// Returns [`FetchError::Io`] if a cached `model_index.json` cannot be read.
/// Returns [`FetchError::InvalidArgument`] if no file has the variant asked
/// for.
pub(crate) async fn choose_files(
    repo_id: &str,
    listed: Vec<RepoFile>,
    config: &FetchConfig,
) -> Result<ChosenFiles, FetchError> {
    let mut chosen = ChosenFiles::default();
    if config.follow_loader {
        let selection = inspect::select_download_from_hub(repo_id, &listed, config).await?;
        chosen.left_out = selection.left_out;
        chosen.variant_missing = selection.variant_missing;
        chosen.pipeline_unread = selection.pipeline_unread;
    }
    let out: HashSet<&str> = chosen
        .left_out
        .iter()
        // BORROW: explicit .as_str() instead of Deref coercion
        .map(|f| f.filename.as_str())
        .collect();
    chosen.files = listed
        .into_iter()
        .filter(|f| {
            // BORROW: explicit .as_str() instead of Deref coercion
            let name = f.filename.as_str();
            config::file_matches(name, config.include.as_ref(), config.exclude.as_ref())
                && !out.contains(name)
        })
        .collect();
    Ok(chosen)
}

impl DownloadPlan {
    /// Number of files that still need downloading.
    #[must_use]
    pub fn files_to_download(&self) -> usize {
        self.files.iter().filter(|f| !f.cached).count()
    }

    /// Whether all files are already cached (download would be a no-op).
    #[must_use]
    pub const fn fully_cached(&self) -> bool {
        self.download_bytes == 0
    }

    /// Computes an optimized [`FetchConfig`] based on the size distribution
    /// of uncached files.
    ///
    /// The returned config has no `token`, `revision`, `on_progress`, glob
    /// filters or `follow_loader` set — only the performance-tuning fields (`concurrency`,
    /// `connections_per_file`, `chunk_threshold`). Merge with user config
    /// before use.
    ///
    /// # Errors
    ///
    /// Returns [`FetchError::InvalidPattern`] if the internal builder fails
    /// (should not happen since no patterns are set).
    pub fn recommended_config(&self) -> Result<FetchConfig, FetchError> {
        self.recommended_config_builder().build()
    }

    /// Like [`recommended_config()`](Self::recommended_config) but returns a
    /// [`FetchConfigBuilder`] so the caller can override specific fields.
    #[must_use]
    pub fn recommended_config_builder(&self) -> FetchConfigBuilder {
        let uncached: Vec<u64> = self
            .files
            .iter()
            .filter(|f| !f.cached)
            .map(|f| f.size)
            .collect();

        let builder = FetchConfig::builder();

        if uncached.is_empty() {
            // All cached — defaults are fine, download will be a no-op.
            return builder.concurrency(1);
        }

        let count = uncached.len();
        let large_count = uncached
            .iter()
            .filter(|&&s| s >= LARGE_FILE_THRESHOLD)
            .count();
        let very_large = uncached.iter().any(|&s| s >= VERY_LARGE_FILE_THRESHOLD);
        let small_count = uncached
            .iter()
            .filter(|&&s| s < SMALL_FILE_THRESHOLD)
            .count();

        // Strategy: few large files — maximize per-file parallelism.
        if count <= 2 && large_count > 0 {
            let connections = if very_large { 16 } else { 8 };
            return builder
                .concurrency(count.max(1))
                .connections_per_file(connections)
                .chunk_threshold(DEFAULT_CHUNK_THRESHOLD);
        }

        // Strategy: many small files — parallelize at file level.
        // Only applies when there are NO large files; otherwise fall through
        // to the mixed strategy which handles both small and large files.
        if small_count > count / 2 && large_count == 0 {
            return builder
                .concurrency(8.min(count))
                .connections_per_file(1)
                .chunk_threshold(u64::MAX);
        }

        // Strategy: mixed — balanced defaults.
        builder
            .concurrency(4)
            .connections_per_file(8)
            .chunk_threshold(DEFAULT_CHUNK_THRESHOLD)
    }
}

/// Computes a download plan for a repository without downloading anything.
///
/// Fetches remote file metadata and compares against the local cache to
/// classify each file as cached or pending download. Glob filters from
/// `config` are applied, and so is
/// [`follow_loader`](FetchConfigBuilder::follow_loader);
/// [`download_plan_detailed()`] also tells which files that leaves out.
///
/// # Errors
///
/// Returns [`FetchError::Http`] if a `HuggingFace` request fails.
/// Returns [`FetchError::RepoNotFound`] if the repository does not exist.
/// Returns [`FetchError::Io`] if the cache directory cannot be resolved, or
/// a cached `model_index.json` cannot be read.
/// Returns [`FetchError::InvalidArgument`] if `config` follows the loader and
/// asks for a variant no file has.
pub async fn download_plan(
    repo_id: &str,
    config: &FetchConfig,
) -> Result<DownloadPlan, FetchError> {
    download_plan_detailed(repo_id, config)
        .await
        .map(|detailed| detailed.plan)
}

/// [`download_plan()`], with the files the download will leave out and why.
///
/// # Errors
///
/// Returns [`FetchError::Http`] if a `HuggingFace` request fails.
/// Returns [`FetchError::RepoNotFound`] if the repository does not exist.
/// Returns [`FetchError::Io`] if the cache directory cannot be resolved, or
/// a cached `model_index.json` cannot be read.
/// Returns [`FetchError::InvalidArgument`] if `config` follows the loader and
/// asks for a variant no file has.
pub async fn download_plan_detailed(
    repo_id: &str,
    config: &FetchConfig,
) -> Result<DetailedPlan, FetchError> {
    let revision_str = config.revision.as_deref().unwrap_or("main");
    let token = config.token.as_deref();

    // Fetch remote file list with metadata.
    let client = chunked::build_client(token)?;
    let remote_files =
        repo::list_repo_files_with_metadata(repo_id, token, Some(revision_str), &client).await?;

    let chosen = choose_files(repo_id, remote_files, config).await?;

    // Resolve cache state.
    let cache_dir = config
        .output_dir
        .clone()
        .map_or_else(cache::hf_cache_dir, Ok)?;
    let repo_dir = cache_layout::repo_dir(&cache_dir, repo_id);
    let commit_hash = cache::read_ref(&repo_dir, revision_str);
    let snapshot_dir = commit_hash
        .as_deref()
        .map(|hash| cache_layout::snapshot_dir(&repo_dir, hash));

    let mut total_bytes: u64 = 0;
    let mut cached_bytes: u64 = 0;
    let mut files = Vec::with_capacity(chosen.files.len());

    for rf in &chosen.files {
        let size = rf.size.unwrap_or(0);
        total_bytes = total_bytes.saturating_add(size);

        let cached = snapshot_dir
            .as_ref()
            // BORROW: explicit .as_str() instead of Deref coercion
            .is_some_and(|dir| dir.join(rf.filename.as_str()).exists());

        if cached {
            cached_bytes = cached_bytes.saturating_add(size);
        }

        files.push(FilePlan {
            // BORROW: explicit .clone() for owned String field
            filename: rf.filename.clone(),
            size,
            cached,
        });
    }

    let download_bytes = total_bytes.saturating_sub(cached_bytes);

    let plan = DownloadPlan {
        // BORROW: explicit .to_owned() for &str → owned String
        repo_id: repo_id.to_owned(),
        // BORROW: explicit .to_owned() for &str → owned String
        revision: commit_hash.unwrap_or_else(|| revision_str.to_owned()),
        files,
        total_bytes,
        cached_bytes,
        download_bytes,
    };
    Ok(DetailedPlan {
        plan,
        left_out: chosen.left_out,
        variant_missing: chosen.variant_missing,
        pipeline_unread: chosen.pipeline_unread,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    /// Builds a `DownloadPlan` from a list of `(size, cached)` pairs.
    fn make_plan(file_specs: &[(u64, bool)]) -> DownloadPlan {
        let mut total_bytes: u64 = 0;
        let mut cached_bytes: u64 = 0;
        let files: Vec<FilePlan> = file_specs
            .iter()
            .enumerate()
            .map(|(i, &(size, cached))| {
                total_bytes = total_bytes.saturating_add(size);
                if cached {
                    cached_bytes = cached_bytes.saturating_add(size);
                }
                FilePlan {
                    filename: format!("file_{i}.bin"),
                    size,
                    cached,
                }
            })
            .collect();

        DownloadPlan {
            repo_id: "test/repo".to_owned(),
            revision: "main".to_owned(),
            files,
            total_bytes,
            cached_bytes,
            download_bytes: total_bytes.saturating_sub(cached_bytes),
        }
    }

    #[test]
    fn all_cached_returns_concurrency_one() {
        let plan = make_plan(&[(1_000_000, true), (2_000_000, true)]);
        assert!(plan.fully_cached());
        assert_eq!(plan.files_to_download(), 0);
        let config = plan.recommended_config().unwrap();
        assert_eq!(config.concurrency(), 1);
    }

    #[test]
    fn single_very_large_file_gets_sixteen_connections() {
        // 6 GiB file, uncached.
        let plan = make_plan(&[(6_442_450_944, false)]);
        assert_eq!(plan.files_to_download(), 1);
        let config = plan.recommended_config().unwrap();
        assert_eq!(config.concurrency(), 1);
        assert_eq!(config.connections_per_file(), 16);
    }

    #[test]
    fn two_large_files_get_eight_connections() {
        // Two 2 GiB files, uncached.
        let plan = make_plan(&[(2_147_483_648, false), (2_147_483_648, false)]);
        assert_eq!(plan.files_to_download(), 2);
        let config = plan.recommended_config().unwrap();
        assert_eq!(config.concurrency(), 2);
        assert_eq!(config.connections_per_file(), 8);
    }

    #[test]
    fn many_small_files_get_high_concurrency_single_connection() {
        // 20 small files (1 MiB each), uncached.
        let specs: Vec<(u64, bool)> = (0..20).map(|_| (1_048_576, false)).collect();
        let plan = make_plan(&specs);
        assert_eq!(plan.files_to_download(), 20);
        let config = plan.recommended_config().unwrap();
        assert_eq!(config.concurrency(), 8);
        assert_eq!(config.connections_per_file(), 1);
        assert_eq!(config.chunk_threshold(), u64::MAX);
    }

    #[test]
    fn mixed_sizes_get_balanced_defaults() {
        // Mix of large and medium files — fewer than half are small.
        let plan = make_plan(&[
            (2_147_483_648, false), // 2 GiB
            (104_857_600, false),   // 100 MiB
            (52_428_800, false),    // 50 MiB
            (1_073_741_824, false), // 1 GiB
            (20_971_520, false),    // 20 MiB
        ]);
        assert_eq!(plan.files_to_download(), 5);
        let config = plan.recommended_config().unwrap();
        assert_eq!(config.concurrency(), 4);
        assert_eq!(config.connections_per_file(), 8);
        assert_eq!(config.chunk_threshold(), DEFAULT_CHUNK_THRESHOLD);
    }

    #[test]
    fn mostly_small_with_large_files_uses_mixed_strategy() {
        // Mirrors the Ministral-3-3B case: 2 large files + 8 small files.
        // Should NOT pick the "many small files" strategy because large
        // files are present — falls through to "mixed" instead.
        let plan = make_plan(&[
            (4_672_561_152, false), // 4.35 GiB
            (4_672_561_152, false), // 4.35 GiB
            (2_355, false),         // 2.3 KiB
            (1_946, false),         // 1.9 KiB
            (131, false),           // 131 B
            (1_229, false),         // 1.2 KiB
            (976, false),           // 976 B
            (16_756_736, false),    // 16 MiB
            (17_081_344, false),    // 16.3 MiB
            (21_197, false),        // 20.7 KiB
        ]);
        assert_eq!(plan.files_to_download(), 10);
        let config = plan.recommended_config().unwrap();
        // Mixed strategy: balanced concurrency with chunked downloads enabled.
        assert_eq!(config.concurrency(), 4);
        assert_eq!(config.connections_per_file(), 8);
        assert_eq!(config.chunk_threshold(), DEFAULT_CHUNK_THRESHOLD);
    }

    /// The Hub listing of a small pipeline with an `fp16` twin, a root
    /// single-file checkpoint and another format.
    fn pipeline_listing() -> Vec<RepoFile> {
        [
            ("model_index.json", 1),
            ("single.safetensors", 30),
            ("unet/diffusion_pytorch_model.bin", 20),
            ("unet/diffusion_pytorch_model.fp16.safetensors", 10),
            ("unet/diffusion_pytorch_model.safetensors", 20),
        ]
        .into_iter()
        .map(|(filename, size)| RepoFile {
            filename: filename.to_owned(),
            size: Some(size),
            sha256: None,
        })
        .collect()
    }

    /// Stages `content` as the cached `model_index.json` of `org/pipe`, so
    /// that choosing its files needs no network.
    fn stage_model_index(root: &std::path::Path, content: &str) {
        let repo = cache_layout::repo_dir(root, "org/pipe");
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), "c0ffee").unwrap();
        let snapshot = cache_layout::snapshot_dir(&repo, "c0ffee");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("model_index.json"), content).unwrap();
    }

    const MODEL_INDEX: &str = r#"{"_class_name":"P","unet":["diffusers","UNet2DConditionModel"]}"#;

    /// The names `builder` chooses from [`pipeline_listing`], and the choice.
    async fn choose(
        root: &std::path::Path,
        builder: FetchConfigBuilder,
    ) -> (Vec<String>, ChosenFiles) {
        let config = builder.output_dir(root.to_path_buf()).build().unwrap();
        let chosen = choose_files("org/pipe", pipeline_listing(), &config)
            .await
            .unwrap();
        let names = chosen.files.iter().map(|f| f.filename.clone()).collect();
        (names, chosen)
    }

    #[tokio::test]
    async fn the_safetensors_preset_leaves_out_what_is_not_loaded() {
        let root = tempfile::tempdir().unwrap();
        stage_model_index(root.path(), MODEL_INDEX);

        let (names, chosen) = choose(root.path(), crate::Filter::safetensors()).await;
        assert_eq!(
            names,
            [
                "model_index.json",
                "unet/diffusion_pytorch_model.safetensors"
            ]
        );
        let out: Vec<&str> = chosen
            .left_out
            .iter()
            .map(|f| f.filename.as_str())
            .collect();
        assert_eq!(
            out,
            [
                "single.safetensors",
                "unet/diffusion_pytorch_model.fp16.safetensors"
            ]
        );

        let (names, _) = choose(root.path(), crate::Filter::safetensors().variant("fp16")).await;
        assert_eq!(
            names,
            [
                "model_index.json",
                "unet/diffusion_pytorch_model.fp16.safetensors"
            ]
        );
    }

    #[tokio::test]
    async fn every_file_comes_back_on_request_and_without_the_preset() {
        let root = tempfile::tempdir().unwrap();
        stage_model_index(root.path(), MODEL_INDEX);
        for builder in [
            crate::Filter::safetensors().filter("*.safetensors"),
            crate::Filter::safetensors().follow_loader(false),
            FetchConfig::builder()
                .filter("*.safetensors")
                .filter("*.json"),
        ] {
            let (names, chosen) = choose(root.path(), builder).await;
            assert_eq!(names.len(), 4, "{names:?}");
            assert_eq!(chosen.left_out, Vec::<LeftOutFile>::new());
        }
        let (names, _) = choose(root.path(), FetchConfig::builder()).await;
        assert_eq!(names.len(), 5, "no filter at all: every file");
    }

    #[tokio::test]
    async fn an_exclude_wins_and_does_not_hide_the_pipeline() {
        let root = tempfile::tempdir().unwrap();
        stage_model_index(root.path(), MODEL_INDEX);
        let builder = crate::Filter::safetensors()
            .filter("single.safetensors")
            .exclude("*.json")
            .exclude("single.*");
        let (names, _) = choose(root.path(), builder).await;
        assert_eq!(names, ["unet/diffusion_pytorch_model.safetensors"]);
    }

    #[tokio::test]
    async fn an_unreadable_model_index_does_not_stop_a_download() {
        let root = tempfile::tempdir().unwrap();
        stage_model_index(root.path(), "{");
        let (names, chosen) = choose(root.path(), crate::Filter::safetensors()).await;
        assert!(chosen.pipeline_unread.is_some());
        assert_eq!(
            names,
            [
                "model_index.json",
                "single.safetensors",
                "unet/diffusion_pytorch_model.safetensors"
            ],
            "only the variant rule applies"
        );
    }
}
