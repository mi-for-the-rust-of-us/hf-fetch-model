// SPDX-License-Identifier: MIT OR Apache-2.0

//! CLI binary for hf-fetch-model.
//!
//! Installed as both `hf-fetch-model` and `hf-fm`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{IsTerminal, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use clap::{
    ArgAction, ArgGroup, Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum,
};
use tracing_subscriber::EnvFilter;

use hf_fetch_model::cache;
use hf_fetch_model::cache_layout;
use hf_fetch_model::discover;
use hf_fetch_model::header_cache;
use hf_fetch_model::inspect;
use hf_fetch_model::peek;
use hf_fetch_model::progress::IndicatifProgress;
use hf_fetch_model::repo;
use hf_fetch_model::{
    DetailedPlan, DownloadPlan, FetchConfig, FetchConfigBuilder, FetchError, Filter,
    HttpRangeReader, RangeStats, compile_glob_patterns, file_matches, has_glob_chars,
};

#[path = "../format.rs"]
mod format;

#[path = "../gpu_check.rs"]
mod gpu_check;

use format::format_size;

/// Applies optional `--timeout-per-file-secs` / `--timeout-total-secs` CLI overrides to a `FetchConfigBuilder`.
///
/// Both arguments are seconds; `None` leaves the corresponding builder field
/// untouched (so the [`FetchConfig`] default — 300 s per file, no total
/// limit — applies).
#[must_use]
fn apply_timeout_overrides(
    builder: FetchConfigBuilder,
    per_file_secs: Option<u64>,
    total_secs: Option<u64>,
) -> FetchConfigBuilder {
    let mut builder = builder;
    if let Some(secs) = per_file_secs {
        builder = builder.timeout_per_file(Duration::from_secs(secs));
    }
    if let Some(secs) = total_secs {
        builder = builder.timeout_total(Duration::from_secs(secs));
    }
    builder
}

/// Downloads all files from a `HuggingFace` model repository.
///
/// Use `--preset safetensors` to download only safetensors weights,
/// config, and tokenizer files.
#[derive(Parser)]
#[command(
    name = "hf-fetch-model",
    bin_name = "hf-fm",
    version,
    about,
    before_help = concat!("hf-fetch-model v", env!("CARGO_PKG_VERSION"))
)]
#[command(args_conflicts_with_subcommands = true)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    #[command(flatten)]
    download: DownloadArgs,
}

/// Arguments for the default download command.
#[derive(Args)]
struct DownloadArgs {
    /// Enable verbose output (download diagnostics).
    #[arg(short, long)]
    verbose: bool,

    /// The repository identifier (e.g., "google/gemma-2-2b-it").
    #[arg(value_name = "REPO_ID")]
    repo_id: Option<String>,

    /// Git revision (branch, tag, or commit SHA).
    #[arg(long)]
    revision: Option<String>,

    /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
    #[arg(long)]
    token: Option<String>,

    /// Include glob pattern (repeatable).
    #[arg(long, action = clap::ArgAction::Append)]
    filter: Vec<String>,

    /// Exclude glob pattern (repeatable).
    #[arg(long, action = clap::ArgAction::Append)]
    exclude: Vec<String>,

    /// Filter preset.
    ///
    /// `safetensors` also leaves out the `.safetensors` files that repeat the
    /// model (another precision, a second copy) or that its pipeline does not
    /// use, and names them; `--filter "*.safetensors"` brings them back.
    #[arg(long, value_enum)]
    preset: Option<Preset>,

    /// Download this precision variant of the weights, such as `fp16`, where the repo has it.
    ///
    /// For `--preset safetensors`. As in `diffusers`, a folder without the
    /// variant keeps its plain file and is named on stderr; a repo with no
    /// such file at all is an error.
    #[arg(long, value_name = "NAME", requires = "preset")]
    variant: Option<String>,

    /// Output directory (default: HF cache).
    #[arg(long)]
    output_dir: Option<PathBuf>,

    /// Number of concurrent file downloads (auto-tuned if omitted).
    #[arg(long)]
    concurrency: Option<usize>,

    /// Minimum file size (MiB) for parallel chunked download (auto-tuned if omitted).
    #[arg(long)]
    chunk_threshold_mib: Option<u64>,

    /// Number of parallel HTTP connections per large file (auto-tuned if omitted).
    #[arg(long)]
    connections_per_file: Option<usize>,

    /// Per-file download timeout in seconds (default: 300).
    ///
    /// Override when downloading large files on slow connections — at
    /// 10 MiB/s effective throughput the default 300 s caps progress at
    /// roughly 3 GiB. Try 1800 for files in the 5–15 GiB range.
    #[arg(long)]
    timeout_per_file_secs: Option<u64>,

    /// Total batch download timeout in seconds (default: no limit).
    ///
    /// Bounds the entire multi-file download. Independent of `--timeout-per-file-secs`.
    #[arg(long)]
    timeout_total_secs: Option<u64>,

    /// Preview what would be downloaded without actually downloading.
    #[arg(long)]
    dry_run: bool,

    /// Copy downloaded files to flat layout: `{output-dir}/{filename}`.
    ///
    /// Files are downloaded to the HF cache as normal, then copied to
    /// the target directory. Defaults to the current directory when
    /// `--output-dir` is not set.
    #[arg(long)]
    flat: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// List model families in local HF cache.
    #[command(after_help = "Examples:
  hf-fm list-families                           # default grouped view
  hf-fm list-families --show quant              # add a quant column
  hf-fm list-families --tag bitsandbytes        # filter to bitsandbytes-tagged repos
  hf-fm list-families --show quant --tag gguf   # combine

See also: hf-fm discover, hf-fm du")]
    ListFamilies {
        /// Additional columns to show. Currently only `quant` (read from
        /// each repo's cached `config.json` `quantization_config.quant_method`;
        /// falls back to `gguf` for repos with a `.gguf` file in the snapshot).
        #[arg(long, value_delimiter = ',', value_enum)]
        show: Vec<ShowFamiliesColumn>,
        /// Filter cached repos by a `HuggingFace` tag (case-insensitive).
        /// Tags are fetched at query time via the HF `model_info` API, bounded
        /// to 8 concurrent requests; per-repo fetch failures silently drop
        /// the row from the filter result.
        #[arg(long)]
        tag: Option<String>,
    },
    /// Discover new model families from the `HuggingFace` Hub.
    #[command(after_help = "Examples:
  hf-fm discover --limit 100                  # top families by download count
  hf-fm discover --tag bitsandbytes           # only models carrying this tag
  hf-fm discover --tag gguf --limit 200       # tag composes with --limit

See also: hf-fm list-families, hf-fm search")]
    Discover {
        /// Maximum number of models to scan.
        #[arg(long, default_value = "500")]
        limit: usize,
        /// Filter by model tag (e.g., `"gguf"`, `"bitsandbytes"`, `"conversational"`).
        #[arg(long)]
        tag: Option<String>,
    },
    /// Search the `HuggingFace` Hub for models matching a query.
    ///
    /// Supports comma-separated multi-term filtering (e.g., `"mistral,3B,12"`).
    /// Slashes in queries are treated as spaces for broader matching.
    #[command(after_help = "Examples:
  hf-fm search \"fp4\" --tag bitsandbytes        # text-match AND tag-match
  hf-fm search \"llama\" --tag gguf --limit 5    # tag composes with other filters
  hf-fm search \"qwen,3B\" --exact               # exact repo-id match
  hf-fm search \"fp4\" --show tags,size          # enrich rows with tag list + total size

See also: hf-fm list-families, hf-fm discover")]
    Search {
        /// Search query (e.g., `"RWKV-7"`, `"llama 3"`, `"mistral,3B,12"`).
        query: String,
        /// Maximum number of results.
        #[arg(long, default_value = "20")]
        limit: usize,
        /// Match a full repository ID exactly (e.g., `"org/model"`) and show its metadata card.
        #[arg(long)]
        exact: bool,
        /// Filter by library framework (e.g., `"transformers"`, `"peft"`, `"vllm"`).
        #[arg(long)]
        library: Option<String>,
        /// Filter by pipeline task (e.g., `"text-generation"`, `"text-classification"`).
        #[arg(long)]
        pipeline: Option<String>,
        /// Filter by model tag (e.g., `"gguf"`, `"conversational"`, `"imatrix"`).
        #[arg(long)]
        tag: Option<String>,
        /// Additional columns to show, comma-separated. `tags` is free
        /// (already in the API payload); `size` adds one extra HTTP request
        /// per result, fanned out through a bounded semaphore.
        #[arg(long, value_delimiter = ',', value_enum)]
        show: Vec<ShowColumn>,
        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        ///
        /// A gated repo is typically still visible in search without one
        /// (gating restricts content downloads, not search visibility or
        /// file-size metadata) — a token mainly matters for finding a
        /// private repo it has access to, and for sizing it under `--show
        /// size`.
        #[arg(long)]
        token: Option<String>,
    },
    /// Aggregate a base model's quant sibling repos into one sorted table.
    ///
    /// Discovers quant repos by searching the Hub for the base model's short
    /// name and keeping results whose repo ID contains it, cross-checked
    /// (where a `.gguf` file is present) against that file's own
    /// `general.source.url` / `general.base_model.*.repo_url` metadata
    /// backlink. No dedicated Hub endpoint exists for "sibling repos", so
    /// this is best-effort: a candidate with no backlink, or whose backlink
    /// check itself failed (network error, gated repo), is still listed —
    /// only an explicit backlink *mismatch* excludes a candidate.
    #[command(after_help = "Examples:\n  \
        hf-fm quants poolside/Laguna-XS-2.1                                # sorted quant table\n  \
        hf-fm quants poolside/Laguna-XS-2.1 --fits 16GiB --reserve 2.5GiB  # offload-aware fit plan\n  \
        hf-fm quants poolside/Laguna-XS-2.1 --json                        # for scripting\n\n\
        --fits skips header inspection for candidates that already fit under\n\
        budget without offload; only over-budget MoE GGUF files are\n\
        inspected (against the internal blk.*.*_exps.weight pattern) to\n\
        compute a --n-cpu-moe plan.\n\n\
        See also: hf-fm inspect <repo> <file> --group-by <PATTERN>   # the rollup --fits uses internally")]
    Quants {
        /// The base model's repository identifier (e.g., `"poolside/Laguna-XS-2.1"`).
        repo_id: String,
        /// VRAM budget to fit within (e.g. `16GiB`). Adds RESIDENT/PLAN columns.
        ///
        /// Candidates whose raw size already fits under `--fits` minus
        /// `--reserve` are never inspected (no rollup fetch) — only
        /// candidates over budget are, to compute an offload plan.
        #[arg(long, value_name = "SIZE", value_parser = parse_size_arg)]
        fits: Option<u64>,
        /// Bytes reserved out of `--fits` for KV cache / runtime overhead (default: none). Requires `--fits`.
        #[arg(long, value_name = "SIZE", value_parser = parse_size_arg, requires = "fits")]
        reserve: Option<u64>,
        /// Cache the GGUF headers `--fits` inspects, as `inspect
        /// --cache-headers` does. Requires `--fits`.
        ///
        /// A repeat run over the same candidates then skips each cached
        /// header's range requests: an entry under an hour old costs no
        /// request at all, and an older one 2, to confirm the file's etag is
        /// unchanged. Entries live in
        /// each candidate repo's `.hf-fm-header-cache/` sidecar, which `du`
        /// counts. Off by default: `quants` never touches local disk without
        /// this flag.
        #[arg(long, requires = "fits")]
        cache_headers: bool,
        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        #[arg(long)]
        token: Option<String>,
        /// Output the full table as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show model card metadata and README text for a repository.
    Info {
        /// The repository identifier (e.g., `"mistralai/Ministral-3-3B-Instruct-2512"`).
        repo_id: String,
        /// Git revision (branch, tag, or commit SHA).
        #[arg(long)]
        revision: Option<String>,
        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        #[arg(long)]
        token: Option<String>,
        /// Output metadata and README as JSON.
        #[arg(long)]
        json: bool,
        /// Maximum lines of README to display (0 = all).
        #[arg(long, default_value = "40")]
        lines: usize,
    },
    /// Download a single file (or glob pattern) from a `HuggingFace` repository.
    DownloadFile {
        /// Enable verbose output (download diagnostics).
        #[arg(short, long)]
        verbose: bool,

        /// The repository identifier (e.g., "mntss/clt-gemma-2-2b-426k").
        repo_id: String,

        /// Filename or glob pattern (e.g., `"model.safetensors"` or `"pytorch_model-*.bin"`).
        filename: String,

        /// Git revision (branch, tag, or commit SHA).
        #[arg(long)]
        revision: Option<String>,

        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        #[arg(long)]
        token: Option<String>,

        /// Output directory (default: HF cache).
        #[arg(long)]
        output_dir: Option<PathBuf>,

        /// Minimum file size (MiB) for parallel chunked download (auto-tuned if omitted).
        #[arg(long)]
        chunk_threshold_mib: Option<u64>,

        /// Number of parallel HTTP connections per large file (auto-tuned if omitted).
        #[arg(long)]
        connections_per_file: Option<usize>,

        /// Per-file download timeout in seconds (default: 300).
        ///
        /// Override when downloading large files on slow connections — at
        /// 10 MiB/s effective throughput the default 300 s caps progress at
        /// roughly 3 GiB. Try 1800 for files in the 5–15 GiB range.
        #[arg(long)]
        timeout_per_file_secs: Option<u64>,

        /// Total download timeout in seconds (default: no limit).
        ///
        /// Bounds the whole download (including retries). Independent of
        /// `--timeout-per-file-secs`.
        #[arg(long)]
        timeout_total_secs: Option<u64>,

        /// Preview what would be downloaded without actually downloading.
        #[arg(long)]
        dry_run: bool,

        /// Copy the downloaded file to flat layout: `{output-dir}/{filename}`.
        ///
        /// The file is downloaded to the HF cache as normal, then copied to
        /// the target directory. Defaults to the current directory when
        /// `--output-dir` is not set.
        #[arg(long)]
        flat: bool,
    },
    /// Show download status (all models, or a specific one).
    Status {
        /// The repository identifier (omit to list all cached models).
        repo_id: Option<String>,
        /// Git revision (branch, tag, or commit SHA).
        #[arg(long)]
        revision: Option<String>,
        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        #[arg(long)]
        token: Option<String>,
        /// Re-evaluate which remote files are deliberate skips. Files this
        /// preset would not download are reported as `excluded` instead of
        /// `MISSING`. Overrides any value persisted by
        /// `download --preset` in the per-repo `.hf-fm-snapshot.json` sidecar.
        #[arg(long, value_enum)]
        preset: Option<Preset>,
        /// Output the status report as JSON.
        #[arg(long)]
        json: bool,
        /// Exit non-zero when a listed repo's cache entry is a link that does
        /// not resolve (`TARGET MISSING`), after the usual output.
        ///
        /// The same check as `du --strict`, for the listing of every cached
        /// model. With a repo argument it changes nothing: `status <repo>`
        /// already exits non-zero, before asking the Hub, when that repo's
        /// link does not resolve.
        #[arg(long)]
        strict: bool,
    },
    /// Compare tensor layouts between two models.
    ///
    /// Inspects `.safetensors` headers in both repos and classifies tensors
    /// into four buckets: only-in-A, only-in-B, dtype/shape differences,
    /// and matching. Does not download weight data.
    Diff {
        /// First model repository (labeled A).
        repo_a: String,
        /// Second model repository (labeled B).
        repo_b: String,
        /// Git revision for model A.
        #[arg(long)]
        revision_a: Option<String>,
        /// Git revision for model B.
        #[arg(long)]
        revision_b: Option<String>,
        /// Precision variant of model A's weights, such as `fp16` (see `inspect --variant`).
        #[arg(long, value_name = "NAME")]
        variant_a: Option<String>,
        /// Precision variant of model B's weights; give the same repo twice
        /// to compare its plain weights with a variant of them.
        #[arg(long, value_name = "NAME")]
        variant_b: Option<String>,
        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        #[arg(long)]
        token: Option<String>,
        /// Cache-only mode: fail if files are not cached locally.
        #[arg(long)]
        cached: bool,
        /// Show only tensors whose name contains this substring (case-insensitive).
        #[arg(long)]
        filter: Option<String>,
        /// Show only the summary line (counts per category).
        #[arg(long, conflicts_with_all = ["dtypes", "collapse"])]
        summary: bool,
        /// Show per-dtype histograms side-by-side instead of the per-tensor body.
        ///
        /// Aggregates tensors by dtype on both sides; prints two columns
        /// (A: Tensors, A: Size; B: Tensors, B: Size) plus a Δ Size column.
        /// Composes with --filter (histograms aggregate over filtered tensors
        /// only). Conflicts with --summary and --collapse (incoherent intents:
        /// one-line total vs per-dtype table vs per-pattern table).
        #[arg(long, conflicts_with_all = ["summary", "collapse"])]
        dtypes: bool,
        /// Collapse numeric-segment name patterns within each section into
        /// grouped rows (pattern, count, bytes) instead of the per-tensor body.
        ///
        /// Replaces every run of digits in a tensor name with `{N}` (e.g.
        /// `model.layers.3.mlp.gate_proj.weight` becomes
        /// `model.layers.{N}.mlp.gate_proj.weight`) and groups only-A / only-B
        /// / differ independently by the resulting pattern — the tool-side
        /// counterpart to the `jq` recipe in `docs/FAQ.md`. Composes with
        /// --filter (grouping runs over filtered tensors only). Conflicts
        /// with --summary and --dtypes.
        #[arg(long, conflicts_with_all = ["summary", "dtypes"])]
        collapse: bool,
        /// Show only the first N tensors per section (only-A / only-B / differ), applied after `--filter`.
        ///
        /// Text mode only: under `--collapse`, caps grouped rows per section
        /// instead of raw tensors. `--json`'s `collapsed` field is always
        /// complete regardless of `--limit` (like `--dtypes`'s `dtype_histograms`).
        #[arg(long)]
        limit: Option<usize>,
        /// Output the full diff as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Compare `config.json` architecture fields between two model repos.
    ///
    /// Field-by-field diff over the known architecture fields (`model_type`,
    /// `num_hidden_layers`, `hidden_size`, GQA / sliding-window / hybrid-layout
    /// fields, ...) — the config-level counterpart to `diff --dtypes`'s
    /// tensor-level view. Repos without a `config.json` (non-model repos)
    /// report a clear message instead of a diff.
    DiffConfig {
        /// First model repository (labeled A).
        repo_a: String,
        /// Second model repository (labeled B).
        repo_b: String,
        /// Git revision for model A.
        #[arg(long)]
        revision_a: Option<String>,
        /// Git revision for model B.
        #[arg(long)]
        revision_b: Option<String>,
        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        #[arg(long)]
        token: Option<String>,
        /// Cache-only mode: fail if `config.json` is not cached locally.
        #[arg(long)]
        cached: bool,
        /// Also show fields that match on both sides (default: differences only).
        #[arg(long)]
        all: bool,
        /// Output the full diff as JSON (always includes every field, regardless of `--all`).
        #[arg(long)]
        json: bool,
    },
    /// Show disk usage for cached models.
    Du {
        /// Repository identifier or numeric index (omit to show all cached repos).
        ///
        /// Use a repo ID (e.g., `"google/gemma-2-2b-it"`), the bare name of a
        /// cached root-level repo (`gpt2`), or a `#` index from the `du`
        /// summary to drill into a specific repo's files. A dataset or Space
        /// is addressed behind its Hub prefix: `datasets/org/name`,
        /// `spaces/org/name`. `du` lists models, datasets and Spaces, so its
        /// total is the cache's.
        repo_id: Option<String>,
        /// Show a last-modified age column (e.g., `"2 days ago"`, `"3 months ago"`).
        #[arg(long)]
        age: bool,
        /// Show a hierarchical tree view of every cached repo and its files.
        ///
        /// Reuses the box-drawing connectors (`├──`, `└──`, `│   `) and
        /// dynamic-column alignment of `inspect --tree`. Composes with
        /// `--age`, which adds a last-modified column on each repo branch.
        #[arg(long, conflicts_with = "repo_id")]
        tree: bool,
        /// Order the summary by `size` (the default) or by `dup`, the bytes
        /// stored twice as duplicated copies.
        ///
        /// The `#` column stays each repo's rank by size, which is what
        /// `du <N>` takes.
        #[arg(long, value_enum, value_name = "KEY", conflicts_with_all = ["repo_id", "tree"])]
        sort: Option<DuSort>,
        /// Hash every duplicated copy and compare it with its blob.
        ///
        /// Duplicates are found by length, which is cheap and almost always
        /// right; this reads every copy (tens of GiB take minutes) and
        /// confirms each against the blob's `SHA256` name. Git-stored files,
        /// whose blob is named by a 40-digit git hash in most repos, are
        /// reported as unverifiable.
        #[arg(long, conflicts_with = "tree")]
        verify_duplicates: bool,
        /// Output disk usage as JSON (flat by default; `--tree` nests files per repo).
        #[arg(long)]
        json: bool,
        /// Exit non-zero when a repo's cache entry is a link that does not
        /// resolve (`TARGET MISSING`), after the usual output.
        ///
        /// A repo moved to another disk by `cache move` is a link to it; if
        /// that disk is unplugged, or its directory is renamed or deleted,
        /// the repo reads as empty (so does a link made before v0.14.0 when
        /// its disk gets another drive letter). Without this flag `du` still
        /// lists and flags it, and exits 0. With a repo argument, only that
        /// repo is checked.
        #[arg(long)]
        strict: bool,
    },
    /// Inspect tensor file headers (`.safetensors` / `.npz` / `.gguf` / `.pth`, remote or cached).
    ///
    /// Reads tensor metadata without downloading full weight data. Checks
    /// the local cache first and falls back to HTTP Range requests (`.npz`
    /// fetches only the archive directory and array headers — typically
    /// 100–200 KiB even on multi-hundred-MiB archives; `.gguf` fetches only
    /// the front-loaded metadata and tensor-info table; `.pth` fetches only
    /// the `data.pkl` pickle stream via the ZIP central directory — never
    /// the weight data in any case).
    #[command(after_help = "Examples:\n  \
        hf-fm inspect <repo>                                    # inspect every .safetensors in the repo\n  \
        hf-fm inspect <repo> --filter blocks.0.                 # matched tensor names (per shard/file)\n  \
        hf-fm inspect <repo> --list                             # list tensor files (no headers read)\n  \
        hf-fm inspect <repo> 3                                  # inspect file #3 from --list\n  \
        hf-fm inspect <repo> --pick                             # pick the file interactively\n  \
        hf-fm inspect <repo> fluxV13 --pick --dtypes            # substring narrows, then pick\n  \
        hf-fm inspect <repo> model.safetensors --tree           # hierarchical view of one file\n  \
        hf-fm inspect <repo> model.gguf --group-by 'blk.*.ffn_*_exps'  # MoE expert-byte rollup\n  \
        hf-fm inspect <repo> --check-gpu                        # GPU-fit verdict for the whole repo\n  \
        hf-fm inspect <repo> model.gguf                         # remote GGUF, no download (v0.11.2+)\n  \
        hf-fm inspect <repo> layer_9/width_16k/.../params.npz   # remote NPZ, no download (v0.11.0+)\n  \
        hf-fm inspect <repo> pytorch_model.pth                  # remote PTH, no download (v0.11.4+)\n\n\
        Indices returned by --list are stable as long as the repo has not\n\
        changed remotely between invocations. Pass --revision <sha> on both\n\
        --list and the follow-up run to lock the view end-to-end.\n\n\
        --check-gpu reads device 0's VRAM via hypomnesis (NVML / DXGI / Metal) and\n\
        reports a one-line fit verdict against the model's weight bytes.\n\
        Pass --check-gpu N to target a specific device.\n\n\
        For a walkthrough on a real 4-shard model, see\n\
        docs/tutorials/inspect-before-downloading.md\n\n\
        See also: hf-fm diff <A> <B>    # compare two repos' tensor layouts")]
    Inspect {
        /// The repository identifier (e.g., `"google/gemma-2-2b-it"`).
        repo_id: String,
        /// Specific tensor file (`.safetensors` / `.gguf` / `.npz` / `.pth`),
        /// numeric index from `--list`, or omit for all.
        filename: Option<String>,
        /// Read this precision variant of the weights, such as `fp16`, where the repo has it.
        ///
        /// In each folder, `model.fp16.safetensors` is read instead of
        /// `model.safetensors`. As in `diffusers`, a folder without the
        /// variant keeps its plain file and is named on stderr; a repo with
        /// no such file at all is an error. Applies to the whole-repo view.
        #[arg(long, value_name = "NAME", conflicts_with_all = ["filename", "list", "pick"])]
        variant: Option<String>,
        /// Git revision (branch, tag, or commit SHA).
        #[arg(long)]
        revision: Option<String>,
        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        #[arg(long)]
        token: Option<String>,
        /// Cache-only mode: fail if the file is not cached locally.
        #[arg(long)]
        cached: bool,
        /// Persist parsed remote headers to a local sidecar so repeat
        /// inspection of the same file skips the header's range requests.
        ///
        /// An entry under an hour old is used with no request at all, so a
        /// repeat call works through a rate limit, or offline. An older one
        /// is used once 2 requests confirm the file's etag is unchanged, and
        /// is then trusted for another hour; the `Source:` line says which.
        /// Saving an entry removes older ones for the same file and
        /// revision. Off by default — a plain remote `inspect` never touches local
        /// disk without this flag. Keyed on `(repo, revision, filename,
        /// etag)`; a changed etag on a later call is a cache miss, not a
        /// stale hit. Entries live under a `.hf-fm-header-cache/` sidecar
        /// directory next to the repo's normal cache tree (created on first
        /// use if the repo was never downloaded). Meaningless with
        /// `--cached` (which never does a remote fetch to cache in the
        /// first place), so the two conflict. Applies to the single-file
        /// inspect path only (a specific `FILENAME`, or an index resolved
        /// from `--list`) — the whole-repo, multi-shard aggregation path
        /// (bare `inspect <repo>`) does not cache per-shard yet.
        #[arg(long, conflicts_with = "cached")]
        cache_headers: bool,
        /// List supported tensor files in the repo (filename + size) and exit.
        ///
        /// Covers `.safetensors` / `.gguf` / `.npz` / `.pth`. Prints a numbered
        /// table; the `#` column can be used as the `filename` argument on a
        /// follow-up run (e.g. `hf-fm inspect <repo> 3`). Indices are
        /// alphabetical, so shard ordering is natural. No headers are read.
        #[arg(long, conflicts_with_all = ["filename", "no_metadata", "json", "filter", "dtypes", "limit", "tree", "group_by"])]
        list: bool,
        /// Pick the file to inspect interactively from a numbered list.
        ///
        /// With no `FILENAME`, offers every supported tensor file in the repo
        /// (`.safetensors` / `.gguf` / `.npz` / `.pth`). With a `FILENAME`,
        /// treats it as a case-insensitive substring filter: a unique match
        /// auto-resolves (with a `Resolving to <name>` note on stderr),
        /// several matches prompt for a numbered choice. Under `--pick` the
        /// `FILENAME` argument is never a numeric index. Requires an
        /// interactive terminal (stdin + stderr); non-interactive contexts
        /// should use `--list` + `hf-fm inspect <repo> <n>` instead. The
        /// prompt goes to stderr, so `--json` stdout can still be redirected.
        /// Composes with every rendering flag (`--tree`, `--dtypes`,
        /// `--filter`, `--limit`, `--check-gpu`, `--json`).
        #[arg(long, conflicts_with = "list")]
        pick: bool,
        /// Suppress the `Metadata:` line in human-readable output.
        #[arg(long)]
        no_metadata: bool,
        /// Output the full header as JSON instead of a human-readable table.
        #[arg(long)]
        json: bool,
        /// Show only tensors whose name contains this substring (case-insensitive).
        #[arg(long)]
        filter: Option<String>,
        /// Show a per-dtype summary instead of individual tensors.
        #[arg(long)]
        dtypes: bool,
        /// Roll up tensors by name-pattern match instead of per-dtype or per-tensor.
        ///
        /// Buckets tensors into MATCHED (name matches the glob) / OTHER,
        /// printing byte totals and percentages plus a per-MoE-layer average
        /// when exactly one numeric name segment varies among matched tensors
        /// (e.g. `blk.*.ffn_*_exps` on a GGUF `MoE` model). Uses `globset` glob
        /// syntax (`*`, `?`, `[...]`, `{...}`). Composes with `--filter` and
        /// `--limit` the same way `--dtypes` does — both are applied to the
        /// tensor list before the rollup is computed, so `--limit` narrows
        /// the population the rollup summarizes. Conflicts with `--dtypes`
        /// (both replace the per-tensor body with a different summary shape).
        #[arg(long, value_name = "PATTERN", conflicts_with = "dtypes")]
        group_by: Option<String>,
        /// Show only the first N tensors (applied after `--filter`).
        #[arg(long)]
        limit: Option<usize>,
        /// Show a hierarchical tree view grouped by dotted namespace prefix.
        ///
        /// Numeric sibling groups with identical structure are collapsed to
        /// `[0..N]` with a `×K` marker. Composes with `--filter` and `--json`.
        #[arg(long, conflicts_with_all = ["dtypes", "limit", "group_by"])]
        tree: bool,
        /// Show a GPU-fit verdict for the model weights against device `N` (default 0).
        ///
        /// Reads the device's total/free/used VRAM via `hypomnesis` (NVML on
        /// Linux/Windows, DXGI on Windows, Metal on macOS, with `nvidia-smi`
        /// as a fallback). Where no backend can read the device, prints a
        /// friendly note and skips the verdict — never fails the command. The verdict uses the
        /// **unfiltered** model totals; `--filter` and `--limit` only affect
        /// the printed tensor table. Composes with `--json` (adds a
        /// `gpu_check` object alongside the existing header schema).
        #[arg(
            long,
            num_args = 0..=1,
            default_missing_value = "0",
            value_name = "N",
            conflicts_with = "list"
        )]
        check_gpu: Option<u32>,
        /// KV-cache context length to fold into the `--check-gpu` verdict.
        ///
        /// Reads the model's `config.json` for the attention dimensions and
        /// estimates KV-cache bytes at this sequence length, then reports a
        /// real fit verdict against `weights + KV` instead of weights alone.
        /// Requires `--check-gpu`. Sliding-window models (Gemma, Mistral) are
        /// capped at their window; multi-head latent attention (`DeepSeek`,
        /// Kimi K2, GLM-5) is sized by its compressed cache, or skipped with a
        /// reason for a model type hf-fm has not checked. The KV element size tracks the model's
        /// activation dtype (`bf16` / `fp16`), independent of weight quant.
        #[arg(long, value_name = "N", requires = "check_gpu")]
        context: Option<u32>,
    },
    /// Peek at a small file's content — remote-only, no anamnesis dispatch.
    ///
    /// Reuses the same `HttpRangeReader` substrate as `inspect`, but for
    /// everything `inspect` doesn't cover: `config.yaml`, `README.md`,
    /// license texts, `.gz`-compressed sidecars. Never parses tensor
    /// headers — `hf-fm inspect` rejects `.safetensors`/`.gguf`/`.npz`/
    /// `.pth` files with a pointer back here.
    ///
    /// No `--cached` flag — the cached equivalent is
    /// `cat $(hf-fm cache path <REPO_ID>)/<FILE>` (`Get-Content` on
    /// `PowerShell`), which doesn't need duplicating.
    Peek {
        /// The repository identifier (e.g., `"google/gemma-2-2b-it"`).
        repo_id: String,
        /// The file to peek at (any path within the repo).
        filename: String,
        /// Git revision (branch, tag, or commit SHA).
        #[arg(long)]
        revision: Option<String>,
        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        #[arg(long)]
        token: Option<String>,
        /// Print only the first N lines (or bytes, with `--bytes`).
        #[arg(long, value_name = "N", conflicts_with = "tail")]
        head: Option<u64>,
        /// Print only the last N lines (or bytes, with `--bytes`).
        ///
        /// Lines mode does a backward chunk scan bounded by `--max`; bytes
        /// mode is a single Range-from-end request. Not supported with
        /// `--gunzip` (gzip is sequential) — decompress with `--head`
        /// instead and pipe through `tail`.
        #[arg(long, value_name = "N", conflicts_with_all = ["head", "gunzip"])]
        tail: Option<u64>,
        /// Count `--head`/`--tail` in bytes instead of lines.
        #[arg(long)]
        bytes: bool,
        /// Transparently gzip-decode the stream. Default on when the
        /// filename ends in `.gz`.
        #[arg(long, conflicts_with_all = ["no_gunzip", "tail"])]
        gunzip: bool,
        /// Disable gzip auto-detection for a `.gz`-suffixed filename.
        #[arg(long, conflicts_with = "gunzip")]
        no_gunzip: bool,
        /// Safety cap on content read (post-decompression). Rejects an
        /// oversized `cat`-mode peek (e.g. an accidental tensor file)
        /// instead of dumping partial binary output to the terminal.
        #[arg(long, value_name = "SIZE", value_parser = parse_size_arg, default_value = "10MiB")]
        max: u64,
    },
    /// List files in a remote `HuggingFace` repository (no download).
    ListFiles {
        /// The repository identifier (e.g., `"google/gemma-2-2b-it"`).
        repo_id: String,
        /// Git revision (branch, tag, or commit SHA).
        #[arg(long)]
        revision: Option<String>,
        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        #[arg(long)]
        token: Option<String>,
        /// Include glob pattern (repeatable).
        #[arg(long, action = clap::ArgAction::Append)]
        filter: Vec<String>,
        /// Exclude glob pattern (repeatable).
        #[arg(long, action = clap::ArgAction::Append)]
        exclude: Vec<String>,
        /// Filter preset (`safetensors`, `gguf`, `npz`, `pth`, `config-only`).
        #[arg(long, value_enum)]
        preset: Option<Preset>,
        /// Suppress the SHA256 column.
        #[arg(long)]
        no_checksum: bool,
        /// Show cache status for each file (complete, partial, or missing).
        #[arg(long)]
        show_cached: bool,
        /// Output the file list as JSON (full SHA256, regardless of `--no-checksum`).
        #[arg(long)]
        json: bool,
    },
    /// Manage the local `HuggingFace` cache.
    Cache {
        #[command(subcommand)]
        subcommand: CacheCommands,
    },
}

// EXHAUSTIVE: internal CLI dispatch enum; crate owns all variants
#[derive(Subcommand)]
enum CacheCommands {
    /// Remove interrupted downloads' temp files (`.chunked.part`, and the
    /// `.incomplete` files of `hf-hub` / `huggingface_hub`).
    CleanPartial {
        /// Repository identifier or numeric index (omit to clean all repos).
        repo_id: Option<String>,

        /// Skip confirmation prompt.
        #[arg(long)]
        yes: bool,

        /// Preview what would be removed without deleting.
        #[arg(long)]
        dry_run: bool,
    },
    /// Reclaim the duplicated copies: replace each snapshot file that holds
    /// the same bytes as its blob with a hard link to that blob.
    ///
    /// On Windows, files downloaded before v0.12.6 (and files the listing
    /// gives no SHA-256 for) are stored twice, as their blob and as a full copy
    /// in `snapshots/` (`du`'s `DUP` column); this keeps every model and frees
    /// the copies. Each copy is compared with its blob byte for byte
    /// before it is replaced, so the preview says "up to" and the result says
    /// what was reclaimed. With no repo, every cached model; models only. A
    /// numeric index is the `#` of the last `du`, and the repo each index
    /// resolved to is printed, `--yes` or not.
    Dedupe {
        /// Repository identifiers or numeric indexes from `du` output (omit for every cached model).
        repo_ids: Vec<String>,

        /// Skip confirmation prompt.
        #[arg(long)]
        yes: bool,

        /// Print what could be reclaimed, without reading any file, linking or prompting.
        #[arg(long)]
        dry_run: bool,

        /// Also hash each copy and check it against the `SHA256` its blob is
        /// named by (LFS files, and git-stored ones in a repo whose git hash
        /// is `SHA256`); a pair that does not match is left alone.
        #[arg(long)]
        verify: bool,
    },
    /// Delete cached repos by repo ID or numeric index.
    ///
    /// Every argument is resolved first, then the repos are deleted, so one
    /// bad argument removes nothing. A numeric index is the `#` of the last
    /// `du`, and shifts after each deletion; the repo each index resolved to
    /// is printed, `--yes` or not. A dataset or Space is addressed behind
    /// its Hub prefix (`datasets/org/name`, `spaces/org/name`).
    ///
    /// A repo moved to another disk behind a link loses the link only; its
    /// bytes stay, and `--with-target` deletes them too.
    Delete {
        /// Repository identifiers or numeric indexes from `du` output (one or more).
        #[arg(required = true, num_args = 1..)]
        repo_ids: Vec<String>,

        /// Skip confirmation prompt.
        #[arg(long)]
        yes: bool,

        /// Print what would be deleted and what it frees, without deleting
        /// or prompting.
        #[arg(long)]
        dry_run: bool,

        /// For a repo moved to another disk behind a link, delete the bytes
        /// at the link's target too.
        ///
        /// By default only the link is removed and the bytes stay where
        /// they are. The target must be a directory named like the repo's
        /// cache folder, and `--yes` does not skip the confirmation.
        #[arg(long)]
        with_target: bool,
    },
    /// Garbage-collect cached models by age and/or size budget.
    ///
    /// Requires at least one of `--older-than` or `--max-size`. When both
    /// are given, age eviction runs first; if the cache is still over the
    /// size budget, oldest non-protected repos are evicted next. Repos
    /// listed in `--except` are never evicted, and active partial
    /// downloads (`has_partial == true` with mtime in the last 60 minutes)
    /// are skipped to avoid racing with `hf-fm download`.
    #[command(group(
        ArgGroup::new("gc_criteria")
            .args(["older_than", "max_size"])
            .required(true)
            .multiple(true)
    ))]
    Gc {
        /// Evict repos with mtime older than this many days.
        #[arg(long, value_name = "DAYS")]
        older_than: Option<u64>,

        /// Hard cap on total cache size (e.g., `5GiB`, `500MiB`). Binary units only.
        #[arg(long, value_name = "SIZE", value_parser = parse_size_arg)]
        max_size: Option<u64>,

        /// Repository identifier to protect from eviction (repeatable).
        #[arg(long = "except", value_name = "REPO_ID", action = ArgAction::Append)]
        except: Vec<String>,

        /// Preview the eviction plan without deleting anything.
        #[arg(long)]
        dry_run: bool,

        /// Skip the confirmation prompt before deleting.
        #[arg(long)]
        yes: bool,

        /// List every kept repo in the preview (default: hidden for terseness).
        #[arg(long)]
        list_kept: bool,
    },
    /// Move a cached repo to another disk, leaving a link to it in the cache.
    ///
    /// The repo is copied to `<DIR>/<folder>` (e.g. `D:\hf-cache\models--org--name`),
    /// each file hashed with SHA-256 as it is copied and again when read
    /// back. The repo's cache entry is then replaced by a link to the copy (a
    /// junction on Windows, which needs no administrator rights; a symlink
    /// elsewhere), and the link is checked. Finally the original is deleted,
    /// or kept under `<cache>/.hf-fm-move/` with `--keep-original`. Tools
    /// that read the cache follow the link. An interrupted move resumes where
    /// it stopped when run again. A repo already moved moves again to a new
    /// `<DIR>`; `--back` brings it back into the cache; `--relink` points its
    /// link at a copy already at `<DIR>/<folder>`. A numeric index is the
    /// `#` of the last `du`, and the repo it resolved to is printed, `--yes`
    /// or not. A dataset or Space is addressed behind its Hub prefix
    /// (`datasets/org/name`, `spaces/org/name`).
    Move {
        /// Repository identifier or numeric index from `du` output.
        repo_id: String,

        /// Directory to move the repo into; it lands in `<DIR>/<folder>`,
        /// and `<DIR>` is created if missing. With `--relink`, the directory
        /// that already holds the copy at `<DIR>/<folder>`.
        #[arg(required_unless_present = "back", conflicts_with = "back")]
        dir: Option<PathBuf>,

        /// Bring a repo moved earlier back into the cache, replacing its link.
        #[arg(long)]
        back: bool,

        /// Keep the original instead of deleting it once the move is checked.
        ///
        /// A repo moved out of the cache keeps its original at
        /// `<cache>/.hf-fm-move/<folder>`, where `du` reports it apart; one
        /// moved again or back keeps the copy it moved from where it was.
        #[arg(long)]
        keep_original: bool,

        /// Point the repo's link at a copy already at `<DIR>/<folder>`, copying nothing.
        ///
        /// For a repo behind a link, live or dangling, whose bytes were copied
        /// there by other means (robocopy, Explorer, `cp`), as after moving to
        /// a new disk. Every file a SHA-256 name can check is hashed first,
        /// offline; a copy that differs from what a live link leads to is
        /// refused, since that may be a stale copy back on its old drive
        /// letter. Nothing is deleted.
        #[arg(long, conflicts_with_all = ["back", "keep_original"])]
        relink: bool,

        /// Skip confirmation prompt.
        #[arg(long)]
        yes: bool,

        /// Print what would be copied and changed, without copying, changing
        /// or prompting (with `--relink`, without hashing either).
        #[arg(long)]
        dry_run: bool,
    },
    /// Print the snapshot directory path for a cached model.
    ///
    /// Output is a bare path (no labels), suitable for shell substitution:
    /// `cd $(hf-fm cache path google/gemma-2-2b-it)`.
    ///
    /// Resolves the `main` ref by default; pass `--revision <REV>` to
    /// resolve a different branch, tag, or commit SHA.
    Path {
        /// Repository identifier or numeric index from `du` output.
        repo_id: String,
        /// Git revision (branch, tag, or commit SHA). Defaults to `main`.
        #[arg(long)]
        revision: Option<String>,
    },
    /// Re-verify `SHA256` digests of cached files against `HuggingFace` LFS metadata.
    ///
    /// Requires network access to fetch the expected digests. Files without
    /// LFS metadata (small git-stored files such as `config.json`) are
    /// skipped; one over 10 MiB, as in a Xet V2 repo, reads `NOT CHECKED` and
    /// is warned about. The command exits non-zero if any file fails verification,
    /// so it composes cleanly into CI / cron checks.
    Verify {
        /// Repository identifier or numeric index from `du` output.
        repo_id: String,

        /// Git revision (branch, tag, or commit SHA).
        #[arg(long)]
        revision: Option<String>,

        /// Authentication token (default: `HF_TOKEN`, else the token file `hf auth login` writes).
        #[arg(long)]
        token: Option<String>,
    },
}

// EXHAUSTIVE: internal CLI dispatch enum; crate owns all variants
#[derive(Clone, ValueEnum)]
enum Preset {
    Safetensors,
    Gguf,
    Npz,
    Pth,
    ConfigOnly,
}

// EXHAUSTIVE: internal CLI dispatch enum; crate owns all variants
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ShowColumn {
    /// Inline list of all tags from the model's metadata (free; already in the HF API payload).
    Tags,
    /// Total repository size, summed across all files. Requires one extra HTTP request per result.
    Size,
}

// EXHAUSTIVE: internal CLI dispatch enum; crate owns all variants
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ShowFamiliesColumn {
    /// Quant column read from each repo's cached `config.json`
    /// (`quantization_config.quant_method`); falls back to `gguf` for repos
    /// with a `.gguf` file in the snapshot.
    Quant,
}

/// Canonical kebab-case name for a [`Preset`], matching the value `clap` parses
/// from `--preset <NAME>` and the string stored in [`cache::Snapshot::preset`].
///
/// Single source of truth shared by the download-time snapshot writer, the
/// status-time snapshot reader, and the glob lookup
/// ([`hf_fetch_model::config::preset_globs`]).
const fn preset_name(preset: &Preset) -> &'static str {
    match preset {
        Preset::Safetensors => "safetensors",
        Preset::Gguf => "gguf",
        Preset::Npz => "npz",
        Preset::Pth => "pth",
        Preset::ConfigOnly => "config-only",
    }
}

/// Sorts a [`clap::Command`]'s subcommands alphabetically by assigning
/// ascending `display_order` values in sorted-name order. Recurses into
/// each subcommand so nested command trees (e.g., `cache …`) are sorted
/// at every level.
#[must_use]
fn sort_subcommands_alphabetically(mut cmd: clap::Command) -> clap::Command {
    let mut names: Vec<String> = cmd
        .get_subcommands()
        .map(|sc| sc.get_name().to_owned()) // BORROW: clap borrows sc; owned String outlives the closure
        .collect();
    names.sort();
    for (i, name) in names.iter().enumerate() {
        cmd = cmd.mut_subcommand(name, |sc| {
            sort_subcommands_alphabetically(sc).display_order(i)
        });
    }
    cmd
}

/// Stack size of the thread that parses the command line and runs the command.
///
/// The Windows main thread has 1 MiB, and in a debug build the `clap`
/// derive's command builder alone, with one frame holding every subcommand's
/// arguments, comes within a few arguments of it: adding the two flags of
/// `du` in v0.12.5 overflowed the stack before `--version` could print. A
/// worker with room to spare ends that for every flag still to come, in
/// release builds too, whose frames are smaller but not unbounded.
const MAIN_STACK_BYTES: usize = 16 * 1024 * 1024;

fn main() -> ExitCode {
    match std::thread::Builder::new()
        .name("hf-fm".to_owned()) // BORROW: explicit .to_owned() for &str → owned String
        .stack_size(MAIN_STACK_BYTES)
        .spawn(run_cli)
    {
        // A panic has printed its message on the worker; report it as the
        // runtime does for a panic on the main thread.
        Ok(worker) => worker.join().unwrap_or(ExitCode::from(101)),
        // No thread could be spawned: run on this one, as before.
        Err(_) => run_cli(),
    }
}

fn run_cli() -> ExitCode {
    let cmd = sort_subcommands_alphabetically(Cli::command());
    let matches = cmd.get_matches();
    let cli = match Cli::from_arg_matches(&matches) {
        Ok(cli) => cli,
        Err(e) => e.exit(),
    };

    // Extract --verbose from the active command context.
    // EXHAUSTIVE: non-download subcommands have no --verbose flag
    let verbose = match &cli.command {
        Some(Commands::DownloadFile { verbose, .. }) => *verbose,
        None => cli.download.verbose,
        Some(
            Commands::ListFamilies { .. }
            | Commands::Discover { .. }
            | Commands::Search { .. }
            | Commands::Quants { .. }
            | Commands::Info { .. }
            | Commands::Status { .. }
            | Commands::Diff { .. }
            | Commands::DiffConfig { .. }
            | Commands::Du { .. }
            | Commands::Inspect { .. }
            | Commands::Peek { .. }
            | Commands::ListFiles { .. }
            | Commands::Cache { .. },
        ) => false,
    };

    // Initialize tracing subscriber when --verbose is set.
    // Respects RUST_LOG if present, otherwise defaults to debug for hf_fetch_model.
    if verbose {
        let filter = EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| EnvFilter::new("hf_fetch_model=debug"));
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(false)
            .with_writer(std::io::stderr)
            .init();
    }

    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(FetchError::PartialDownload { path, failures }) => {
            eprintln!();
            eprintln!(
                "error: {} {} failed to download:",
                failures.len(),
                pluralize(failures.len(), "file", "files")
            );
            for f in &failures {
                eprintln!("  - {}: {}", f.filename, f.reason);
            }
            if let Some(p) = path {
                eprintln!();
                eprintln!("Partial download at: {}", p.display());
            }
            let any_retryable = failures.iter().any(|f| f.retryable);
            if any_retryable {
                eprintln!();
                eprintln!(
                    "hint: re-run the same command to retry failed files \
                     (already-downloaded files will be skipped)"
                );
            }
            ExitCode::FAILURE
        }
        Err(FetchError::RepoNotFound { ref repo_id }) => {
            // BORROW: explicit .clone() for owned String in Display formatting
            eprintln!(
                "error: {e}",
                e = FetchError::RepoNotFound {
                    repo_id: repo_id.clone()
                }
            );
            // Extract model name (part after '/') as a search hint.
            // BORROW: explicit .as_str() instead of Deref coercion
            let search_term = repo_id.split('/').nth(1).unwrap_or(repo_id.as_str());
            eprintln!("hint: try `hf-fm search {search_term}` to find matching models");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

// EXPLICIT: top-level CLI dispatch — one arm per subcommand; extracting helpers
// would hide the dispatch shape rather than clarify it.
#[allow(clippy::too_many_lines)]
fn run(cli: Cli) -> Result<(), FetchError> {
    match cli.command {
        // BORROW: explicit .as_deref() for owned → borrowed conversion
        Some(Commands::ListFamilies { show, tag }) => run_list_families(&show, tag.as_deref()),
        // BORROW: explicit .as_deref() for owned → borrowed conversion
        Some(Commands::Discover { limit, tag }) => run_discover(limit, tag.as_deref()),
        // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
        Some(Commands::Search {
            query,
            limit,
            exact,
            library,
            pipeline,
            tag,
            show,
            token,
        }) => run_search(
            query.as_str(),
            limit,
            exact,
            library.as_deref(),
            pipeline.as_deref(),
            tag.as_deref(),
            &show,
            token.as_deref(),
        ),
        // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
        Some(Commands::Quants {
            repo_id,
            fits,
            reserve,
            cache_headers,
            token,
            json,
        }) => run_quants(
            repo_id.as_str(),
            fits,
            reserve,
            cache_headers,
            token.as_deref(),
            json,
        ),
        // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
        Some(Commands::Info {
            repo_id,
            revision,
            token,
            json,
            lines,
        }) => run_info(
            repo_id.as_str(),
            revision.as_deref(),
            token.as_deref(),
            json,
            lines,
        ),
        // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
        Some(Commands::DownloadFile {
            verbose: _,
            repo_id,
            filename,
            revision,
            token,
            output_dir,
            chunk_threshold_mib,
            connections_per_file,
            timeout_per_file_secs,
            timeout_total_secs,
            dry_run,
            flat,
        }) => run_download_file(DownloadFileParams {
            repo_id: repo_id.as_str(),
            filename: filename.as_str(),
            revision: revision.as_deref(),
            token: token.as_deref(),
            output_dir,
            chunk_threshold_mib,
            connections_per_file,
            timeout_per_file_secs,
            timeout_total_secs,
            dry_run,
            flat,
        }),
        Some(Commands::Status {
            repo_id: Some(repo_id),
            revision,
            token,
            preset,
            json,
            // The repo's own dangling link is already an error in
            // `run_status`, `--strict` or not.
            strict: _,
            // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
        }) => run_status(
            resolve_status_arg(repo_id.as_str())?.as_str(),
            revision.as_deref(),
            token.as_deref(),
            preset.as_ref(),
            json,
        ),
        Some(Commands::Status {
            repo_id: None,
            json,
            strict,
            ..
        }) => run_status_all(json, strict),
        // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
        Some(Commands::Diff {
            repo_a,
            repo_b,
            revision_a,
            revision_b,
            variant_a,
            variant_b,
            token,
            cached,
            filter,
            summary,
            dtypes,
            collapse,
            limit,
            json,
        }) => run_diff(
            repo_a.as_str(),
            repo_b.as_str(),
            revision_a.as_deref(),
            revision_b.as_deref(),
            variant_a.as_deref(),
            variant_b.as_deref(),
            token.as_deref(),
            cached,
            filter.as_deref(),
            summary,
            dtypes,
            collapse,
            limit,
            json,
        ),
        // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
        Some(Commands::DiffConfig {
            repo_a,
            repo_b,
            revision_a,
            revision_b,
            token,
            cached,
            all,
            json,
        }) => run_diff_config(
            repo_a.as_str(),
            repo_b.as_str(),
            revision_a.as_deref(),
            revision_b.as_deref(),
            token.as_deref(),
            cached,
            all,
            json,
        ),
        // BORROW: explicit .as_str() for String → &str conversion
        Some(Commands::Du {
            repo_id: Some(repo_id),
            age: _,
            tree: _, // EXPLICIT: clap conflicts_with rejects --tree alongside repo_id
            sort: _, // EXPLICIT: clap conflicts_with rejects --sort alongside repo_id
            verify_duplicates,
            json,
            strict,
        }) => {
            // BORROW: explicit .as_str() instead of Deref coercion
            let (repo_type, resolved) = resolve_repo_arg(repo_id.as_str())?;
            run_du_repo(
                repo_type,
                resolved.as_str(),
                verify_duplicates,
                json,
                strict,
            )
        }
        Some(Commands::Du {
            repo_id: None,
            age,
            tree: true,
            sort: _, // EXPLICIT: clap conflicts_with rejects --sort alongside --tree
            verify_duplicates: _, // EXPLICIT: clap conflicts_with rejects --verify-duplicates alongside --tree
            json,
            strict,
        }) => run_du_tree(age, json, strict),
        Some(Commands::Du {
            repo_id: None,
            age,
            tree: false,
            sort,
            verify_duplicates,
            json,
            strict,
        }) => run_du(
            age,
            sort.unwrap_or(DuSort::Size),
            verify_duplicates,
            json,
            strict,
        ),
        // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
        Some(Commands::Inspect {
            repo_id,
            filename,
            variant,
            revision,
            token,
            cached,
            cache_headers,
            list,
            pick,
            no_metadata,
            json,
            filter,
            dtypes,
            group_by,
            limit,
            tree,
            check_gpu,
            context,
        }) => run_inspect(
            repo_id.as_str(),
            filename.as_deref(),
            variant.as_deref(),
            revision.as_deref(),
            token.as_deref(),
            cached,
            cache_headers,
            list,
            pick,
            no_metadata,
            json,
            filter.as_deref(),
            dtypes,
            group_by.as_deref(),
            limit,
            tree,
            check_gpu,
            context,
        ),
        // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
        Some(Commands::Peek {
            repo_id,
            filename,
            revision,
            token,
            head,
            tail,
            bytes,
            gunzip,
            no_gunzip,
            max,
        }) => run_peek(
            repo_id.as_str(),
            filename.as_str(),
            revision.as_deref(),
            token.as_deref(),
            head,
            tail,
            bytes,
            gunzip,
            no_gunzip,
            max,
        ),
        // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
        Some(Commands::ListFiles {
            repo_id,
            revision,
            token,
            filter,
            exclude,
            preset,
            no_checksum,
            show_cached,
            json,
        }) => run_list_files(
            repo_id.as_str(),
            revision.as_deref(),
            token.as_deref(),
            &filter,
            &exclude,
            preset.as_ref(),
            no_checksum,
            show_cached,
            json,
        ),
        // BORROW: explicit .as_str() for String → &str conversion
        Some(Commands::Cache { subcommand }) => match subcommand {
            CacheCommands::CleanPartial {
                repo_id,
                yes,
                dry_run,
            } => {
                let resolved = repo_id.map(|r| resolve_du_arg(r.as_str())).transpose()?;
                run_cache_clean_partial(resolved.as_deref(), yes, dry_run)
            }
            CacheCommands::Dedupe {
                repo_ids,
                yes,
                dry_run,
                verify,
            } => run_cache_dedupe(&repo_ids, yes, dry_run, verify),
            // BORROW: explicit .as_str() for String → &str conversion
            CacheCommands::Delete {
                repo_ids,
                yes,
                dry_run,
                with_target,
            } => run_cache_delete(&repo_ids, yes, dry_run, with_target),
            CacheCommands::Gc {
                older_than,
                max_size,
                except,
                dry_run,
                yes,
                list_kept,
            } => run_cache_gc(older_than, max_size, except, dry_run, yes, list_kept),
            // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
            CacheCommands::Move {
                repo_id,
                dir,
                back: _,
                keep_original,
                relink,
                yes,
                dry_run,
            } => {
                let flags = MoveFlags {
                    keep_original,
                    yes,
                    dry_run,
                };
                match (relink, dir.as_deref()) {
                    // BORROW: explicit .as_str() instead of Deref coercion
                    (true, Some(dir)) => run_cache_relink(repo_id.as_str(), dir, flags),
                    // `--relink` conflicts with `--back`, so clap requires `<DIR>`.
                    (true, None) => Err(FetchError::InvalidArgument(
                        // BORROW: explicit .to_owned() for &str → owned String
                        "--relink needs the directory that holds the copy".to_owned(),
                    )),
                    // BORROW: explicit .as_str() instead of Deref coercion
                    (false, dir) => run_cache_move(repo_id.as_str(), dir, flags),
                }
            }
            // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
            CacheCommands::Path { repo_id, revision } => {
                let resolved = resolve_du_arg(repo_id.as_str())?;
                run_cache_path(resolved.as_str(), revision.as_deref())
            }
            // BORROW: explicit .as_str()/.as_deref() for owned → borrowed conversions
            CacheCommands::Verify {
                repo_id,
                revision,
                token,
            } => {
                let resolved = resolve_du_arg(repo_id.as_str())?;
                run_cache_verify(resolved.as_str(), revision.as_deref(), token.as_deref())
            }
        },
        None => run_download(cli.download),
    }
}

/// Progress reporter for non-TTY contexts (pipes, CI).
///
/// Emits periodic one-line progress to stderr every 5 seconds or every 10%
/// of total size, whichever comes first.
struct NonTtyProgress {
    /// Timestamp of the last progress line emitted.
    last_report: Mutex<Instant>,
    /// Last reported 10%-bucket per file (to detect 10% boundary crossings).
    last_bucket: Mutex<HashMap<String, u64>>,
}

impl NonTtyProgress {
    fn new() -> Self {
        Self {
            last_report: Mutex::new(Instant::now()),
            last_bucket: Mutex::new(HashMap::new()),
        }
    }

    /// Handles a `ProgressEvent`, emitting a progress line to stderr when the
    /// reporting threshold is reached.
    fn handle(&self, event: &hf_fetch_model::progress::ProgressEvent) {
        // Skip completion events (the summary line handles those).
        if event.percent >= 100.0 {
            return;
        }

        // CAST: f64 → u64, precision loss acceptable; bucket index for 10% increments
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::as_conversions
        )]
        let bucket = (event.percent / 10.0) as u64;

        let elapsed_ok = self
            .last_report
            .lock()
            .is_ok_and(|guard| guard.elapsed().as_secs() >= 5);

        let bucket_crossed = self.last_bucket.lock().is_ok_and(|mut map| {
            // BORROW: explicit .clone() for owned String as HashMap key
            let prev = map.entry(event.filename.clone()).or_insert(0);
            if bucket > *prev {
                *prev = bucket;
                true
            } else {
                false
            }
        });

        if elapsed_ok || bucket_crossed {
            if let Ok(mut ts) = self.last_report.lock() {
                *ts = Instant::now();
            }
            // CAST: f64 → u64, precision loss acceptable; display-only percentage
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::as_conversions
            )]
            let pct = event.percent as u64;
            eprintln!(
                "[hf-fm] {}: {}/{} ({pct}%)",
                event.filename,
                format_size(event.bytes_downloaded),
                format_size(event.bytes_total)
            );
        }
    }
}

// EXPLICIT: linear composition of preset selection, builder overrides, output-dir
// handling, progress reporter wiring, runtime construction, and post-finalize
// messaging. Splitting would obscure the sequential setup flow.
#[allow(clippy::too_many_lines)]
fn run_download(args: DownloadArgs) -> Result<(), FetchError> {
    let dry_run = args.dry_run;

    let repo_id = args.repo_id.as_deref().ok_or_else(|| {
        FetchError::InvalidArgument(
            "REPO_ID is required for download. Usage: hf-fm <REPO_ID>".to_owned(),
        )
    })?;

    if !repo_id.contains('/') {
        return Err(FetchError::InvalidArgument(format!(
            "invalid REPO_ID \"{repo_id}\": expected \"org/model\" format (e.g., \"EleutherAI/pythia-1.4b\")"
        )));
    }

    if args.variant.is_some() && !matches!(args.preset, Some(Preset::Safetensors)) {
        return Err(FetchError::InvalidArgument(
            // BORROW: explicit .to_owned() for &str → owned String
            "--variant needs --preset safetensors".to_owned(),
        ));
    }

    if dry_run {
        return run_dry_run(repo_id, &args);
    }

    // Consume repo_id for the download path.
    // BORROW: explicit .to_owned() for &str → owned String
    let repo_id = repo_id.to_owned();
    let flat = args.flat;

    // When --flat, output_dir is the flat copy target, not the HF cache root.
    // BORROW: explicit .clone() for owned Option<PathBuf>
    let flat_target = if flat { args.output_dir.clone() } else { None };

    // Build FetchConfig from CLI args.
    let mut builder = preset_builder(args.preset.as_ref());

    if let Some(ref preset) = args.preset {
        warn_redundant_filters(preset, &args.filter);
    }

    if let Some(rev) = args.revision.as_deref() {
        builder = builder.revision(rev);
    }
    if let Some(variant) = args.variant.as_deref() {
        builder = builder.variant(variant);
    }
    // Without --token, the library resolves `HF_TOKEN` or the token file
    // itself, honouring `HF_HUB_DISABLE_IMPLICIT_TOKEN` (see `auth`).
    if let Some(tok) = args.token.as_deref() {
        builder = builder.token(tok);
    }
    for pattern in &args.filter {
        // BORROW: explicit .as_str() instead of Deref coercion
        builder = builder.filter(pattern.as_str());
    }
    for pattern in &args.exclude {
        // BORROW: explicit .as_str() instead of Deref coercion
        builder = builder.exclude(pattern.as_str());
    }
    if let Some(c) = args.concurrency {
        builder = builder.concurrency(c);
    }
    if let Some(ct) = args.chunk_threshold_mib {
        builder = builder.chunk_threshold(ct.saturating_mul(1024 * 1024));
    }
    if let Some(cpf) = args.connections_per_file {
        builder = builder.connections_per_file(cpf);
    }
    builder = apply_timeout_overrides(builder, args.timeout_per_file_secs, args.timeout_total_secs);
    if !flat && let Some(dir) = args.output_dir {
        builder = builder.output_dir(dir);
    }

    // Set up progress reporting: indicatif bars for TTY, periodic stderr for non-TTY.
    let is_tty = std::io::stderr().is_terminal();
    let indicatif = if is_tty {
        let p = Arc::new(IndicatifProgress::new());
        let handle = Arc::clone(&p);
        builder = builder.on_progress(move |e| handle.handle(e));
        Some(p)
    } else {
        let p = Arc::new(NonTtyProgress::new());
        let handle = Arc::clone(&p);
        builder = builder.on_progress(move |e| handle.handle(e));
        None
    };

    let config = builder.build()?;

    // Run the download using a new Tokio runtime.
    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    // The download itself reports only progress, so what the preset leaves out
    // is named here, before it starts.
    if matches!(args.preset, Some(Preset::Safetensors)) {
        let detailed = rt.block_on(hf_fetch_model::download_plan_detailed(
            // BORROW: explicit .as_str() instead of Deref coercion
            repo_id.as_str(),
            &config,
        ))?;
        print_plan_notes(&detailed);
    }

    let start = Instant::now();

    if flat {
        // --flat: download to cache, then copy to flat layout.
        let repo_id_for_snapshot = repo_id.clone();
        let outcome = rt.block_on(hf_fetch_model::download_files_with_config(repo_id, &config))?;
        let elapsed = start.elapsed();

        if let Some(ref p) = indicatif {
            p.finish();
        }

        // Snapshot sidecar — same best-effort write as the non-flat branch.
        if let Err(e) = write_download_snapshot(
            repo_id_for_snapshot.as_str(), // BORROW: explicit .as_str()
            args.preset.as_ref(),
            args.variant.as_deref(), // BORROW: explicit .as_deref()
            &args.filter,
            &args.exclude,
            args.revision.as_deref(), // BORROW: explicit .as_deref()
        ) {
            eprintln!("warning: could not write snapshot sidecar: {e}");
        }

        let file_map = outcome.inner();
        let target_dir = resolve_flat_target(flat_target.as_deref())?;
        let flat_paths = flatten_files(file_map, &target_dir)?;

        println!(
            "{} {} copied to {}:",
            flat_paths.len(),
            pluralize(flat_paths.len(), "file", "files"),
            target_dir.display()
        );
        for p in &flat_paths {
            println!("  {}", p.display());
        }
        print_download_summary(&target_dir, elapsed);
    } else {
        let repo_id_for_snapshot = repo_id.clone();
        let outcome = rt.block_on(hf_fetch_model::download_with_config(repo_id, &config))?;
        let elapsed = start.elapsed();

        // Finalize progress bar before printing to avoid interleaved output.
        if let Some(ref p) = indicatif {
            p.finish();
        }

        // Persist the per-repo `.hf-fm-snapshot.json` sidecar recording the
        // preset / filter / exclude that produced this cache state. `status`
        // later consults it to distinguish deliberately-skipped files from
        // genuinely-missing ones. Best-effort: snapshot failures are logged
        // to stderr but do not fail the download.
        if let Err(e) = write_download_snapshot(
            repo_id_for_snapshot.as_str(), // BORROW: explicit .as_str()
            args.preset.as_ref(),
            args.variant.as_deref(), // BORROW: explicit .as_deref()
            &args.filter,
            &args.exclude,
            args.revision.as_deref(), // BORROW: explicit .as_deref()
        ) {
            eprintln!("warning: could not write snapshot sidecar: {e}");
        }

        if outcome.is_cached() {
            println!("Cached at: {}", outcome.inner().display());
        } else {
            println!("Downloaded to: {}", outcome.inner().display());
            print_download_summary(outcome.inner(), elapsed);
        }
    }
    Ok(())
}

/// The library's builder for `preset`, or a plain one.
fn preset_builder(preset: Option<&Preset>) -> FetchConfigBuilder {
    match preset {
        Some(Preset::Safetensors) => Filter::safetensors(),
        Some(Preset::Gguf) => Filter::gguf(),
        Some(Preset::Npz) => Filter::npz(),
        Some(Preset::Pth) => Filter::pth(),
        Some(Preset::ConfigOnly) => Filter::config_only(),
        None => FetchConfig::builder(),
    }
}

/// Names, on stderr, the `.safetensors` files the preset leaves out, and how
/// to get them all.
fn print_plan_notes(detailed: &DetailedPlan) {
    print_left_out(
        None,
        &detailed.left_out,
        detailed.pipeline_unread.as_deref(),
        &detailed.variant_missing,
    );
    if !detailed.left_out.is_empty() {
        eprintln!("Hint: add --filter \"*.safetensors\" to include every file");
    }
}

/// Writes the per-repo `.hf-fm-snapshot.json` sidecar capturing the active
/// `--preset` / `--variant` / `--filter` / `--exclude` arguments for later consumption by
/// `hf-fm status`. Best-effort — propagates errors so the caller can decide
/// whether to warn (current callers warn but do not abort).
fn write_download_snapshot(
    repo_id: &str,
    preset: Option<&Preset>,
    variant: Option<&str>,
    filter: &[String],
    exclude: &[String],
    revision: Option<&str>,
) -> Result<(), FetchError> {
    let cache_root = cache::hf_cache_dir()?;
    let repo_dir = hf_fetch_model::cache_layout::repo_dir(&cache_root, repo_id);
    let snapshot = cache::Snapshot {
        version: cache::SNAPSHOT_VERSION,
        // BORROW: explicit .to_owned() — Snapshot owns its strings
        revision: revision.unwrap_or("main").to_owned(),
        preset: preset.map(|p| preset_name(p).to_owned()),
        filter: filter.to_vec(),
        exclude: exclude.to_vec(),
    };
    cache::write_snapshot_with_variant(&repo_dir, &snapshot, variant)
}

/// Displays a download plan without downloading anything.
fn run_dry_run(repo_id: &str, args: &DownloadArgs) -> Result<(), FetchError> {
    // Build FetchConfig from CLI args (same builder logic, minus on_progress).
    let mut builder = preset_builder(args.preset.as_ref());

    if let Some(ref preset) = args.preset {
        warn_redundant_filters(preset, &args.filter);
    }

    if let Some(rev) = args.revision.as_deref() {
        builder = builder.revision(rev);
    }
    if let Some(variant) = args.variant.as_deref() {
        builder = builder.variant(variant);
    }
    // Without --token, the library resolves `HF_TOKEN` or the token file
    // itself, honouring `HF_HUB_DISABLE_IMPLICIT_TOKEN` (see `auth`).
    if let Some(tok) = args.token.as_deref() {
        builder = builder.token(tok);
    }
    for pattern in &args.filter {
        // BORROW: explicit .as_str() instead of Deref coercion
        builder = builder.filter(pattern.as_str());
    }
    for pattern in &args.exclude {
        // BORROW: explicit .as_str() instead of Deref coercion
        builder = builder.exclude(pattern.as_str());
    }
    if let Some(ref dir) = args.output_dir {
        // BORROW: explicit .clone() for owned PathBuf
        builder = builder.output_dir(dir.clone());
    }

    let config = builder.build()?;

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    let detailed = rt.block_on(hf_fetch_model::download_plan_detailed(repo_id, &config))?;
    print_plan_notes(&detailed);
    let plan = detailed.plan;

    // Display header.
    println!("  Repo:     {}", plan.repo_id);
    println!("  Revision: {}", plan.revision);
    if args.preset.is_some() || !args.filter.is_empty() {
        println!("  Filter:   active (preset or --filter)");
    }
    if args.flat {
        let target = resolve_flat_target(args.output_dir.as_deref())?;
        println!(
            "  Flat:     {} (files will be copied here)",
            target.display()
        );
    }
    println!();

    render_download_plan(&plan)
}

/// Renders a [`DownloadPlan`]'s file table, byte summary, and (when not fully
/// cached) the recommended [`FetchConfig`] tuning block.
///
/// The shared body behind both `download --dry-run` ([`run_dry_run`]) and
/// `download-file --dry-run` ([`run_download_file_dry_run`]); each caller prints
/// its own header before delegating here so the table/summary stay identical.
///
/// # Errors
///
/// Returns [`FetchError::InvalidPattern`] if [`DownloadPlan::recommended_config`]
/// fails (should not happen — the recommended builder sets no glob patterns).
fn render_download_plan(plan: &DownloadPlan) -> Result<(), FetchError> {
    // Display file table.
    let fw = plan
        .files
        .iter()
        .map(|fp| fp.filename.len())
        .max()
        .unwrap_or(4)
        .max(4); // floor: "File".len()
    let row_width = fw + 2 + 10 + 2 + 11;
    println!("  {:<fw$} {:>10}  Status", "File", "Size");
    println!(
        "  {:\u{2500}<fw$} {:\u{2500}<10}  {:\u{2500}<12}",
        "", "", ""
    );
    for fp in &plan.files {
        let status = if fp.cached {
            "cached \u{2713}"
        } else {
            "to download"
        };
        println!(
            "  {:<fw$} {:>10}  {status}",
            fp.filename,
            format_size(fp.size)
        );
    }

    // Summary.
    println!("{:\u{2500}<row_width$}", "  ");
    let cached_count = plan.files.len() - plan.files_to_download();
    let to_dl = plan.files_to_download();
    println!(
        "  Total: {} ({} {}, {} cached, {} to download)",
        format_size(plan.total_bytes),
        plan.files.len(),
        pluralize(plan.files.len(), "file", "files"),
        cached_count,
        to_dl
    );
    println!("  Download: {}", format_size(plan.download_bytes));

    // Recommended config.
    if !plan.fully_cached() {
        let rec = plan.recommended_config()?;
        println!();
        println!("  Recommended config:");
        println!("    concurrency:        {}", rec.concurrency());
        println!("    connections/file:   {}", rec.connections_per_file());
        if rec.chunk_threshold() == u64::MAX {
            println!("    chunk threshold:  disabled (single-connection per file)");
        } else {
            println!(
                "    chunk threshold:  {} MiB",
                rec.chunk_threshold() / 1_048_576
            );
        }
    }

    Ok(())
}

/// Bundles CLI arguments for `download-file` to avoid too-many-arguments lint.
struct DownloadFileParams<'a> {
    repo_id: &'a str,
    filename: &'a str,
    revision: Option<&'a str>,
    token: Option<&'a str>,
    output_dir: Option<PathBuf>,
    chunk_threshold_mib: Option<u64>,
    connections_per_file: Option<usize>,
    timeout_per_file_secs: Option<u64>,
    timeout_total_secs: Option<u64>,
    dry_run: bool,
    flat: bool,
}

fn run_download_file(params: DownloadFileParams<'_>) -> Result<(), FetchError> {
    let DownloadFileParams {
        repo_id,
        filename,
        revision,
        token,
        output_dir,
        chunk_threshold_mib,
        connections_per_file,
        timeout_per_file_secs,
        timeout_total_secs,
        dry_run,
        flat,
    } = params;
    if !repo_id.contains('/') {
        return Err(FetchError::InvalidArgument(format!(
            "invalid REPO_ID \"{repo_id}\": expected \"org/model\" format (e.g., \"mntss/clt-gemma-2-2b-426k\")"
        )));
    }

    // Preview only — resolve the file list (single or glob) and render the
    // dry-run table without downloading. Handled before the glob dispatch so
    // both forms share one entry point.
    if dry_run {
        return run_download_file_dry_run(repo_id, filename, revision, token, output_dir, flat);
    }

    // Glob pattern: list repo files, filter, and download each match.
    if has_glob_chars(filename) {
        return run_download_file_glob(DownloadFileParams {
            repo_id,
            filename,
            revision,
            token,
            output_dir,
            chunk_threshold_mib,
            connections_per_file,
            timeout_per_file_secs,
            timeout_total_secs,
            dry_run,
            flat,
        });
    }

    // When --flat, output_dir is the flat copy target, not the HF cache root.
    // BORROW: explicit .clone() for owned Option<PathBuf>
    let flat_target = if flat { output_dir.clone() } else { None };

    // Build FetchConfig from CLI args.
    let mut builder = FetchConfig::builder();

    if let Some(rev) = revision {
        builder = builder.revision(rev);
    }
    // Without --token, the library resolves `HF_TOKEN` or the token file
    // itself, honouring `HF_HUB_DISABLE_IMPLICIT_TOKEN` (see `auth`).
    if let Some(tok) = token {
        builder = builder.token(tok);
    }
    if let Some(ct) = chunk_threshold_mib {
        builder = builder.chunk_threshold(ct.saturating_mul(1024 * 1024));
    }
    if let Some(cpf) = connections_per_file {
        builder = builder.connections_per_file(cpf);
    }
    builder = apply_timeout_overrides(builder, timeout_per_file_secs, timeout_total_secs);
    if !flat && let Some(dir) = output_dir {
        builder = builder.output_dir(dir);
    }

    // Set up progress reporting: indicatif bars for TTY, periodic stderr for non-TTY.
    let is_tty = std::io::stderr().is_terminal();
    let indicatif = if is_tty {
        let p = Arc::new(IndicatifProgress::new());
        let handle = Arc::clone(&p);
        builder = builder.on_progress(move |e| handle.handle(e));
        Some(p)
    } else {
        let p = Arc::new(NonTtyProgress::new());
        let handle = Arc::clone(&p);
        builder = builder.on_progress(move |e| handle.handle(e));
        None
    };

    let config = builder.build()?;

    // Run the download using a new Tokio runtime.
    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    // BORROW: explicit .to_owned() for &str → owned String
    let start = Instant::now();
    let outcome = rt.block_on(hf_fetch_model::download_file(
        repo_id.to_owned(),
        filename,
        &config,
    ))?;
    let elapsed = start.elapsed();

    // Finalize progress bar before printing to avoid interleaved output.
    if let Some(ref p) = indicatif {
        p.finish();
    }

    if flat {
        let target_dir = resolve_flat_target(flat_target.as_deref())?;
        let flat_path = flatten_single_file(outcome.inner(), &target_dir)?;
        println!("Copied to: {}", flat_path.display());
    } else if outcome.is_cached() {
        println!("Cached at: {}", outcome.inner().display());
    } else {
        println!("Downloaded to: {}", outcome.inner().display());
        print_download_summary(outcome.inner(), elapsed);
    }
    Ok(())
}

/// Renders the `download-file --dry-run` preview for a single file or glob
/// without downloading.
///
/// Resolves the target list by passing `filename` (a literal name or a glob) as
/// the lone include filter to `download_plan`, mirroring what a real
/// `download-file` would fetch, then prints a tailored `Repo` / `Revision`
/// (+ `Flat`) header and delegates to [`render_download_plan`] for the shared
/// file table. An explicit filename matching nothing is an error; a glob
/// matching nothing prints a notice and succeeds — matching the real paths.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] when an explicit (non-glob)
/// `filename` matches no file in the repository.
/// Returns [`FetchError::Http`] if the `HuggingFace` API listing request fails.
/// Returns [`FetchError::Io`] if the async runtime cannot be created.
fn run_download_file_dry_run(
    repo_id: &str,
    filename: &str,
    revision: Option<&str>,
    token: Option<&str>,
    output_dir: Option<PathBuf>,
    flat: bool,
) -> Result<(), FetchError> {
    // The filename (literal name or glob) is the lone include filter, mirroring
    // what a real download-file would fetch.
    let mut builder = FetchConfig::builder().filter(filename);

    if let Some(rev) = revision {
        builder = builder.revision(rev);
    }
    // Without --token, the library resolves `HF_TOKEN` or the token file
    // itself, honouring `HF_HUB_DISABLE_IMPLICIT_TOKEN` (see `auth`).
    if let Some(tok) = token {
        builder = builder.token(tok);
    }

    // When --flat, output_dir is the flat copy target, not the HF cache root,
    // so the plan keeps the default cache root in that case.
    // BORROW: explicit .clone() for owned Option<PathBuf>
    let flat_target = if flat { output_dir.clone() } else { None };
    if !flat && let Some(dir) = output_dir {
        builder = builder.output_dir(dir);
    }

    let config = builder.build()?;

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    let plan = rt.block_on(hf_fetch_model::download_plan(repo_id, &config))?;

    if plan.files.is_empty() {
        if has_glob_chars(filename) {
            println!("No files matched pattern \"{filename}\" in {repo_id}");
            return Ok(());
        }
        return Err(FetchError::InvalidArgument(format!(
            "\"{filename}\" not found in {repo_id}"
        )));
    }

    // Tailored header — no preset/--filter line; download-file's filename is
    // positional, not a glob-filter set.
    println!("  Repo:     {}", plan.repo_id);
    println!("  Revision: {}", plan.revision);
    if flat {
        let target = resolve_flat_target(flat_target.as_deref())?;
        println!(
            "  Flat:     {} (files will be copied here)",
            target.display()
        );
    }
    println!();

    render_download_plan(&plan)
}

/// Downloads files matching a glob pattern from a repository.
///
/// Lists all remote files, filters by the glob, and downloads each match
/// using the multi-file download pipeline.
fn run_download_file_glob(params: DownloadFileParams<'_>) -> Result<(), FetchError> {
    let DownloadFileParams {
        repo_id,
        filename: pattern,
        revision,
        token,
        output_dir,
        chunk_threshold_mib,
        connections_per_file,
        timeout_per_file_secs,
        timeout_total_secs,
        // EXPLICIT: dry-run is intercepted in run_download_file before this glob
        // path; only real downloads reach here.
        dry_run: _,
        flat,
    } = params;
    // When --flat, output_dir is the flat copy target, not the HF cache root.
    // BORROW: explicit .clone() for owned Option<PathBuf>
    let flat_target = if flat { output_dir.clone() } else { None };

    // Build FetchConfig with the glob pattern as an include filter.
    let mut builder = FetchConfig::builder().filter(pattern);

    if let Some(rev) = revision {
        builder = builder.revision(rev);
    }
    // Without --token, the library resolves `HF_TOKEN` or the token file
    // itself, honouring `HF_HUB_DISABLE_IMPLICIT_TOKEN` (see `auth`).
    if let Some(tok) = token {
        builder = builder.token(tok);
    }
    if let Some(ct) = chunk_threshold_mib {
        builder = builder.chunk_threshold(ct.saturating_mul(1024 * 1024));
    }
    if let Some(cpf) = connections_per_file {
        builder = builder.connections_per_file(cpf);
    }
    builder = apply_timeout_overrides(builder, timeout_per_file_secs, timeout_total_secs);
    if !flat && let Some(dir) = output_dir {
        builder = builder.output_dir(dir);
    }

    // Set up progress reporting: indicatif bars for TTY, periodic stderr for non-TTY.
    let is_tty = std::io::stderr().is_terminal();
    let indicatif = if is_tty {
        let p = Arc::new(IndicatifProgress::new());
        let handle = Arc::clone(&p);
        builder = builder.on_progress(move |e| handle.handle(e));
        Some(p)
    } else {
        let p = Arc::new(NonTtyProgress::new());
        let handle = Arc::clone(&p);
        builder = builder.on_progress(move |e| handle.handle(e));
        None
    };

    let config = builder.build()?;

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    // BORROW: explicit .to_owned() for &str → owned String
    let start = Instant::now();
    let outcome = rt.block_on(hf_fetch_model::download_files_with_config(
        repo_id.to_owned(),
        &config,
    ))?;
    let elapsed = start.elapsed();

    // Finalize progress bar before printing to avoid interleaved output.
    if let Some(ref p) = indicatif {
        p.finish();
    }

    let file_map = outcome.inner();
    if file_map.is_empty() {
        println!("No files matched pattern \"{pattern}\" in {repo_id}");
        return Ok(());
    }

    if flat {
        let target_dir = resolve_flat_target(flat_target.as_deref())?;
        let flat_paths = flatten_files(file_map, &target_dir)?;
        println!(
            "{} {} copied to {}:",
            flat_paths.len(),
            pluralize(flat_paths.len(), "file", "files"),
            target_dir.display()
        );
        for p in &flat_paths {
            println!("  {}", p.display());
        }
    } else {
        println!(
            "{} {} matched pattern \"{pattern}\":",
            file_map.len(),
            pluralize(file_map.len(), "file", "files")
        );
        for (name, path) in file_map {
            println!("  {name}: {}", path.display());
        }
    }

    // Summarize total download time.
    let elapsed_secs = elapsed.as_secs_f64();
    if elapsed_secs > 0.0 {
        println!("  completed in {elapsed_secs:.1}s");
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn run_list_families(show: &[ShowFamiliesColumn], tag: Option<&str>) -> Result<(), FetchError> {
    let show_quant = show.contains(&ShowFamiliesColumn::Quant);

    let cache_dir = cache::hf_cache_dir()?;
    let mut families = cache::list_cached_families()?;

    println!("Cache: {}", cache_dir.display());
    println!();

    if families.is_empty() {
        println!("No model families found in local cache.");
        return Ok(());
    }

    // Apply --tag filter (one HTTP request per cached repo, bounded to 8 concurrent).
    if let Some(tag_filter) = tag {
        let lower_tag = tag_filter.to_lowercase();
        // BORROW: explicit .clone() — fetch_tags_concurrent takes Vec<String>
        // because each spawned task needs an owned `'static` String.
        let repo_ids: Vec<String> = families
            .values()
            .flat_map(|entries| entries.iter().map(|e| e.repo_id.clone()))
            .collect();

        let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
            path: PathBuf::from("<runtime>"),
            source: e,
        })?;
        let tags_by_repo = rt.block_on(discover::fetch_tags_concurrent(repo_ids));

        for entries in families.values_mut() {
            entries.retain(|entry| {
                // BORROW: explicit .as_str() instead of Deref coercion
                let Some(tags) = tags_by_repo.get(entry.repo_id.as_str()) else {
                    return false;
                };
                tags.iter()
                    // BORROW: explicit .as_str() instead of Deref coercion
                    .any(|t| t.eq_ignore_ascii_case(lower_tag.as_str()))
            });
        }
        // Prune empty families.
        families.retain(|_, entries| !entries.is_empty());

        if families.is_empty() {
            println!("No cached families match tag {tag_filter:?}.");
            return Ok(());
        }
    }

    // Column widths.
    let fw = families
        .keys()
        .map(String::len)
        .max()
        .unwrap_or(6)
        .max(6) // floor: "Family".len()
        + 2;
    let mw = families
        .values()
        .flat_map(|entries| entries.iter().map(|e| e.repo_id.len()))
        .max()
        .unwrap_or(6)
        .max(6); // floor: "Models".len()
    // BORROW: explicit .as_deref() in the closure below for Option<String> → Option<&str>
    let qw = if show_quant {
        families
            .values()
            .flat_map(|entries| {
                entries
                    .iter()
                    .map(|e| e.quant_method.as_deref().unwrap_or("\u{2014}").len())
            })
            .max()
            .unwrap_or(5)
            .max(5) // floor: "Quant".len()
            + 2
    } else {
        0
    };

    // Header.
    if show_quant {
        println!("{:<fw$}{:<qw$}Models", "Family", "Quant");
        println!("{:-<fw$}{:-<qw$}{:-<mw$}", "", "", "");
    } else {
        println!("{:<fw$}Models", "Family");
        println!("{:-<fw$}{:-<mw$}", "", "");
    }

    // Body.
    for (model_type, entries) in &families {
        for (i, entry) in entries.iter().enumerate() {
            // BORROW: explicit .as_deref() for Option<String> → Option<&str>
            let quant_cell = entry.quant_method.as_deref().unwrap_or("\u{2014}");
            let family_cell = if i == 0 { model_type.as_str() } else { "" }; // BORROW: explicit .as_str()
            if show_quant {
                println!("{family_cell:<fw$}{quant_cell:<qw$}{}", entry.repo_id);
            } else {
                println!("{family_cell:<fw$}{}", entry.repo_id);
            }
        }
    }

    Ok(())
}

fn run_discover(limit: usize, tag: Option<&str>) -> Result<(), FetchError> {
    let families = cache::list_cached_families()?;
    let local_types: HashSet<String> = families.into_keys().collect();

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    let discovered = rt.block_on(discover::discover_new_families(&local_types, limit, tag))?;

    if discovered.is_empty() {
        match tag {
            Some(t) => println!("No new model families found with tag {t:?}."),
            None => println!("No new model families found."),
        }
        return Ok(());
    }

    match tag {
        Some(t) => {
            println!("New families with tag {t:?} not in local cache (top models by downloads):\n");
        }
        None => println!("New families not in local cache (top models by downloads):\n"),
    }
    let fw = discovered
        .iter()
        .map(|f| f.model_type.len())
        .max()
        .unwrap_or(6)
        .max(6) // floor: "Family".len()
        + 2;
    let mw = discovered
        .iter()
        .map(|f| f.top_model.len())
        .max()
        .unwrap_or(9)
        .max(9); // floor: "Top Model".len()
    println!("{:<fw$}Top Model", "Family");
    println!("{:-<fw$}{:-<mw$}", "", "");
    for family in &discovered {
        println!("{:<fw$}{}", family.model_type, family.top_model);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_search(
    query: &str,
    limit: usize,
    exact: bool,
    library: Option<&str>,
    pipeline: Option<&str>,
    tag: Option<&str>,
    show: &[ShowColumn],
    token: Option<&str>,
) -> Result<(), FetchError> {
    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    // BORROW: explicit String::from for Option<&str> → Option<String>
    let token = token.map(String::from);

    let show_tags = show.contains(&ShowColumn::Tags);
    let show_size = show.contains(&ShowColumn::Size);

    // When the query contains commas, treat both `,` and `/` as term separators
    // so that "mistralai/3B,12" becomes ["mistralai", "3B", "12"].
    // Without commas, just normalize `/` to space for the API query
    // so that "mistralai/3B" becomes "mistralai 3B" (broader API matching).
    let has_commas = query.contains(',');
    let normalized = if has_commas {
        query.replace('/', ",")
    } else {
        query.replace('/', " ")
    };

    // Split on `,` for multi-term filtering; first term goes to the API,
    // all terms are used for client-side filtering.
    let terms: Vec<&str> = normalized
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect();

    let api_query = terms.first().copied().unwrap_or(normalized.as_str()); // BORROW: explicit .as_str()

    let filter_terms: Vec<String> = terms.iter().map(|t| t.to_lowercase()).collect();

    // Oversample when filtering: request more from API to compensate for
    // client-side filtering that will discard non-matching results.
    let has_client_filter =
        filter_terms.len() > 1 || library.is_some() || pipeline.is_some() || tag.is_some();
    let api_limit = if has_client_filter {
        limit.saturating_mul(5)
    } else {
        limit
    };

    // BORROW: explicit .as_deref() for Option<String> → Option<&str>
    let results = rt.block_on(discover::search_models(
        api_query,
        api_limit,
        library,
        pipeline,
        tag,
        token.as_deref(),
    ))?;

    // Client-side filtering: only applied when there are multiple comma-separated
    // terms. Single-term queries trust the API results as-is.
    // Model IDs are normalized the same way as the query (slash → space) so that
    // mixed queries like "mistralai/3B,12" match "mistralai/Ministral-3-3B...".
    let has_multi_term = filter_terms.len() > 1;

    // Pre-normalize model IDs once (avoids re-allocating per result per term).
    let normalized_ids: Vec<String> = if has_multi_term {
        results
            .iter()
            .map(|r| r.model_id.replace('/', " ").to_lowercase())
            .collect()
    } else {
        Vec::new()
    };

    let filtered: Vec<&discover::SearchResult> = results
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            if !has_multi_term {
                return true;
            }
            // INDEX: i is bounded by results.len() via enumerate()
            #[allow(clippy::indexing_slicing)]
            let id_normalized = &normalized_ids[*i];
            filter_terms
                .iter()
                .all(|term| id_normalized.contains(term.as_str())) // BORROW: explicit .as_str()
        })
        .map(|(_, r)| r)
        .take(limit)
        .collect();

    // Fan out repo-size lookups (one HTTP request per result) when
    // `--show size` is set. Per-repo failures are silently dropped from the
    // map; rows whose `model_id` is absent render with "—" in the size cell.
    // `RepoSizeSummary` (not the plain `fetch_repo_sizes_concurrent`/u64
    // form) so a multi-quant repo renders a size range instead of a
    // meaningless total — see `discover::classify_gguf_files`.
    let size_by_repo: HashMap<String, discover::RepoSizeSummary> =
        if show_size && !filtered.is_empty() {
            // BORROW: explicit .clone() — fetch_repo_size_summaries_concurrent takes
            // Vec<String> because each spawned task needs an owned `'static` String.
            let repo_ids: Vec<String> = filtered.iter().map(|r| r.model_id.clone()).collect();
            // BORROW: explicit .as_deref() for Option<String> → Option<&str>
            rt.block_on(discover::fetch_repo_size_summaries_concurrent(
                repo_ids,
                token.as_deref(),
            ))?
        } else {
            HashMap::new()
        };

    if exact {
        // Exact match: compare against the original query (not normalized)
        let exact_match = filtered
            .iter()
            .find(|r| r.model_id.eq_ignore_ascii_case(query));

        if let Some(matched) = exact_match {
            println!("Exact match:\n");
            let size_summary = size_by_repo.get(matched.model_id.as_str()).copied(); // BORROW: explicit .as_str()
            print_search_result(
                matched,
                matched.model_id.len(),
                show_tags,
                show_size,
                size_summary,
            );

            // Fetch and display model card metadata
            match rt.block_on(discover::fetch_model_card(
                matched.model_id.as_str(), // BORROW: explicit .as_str()
            )) {
                Ok(card) => print_model_card(&card),
                Err(e) => eprintln!("\n  (could not fetch model card: {e})"),
            }
            // Discoverability cross-link: users who land on --exact often want
            // the longer-form view (full README, license fields) — point them
            // at `info` so they don't have to guess the next subcommand.
            println!("\n  See also: hf-fm info {}", matched.model_id);
        } else {
            println!("No exact match for \"{query}\".");
            if !filtered.is_empty() {
                println!("\nDid you mean:\n");
                let nw = filtered.iter().map(|r| r.model_id.len()).max().unwrap_or(0);
                for result in &filtered {
                    let size_summary = size_by_repo.get(result.model_id.as_str()).copied(); // BORROW: explicit .as_str()
                    print_search_result(result, nw, show_tags, show_size, size_summary);
                }
            }
        }
    } else {
        // Normal search display
        if filtered.is_empty() {
            println!("No models found matching \"{query}\".");
        } else {
            let nw = filtered.iter().map(|r| r.model_id.len()).max().unwrap_or(0);
            println!("Models matching \"{query}\" (by downloads):\n");
            for result in &filtered {
                let size_summary = size_by_repo.get(result.model_id.as_str()).copied(); // BORROW: explicit .as_str()
                print_search_result(result, nw, show_tags, show_size, size_summary);
            }
        }
    }

    Ok(())
}

fn print_search_result(
    result: &discover::SearchResult,
    name_width: usize,
    show_tags: bool,
    show_size: bool,
    size_summary: Option<discover::RepoSizeSummary>,
) {
    let suffix = match (&result.library_name, &result.pipeline_tag) {
        (Some(lib), Some(pipe)) => format!("  [{lib}, {pipe}]"),
        (Some(lib), None) => format!("  [{lib}]"),
        (None, Some(pipe)) => format!("  [{pipe}]"),
        (None, None) => String::new(),
    };
    // EXPLICIT: inline u64 == 1 check instead of pluralize(usize, …) — a
    // u64 → usize cast on 32-bit platforms could turn a value like 2^32+1
    // into 1 and produce the wrong word for a popular model.
    let downloads_label = if result.downloads == 1 {
        "download"
    } else {
        "downloads"
    };
    // Size column: predictable width, placed before the variable-width tag list.
    // Renders the formatted size when known, a min-to-max range for a
    // multi-quant repo (summing would imply a single download nobody would
    // make), "—" when --show size was requested but the per-repo lookup
    // failed, and nothing at all when --show size is off.
    let size_col = if show_size {
        match size_summary {
            Some(discover::RepoSizeSummary {
                quant_alternatives: true,
                size_min: Some(min),
                size_max: Some(max),
                ..
            }) => format!("  {} to {}", format_size(min), format_size(max)),
            Some(summary) => format!("  {}", format_size(summary.total)),
            None => "  \u{2014}".to_owned(), // BORROW: explicit .to_owned() — em-dash placeholder
        }
    } else {
        String::new()
    };
    // Tag column: shown verbatim when --show tags is set (the user opted in).
    let tags_col = if show_tags && !result.tags.is_empty() {
        format!("  tags: {}", result.tags.join(", "))
    } else {
        String::new()
    };
    println!(
        "  hf-fm {:<nw$} ({} {downloads_label}){suffix}{size_col}{tags_col}",
        result.model_id,
        format_downloads(result.downloads),
        nw = name_width,
    );
}

/// Internal glob for `llama.cpp`'s `MoE` expert-tensor naming convention,
/// used by `quants --fits` to plan CPU-expert-offload — never user-supplied
/// (contrast `inspect --group-by`, whose pattern always comes from the CLI).
const MOE_EXPERT_PATTERN: &str = "blk.*.*_exps.weight";

/// Approximate bits-per-weight for common `GGUF`/quant scheme tokens, most
/// specific first so e.g. `Q4_K_M` matches before the more general `Q4_K`
/// fallback would. Values are illustrative (`~`) — actual bits vary slightly
/// by tensor mix within a scheme; unrecognized tokens return `None` rather
/// than guessing.
const QUANT_SCHEME_BITS: &[(&str, f64)] = &[
    ("IQ1_S", 1.56),
    ("IQ1_M", 1.75),
    ("IQ2_XXS", 2.06),
    ("IQ2_XS", 2.31),
    ("IQ2_S", 2.5),
    ("IQ2_M", 2.7),
    ("Q2_K_S", 2.16),
    ("Q2_K", 2.63),
    ("IQ3_XXS", 3.06),
    ("IQ3_XS", 3.3),
    ("IQ3_S", 3.44),
    ("IQ3_M", 3.66),
    ("Q3_K_S", 3.44),
    ("Q3_K_M", 3.74),
    ("Q3_K_L", 4.03),
    ("Q3_K", 3.74),
    ("IQ4_XS", 4.25),
    ("IQ4_NL", 4.5),
    ("Q4_0", 4.5),
    ("Q4_1", 5.0),
    ("Q4_K_S", 4.58),
    ("Q4_K_M", 4.85),
    ("Q4_K", 4.85),
    ("Q5_0", 5.5),
    ("Q5_1", 6.0),
    ("Q5_K_S", 5.54),
    ("Q5_K_M", 5.68),
    ("Q5_K", 5.68),
    ("Q6_K", 6.56),
    ("Q8_0", 8.5),
    ("BF16", 16.0),
    ("F16", 16.0),
    ("F32", 32.0),
    ("NVFP4", 4.0),
    ("MXFP4", 4.0),
    ("FP8", 8.0),
    ("INT8", 8.0),
    ("INT4", 4.0),
];

/// Looks up an approximate bits-per-weight figure from a `GGUF` filename or
/// quant-suffixed repo name (e.g. `"...-Q4_K_M.gguf"` or
/// `"Laguna-XS-2.1-NVFP4"`), matching case-insensitively against
/// [`QUANT_SCHEME_BITS`]. Returns `None` when no known scheme token appears.
fn bits_for_artifact(name: &str) -> Option<f64> {
    // BORROW: explicit .to_ascii_uppercase() for case-insensitive token match
    let upper = name.to_ascii_uppercase();
    QUANT_SCHEME_BITS
        .iter()
        .find(|(token, _)| upper.contains(token))
        .map(|(_, bits)| *bits)
}

/// One row of a `quants` table: either a single `.gguf` file, or (for a
/// candidate with no `.gguf` file) the whole repo's summed `.safetensors`
/// bytes under the repo's short name as a pseudo-artifact.
#[derive(Clone)]
struct QuantArtifactRow {
    /// The `.gguf` filename, or the repo's short name for a safetensors-only candidate.
    artifact: String,
    /// Byte size of this artifact.
    size: u64,
    /// The owning repository identifier.
    repo: String,
    /// Whether `artifact` names an actual `.gguf` file — offload planning
    /// (`--fits`) only applies to these.
    is_gguf: bool,
    /// Approximate bits-per-weight, when a known quant scheme token was found.
    bits: Option<f64>,
    /// Backlink verification outcome for the owning candidate repo.
    verification: discover::QuantVerification,
}

/// Flattens discovered candidates into one row per `.gguf` file (or one
/// aggregate row per safetensors-only candidate), sorted by size ascending.
fn build_quant_rows(candidates: Vec<discover::QuantCandidate>) -> Vec<QuantArtifactRow> {
    let mut rows = Vec::new();
    for candidate in candidates {
        let gguf_files: Vec<&repo::RepoFile> = candidate
            .files
            .iter()
            .filter(|f| discover::is_gguf_filename(&f.filename))
            .collect();

        if gguf_files.is_empty() {
            let total: u64 = candidate
                .files
                .iter()
                .filter(|f| f.filename.to_ascii_lowercase().ends_with(".safetensors"))
                .filter_map(|f| f.size)
                .fold(0u64, u64::saturating_add);
            if total == 0 {
                continue; // EXPLICIT: no recognized weight files in this repo, nothing to show
            }
            // BORROW: explicit .rsplit + unwrap_or for "org/name" → "name"
            let short_name = candidate
                .repo_id
                .rsplit('/')
                .next()
                .unwrap_or(candidate.repo_id.as_str());
            rows.push(QuantArtifactRow {
                // BORROW: explicit .to_owned() for &str → owned String field
                artifact: short_name.to_owned(),
                size: total,
                bits: bits_for_artifact(&candidate.repo_id),
                is_gguf: false,
                repo: candidate.repo_id.clone(),
                verification: candidate.verification.clone(),
            });
            continue;
        }

        for f in &gguf_files {
            rows.push(QuantArtifactRow {
                artifact: f.filename.clone(),
                size: f.size.unwrap_or(0),
                bits: bits_for_artifact(&f.filename),
                is_gguf: true,
                repo: candidate.repo_id.clone(),
                verification: candidate.verification.clone(),
            });
        }
    }
    rows.sort_by_key(|r| r.size);
    rows
}

/// The `--fits` outcome for one [`QuantArtifactRow`].
#[derive(Debug, Clone)]
enum FitVerdict {
    /// Fits under `budget - reserve` at full residency; never inspected.
    FullGpu,
    /// Over budget, but `n_cpu_moe` layers of `MoE` experts can move to
    /// system RAM to bring the resident footprint under budget.
    Offload {
        n_cpu_moe: u32,
        moved_bytes: u64,
        resident_bytes: u64,
    },
    /// Over budget with no rescue: not a `MoE` file, no experts to offload,
    /// offloading every expert still leaves it over budget, or the header
    /// fetch needed to compute the plan failed.
    DoesNotFit { reason: String },
}

/// Bound on simultaneous in-flight header inspections for `--fits`, matching
/// the concurrency every other per-repo network fan-out in this crate uses
/// (`discover::discover_quant_siblings`, `discover::fan_out_bounded`).
const FITS_INSPECT_CONCURRENCY: usize = 8;

/// Computes the `--fits` verdict for a row that needs no header inspection
/// at all — already under `budget - reserve`, or a non-`.gguf` format with
/// no offload mechanism to plan around. `None` means the row's fate
/// genuinely depends on a header fetch.
///
/// Factored out of [`compute_fit_verdict`] so [`compute_fit_verdicts_concurrent`]
/// can resolve these rows synchronously, before ever spawning a fan-out task
/// for them — the cost bound `--fits` was designed around (only rows where
/// the answer is in doubt trigger a header fetch) applies just as much to
/// task-spawn overhead as it does to network requests.
fn trivial_fit_verdict(row: &QuantArtifactRow, budget: u64, reserve: u64) -> Option<FitVerdict> {
    let budget_after_reserve = budget.saturating_sub(reserve);
    if row.size <= budget_after_reserve {
        return Some(FitVerdict::FullGpu);
    }
    if !row.is_gguf {
        // BORROW: explicit .to_owned() for &str → owned String field
        return Some(FitVerdict::DoesNotFit {
            reason: "no offload mechanism for this format".to_owned(),
        });
    }
    None
}

/// Computes the `--fits` verdict for every row in `rows`, through the shared
/// [`discover::fan_out_bounded`] scaffold ([`FITS_INSPECT_CONCURRENCY`]
/// permits) rather than one at a time.
///
/// Rows [`trivial_fit_verdict`] already resolves never reach the fan-out at
/// all — only rows where the answer is in doubt spawn a task. Returns
/// verdicts in the same order as `rows` (index-aligned), regardless of
/// completion order, and how many of the inspected headers came from the
/// header cache (always 0 without `cache_headers`).
async fn compute_fit_verdicts_concurrent(
    rows: &[QuantArtifactRow],
    budget: u64,
    reserve_bytes: u64,
    token: Option<&str>,
    cache_headers: bool,
) -> (Vec<FitVerdict>, usize) {
    let mut verdicts: Vec<Option<FitVerdict>> = Vec::with_capacity(rows.len());
    let mut needs_inspection: Vec<(usize, QuantArtifactRow)> = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        if let Some(verdict) = trivial_fit_verdict(row, budget, reserve_bytes) {
            verdicts.push(Some(verdict));
        } else {
            verdicts.push(None);
            // BORROW: explicit .clone() so each spawned task owns its row;
            // rows are cheap (one small struct per candidate artifact) and
            // each task only ever touches its own row, so per-task cloning
            // from a shared `Arc<[QuantArtifactRow]>` would cost the same
            // without the indirection.
            needs_inspection.push((index, row.clone()));
        }
    }

    // BORROW: explicit String::from for Option<&str> -> Option<String>, so
    // each spawned task can own a copy of the token independently of the
    // caller's borrow, which does not outlive this function.
    let token_owned = token.map(String::from);
    let results = discover::fan_out_bounded(
        needs_inspection,
        FITS_INSPECT_CONCURRENCY,
        move |(index, row)| {
            let token_owned = token_owned.clone();
            async move {
                let (verdict, from_cache) = compute_fit_verdict(
                    &row,
                    budget,
                    reserve_bytes,
                    token_owned.as_deref(),
                    cache_headers,
                )
                .await;
                Some((index, verdict, from_cache))
            }
        },
    )
    .await;

    let mut from_cache_count = 0;
    // EXPLICIT: slots each verdict into its row's index while counting the
    // header-cache hits; two writes per item read better as a loop.
    for (index, verdict, from_cache) in results.into_iter().flatten() {
        if from_cache {
            from_cache_count += 1;
        }
        if let Some(slot) = verdicts.get_mut(index) {
            *slot = Some(verdict);
        }
    }

    let verdicts = verdicts
        .into_iter()
        .map(|slot| {
            slot.unwrap_or_else(|| FitVerdict::DoesNotFit {
                // BORROW: explicit .to_owned() for &str -> owned String field
                reason: "offload check task did not run".to_owned(),
            })
        })
        .collect();
    (verdicts, from_cache_count)
}

/// Computes the `--fits` verdict for one row.
///
/// Rows [`trivial_fit_verdict`] resolves are never inspected — this is the
/// cost bound `--fits` was designed around: only the rows where the answer
/// is actually in doubt trigger a header fetch. Offload planning applies the
/// fixed internal [`MOE_EXPERT_PATTERN`] (`llama.cpp`'s own `MoE`
/// expert-tensor naming convention), never a user-supplied pattern.
///
/// The header comes through [`inspect_remote_with_cache`], which with
/// `cache_headers` off is exactly the `inspect_gguf` call it replaced, and
/// with it on consults and fills the header cache. Returns the verdict and
/// whether the header came from that cache.
async fn compute_fit_verdict(
    row: &QuantArtifactRow,
    budget: u64,
    reserve: u64,
    token: Option<&str>,
    cache_headers: bool,
) -> (FitVerdict, bool) {
    if let Some(verdict) = trivial_fit_verdict(row, budget, reserve) {
        return (verdict, false);
    }
    let budget_after_reserve = budget.saturating_sub(reserve);

    let (info, source, _stats) = match inspect_remote_with_cache(
        &row.repo,
        &row.artifact,
        None,
        token,
        false,
        true,
        false,
        cache_headers,
    )
    .await
    {
        Ok(v) => v,
        Err(e) => {
            let verdict = FitVerdict::DoesNotFit {
                reason: format!("offload plan unavailable: {e}"),
            };
            return (verdict, false);
        }
    };
    let from_cache = matches!(source, inspect::InspectSource::CachedHeader { .. });
    (
        plan_from_header(&info, row.size, budget_after_reserve),
        from_cache,
    )
}

/// Turns an inspected GGUF header into the `--fits` verdict: rolls up its
/// `MoE` expert tensors and plans how many layers to offload.
fn plan_from_header(
    info: &inspect::SafetensorsHeaderInfo,
    total_bytes: u64,
    budget_after_reserve: u64,
) -> FitVerdict {
    // BORROW: explicit .to_owned() for &str → owned String field
    let Ok(matcher) = compile_group_by_pattern(MOE_EXPERT_PATTERN) else {
        return FitVerdict::DoesNotFit {
            reason: "internal offload pattern failed to compile".to_owned(),
        };
    };
    let rollup = compute_group_by_rollup(&info.tensors, &matcher);
    // BORROW: explicit .to_owned() for &str → owned String field
    let (Some(layer_count), Some(per_layer)) = (rollup.layer_count, rollup.per_layer_bytes) else {
        return FitVerdict::DoesNotFit {
            reason: "no MoE experts to offload".to_owned(),
        };
    };
    if per_layer == 0 {
        // BORROW: explicit .to_owned() for &str → owned String field
        return FitVerdict::DoesNotFit {
            reason: "no MoE experts to offload".to_owned(),
        };
    }

    compute_offload_plan(
        total_bytes,
        rollup.matched_bytes,
        layer_count,
        per_layer,
        budget_after_reserve,
    )
}

/// Pure offload-plan arithmetic, factored out of [`plan_from_header`] so it
/// can be unit tested without a network-backed header fetch.
///
/// `total_bytes` is the whole artifact's size, `matched_bytes` the summed
/// `MoE` expert bytes (from [`compute_group_by_rollup`]), `layer_count` and
/// `per_layer_bytes` its derived layer split, and `budget_after_reserve` the
/// resident-byte ceiling (`--fits` minus `--reserve`). Offloading `N` layers
/// leaves `total_bytes - N * per_layer_bytes` resident; the minimum viable
/// `N` is `ceil((total_bytes - budget_after_reserve) / per_layer_bytes)`,
/// clamped to `[0, layer_count]` since there is no such thing as offloading
/// more layers than the model has.
fn compute_offload_plan(
    total_bytes: u64,
    matched_bytes: u64,
    layer_count: usize,
    per_layer_bytes: u64,
    budget_after_reserve: u64,
) -> FitVerdict {
    let shortfall = total_bytes.saturating_sub(budget_after_reserve);
    let n = shortfall.div_ceil(per_layer_bytes);
    // CAST: usize -> u64, layer_count is a small tensor-name-derived count
    #[allow(clippy::as_conversions)]
    let layer_count = layer_count as u64;
    let n = n.min(layer_count);
    let moved = n.saturating_mul(per_layer_bytes);
    let resident = total_bytes.saturating_sub(moved);

    if resident > budget_after_reserve {
        FitVerdict::DoesNotFit {
            reason: format!(
                "does not fit even with full expert offload ({} non-expert weight)",
                format_size(total_bytes.saturating_sub(matched_bytes))
            ),
        }
    } else {
        // CAST: u64 -> u32, n is clamped to layer_count, a small model-layer count
        #[allow(clippy::as_conversions, clippy::cast_possible_truncation)]
        let n_cpu_moe = n as u32;
        FitVerdict::Offload {
            n_cpu_moe,
            moved_bytes: moved,
            resident_bytes: resident,
        }
    }
}

/// Prints the human-readable `quants` table, with RESIDENT/PLAN columns
/// swapped in for REPO/BITS when `--fits` was passed.
fn print_quants_table(rows: &[QuantArtifactRow], fits: Option<&[FitVerdict]>) {
    let aw = rows
        .iter()
        .map(|r| r.artifact.len())
        .max()
        .unwrap_or(8)
        .max(8); // floor: "ARTIFACT".len()

    println!();
    if let Some(verdicts) = fits {
        println!(
            "  {:<aw$} {:>10} {:>10}  PLAN",
            "ARTIFACT", "SIZE", "RESIDENT"
        );
        for (row, verdict) in rows.iter().zip(verdicts) {
            let (resident, plan) = match verdict {
                // BORROW: explicit .to_owned() for &str → owned String
                FitVerdict::FullGpu => (format_size(row.size), "full GPU".to_owned()),
                FitVerdict::Offload {
                    n_cpu_moe,
                    moved_bytes,
                    resident_bytes,
                } => (
                    format_size(*resident_bytes),
                    format!(
                        "--n-cpu-moe {n_cpu_moe}  ({} -> RAM)",
                        format_size(*moved_bytes)
                    ),
                ),
                // BORROW: explicit .to_owned() — em-dash placeholder
                FitVerdict::DoesNotFit { reason } => {
                    ("\u{2014}".to_owned(), format!("does not fit ({reason})"))
                }
            };
            println!(
                "  {:<aw$} {:>10} {:>10}  {plan}",
                row.artifact,
                format_size(row.size),
                resident,
            );
        }
    } else {
        let rw = rows.iter().map(|r| r.repo.len()).max().unwrap_or(4).max(4); // floor: "REPO".len()
        println!(
            "  {:<aw$} {:>10}  {:<rw$}  BITS",
            "ARTIFACT", "SIZE", "REPO"
        );
        for row in rows {
            // BORROW: explicit .to_owned() for &str → owned String
            let bits = row
                .bits
                .map_or_else(|| "?".to_owned(), |b| format!("~{b:.1}"));
            println!(
                "  {:<aw$} {:>10}  {:<rw$}  {bits}",
                row.artifact,
                format_size(row.size),
                row.repo,
            );
        }
    }
}

/// Backlink verification outcome, as rendered in `quants --json`.
#[derive(serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum VerificationJson {
    Verified,
    Unverified,
    CheckFailed,
}

/// The `--fits` outcome for one row, as rendered in `quants --json`.
#[derive(serde::Serialize)]
struct FitJson {
    fits: bool,
    resident_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    n_cpu_moe: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    moved_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

/// One row of `quants --json`.
#[derive(serde::Serialize)]
struct QuantRowJson<'a> {
    artifact: &'a str,
    size_bytes: u64,
    repo: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    bits: Option<f64>,
    verification: VerificationJson,
    #[serde(skip_serializing_if = "Option::is_none")]
    verification_note: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fit: Option<FitJson>,
}

/// JSON shape emitted by `quants`/`quants --fits`.
#[derive(serde::Serialize)]
struct QuantsJson<'a> {
    repo_id: &'a str,
    artifacts: Vec<QuantRowJson<'a>>,
}

/// Emits `quants`/`quants --fits` output as JSON.
fn print_quants_json(
    repo_id: &str,
    rows: &[QuantArtifactRow],
    fits: Option<&[FitVerdict]>,
) -> Result<(), FetchError> {
    let artifacts: Vec<QuantRowJson<'_>> = rows
        .iter()
        .enumerate()
        .map(|(i, row)| {
            // BORROW: explicit .as_str() instead of Deref coercion
            let (verification, verification_note) = match &row.verification {
                discover::QuantVerification::Verified => (VerificationJson::Verified, None),
                discover::QuantVerification::CheckFailed(reason) => {
                    (VerificationJson::CheckFailed, Some(reason.as_str()))
                }
                // `Unverified`, plus any future variant `QuantVerification`'s
                // `#[non_exhaustive]` might add — both render as "unverified"
                // rather than failing to compile or panicking.
                discover::QuantVerification::Unverified | _ => (VerificationJson::Unverified, None),
            };
            let fit = fits.and_then(|v| v.get(i)).map(|verdict| match verdict {
                FitVerdict::FullGpu => FitJson {
                    fits: true,
                    resident_bytes: row.size,
                    n_cpu_moe: None,
                    moved_bytes: None,
                    reason: None,
                },
                FitVerdict::Offload {
                    n_cpu_moe,
                    moved_bytes,
                    resident_bytes,
                } => FitJson {
                    fits: true,
                    resident_bytes: *resident_bytes,
                    n_cpu_moe: Some(*n_cpu_moe),
                    moved_bytes: Some(*moved_bytes),
                    reason: None,
                },
                FitVerdict::DoesNotFit { reason } => FitJson {
                    fits: false,
                    resident_bytes: row.size,
                    n_cpu_moe: None,
                    moved_bytes: None,
                    reason: Some(reason.clone()),
                },
            });
            QuantRowJson {
                // BORROW: explicit .as_str() instead of Deref coercion
                artifact: row.artifact.as_str(),
                size_bytes: row.size,
                // BORROW: explicit .as_str() instead of Deref coercion
                repo: row.repo.as_str(),
                bits: row.bits,
                verification,
                verification_note,
                fit,
            }
        })
        .collect();

    let serialized = serde_json::to_string_pretty(&QuantsJson { repo_id, artifacts })
        .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?;
    println!("{serialized}");
    Ok(())
}

/// Runs `hf-fm quants <REPO_ID> [--fits SIZE] [--reserve SIZE] [--json]`.
fn run_quants(
    repo_id: &str,
    fits: Option<u64>,
    reserve: Option<u64>,
    cache_headers: bool,
    token: Option<&str>,
    json: bool,
) -> Result<(), FetchError> {
    // BORROW: explicit String::from for Option<&str> → Option<String>
    let owned_token = token.map(String::from);

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    eprintln!("Searching for quant siblings of {repo_id}...");
    let client = hf_fetch_model::build_client(owned_token.as_deref())?;
    let candidates = rt.block_on(discover::discover_quant_siblings(
        repo_id,
        owned_token.as_deref(),
        &client,
    ))?;

    let repo_count = candidates.len();
    let verified_count = candidates
        .iter()
        .filter(|c| matches!(c.verification, discover::QuantVerification::Verified))
        .count();
    eprintln!("{repo_count} repos found, {verified_count} verified via GGUF backlink");

    let rows = build_quant_rows(candidates);
    if rows.is_empty() {
        // `--json` must still emit valid JSON on the empty-result path
        // rather than this human-readable hint — the exact `--json`-safety
        // pattern the v0.12.0 `diff --json` empty-repo fix established.
        if json {
            return print_quants_json(repo_id, &rows, None);
        }
        println!("No quant siblings found for {repo_id}.");
        println!(
            "Hint: quant repos are discovered by naming convention (<base>-<SCHEME>) — try `hf-fm search {repo_id}` for a broader view."
        );
        return Ok(());
    }

    let verdicts: Option<Vec<FitVerdict>> = if let Some(budget) = fits {
        let reserve_bytes = reserve.unwrap_or(0);
        // Same predicate `compute_fit_verdicts_concurrent` partitions rows
        // on — a row `trivial_fit_verdict` resolves never reaches the
        // bounded fan-out, so this count is exactly what gets inspected.
        let inspected = rows
            .iter()
            .filter(|r| trivial_fit_verdict(r, budget, reserve_bytes).is_none())
            .count();
        eprintln!("{inspected} inspected for offload plan");
        let (verdicts, from_cache) = rt.block_on(compute_fit_verdicts_concurrent(
            &rows,
            budget,
            reserve_bytes,
            owned_token.as_deref(),
            cache_headers,
        ));
        if cache_headers {
            eprintln!("{from_cache} of {inspected} read from the header cache");
        }
        Some(verdicts)
    } else {
        None
    };

    if json {
        return print_quants_json(repo_id, &rows, verdicts.as_deref());
    }
    print_quants_table(&rows, verdicts.as_deref());
    Ok(())
}

fn print_model_card(card: &discover::ModelCardMetadata) {
    println!();
    if let Some(ref license) = card.license {
        println!("  License:      {license}");
    }
    if card.gated.is_gated() {
        println!(
            "  Gated:        {} (requires accepting terms on HF)",
            card.gated
        );
    }
    if let Some(ref pipeline) = card.pipeline_tag {
        println!("  Pipeline:     {pipeline}");
    }
    if let Some(ref library) = card.library_name {
        println!("  Library:      {library}");
    }
    if !card.tags.is_empty() {
        println!("  Tags:         {}", card.tags.join(", "));
    }
    if !card.languages.is_empty() {
        println!("  Languages:    {}", card.languages.join(", "));
    }
}

/// Displays model card metadata and README text for a repository.
fn run_info(
    repo_id: &str,
    revision: Option<&str>,
    token: Option<&str>,
    json: bool,
    max_lines: usize,
) -> Result<(), FetchError> {
    if !repo_id.contains('/') {
        return Err(FetchError::InvalidArgument(format!(
            "invalid REPO_ID \"{repo_id}\": expected \"owner/model\" format \
             (e.g., \"mistralai/Ministral-3-3B-Instruct-2512\")"
        )));
    }

    // BORROW: explicit String::from for Option<&str> → Option<String>
    let token_owned = token.map(String::from);

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    let card = rt.block_on(discover::fetch_model_card(repo_id))?;
    // BORROW: explicit .as_deref() for Option<String> → Option<&str>
    let readme = rt.block_on(discover::fetch_readme(
        repo_id,
        revision,
        token_owned.as_deref(),
    ))?;

    if json {
        return print_info_json(repo_id, &card, readme.as_deref());
    }

    // Human-readable output.
    println!("  Repo: {repo_id}");
    print_model_card(&card);

    if let Some(ref text) = readme {
        // Strip YAML front matter (--- ... ---) since the structured metadata
        // is already displayed above via print_model_card().
        let body = strip_yaml_front_matter(text);

        println!();
        println!("  README:");
        if looks_like_default_template(body) {
            println!(
                "  Note: README appears to be the HuggingFace default template (low information density)."
            );
        }
        println!("  {}", "\u{2500}".repeat(70));
        let lines: Vec<&str> = body.lines().collect();
        let display_count = if max_lines == 0 {
            lines.len()
        } else {
            lines.len().min(max_lines)
        };
        // INDEX: display_count bounded by lines.len() computed above
        #[allow(clippy::indexing_slicing)]
        for line in &lines[..display_count] {
            println!("  {line}");
        }
        if display_count < lines.len() {
            println!(
                "  ... ({} more lines, use --lines 0 for full output)",
                lines.len().saturating_sub(display_count)
            );
        }
    } else {
        println!();
        println!("  (no README.md found)");
    }

    Ok(())
}

/// Serializable model info for `--json` output.
#[derive(serde::Serialize)]
struct InfoResult {
    /// Repository identifier.
    repo_id: String,
    /// SPDX license identifier, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    license: Option<String>,
    /// Pipeline task tag, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pipeline_tag: Option<String>,
    /// Library framework name, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    library_name: Option<String>,
    /// Tags from the model card.
    tags: Vec<String>,
    /// Supported languages.
    languages: Vec<String>,
    /// Access control status.
    gated: String,
    /// Full README text, if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    readme: Option<String>,
}

/// Prints model info as JSON.
fn print_info_json(
    repo_id: &str,
    card: &discover::ModelCardMetadata,
    readme: Option<&str>,
) -> Result<(), FetchError> {
    let result = InfoResult {
        // BORROW: explicit .to_owned() for &str → owned String
        repo_id: repo_id.to_owned(),
        // BORROW: explicit .clone() for Option<String> and Vec<String> fields
        license: card.license.clone(),
        pipeline_tag: card.pipeline_tag.clone(),
        library_name: card.library_name.clone(),
        tags: card.tags.clone(),
        languages: card.languages.clone(),
        // BORROW: explicit .to_string() for GateStatus → String
        gated: card.gated.to_string(),
        // BORROW: explicit .to_owned() for Option<&str> → Option<String>
        readme: readme.map(str::to_owned),
    };

    let output = serde_json::to_string_pretty(&result)
        .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?;
    println!("{output}");
    Ok(())
}

/// Strips YAML front matter (`--- ... ---`) from a README string.
///
/// Returns the content after the closing `---` delimiter, trimmed of
/// leading blank lines. If no front matter is found, returns the
/// original string unchanged.
#[must_use]
fn strip_yaml_front_matter(text: &str) -> &str {
    // BORROW: explicit .trim_start() for &str → &str
    let trimmed = text.trim_start();
    if !trimmed.starts_with("---") {
        return text;
    }
    // Find the closing "---" after the opening one.
    // INDEX: skip first 3 bytes ("---") which are guaranteed present by the check above
    #[allow(clippy::indexing_slicing)]
    let after_open = &trimmed[3..];
    if let Some(close_pos) = after_open.find("\n---") {
        // Skip past the closing "---" and the newline after it.
        // CAST: not needed, all offsets are usize
        let body_start = close_pos + 4; // "\n---".len()
        // INDEX: body_start bounded by after_open.len() (find returned a valid position)
        #[allow(clippy::indexing_slicing)]
        let body = after_open[body_start..].trim_start_matches('\n');
        // BORROW: explicit .trim_start_matches() for &str → &str
        return body.trim_start_matches('\r');
    }
    text
}

/// Heuristic: does the README body look like an unmodified `HuggingFace` default template?
///
/// Two conditions, either of which fires:
/// - The first 20 body lines contain the literal `# Model Card for Model ID`
///   heading that ships with the HF Hub default template.
/// - More than 30% of the first 20 body lines are HTML comments (lines whose
///   first non-whitespace characters are `<!--`).
///
/// A `true` return triggers a one-line `Note:` warning above the README dump
/// in [`run_info`]. Misfire cost is low — a slightly customised template
/// keeps the warning but the user still sees the full README.
#[must_use]
fn looks_like_default_template(body: &str) -> bool {
    let lines: Vec<&str> = body.lines().take(20).collect();
    if lines.is_empty() {
        return false;
    }
    if lines
        .iter()
        .any(|l| l.trim() == "# Model Card for Model ID")
    {
        return true;
    }
    let comment_count = lines
        .iter()
        .filter(|l| l.trim_start().starts_with("<!--"))
        .count();
    // Integer arithmetic: comment_count / lines.len() > 0.30 is equivalent to
    // 100 * comment_count > 30 * lines.len() with no float involvement.
    comment_count.saturating_mul(100) > lines.len().saturating_mul(30)
}

/// Renders the `inspect` summary's first size line (the one immediately
/// after `Source:`).
///
/// For safetensors (`is_headerless == false`), preserves the v0.10.2
/// wording: `Header: <header_size> (JSON), <total> total` (or just
/// `Header: <header_size> (JSON)` when the total isn't known). The `(JSON)`
/// suffix is accurate because safetensors *does* start with a length-prefixed
/// JSON header.
///
/// For `GGUF` / `NPZ` / `PTH` (`is_headerless == true` — none of the three
/// has a discrete header analogous to safetensors's length-prefixed JSON,
/// so all three report `header_size == 0`), drops the safetensors-flavoured
/// `(JSON)` suffix and the `0 B` prefix — the v0.10.2 wording printed a
/// meaningless `0 B (JSON)` for these formats (fixed for `GGUF` in v0.10.3;
/// extended to `NPZ` / `PTH` in v0.11.1). The replacement surfaces the total
/// file size under a `Size:` label (note: `File:` is already used by the
/// preceding filename line, so we cannot reuse it here).
///
/// The two-space indent is the caller's responsibility — this helper returns
/// the label-and-value line without leading whitespace.
#[must_use]
fn format_header_line(header_size: u64, file_size: Option<u64>, is_headerless: bool) -> String {
    if is_headerless {
        match file_size {
            Some(fs) => format!("Size:     {}", format_size(fs)),
            // BORROW: explicit .to_owned() for &str → owned String
            None => "Size:     (size unknown)".to_owned(),
        }
    } else {
        let hd = format_size(header_size);
        match file_size {
            Some(fs) => format!("Header:   {hd} (JSON), {} total", format_size(fs)),
            None => format!("Header:   {hd} (JSON)"),
        }
    }
}

/// Renders the `inspect` summary's `Metadata:` block as a vector of lines
/// (without the leading 2-space indent; the caller prepends it on each line).
///
/// Sorts keys alphabetically and deterministically — eliminates the previous
/// `HashMap` iteration non-determinism between runs, and clusters keys sharing
/// a prefix (`general.*`, `<arch>.*`, `tokenizer.*`, `gguf.*`) automatically.
/// When the metadata has at most `TABULAR_THRESHOLD` keys, returns the v0.10.2
/// single-line form (`Metadata: k=v, k=v, …`). Above the threshold, switches
/// to a tabular block — one `key=value` per indented line — which keeps GGUF's
/// typical 30+ keys readable.
///
/// Values containing newlines (e.g. `tokenizer.chat_template`'s Jinja
/// templates) get a `key=` header line followed by each value-line on its own
/// indented continuation line, instead of wrapping awkwardly inline.
///
/// Returns an empty `Vec` when `meta` is empty so the caller skips the
/// `println!` entirely (preserving the v0.10.2 "no metadata, no line" behavior).
#[must_use]
fn format_metadata_lines(meta: &HashMap<String, String>) -> Vec<String> {
    /// Threshold above which the renderer switches to a tabular block.
    /// Picked so that typical safetensors `__metadata__` (which carries 3–6
    /// quantization keys) keeps the v0.10.2 inline form, while typical GGUF
    /// metadata (30+ scalar keys) gets the tabular form.
    const TABULAR_THRESHOLD: usize = 6;

    if meta.is_empty() {
        return Vec::new();
    }

    // BORROW: explicit .as_str() — sorted projection onto &str borrows
    let mut keys: Vec<&str> = meta.keys().map(String::as_str).collect();
    keys.sort_unstable();

    if keys.len() <= TABULAR_THRESHOLD {
        let entries: Vec<String> = keys
            .iter()
            // BORROW: explicit .map_or("", String::as_str) for Option<&String> → &str
            .map(|k| format!("{k}={}", meta.get(*k).map_or("", String::as_str)))
            .collect();
        return vec![format!("Metadata: {}", entries.join(", "))];
    }

    let mut lines: Vec<String> = Vec::with_capacity(keys.len() + 1);
    // BORROW: explicit .to_owned() for &str → owned String
    lines.push("Metadata:".to_owned());
    for k in &keys {
        // BORROW: explicit .map_or("", String::as_str) for Option<&String> → &str
        let v = meta.get(*k).map_or("", String::as_str);
        if v.contains('\n') {
            lines.push(format!("  {k}="));
            for value_line in v.lines() {
                lines.push(format!("    {value_line}"));
            }
        } else {
            lines.push(format!("  {k}={v}"));
        }
    }
    lines
}

/// Renders the optional `Format:` + `Size:` block in the `inspect` summary
/// for quantized safetensors files. Returns `Vec::new()` (and the caller
/// skips the `println!`s) when `quant_info` is `None` — i.e. for
/// unquantized safetensors (cached or remote) and all `GGUF` / `NPZ` / `PTH`
/// paths.
///
/// The two-line `Format: …` + `Size: <stored> stored -> <deq> (BF16)` form
/// matches `anamnesis::InspectInfo`'s `Display` idiom while preserving the
/// explicit `Format:` label called out in the v0.10.3 roadmap.
#[must_use]
fn format_quant_lines(quant_info: Option<&inspect::QuantInfo>) -> Vec<String> {
    let Some(q) = quant_info else {
        return Vec::new();
    };
    vec![
        format!("Format:    {}", q.scheme),
        format!(
            "Size:      {} stored -> {} (BF16)",
            format_size(q.stored_bytes),
            format_size(q.dequantized_bytes),
        ),
    ]
}

/// `status` with no repo argument: one line per cached model, or JSON.
///
/// With `strict`, the listing is printed in full, then the command fails when
/// a model's cache entry is a link that does not resolve (v0.14.0), as
/// `du --strict` does.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] when `strict` and a listed model's
/// link does not resolve, and the errors of [`cache::cache_summary`] and
/// [`cache::hf_cache_dir`].
fn run_status_all(json: bool, strict: bool) -> Result<(), FetchError> {
    let cache_dir = cache::hf_cache_dir()?;
    let summaries = cache::cache_summary()?;
    let missing_count = summaries
        .iter()
        .filter(|s| target_missing(s, &cache_dir))
        .count();

    if json {
        print_status_all_json(&summaries, &cache_dir)?;
        return strict_verdict(strict, missing_count);
    }

    if summaries.is_empty() {
        println!("No models found in local cache.");
        return Ok(());
    }

    println!("Cache: {}\n", cache_dir.display());
    let rw = summaries
        .iter()
        .map(|s| s.repo_id.len())
        .max()
        .unwrap_or(10)
        .max(10); // floor: "Repository".len()
    println!(
        "  {:<rw$} {:>5}  {:>10}  Status",
        "Repository", "Files", "Size"
    );
    println!("  {:-<rw$} {:-<5}  {:-<10}  {:-<8}", "", "", "", "");

    for s in &summaries {
        // A repo behind a link that does not resolve reads as zero files and
        // bytes; it shows neither figure, and says why (since v0.13.1).
        if target_missing(s, &cache_dir) {
            println!(
                "  {:<rw$} {:>5}  {:>10}  TARGET MISSING",
                s.repo_id, "\u{2014}", "\u{2014}"
            );
            continue;
        }
        let status_label = if s.has_partial { "PARTIAL" } else { "ok" };
        println!(
            "  {:<rw$} {:>5}  {:>10}  {}",
            s.repo_id,
            s.file_count,
            format_size(s.total_size),
            status_label
        );
    }

    println!(
        "\n{} {} cached",
        summaries.len(),
        pluralize(summaries.len(), "model", "models")
    );

    strict_verdict(strict, missing_count)
}

/// Resolves a repo argument to a cached repo's type and ID.
///
/// A numeric argument is a 1-based index into [`du_listing`], the `#` column
/// of `du`. An argument containing `/` is a repo ID (`google/gemma-2-2b-it`),
/// or a dataset or Space behind its Hub prefix (`datasets/org/name`,
/// `spaces/org/name`). Anything else is a bare name, accepted only when it
/// names a cached root-level model (`gpt2`, `bert-base-uncased`), so a typo
/// keeps failing here with a message that says what was expected.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if the index is out of range
/// or the argument is not a valid repo ID, a cached bare name or a numeric
/// index.
fn resolve_repo_arg(arg: &str) -> Result<(cache::RepoType, String), FetchError> {
    // Whatever the argument is, it ends up inside a directory name below the
    // cache, so one that could leave it is refused before it is used: `..`,
    // an empty segment, a backslash (a separator on Windows), a drive colon.
    if arg.parse::<usize>().is_err() {
        let (_, repo_id) = cache_layout::split_repo_address(arg);
        if !cache_layout::is_safe_repo_filename(repo_id) {
            return Err(FetchError::InvalidArgument(format!(
                "\"{arg}\" is not a valid repo ID (empty or relative segments, backslashes and colons are refused)"
            )));
        }
    }

    // Repo ID: contains '/' (e.g., "google/gemma-2-2b-it").
    if arg.contains('/') {
        let (repo_type, repo_id) = cache_layout::split_repo_address(arg);
        // BORROW: explicit .to_owned() for &str → owned String
        return Ok((repo_type, repo_id.to_owned()));
    }

    // Numeric index: resolve against the listing `du` prints.
    if let Ok(n) = arg.parse::<usize>() {
        return resolve_index(n, &du_listing()?);
    }

    // A bare name: a cached root-level repo such as `gpt2`.
    let cache_dir = cache::hf_cache_dir()?;
    if is_cache_entry(&cache_layout::repo_dir(&cache_dir, arg)) {
        // BORROW: explicit .to_owned() for &str → owned String
        return Ok((cache::RepoType::Model, arg.to_owned()));
    }
    // A bare name that only a dataset or Space has gets the way to ask for it.
    let elsewhere = [cache::RepoType::Dataset, cache::RepoType::Space]
        .into_iter()
        .find(|&t| is_cache_entry(&cache_layout::repo_dir_for(&cache_dir, t, arg)));
    if let Some(repo_type) = elsewhere {
        return Err(FetchError::InvalidArgument(format!(
            "\"{arg}\" is not a cached model (but {} is a cached {})",
            repo_type.address(arg),
            repo_type.label()
        )));
    }

    Err(FetchError::InvalidArgument(format!(
        "\"{arg}\" is not a valid repo ID (expected \"org/model\", or the bare name of a cached repo) or numeric index"
    )))
}

/// Whether `repo_dir` is a repo's entry in the cache: a directory, or a link
/// to one, including a link whose target cannot be reached (its disk
/// unplugged), which `is_dir` alone would miss since it follows the link.
fn is_cache_entry(repo_dir: &Path) -> bool {
    repo_dir.is_dir() || cache::relocated_target_missing(repo_dir)
}

/// Resolves a 1-based `du` index against `summaries`, the listing `du` printed.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if `n` is `0` or past the end.
fn resolve_index(
    n: usize,
    summaries: &[cache::CachedModelSummary],
) -> Result<(cache::RepoType, String), FetchError> {
    n.checked_sub(1)
        .and_then(|i| summaries.get(i))
        // BORROW: explicit .clone() for owned String
        .map(|s| (s.repo_type, s.repo_id.clone()))
        .ok_or_else(|| {
            FetchError::InvalidArgument(format!(
                "index {n} is out of range (cache has {} {} — use 1..{})",
                summaries.len(),
                pluralize(summaries.len(), "repo", "repos"),
                summaries.len()
            ))
        })
}

/// Resolves `status`'s repo argument: a numeric `du` index becomes the cached
/// model it names, and anything else is taken as the repo ID it is.
///
/// `status` asks the Hub about the repo, so a name that is not cached must
/// still pass through (a first look at a repo is what it is for); only an
/// index needs the cache. The resolved ID goes to stderr, so `--json` output
/// stays clean.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if the index is out of range or
/// names a dataset or Space.
fn resolve_status_arg(arg: &str) -> Result<String, FetchError> {
    if arg.parse::<usize>().is_err() {
        // BORROW: explicit .to_owned() for &str → owned String
        return Ok(arg.to_owned());
    }
    let repo_id = resolve_du_arg(arg)?;
    eprintln!("  index {arg} is {repo_id}  (as listed by the last `du`)");
    Ok(repo_id)
}

/// Resolves an argument to a cached *model's* repo ID, for the commands that
/// work on models only (`cache path`, `cache verify`, `cache clean-partial`).
///
/// The argument is read as [`resolve_repo_arg`] reads it, so a `du` index
/// works for any of them; one that names a dataset or a Space is refused.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] when the argument does not resolve
/// (see [`resolve_repo_arg`]) or resolves to a dataset or Space.
fn resolve_du_arg(arg: &str) -> Result<String, FetchError> {
    let (repo_type, repo_id) = resolve_repo_arg(arg)?;
    if repo_type == cache::RepoType::Model {
        return Ok(repo_id);
    }
    Err(FetchError::InvalidArgument(format!(
        "{} is a {} (this command takes models only)",
        repo_type.address(repo_id.as_str()),
        repo_type.label()
    )))
}

/// Renders one repo's size cell: the plain formatted total, or a `min to
/// max` range when `gguf_size_range` is `Some` (the repo's `.gguf` files
/// are mutually-exclusive quant alternatives — see
/// [`discover::gguf_size_range`]). Shared by `du`'s flat and `--tree` views.
fn format_repo_size_cell(total_size: u64, gguf_size_range: Option<(u64, u64)>) -> String {
    match gguf_size_range {
        Some((min, max)) => format!("{} to {}", format_size(min), format_size(max)),
        None => format_size(total_size),
    }
}

/// Width of a right-aligned count column: the digits of its widest count,
/// but never less than `floor` (the column's header, or the width it has
/// always had). Shared by `du`'s flat view (`#`, `FILES`) and `du <repo>`
/// (`#`), so neither hard-codes how many repos or files it can show.
fn count_column_width(counts: impl Iterator<Item = usize>, floor: usize) -> usize {
    counts
        .map(|n| n.to_string().len())
        .max()
        .unwrap_or(0)
        .max(floor)
}

/// The cache's bytes on disk, with `huggingface_hub`'s shared blob store
/// counted once: each repo's own bytes (its total less what it links in the
/// store), plus the store's own size. Summing the repo totals instead would
/// count a payload once per repo linking to it.
fn cache_bytes_on_disk(repos: impl Iterator<Item = (u64, u64)>, store: u64) -> u64 {
    repos
        .map(|(total, shared)| total.saturating_sub(shared))
        .fold(store, u64::saturating_add)
}

/// The footer note for a cache holding `huggingface_hub`'s shared blob
/// store, or `None` when it has none.
fn shared_store_note(store: u64, cache_dir: &std::path::Path) -> Option<String> {
    (store > 0).then(|| {
        format!(
            "  Note: huggingface_hub's shared blob store ({}) holds {}, each \
             file once however many repos link to it. A repo's size counts the \
             files it links there; the total counts the store once. Deleting a \
             repo leaves them in place; `hf cache prune` reclaims what no repo \
             links to.",
            hf_fetch_model::cache_layout::shared_blobs_dir(cache_dir).display(),
            format_size(store)
        )
    })
}

/// How `du` orders its summary.
// EXHAUSTIVE: internal CLI dispatch enum; crate owns all variants
#[derive(Clone, Copy, ValueEnum)]
enum DuSort {
    /// Bytes on disk, largest first (the default).
    Size,
    /// Bytes stored twice as duplicated copies, largest first.
    Dup,
}

/// The repos `du` lists, ranked by bytes on disk, largest first.
///
/// Models, datasets and Spaces together, so the total is the cache's. A
/// repo's 1-based position here is the `#` that `du` prints and the index
/// that `du <N>`, `cache path <N>` and the other index-taking commands
/// accept, so every one of them goes through this function.
///
/// `du` reports disk usage: a repo contributing zero bytes and no partial
/// download (an empty repo directory) doesn't belong in this view. It is
/// filtered here, at the display layer, rather than in
/// [`cache::cache_summary_all`] itself, so the shared data layer stays
/// complete. A repo holding only hf-fm's header cache (`inspect
/// --cache-headers` on a repo never downloaded) is not zero-byte, since its
/// sidecar counts, so it is listed: `du` is where a user finds it.
///
/// A relocated repo is listed whatever its size (since v0.13.1). One whose
/// link does not resolve walks to zero bytes and zero files, and dropping it
/// made a disk swap look like two repos deleted (the 2026-12-05 dogfooding
/// note); `du` marks it with [`target_missing`]. Its zero bytes sort it after
/// every repo with bytes, so the readable repos keep the indices they had
/// while it was left out. (Compared with the disk present, those below its
/// real size move up one, since that size cannot be read.)
///
/// # Errors
///
/// Returns [`FetchError::Io`] if the cache directory cannot be read.
fn du_listing() -> Result<Vec<cache::CachedModelSummary>, FetchError> {
    let mut summaries = cache::cache_summary_all()?;
    summaries.retain(|s| {
        s.total_size > 0 || s.file_count > 0 || s.has_partial || s.relocated_to.is_some()
    });
    summaries.sort_by_key(|s| std::cmp::Reverse(s.total_size));
    Ok(summaries)
}

/// What hashing the duplicated copies showed, across the repos checked
/// (`du --verify-duplicates`).
#[derive(Default, serde::Serialize)]
struct DuplicateVerification {
    /// Copies with one of the hashes their blob's name can be.
    identical: usize,
    /// Bytes in the `identical` copies.
    identical_bytes: u64,
    /// Copies that could not be read, so say nothing either way.
    unreadable: usize,
    /// Bytes in the `unreadable` copies.
    unreadable_bytes: u64,
    /// Copies with neither hash their blob's name can be: not duplicates.
    differs: usize,
    /// Bytes in the `differs` copies.
    differs_bytes: u64,
    /// Copies of git-stored files, whose blob name says nothing about content.
    unverifiable: usize,
    /// Bytes in the `unverifiable` copies.
    unverifiable_bytes: u64,
    /// Paths of the copies that differ.
    differing: Vec<String>,
    /// Repos that could not be scanned at all (the cache directory could not
    /// be determined); the others are still counted.
    unreadable_repos: Vec<String>,
}

/// Hashes the duplicated copies of every repo in `repos`, reporting each
/// repo on stderr as it starts (a repo of tens of GiB takes minutes).
///
/// A repo with a copy that cannot be read is warned about and listed in
/// `unreadable_repos`; the others are still counted.
fn verify_repo_duplicates(repos: &[(cache::RepoType, &str, u64)]) -> DuplicateVerification {
    let mut result = DuplicateVerification::default();
    // EXPLICIT: accumulates the tallies across repos while reporting each one
    for &(repo_type, repo_id, duplicated_bytes) in repos {
        eprintln!(
            "  verifying {} ({} to hash)...",
            repo_type.address(repo_id),
            format_size(duplicated_bytes)
        );
        let checks = match cache::verify_duplicates(repo_type, repo_id) {
            Ok(checks) => checks,
            Err(e) => {
                // One unreadable copy must not discard the repos already hashed.
                eprintln!(
                    "  warning: could not verify {}: {e}",
                    repo_type.address(repo_id)
                );
                result.unreadable_repos.push(repo_type.address(repo_id));
                continue;
            }
        };
        for check in checks {
            match check.outcome {
                cache::DuplicateOutcome::Identical => {
                    result.identical += 1;
                    result.identical_bytes = result.identical_bytes.saturating_add(check.size);
                }
                cache::DuplicateOutcome::Unreadable => {
                    result.unreadable += 1;
                    result.unreadable_bytes = result.unreadable_bytes.saturating_add(check.size);
                }
                cache::DuplicateOutcome::Differs => {
                    result.differs += 1;
                    result.differs_bytes = result.differs_bytes.saturating_add(check.size);
                    // BORROW: explicit .to_string() for Path → String
                    result.differing.push(check.copy.display().to_string());
                }
                // EXPLICIT: any outcome added later counts as unverified, like `Unverifiable`
                cache::DuplicateOutcome::Unverifiable | _ => {
                    result.unverifiable += 1;
                    result.unverifiable_bytes =
                        result.unverifiable_bytes.saturating_add(check.size);
                }
            }
        }
    }
    result
}

/// Prints what [`verify_repo_duplicates`] found.
fn print_duplicate_verification(v: &DuplicateVerification) {
    if v.identical + v.differs + v.unverifiable + v.unreadable + v.unreadable_repos.len() == 0 {
        println!("\n  No duplicated copies to verify.");
        return;
    }
    if v.identical > 0 {
        println!(
            "\n  Verified {} duplicated {} ({}): identical to their blob.",
            v.identical,
            pluralize(v.identical, "copy", "copies"),
            format_size(v.identical_bytes),
        );
    } else {
        println!("\n  No duplicated copy was confirmed.");
    }
    if v.unreadable > 0 {
        println!(
            "  {} {} ({}) could not be read, so verification is incomplete.",
            v.unreadable,
            pluralize(v.unreadable, "copy", "copies"),
            format_size(v.unreadable_bytes),
        );
    }
    if v.differs > 0 {
        println!(
            "  Not matching the blob's name: {} {} ({}), so not duplicated (or from a Xet V2 \
             repo, which hf-fm cannot check yet):",
            v.differs,
            pluralize(v.differs, "copy", "copies"),
            format_size(v.differs_bytes),
        );
        for path in &v.differing {
            println!("    {path}");
        }
    }
    if !v.unreadable_repos.is_empty() {
        println!("  Could not scan: {}.", v.unreadable_repos.join(", "));
    }
    if v.unverifiable > 0 {
        println!(
            "  {} {} ({}) cannot be checked: git-stored files, whose blob is named by a \
             git hash rather than a SHA-256.",
            v.unverifiable,
            pluralize(v.unverifiable, "copy", "copies"),
            format_size(v.unverifiable_bytes),
        );
    }
}

/// The marker `du` prints after the row of a relocated repo: an arrow and the
/// directory its cache entry links to, then `TARGET MISSING` when
/// `target_missing` (the link does not resolve), or nothing for an ordinary
/// repo.
fn relocation_marker(relocated_to: Option<&Path>, target_missing: bool) -> String {
    relocated_to.map_or_else(String::new, |target| {
        let missing = if target_missing {
            "  TARGET MISSING"
        } else {
            ""
        };
        format!("  \u{2192} {}{missing}", target.display())
    })
}

/// Whether a listed repo's cache entry is a link whose target cannot be
/// reached (new in v0.13.1): the disk it was moved to is unplugged or has
/// another letter, or the target was deleted or renamed. Such a repo reads as
/// zero bytes and zero files, which are not its real size.
fn target_missing(summary: &cache::CachedModelSummary, cache_dir: &Path) -> bool {
    summary.relocated_to.is_some()
        && cache::relocated_target_missing(&cache_layout::repo_dir_for(
            cache_dir,
            summary.repo_type,
            // BORROW: explicit .as_str() instead of Deref coercion
            summary.repo_id.as_str(),
        ))
}

/// Why a link that does not resolve cannot be followed, as a clause for the
/// messages that name one.
///
/// A link that names a volume says which of its two causes holds (v0.14.0).
/// A drive-letter link cannot tell them apart, since a disk now at that
/// letter may not be the one it was moved to.
fn dangling_reason(target: &Path) -> &'static str {
    match cache::relocated_volume_connected(target) {
        Some(false) => "the volume it names is not connected",
        Some(true) => {
            "its volume is connected, but the directory is not on it (deleted, renamed \
             or moved)"
        }
        None => "its disk may be unplugged or have another drive letter",
    }
}

/// Prints `du`'s footer line for the repos behind links that do not resolve,
/// when there are any: how many, that their bytes are not in the total, and
/// what to do about it.
///
/// `dangling` holds the target of each such link. A link that names a volume
/// (v0.14.0) tells an unplugged disk, found again under any letter, from a
/// directory gone from a connected one; a drive-letter link tells neither,
/// and needs the same letter back. Either way, `cache move --relink` points
/// the link at a copy made by other means (v0.14.0).
fn print_target_missing_footer(dangling: &[Option<&Path>]) {
    let missing = dangling.len();
    if missing == 0 {
        return;
    }
    let (mut lettered, mut unplugged, mut emptied) = (0_usize, 0_usize, 0_usize);
    // EXPLICIT: tallies each link by what its target tells of its volume
    for target in dangling {
        match target.and_then(cache::relocated_volume_connected) {
            None => lettered += 1,
            Some(false) => unplugged += 1,
            Some(true) => emptied += 1,
        }
    }
    let one = missing == 1;
    let mut advice: Vec<String> = Vec::new();
    match (lettered > 0, unplugged > 0) {
        (true, false) => {
            advice.push(String::from(
                "Reconnect the disk under the same drive letter or mount point",
            ));
        }
        (false, true) => advice.push(String::from(if unplugged == 1 {
            "Reconnect the disk, under any drive letter, since the link names the volume \
             and not its letter"
        } else {
            "Reconnect the disks, under any drive letters, since the links name their \
             volumes and not their letters"
        })),
        (true, true) => advice.push(String::from(
            "Reconnect each disk: under the same drive letter or mount point for a link \
             that names a letter, under any letter for one that names its volume",
        )),
        // EXPLICIT: every link names a connected volume, said below
        (false, false) => {}
    }
    if emptied == missing {
        advice.push(String::from(if one {
            "Its volume is connected, so the directory was deleted, renamed or moved on it"
        } else {
            "Their volumes are connected, so the directories were deleted, renamed or \
             moved on them"
        }));
    } else if emptied > 0 {
        advice.push(format!(
            "{emptied} {} a connected volume that no longer holds the directory (deleted, \
             renamed or moved)",
            pluralize(emptied, "link names", "links name")
        ));
    }
    println!(
        "  TARGET MISSING = {} behind {} not resolve, so {} bytes are not counted above. \
         {}; `hf-fm cache move <N> <DIR> --relink` points {} at a copy made elsewhere, \
         and `hf-fm cache delete <N>` removes only the link.",
        if one {
            String::from("1 repo is")
        } else {
            format!("{missing} repos are")
        },
        if one {
            "a link that does"
        } else {
            "links that do"
        },
        if one { "its" } else { "their" },
        advice.join("; "),
        if one { "the link" } else { "a link" },
    );
}

/// The `--strict` verdict on a listing: an error naming how many repos are
/// behind links that do not resolve, or `Ok` when there are none or `strict`
/// is off.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] when `strict` and `missing > 0`.
fn strict_verdict(strict: bool, missing: usize) -> Result<(), FetchError> {
    if !strict || missing == 0 {
        return Ok(());
    }
    Err(FetchError::InvalidArgument(format!(
        "{missing} {} behind {} not resolve (--strict)",
        pluralize(missing, "repo is", "repos are"),
        pluralize(missing, "a link that does", "links that do")
    )))
}

/// Prints the line that tells a relocated repo's drill-down where its bytes
/// are, when its cache entry is a link, and that they cannot be reached when
/// `target_missing`.
fn print_relocation(address: &str, relocated_to: Option<&Path>, target_missing: bool) {
    let Some(target) = relocated_to else {
        return;
    };
    if target_missing {
        println!(
            "  Relocated: {address} is a link to {}, which does not resolve \
             (TARGET MISSING): {}, so none of its files can be read\n",
            target.display(),
            dangling_reason(target)
        );
        return;
    }
    let volume = target_volume(target).map_or_else(String::new, |v| format!(" (volume {v})"));
    println!(
        "  Relocated: {address} is a link to {}{volume}\n",
        target.display()
    );
}

/// Bytes on disk by volume, largest first, when the cache's bytes sit on more
/// than one: the cache directory's own volume, and the volumes its relocated
/// repos were moved to. `None` when there is one volume, or no label for it.
///
/// `repos` yields each repo's total, the part of it in the shared blob store
/// and, for a relocated repo, the directory it lives in. The shared store
/// stays on the cache's volume, so a relocated repo's own bytes move to its
/// target's volume and the rest of the arithmetic is `cache_bytes_on_disk`'s.
fn volume_totals<'a>(
    repos: impl Iterator<Item = (u64, u64, Option<&'a Path>)>,
    store: u64,
    cache_dir: &Path,
) -> Option<Vec<(String, u64)>> {
    let home = cache::volume_label(&std::fs::canonicalize(cache_dir).ok()?)?;
    let mut by_volume: BTreeMap<String, u64> = BTreeMap::new();
    by_volume.insert(home.clone(), store); // BORROW: explicit .clone() for owned String key
    // EXPLICIT: accumulates each volume's running total
    for (total, shared, relocated_to) in repos {
        let volume = relocated_to
            .and_then(target_volume)
            // BORROW: explicit .clone() for owned String
            .unwrap_or_else(|| home.clone());
        let slot = by_volume.entry(volume).or_default();
        *slot = slot.saturating_add(total.saturating_sub(shared));
    }
    if by_volume.len() < 2 {
        return None;
    }
    let mut totals: Vec<(String, u64)> = by_volume.into_iter().collect();
    totals.sort_by_key(|&(_, bytes)| std::cmp::Reverse(bytes));
    Some(totals)
}

/// The volume label of a relocated repo's `target`, for `du`'s per-volume
/// totals and drill-down: the drive letter its canonical path names.
///
/// A target that exists but has no such path, on a volume with no drive
/// letter (v0.14.0), is labelled by the volume its link names
/// (`\\?\Volume{…}`), not counted on the cache's volume. A target that cannot
/// be reached has no label, so an unplugged disk adds no `0 B` volume.
fn target_volume(target: &Path) -> Option<String> {
    volume_of(target, target.canonicalize().ok(), target.exists())
}

/// [`target_volume`] on what the filesystem said: `canonical`, the target's
/// canonical path when it has one, and `exists`, whether it can be reached.
fn volume_of(target: &Path, canonical: Option<PathBuf>, exists: bool) -> Option<String> {
    match canonical {
        Some(canonical) => cache::volume_label(&canonical),
        None if exists => cache::volume_label(target),
        None => None,
    }
}

/// Prints `By volume: C: 640.12 GiB · D: 123.10 GiB` for [`volume_totals`].
fn print_volume_totals(volumes: &[(String, u64)]) {
    let cells: Vec<String> = volumes
        .iter()
        .map(|(volume, bytes)| format!("{volume} {}", format_size(*bytes)))
        .collect();
    println!("  By volume: {}", cells.join(" \u{b7} "));
}

/// Prints the line that names the duplicated copies, when there are any.
///
/// Shared by `du`'s footer and the `cache gc` preview, which print the same
/// figure for the same cache. Returns whether it printed.
fn print_duplicate_figure(duplicated_bytes: u64, repo_count: usize, total_size: u64) -> bool {
    if duplicated_bytes == 0 {
        return false;
    }
    println!(
        "  {} of {} are duplicated copies ({} {})",
        format_size(duplicated_bytes),
        format_size(total_size),
        repo_count,
        pluralize(repo_count, "repo", "repos"),
    );
    true
}

/// Prints `du`'s footer line for the duplicated copies, and the note on
/// what they are, when there are any.
///
/// The note points to `cache dedupe` only when `in_models` (some model repo
/// holds copies): the command reclaims copies in model repos only.
fn print_duplicate_footer(
    duplicated_bytes: u64,
    repo_count: usize,
    total_size: u64,
    in_models: bool,
) {
    if !print_duplicate_figure(duplicated_bytes, repo_count, total_size) {
        return;
    }
    let reclaim = if in_models {
        " `hf-fm cache dedupe` replaces them with hard links to their blobs, \
         keeping every model."
    } else {
        ""
    };
    println!(
        "  Note: a duplicated copy is a snapshot file stored again beside its blob, \
         which is how hf-hub writes on Windows. `du <repo>` shows each repo's share; \
         `--verify-duplicates` hashes the copies to confirm them.{reclaim}"
    );
}

/// Shows disk usage summary for all cached repos, largest first, or by
/// duplicated bytes with `--sort dup`.
///
/// The `DUP` column appears only when some repo holds duplicated copies, so a
/// cache without any (every pointer a symlink) prints exactly as it did
/// before the column existed. Under `--sort dup` the `#` stays the repo's
/// rank by size, which is what `du <N>` takes.
///
/// A repo behind a link that does not resolve prints `—` for its size and
/// files, and `TARGET MISSING` after its target; with `strict`, the command
/// fails after its output when there is one (since v0.13.1).
// EXPLICIT: sequential pipeline (list, verify, size the columns, print rows, print footers); splitting it hides the flow.
// The bools are `du`'s clap flags, passed one to one.
#[allow(clippy::too_many_lines, clippy::fn_params_excessive_bools)]
fn run_du(
    age: bool,
    sort: DuSort,
    verify: bool,
    json: bool,
    strict: bool,
) -> Result<(), FetchError> {
    let cache_dir = cache::hf_cache_dir()?;

    let summaries = du_listing()?;
    // Parallel to `summaries`: whether each repo's link does not resolve.
    let missing: Vec<bool> = summaries
        .iter()
        .map(|s| target_missing(s, &cache_dir))
        .collect();
    let missing_count = missing.iter().filter(|&&m| m).count();
    let dangling: Vec<Option<&Path>> = summaries
        .iter()
        .zip(&missing)
        .filter(|&(_, &m)| m)
        .map(|(s, _)| s.relocated_to.as_deref())
        .collect();
    let store = cache::shared_store_size()?;
    let verification = if verify {
        // BORROW: explicit .as_str() instead of Deref coercion
        let to_hash: Vec<(cache::RepoType, &str, u64)> = summaries
            .iter()
            .filter(|s| s.duplicated_bytes > 0)
            .map(|s| (s.repo_type, s.repo_id.as_str(), s.duplicated_bytes))
            .collect();
        Some(verify_repo_duplicates(&to_hash))
    } else {
        None
    };

    let volumes = volume_totals(
        summaries
            .iter()
            .map(|s| (s.total_size, s.shared_size, s.relocated_to.as_deref())),
        store,
        &cache_dir,
    );

    if json {
        // `--sort dup` orders the JSON `repos` too, by the same key.
        let mut ordered: Vec<(&cache::CachedModelSummary, bool)> =
            summaries.iter().zip(missing.iter().copied()).collect();
        if matches!(sort, DuSort::Dup) {
            ordered.sort_by_key(|&(s, _)| std::cmp::Reverse(s.duplicated_bytes));
        }
        print_du_json(
            &ordered,
            store,
            &cache_dir,
            verification,
            volumes,
            &move_leftovers()?,
        )?;
        return strict_verdict(strict, missing_count);
    }

    println!("Cache: {}\n", cache_dir.display());

    let move_leftover = move_leftovers()?;
    if summaries.is_empty() {
        println!("No models found in local cache.");
        print_move_leftover(&move_leftover, &cache_dir);
        return Ok(());
    }

    // Each row keeps its rank by size: that is the index `du <N>` takes.
    let mut rows: Vec<(usize, &cache::CachedModelSummary, bool)> = summaries
        .iter()
        .zip(missing.iter().copied())
        .enumerate()
        .map(|(i, (s, m))| (i + 1, s, m))
        .collect();
    if matches!(sort, DuSort::Dup) {
        rows.sort_by_key(|&(rank, s, _)| (std::cmp::Reverse(s.duplicated_bytes), rank));
    }

    // Compute REPO column width from the longest repo address (minimum 48).
    let addresses: Vec<String> = rows
        .iter()
        .map(|(_, s, _)| s.repo_type.address(&s.repo_id))
        .collect();
    let repo_width = addresses.iter().map(String::len).max().unwrap_or(0).max(48);

    // Pre-format each row's size cell (plain total, or a `min to max` range
    // for a repo whose `.gguf` files are mutually-exclusive quant
    // alternatives — see `format_repo_size_cell`) so the SIZE column can
    // size itself to the widest cell, the same dynamic-width convention
    // every other hf-fm table uses.
    // A repo behind a link that does not resolve has no size to show: its
    // zero bytes are an unreadable target, not an empty repo.
    let size_cells: Vec<String> = rows
        .iter()
        .map(|&(_, s, missing)| {
            if missing {
                String::from("\u{2014}")
            } else {
                format_repo_size_cell(s.total_size, s.gguf_size_range)
            }
        })
        .collect();
    let sw = size_cells.iter().map(String::len).max().unwrap_or(4).max(4); // floor: "SIZE".len()
    // The DUP column exists only when some repo has duplicated copies.
    let dup_cells: Vec<String> = rows
        .iter()
        .map(|(_, s, _)| {
            if s.duplicated_bytes == 0 {
                // BORROW: explicit .to_owned() for &str → owned String
                "-".to_owned()
            } else {
                format_size(s.duplicated_bytes)
            }
        })
        .collect();
    let total_dup = summaries
        .iter()
        .map(|s| s.duplicated_bytes)
        .fold(0_u64, u64::saturating_add);
    let dup_repos = summaries.iter().filter(|s| s.duplicated_bytes > 0).count();
    let dw = (total_dup > 0).then(|| dup_cells.iter().map(String::len).max().unwrap_or(3).max(3)); // floor: "DUP".len()
    // floor: the `#` column's historical width, so up to 999 repos print as before
    let iw = count_column_width(std::iter::once(summaries.len()), 3);
    // floor: "FILES".len()
    let fw = count_column_width(summaries.iter().map(|s| s.file_count), 5);

    let dup_head = dw.map_or_else(String::new, |w| format!("  {:>w$}", "DUP"));
    let age_head = if age {
        format!("  {:<15}", "AGE")
    } else {
        String::new()
    };
    println!(
        "  {:>iw$}  {:>sw$}{dup_head}  {:<repo_width$} {:>fw$}{age_head}",
        "#", "SIZE", "REPO", "FILES"
    );

    let mut total_files: usize = 0;
    let mut any_partial = false;
    let mut any_quant_alternatives = false;

    // EXPLICIT: accumulates the footer's totals and flags while printing each row.
    for ((&(rank, s, missing), size_cell), (dup_cell, address)) in rows
        .iter()
        .zip(size_cells.iter())
        .zip(dup_cells.iter().zip(addresses.iter()))
    {
        total_files = total_files.saturating_add(s.file_count);
        any_quant_alternatives |= s.gguf_size_range.is_some();

        let partial_marker = if s.has_partial {
            any_partial = true;
            "  \u{25cf}"
        } else {
            ""
        };
        let dup_part = dw.map_or_else(String::new, |w| format!("  {dup_cell:>w$}"));
        let age_part = if age {
            let age_str = s
                .last_modified
                .map_or_else(|| "\u{2014}".to_owned(), format_age);
            format!("  {age_str:<15}")
        } else {
            String::new()
        };

        let relocated = relocation_marker(s.relocated_to.as_deref(), missing);
        let files_cell = if missing {
            String::from("\u{2014}")
        } else {
            s.file_count.to_string()
        };

        println!(
            "  {rank:>iw$}  {size_cell:>sw$}{dup_part}  {address:<repo_width$} {files_cell:>fw$}{age_part}{partial_marker}{relocated}",
        );
    }

    // The rule spans a row after its 2-space margin, as in the tree and
    // `du <repo>` views: iw (#) + 2 + sw (SIZE) + 2 + repo_width + 1 + fw
    // (FILES), plus 2 + dw (DUP) when that column is shown, and 2 + 15 (AGE)
    // with --age. A trailing partial-download marker is not counted, as in
    // the tree.
    let row_width = iw + 2 + sw + 2 + repo_width + 1 + fw;
    let rule_width = row_width + dw.map_or(0, |w| 2 + w) + if age { 2 + 15 } else { 0 };
    println!("  {}", "\u{2500}".repeat(rule_width));
    let total_size = cache_bytes_on_disk(
        summaries.iter().map(|s| (s.total_size, s.shared_size)),
        store,
    );
    // The total is a footer, not a cell of the SIZE column, so it takes its
    // own width: borrowing `sw` let a wide `min to max` range cell push it
    // out of place.
    println!(
        "  {}  total ({} {}, {} {})",
        format_size(total_size),
        summaries.len(),
        pluralize(summaries.len(), "repo", "repos"),
        total_files,
        pluralize(total_files, "file", "files"),
    );
    if let Some(volumes) = &volumes {
        print_volume_totals(volumes);
    }
    print_duplicate_footer(
        total_dup,
        dup_repos,
        total_size,
        summaries
            .iter()
            .any(|s| s.repo_type == cache::RepoType::Model && s.duplicated_bytes > 0),
    );
    if any_partial {
        println!("  \u{25cf} = partial downloads");
    }
    if summaries.iter().any(|s| s.relocated_to.is_some()) {
        println!("  \u{2192} = relocated: the repo's directory is a link to where its bytes are");
    }
    print_target_missing_footer(&dangling);
    if any_quant_alternatives {
        println!(
            "  Note: a size range means that repo's cached `.gguf` files are \
             mutually exclusive quant alternatives rather than shards of one \
             file — you likely only need one of them (see `du <repo>` for the \
             exact file sizes). The total above still reflects real bytes on \
             disk across every cached file."
        );
    }
    if let Some(note) = shared_store_note(store, &cache_dir) {
        println!("{note}");
    }
    print_move_leftover(&move_leftover, &cache_dir);
    if let Some(v) = &verification {
        print_duplicate_verification(v);
    }

    strict_verdict(strict, missing_count)
}

/// Shows per-file disk usage for a specific cached repo, sorted by size descending.
///
/// Two figures can differ here, and both are shown when they print
/// differently. The per-file listing is the repo's *logical* files, from
/// [`cache::cache_repo_usage_in`]. The total is the bytes the repo occupies
/// *on disk*, from [`cache::repo_usage_in`]: every physical file in its
/// directory, counted once. That is the figure the whole-cache `du`
/// sorts by and reports as this repo's `size` in `--json` (its text view
/// shows a range instead for quant alternatives), and what `cache delete`
/// frees. Where snapshot entries are copies of their blobs (files `hf-hub`
/// wrote on Windows before v0.12.6 and that `cache dedupe` has not reclaimed)
/// the repo holds the bytes twice, so the total
/// exceeds the sum of the listing. Where they are symlinks shared by several
/// cached revisions, it is the other way round; [`du_repo_gap_note`] says
/// which. Until v0.12.2 the total was that sum, which is how
/// [issue #16](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/16)'s
/// own example printed `5.18 GiB total` for a 10.36 GiB directory.
///
/// Since v0.12.5 a gap with the bytes on disk the larger is attributed in
/// numbers, by [`du_repo_figures`], rather than named.
///
/// Since v0.13.1 a repo behind a link that does not resolve gets a line
/// saying so instead of "No cached files found", and `strict` fails the
/// command after its output for such a repo (`du <repo> --strict`).
// EXPLICIT: sequential pipeline (scan, list, total, attribute the gap); splitting it hides the flow
#[allow(clippy::too_many_lines)]
fn run_du_repo(
    repo_type: cache::RepoType,
    repo_id: &str,
    verify: bool,
    json: bool,
    strict: bool,
) -> Result<(), FetchError> {
    let cache_dir = cache::hf_cache_dir()?;
    let address = repo_type.address(repo_id);
    let files = cache::cache_repo_usage_in(repo_type, repo_id)?;
    let has_partial = cache::repo_has_partial_in(repo_type, repo_id)?;
    let usage = cache::repo_usage_in(repo_type, repo_id)?;
    let disk_bytes = usage.total_size;
    let relocated = cache::repo_relocated_to(repo_type, repo_id)?;
    let missing = cache::repo_relocated_target_missing(repo_type, repo_id)?;
    let verification = if verify && usage.duplicated_bytes > 0 {
        Some(verify_repo_duplicates(&[(
            repo_type,
            repo_id,
            usage.duplicated_bytes,
        )]))
    } else {
        None
    };

    if json {
        print_du_repo_json(
            repo_type,
            repo_id,
            &files,
            usage,
            has_partial,
            &cache_dir,
            verification,
        )?;
        return strict_verdict(strict, usize::from(missing));
    }

    println!("Cache: {}\n", cache_dir.display());

    if files.is_empty() {
        print_relocation(&address, relocated.as_deref(), missing);
        if missing {
            // EXPLICIT: the relocation line above already says why nothing is listed
        } else if disk_bytes == 0 {
            println!("No cached files found for {address}.");
        } else {
            // Blobs with no snapshot entry pointing at them (an interrupted
            // download), or only hf-fm's header cache (`inspect
            // --cache-headers` on a repo never downloaded): no files to list,
            // but real bytes that `cache delete` would free.
            println!(
                "No snapshot files found for {address}, but its directory holds {} on disk.",
                format_size(disk_bytes)
            );
        }
        if has_partial {
            println!("\n  \u{25cf} partial downloads — run `hf-fm status {repo_id}` for details");
        }
        return strict_verdict(strict, usize::from(missing));
    }

    // Files were found, so the link (if any) resolves: `missing` is false.
    println!("  {address}:\n");
    print_relocation(&address, relocated.as_deref(), missing);
    let fw = files
        .iter()
        .map(|f| f.filename.len())
        .max()
        .unwrap_or(4)
        .max(4); // floor: "FILE".len()
    // Sized from the data, like every other hf-fm table (v0.9.6).
    let size_cells: Vec<String> = files.iter().map(|f| format_size(f.size)).collect();
    let sw = size_cells.iter().map(String::len).max().unwrap_or(4).max(4); // floor: "SIZE".len()
    // floor: the `#` column's historical width, so up to 999 files print as before
    let iw = count_column_width(std::iter::once(files.len()), 3);
    let row_width = iw + 2 + sw + 2 + fw;
    println!("  {:>iw$}  {:>sw$}  FILE", "#", "SIZE");

    let mut listed_bytes: u64 = 0;

    // EXPLICIT: accumulates the listing's sum while printing each row.
    for (i, (f, size_cell)) in files.iter().zip(&size_cells).enumerate() {
        listed_bytes = listed_bytes.saturating_add(f.size);
        println!("  {:>iw$}  {:>sw$}  {}", i + 1, size_cell, f.filename);
    }

    println!("  {}", "\u{2500}".repeat(row_width));
    let file_word = pluralize(files.len(), "file", "files");
    // A repo holding N mutually-exclusive `.gguf` quant alternatives gets a
    // min/max range instead of a sum — see `list-files`' identical fix and
    // `discover::gguf_size_range`. Its bytes on disk are still real, so they
    // are always stated beneath the range.
    // BORROW: explicit .as_str() instead of Deref coercion
    let sized: Vec<(&str, Option<u64>)> = files
        .iter()
        .map(|f| (f.filename.as_str(), Some(f.size)))
        .collect();
    // The two figures are compared as printed. The repo directory always
    // holds a few bytes no file lists (`refs/main` alone is 40), and a
    // second line or a note that changes nothing visible is only noise;
    // `--json` keeps the exact figures.
    let listed = format_size(listed_bytes);
    let disk = format_size(disk_bytes);
    let differs = listed != disk;
    if let Some((min, max)) = discover::gguf_size_range(sized) {
        println!(
            "  {} to {}  (mutually exclusive quants, {} {file_word})",
            format_size(min),
            format_size(max),
            files.len(),
        );
        println!("  {disk}  total on disk");
    } else if !differs {
        // One figure, in the same footer form as the whole-cache view, at its
        // own width: the bytes on disk print the same as the listing's sum.
        println!("  {listed}  total ({} {file_word})", files.len());
    } else {
        // Two figures, right-aligned to each other at the wider one's width.
        let tw = listed.len().max(disk.len());
        println!(
            "  {listed:>tw$}  listed above ({} {file_word})",
            files.len()
        );
        println!("  {disk:>tw$}  total on disk");
    }
    // Under the range too: it hides the listing's sum, not the gap.
    if differs {
        match du_repo_figures(listed_bytes, &usage) {
            Some(figures) => println!("\n  {figures}"),
            None => println!(
                "\n  Note: {}",
                du_repo_gap_note(listed_bytes, disk_bytes, has_partial)
            ),
        }
    }
    // `cache dedupe` takes models only, as `du` addresses them.
    if usage.duplicated_bytes > 0 && repo_type == cache::RepoType::Model {
        println!(
            "  `hf-fm cache dedupe {address}` replaces the duplicated copies with hard \
             links to their blobs."
        );
    }
    if usage.shared_size > 0 {
        println!(
            "\n  Note: {} of this repo is in huggingface_hub's shared blob store, \
             where other repos may link the same files. Deleting the repo does \
             not free it; `hf cache prune` reclaims what no repo links to.",
            format_size(usage.shared_size)
        );
    }
    if let Some(v) = &verification {
        print_duplicate_verification(v);
    }

    // Hint the user when this repo has partial downloads (computed above).
    if has_partial {
        println!("\n  \u{25cf} partial downloads — run `hf-fm status {repo_id}` for details");
    }

    Ok(())
}

/// Attributes the bytes on disk that the listing does not show, as figures.
///
/// The listing's sum, the duplicated copies, the orphan blobs, the partial
/// downloads and the bookkeeping together are the bytes on disk, so each
/// non-zero figure is a cause of the gap. Returns `None` when they do not add
/// up to the bytes on disk (the listing exceeds them, as where symlinked
/// entries share a blob across revisions, or a layout this does not
/// account for), and the caller falls back to [`du_repo_gap_note`], which
/// names the possibilities instead.
fn du_repo_figures(listed_bytes: u64, usage: &cache::RepoUsage) -> Option<String> {
    let accounted = listed_bytes
        .saturating_add(usage.duplicated_bytes)
        .saturating_add(usage.orphan_blob_bytes)
        .saturating_add(usage.partial_bytes)
        .saturating_add(usage.bookkeeping_bytes);
    if accounted != usage.total_size {
        return None;
    }
    Some(format!(
        "duplicated copies {} \u{b7} orphan blobs {} \u{b7} partial downloads {} \u{b7} bookkeeping {}",
        format_size(usage.duplicated_bytes),
        format_size(usage.orphan_blob_bytes),
        format_size(usage.partial_bytes),
        format_size(usage.bookkeeping_bytes),
    ))
}

/// Says why `du <repo>`'s bytes on disk differ from its listing's sum.
///
/// The gap runs either way. More on disk: a snapshot entry that copies its
/// blob holds the bytes twice, which is how `hf-hub` writes on Windows; an
/// unfinished download's `.chunked.part` temp blobs count at their full
/// length while listing nothing; and so do a blob that no snapshot entry
/// points at and the repo's bookkeeping (`refs/`, hf-fm's header cache).
/// Less on disk: snapshot entries that are symlinks share their blob, so a
/// repo cached at several revisions, or holding identical files, lists the
/// same bytes more than once.
const fn du_repo_gap_note(listed_bytes: u64, disk_bytes: u64, has_partial: bool) -> &'static str {
    if disk_bytes < listed_bytes {
        "some files listed above share their bytes on disk (one blob behind \
         several cached revisions, or behind identical files)."
    } else if has_partial {
        "the repo holds more on disk than the files listed above: an \
         unfinished download's temp files, and on Windows typically a second \
         copy of each listed file."
    } else {
        "the repo holds more on disk than the files listed above: a second \
         copy of each (as on Windows), blobs that no snapshot points at, or \
         bookkeeping such as refs/ and hf-fm's header cache."
    }
}

/// Serializes `value` as pretty JSON to stdout.
///
/// The shared tail of every `--json` printer added in the v0.10.7 parity work.
///
/// # Errors
///
/// Returns [`FetchError::Http`] if serialization fails.
fn emit_json<T: serde::Serialize>(value: &T) -> Result<(), FetchError> {
    let output = serde_json::to_string_pretty(value)
        .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?;
    println!("{output}");
    Ok(())
}

/// Converts an optional [`SystemTime`](std::time::SystemTime) to Unix epoch
/// seconds, or `None` when absent or before the epoch.
fn system_time_to_unix(t: Option<std::time::SystemTime>) -> Option<u64> {
    t.and_then(|st| st.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
}

/// Per-file leaf for `du --json`.
#[derive(serde::Serialize)]
struct DuFileJson {
    /// Filename relative to the snapshot root.
    filename: String,
    /// File size in bytes.
    size: u64,
}

/// Per-repo entry for `du --json` (flat) and `du --tree --json` (with `files`).
#[derive(serde::Serialize)]
struct DuRepoJson {
    /// Repository identifier, without the type prefix.
    repo_id: String,
    /// What kind of repository this is: `"model"`, `"dataset"` or `"space"`
    /// (new in v0.12.5).
    repo_type: &'static str,
    /// Total size on disk in bytes, shared-store payloads it links included.
    size: u64,
    /// The part of `size` in `huggingface_hub`'s shared blob store, which
    /// deleting the repo does not free (new in v0.12.2). Omitted when zero.
    #[serde(skip_serializing_if = "Option::is_none")]
    shared_bytes: Option<u64>,
    /// The part of `size` that is a snapshot file stored again beside its
    /// blob, as `hf-hub` writes on Windows (new in v0.12.5). `0` when there
    /// are none.
    duplicated_bytes: u64,
    /// Where the repo's bytes live, when its cache entry is a link to another
    /// directory (new in v0.12.5). Omitted for an ordinary repo.
    #[serde(skip_serializing_if = "Option::is_none")]
    relocated_to: Option<String>,
    /// `true` when the cache entry is a link that does not resolve (its disk
    /// unplugged, or re-lettered for a link that holds the letter, or the
    /// target gone), so `size` and
    /// `file_count` read `0` whatever the repo holds (new in v0.13.1).
    /// Omitted when `false`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    target_missing: bool,
    /// Number of files listed across the repo's snapshots.
    file_count: usize,
    /// Whether the repo holds a partial download's temp file (`.chunked.part`,
    /// or the `.incomplete` of `hf-hub` / `huggingface_hub`).
    has_partial: bool,
    /// Most recent file mtime as Unix epoch seconds (`null` if unknown).
    last_modified: Option<u64>,
    /// `true` when this repo's `.gguf` files are mutually-exclusive quant
    /// alternatives rather than shards of one logical file (same meaning as
    /// `list-files --json`'s field of the same name). `size` above is the
    /// repo's bytes on disk either way.
    quant_alternatives: bool,
    /// Smallest cached `.gguf` file's size, present only when `quant_alternatives` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    size_min: Option<u64>,
    /// Largest cached `.gguf` file's size, present only when `quant_alternatives` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    size_max: Option<u64>,
    /// Per-file leaves; present only under `--tree`.
    #[serde(skip_serializing_if = "Option::is_none")]
    files: Option<Vec<DuFileJson>>,
}

/// Top-level shape for `du --json` (all repos) and `du --tree --json`.
#[derive(serde::Serialize)]
struct DuJson {
    /// HF cache directory.
    cache_dir: String,
    /// Per-repo entries, sorted by size descending.
    repos: Vec<DuRepoJson>,
    /// Bytes on disk across the cache: each repo's own bytes, plus
    /// `huggingface_hub`'s shared blob store counted once (see
    /// `shared_store_bytes`).
    total_bytes: u64,
    /// Bytes across all repos that are duplicated copies (new in v0.12.5);
    /// part of `total_bytes`.
    duplicated_bytes: u64,
    /// Total file count across all cached repos.
    total_files: usize,
    /// Number of cached repos.
    repo_count: usize,
    /// Bytes in `huggingface_hub`'s shared blob store (`<cache>/blobs/`),
    /// counted once in `total_bytes` although several repos' `size` may
    /// include the same payloads (new in v0.12.2). Omitted when the cache
    /// has no store.
    #[serde(skip_serializing_if = "Option::is_none")]
    shared_store_bytes: Option<u64>,
    /// What `--verify-duplicates` found; absent without the flag.
    #[serde(skip_serializing_if = "Option::is_none")]
    verification: Option<DuplicateVerification>,
    /// Bytes on disk by volume (a drive letter on Windows, or
    /// `\\?\Volume{GUID}` for a volume with none, since v0.14.0), present
    /// only when the cache's bytes sit on more than one, as after a repo was
    /// moved to another disk behind a link (new in v0.12.5). Sums to
    /// `total_bytes`.
    #[serde(skip_serializing_if = "Option::is_none")]
    volume_bytes: Option<BTreeMap<String, u64>>,
    /// Bytes in the cache's `.hf-fm-move/` directory: originals kept by
    /// `cache move --keep-original`, or what an interrupted move left (new in
    /// v0.13.0). Not part of `total_bytes`, since no listing counts them.
    /// Omitted when there are none.
    #[serde(skip_serializing_if = "Option::is_none")]
    move_leftover_bytes: Option<u64>,
    /// Repos an interrupted move left out of the cache, set aside in
    /// `.hf-fm-move/` and not put back: what each names may be the only copy
    /// the cache has, and the next `cache move` of the repo restores it (new
    /// in v0.13.0). Since v0.14.0 also a repo whose relink was cut short
    /// after its old link was removed (`new_link`). Omitted when there are
    /// none.
    #[serde(skip_serializing_if = "Option::is_none")]
    stranded_moves: Option<Vec<StrandedMoveJson>>,
}

/// One repo an interrupted move left out of the cache, in `du --json`.
#[derive(serde::Serialize)]
struct StrandedMoveJson {
    /// Repository identifier.
    repo_id: String,
    /// `"model"`, `"dataset"` or `"space"`.
    repo_type: &'static str,
    /// What was set aside: `<cache>/.hf-fm-move/<folder>.swap`; or, with
    /// `new_link`, `<cache>/.hf-fm-move/<folder>.relink`.
    aside: String,
    /// `true` when `aside` is the new link an interrupted relink left, which
    /// holds none of the repo's bytes (new in v0.14.0). Omitted otherwise.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    new_link: bool,
}

/// Top-level shape for `du <repo> --json` (per-file drill-down).
#[derive(serde::Serialize)]
struct DuRepoDetailJson {
    /// HF cache directory.
    cache_dir: String,
    /// Repository identifier, without the type prefix.
    repo_id: String,
    /// What kind of repository this is: `"model"`, `"dataset"` or `"space"`
    /// (new in v0.12.5).
    repo_type: &'static str,
    /// Per-file entries, sorted by size descending.
    files: Vec<DuFileJson>,
    /// Bytes the repo occupies on disk: every physical file in its
    /// directory, counted once. Always equal to `du --json`'s `size`
    /// for the same repo. Until v0.12.2 this was the sum of `files[].size`,
    /// which is now `listed_bytes`
    /// ([#16](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/issues/16)).
    total_bytes: u64,
    /// Sum of `files[].size`, the repo's logical files (new in v0.12.2).
    /// Smaller than `total_bytes` where snapshot entries are copies of their
    /// blobs rather than links to them, which is always the case for files
    /// `hf-hub` writes on Windows, and larger where symlinked entries share
    /// one blob, as across several cached revisions.
    listed_bytes: u64,
    /// Where the repo's bytes live, when its cache entry is a link to another
    /// directory (new in v0.12.5). Omitted for an ordinary repo.
    #[serde(skip_serializing_if = "Option::is_none")]
    relocated_to: Option<String>,
    /// `true` when the cache entry is a link that does not resolve, so every
    /// figure here reads `0` (new in v0.13.1). Omitted when `false`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    target_missing: bool,
    /// Bytes of blobs that a snapshot file also holds as a separate copy
    /// (new in v0.12.5); part of `total_bytes`.
    duplicated_bytes: u64,
    /// Bytes of blobs that no snapshot points at, no copy duplicates and no
    /// partial download owns (new in v0.12.5); part of `total_bytes`.
    orphan_blob_bytes: u64,
    /// Bytes of partial downloads and their resume sidecars (new in
    /// v0.12.5); part of `total_bytes`.
    partial_bytes: u64,
    /// Bytes outside `blobs/` and `snapshots/`: `refs/` and hf-fm's own
    /// sidecars (new in v0.12.5); part of `total_bytes`.
    bookkeeping_bytes: u64,
    /// The part of `total_bytes` in `huggingface_hub`'s shared blob store,
    /// which deleting the repo does not free (new in v0.12.2). Omitted when
    /// zero.
    #[serde(skip_serializing_if = "Option::is_none")]
    shared_bytes: Option<u64>,
    /// Number of files.
    file_count: usize,
    /// Whether the repo holds a partial download's temp file (`.chunked.part`,
    /// or the `.incomplete` of `hf-hub` / `huggingface_hub`).
    has_partial: bool,
    /// `true` when this repo's `.gguf` files are mutually-exclusive quant
    /// alternatives rather than shards of one logical file (see
    /// `list-files --json`'s identical field). A new, additive field.
    quant_alternatives: bool,
    /// Smallest cached `.gguf` file's size, present only when `quant_alternatives` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    size_min: Option<u64>,
    /// Largest cached `.gguf` file's size, present only when `quant_alternatives` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    size_max: Option<u64>,
    /// What `--verify-duplicates` found; absent without the flag, or when the
    /// repo holds no duplicated copy.
    #[serde(skip_serializing_if = "Option::is_none")]
    verification: Option<DuplicateVerification>,
}

/// Prints the `du` all-repos summary as JSON (flat — no per-file leaves).
///
/// Each summary comes with whether its link does not resolve
/// ([`target_missing`]).
fn print_du_json(
    summaries: &[(&cache::CachedModelSummary, bool)],
    store: u64,
    cache_dir: &std::path::Path,
    verification: Option<DuplicateVerification>,
    volumes: Option<Vec<(String, u64)>>,
    move_leftover: &MoveLeftovers,
) -> Result<(), FetchError> {
    let mut total_files: usize = 0;
    let mut duplicated_bytes: u64 = 0;
    let mut repos: Vec<DuRepoJson> = Vec::with_capacity(summaries.len());
    // EXPLICIT: accumulates totals alongside entry construction.
    for &(s, target_missing) in summaries {
        total_files = total_files.saturating_add(s.file_count);
        duplicated_bytes = duplicated_bytes.saturating_add(s.duplicated_bytes);
        repos.push(DuRepoJson {
            // BORROW: explicit .clone() for owned String field
            repo_id: s.repo_id.clone(),
            repo_type: s.repo_type.label(),
            size: s.total_size,
            shared_bytes: (s.shared_size > 0).then_some(s.shared_size),
            duplicated_bytes: s.duplicated_bytes,
            // BORROW: explicit .to_string() for Path → String
            relocated_to: s.relocated_to.as_ref().map(|t| t.display().to_string()),
            target_missing,
            file_count: s.file_count,
            has_partial: s.has_partial,
            last_modified: system_time_to_unix(s.last_modified),
            quant_alternatives: s.gguf_size_range.is_some(),
            size_min: s.gguf_size_range.map(|(min, _)| min),
            size_max: s.gguf_size_range.map(|(_, max)| max),
            files: None,
        });
    }
    let result = DuJson {
        // BORROW: explicit .to_string() for Path → String
        cache_dir: cache_dir.display().to_string(),
        repo_count: repos.len(),
        total_bytes: cache_bytes_on_disk(
            summaries
                .iter()
                .map(|&(s, _)| (s.total_size, s.shared_size)),
            store,
        ),
        duplicated_bytes,
        repos,
        total_files,
        shared_store_bytes: (store > 0).then_some(store),
        verification,
        volume_bytes: volumes.map(|v| v.into_iter().collect()),
        move_leftover_bytes: (move_leftover.bytes > 0).then_some(move_leftover.bytes),
        stranded_moves: move_leftover.stranded_json(),
    };
    emit_json(&result)
}

/// Prints the `du --tree` view as JSON (nested — each repo carries its files).
fn print_du_tree_json(
    repos: &[CacheTreeRepo],
    store: u64,
    cache_dir: &std::path::Path,
) -> Result<(), FetchError> {
    let move_leftover = move_leftovers()?;
    let mut total_files: usize = 0;
    let mut duplicated_bytes: u64 = 0;
    let mut out: Vec<DuRepoJson> = Vec::with_capacity(repos.len());
    // EXPLICIT: accumulates totals alongside entry construction.
    for r in repos {
        total_files = total_files.saturating_add(r.file_count);
        duplicated_bytes = duplicated_bytes.saturating_add(r.duplicated_bytes);
        let files = r
            .files
            .iter()
            .map(|f| DuFileJson {
                // BORROW: explicit .clone() for owned String field
                filename: f.filename.clone(),
                size: f.size,
            })
            .collect();
        out.push(DuRepoJson {
            // BORROW: explicit .clone() for owned String field
            repo_id: r.repo_id.clone(),
            repo_type: r.repo_type.label(),
            size: r.total_size,
            shared_bytes: (r.shared_size > 0).then_some(r.shared_size),
            duplicated_bytes: r.duplicated_bytes,
            // BORROW: explicit .to_string() for Path → String
            relocated_to: r.relocated_to.as_ref().map(|t| t.display().to_string()),
            target_missing: r.target_missing,
            file_count: r.file_count,
            has_partial: r.has_partial,
            last_modified: system_time_to_unix(r.last_modified),
            quant_alternatives: r.gguf_size_range.is_some(),
            size_min: r.gguf_size_range.map(|(min, _)| min),
            size_max: r.gguf_size_range.map(|(_, max)| max),
            files: Some(files),
        });
    }
    let result = DuJson {
        // BORROW: explicit .to_string() for Path → String
        cache_dir: cache_dir.display().to_string(),
        repo_count: out.len(),
        repos: out,
        total_bytes: cache_bytes_on_disk(
            repos.iter().map(|r| (r.total_size, r.shared_size)),
            store,
        ),
        duplicated_bytes,
        total_files,
        shared_store_bytes: (store > 0).then_some(store),
        verification: None,
        volume_bytes: volume_totals(
            repos
                .iter()
                .map(|r| (r.total_size, r.shared_size, r.relocated_to.as_deref())),
            store,
            cache_dir,
        )
        .map(|v| v.into_iter().collect()),
        move_leftover_bytes: (move_leftover.bytes > 0).then_some(move_leftover.bytes),
        stranded_moves: move_leftover.stranded_json(),
    };
    emit_json(&result)
}

/// Prints a single repo's per-file disk usage as JSON.
///
/// `usage.total_size` becomes `total_bytes` (bytes on disk, as in `du
/// --json`'s per-repo `size`); the sum of the listing becomes `listed_bytes`.
/// See [`run_du_repo`] for why the two differ.
fn print_du_repo_json(
    repo_type: cache::RepoType,
    repo_id: &str,
    files: &[cache::CacheFileUsage],
    usage: cache::RepoUsage,
    has_partial: bool,
    cache_dir: &std::path::Path,
    verification: Option<DuplicateVerification>,
) -> Result<(), FetchError> {
    let mut listed_bytes: u64 = 0;
    let mut entries: Vec<DuFileJson> = Vec::with_capacity(files.len());
    // EXPLICIT: accumulates the listing's sum alongside entry construction.
    for f in files {
        listed_bytes = listed_bytes.saturating_add(f.size);
        entries.push(DuFileJson {
            // BORROW: explicit .clone() for owned String field
            filename: f.filename.clone(),
            size: f.size,
        });
    }
    // BORROW: explicit .as_str() instead of Deref coercion
    let sized: Vec<(&str, Option<u64>)> = files
        .iter()
        .map(|f| (f.filename.as_str(), Some(f.size)))
        .collect();
    let range = discover::gguf_size_range(sized);
    let quant_alternatives = range.is_some();
    let size_min = range.map(|(min, _)| min);
    let size_max = range.map(|(_, max)| max);

    let result = DuRepoDetailJson {
        // BORROW: explicit .to_string()/.to_owned() for owned fields
        cache_dir: cache_dir.display().to_string(),
        repo_id: repo_id.to_owned(),
        repo_type: repo_type.label(),
        file_count: entries.len(),
        files: entries,
        total_bytes: usage.total_size,
        listed_bytes,
        duplicated_bytes: usage.duplicated_bytes,
        // BORROW: explicit .to_string() for Path → String
        relocated_to: cache::repo_relocated_to(repo_type, repo_id)?
            .map(|t| t.display().to_string()),
        target_missing: cache::repo_relocated_target_missing(repo_type, repo_id)?,
        orphan_blob_bytes: usage.orphan_blob_bytes,
        partial_bytes: usage.partial_bytes,
        bookkeeping_bytes: usage.bookkeeping_bytes,
        shared_bytes: (usage.shared_size > 0).then_some(usage.shared_size),
        has_partial,
        quant_alternatives,
        size_min,
        size_max,
        verification,
    };
    emit_json(&result)
}

// ============================================================================
// du --tree: hierarchical cache view (repos as branches, files as leaves)
// ============================================================================

/// Returns `singular` when `n == 1`, otherwise `plural`.
///
/// Grammar helper for runtime-counted nouns:
/// `pluralize(n, "file", "files")`.
const fn pluralize<'a>(n: usize, singular: &'a str, plural: &'a str) -> &'a str {
    if n == 1 { singular } else { plural }
}

/// Says, on stderr, which `.safetensors` files a repo-level read left out and
/// why, one note per reason, and whether a `model_index.json` went unread.
///
/// Prints nothing when every file was read; see [`left_out_note`] for the
/// wording. The notes go to stderr so that stdout stays pure `JSON` under
/// `--json`.
fn print_selection_notes<T>(repo_id: Option<&str>, read: &inspect::RepoSafetensors<T>) {
    print_left_out(
        repo_id,
        &read.left_out,
        // BORROW: explicit .as_deref() for Option<String> → Option<&str>
        read.pipeline_unread.as_deref(),
        &read.variant_missing,
    );
}

/// The body of [`print_selection_notes`], shared with [`print_plan_notes`].
fn print_left_out(
    repo_id: Option<&str>,
    left_out: &[inspect::LeftOutFile],
    pipeline_unread: Option<&str>,
    variant_missing: &[String],
) {
    for note in left_out_notes(repo_id, left_out) {
        eprintln!("{note}");
    }
    if let Some(why) = pipeline_unread {
        eprintln!("{}", pipeline_unread_note(repo_id, why));
    }
    if let Some(note) = variant_missing_note(repo_id, variant_missing) {
        eprintln!("{note}");
    }
}

/// The notes for `left_out`, one per reason, in the order of
/// [`inspect::LeftOutReason`]'s variants.
fn left_out_notes(repo_id: Option<&str>, left_out: &[inspect::LeftOutFile]) -> Vec<String> {
    let mut by_reason: BTreeMap<inspect::LeftOutReason, Vec<(&str, Option<u64>)>> = BTreeMap::new();
    for file in left_out {
        by_reason
            .entry(file.reason)
            .or_default()
            // BORROW: explicit .as_str() instead of Deref coercion
            .push((file.filename.as_str(), file.size));
    }
    by_reason
        .into_iter()
        .filter_map(|(reason, files)| left_out_note(repo_id, left_out_phrase(reason), &files))
        .collect()
}

/// How a note describes the files left out for `reason`.
const fn left_out_phrase(reason: inspect::LeftOutReason) -> &'static str {
    match reason {
        inspect::LeftOutReason::NotInIndex => "not named by the shard index",
        inspect::LeftOutReason::Variant => "holding another variant of the weights",
        inspect::LeftOutReason::NotInPipeline => "not read by the pipeline in model_index.json",
        inspect::LeftOutReason::SecondCopy => "holding a second copy of the weights",
        // EXPLICIT: `#[non_exhaustive]`; a later reason still gets a true phrase
        _ => "not read by the model's loader",
    }
}

/// The note naming the folders that lack the variant asked for, or `None`
/// when every folder has it; `.` is worded as the repository root.
fn variant_missing_note(repo_id: Option<&str>, folders: &[String]) -> Option<String> {
    if folders.is_empty() {
        return None;
    }
    let scope = repo_id.map_or_else(String::new, |r| format!(" of {r}"));
    let names: Vec<&str> = folders
        .iter()
        // BORROW: explicit .as_str() instead of Deref coercion
        .map(|f| if f == "." { "the root" } else { f.as_str() })
        .collect();
    Some(format!(
        "Note: no file of this variant in {}{scope}; the weights there are used as they are",
        names.join(", ")
    ))
}

/// The library configuration for a repo-level read of `.safetensors`.
///
/// # Errors
///
/// Returns [`FetchError::InvalidPattern`] if the builder fails (it sets no
/// pattern, so it should not).
fn repo_read_config(
    revision: Option<&str>,
    token: Option<&str>,
    variant: Option<&str>,
) -> Result<FetchConfig, FetchError> {
    let mut builder = FetchConfig::builder();
    if let Some(revision) = revision {
        builder = builder.revision(revision);
    }
    if let Some(token) = token {
        builder = builder.token(token);
    }
    if let Some(variant) = variant {
        builder = builder.variant(variant);
    }
    builder.build()
}

/// The note for a `model_index.json` that could not be read.
fn pipeline_unread_note(repo_id: Option<&str>, why: &str) -> String {
    let scope = repo_id.map_or_else(String::new, |r| format!(" of {r}"));
    format!(
        "Note: model_index.json{scope} could not be read ({why}), so files outside the pipeline may be included"
    )
}

/// The note for `files`, given as `(filename, size)`, that were left out for
/// the same reason, which `phrase` states; `None` when there are none.
///
/// `repo_id` is given when the command reads more than one repo (`diff`), so
/// the note says which one. At most [`LEFT_OUT_NAMES_SHOWN`] names are
/// listed, after the files' total size when every size is known.
fn left_out_note(
    repo_id: Option<&str>,
    phrase: &str,
    files: &[(&str, Option<u64>)],
) -> Option<String> {
    if files.is_empty() {
        return None;
    }
    let n = files.len();
    let sizes: Option<u64> = files.iter().map(|(_, size)| *size).sum();
    let total = sizes.map_or_else(String::new, |s| format!(" ({})", format_size(s)));
    let scope = repo_id.map_or_else(String::new, |r| format!(" in {r}"));
    let names: Vec<&str> = files
        .iter()
        .take(LEFT_OUT_NAMES_SHOWN)
        .map(|(name, _)| *name)
        .collect();
    let more = n.saturating_sub(LEFT_OUT_NAMES_SHOWN);
    let tail = if more == 0 {
        String::new()
    } else {
        format!(" and {more} more")
    };
    Some(format!(
        "Left out {n} {}{total} {phrase}{scope}: {}{tail}",
        pluralize(n, "file", "files"),
        names.join(", ")
    ))
}

/// The most file names [`left_out_note`] lists before "and N more".
const LEFT_OUT_NAMES_SHOWN: usize = 3;

/// Formats a file-count parenthetical with correct singular/plural form.
///
/// Returns `"(1 file)"` for `n == 1` and `"(N files)"` otherwise.
fn format_file_count(n: usize) -> String {
    format!("({n} {})", pluralize(n, "file", "files"))
}

/// Returns `true` when `name` contains `pattern` as a **case-insensitive**
/// substring.
///
/// The single match predicate behind every `--filter` call site in `inspect`
/// and `diff`, so they all agree with the case-insensitive substring contract
/// `inspect --pick` adopted in v0.10.5 — e.g. `--filter "Layers.0"` now
/// matches `model.layers.0.*`. Both operands are lowercased per call; tensor
/// name lists are bounded (hundreds–thousands of entries), so the per-name
/// allocation is not a hot-path concern.
fn matches_filter(name: &str, pattern: &str) -> bool {
    // BORROW: explicit .as_str() for the lowercased String → &str
    name.to_lowercase()
        .contains(pattern.to_lowercase().as_str())
}

/// Builds the table-of-contents-style dotted leader that runs from a repo
/// id to its size, of the exact `width` between the two.
///
/// `to_size_column` is where the size column starts, counted from the
/// leader's start. Dots sit every third column on a grid anchored there, so
/// they line up vertically on every branch line of the tree. The leader
/// keeps at least two spaces after the repo id and at least two before the
/// size: a full-width size gets exactly two, and a narrower one, which
/// starts further right, gets the dots running on into the size column up
/// to a gap of two to four spaces, rather than a long blank run. A leader
/// too short to hold a dot under those margins, at most six columns, is
/// left blank.
fn dot_leader(width: usize, to_size_column: usize) -> String {
    (0..width)
        .map(|j| {
            let on_grid = j % 3 == to_size_column % 3;
            if on_grid && j >= 2 && j + 3 <= width {
                '.'
            } else {
                ' '
            }
        })
        .collect()
}

/// Repo branch in the `du --tree` view.
///
/// Carries the per-repo aggregates already computed by
/// [`cache::cache_summary`] plus the per-file leaves produced by
/// [`cache::cache_repo_usage`]. The tree has a fixed two-level shape
/// (repo → file), so a flat pair of structs is sufficient — no recursive
/// node enum is needed (cf. `inspect --tree`'s `TreeNode`, which is
/// arbitrarily deep).
struct CacheTreeRepo {
    /// Repository identifier (e.g., `"google/gemma-2-2b-it"`), without the
    /// type prefix.
    repo_id: String,
    /// What kind of repository this is.
    repo_type: cache::RepoType,
    /// How the repo is addressed on the command line and printed in the
    /// tree: `repo_id`, behind `datasets/` or `spaces/` for the others.
    address: String,
    /// Bytes of the repo that are duplicated copies, from
    /// [`cache::CachedModelSummary::duplicated_bytes`].
    duplicated_bytes: u64,
    /// Where the repo's bytes live when its cache entry is a link, from
    /// [`cache::CachedModelSummary::relocated_to`].
    relocated_to: Option<PathBuf>,
    /// Whether that link does not resolve ([`target_missing`]), so the sizes
    /// and the file count below read `0` whatever the repo holds.
    target_missing: bool,
    /// Bytes the repo occupies on disk, from
    /// [`cache::CachedModelSummary::total_size`]: every physical file in
    /// the repo's directory, counted once, plus the shared-store payloads it
    /// links to.
    total_size: u64,
    /// The part of `total_size` in `huggingface_hub`'s shared blob store,
    /// from [`cache::CachedModelSummary::shared_size`].
    shared_size: u64,
    /// Number of files listed across the repo's snapshots.
    file_count: usize,
    /// Whether the repo holds a partial download's temp file (`.chunked.part`,
    /// or the `.incomplete` of `hf-hub` / `huggingface_hub`).
    has_partial: bool,
    /// Most recent file modification time, if available.
    last_modified: Option<std::time::SystemTime>,
    /// `(min, max)` size across this repo's `.gguf` files, when they are
    /// mutually-exclusive quant alternatives (see
    /// [`discover::gguf_size_range`]). `None` when not applicable.
    gguf_size_range: Option<(u64, u64)>,
    /// Per-file leaves, sorted by size descending.
    files: Vec<CacheTreeFile>,
}

/// File leaf in the `du --tree` view.
struct CacheTreeFile {
    /// Filename relative to the snapshot root (e.g., `"tokenizer/vocab.json"`).
    filename: String,
    /// File size in bytes.
    size: u64,
}

/// Builds a `du --tree` forest from the local cache, sorted by total size descending.
///
/// One [`CacheTreeRepo`] per cached `models--*` directory; its [`CacheTreeFile`]
/// leaves come pre-sorted by size descending from [`cache::cache_repo_usage`].
fn build_cache_tree() -> Result<Vec<CacheTreeRepo>, FetchError> {
    // The same listing as `run_du`, with the same display-layer filter.
    let summaries = du_listing()?;
    let cache_dir = cache::hf_cache_dir()?;

    let mut repos: Vec<CacheTreeRepo> = Vec::with_capacity(summaries.len());
    for s in summaries {
        let missing = target_missing(&s, &cache_dir);
        // BORROW: explicit .as_str() instead of Deref coercion
        let usage = cache::cache_repo_usage_in(s.repo_type, s.repo_id.as_str())?;
        let files: Vec<CacheTreeFile> = usage
            .into_iter()
            .map(|f| CacheTreeFile {
                filename: f.filename,
                size: f.size,
            })
            .collect();
        repos.push(CacheTreeRepo {
            address: s.repo_type.address(&s.repo_id),
            repo_id: s.repo_id,
            repo_type: s.repo_type,
            duplicated_bytes: s.duplicated_bytes,
            relocated_to: s.relocated_to,
            target_missing: missing,
            total_size: s.total_size,
            shared_size: s.shared_size,
            file_count: s.file_count,
            has_partial: s.has_partial,
            last_modified: s.last_modified,
            gguf_size_range: s.gguf_size_range,
            files,
        });
    }

    Ok(repos)
}

/// Cap on the file-leaf name column, in characters.
///
/// Names ≤ this width are padded to it so the file-leaf size column lines
/// up vertically across every repo in the tree. Names longer than the cap
/// overflow into the size column locally — preserving full info on outlier
/// paths (e.g. the deeply-nested `gemma_2b_blocks.0.…/sae_weights.safetensors`
/// SAE filenames) without dragging every other repo's column to that width.
const FILE_NAME_WIDTH_CAP: usize = 60;

/// Column widths for the cache tree, derived from the actual data.
///
/// Computed once in [`run_du_tree`] and reused by [`render_cache_tree`],
/// [`render_file_leaves`], and the footer rule via
/// [`CacheTreeWidths::rule_width`] — keeping the repo-total size column
/// (on branch lines) and the file size column (on leaf lines) sharing a
/// single vertical column so all sizes right-align across the whole tree,
/// and the rule visually flush with the widest repo branch line.
struct CacheTreeWidths {
    /// Repo-id column on the repo branch line. Padded up beyond the
    /// natural max repo-id length when needed so the size column on the
    /// branch line lines up with the size column on leaf lines.
    repo: usize,
    /// Shared size column width — used by both the repo-total on branch
    /// lines and the file size on leaf lines. Right-aligned in both, so
    /// every size string in the tree shares a common right edge.
    size: usize,
    /// `(N files)` column on the repo branch line.
    files: usize,
    /// Age column on the repo branch line (zero when `--age` is off).
    age: usize,
    /// File-leaf name column. Naturally capped at [`FILE_NAME_WIDTH_CAP`],
    /// but padded up beyond that cap when needed so the leaf size column
    /// lines up with the branch size column.
    file_name: usize,
    /// File-leaf size column. Equal to [`Self::size`] — kept as a separate
    /// field so the renderer reads the right intent at the leaf call site.
    file_size: usize,
}

impl CacheTreeWidths {
    /// Computes column widths from a slice of repo branches.
    ///
    /// `age` toggles whether the age column is sized; when off, the field
    /// is left at zero so the footer-rule formula can ignore it without a
    /// branch. File-leaf widths are computed *globally* across every file
    /// in every repo (so a leaf's size column lines up with all other
    /// leaves in the tree, regardless of which repo it belongs to).
    ///
    /// To align the repo-total size column (on branch lines) with the file
    /// size column (on leaf lines), the repo-id column and file-name
    /// column are padded up so both size columns share the same start
    /// position — with branch lines, the size column starts at
    /// `2 + 4 + repo + 2` and on leaf lines at `2 + 4 + 4 + file_name + 2`,
    /// so `repo = file_name + 4` keeps them flush.
    fn compute(repos: &[CacheTreeRepo], age: bool) -> Self {
        // Floors are minimum widths that keep a small cache's tree from
        // collapsing. The tree has no header row to size them, so they are
        // its own (the flat view's minimums are REPO 48 and SIZE 4); only
        // AGE's 15 is shared with the flat view.
        let natural_repo = repos
            .iter()
            .map(|r| r.address.len())
            .max()
            .unwrap_or(0)
            .max(10); // floor: a short repo ID's width

        let natural_size = repos
            .iter()
            .map(|r| format_repo_size_cell(r.total_size, r.gguf_size_range).len())
            .max()
            .unwrap_or(0)
            .max(8); // floor: typical "x.xx GiB" length

        let files = repos
            .iter()
            .map(|r| format_file_count(r.file_count).len())
            .max()
            .unwrap_or(0);

        let age = if age {
            repos
                .iter()
                // `1` is the em-dash fallback width, used when a repo's
                // mtime cannot be read.
                .map(|r| r.last_modified.map_or(1, |t| format_age(t).len()))
                .max()
                .unwrap_or(0)
                .max(15) // floor: matches `du --age` AGE column
        } else {
            0
        };

        let natural_file_name = repos
            .iter()
            .flat_map(|r| r.files.iter())
            .map(|f| f.filename.len())
            .max()
            .unwrap_or(0)
            .min(FILE_NAME_WIDTH_CAP);

        let natural_file_size = repos
            .iter()
            .flat_map(|r| r.files.iter())
            .map(|f| format_size(f.size).len())
            .max()
            .unwrap_or(0);

        // Align the size column across branch lines and leaf lines.
        // Branch size starts at: 2 + 4 + repo + 2          = repo + 8
        // Leaf   size starts at: 2 + 4 + 4 + file_name + 2 = file_name + 12
        // Pad the shorter side so both columns share the same start, then
        // use a single width for the size column so right-edges also align.
        let size_start = (natural_repo + 8).max(natural_file_name + 12);
        let repo = size_start - 8;
        let file_name = size_start - 12;
        let size = natural_size.max(natural_file_size);

        Self {
            repo,
            size,
            files,
            age,
            file_name,
            file_size: size,
        }
    }

    /// Width of the visual rule under the tree, sized to the widest repo branch.
    ///
    /// Counts the leading 4-char connector (`├── ` or `└── `) plus each
    /// rendered column and the 2-char gaps between them. When `--age` is
    /// off the age column contributes zero.
    fn rule_width(&self) -> usize {
        // 4 (connector) + repo + 2 + size + 2 + files + (2 + age, when active).
        let mut w = 4 + self.repo + 2 + self.size + 2 + self.files;
        if self.age > 0 {
            w += 2 + self.age;
        }
        w
    }
}

/// Renders the cache tree to stdout using Unicode box-drawing connectors.
///
/// `age` controls the optional last-modified column on repo branch lines.
/// File leaves never show age (mirroring `du --age`'s repo-only column).
fn render_cache_tree(repos: &[CacheTreeRepo], widths: &CacheTreeWidths, age: bool) {
    for (i, repo) in repos.iter().enumerate() {
        let is_last = i + 1 == repos.len();
        render_repo_node(repo, is_last, widths, age);
    }
}

/// Renders a single repo branch and its file leaves.
///
/// The gap between the repo id and its size is a dotted leader
/// ([`dot_leader`]), `"  .  .  .  "`, so the eye can travel from a short
/// repo name to the (possibly far) shared size column. The size column
/// starts `widths.repo + 2 - repo_id.len()` after the repo id, where
/// [`CacheTreeWidths::compute`] reserved it on both branch and leaf lines,
/// and sizes are right-aligned in it, so the leader spans that distance
/// plus however much narrower than the column this repo's size is.
fn render_repo_node(repo: &CacheTreeRepo, is_last: bool, widths: &CacheTreeWidths, age: bool) {
    let connector = if is_last { "└── " } else { "├── " };
    let indent = if is_last { "    " } else { "│   " };

    // A repo behind a link that does not resolve has no size or file count
    // to show, as in the flat view: its zeros are an unreadable target.
    let (size_str, files_str) = if repo.target_missing {
        (String::from("\u{2014}"), String::from("\u{2014}"))
    } else {
        (
            format_repo_size_cell(repo.total_size, repo.gguf_size_range),
            format_file_count(repo.file_count),
        )
    };
    let partial_marker = if repo.has_partial { "  \u{25cf}" } else { "" };
    let relocated = relocation_marker(repo.relocated_to.as_deref(), repo.target_missing);

    // `widths.repo >= repo_id.len()` and `widths.size >= size_str.len()` by
    // construction, so the saturating_subs are defensive, not load-bearing.
    // The size is measured in characters: the `—` of a missing target is one
    // character but three bytes.
    let to_size_column = (widths.repo + 2).saturating_sub(repo.address.len());
    let leader = dot_leader(
        to_size_column + widths.size.saturating_sub(size_str.chars().count()),
        to_size_column,
    );

    if age {
        let age_str = repo
            .last_modified
            .map_or_else(|| "\u{2014}".to_owned(), format_age);
        println!(
            "  {connector}{repo}{leader}{size}  {files:<fw$}  {age_str:<aw$}{partial_marker}{relocated}",
            repo = repo.address,
            size = size_str,
            files = files_str,
            fw = widths.files,
            aw = widths.age,
        );
    } else {
        println!(
            "  {connector}{repo}{leader}{size}  {files}{partial_marker}{relocated}",
            repo = repo.address,
            size = size_str,
            files = files_str,
        );
    }

    render_file_leaves(&repo.files, indent, widths);
}

/// Renders the file leaves under a repo branch using the tree-wide name/size widths.
///
/// `widths.file_name` is the global, capped name column (see
/// [`FILE_NAME_WIDTH_CAP`]) — names shorter than it are padded so size
/// columns line up vertically across every repo; names longer than it
/// overflow locally without dragging the other repos' columns out.
fn render_file_leaves(files: &[CacheTreeFile], indent: &str, widths: &CacheTreeWidths) {
    if files.is_empty() {
        return;
    }

    for (i, file) in files.iter().enumerate() {
        let is_last = i + 1 == files.len();
        let connector = if is_last { "└── " } else { "├── " };
        println!(
            "  {indent}{connector}{name:<nw$}  {size:>sw$}",
            name = file.filename,
            size = format_size(file.size),
            nw = widths.file_name,
            sw = widths.file_size,
        );
    }
}

/// Hierarchical cache view: every cached repo and its files in one box-drawing tree.
///
/// Composes with `--age` (adds a last-modified column on repo branches).
/// With `strict`, fails after its output when a repo is behind a link that
/// does not resolve (since v0.13.1).
fn run_du_tree(age: bool, json: bool, strict: bool) -> Result<(), FetchError> {
    let cache_dir = cache::hf_cache_dir()?;
    let repos = build_cache_tree()?;
    let store = cache::shared_store_size()?;
    let missing_count = repos.iter().filter(|r| r.target_missing).count();

    if json {
        print_du_tree_json(&repos, store, &cache_dir)?;
        return strict_verdict(strict, missing_count);
    }

    println!("Cache: {}\n", cache_dir.display());

    let move_leftover = move_leftovers()?;
    if repos.is_empty() {
        println!("No models found in local cache.");
        print_move_leftover(&move_leftover, &cache_dir);
        return Ok(());
    }

    let widths = CacheTreeWidths::compute(&repos, age);
    render_cache_tree(&repos, &widths, age);

    let total_size =
        cache_bytes_on_disk(repos.iter().map(|r| (r.total_size, r.shared_size)), store);
    let total_files: usize = repos
        .iter()
        .map(|r| r.file_count)
        .fold(0_usize, usize::saturating_add);
    let any_partial = repos.iter().any(|r| r.has_partial);
    let any_quant_alternatives = repos.iter().any(|r| r.gguf_size_range.is_some());
    let total_dup = repos
        .iter()
        .map(|r| r.duplicated_bytes)
        .fold(0_u64, u64::saturating_add);
    let dup_repos = repos.iter().filter(|r| r.duplicated_bytes > 0).count();

    println!("  {}", "\u{2500}".repeat(widths.rule_width()));
    // A footer, as in the flat view: it takes its own width.
    println!(
        "  {}  total ({} {}, {} {})",
        format_size(total_size),
        repos.len(),
        pluralize(repos.len(), "repo", "repos"),
        total_files,
        pluralize(total_files, "file", "files"),
    );
    if let Some(volumes) = volume_totals(
        repos
            .iter()
            .map(|r| (r.total_size, r.shared_size, r.relocated_to.as_deref())),
        store,
        &cache_dir,
    ) {
        print_volume_totals(&volumes);
    }
    print_duplicate_footer(
        total_dup,
        dup_repos,
        total_size,
        repos
            .iter()
            .any(|r| r.repo_type == cache::RepoType::Model && r.duplicated_bytes > 0),
    );
    if any_partial {
        println!("  \u{25cf} = partial downloads");
    }
    if repos.iter().any(|r| r.relocated_to.is_some()) {
        println!("  \u{2192} = relocated: the repo's directory is a link to where its bytes are");
    }
    print_target_missing_footer(
        &repos
            .iter()
            .filter(|r| r.target_missing)
            .map(|r| r.relocated_to.as_deref())
            .collect::<Vec<_>>(),
    );
    if any_quant_alternatives {
        println!(
            "  Note: a size range means that repo's cached `.gguf` files are \
             mutually exclusive quant alternatives rather than shards of one \
             file — you likely only need one of them. The total above still \
             reflects real bytes on disk across every cached file."
        );
    }
    if let Some(note) = shared_store_note(store, &cache_dir) {
        println!("{note}");
    }
    print_move_leftover(&move_leftover, &cache_dir);

    strict_verdict(strict, missing_count)
}

/// Removes partial downloads' temp files from the `HuggingFace` cache:
/// hf-fm's `.chunked.part` files (with their sidecars), and the
/// `.incomplete` files `hf-hub` and `huggingface_hub` leave behind.
///
/// An `.incomplete` file whose download lock is still held belongs to a
/// running download; it is listed as skipped and never removed (see
/// `cache::PartialFile::is_in_use`).
///
/// When `repo_filter` is `Some`, only that repo is scanned.
/// With `--dry-run`, prints what would be removed without deleting.
/// With `--yes`, skips the confirmation prompt.
fn run_cache_clean_partial(
    repo_filter: Option<&str>,
    yes: bool,
    dry_run: bool,
) -> Result<(), FetchError> {
    let cache_dir = cache::hf_cache_dir()?;

    if !cache_dir.exists() {
        println!("No HuggingFace cache found at {}", cache_dir.display());
        return Ok(());
    }

    println!("Cache: {}\n", cache_dir.display());

    let (in_use, partials): (Vec<cache::PartialFile>, Vec<cache::PartialFile>) =
        cache::find_partial_files(repo_filter)?
            .into_iter()
            .partition(cache::PartialFile::is_in_use);

    if !in_use.is_empty() {
        println!(
            "Skipping {} {} still being written by a running download:",
            in_use.len(),
            pluralize(in_use.len(), "file", "files"),
        );
        for p in &in_use {
            println!("  {}: {}  ({})", p.repo_id, p.filename, format_size(p.size));
        }
        println!();
    }

    if partials.is_empty() {
        if in_use.is_empty() {
            println!("No partial downloads found.");
        } else {
            println!("No other partial downloads found.");
        }
        return Ok(());
    }

    let total_size: u64 = partials.iter().map(|p| p.size).sum();

    if dry_run {
        println!(
            "Would remove {} {} ({}):",
            partials.len(),
            pluralize(partials.len(), "file", "files"),
            format_size(total_size)
        );
        for p in &partials {
            println!("  {}: {}  ({})", p.repo_id, p.filename, format_size(p.size));
        }
        return Ok(());
    }

    println!(
        "Found {} partial {}:",
        partials.len(),
        pluralize(partials.len(), "download", "downloads")
    );
    for p in &partials {
        println!("  {}: {}  ({})", p.repo_id, p.filename, format_size(p.size));
    }

    if !yes {
        let prompt = format!(
            "Clean {} {} ({})? [y/N]",
            partials.len(),
            pluralize(partials.len(), "file", "files"),
            format_size(total_size)
        );
        // BORROW: explicit .as_str() instead of Deref coercion
        if !confirm_prompt(prompt.as_str()) {
            println!("Aborted.");
            return Ok(());
        }
    }

    for p in &partials {
        std::fs::remove_file(&p.path).map_err(|e| FetchError::Io {
            // BORROW: explicit .clone() for owned PathBuf
            path: p.path.clone(),
            source: e,
        })?;
        // Sidecars (`.chunked.part.state`, `.chunked.part.state.tmp`) are
        // best-effort companions: they may not exist for every partial
        // (older interrupted downloads pre-date the sidecar) and they're
        // kilobyte-sized, so a removal failure here is not worth aborting
        // the whole sweep. Errors are silently ignored.
        for sidecar in p.sidecar_paths() {
            let _ = std::fs::remove_file(&sidecar);
        }
    }

    println!(
        "Removed {} {}. Freed {}.",
        partials.len(),
        pluralize(partials.len(), "file", "files"),
        format_size(total_size)
    );
    Ok(())
}

/// Removes a cache link (a symlink, or a Windows junction) without touching
/// what it points at.
///
/// A directory link is removed as a directory on Windows, whichever kind it
/// is, and as a file on Unix; neither follows it.
fn remove_cache_link(link: &Path) -> Result<(), FetchError> {
    let removed = if cfg!(windows) {
        std::fs::remove_dir(link)
    } else {
        std::fs::remove_file(link)
    };
    removed.map_err(|e| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: link.to_path_buf(),
        source: e,
    })
}

/// Removes a cached repo from the cache: its `<type>--org--name/` directory,
/// or, when that entry is a link to a directory elsewhere (a repo moved to
/// another disk), the link alone.
///
/// Low-level helper shared by `run_cache_delete` and `run_cache_gc`. Caller
/// owns any preview/prompt rendering. A link is never followed: deleting a
/// relocated repo removes the link and leaves its bytes where they are, so a
/// tampered cache cannot redirect a deletion. Only `with_target` goes on to
/// delete the directory the link resolves to, and only when that directory is
/// named like this repo's cache folder, so a link pointed at anything else
/// cannot be used to remove it.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] when the repo ID could name a path
/// outside the cache.
/// Returns [`FetchError::InvalidArgument`] when the repo is not cached.
/// Returns [`FetchError::InvalidArgument`] when `with_target` is set and the
/// link does not resolve to a directory that [`checked_link_target`] accepts.
/// Returns [`FetchError::Io`] on filesystem failure during removal.
fn delete_repo_dir(
    repo_type: cache::RepoType,
    repo_id: &str,
    with_target: bool,
) -> Result<(), FetchError> {
    let cache_dir = cache::hf_cache_dir()?;
    let repo_dir = hf_fetch_model::cache_layout::repo_dir_for(&cache_dir, repo_type, repo_id);
    let address = repo_type.address(repo_id);

    // Defence in depth: whatever the caller resolved, the directory removed is
    // a direct child of the cache, never a path that climbs out of it.
    if !cache_layout::is_safe_repo_filename(repo_id)
        || repo_dir.parent() != Some(cache_dir.as_path())
    {
        return Err(FetchError::InvalidArgument(format!(
            "{address} is not a valid repo ID (refusing to delete outside the cache)"
        )));
    }

    // Not `exists()`, which follows a link: a link whose target is gone is
    // still a cache entry, and one that can be removed.
    let meta = std::fs::symlink_metadata(&repo_dir).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            FetchError::InvalidArgument(format!("{address} is not cached"))
        } else {
            FetchError::Io {
                // BORROW: explicit .clone() for owned PathBuf
                path: repo_dir.clone(),
                source: e,
            }
        }
    })?;

    if !meta.file_type().is_symlink() {
        return std::fs::remove_dir_all(&repo_dir).map_err(|e| FetchError::Io {
            // BORROW: explicit .clone() for owned PathBuf
            path: repo_dir.clone(),
            source: e,
        });
    }

    // A link: `remove_dir_all` on Unix would follow it and delete the target.
    if with_target {
        // Checked again here, not only when the arguments were resolved: the
        // cache can change between the two.
        let target = checked_link_target(repo_type, repo_id, &repo_dir)?;
        std::fs::remove_dir_all(&target).map_err(|e| FetchError::Io {
            path: target,
            source: e,
        })?;
    }
    remove_cache_link(&repo_dir)
}

/// The real directory a relocated repo's cache link resolves to, once it has
/// passed the checks `--with-target` needs before anything behind the link is
/// deleted.
///
/// The target must be a directory named like the repo's cache folder
/// (`models--org--name`) that looks like a cache repo, holding a `blobs/` or
/// a `snapshots/` directory: a backup or a project folder that happens to be
/// named alike is not removed. `canonicalize` has resolved every link on the
/// way, so the result is the real directory, and `remove_dir_all` does not
/// follow links inside it.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] when the link does not resolve
/// (its target has gone).
/// Returns [`FetchError::InvalidArgument`] when the target is not named like
/// the repo's cache folder.
/// Returns [`FetchError::InvalidArgument`] when it holds neither a `blobs/`
/// nor a `snapshots/` directory.
fn checked_link_target(
    repo_type: cache::RepoType,
    repo_id: &str,
    repo_dir: &Path,
) -> Result<PathBuf, FetchError> {
    let address = repo_type.address(repo_id);
    let target = std::fs::canonicalize(repo_dir).map_err(|e| {
        FetchError::InvalidArgument(format!(
            "{address} links to a target that cannot be read ({e}); delete the link without --with-target"
        ))
    })?;
    let folder = hf_fetch_model::cache_layout::repo_folder_name_for(repo_type, repo_id);
    // BORROW: explicit .as_str() instead of Deref coercion
    if target.file_name().and_then(std::ffi::OsStr::to_str) != Some(folder.as_str()) {
        return Err(FetchError::InvalidArgument(format!(
            "{address} links to {} (not a directory named {folder}); refusing to delete it",
            target.display()
        )));
    }
    if !hf_fetch_model::cache_layout::blobs_dir(&target).is_dir()
        && !hf_fetch_model::cache_layout::snapshots_dir(&target).is_dir()
    {
        return Err(FetchError::InvalidArgument(format!(
            "{address} links to {} (no blobs/ or snapshots/ directory inside); refusing to delete it",
            target.display()
        )));
    }
    Ok(target)
}

/// One repo that `cache delete` has resolved from an argument and checked.
struct DeleteTarget {
    /// The kind of repo.
    repo_type: cache::RepoType,
    /// The repo ID, without the type prefix.
    repo_id: String,
    /// Its footprint, for the preview and the figure it frees.
    usage: cache::RepoUsage,
    /// Where its bytes live, when its cache entry is a link to another
    /// directory.
    relocated_to: Option<PathBuf>,
    /// Whether that link does not resolve, so `usage` reads zero whatever
    /// the target holds (new in v0.13.1).
    target_missing: bool,
    /// Whether deleting it removes the link and leaves its bytes: a relocated
    /// repo, without `--with-target`.
    link_only: bool,
}

impl DeleteTarget {
    /// How the repo is printed and addressed.
    fn address(&self) -> String {
        // BORROW: explicit .as_str() instead of Deref coercion
        self.repo_type.address(self.repo_id.as_str())
    }

    /// Bytes deleting the repo frees from the cache: its links into
    /// `huggingface_hub`'s shared blob store go, the payloads they point to
    /// stay; and a relocated repo's bytes are not in the cache, so deleting
    /// only its link frees none of them.
    const fn freed(&self) -> u64 {
        if self.link_only {
            return 0;
        }
        self.usage.total_size.saturating_sub(self.usage.shared_size)
    }
}

/// Resolves every `cache delete` argument, de-duplicates the results, and
/// checks that each repo is cached, before anything is deleted.
///
/// An index and an ID can name the same repo, so the resolved list is
/// de-duplicated. Every argument that was a numeric index prints the repo it
/// resolved to, under `--yes` too, which has no prompt to carry the
/// safeguard: the indexes are those of the last `du`, and they shift after
/// each deletion.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] when an argument does not resolve
/// (see [`resolve_repo_arg`]) or names a repo that is not cached, and
/// [`FetchError::Io`] when the cache cannot be read. Nothing has been
/// deleted by then.
fn resolve_delete_targets(
    args: &[String],
    with_target: bool,
) -> Result<Vec<DeleteTarget>, FetchError> {
    let cache_dir = cache::hf_cache_dir()?;
    let mut targets: Vec<DeleteTarget> = Vec::with_capacity(args.len());
    // The listing behind an index is computed once, however many are given.
    let mut listing: Option<Vec<cache::CachedModelSummary>> = None;

    // EXPLICIT: carries the lazily-built listing and the de-duplicated targets across arguments
    for arg in args {
        // BORROW: explicit .as_str() instead of Deref coercion
        let (repo_type, repo_id) = match arg.as_str().parse::<usize>() {
            Ok(n) => {
                if listing.is_none() {
                    listing = Some(du_listing()?);
                }
                let (repo_type, repo_id) =
                    resolve_index(n, listing.as_deref().unwrap_or_default())?;
                println!(
                    "  index {n} is {}  (as listed by the last `du`)",
                    repo_type.address(repo_id.as_str())
                );
                (repo_type, repo_id)
            }
            // BORROW: explicit .as_str() instead of Deref coercion
            Err(_) => resolve_repo_arg(arg.as_str())?,
        };
        if targets
            .iter()
            .any(|t| t.repo_type == repo_type && t.repo_id == repo_id)
        {
            continue;
        }
        let repo_dir =
            hf_fetch_model::cache_layout::repo_dir_for(&cache_dir, repo_type, repo_id.as_str());
        // `symlink_metadata`, not `exists()`: a link to a vanished target is
        // still a cache entry, and one that `cache delete` can remove.
        if std::fs::symlink_metadata(&repo_dir).is_err() {
            return Err(FetchError::InvalidArgument(format!(
                "{} is not cached",
                repo_type.address(repo_id.as_str())
            )));
        }
        // Targeted scan, not the full cache.
        let usage = cache::repo_usage_in(repo_type, repo_id.as_str())?;
        let relocated_to = cache::relocated_target(&repo_dir);
        if with_target && relocated_to.is_some() {
            // So one mislabelled target aborts the call before any is deleted,
            // and `--dry-run` refuses what the real run would.
            checked_link_target(repo_type, repo_id.as_str(), &repo_dir)?;
        }
        let link_only = relocated_to.is_some() && !with_target;
        targets.push(DeleteTarget {
            repo_type,
            repo_id,
            usage,
            relocated_to,
            target_missing: cache::relocated_target_missing(&repo_dir),
            link_only,
        });
    }
    Ok(targets)
}

/// Prints one `cache delete` target's preview: its size and file count, what
/// stays in the shared blob store, and, for a relocated repo, what happens to
/// the bytes behind its link. A repo whose link does not resolve gets no
/// size or file count, which would read `0` (since v0.13.1).
fn print_delete_preview(t: &DeleteTarget) {
    if t.target_missing {
        // Its zeros are an unreadable target, not an empty repo: no figure.
        println!(
            "  {}{}",
            t.address(),
            relocation_marker(t.relocated_to.as_deref(), true),
        );
    } else {
        println!(
            "  {}  ({}, {} {}){}",
            t.address(),
            format_size(t.usage.total_size),
            t.usage.file_count,
            pluralize(t.usage.file_count, "file", "files"),
            relocation_marker(t.relocated_to.as_deref(), false),
        );
    }
    if let Some(target) = &t.relocated_to {
        if t.target_missing {
            println!(
                "  Only the link is removed: whatever is at {} cannot be reached now, \
                 and is not touched.",
                target.display()
            );
        } else if t.link_only {
            println!(
                "  Only the link is removed: its {} stay at {}. `--with-target` deletes them too.",
                format_size(t.usage.total_size),
                target.display()
            );
        } else {
            println!(
                "  The link and the {} at {} are deleted (`--with-target`).",
                format_size(t.usage.total_size),
                target.display()
            );
        }
    }
    if t.usage.shared_size > 0 {
        println!(
            "  {} of it is in huggingface_hub's shared blob store and stays \
             there; `hf cache prune` reclaims what no repo links to.",
            format_size(t.usage.shared_size)
        );
    }
}

/// Deletes cached repos by repo ID or `du` index.
///
/// Every argument is resolved and checked first, so one bad argument aborts
/// before anything is removed. With `--dry-run` it then prints what would go
/// and what it frees, and stops; otherwise it prompts once, unless `--yes`,
/// and deletes. A deletion that fails does not stop the others; the command
/// fails at the end if any did.
///
/// A relocated repo (its cache entry is a link to a directory elsewhere) loses
/// the link only, unless `with_target`, which also deletes the bytes behind
/// it. That is the one deletion `--yes` does not confirm: it always asks, with
/// the paths in front of the user.
///
/// # Errors
///
/// Returns the errors of [`resolve_delete_targets`], or
/// [`FetchError::InvalidArgument`] when one or more deletions fail.
fn run_cache_delete(
    args: &[String],
    yes: bool,
    dry_run: bool,
    with_target: bool,
) -> Result<(), FetchError> {
    let cache_dir = cache::hf_cache_dir()?;

    if !cache_dir.exists() {
        println!("No HuggingFace cache found at {}", cache_dir.display());
        return Ok(());
    }

    let targets = resolve_delete_targets(args, with_target)?;

    for t in &targets {
        print_delete_preview(t);
    }
    let total_freed = targets
        .iter()
        .map(DeleteTarget::freed)
        .fold(0_u64, u64::saturating_add);
    let count = targets.len();
    let repo_word = pluralize(count, "repo", "repos");

    if dry_run {
        println!(
            "  Dry run: would delete {count} {repo_word}, freeing {}. Nothing was deleted.",
            format_size(total_freed)
        );
        return Ok(());
    }

    // Deleting the bytes behind a link is never confirmed by `--yes` alone.
    let deletes_behind_links = targets
        .iter()
        .any(|t| t.relocated_to.is_some() && !t.link_only);
    let confirmed = if deletes_behind_links {
        confirm_prompt("  Delete the links and the bytes at the paths above? [y/N]")
    } else if yes {
        true
    } else if count == 1 {
        confirm_prompt("  Delete? [y/N]")
    } else {
        // BORROW: explicit .as_str() instead of Deref coercion
        confirm_prompt(
            format!(
                "  Delete {count} {repo_word}, freeing {}? [y/N]",
                format_size(total_freed)
            )
            .as_str(),
        )
    };
    if !confirmed {
        println!("  Aborted.");
        return Ok(());
    }

    let mut freed: u64 = 0;
    let mut failures: usize = 0;
    // EXPLICIT: a failed deletion must not stop the rest; tallies what was freed and what failed
    for t in &targets {
        // BORROW: explicit .as_str() instead of Deref coercion
        match delete_repo_dir(t.repo_type, t.repo_id.as_str(), with_target) {
            Ok(()) if count == 1 => {
                freed = freed.saturating_add(t.freed());
                println!("  Deleted. Freed {}.", format_size(t.freed()));
            }
            Ok(()) => {
                freed = freed.saturating_add(t.freed());
                println!(
                    "  Deleted {}. Freed {}.",
                    t.address(),
                    format_size(t.freed())
                );
            }
            Err(e) => {
                failures += 1;
                eprintln!("error: failed to delete {}: {e}", t.address());
            }
        }
    }
    if count > 1 {
        let deleted = count - failures;
        println!(
            "  Deleted {deleted} {}. Freed {}.",
            pluralize(deleted, "repo", "repos"),
            format_size(freed)
        );
    }
    if failures > 0 {
        return Err(FetchError::InvalidArgument(format!(
            "{failures} {} failed to delete",
            pluralize(failures, "repo", "repos")
        )));
    }
    Ok(())
}

/// Resolves `cache dedupe`'s arguments to cached model repo IDs, in the order
/// given and de-duplicated; no argument means every cached model.
///
/// Every argument that was a numeric index prints the repo it resolved to,
/// under `--yes` too, as `cache delete` does: the indexes are those of the
/// last `du`.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] when an argument does not resolve
/// (see [`resolve_repo_arg`]).
/// Returns [`FetchError::InvalidArgument`] when an argument names a dataset or
/// a Space.
/// Returns [`FetchError::InvalidArgument`] when an argument names a repo that
/// is not cached.
/// Returns [`FetchError::Io`] when the cache directory cannot be read.
fn resolve_dedupe_targets(args: &[String]) -> Result<Vec<String>, FetchError> {
    if args.is_empty() {
        return Ok(cache::cache_summary()?
            .into_iter()
            .map(|s| s.repo_id)
            .collect());
    }
    let cache_dir = cache::hf_cache_dir()?;
    let mut targets: Vec<String> = Vec::with_capacity(args.len());
    // The listing behind an index is computed once, however many are given.
    let mut listing: Option<Vec<cache::CachedModelSummary>> = None;

    // EXPLICIT: carries the lazily-built listing and the de-duplicated targets across arguments
    for arg in args {
        // BORROW: explicit .as_str() instead of Deref coercion
        let repo_id = match arg.as_str().parse::<usize>() {
            Ok(n) => {
                if listing.is_none() {
                    listing = Some(du_listing()?);
                }
                let (repo_type, repo_id) =
                    resolve_index(n, listing.as_deref().unwrap_or_default())?;
                // BORROW: explicit .as_str() instead of Deref coercion
                let address = repo_type.address(repo_id.as_str());
                println!("  index {n} is {address}  (as listed by the last `du`)");
                if repo_type != cache::RepoType::Model {
                    return Err(FetchError::InvalidArgument(format!(
                        "{address} is a {} (this command takes models only)",
                        repo_type.label()
                    )));
                }
                repo_id
            }
            // BORROW: explicit .as_str() instead of Deref coercion
            Err(_) => resolve_du_arg(arg.as_str())?,
        };
        if targets.contains(&repo_id) {
            continue;
        }
        // BORROW: explicit .as_str() instead of Deref coercion
        let repo_dir = cache_layout::repo_dir(&cache_dir, repo_id.as_str());
        // `symlink_metadata`, not `exists()`: a relocated repo whose link
        // dangles is still reported here, rather than as uncached.
        if std::fs::symlink_metadata(&repo_dir).is_err() {
            return Err(FetchError::InvalidArgument(format!(
                "{repo_id} is not cached"
            )));
        }
        targets.push(repo_id);
    }
    Ok(targets)
}

/// Formats a run's wall time: `4.2 s` under a minute, `6 min 12 s` above.
fn format_elapsed(elapsed: Duration) -> String {
    let secs = elapsed.as_secs();
    if secs < 60 {
        format!("{:.1} s", elapsed.as_secs_f64())
    } else {
        format!("{} min {} s", secs / 60, secs % 60)
    }
}

/// The snapshot file `path` as printed under its repo: relative to the repo's
/// `snapshots/` directory, or in full where it is not under it.
fn snapshot_relative(path: &Path, repo_dir: &Path) -> String {
    let snapshots = cache_layout::snapshots_dir(repo_dir);
    // BORROW: explicit .to_string() for Display → owned String
    path.strip_prefix(&snapshots)
        .unwrap_or(path)
        .display()
        .to_string()
}

/// Reclaims the duplicated copies of the given cached models, or of every one.
///
/// Resolves the arguments, plans every repo (no file is read), and prints the
/// preview: per repo, the most it can reclaim ("up to", since the plan pairs
/// by length), and what is left alone and why. With `--dry-run` it stops
/// there. Otherwise it prompts once, unless `--yes`, then compares and links
/// repo by repo, reporting each on stderr as it starts, and prints what it
/// reclaimed, how long the comparison took, and every file it left alone with
/// its reason. A file left alone does not fail the command: the others go on,
/// and a later run picks it up.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] when an argument does not name a
/// cached model (see [`resolve_dedupe_targets`]).
/// Returns [`FetchError::Io`] when the cache directory cannot be determined
/// or read.
// EXPLICIT: sequential pipeline (resolve, plan, preview, prompt, apply, report); splitting it hides the flow
#[allow(clippy::too_many_lines)]
fn run_cache_dedupe(
    args: &[String],
    yes: bool,
    dry_run: bool,
    verify: bool,
) -> Result<(), FetchError> {
    let cache_dir = cache::hf_cache_dir()?;
    if !cache_dir.exists() {
        println!("No HuggingFace cache found at {}", cache_dir.display());
        return Ok(());
    }
    println!("Cache: {}\n", cache_dir.display());

    let targets = resolve_dedupe_targets(args)?;
    let plans: Vec<cache::DedupePlan> = targets
        .iter()
        // BORROW: explicit .as_str() instead of Deref coercion
        .map(|repo_id| cache::plan_dedupe(repo_id.as_str()))
        .collect::<Result<_, _>>()?;

    // The preview: one row per repo with something to reclaim, or a leftover
    // of an interrupted run to remove.
    let active: Vec<&cache::DedupePlan> = plans
        .iter()
        .filter(|p| !p.candidates.is_empty() || !p.leftovers.is_empty())
        .collect();
    let size_cells: Vec<String> = active
        .iter()
        .map(|p| format_size(p.reclaimable_bytes()))
        .collect();
    let sw = size_cells.iter().map(String::len).max().unwrap_or(0);
    for (plan, size) in active.iter().zip(&size_cells) {
        let n = plan.candidates.len();
        let leftovers = match plan.leftovers.len() {
            0 => String::new(),
            m => format!(
                ", and {m} temporary {} an interrupted run left, to remove",
                pluralize(m, "link", "links")
            ),
        };
        println!(
            "  up to {size:>sw$}  {}  ({n} {}{leftovers})",
            plan.repo_id,
            pluralize(n, "file", "files")
        );
    }
    // What is left alone before anything is read: repos with a download in
    // progress, and copies whose blob is a symlink into the shared store.
    let mut blocked: usize = 0;
    for plan in &plans {
        if plan.download_in_progress {
            blocked += 1;
            // BORROW: explicit .as_str() instead of Deref coercion
            let advice = if cache::repo_has_partial(plan.repo_id.as_str())? {
                format!(
                    "a download into the repo is in progress or was interrupted; finish it, \
                     or run `hf-fm cache clean-partial {}`",
                    plan.repo_id
                )
            } else {
                // BORROW: explicit .to_owned() for &str → owned String
                "another process is downloading into the repo; run this again when it is done"
                    .to_owned()
            };
            println!("  skipped {}: {advice}", plan.repo_id);
        }
        for skip in &plan.skipped {
            println!(
                "  left alone {}  {} ({}): {}",
                plan.repo_id,
                snapshot_relative(&skip.path, &plan.repo_dir),
                format_size(skip.len),
                skip.reason
            );
        }
    }

    let total = active
        .iter()
        .map(|p| p.reclaimable_bytes())
        .fold(0_u64, u64::saturating_add);
    let file_count: usize = active.iter().map(|p| p.candidates.len()).sum();
    if active.is_empty() {
        if blocked > 0 {
            println!("  Nothing else to reclaim.");
        } else {
            println!("  Nothing to reclaim: no snapshot file is a separate copy of a blob.");
        }
        return Ok(());
    }
    println!(
        "\n  Up to {} in {file_count} {} across {} {}. Each file is compared with its \
         blob before it is replaced.",
        format_size(total),
        pluralize(file_count, "file", "files"),
        active.len(),
        pluralize(active.len(), "repo", "repos"),
    );

    if dry_run {
        println!("  Dry run: nothing was compared or changed.");
        return Ok(());
    }
    // BORROW: explicit .as_str() instead of Deref coercion
    if !yes && !confirm_prompt(format!("  Reclaim up to {}? [y/N]", format_size(total)).as_str()) {
        println!("  Aborted.");
        return Ok(());
    }

    let start = Instant::now();
    let mut linked: usize = 0;
    let mut reclaimed: u64 = 0;
    let mut already_linked: usize = 0;
    let mut unverified: usize = 0;
    let mut bytes_read: u64 = 0;
    let mut leftovers_removed: usize = 0;
    let mut skipped: Vec<(&cache::DedupePlan, cache::DedupeSkip)> = Vec::new();
    // EXPLICIT: applies each plan in turn, reporting it on stderr, and tallies the reports
    for (plan, size) in active.iter().zip(&size_cells) {
        eprintln!("  deduplicating {} (up to {size})...", plan.repo_id);
        let report = cache::apply_dedupe(plan, verify);
        linked += report.linked;
        reclaimed = reclaimed.saturating_add(report.reclaimed_bytes);
        already_linked += report.already_linked;
        unverified += report.unverified;
        bytes_read = bytes_read.saturating_add(report.bytes_read);
        leftovers_removed += report.leftovers_removed;
        skipped.extend(report.skipped.into_iter().map(|skip| (*plan, skip)));
    }
    let elapsed = start.elapsed();

    if leftovers_removed > 0 {
        println!(
            "\n  Removed {leftovers_removed} temporary {} an interrupted run left (each a \
             second name of its blob, so no bytes were freed).",
            pluralize(leftovers_removed, "link", "links")
        );
    }
    // With only leftovers to remove, no file was compared and there is
    // nothing more to say.
    if file_count > 0 && linked == 0 {
        // A file with no blob of its own but the length of one stays a
        // candidate, so a later run can find nothing to link.
        println!("\n  Nothing reclaimed: no candidate held the same bytes as a blob.");
    } else if file_count > 0 {
        println!(
            "\n  Reclaimed {}: {linked} {}.",
            format_size(reclaimed),
            pluralize(
                linked,
                "file replaced by a hard link to its blob",
                "files replaced by hard links to their blobs"
            ),
        );
    }
    if bytes_read > 0 {
        let secs = elapsed.as_secs_f64();
        // CAST: u64 → f64 → u64, precision loss acceptable; a display-only throughput
        #[allow(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let rate = if secs > 0.0 {
            format!(" ({}/s)", format_size((bytes_read as f64 / secs) as u64))
        } else {
            String::new()
        };
        println!(
            "  Compared {} in {}{rate}.",
            format_size(bytes_read),
            format_elapsed(elapsed)
        );
    }
    if already_linked > 0 {
        println!(
            "  {already_linked} {} already linked.",
            pluralize(already_linked, "file was", "files were")
        );
    }
    if unverified > 0 {
        println!(
            "  {unverified} {} linked without a hash check: git-stored files, whose blob \
             is named by a git hash rather than a SHA-256.",
            pluralize(unverified, "file was", "files were")
        );
    }
    if !skipped.is_empty() {
        let skipped_bytes = skipped
            .iter()
            .map(|(_, skip)| skip.len)
            .fold(0_u64, u64::saturating_add);
        println!(
            "  Left alone: {} {} ({}):",
            skipped.len(),
            pluralize(skipped.len(), "file", "files"),
            format_size(skipped_bytes)
        );
        for (plan, skip) in &skipped {
            println!(
                "    {}  {}: {}",
                plan.repo_id,
                snapshot_relative(&skip.path, &plan.repo_dir),
                skip.reason
            );
        }
    }
    Ok(())
}

/// The flags of `cache move`, kept together so its runner takes them as one.
#[derive(Clone, Copy)]
#[allow(clippy::struct_excessive_bools)] // EXPLICIT: three independent CLI switches
struct MoveFlags {
    /// Keep the original instead of deleting it.
    keep_original: bool,
    /// Skip the confirmation prompt.
    yes: bool,
    /// Print the plan and stop.
    dry_run: bool,
}

/// Resolves `cache move`'s repo argument to a repo of any type, printing the
/// repo a numeric index resolved to, as `cache delete` does.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if a numeric index is out of
/// range, or the argument is not a valid repo ID or a cached bare name.
/// Returns [`FetchError::Io`] if the cache cannot be listed to resolve an
/// index.
fn resolve_move_arg(arg: &str) -> Result<(cache::RepoType, String), FetchError> {
    if let Ok(n) = arg.parse::<usize>() {
        let (repo_type, repo_id) = resolve_index(n, &du_listing()?)?;
        println!(
            // BORROW: explicit .as_str() instead of Deref coercion
            "  index {n} is {}  (as listed by the last `du`)",
            repo_type.address(repo_id.as_str())
        );
        return Ok((repo_type, repo_id));
    }
    resolve_repo_arg(arg)
}

/// The volume label and free space of the volume holding `path`, or of its
/// nearest existing ancestor: what `cache move` reports before and after.
fn volume_free(path: &Path) -> Option<(String, u64)> {
    let existing = path.ancestors().find(|p| p.exists())?;
    let canonical = existing.canonicalize().ok()?;
    let label = cache::volume_label(&canonical)?;
    let free = fs2::available_space(existing).ok()?;
    Some((label, free))
}

/// Prints the `cache move` preview for `plan`: where from and to, what is
/// copied, what an earlier run left, and what becomes of the original.
fn print_move_preview(plan: &cache::MovePlan, keep_original: bool) {
    // BORROW: explicit .as_str() instead of Deref coercion
    let address = plan.repo_type.address(plan.repo_id.as_str());
    let finish = plan.kind == cache::MoveKind::Finish;
    match plan.recovery {
        Some(cache::MoveRecovery::RestoreAside) => println!(
            "  An interrupted move left {} set aside: it is put back{}.",
            plan.aside.display(),
            if finish {
                ", which is the whole move"
            } else {
                " first"
            }
        ),
        Some(cache::MoveRecovery::FinishDrop) => println!(
            "  An interrupted move left the original at {}: it is {} first.",
            plan.aside.display(),
            if keep_original { "kept" } else { "deleted" }
        ),
        // A move's `aside` is the `.swap` name; the relink's link sits beside it.
        Some(cache::MoveRecovery::FinishRelink) => println!(
            "  An interrupted relink left its new link in {}: it is renamed into place{}.",
            plan.aside.parent().unwrap_or(&plan.aside).display(),
            if finish {
                ", which is the whole move"
            } else {
                " first"
            }
        ),
        // EXPLICIT: nothing left by an earlier run, nothing to say; future variants likewise
        _ => {}
    }
    if let Some(staging) = &plan.stale_staging {
        println!(
            "  The files it had copied stay at {}: a later move to that disk resumes from them; \
             delete them otherwise.",
            staging.display()
        );
    }
    if finish {
        if plan.recovery == Some(cache::MoveRecovery::RestoreAside) {
            println!("  Nothing to copy.");
        } else {
            println!(
                "  {address} is already at {}; nothing to copy.",
                plan.destination.display()
            );
        }
        return;
    }
    let heading = if matches!(plan.kind, cache::MoveKind::Back { .. }) {
        "Move back into the cache"
    } else {
        "Move"
    };
    println!(
        "  {heading} {address}  ({}, {} {})",
        format_size(plan.bytes),
        plan.files,
        pluralize(plan.files, "file", "files")
    );
    println!("    from  {}", plan.source.display());
    println!("    to    {}", plan.destination.display());
    print_link_form(plan.link_target.as_deref(), plan.link_fallback.as_deref());
    if plan.creates_parent
        && let Some(parent) = plan.destination.parent()
    {
        println!("  {} does not exist yet and is created.", parent.display());
    }
    if plan.hard_links > 0 || plan.symlinks > 0 {
        println!(
            "  Kept as they are: {} hard {}, {} {}.",
            plan.hard_links,
            pluralize(plan.hard_links, "link", "links"),
            plan.symlinks,
            pluralize(plan.symlinks, "symlink", "symlinks"),
        );
    }
    if plan.bytes_staged > 0 {
        println!(
            "  Already copied by an interrupted run: {}; {} left to copy.",
            format_size(plan.bytes_staged),
            format_size(plan.bytes_to_copy())
        );
    }
    // The destination's parent: for `--back` the destination is the cache
    // entry, which is still the link and would resolve to the other disk.
    if let Some((label, free)) = plan.destination.parent().and_then(volume_free) {
        println!("  Free space on {label} {}.", format_size(free));
    }
    if plan.same_volume {
        println!(
            "  Note: the destination is on the same volume as the bytes; the move frees nothing there."
        );
    }
    let original = match (&plan.kind, keep_original) {
        (cache::MoveKind::Relocate, false) => format!(
            "  Then {} is replaced by a link, and the original is deleted.",
            plan.entry.display()
        ),
        (cache::MoveKind::Relocate, true) => format!(
            "  Then {} is replaced by a link, and the original is kept in {}.",
            plan.entry.display(),
            plan.aside.parent().unwrap_or(&plan.aside).display()
        ),
        (cache::MoveKind::MoveAgain { from }, keep) => format!(
            "  Then the link is pointed at the new copy, and {} is {}.",
            from.display(),
            if keep { "kept" } else { "deleted" }
        ),
        (cache::MoveKind::Back { from }, keep) => format!(
            "  Then the link is replaced by the copy, and {} is {}.",
            from.display(),
            if keep { "kept" } else { "deleted" }
        ),
        // EXPLICIT: `Finish` returned above; a future kind gets no sentence
        _ => String::new(),
    };
    if !original.is_empty() {
        println!("{original}");
    }
}

/// Prints what became of the original, from a [`cache::MoveReport`].
fn print_move_original(original: Option<&cache::MoveOriginal>) {
    match original {
        Some(cache::MoveOriginal::Dropped { path }) => {
            println!("  Original deleted ({}).", path.display());
        }
        Some(cache::MoveOriginal::Kept { path }) => {
            println!("  Original kept at {}.", path.display());
        }
        Some(cache::MoveOriginal::Left { path, reason }) => eprintln!(
            "warning: the original at {} is still there: {reason}; \
             the move stands, and the next `cache move` of this repo finishes it",
            path.display()
        ),
        // EXPLICIT: nothing moved, nothing to say; future variants likewise
        _ => {}
    }
}

/// Moves a cached repo to another disk behind a link, moves it again, or,
/// when `dir` is `None` (`--back`), brings it back into the cache.
///
/// Plans first and prints the plan; `--dry-run` stops there. Otherwise it
/// prompts once, unless `--yes`, then copies with a progress bar on a terminal
/// (a line per file otherwise), and reports what it copied, what it found,
/// what became of the original, and the source volume's free space before and
/// after.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if the argument resolves to no
/// cached repo, or the move is refused: by [`cache::plan_move`] or
/// [`cache::plan_move_back`] before anything is copied, or by
/// [`cache::apply_move_with_progress`] while it runs.
/// Returns [`FetchError::Checksum`] if a copy does not read back as copied.
/// Returns [`FetchError::Io`] on a filesystem failure.
// EXPLICIT: sequential pipeline (resolve, plan, preview, confirm, copy, report); splitting it hides the flow
#[allow(clippy::too_many_lines)]
fn run_cache_move(repo_arg: &str, dir: Option<&Path>, flags: MoveFlags) -> Result<(), FetchError> {
    let (repo_type, repo_id) = resolve_move_arg(repo_arg)?;
    // BORROW: explicit .as_str() instead of Deref coercion
    let plan = match dir {
        Some(dir) => cache::plan_move(repo_type, repo_id.as_str(), dir)?,
        None => cache::plan_move_back(repo_type, repo_id.as_str())?,
    };
    print_move_preview(&plan, flags.keep_original);

    if flags.dry_run {
        println!("  Dry run: nothing was copied or changed.");
        return Ok(());
    }
    if !flags.yes && !confirm_prompt("  Move? [y/N]") {
        println!("  Aborted.");
        return Ok(());
    }

    // The volume the bytes leave, measured where they are now.
    let freed_volume = plan
        .source
        .parent()
        // BORROW: explicit .clone() for owned PathBuf
        .map_or_else(|| plan.source.clone(), Path::to_path_buf);
    let free_before = volume_free(&freed_volume);

    let bar = move_progress_bar();
    let started = Instant::now();
    let result = cache::apply_move_with_progress(
        &plan,
        flags.keep_original,
        move_progress(
            bar.as_ref(),
            "  Copied and verified; swapping the cache entry.",
        ),
    );
    if let Some(bar) = &bar {
        bar.finish_and_clear();
    }
    let report = result?;
    print_move_recovered(report.recovered);
    if plan.kind == cache::MoveKind::Finish
        && report.recovered == Some(cache::MoveRecovery::RestoreAside)
    {
        match cache::relocated_target(&plan.entry) {
            Some(target) => println!(
                "  {} links to {} again.",
                plan.entry.display(),
                target.display()
            ),
            None => println!("  Back in the cache at {}.", plan.entry.display()),
        }
    }
    if plan.kind != cache::MoveKind::Finish {
        let resumed = if report.resumed_files > 0 {
            format!(
                "; {} {} ({}) already copied by an earlier run",
                report.resumed_files,
                pluralize(report.resumed_files, "file", "files"),
                format_size(report.resumed_bytes)
            )
        } else {
            String::new()
        };
        println!(
            "  Copied {} {} ({}) in {}, each verified by SHA-256{resumed}.",
            report.copied_files,
            pluralize(report.copied_files, "file", "files"),
            format_size(report.copied_bytes),
            format_elapsed(started.elapsed())
        );
        if report.hard_links_copied > 0 {
            println!(
                "  Note: {} hard-linked {} became separate copies: the destination's volume cannot hard-link.",
                report.hard_links_copied,
                pluralize(report.hard_links_copied, "file", "files")
            );
        }
        for path in &report.name_mismatches {
            eprintln!(
                "warning: {} is named by neither its SHA-256 nor its git object ID, and was moved as it is: \
                 it was corrupt in the cache, or the repo is a Xet V2 one, which hf-fm cannot check yet \
                 (`hf-fm cache verify` checks LFS files against the Hub, not small git-stored ones)",
                path.display()
            );
        }
        if matches!(plan.kind, cache::MoveKind::Back { .. }) {
            println!("  Back in the cache at {}.", plan.entry.display());
        } else {
            println!(
                "  Moved: {} now links to {}.",
                plan.entry.display(),
                plan.destination.display()
            );
            print_link_form(
                report.link_target.as_deref(),
                report.link_fallback.as_deref(),
            );
        }
    }
    print_move_original(report.original.as_ref());
    if let (Some((label, before)), Some((_, after))) = (free_before, volume_free(&freed_volume)) {
        // The change, since a rounded figure can hide it; other programs
        // writing to the volume meanwhile change it too.
        let change = match after.checked_sub(before) {
            Some(gained) => format!("{} more", format_size(gained)),
            None => format!("{} less", format_size(before - after)),
        };
        println!(
            "  Free space on {label} {} -> {} ({change}).",
            format_size(before),
            format_size(after)
        );
    }
    Ok(())
}

/// Prints how a new link is written (new in v0.14.0), from its `target` and
/// the `fallback` reason: naming the volume, so it follows the disk under any
/// drive letter, or holding the drive letter, with the reason. Nothing when
/// no link is made, or where links hold a path (every platform but Windows).
fn print_link_form(target: Option<&Path>, fallback: Option<&str>) {
    match (target, fallback) {
        (Some(_), Some(reason)) => println!(
            "  The link holds the drive letter, as links did before v0.14.0 ({reason}); \
             if the disk changes letter, give it this one back."
        ),
        (Some(target), None) => {
            if let Some(std::path::Component::Prefix(volume)) = target.components().next()
                && cache::relocated_volume_connected(target).is_some()
            {
                println!(
                    "  The link names the volume, {}\\, so it follows the disk under any drive letter.",
                    Path::new(volume.as_os_str()).display()
                );
            }
        }
        // EXPLICIT: no link is made (a move back, or nothing to do), so nothing to say
        (None, _) => {}
    }
}

/// Prints the `cache move --relink` preview for `plan`: the old target and
/// whether it resolves, the new one, what the offline check hashes, and that
/// nothing is copied or deleted.
fn print_relink_preview(plan: &cache::MovePlan) {
    // BORROW: explicit .as_str() instead of Deref coercion
    let address = plan.repo_type.address(plan.repo_id.as_str());
    let finish = plan.kind == cache::MoveKind::Finish;
    if plan.recovery == Some(cache::MoveRecovery::FinishRelink) {
        println!(
            "  An interrupted relink left its new link at {}: it is renamed into place{}.",
            plan.aside.display(),
            if finish {
                ", which is the whole relink"
            } else {
                " first"
            }
        );
    }
    let cache::MoveKind::Relink {
        from,
        from_resolves,
    } = &plan.kind
    else {
        return;
    };
    println!(
        "  Relink {address}  ({}, {} {}, already in place)",
        format_size(plan.bytes),
        plan.files,
        pluralize(plan.files, "file", "files")
    );
    // A link already to the copy, written by its drive letter: only its form
    // changes (v0.14.0).
    let in_place = *from_resolves && from == &plan.destination;
    if in_place {
        println!(
            "    at    {}  (the link already leads there; only how it is written changes)",
            plan.destination.display()
        );
    } else {
        let state = if *from_resolves {
            "resolves, and the copy matches it file for file"
        } else {
            "does not resolve"
        };
        println!("    from  {}  ({state})", from.display());
        println!("    to    {}", plan.destination.display());
    }
    print_link_form(plan.link_target.as_deref(), plan.link_fallback.as_deref());
    let unchecked = format!(
        "{} {} no SHA-256 name can check",
        plan.unchecked_files,
        pluralize(plan.unchecked_files, "file", "files")
    );
    match (plan.files_to_hash, plan.unchecked_files) {
        // A copy with no blob named by a SHA-256 (git-stored files only, or
        // snapshot files with no blob behind them) has nothing to hash.
        (0, 0) => println!("  Nothing here can be checked offline."),
        (0, _) => println!("  Nothing here can be checked offline: {unchecked}."),
        (files, unchecked_files) => println!(
            "  Checked first, offline: {files} {} ({}) hashed against their SHA-256 names{}.",
            pluralize(files, "file", "files"),
            format_size(plan.bytes_to_hash),
            if unchecked_files > 0 {
                format!("; {unchecked}")
            } else {
                String::new()
            }
        ),
    }
    let (then, kept) = if in_place {
        ("written again to name the same copy", "")
    } else if *from_resolves {
        (
            "pointed at the copy",
            ", and the old target is left where it is",
        )
    } else {
        ("pointed at the copy", "")
    };
    println!(
        "  Then {} is {then}. Nothing is copied or deleted, so no free space is needed{kept}.",
        plan.entry.display()
    );
}

/// Points a cached repo's link at a copy already at `<dir>/<folder>`
/// (`cache move --relink`, new in v0.14.0).
///
/// Plans first and prints the plan; `--dry-run` stops there. Otherwise it
/// prompts once, unless `--yes`, then hashes what the offline check can
/// check, with a progress bar on a terminal (a line per file otherwise),
/// points the link at the copy, and reports what it checked, what it could
/// not, and the duplicated copies `cache dedupe` would reclaim.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if the argument resolves to no
/// cached repo, or the relink is refused: by [`cache::plan_relink`] before
/// anything is read, or by [`cache::apply_move_with_progress`] while it runs.
/// Returns [`FetchError::Io`] on a filesystem failure.
fn run_cache_relink(repo_arg: &str, dir: &Path, flags: MoveFlags) -> Result<(), FetchError> {
    let (repo_type, repo_id) = resolve_move_arg(repo_arg)?;
    // BORROW: explicit .as_str() instead of Deref coercion
    let address = repo_type.address(repo_id.as_str());
    // BORROW: explicit .as_str() instead of Deref coercion
    let plan = cache::plan_relink(repo_type, repo_id.as_str(), dir)?;
    print_relink_preview(&plan);

    if flags.dry_run {
        println!("  Dry run: nothing was hashed or changed.");
        return Ok(());
    }
    if !flags.yes && !confirm_prompt("  Relink? [y/N]") {
        println!("  Aborted.");
        return Ok(());
    }

    let bar = move_progress_bar();
    let started = Instant::now();
    let result = cache::apply_move_with_progress(
        &plan,
        false,
        move_progress(
            bar.as_ref(),
            if plan.files_to_hash == 0 {
                "  Swapping the link."
            } else {
                "  Checked; swapping the link."
            },
        ),
    );
    if let Some(bar) = &bar {
        bar.finish_and_clear();
    }
    let report = result?;
    print_move_recovered(report.recovered);

    if plan.kind != cache::MoveKind::Finish {
        // With nothing hashed, the "Not checked" line below says it all.
        if report.hashed_files > 0 {
            println!(
                "  Checked {} {} ({}) in {} against their SHA-256 names.",
                report.hashed_files,
                pluralize(report.hashed_files, "file", "files"),
                format_size(report.hashed_bytes),
                format_elapsed(started.elapsed())
            );
        }
        if report.unchecked_files > 0 {
            println!(
                "  Not checked: {} {} no SHA-256 name covers, such as git-stored files; \
                 `hf-fm cache verify {address}` checks the repo against the Hub.",
                report.unchecked_files,
                pluralize(report.unchecked_files, "file", "files")
            );
        }
        print_relink_duplicates(&report, &address);
    }
    // BORROW: explicit .clone() for owned PathBuf
    let target = cache::relocated_target(&plan.entry).unwrap_or_else(|| plan.destination.clone());
    println!(
        "  Relinked: {} now links to {}.",
        plan.entry.display(),
        target.display()
    );
    print_link_form(
        report.link_target.as_deref(),
        report.link_fallback.as_deref(),
    );
    if let Some(cache::MoveOriginal::Kept { path }) = &report.original {
        println!(
            "  The old target is left at {} (a relink deletes nothing).",
            path.display()
        );
    }
    Ok(())
}

/// Prints the note on the copy's duplicated copies, when it holds any: the
/// snapshot files that are separate copies of their blob, which an outside
/// copy leaves (it flattens hard links, and a tool that follows links turns
/// a snapshot link into a file).
fn print_relink_duplicates(report: &cache::MoveReport, address: &str) {
    let n = report.duplicated_copies;
    if n == 0 {
        return;
    }
    let flattened = if report.flattened_links > 0 {
        format!(
            " ({} of them {} in the old target)",
            report.flattened_links,
            pluralize(report.flattened_links, "was a link", "were links")
        )
    } else {
        String::new()
    };
    println!(
        "  Note: {n} snapshot {} a separate copy of {} blob{flattened}; \
         `hf-fm cache dedupe {address}` reclaims the space.",
        pluralize(n, "file holds", "files hold"),
        pluralize(n, "its", "their")
    );
}

/// The progress bar `cache move` draws on a terminal, or `None` when stderr
/// is not one, where [`move_progress`] prints a line per step instead.
fn move_progress_bar() -> Option<indicatif::ProgressBar> {
    use indicatif::{ProgressBar, ProgressStyle};

    std::io::stderr().is_terminal().then(|| {
        let bar = ProgressBar::new(0);
        let style = ProgressStyle::with_template(
            "  {bar:30} {bytes}/{total_bytes}  {bytes_per_sec}  {msg}",
        )
        .unwrap_or_else(|_| ProgressStyle::default_bar());
        bar.set_style(style);
        bar
    })
}

/// The progress display of `cache move` and `cache move --relink`: on `bar`,
/// or a line per step without one. `swapping` is printed when the cache entry
/// is swapped.
fn move_progress<'b>(
    bar: Option<&'b indicatif::ProgressBar>,
    swapping: &'b str,
) -> impl FnMut(cache::MoveEvent<'_>) + 'b {
    move |event: cache::MoveEvent<'_>| match event {
        cache::MoveEvent::Started { files, bytes } => {
            if let Some(bar) = bar {
                bar.set_length(bytes.saturating_mul(2));
            } else {
                println!(
                    "  Copying {} in {} {} (each read back to verify)",
                    format_size(bytes),
                    files,
                    pluralize(files, "file", "files")
                );
            }
        }
        cache::MoveEvent::File {
            index,
            total,
            path,
            len,
        } => {
            let line = format!(
                "[{index}/{total}] {} ({})",
                path.display(),
                format_size(len)
            );
            match bar {
                Some(bar) => bar.set_message(line),
                None => println!("  {line}"),
            }
        }
        cache::MoveEvent::Progress { done, .. } => {
            if let Some(bar) = bar {
                bar.set_position(done);
            }
        }
        cache::MoveEvent::Swapping => {
            if let Some(bar) = bar {
                bar.finish_and_clear();
            }
            println!("{swapping}");
        }
        cache::MoveEvent::Dropping { path } => {
            println!("  Deleting the original at {} ...", path.display());
        }
        cache::MoveEvent::Checking { files, bytes } => {
            if let Some(bar) = bar {
                bar.set_length(bytes);
            } else if files > 0 {
                // EXPLICIT: with nothing to hash, the preview has already said
                // so, and "Hashing 0 B in 0 files" would read like a failure.
                println!(
                    "  Hashing {} in {} {} against their SHA-256 names",
                    format_size(bytes),
                    files,
                    pluralize(files, "file", "files")
                );
            }
        }
        // EXPLICIT: future MoveEvent variants are not displayed
        _ => {}
    }
}

/// Prints what `cache move` (or `--relink`) found an interrupted earlier run
/// had left, and dealt with first.
fn print_move_recovered(recovered: Option<cache::MoveRecovery>) {
    let Some(recovered) = recovered else {
        return;
    };
    let what = match recovered {
        cache::MoveRecovery::RestoreAside => {
            "put back the cache entry an interrupted move set aside"
        }
        cache::MoveRecovery::FinishDrop => "finished an interrupted move's last step",
        cache::MoveRecovery::FinishRelink => {
            "renamed into place the new link an interrupted relink left"
        }
        // EXPLICIT: a future recovery is still reported, without detail
        _ => "dealt with what an interrupted move left",
    };
    println!("  Recovered: {what}.");
}

/// What the cache's `.hf-fm-move/` directory holds, for `du`: its bytes, and
/// the repos an interrupted move left set aside there.
struct MoveLeftovers {
    /// Bytes in the directory, which no listing counts.
    bytes: u64,
    /// Repos set aside and not put back.
    stranded: Vec<cache::StrandedMove>,
}

impl MoveLeftovers {
    /// The stranded repos for `du --json`, or `None` when there are none.
    fn stranded_json(&self) -> Option<Vec<StrandedMoveJson>> {
        (!self.stranded.is_empty()).then(|| {
            self.stranded
                .iter()
                .map(|s| StrandedMoveJson {
                    // BORROW: explicit .clone() for owned String field
                    repo_id: s.repo_id.clone(),
                    repo_type: s.repo_type.label(),
                    // BORROW: explicit .to_string() for Path → String
                    aside: s.aside.display().to_string(),
                    new_link: s.new_link,
                })
                .collect()
        })
    }
}

/// Reads what the cache's `.hf-fm-move/` directory holds.
///
/// # Errors
///
/// Returns [`FetchError::Io`] if the cache directory cannot be determined or
/// its `.hf-fm-move/` directory cannot be read.
fn move_leftovers() -> Result<MoveLeftovers, FetchError> {
    Ok(MoveLeftovers {
        bytes: cache::move_leftover_bytes()?,
        stranded: cache::stranded_moves()?,
    })
}

/// Prints `du`'s lines for the cache's `.hf-fm-move/` directory, when it
/// holds anything: a warning for each repo an interrupted move left out of
/// the cache (never to be deleted), then the bytes there, which no listing
/// counts.
fn print_move_leftover(leftover: &MoveLeftovers, cache_dir: &Path) {
    for s in &leftover.stranded {
        // BORROW: explicit .as_str() instead of Deref coercion
        let address = s.repo_type.address(s.repo_id.as_str());
        if s.new_link {
            eprintln!(
                "warning: {address} is out of the cache: an interrupted relink left its new link \
                 at {}, which holds none of its bytes; rerun the relink, or any `hf-fm cache move` \
                 of the repo, to rename the link into place",
                s.aside.display()
            );
        } else {
            eprintln!(
                "warning: {address} is out of the cache: an interrupted move left it at {}, \
                 which may be its only copy; `hf-fm cache move {address} --back` puts it back \
                 (or rerun the move to resume it)",
                s.aside.display()
            );
        }
    }
    if leftover.bytes == 0 {
        return;
    }
    let advice = if leftover.stranded.is_empty() {
        "delete them when you no longer need them"
    } else {
        "put the repos named above back before deleting anything there"
    };
    println!(
        "  Not counted above: {} in {} (originals kept by `cache move --keep-original`, \
         or left by an interrupted move); {advice}.",
        format_size(leftover.bytes),
        cache_dir.join(cache::MOVE_DIR_NAME).display()
    );
}

/// The error for a command that reads a repo's files when `repo_dir`, its
/// cache entry, cannot be read: a link that does not resolve says so and
/// names its target (since v0.13.1); anything else is not cached.
fn unreadable_repo_error(repo_id: &str, repo_dir: &Path) -> FetchError {
    match cache::relocated_target(repo_dir) {
        Some(target) if cache::relocated_target_missing(repo_dir) => {
            FetchError::InvalidArgument(format!(
                "{repo_id} is a link that does not resolve (it points to {}; {})",
                target.display(),
                dangling_reason(&target)
            ))
        }
        _ => FetchError::InvalidArgument(format!("{repo_id} is not cached")),
    }
}

/// Prints the snapshot directory path for a cached model.
///
/// Resolves the named ref (default: `main`) to a commit hash and constructs
/// the snapshot path. Output is a bare path with no decoration, intended for
/// shell substitution: `cd $(hf-fm cache path org/model)`.
fn run_cache_path(repo_id: &str, revision: Option<&str>) -> Result<(), FetchError> {
    let revision = revision.unwrap_or("main");
    let cache_dir = cache::hf_cache_dir()?;
    let repo_dir = hf_fetch_model::cache_layout::repo_dir(&cache_dir, repo_id);

    if !repo_dir.exists() {
        return Err(unreadable_repo_error(repo_id, &repo_dir));
    }

    let commit_hash = cache::read_ref(&repo_dir, revision).ok_or_else(|| {
        FetchError::InvalidArgument(format!(
            "{repo_id} is cached but has no ref for \"{revision}\""
        ))
    })?;

    // BORROW: explicit .as_str() instead of Deref coercion
    let snapshot_dir = hf_fetch_model::cache_layout::snapshot_dir(&repo_dir, commit_hash.as_str());

    if !snapshot_dir.exists() {
        return Err(FetchError::InvalidArgument(format!(
            "snapshot directory for {repo_id} at revision \"{revision}\" does not exist"
        )));
    }

    // Print bare path (no labels) for shell substitution.
    println!("{}", snapshot_dir.display());
    Ok(())
}

/// Renders one streamed result line for [`run_cache_verify`].
///
/// Returns the formatted line(s) for a [`cache::VerifyStatus`], padded to
/// the global filename column width `fw` so the size column lines up.
/// Mismatches expand to three lines (status + expected + actual digests).
fn format_verify_line(
    filename: &str,
    size: u64,
    status: &cache::VerifyStatus,
    fw: usize,
) -> String {
    match status {
        cache::VerifyStatus::Ok => format!(
            "  \u{2713} {filename:<fw$} {:>10}  SHA256 OK",
            format_size(size)
        ),
        cache::VerifyStatus::Mismatch { expected, actual } => format!(
            "  \u{2717} {filename:<fw$} {:>10}  SHA256 MISMATCH\n      expected {expected}\n      actual   {actual}",
            format_size(size)
        ),
        cache::VerifyStatus::Skipped => format!(
            "  \u{2014} {filename:<fw$} {:>10}  no LFS hash",
            format_size(size)
        ),
        cache::VerifyStatus::NoSha256 => format!(
            "  ? {filename:<fw$} {:>10}  NOT CHECKED (no SHA-256 from the Hub)",
            format_size(size)
        ),
        // "not cached", not "MISSING", which read as "lost" (the 2026-12-05
        // dogfooding note): the file is on the Hub and was never downloaded.
        cache::VerifyStatus::Missing => {
            format!("  ! {filename:<fw$} {:>10}  not cached", format_size(size))
        }
        // EXPLICIT: future VerifyStatus variants display as UNKNOWN
        _ => format!("  ? {filename:<fw$} {:>10}  UNKNOWN", format_size(size)),
    }
}

/// How many files `cache verify` found in each [`cache::VerifyStatus`].
#[derive(Debug, Default)]
struct VerifyTotals {
    /// Files listed.
    files: usize,
    /// Files whose `SHA256` matches.
    ok: usize,
    /// Files whose `SHA256` does not match.
    mismatch: usize,
    /// Files of at most 10 MiB with no LFS hash, git-stored ones mostly.
    skipped: usize,
    /// Files listed but not cached.
    missing: usize,
    /// Large files the Hub lists without a `SHA256`.
    unchecked: usize,
    /// Bytes in the `unchecked` files.
    unchecked_bytes: u64,
}

impl VerifyTotals {
    /// Counts `results`.
    fn of(results: &[cache::FileVerification]) -> Self {
        let mut totals = Self {
            files: results.len(),
            ..Self::default()
        };
        // EXPLICIT: tallies each status into its own counter
        for r in results {
            match &r.status {
                cache::VerifyStatus::Ok => totals.ok += 1,
                cache::VerifyStatus::Mismatch { .. } => totals.mismatch += 1,
                cache::VerifyStatus::Skipped => totals.skipped += 1,
                cache::VerifyStatus::Missing => totals.missing += 1,
                cache::VerifyStatus::NoSha256 => {
                    totals.unchecked += 1;
                    totals.unchecked_bytes = totals.unchecked_bytes.saturating_add(r.size);
                }
                // EXPLICIT: future VerifyStatus variants do not contribute to
                // any counted bucket; the per-file `?` line already reflected them.
                _ => {}
            }
        }
        totals
    }

    /// The summary line. Files that could not be checked are named only when
    /// there are some, so an ordinary repo's line is what it always was.
    fn summary(&self) -> String {
        let unchecked = if self.unchecked > 0 {
            format!(
                ", {} not checked ({})",
                self.unchecked,
                format_size(self.unchecked_bytes)
            )
        } else {
            String::new()
        };
        format!(
            "{} {}: {} SHA256 OK, {} mismatch, {} skipped, {} not cached{unchecked}",
            self.files,
            pluralize(self.files, "file", "files"),
            self.ok,
            self.mismatch,
            self.skipped,
            self.missing
        )
    }

    /// The warning for the files that could not be checked, or `None`.
    fn warning(&self) -> Option<String> {
        (self.unchecked > 0).then(|| {
            format!(
                "warning: {} {} ({}) could not be checked: the Hub gives no SHA-256 for {}, as in a \
                 Xet V2 repo, which hf-fm cannot check yet",
                self.unchecked,
                pluralize(self.unchecked, "file", "files"),
                format_size(self.unchecked_bytes),
                pluralize(self.unchecked, "it", "them")
            )
        })
    }
}

/// Re-verifies SHA256 digests of cached files against `HuggingFace` LFS metadata.
///
/// Drives [`cache::verify_cache_with_progress`] with an `indicatif` spinner
/// per file so the user sees liveness even when a single SHA256 takes 30+
/// seconds on a multi-GiB safetensors. Result lines are streamed (printed
/// above the spinner via `bar.println`) as each file completes — the user
/// gets progressive output rather than a wall of text at the end.
///
/// Mismatches print expected/actual digests inline; the function returns
/// [`FetchError::InvalidArgument`] so the process exits non-zero.
// EXPLICIT: linear pipeline of token resolution, runtime construction,
// header rendering, streamed verification with spinner, and footer counts.
// Splitting would obscure the streamed-output flow.
#[allow(clippy::too_many_lines)]
fn run_cache_verify(
    repo_id: &str,
    revision: Option<&str>,
    token: Option<&str>,
) -> Result<(), FetchError> {
    use indicatif::{ProgressBar, ProgressStyle};
    use std::cell::Cell;

    let cache_dir = cache::hf_cache_dir()?;
    let repo_dir = hf_fetch_model::cache_layout::repo_dir(&cache_dir, repo_id);

    if !repo_dir.exists() {
        return Err(unreadable_repo_error(repo_id, &repo_dir));
    }

    // Only an explicit --token is passed on; without one the library resolves
    // `HF_TOKEN` or the token file itself (see `auth`).
    // BORROW: explicit String::from for Option<&str> → Option<String>
    let resolved_token = token.map(String::from);

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    // Header — printed BEFORE the spinner so the user sees what's being verified.
    let rev_display = revision.unwrap_or("main");
    let commit_hash = cache::read_ref(&repo_dir, rev_display);
    match commit_hash.as_deref() {
        Some(hash) => println!("{repo_id} ({rev_display} @ {hash})"),
        None => println!("{repo_id} ({rev_display}, ref not resolved)"),
    }
    println!("Cache: {}\n", cache_dir.display());

    // One spinner for the whole run. `set_message` updates per file;
    // `println` emits result lines above the spinner without disturbing
    // its position. `tick_chars("|/-\\ ")` gives the classic ASCII
    // rotating-bar animation the user asked for.
    let bar = ProgressBar::new_spinner();
    let style = ProgressStyle::with_template("  {spinner} {msg}")
        .unwrap_or_else(|_| ProgressStyle::default_spinner())
        .tick_chars("|/-\\ ");
    bar.set_style(style);
    bar.enable_steady_tick(Duration::from_millis(100));

    // Filename column width is computed from `Started` and reused for every
    // streamed line so they stay aligned. `Cell` keeps the closure `Fn`.
    let fw_cell: Cell<usize> = Cell::new(4);

    let bar_ref = &bar;
    let on_event = |event: cache::VerifyEvent<'_>| match event {
        cache::VerifyEvent::Started {
            total: _,
            max_filename_len,
        } => {
            // Minimum 4 ("File".len()), grow to fit the longest name.
            fw_cell.set(max_filename_len.max(4));
        }
        cache::VerifyEvent::FileStart {
            index,
            total,
            filename,
            size,
            has_lfs,
        } => {
            // "Verifying" for LFS files (real SHA256 work); "Reading" for
            // git-stored files (instant skip — the spinner barely shows).
            let label = if has_lfs { "Verifying" } else { "Reading" };
            bar_ref.set_message(format!(
                "[{index}/{total}] {label} {filename} ({})",
                format_size(size)
            ));
        }
        cache::VerifyEvent::FileComplete {
            index: _,
            total: _,
            filename,
            size,
            status,
        } => {
            // `bar.suspend` clears the spinner, runs the closure, then
            // redraws — works in TTY (no visual interference with the
            // spinner) and in non-TTY (the closure just prints normally
            // because the bar's draw target is hidden anyway). This is
            // robust where `bar.println` would silently drop the line in
            // non-TTY contexts (CI, redirected stderr).
            let line = format_verify_line(filename, size, status, fw_cell.get());
            bar_ref.suspend(|| println!("{line}"));
        }
        // EXPLICIT: future VerifyEvent variants are silently ignored —
        // the spinner keeps ticking, the streamed table keeps printing.
        _ => {}
    };

    // BORROW: explicit .as_deref() for Option<String> → Option<&str>
    let results = rt.block_on(cache::verify_cache_with_progress(
        repo_id,
        resolved_token.as_deref(),
        revision,
        on_event,
    ))?;

    bar.finish_and_clear();

    if results.is_empty() {
        println!("  (no files found in remote repository)");
        return Ok(());
    }

    // Derived from the final results, so the closure carries no mutable state.
    let totals = VerifyTotals::of(&results);
    println!("\n{}", totals.summary());
    if let Some(warning) = totals.warning() {
        eprintln!("{warning}");
    }

    let mismatch_count = totals.mismatch;
    if mismatch_count > 0 {
        return Err(FetchError::InvalidArgument(format!(
            "{mismatch_count} {} failed SHA256 verification",
            pluralize(mismatch_count, "file", "files")
        )));
    }

    Ok(())
}

// ============================================================================
// cache gc: age- and budget-based eviction
// ============================================================================

/// A cached repo whose newest partial-download temp file
/// (`CachedModelSummary::partial_modified`) was written within this window
/// is treated as actively downloading and skipped from gc, to avoid racing
/// with a download in progress (hf-fm's, `hf-hub`'s or `huggingface_hub`'s).
/// Stale partials (older than the window) remain eligible — `cache
/// clean-partial` is the right tool for those.
const FRESH_PARTIAL_WINDOW_SECS: u64 = 60 * 60;

/// Snapshot of a single cached repo for gc planning and preview rendering.
#[derive(Debug, Clone)]
struct EvictionEntry {
    /// Repository identifier (e.g., `"google/gemma-2-2b-it"`).
    repo_id: String,
    /// Bytes deleting the repo frees: its size on disk less what it links in
    /// `huggingface_hub`'s shared blob store (see `own_bytes`).
    size: u64,
    /// Most recent file mtime in the snapshot dir, if available.
    last_modified: Option<std::time::SystemTime>,
}

impl From<&cache::CachedModelSummary> for EvictionEntry {
    fn from(s: &cache::CachedModelSummary) -> Self {
        Self {
            // BORROW: explicit .clone() for owned String
            repo_id: s.repo_id.clone(),
            size: own_bytes(s),
            last_modified: s.last_modified,
        }
    }
}

/// The bytes deleting a cached repo frees: its total less what it links in
/// `huggingface_hub`'s shared blob store, which stays on disk.
fn own_bytes(s: &cache::CachedModelSummary) -> u64 {
    s.total_size.saturating_sub(s.shared_size)
}

/// User-supplied gc criteria, normalised from CLI flags.
struct GcCriteria {
    /// Maximum allowed age in seconds; repos older than this are eligible.
    /// `None` disables age eviction.
    older_than_secs: Option<u64>,
    /// Hard cap on total cache size in bytes after gc. `None` disables
    /// budget eviction.
    max_size: Option<u64>,
    /// Repository identifiers that must never be evicted (deduped).
    except: HashSet<String>,
}

/// Outcome of [`compute_gc_plan`] — what would be deleted, kept, skipped,
/// and the cache-size delta.
struct GcPlan {
    /// Repos selected for deletion, sorted by mtime ascending (oldest
    /// first), `repo_id` ascending as a deterministic tiebreaker.
    evict: Vec<EvictionEntry>,
    /// Repos protected by `--except` (only populated when `--except` was passed).
    protected: Vec<EvictionEntry>,
    /// Eligible repos kept by gc (only populated when `list_kept == true`).
    kept: Vec<EvictionEntry>,
    /// Repos skipped because of an active partial download (see
    /// [`FRESH_PARTIAL_WINDOW_SECS`]).
    skipped_partials: Vec<EvictionEntry>,
    /// Repos skipped because their cache entry is a link to another
    /// directory: their bytes are not in the cache's volume, so evicting one
    /// would free nothing there.
    skipped_relocated: Vec<EvictionEntry>,
    /// Total cache size before gc, in bytes.
    size_before: u64,
    /// Total cache size after gc, in bytes (computed).
    size_after: u64,
    /// `true` when `--max-size` was requested but the budget can't be met
    /// because protected repos, or the shared blob store, exceed it.
    budget_shortfall: bool,
    /// Bytes in `huggingface_hub`'s shared blob store, counted once in
    /// `size_before` / `size_after`; gc never removes them.
    shared_store: u64,
}

/// What the `cache gc` preview says about the cache beyond the models it
/// selects among.
struct GcCacheNotes {
    /// Bytes across every cached repo that are duplicated copies: the figure
    /// `du`'s footer prints.
    duplicated_bytes: u64,
    /// Repos holding duplicated copies.
    duplicated_repos: usize,
    /// Whether some model repo holds duplicated copies, which `cache dedupe`
    /// reclaims (it takes models only).
    duplicates_in_models: bool,
    /// Bytes on disk across the whole cache, `du`'s total.
    cache_bytes: u64,
    /// Dataset and Space repos, which `gc` never evicts.
    other_repos: usize,
    /// Bytes those repos occupy.
    other_bytes: u64,
}

/// Returns the set of repo IDs from `summaries` that are older than
/// `threshold_secs` relative to `now`.
///
/// Repos with `last_modified == None` are not selected (we don't age-evict
/// repos whose age we can't determine). Repos with a future-dated mtime
/// (clock skew, NFS) are also not selected — `now.duration_since(mtime)`
/// returns `Err` and we treat them as age 0.
#[must_use]
fn select_age_evictions(
    summaries: &[cache::CachedModelSummary],
    threshold_secs: u64,
    now: std::time::SystemTime,
) -> HashSet<&str> {
    // BORROW: explicit .as_str() to expose owned `repo_id: String` as the borrowed key.
    summaries
        .iter()
        .filter_map(|s| {
            let mtime = s.last_modified?;
            let elapsed = now.duration_since(mtime).ok()?;
            (elapsed.as_secs() >= threshold_secs).then_some(s.repo_id.as_str())
        })
        .collect()
}

/// Builds a [`GcPlan`] from cache state and user criteria.
///
/// Algorithm:
/// 1. Partition `summaries` into `protected` (in `criteria.except`),
///    `skipped_partials` (active in-flight downloads), `skipped_relocated`
///    (repos moved behind a link), and `eligible`.
/// 2. Apply age eviction over `eligible` → preliminary evict set.
/// 3. If `criteria.max_size` is set and the post-step-2 cache is still
///    over budget, sort the remaining eligible by `(last_modified,
///    repo_id)` ascending and greedily add until under budget.
/// 4. `budget_shortfall` is set when step 3 ran but the final size still
///    exceeds the budget (protected repos pinned more than `max_size`).
///
/// `last_modified == None` sorts before any `Some(_)` (so unknown-age
/// repos are evicted first by the budget step), and `repo_id` ascending
/// is a deterministic tiebreaker so the preview is stable across runs.
#[must_use]
fn compute_gc_plan(
    summaries: &[cache::CachedModelSummary],
    criteria: &GcCriteria,
    now: std::time::SystemTime,
    list_kept: bool,
    shared_store: u64,
) -> GcPlan {
    // The shared blob store counts once, and evicting a repo frees only its
    // own bytes (`own_bytes`): gc removes a repo's links into the store, never
    // the payloads, which other repos may share.
    let size_before = cache_bytes_on_disk(
        summaries.iter().map(|s| (s.total_size, s.shared_size)),
        shared_store,
    );

    // BORROW: this function uses .as_str() throughout for HashSet lookups
    // and tuple sort keys — all owned `repo_id: String` → `&str` borrows
    // valid for the duration of the call.

    // Step 1: partition.
    let mut protected: Vec<EvictionEntry> = Vec::new();
    let mut skipped_partials: Vec<EvictionEntry> = Vec::new();
    let mut skipped_relocated: Vec<EvictionEntry> = Vec::new();
    let mut eligible: Vec<&cache::CachedModelSummary> = Vec::new();
    for s in summaries {
        if criteria.except.contains(s.repo_id.as_str()) {
            protected.push(EvictionEntry::from(s));
            continue;
        }
        if s.relocated_to.is_some() {
            skipped_relocated.push(EvictionEntry::from(s));
            continue;
        }
        // Judged by the partial's own mtime: `last_modified` is the age of
        // the snapshot files, which says nothing about a download in progress
        // in a repo whose existing files are old.
        let is_fresh_partial = s.has_partial
            && s.partial_modified.is_some_and(|m| {
                now.duration_since(m)
                    .is_ok_and(|d| d.as_secs() < FRESH_PARTIAL_WINDOW_SECS)
            });
        if is_fresh_partial {
            skipped_partials.push(EvictionEntry::from(s));
        } else {
            eligible.push(s);
        }
    }

    // Step 2: age eviction. Compute the global age set across all summaries,
    // then partition `eligible` against it — protected and skipped_partials
    // repos are not in `eligible`, so they're already excluded.
    let age_set: HashSet<&str> = match criteria.older_than_secs {
        Some(threshold) => select_age_evictions(summaries, threshold, now),
        None => HashSet::new(),
    };
    let (mut to_evict, mut still_eligible): (
        Vec<&cache::CachedModelSummary>,
        Vec<&cache::CachedModelSummary>,
    ) = eligible
        .into_iter()
        .partition(|s| age_set.contains(s.repo_id.as_str()));

    // Step 3: budget eviction.
    let mut budget_shortfall = false;
    if let Some(max_size) = criteria.max_size {
        let already_evicting: u64 = to_evict
            .iter()
            .map(|s| own_bytes(s))
            .fold(0_u64, u64::saturating_add);
        let mut remaining_after = size_before.saturating_sub(already_evicting);
        if remaining_after > max_size {
            // Sort by (mtime, repo_id) ascending. `Option<SystemTime>`
            // orders `None` before any `Some(_)`, so unknown-age repos
            // are picked first — they're the riskiest to keep.
            still_eligible.sort_by(|a, b| {
                (a.last_modified, a.repo_id.as_str()).cmp(&(b.last_modified, b.repo_id.as_str()))
            });
            let mut split_idx = 0_usize;
            for s in &still_eligible {
                if remaining_after <= max_size {
                    break;
                }
                to_evict.push(s);
                remaining_after = remaining_after.saturating_sub(own_bytes(s));
                split_idx = split_idx.saturating_add(1);
            }
            budget_shortfall = remaining_after > max_size;
            still_eligible.drain(0..split_idx);
        }
    }

    // Final: sort the eviction list deterministically, materialise entries.
    to_evict.sort_by(|a, b| {
        (a.last_modified, a.repo_id.as_str()).cmp(&(b.last_modified, b.repo_id.as_str()))
    });
    let evict: Vec<EvictionEntry> = to_evict.iter().map(|s| EvictionEntry::from(*s)).collect();
    let evicted_size: u64 = evict
        .iter()
        .map(|e| e.size)
        .fold(0_u64, u64::saturating_add);
    let size_after = size_before.saturating_sub(evicted_size);

    let kept = if list_kept {
        still_eligible
            .iter()
            .map(|s| EvictionEntry::from(*s))
            .collect()
    } else {
        Vec::new()
    };

    GcPlan {
        evict,
        protected,
        kept,
        skipped_partials,
        skipped_relocated,
        size_before,
        size_after,
        budget_shortfall,
        shared_store,
    }
}

/// Renders an [`EvictionEntry`] table (repo / size / age) to stdout.
///
/// Used by the gc preview for the `Will remove` and (with `--list-kept`)
/// `Keep` sections so they share the same alignment.
fn render_eviction_table(entries: &[EvictionEntry]) {
    let name_width = entries.iter().map(|e| e.repo_id.len()).max().unwrap_or(0);
    let size_width = entries
        .iter()
        .map(|e| format_size(e.size).len())
        .max()
        .unwrap_or(0);
    for entry in entries {
        let age_str = entry
            .last_modified
            .map_or_else(|| "\u{2014}".to_owned(), format_age);
        println!(
            "  {:<nw$}  {:>sw$}  {age_str}",
            entry.repo_id,
            format_size(entry.size),
            nw = name_width,
            sw = size_width,
        );
    }
}

/// Renders the human-readable gc preview to stdout, in this order:
/// `Will remove`, `Skipped (active partial downloads)`, `Protected by --except`,
/// optional `Keep`, then a summary line `Cache: X → Y (free Z)`.
fn render_gc_plan_preview(plan: &GcPlan, notes: &GcCacheNotes) {
    if !plan.evict.is_empty() {
        println!("Will remove:");
        render_eviction_table(&plan.evict);
        println!();
    }

    if !plan.skipped_partials.is_empty() {
        println!("Skipped (active partial downloads):");
        for entry in &plan.skipped_partials {
            println!("  {}", entry.repo_id);
        }
        println!();
    }

    if !plan.skipped_relocated.is_empty() {
        println!("Skipped (relocated behind a link; evicting them frees nothing here):");
        for entry in &plan.skipped_relocated {
            // A link that does not resolve reads as 0 B, which is not its
            // size: say so instead (since v0.13.1). `cache gc` covers models.
            let missing = cache::repo_relocated_target_missing(
                cache::RepoType::Model,
                // BORROW: explicit .as_str() instead of Deref coercion
                entry.repo_id.as_str(),
            )
            .unwrap_or(false);
            if missing {
                println!("  {}  TARGET MISSING", entry.repo_id);
            } else {
                println!("  {}  {}", entry.repo_id, format_size(entry.size));
            }
        }
        println!();
    }

    if !plan.protected.is_empty() {
        println!("Protected by --except:");
        for entry in &plan.protected {
            println!("  {}", entry.repo_id);
        }
        println!();
    }

    if !plan.kept.is_empty() {
        println!("Keep:");
        render_eviction_table(&plan.kept);
        println!();
    }

    let freed = plan.size_before.saturating_sub(plan.size_after);
    println!(
        "Cache: {} \u{2192} {} (free {})",
        format_size(plan.size_before),
        format_size(plan.size_after),
        format_size(freed)
    );

    if plan.shared_store > 0 {
        println!(
            "Note: huggingface_hub's shared blob store holds {}, counted once \
             above. gc removes repos' links to it, never the files; \
             `hf cache prune` reclaims what no repo links to.",
            format_size(plan.shared_store)
        );
    }

    if print_duplicate_figure(
        notes.duplicated_bytes,
        notes.duplicated_repos,
        notes.cache_bytes,
    ) {
        let reclaim = if notes.duplicates_in_models {
            " `hf-fm cache dedupe` reclaims them and keeps every model."
        } else {
            ""
        };
        println!(
            "  gc selects whole repos by age and budget and does not deduplicate: \
             removing models to recover space that deduplication would recover \
             without losing any is what this figure warns against. `hf-fm du` \
             names the copies per repo.{reclaim}"
        );
    }
    if notes.other_repos > 0 {
        println!(
            "Note: {} dataset or Space {} ({}) not counted above; gc evicts models only.",
            notes.other_repos,
            pluralize(notes.other_repos, "repo", "repos"),
            format_size(notes.other_bytes)
        );
    }

    if plan.budget_shortfall {
        if plan.shared_store > 0 {
            eprintln!(
                "warning: --max-size budget cannot be reached; protected repos \
                 and the shared blob store exceed the cap"
            );
        } else {
            eprintln!(
                "warning: --max-size budget cannot be reached; protected repos exceed the cap"
            );
        }
    }
}

/// Garbage-collects cached models per the supplied criteria.
///
/// Wires the CLI flags through `compute_gc_plan`, renders a preview, and
/// (unless `dry_run` is set) prompts for confirmation before deleting via
/// [`delete_repo_dir`]. Deletion failures are collected per-repo so a
/// single permission error doesn't abort the whole run; the function
/// exits with an error if any deletion failed.
///
/// `older_than_days` is converted to seconds (1 day = `86_400` s);
/// `max_size` is already in bytes (parsed by [`parse_size_arg`]).
///
/// # Errors
///
/// Returns [`FetchError::Io`] when reading the cache directory fails, or
/// [`FetchError::InvalidArgument`] when one or more repo deletions fail.
fn run_cache_gc(
    older_than_days: Option<u64>,
    max_size: Option<u64>,
    except: Vec<String>,
    dry_run: bool,
    yes: bool,
    list_kept: bool,
) -> Result<(), FetchError> {
    let cache_dir = cache::hf_cache_dir()?;
    if !cache_dir.exists() {
        println!("No HuggingFace cache found at {}", cache_dir.display());
        return Ok(());
    }

    println!("Cache: {}\n", cache_dir.display());

    // Every repo is scanned once: the models are what gc selects among, and
    // the rest is only reported on, so `du` and `gc` visibly agree on the
    // duplicated figure and disagree about the total for a stated reason.
    let (summaries, others): (Vec<_>, Vec<_>) = cache::cache_summary_all()?
        .into_iter()
        .partition(|s| s.repo_type == cache::RepoType::Model);
    if summaries.is_empty() {
        println!("No models in cache.");
        return Ok(());
    }
    let store = cache::shared_store_size()?;
    let notes = GcCacheNotes {
        duplicated_bytes: summaries
            .iter()
            .chain(&others)
            .map(|s| s.duplicated_bytes)
            .fold(0_u64, u64::saturating_add),
        duplicated_repos: summaries
            .iter()
            .chain(&others)
            .filter(|s| s.duplicated_bytes > 0)
            .count(),
        duplicates_in_models: summaries.iter().any(|s| s.duplicated_bytes > 0),
        cache_bytes: cache_bytes_on_disk(
            summaries
                .iter()
                .chain(&others)
                .map(|s| (s.total_size, s.shared_size)),
            store,
        ),
        other_repos: others.len(),
        other_bytes: others
            .iter()
            .map(|s| s.total_size)
            .fold(0_u64, u64::saturating_add),
    };

    // BORROW: explicit .as_str() to expose owned `repo_id: String` and the
    // `--except` `String` argument as borrowed keys for the lookup set.
    let known_ids: HashSet<&str> = summaries.iter().map(|s| s.repo_id.as_str()).collect();
    // Validate --except against known repos; warn (don't error) on misses.
    for repo in &except {
        if !known_ids.contains(repo.as_str()) {
            eprintln!("warning: --except {repo:?} is not a cached repo; ignoring");
        }
    }

    let criteria = GcCriteria {
        older_than_secs: older_than_days.map(|d| d.saturating_mul(86_400)),
        max_size,
        except: except.into_iter().collect(),
    };

    let plan = compute_gc_plan(
        &summaries,
        &criteria,
        std::time::SystemTime::now(),
        list_kept,
        store,
    );

    if !plan.skipped_partials.is_empty() {
        let n = plan.skipped_partials.len();
        eprintln!(
            "note: {n} {} skipped (active partial {}); run `hf-fm cache clean-partial` first",
            pluralize(n, "repo", "repos"),
            pluralize(n, "download", "downloads")
        );
    }

    if !plan.skipped_relocated.is_empty() {
        let n = plan.skipped_relocated.len();
        eprintln!(
            "note: {n} relocated {} skipped (the bytes are behind a link, not in this cache); \
             `hf-fm cache delete` removes only its link",
            pluralize(n, "repo", "repos")
        );
    }

    if plan.evict.is_empty() {
        println!("No repos matched eviction criteria.");
        return Ok(());
    }

    render_gc_plan_preview(&plan, &notes);

    if dry_run {
        return Ok(());
    }

    if !yes && !confirm_prompt("\nProceed? [y/N]") {
        println!("Aborted.");
        return Ok(());
    }

    let mut failures: Vec<(String, FetchError)> = Vec::new();
    let mut freed: u64 = 0;
    for entry in &plan.evict {
        // BORROW: explicit .as_str() for owned String → &str argument.
        match delete_repo_dir(cache::RepoType::Model, entry.repo_id.as_str(), false) {
            Ok(()) => freed = freed.saturating_add(entry.size),
            Err(e) => {
                eprintln!("error: failed to delete {}: {e}", entry.repo_id);
                // BORROW: explicit .clone() for owned String
                failures.push((entry.repo_id.clone(), e));
            }
        }
    }

    let success_count = plan.evict.len().saturating_sub(failures.len());
    println!(
        "Removed {success_count} {}. Freed {}.",
        pluralize(success_count, "repo", "repos"),
        format_size(freed)
    );

    if !failures.is_empty() {
        let n = failures.len();
        return Err(FetchError::InvalidArgument(format!(
            "{n} {} failed to delete during gc",
            pluralize(n, "repo", "repos")
        )));
    }

    Ok(())
}

/// Prompts the user for confirmation via stdin.
///
/// Returns `true` if the user enters `y` or `Y`, `false` otherwise.
fn confirm_prompt(message: &str) -> bool {
    eprint!("{message} ");
    let mut input = String::new();
    std::io::stdin().read_line(&mut input).is_ok() && input.trim().eq_ignore_ascii_case("y")
}

/// The folder of a repo file, or `""` for a file at the root.
fn folder_of(filename: &str) -> &str {
    filename.rsplit_once('/').map_or("", |(folder, _)| folder)
}

/// The folders of a repo that share a tensor name with another folder.
///
/// The components of a pipeline are separate models, so two of them may use
/// the same names: both text encoders of `SDXL` have a
/// `text_model.final_layer_norm.weight`. Keyed by name alone, one of the two
/// would silently replace the other.
fn folders_sharing_names(files: &[(String, inspect::SafetensorsHeaderInfo)]) -> BTreeSet<String> {
    let mut first_folder: HashMap<&str, &str> = HashMap::new();
    let mut shared = BTreeSet::new();
    // EXPLICIT: each name is compared with the first folder seen so far
    for (filename, info) in files {
        let folder = folder_of(filename);
        for t in &info.tensors {
            // BORROW: explicit .as_str() instead of Deref coercion
            let first = *first_folder.entry(t.name.as_str()).or_insert(folder);
            if first != folder {
                // BORROW: explicit .to_owned() for &str → owned String
                shared.insert(first.to_owned());
                shared.insert(folder.to_owned());
            }
        }
    }
    shared
}

/// The files of a repo that share a tensor name with another file of the
/// same folder.
fn files_sharing_names(files: &[(String, inspect::SafetensorsHeaderInfo)]) -> BTreeSet<String> {
    let mut first_file: HashMap<(&str, &str), &str> = HashMap::new();
    let mut shared = BTreeSet::new();
    // EXPLICIT: each name is compared with the first file seen so far
    for (filename, info) in files {
        for t in &info.tensors {
            let first = *first_file
                // BORROW: explicit .as_str() instead of Deref coercion
                .entry((folder_of(filename), t.name.as_str()))
                .or_insert(filename.as_str());
            if first != filename.as_str() {
                // BORROW: explicit .to_owned()/.clone() for the owned set
                shared.insert(first.to_owned());
                shared.insert(filename.clone());
            }
        }
    }
    shared
}

/// A tensor name with `place` (a folder or a file) in front, as in
/// `text_encoder/text_model.final_layer_norm.weight`; the root adds nothing.
fn placed_name(place: &str, name: &str) -> String {
    if place.is_empty() {
        // BORROW: explicit .to_owned() for &str → owned String
        name.to_owned()
    } else {
        format!("{place}/{name}")
    }
}

/// Keys the tensors of one side of a `diff` by name, with the folder in
/// front for the folders in `qualified`.
///
/// Two files of one folder may still share a name. File names do not match
/// from one repo to another, so the last file wins and a note says so.
fn tensors_by_name(
    repo_id: &str,
    files: Vec<(String, inspect::SafetensorsHeaderInfo)>,
    qualified: &BTreeSet<String>,
) -> HashMap<String, inspect::TensorInfo> {
    let mut tensors = HashMap::new();
    let mut replaced = 0usize;
    // EXPLICIT: counts the insertions that replace an earlier tensor
    for (filename, info) in files {
        let folder = folder_of(&filename);
        let place = if qualified.contains(folder) {
            folder
        } else {
            ""
        };
        for t in info.tensors {
            // BORROW: explicit .as_str() instead of Deref coercion
            let key = placed_name(place, t.name.as_str());
            if tensors.insert(key, t).is_some() {
                replaced += 1;
            }
        }
    }
    if replaced > 0 {
        eprintln!(
            "Note: {repo_id} has {replaced} {} named like one in an earlier file of the same \
             folder; only the last copy is compared",
            pluralize(replaced, "tensor", "tensors")
        );
    }
    tensors
}

/// One side of a `diff`, as [`collect_repo_tensors`] read it.
struct RepoHeaders {
    /// The header of each file read, by filename.
    files: Vec<(String, inspect::SafetensorsHeaderInfo)>,
    /// The `.safetensors` files left out.
    left_out: Vec<inspect::LeftOutFile>,
}

/// Reads the tensor headers of one side of a `diff`, file by file.
///
/// Only the `.safetensors` files a loader would read are read (from the cache
/// or the Hub), and the others are named on stderr.
fn collect_repo_tensors(
    repo_id: &str,
    revision: Option<&str>,
    variant: Option<&str>,
    token: Option<&str>,
    cached: bool,
) -> Result<RepoHeaders, FetchError> {
    let config = repo_read_config(revision, token, variant)?;
    if cached {
        let detailed =
            inspect::inspect_repo_safetensors_cached_detailed_with_config(repo_id, &config)?;
        print_selection_notes(Some(repo_id), &detailed);
        Ok(RepoHeaders {
            files: detailed.shards,
            left_out: detailed.left_out,
        })
    } else {
        let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
            path: PathBuf::from("<runtime>"),
            source: e,
        })?;
        let remote_results = rt.block_on(
            inspect::inspect_repo_safetensors_detailed_with_config(repo_id, &config),
        )?;
        print_selection_notes(Some(repo_id), &remote_results);
        Ok(RepoHeaders {
            files: remote_results
                .shards
                .into_iter()
                .map(|(name, info, _source)| (name, info))
                .collect(),
            left_out: remote_results.left_out,
        })
    }
}

/// Compares tensor layouts between two model repositories.
// EXPLICIT: orchestrates two-side metadata fetch, tensor classification (only-A,
// only-B, dtype/shape diffs, matching), and output (table or JSON).
// Sequential pipeline; splitting hides the comparison flow.
#[allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::too_many_lines
)]
fn run_diff(
    repo_a: &str,
    repo_b: &str,
    revision_a: Option<&str>,
    revision_b: Option<&str>,
    variant_a: Option<&str>,
    variant_b: Option<&str>,
    token: Option<&str>,
    cached: bool,
    filter: Option<&str>,
    summary: bool,
    dtypes: bool,
    collapse: bool,
    limit: Option<usize>,
    json: bool,
) -> Result<(), FetchError> {
    let side_a = collect_repo_tensors(repo_a, revision_a, variant_a, token, cached)
        .map_err(|e| enrich_gated_content_error(e, repo_a, token))?;
    let side_b = collect_repo_tensors(repo_b, revision_b, variant_b, token, cached)
        .map_err(|e| enrich_gated_content_error(e, repo_b, token))?;

    // A folder qualified on one side is qualified on both, or the same
    // tensor would have two names.
    let mut qualified = folders_sharing_names(&side_a.files);
    qualified.extend(folders_sharing_names(&side_b.files));
    let tensors_a = tensors_by_name(repo_a, side_a.files, &qualified);
    let tensors_b = tensors_by_name(repo_b, side_b.files, &qualified);

    // Text mode only: report every empty repo up front with a friendly hint
    // — checking both sides, not just A, so fixing repo A doesn't just
    // reveal the same message for repo B on the next run. `--json` skips
    // this: an empty repo still flows through the normal classification
    // below into a valid (if unremarkable) DiffResult, rather than the
    // plain-text hint breaking a script's `--json | jq` pipeline.
    if !json {
        let empty: Vec<&str> = [(repo_a, &tensors_a), (repo_b, &tensors_b)]
            .into_iter()
            .filter_map(|(repo, tensors)| tensors.is_empty().then_some(repo))
            .collect();
        if !empty.is_empty() {
            for repo in empty {
                println!("No .safetensors files found in {repo}.");
                println!("Hint: use `hf-fm list-files {repo}` to see available file types");
            }
            return Ok(());
        }
    }

    // Collect all tensor names from both repos (BTreeSet deduplicates and sorts).
    let mut all_names: Vec<&str> = tensors_a
        .keys()
        .chain(tensors_b.keys())
        // BORROW: explicit .as_str() instead of Deref coercion
        .map(String::as_str)
        .collect::<BTreeSet<&str>>()
        .into_iter()
        .collect();

    // Apply filter.
    if let Some(pattern) = filter {
        all_names.retain(|name| matches_filter(name, pattern));
    }

    // Classify into four buckets.
    let mut only_a: Vec<&str> = Vec::new();
    let mut only_b: Vec<&str> = Vec::new();
    let mut differ: Vec<&str> = Vec::new();
    let mut matching: Vec<&str> = Vec::new();

    for name in &all_names {
        match (tensors_a.get(*name), tensors_b.get(*name)) {
            (Some(_), None) => only_a.push(name),
            (None, Some(_)) => only_b.push(name),
            (Some(a), Some(b)) => {
                if a.dtype == b.dtype && a.shape == b.shape {
                    matching.push(name);
                } else {
                    differ.push(name);
                }
            }
            (None, None) => {} // EXPLICIT: impossible — name comes from one of the two maps
        }
    }

    // Compute totals for the summary.
    let total_a = if filter.is_some() {
        only_a.len() + differ.len() + matching.len()
    } else {
        tensors_a.len()
    };
    let total_b = if filter.is_some() {
        only_b.len() + differ.len() + matching.len()
    } else {
        tensors_b.len()
    };

    // JSON output mode.
    if json {
        return print_diff_json(
            repo_a,
            repo_b,
            &tensors_a,
            &tensors_b,
            &only_a,
            &only_b,
            &differ,
            &matching,
            filter,
            dtypes,
            collapse,
            limit,
            DiffLeftOut {
                a: side_a.left_out,
                b: side_b.left_out,
            },
        );
    }

    // --dtypes mode replaces the per-tensor body + standard summary with a
    // side-by-side per-dtype histogram (header, table, own footer).
    if dtypes {
        print_diff_dtypes(repo_a, repo_b, &tensors_a, &tensors_b, filter);
        return Ok(());
    }

    // --collapse mode replaces the per-tensor body + standard summary with
    // three pattern-grouped tables (header, tables, own footer).
    if collapse {
        print_diff_collapse(
            repo_a, repo_b, &tensors_a, &tensors_b, &only_a, &only_b, &differ, filter, limit,
        );
        return Ok(());
    }

    // Print header.
    print_diff_repo_header(repo_a, repo_b);

    if !summary {
        // Compute name width across only-A and only-B sections for consistent columns.
        let nw = only_a
            .iter()
            .chain(only_b.iter())
            .map(|n| n.len())
            .max()
            .unwrap_or(0);

        // Per-section cap from `--limit` (applied after `--filter`); the full
        // vecs are left intact so the summary line keeps true counts.
        let cap = limit.unwrap_or(usize::MAX);

        println!();

        // Print only-in-A.
        if !only_a.is_empty() {
            let label = if only_a.len() == 1 {
                "tensor"
            } else {
                "tensors"
            };
            println!("  Only in A ({} {label}):", only_a.len());
            for name in only_a.iter().take(cap) {
                if let Some(t) = tensors_a.get(*name) {
                    let shape_str = format!("{:?}", t.shape);
                    println!("    {name:<nw$} {:<8} {shape_str}", t.dtype);
                }
            }
            print_truncation_note(cap, only_a.len());
            println!();
        }

        // Print only-in-B.
        if !only_b.is_empty() {
            let label = if only_b.len() == 1 {
                "tensor"
            } else {
                "tensors"
            };
            println!("  Only in B ({} {label}):", only_b.len());
            for name in only_b.iter().take(cap) {
                if let Some(t) = tensors_b.get(*name) {
                    let shape_str = format!("{:?}", t.shape);
                    println!("    {name:<nw$} {:<8} {shape_str}", t.dtype);
                }
            }
            print_truncation_note(cap, only_b.len());
            println!();
        }

        // Print dtype/shape differences.
        if !differ.is_empty() {
            let label = if differ.len() == 1 {
                "tensor"
            } else {
                "tensors"
            };
            println!("  Dtype/shape differences ({} {label}):", differ.len());
            for name in differ.iter().take(cap) {
                if let Some((a, b)) = tensors_a.get(*name).zip(tensors_b.get(*name)) {
                    let shape_a = format!("{:?}", a.shape);
                    let shape_b = format!("{:?}", b.shape);
                    println!("    {name}");
                    println!("      A: {:<8} {shape_a}", a.dtype);
                    println!("      B: {:<8} {shape_b}", b.dtype);
                }
            }
            print_truncation_note(cap, differ.len());
            println!();
        }

        // Print matching count.
        let match_label = if matching.len() == 1 {
            "tensor"
        } else {
            "tensors"
        };
        println!("  Matching: {} {match_label} identical", matching.len());
    }

    // Summary line.
    println!("  {}", "\u{2500}".repeat(70));
    print!(
        "  A: {} {} | B: {} {} | only-A: {} | only-B: {} | differ: {} | match: {}",
        total_a,
        pluralize(total_a, "tensor", "tensors"),
        total_b,
        pluralize(total_b, "tensor", "tensors"),
        only_a.len(),
        only_b.len(),
        differ.len(),
        matching.len(),
    );
    if let Some(pattern) = filter {
        println!(" (filter: {pattern:?})");
    } else {
        println!();
    }

    Ok(())
}

/// Serializable diff entry for `--json` output.
#[derive(serde::Serialize)]
struct DiffTensorEntry {
    /// Tensor name.
    name: String,
    /// Tensor info from model A, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    a: Option<DiffTensorSide>,
    /// Tensor info from model B, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    b: Option<DiffTensorSide>,
}

/// One side of a diff entry (dtype + shape + byte count).
#[derive(serde::Serialize)]
struct DiffTensorSide {
    /// Element dtype string.
    dtype: String,
    /// Tensor shape.
    shape: Vec<usize>,
    /// On-disk byte count from the safetensors header; powers downstream `jq` recipes.
    byte_count: u64,
}

/// One per-dtype row in a `--dtypes` histogram (owned, ready for serialization).
///
/// Owned mirror of [`DtypeGroup`] that doesn't borrow its dtype — required
/// because [`DiffResult`] is constructed as an owned value before being
/// serialized, and threading a lifetime through it for one borrowed field
/// would propagate complexity for no gain.
#[derive(serde::Serialize)]
struct DiffDtypeGroup {
    /// Element dtype string.
    dtype: String,
    /// Number of tensors of this dtype on this side.
    tensors: usize,
    /// Sum of element counts (`num_elements()`) across tensors of this dtype.
    params: u64,
    /// Sum of on-disk byte counts across tensors of this dtype.
    bytes: u64,
}

/// Per-side dtype histograms emitted under `--dtypes --json`.
#[derive(serde::Serialize)]
struct DtypeHistograms {
    /// Histogram for repo A, sorted by `bytes` descending.
    a: Vec<DiffDtypeGroup>,
    /// Histogram for repo B, sorted by `bytes` descending.
    b: Vec<DiffDtypeGroup>,
}

/// Pattern-grouped rows per section, emitted under `--collapse --json`.
///
/// Independently grouped, matching the shipped `jq` recipe's scope — no
/// cross-referencing between sides.
#[derive(serde::Serialize)]
struct DiffCollapsed {
    /// Only-in-A rows, sorted by `bytes` descending.
    only_a: Vec<DiffCollapseGroup>,
    /// Only-in-B rows, sorted by `bytes` descending.
    only_b: Vec<DiffCollapseGroup>,
    /// Dtype/shape-differences rows, sorted by `bytes` descending.
    differ: Vec<DiffCollapseGroup>,
}

/// Per-section truncation metadata for `diff --json`, emitted only when
/// `--limit` capped at least one section.
///
/// All three sections are always present for a stable schema; an untruncated
/// section reports `shown == total`. Reuses [`TruncationInfo`] per section so
/// the `{shown, total}` shape matches `inspect --json`.
#[derive(serde::Serialize)]
struct DiffTruncation {
    /// Truncation of the only-in-A section.
    only_a: TruncationInfo,
    /// Truncation of the only-in-B section.
    only_b: TruncationInfo,
    /// Truncation of the dtype/shape-differences section.
    differ: TruncationInfo,
}

/// The `.safetensors` files left out of each side, with sizes and reasons.
#[derive(serde::Serialize)]
struct DiffLeftOut {
    /// Files of model A left out.
    a: Vec<inspect::LeftOutFile>,
    /// Files of model B left out.
    b: Vec<inspect::LeftOutFile>,
}

/// Serializable diff result for `--json` output.
#[derive(serde::Serialize)]
struct DiffResult {
    /// Model A repository identifier.
    repo_a: String,
    /// Model B repository identifier.
    repo_b: String,
    /// Tensors only in model A.
    only_a: Vec<DiffTensorEntry>,
    /// Tensors only in model B.
    only_b: Vec<DiffTensorEntry>,
    /// Tensors with different dtypes or shapes.
    differ: Vec<DiffTensorEntry>,
    /// Number of tensors that match exactly.
    matching_count: usize,
    /// Files left out of each side's read.
    left_out: DiffLeftOut,
    /// Filter pattern applied, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    filter: Option<String>,
    /// Per-side dtype histograms when `--dtypes` is set; absent otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    dtype_histograms: Option<DtypeHistograms>,
    /// Pattern-grouped rows when `--collapse` is set; absent otherwise. Purely
    /// additive — the flat `only_a` / `only_b` / `differ` arrays above stay
    /// populated exactly as without `--collapse`, so existing `jq` recipes
    /// against them are unaffected.
    #[serde(skip_serializing_if = "Option::is_none")]
    collapsed: Option<DiffCollapsed>,
    /// Per-section truncation when `--limit` capped output; absent when complete.
    #[serde(skip_serializing_if = "Option::is_none")]
    truncated: Option<DiffTruncation>,
}

/// Prints diff results as JSON.
#[allow(clippy::too_many_arguments)]
fn print_diff_json(
    repo_a: &str,
    repo_b: &str,
    tensors_a: &HashMap<String, inspect::TensorInfo>,
    tensors_b: &HashMap<String, inspect::TensorInfo>,
    only_a: &[&str],
    only_b: &[&str],
    differ: &[&str],
    matching: &[&str],
    filter: Option<&str>,
    dtypes: bool,
    collapse: bool,
    limit: Option<usize>,
    left_out: DiffLeftOut,
) -> Result<(), FetchError> {
    let make_entry = |name: &str,
                      a: Option<&inspect::TensorInfo>,
                      b: Option<&inspect::TensorInfo>|
     -> DiffTensorEntry {
        DiffTensorEntry {
            name: name.to_owned(),
            a: a.map(|t| DiffTensorSide {
                // BORROW: explicit .clone() for owned String
                dtype: t.dtype.clone(),
                shape: t.shape.clone(),
                byte_count: t.byte_len(),
            }),
            b: b.map(|t| DiffTensorSide {
                // BORROW: explicit .clone() for owned String
                dtype: t.dtype.clone(),
                shape: t.shape.clone(),
                byte_count: t.byte_len(),
            }),
        }
    };

    // EXPLICIT: --dtypes populates dtype_histograms; otherwise the field is omitted via skip_serializing_if.
    let dtype_histograms = if dtypes {
        let (rows_a, rows_b) = aggregate_diff_dtypes(tensors_a, tensors_b, filter);
        Some(DtypeHistograms {
            a: rows_a,
            b: rows_b,
        })
    } else {
        None
    };

    // EXPLICIT: --collapse populates `collapsed`; otherwise the field is
    // omitted via skip_serializing_if. Like dtype_histograms, always complete
    // — `--limit` bounds only the flat entries below, not the aggregation.
    let collapsed = if collapse {
        Some(DiffCollapsed {
            only_a: aggregate_diff_collapse(only_a, tensors_a, None),
            only_b: aggregate_diff_collapse(only_b, tensors_b, None),
            differ: aggregate_diff_collapse(differ, tensors_a, Some(tensors_b)),
        })
    } else {
        None
    };

    // Per-section cap (after `--filter`); the full slices stay intact so
    // `truncated` can report each section's true total.
    let cap = limit.unwrap_or(usize::MAX);
    let truncated = limit
        .is_some_and(|n| only_a.len() > n || only_b.len() > n || differ.len() > n)
        .then(|| DiffTruncation {
            only_a: TruncationInfo {
                shown: only_a.len().min(cap),
                total: only_a.len(),
            },
            only_b: TruncationInfo {
                shown: only_b.len().min(cap),
                total: only_b.len(),
            },
            differ: TruncationInfo {
                shown: differ.len().min(cap),
                total: differ.len(),
            },
        });

    let result = DiffResult {
        repo_a: repo_a.to_owned(),
        repo_b: repo_b.to_owned(),
        only_a: only_a
            .iter()
            .take(cap)
            .map(|n| make_entry(n, tensors_a.get(*n), None))
            .collect(),
        only_b: only_b
            .iter()
            .take(cap)
            .map(|n| make_entry(n, None, tensors_b.get(*n)))
            .collect(),
        differ: differ
            .iter()
            .take(cap)
            .map(|n| make_entry(n, tensors_a.get(*n), tensors_b.get(*n)))
            .collect(),
        matching_count: matching.len(),
        left_out,
        filter: filter.map(str::to_owned),
        dtype_histograms,
        collapsed,
        truncated,
    };

    emit_json(&result)
}

/// Design target for the `--dtypes` histogram width on a default terminal.
///
/// Informational only — the renderer uses dynamic widths and the table is
/// allowed to grow wider when dtype names or large byte values demand it.
/// Guarded by `diff_dtypes_canonical_case_fits_design_width` so a future
/// column-format change that blows past the budget on the canonical scaled-
/// sibling case is caught at test time. Natural breakpoint for a future
/// `--compact` mode or terminal-width-aware rendering.
#[allow(dead_code)] // EXPLICIT: only the test target references this today; the const is also a documentation anchor for a future `--compact` mode.
const DIFF_DTYPES_DESIGN_WIDTH: usize = 75;

/// Column widths for the `diff --dtypes` histogram, computed from the data.
///
/// Returned by [`diff_dtypes_column_widths`]; consumed by [`print_diff_dtypes`]
/// for `println!` width specs, and by the budget test to compare
/// [`Self::total_width`] against [`DIFF_DTYPES_DESIGN_WIDTH`].
struct DiffDtypesColumnWidths {
    /// Width of the dtype-name column.
    dtype: usize,
    /// Width of the A-tensors count column.
    a_tensors: usize,
    /// Width of the A-size column (formatted byte string).
    a_size: usize,
    /// Width of the B-tensors count column.
    b_tensors: usize,
    /// Width of the B-size column (formatted byte string).
    b_size: usize,
    /// Width of the signed Δ-size column.
    delta: usize,
}

impl DiffDtypesColumnWidths {
    /// Total characters consumed by one full row: indent + columns + gaps.
    ///
    /// Layout has six 2-char gaps (one leading indent, five between the six
    /// columns) plus the six column widths themselves.
    fn total_width(&self) -> usize {
        2 + self.dtype
            + 2
            + self.a_tensors
            + 2
            + self.a_size
            + 2
            + self.b_tensors
            + 2
            + self.b_size
            + 2
            + self.delta
    }
}

/// Formats a signed byte delta with a leading `+` / `-` sign.
///
/// Zero renders as `format_size(0)` without a sign. Used for the `Δ Size`
/// column in the `diff --dtypes` histogram footer.
fn format_size_delta(delta: i64) -> String {
    match delta.cmp(&0) {
        std::cmp::Ordering::Less => format!("-{}", format_size(delta.unsigned_abs())),
        std::cmp::Ordering::Greater => format!("+{}", format_size(delta.unsigned_abs())),
        std::cmp::Ordering::Equal => format_size(0),
    }
}

/// Formats a signed tensor-count delta with a leading sign.
///
/// Zero renders as `"0"` without a sign. Used in the histogram footer.
fn format_count_delta(delta: i64) -> String {
    if delta == 0 {
        "0".to_owned()
    } else {
        format!("{delta:+}")
    }
}

/// Computes a column's display width: the header's width, widened to fit
/// every already-formatted cell in that column. Shared by `diff --collapse`'s
/// and `diff-config`'s text tables so each doesn't reimplement the same
/// "start at header width, `.max()` over every cell" loop. `diff --dtypes`'s
/// own `diff_dtypes_column_widths` predates this helper and is deliberately
/// left as-is — it's shipped, has its own regression test tied to its exact
/// struct shape, and its width scan runs in a different (`BTreeSet`) order
/// than its print loop's bytes-sorted order, making a safe migration more
/// involved than the payoff justifies.
fn column_width<'a>(header: &str, cells: impl IntoIterator<Item = &'a str>) -> usize {
    cells.into_iter().fold(header.chars().count(), |w, cell| {
        w.max(cell.chars().count())
    })
}

/// Prints the "… showing N of M (limit N)" truncation note when `total`
/// exceeds `cap`; a no-op otherwise (in particular when `cap` is
/// `usize::MAX`, i.e. no `--limit` was passed). Shared by every diff-family
/// renderer that caps per-section rows under `--limit`.
fn print_truncation_note(cap: usize, total: usize) {
    if total > cap {
        println!("    \u{2026} showing {cap} of {total} (limit {cap})");
    }
}

/// Prints the `"A: {repo_a}"` / `"B: {repo_b}"` header shared by every
/// `diff` / `diff-config` text renderer. Callers add their own blank line
/// or further header content after, since that varies by renderer.
fn print_diff_repo_header(repo_a: &str, repo_b: &str) {
    println!("  A: {repo_a}");
    println!("  B: {repo_b}");
}

/// Aggregates per-dtype histograms for both repos, optionally filtered by name.
///
/// Returns `(rows_a, rows_b)` where each `Vec<DiffDtypeGroup>` is sorted by
/// byte count descending. When `filter` is `Some(p)`, only tensors whose name
/// contains `p` contribute to either side's histogram. Pure helper — no I/O.
fn aggregate_diff_dtypes(
    tensors_a: &HashMap<String, inspect::TensorInfo>,
    tensors_b: &HashMap<String, inspect::TensorInfo>,
    filter: Option<&str>,
) -> (Vec<DiffDtypeGroup>, Vec<DiffDtypeGroup>) {
    let collect = |map: &HashMap<String, inspect::TensorInfo>| -> Vec<DiffDtypeGroup> {
        let filtered = map
            .iter()
            // `is_none_or` keeps the tensor when filter is None, or when its
            // name matches the filter pattern. Stable since Rust 1.82.
            .filter(|(name, _)| filter.is_none_or(|p| matches_filter(name, p)))
            .map(|(_, t)| t);
        let mut rows: Vec<DiffDtypeGroup> = compute_dtype_groups(filtered)
            .into_iter()
            .map(|(dtype, tensors, params, bytes)| DiffDtypeGroup {
                dtype: dtype.to_owned(),
                tensors,
                params,
                bytes,
            })
            .collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.bytes));
        rows
    };
    (collect(tensors_a), collect(tensors_b))
}

/// Computes dynamic column widths for the `diff --dtypes` histogram.
///
/// Each column floors at its header width (e.g. `"A Tensors".chars().count()`)
/// and grows to fit the widest data cell. Em-dash placeholders for missing
/// dtypes count as 1 char (single codepoint).
fn diff_dtypes_column_widths(
    rows_a: &[DiffDtypeGroup],
    rows_b: &[DiffDtypeGroup],
) -> DiffDtypesColumnWidths {
    let mut dtype_w = "Dtype".chars().count();
    let mut a_tensors_w = "A Tensors".chars().count();
    let mut a_size_w = "A Size".chars().count();
    let mut b_tensors_w = "B Tensors".chars().count();
    let mut b_size_w = "B Size".chars().count();
    let mut delta_w = "\u{0394} Size".chars().count(); // "Δ Size"

    // Union of dtype names present in either side.
    let mut all_dtypes: BTreeSet<&str> = BTreeSet::new();
    for r in rows_a {
        all_dtypes.insert(r.dtype.as_str());
    }
    for r in rows_b {
        all_dtypes.insert(r.dtype.as_str());
    }

    for dtype in &all_dtypes {
        dtype_w = dtype_w.max(dtype.chars().count());
        let a = rows_a.iter().find(|r| r.dtype == *dtype);
        let b = rows_b.iter().find(|r| r.dtype == *dtype);
        let a_tensors_str = a.map_or_else(|| "\u{2014}".to_owned(), |r| r.tensors.to_string());
        let b_tensors_str = b.map_or_else(|| "\u{2014}".to_owned(), |r| r.tensors.to_string());
        let a_size_str = a.map_or_else(|| "\u{2014}".to_owned(), |r| format_size(r.bytes));
        let b_size_str = b.map_or_else(|| "\u{2014}".to_owned(), |r| format_size(r.bytes));
        a_tensors_w = a_tensors_w.max(a_tensors_str.chars().count());
        b_tensors_w = b_tensors_w.max(b_tensors_str.chars().count());
        a_size_w = a_size_w.max(a_size_str.chars().count());
        b_size_w = b_size_w.max(b_size_str.chars().count());
        // CAST: u64 → i64 for delta computation; clipping to i64::MAX is safe — tensor
        // byte counts never approach 9.2 EiB in practice.
        let a_bytes_i = a.map_or(0_i64, |r| i64::try_from(r.bytes).unwrap_or(i64::MAX));
        let b_bytes_i = b.map_or(0_i64, |r| i64::try_from(r.bytes).unwrap_or(i64::MAX));
        let delta = b_bytes_i.saturating_sub(a_bytes_i);
        delta_w = delta_w.max(format_size_delta(delta).chars().count());
    }

    DiffDtypesColumnWidths {
        dtype: dtype_w,
        a_tensors: a_tensors_w,
        a_size: a_size_w,
        b_tensors: b_tensors_w,
        b_size: b_size_w,
        delta: delta_w,
    }
}

/// Renders the side-by-side per-dtype histogram for `diff --dtypes`.
///
/// Output shape (data-driven widths):
///
/// ```text
///   A: org/model-80B
///   B: org/model-35B
///
///   Dtype  A Tensors   A Size     B Tensors   B Size     Δ Size
///   BF16         630   6.72 GiB         126   1.34 GiB   -5.38 GiB
///   U8           192  18.91 GiB         192  14.30 GiB   -4.61 GiB
///   ───────────────────────────────────────────────────────────────
///   A: 822 tensors, 25.63 GiB | B: 318 tensors, 15.64 GiB | Δ: -504 tensors, -9.99 GiB
/// ```
// EXPLICIT: clippy::similar_names — diff-shaped function inherently has A-side / B-side
// mirrored bindings (rows_a / rows_b, total_a_tensors / total_b_tensors, ...). The
// pairing is the function's *purpose*; renaming would obscure intent.
#[allow(clippy::similar_names)]
fn print_diff_dtypes(
    repo_a: &str,
    repo_b: &str,
    tensors_a: &HashMap<String, inspect::TensorInfo>,
    tensors_b: &HashMap<String, inspect::TensorInfo>,
    filter: Option<&str>,
) {
    let (rows_a, rows_b) = aggregate_diff_dtypes(tensors_a, tensors_b, filter);
    let w = diff_dtypes_column_widths(&rows_a, &rows_b);

    let dw = w.dtype;
    let atw = w.a_tensors;
    let asw = w.a_size;
    let btw = w.b_tensors;
    let bsw = w.b_size;
    let dlw = w.delta;

    print_diff_repo_header(repo_a, repo_b);
    println!();

    println!(
        "  {:<dw$}  {:>atw$}  {:>asw$}  {:>btw$}  {:>bsw$}  {:>dlw$}",
        "Dtype", "A Tensors", "A Size", "B Tensors", "B Size", "\u{0394} Size",
    );

    // Unified dtype order: union, sorted by max(A bytes, B bytes) descending.
    let mut all_dtypes: Vec<&str> = rows_a
        .iter()
        .chain(rows_b.iter())
        .map(|r| r.dtype.as_str())
        .collect::<BTreeSet<&str>>()
        .into_iter()
        .collect();
    all_dtypes.sort_by_key(|dtype| {
        let a_bytes = rows_a
            .iter()
            .find(|r| r.dtype == *dtype)
            .map_or(0, |r| r.bytes);
        let b_bytes = rows_b
            .iter()
            .find(|r| r.dtype == *dtype)
            .map_or(0, |r| r.bytes);
        std::cmp::Reverse(a_bytes.max(b_bytes))
    });

    for dtype in &all_dtypes {
        let a = rows_a.iter().find(|r| r.dtype == *dtype);
        let b = rows_b.iter().find(|r| r.dtype == *dtype);
        let a_tensors = a.map_or_else(|| "\u{2014}".to_owned(), |r| r.tensors.to_string());
        let b_tensors = b.map_or_else(|| "\u{2014}".to_owned(), |r| r.tensors.to_string());
        let a_size = a.map_or_else(|| "\u{2014}".to_owned(), |r| format_size(r.bytes));
        let b_size = b.map_or_else(|| "\u{2014}".to_owned(), |r| format_size(r.bytes));
        // CAST: u64 → i64 clipping at i64::MAX; tensor bytes never approach 9.2 EiB.
        let a_bytes_i = a.map_or(0_i64, |r| i64::try_from(r.bytes).unwrap_or(i64::MAX));
        let b_bytes_i = b.map_or(0_i64, |r| i64::try_from(r.bytes).unwrap_or(i64::MAX));
        let delta_str = format_size_delta(b_bytes_i.saturating_sub(a_bytes_i));
        println!(
            "  {dtype:<dw$}  {a_tensors:>atw$}  {a_size:>asw$}  {b_tensors:>btw$}  {b_size:>bsw$}  {delta_str:>dlw$}",
        );
    }

    // Footer separator: row width minus the 2-char leading indent (which the
    // `"  "` literal in the println below contributes).
    println!("  {}", "\u{2500}".repeat(w.total_width().saturating_sub(2)));

    // Footer totals.
    let total_a_tensors: usize = rows_a.iter().map(|r| r.tensors).sum();
    let total_b_tensors: usize = rows_b.iter().map(|r| r.tensors).sum();
    let total_a_bytes: u64 = rows_a.iter().map(|r| r.bytes).sum();
    let total_b_bytes: u64 = rows_b.iter().map(|r| r.bytes).sum();
    // CAST: usize → i64 for tensor-count delta; clipping at i64::MAX is safe.
    let delta_tensors = i64::try_from(total_b_tensors)
        .unwrap_or(i64::MAX)
        .saturating_sub(i64::try_from(total_a_tensors).unwrap_or(i64::MAX));
    // CAST: u64 → i64 for byte delta; clipping at i64::MAX is safe.
    let delta_bytes = i64::try_from(total_b_bytes)
        .unwrap_or(i64::MAX)
        .saturating_sub(i64::try_from(total_a_bytes).unwrap_or(i64::MAX));

    let footer_core = format!(
        "  A: {} {}, {} | B: {} {}, {} | \u{0394}: {} tensors, {}",
        total_a_tensors,
        pluralize(total_a_tensors, "tensor", "tensors"),
        format_size(total_a_bytes),
        total_b_tensors,
        pluralize(total_b_tensors, "tensor", "tensors"),
        format_size(total_b_bytes),
        format_count_delta(delta_tensors),
        format_size_delta(delta_bytes),
    );
    if let Some(p) = filter {
        println!("{footer_core} (filter: {p:?})");
    } else {
        println!("{footer_core}");
    }
}

/// Replaces every maximal run of ASCII digits in `name` with `"{N}"`,
/// mirroring the `gsub("[0-9]+"; "{N}")` step in the `jq` recipe shipped in
/// `docs/FAQ.md`. Pure, allocation-only — no `regex` dependency needed for a
/// single fixed substitution.
fn collapse_numeric_segments(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut chars = name.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_digit() {
            out.push_str("{N}");
            while chars.next_if(char::is_ascii_digit).is_some() {}
        } else {
            out.push(c);
        }
    }
    out
}

/// One pattern-grouped row under `diff --collapse`.
#[derive(serde::Serialize)]
struct DiffCollapseGroup {
    /// Numeric-collapsed name pattern (e.g. `model.layers.{N}.self_attn.q_proj.weight`).
    pattern: String,
    /// Number of tensors matching this pattern in this section.
    tensors: usize,
    /// Byte total for the populated side: side A for only-A rows, side B for
    /// only-B rows, side A for differ rows.
    bytes: u64,
    /// Side-B byte total; only present for differ rows (only-A/only-B rows
    /// have only one side).
    #[serde(skip_serializing_if = "Option::is_none")]
    bytes_b: Option<u64>,
}

/// Sums the on-disk byte length of every name in `members` present in `tensors`.
fn sum_named_tensor_bytes(members: &[&str], tensors: &HashMap<String, inspect::TensorInfo>) -> u64 {
    members
        .iter()
        .filter_map(|n| tensors.get(*n))
        .map(inspect::TensorInfo::byte_len)
        .sum()
}

/// Groups a diff section's tensor names by numeric-collapsed pattern, summing
/// byte counts per group. `bytes` always sums `primary`; when `secondary` is
/// `Some` (the `differ` section — the only one with two sides), `bytes_b`
/// sums it too. Sorted by `bytes` descending, pattern ascending as a tiebreak
/// (pattern collisions are common — unlike dtype names, which are few and
/// distinct, so [`aggregate_diff_dtypes`] never needed one). Pure — no I/O.
fn aggregate_diff_collapse(
    names: &[&str],
    primary: &HashMap<String, inspect::TensorInfo>,
    secondary: Option<&HashMap<String, inspect::TensorInfo>>,
) -> Vec<DiffCollapseGroup> {
    let mut by_pattern: HashMap<String, Vec<&str>> = HashMap::new();
    for name in names {
        by_pattern
            .entry(collapse_numeric_segments(name))
            .or_default()
            .push(name);
    }

    let mut rows: Vec<DiffCollapseGroup> = by_pattern
        .into_iter()
        .map(|(pattern, members)| {
            let tensors = members.len();
            let bytes = sum_named_tensor_bytes(&members, primary);
            let bytes_b = secondary.map(|s| sum_named_tensor_bytes(&members, s));
            DiffCollapseGroup {
                pattern,
                tensors,
                bytes,
                bytes_b,
            }
        })
        .collect();
    rows.sort_by(|a, b| {
        b.bytes
            .cmp(&a.bytes)
            .then_with(|| a.pattern.cmp(&b.pattern))
    });
    rows
}

/// Renders one only-A / only-B pattern-grouped table under `diff --collapse`.
///
/// Formats each row's cells once into `cells`, reused for both the
/// [`column_width`] scan and the print loop below (rather than formatting
/// every cell twice, once to measure and once to print).
fn print_diff_collapse_section(
    label: &str,
    rows: &[DiffCollapseGroup],
    cap: usize,
    total_tensors: usize,
) {
    println!(
        "  {label} ({total_tensors} {}, {} {}):",
        pluralize(total_tensors, "tensor", "tensors"),
        rows.len(),
        pluralize(rows.len(), "pattern", "patterns"),
    );
    let cells: Vec<(String, String)> = rows
        .iter()
        .map(|r| (r.tensors.to_string(), format_size(r.bytes)))
        .collect();
    let pw = column_width("Pattern", rows.iter().map(|r| r.pattern.as_str()));
    let tw = column_width("Tensors", cells.iter().map(|(t, _)| t.as_str()));
    let bw = column_width("Bytes", cells.iter().map(|(_, b)| b.as_str()));
    println!("  {:<pw$}  {:>tw$}  {:>bw$}", "Pattern", "Tensors", "Bytes");
    for (r, (tensors, bytes)) in rows.iter().zip(&cells).take(cap) {
        println!("  {:<pw$}  {tensors:>tw$}  {bytes:>bw$}", r.pattern);
    }
    print_truncation_note(cap, rows.len());
    println!();
}

/// Renders the dtype/shape-differences pattern-grouped table under `diff --collapse`.
///
/// Formats each row's cells (including the byte delta) once into `cells`,
/// reused for both the [`column_width`] scan and the print loop below.
fn print_diff_collapse_differ(rows: &[DiffCollapseGroup], cap: usize, total_tensors: usize) {
    println!(
        "  Dtype/shape differences ({total_tensors} {}, {} {}):",
        pluralize(total_tensors, "tensor", "tensors"),
        rows.len(),
        pluralize(rows.len(), "pattern", "patterns"),
    );
    let cells: Vec<(String, String, String, String)> = rows
        .iter()
        .map(|r| {
            // Delta computation is u64 → i64 via `try_from`/`unwrap_or`, not `as`;
            // clipping to i64::MAX is safe — tensor byte counts never approach 9.2 EiB.
            let a = i64::try_from(r.bytes).unwrap_or(i64::MAX);
            let b = i64::try_from(r.bytes_b.unwrap_or(0)).unwrap_or(i64::MAX);
            (
                r.tensors.to_string(),
                format_size(r.bytes),
                format_size(r.bytes_b.unwrap_or(0)),
                format_size_delta(b.saturating_sub(a)),
            )
        })
        .collect();
    let pw = column_width("Pattern", rows.iter().map(|r| r.pattern.as_str()));
    let tw = column_width("Tensors", cells.iter().map(|(t, ..)| t.as_str()));
    let aw = column_width("A Bytes", cells.iter().map(|(_, a, ..)| a.as_str()));
    let bw = column_width("B Bytes", cells.iter().map(|(_, _, b, _)| b.as_str()));
    let dw = column_width("\u{0394} Bytes", cells.iter().map(|(.., d)| d.as_str()));
    println!(
        "  {:<pw$}  {:>tw$}  {:>aw$}  {:>bw$}  {:>dw$}",
        "Pattern", "Tensors", "A Bytes", "B Bytes", "\u{0394} Bytes",
    );
    for (r, (tensors, a_bytes, b_bytes, delta)) in rows.iter().zip(&cells).take(cap) {
        println!(
            "  {:<pw$}  {tensors:>tw$}  {a_bytes:>aw$}  {b_bytes:>bw$}  {delta:>dw$}",
            r.pattern
        );
    }
    print_truncation_note(cap, rows.len());
    println!();
}

/// Renders `diff --collapse`'s three pattern-grouped tables (only-A, only-B,
/// dtype/shape differences) in place of the per-tensor body.
///
/// Mirrors [`print_diff_dtypes`]'s shape (own header, own footer) but keeps
/// the three sections independently grouped — matching the shipped `jq`
/// recipe's scope (`docs/FAQ.md`) rather than cross-referencing patterns
/// between sides, which neither of the two real validation pairs
/// (FP8-vs-AWQ, gpt-oss 20b-vs-120b) needed.
#[allow(clippy::too_many_arguments)]
fn print_diff_collapse(
    repo_a: &str,
    repo_b: &str,
    tensors_a: &HashMap<String, inspect::TensorInfo>,
    tensors_b: &HashMap<String, inspect::TensorInfo>,
    only_a: &[&str],
    only_b: &[&str],
    differ: &[&str],
    filter: Option<&str>,
    limit: Option<usize>,
) {
    print_diff_repo_header(repo_a, repo_b);
    println!();

    let cap = limit.unwrap_or(usize::MAX);

    let rows_a = aggregate_diff_collapse(only_a, tensors_a, None);
    if !rows_a.is_empty() {
        print_diff_collapse_section("Only in A", &rows_a, cap, only_a.len());
    }
    let rows_b = aggregate_diff_collapse(only_b, tensors_b, None);
    if !rows_b.is_empty() {
        print_diff_collapse_section("Only in B", &rows_b, cap, only_b.len());
    }
    let rows_differ = aggregate_diff_collapse(differ, tensors_a, Some(tensors_b));
    if !rows_differ.is_empty() {
        print_diff_collapse_differ(&rows_differ, cap, differ.len());
    }

    println!("  {}", "\u{2500}".repeat(70));
    print!(
        "  only-A: {} {} ({} {}) | only-B: {} {} ({} {}) | differ: {} {} ({} {})",
        only_a.len(),
        pluralize(only_a.len(), "tensor", "tensors"),
        rows_a.len(),
        pluralize(rows_a.len(), "pattern", "patterns"),
        only_b.len(),
        pluralize(only_b.len(), "tensor", "tensors"),
        rows_b.len(),
        pluralize(rows_b.len(), "pattern", "patterns"),
        differ.len(),
        pluralize(differ.len(), "tensor", "tensors"),
        rows_differ.len(),
        pluralize(rows_differ.len(), "pattern", "patterns"),
    );
    if let Some(pattern) = filter {
        println!(" (filter: {pattern:?})");
    } else {
        println!();
    }
}

/// One field's A/B comparison row for `diff-config`.
#[derive(serde::Serialize)]
struct ConfigFieldDiff {
    /// Field name, matching [`inspect::ModelConfig`]'s field name.
    field: &'static str,
    /// Display value from repo A's config; `None` when the field is absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    a: Option<String>,
    /// Display value from repo B's config; `None` when the field is absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    b: Option<String>,
    /// `true` when `a != b` (including one-side-absent cases).
    differs: bool,
}

/// Renders a scalar `Option<T>` field as a display string for [`ConfigFieldDiff`].
fn opt_to_string<T: std::fmt::Display>(v: Option<&T>) -> Option<String> {
    v.map(std::string::ToString::to_string)
}

/// Renders an `Option<Vec<T>>` field as a comma-joined display string. Full
/// fidelity — no truncation — so `--json` and `--all`'s equality checks both
/// see the complete value; the `diff-config` text table truncates long cells
/// for column width separately, via [`truncate_for_display`].
fn opt_vec_to_string<T: std::fmt::Display>(v: Option<&[T]>) -> Option<String> {
    v.map(|items| {
        items
            .iter()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    })
}

/// Maximum characters shown per cell in the `diff-config` text table before
/// truncating with an ellipsis. Per-layer fields like `layer_types` scale
/// with model depth (24, 36, 128+ entries) and would otherwise blow out the
/// table to one unreadable wide row. Display-only — `--json` always carries
/// the full, untruncated value from [`ConfigFieldDiff`].
const CONFIG_CELL_DISPLAY_CAP: usize = 60;

/// Truncates a `diff-config` table cell to [`CONFIG_CELL_DISPLAY_CAP`]
/// characters with a trailing ellipsis, or returns it unchanged when it
/// already fits.
fn truncate_for_display(s: &str) -> std::borrow::Cow<'_, str> {
    if s.chars().count() <= CONFIG_CELL_DISPLAY_CAP {
        std::borrow::Cow::Borrowed(s)
    } else {
        let head: String = s.chars().take(CONFIG_CELL_DISPLAY_CAP).collect();
        std::borrow::Cow::Owned(format!("{head}\u{2026}"))
    }
}

/// Builds one [`ConfigFieldDiff`] row per [`inspect::ModelConfig`] field,
/// comparing repo A's config against repo B's. Pure — no I/O.
fn build_config_diff_rows(
    a: &inspect::ModelConfig,
    b: &inspect::ModelConfig,
) -> Vec<ConfigFieldDiff> {
    // HashMap grouping idiom doesn't apply here — this is a fixed field list,
    // not a batched-by-key operation. One explicit row per ModelConfig field,
    // matching the crate's "explicit struct, explicit match arms" style.
    let row = |field: &'static str, a_val: Option<String>, b_val: Option<String>| {
        let differs = a_val != b_val;
        ConfigFieldDiff {
            field,
            a: a_val,
            b: b_val,
            differs,
        }
    };
    vec![
        row("model_type", a.model_type.clone(), b.model_type.clone()),
        row(
            "num_hidden_layers",
            opt_to_string(a.num_hidden_layers.as_ref()),
            opt_to_string(b.num_hidden_layers.as_ref()),
        ),
        row(
            "num_attention_heads",
            opt_to_string(a.num_attention_heads.as_ref()),
            opt_to_string(b.num_attention_heads.as_ref()),
        ),
        row(
            "num_key_value_heads",
            opt_to_string(a.num_key_value_heads.as_ref()),
            opt_to_string(b.num_key_value_heads.as_ref()),
        ),
        row(
            "head_dim",
            opt_to_string(a.head_dim.as_ref()),
            opt_to_string(b.head_dim.as_ref()),
        ),
        row(
            "hidden_size",
            opt_to_string(a.hidden_size.as_ref()),
            opt_to_string(b.hidden_size.as_ref()),
        ),
        row("torch_dtype", a.torch_dtype.clone(), b.torch_dtype.clone()),
        row(
            "sliding_window",
            opt_to_string(a.sliding_window.as_ref()),
            opt_to_string(b.sliding_window.as_ref()),
        ),
        row(
            "sliding_window_pattern",
            opt_to_string(a.sliding_window_pattern.as_ref()),
            opt_to_string(b.sliding_window_pattern.as_ref()),
        ),
        row(
            "use_sliding_window",
            opt_to_string(a.use_sliding_window.as_ref()),
            opt_to_string(b.use_sliding_window.as_ref()),
        ),
        row(
            "kv_lora_rank",
            opt_to_string(a.kv_lora_rank.as_ref()),
            opt_to_string(b.kv_lora_rank.as_ref()),
        ),
        row(
            "qk_rope_head_dim",
            opt_to_string(a.qk_rope_head_dim.as_ref()),
            opt_to_string(b.qk_rope_head_dim.as_ref()),
        ),
        row(
            "index_head_dim",
            opt_to_string(a.index_head_dim.as_ref()),
            opt_to_string(b.index_head_dim.as_ref()),
        ),
        row(
            "indexer_types",
            opt_vec_to_string(a.indexer_types.as_deref()),
            opt_vec_to_string(b.indexer_types.as_deref()),
        ),
        row(
            "index_topk_freq",
            opt_to_string(a.index_topk_freq.as_ref()),
            opt_to_string(b.index_topk_freq.as_ref()),
        ),
        row(
            "layer_types",
            opt_vec_to_string(a.layer_types.as_deref()),
            opt_vec_to_string(b.layer_types.as_deref()),
        ),
        row(
            "hybrid_override_pattern",
            a.hybrid_override_pattern.clone(),
            b.hybrid_override_pattern.clone(),
        ),
        row(
            "attn_layer_indices",
            opt_vec_to_string(a.attn_layer_indices.as_deref()),
            opt_vec_to_string(b.attn_layer_indices.as_deref()),
        ),
        row(
            "full_attention_interval",
            opt_to_string(a.full_attention_interval.as_ref()),
            opt_to_string(b.full_attention_interval.as_ref()),
        ),
        row(
            "attn_layer_offset",
            opt_to_string(a.attn_layer_offset.as_ref()),
            opt_to_string(b.attn_layer_offset.as_ref()),
        ),
        row(
            "attn_layer_period",
            opt_to_string(a.attn_layer_period.as_ref()),
            opt_to_string(b.attn_layer_period.as_ref()),
        ),
        row(
            "mamba_n_heads",
            opt_to_string(a.mamba_n_heads.as_ref()),
            opt_to_string(b.mamba_n_heads.as_ref()),
        ),
        row(
            "mamba_d_head",
            opt_to_string(a.mamba_d_head.as_ref()),
            opt_to_string(b.mamba_d_head.as_ref()),
        ),
        row(
            "mamba_d_state",
            opt_to_string(a.mamba_d_state.as_ref()),
            opt_to_string(b.mamba_d_state.as_ref()),
        ),
        row(
            "mamba_d_conv",
            opt_to_string(a.mamba_d_conv.as_ref()),
            opt_to_string(b.mamba_d_conv.as_ref()),
        ),
        row(
            "mamba_n_groups",
            opt_to_string(a.mamba_n_groups.as_ref()),
            opt_to_string(b.mamba_n_groups.as_ref()),
        ),
    ]
}

/// Serializable `diff-config` result for `--json` output.
///
/// Always carries every field regardless of `--all` — `--json` is the
/// complete data, `--all` only controls text-mode presentation, matching how
/// `diff --json`'s flat arrays stay complete regardless of its rendering flags.
#[derive(serde::Serialize)]
struct DiffConfigResult {
    /// Model A repository identifier.
    repo_a: String,
    /// Model B repository identifier.
    repo_b: String,
    /// Repo IDs (a subset of `repo_a`/`repo_b`) with no `config.json` — under
    /// `--cached`, this also covers a cache miss (the file exists on the Hub
    /// but isn't downloaded locally). `fields` is empty and `differing_count`
    /// is `0` whenever this is non-empty, since a field-by-field diff needs
    /// both sides present.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    missing: Vec<String>,
    /// One row per `ModelConfig` field. Empty when either side is `missing`.
    fields: Vec<ConfigFieldDiff>,
    /// Number of fields where `a != b`. `0` when either side is `missing`.
    differing_count: usize,
}

/// Hint line printed under [`run_diff_config`] when a repo has no
/// `config.json`. Under `--cached` the absence is ambiguous — the repo may
/// genuinely have no config, or its `config.json` may simply not have been
/// downloaded yet (the local-only lookup can't tell the two apart) — so the
/// wording covers both rather than asserting the file doesn't exist.
fn missing_config_hint(cached: bool) -> &'static str {
    if cached {
        "Hint: not every repo ships a config.json (e.g. non-model repos) — or it just isn't cached locally yet; retry without --cached."
    } else {
        "Hint: not every repo ships a config.json (e.g. non-model repos)."
    }
}

/// Compares two model repos' `config.json` architecture fields.
///
/// Fetches both sides through [`inspect::fetch_model_config`] /
/// [`inspect::fetch_model_config_cached`] directly (not the best-effort
/// [`fetch_model_config_for_inspect`] wrapper used by `--check-gpu
/// --context`'s KV budgeting) so a real fetch failure — a network error, a
/// gated repo, a malformed cached file — surfaces as an error instead of
/// being misreported as "no config.json found". Only a genuine `Ok(None)`
/// (confirmed absent, or `--cached` cache miss) renders the friendly hint.
///
/// # Errors
///
/// Returns [`FetchError::Http`] if the network request fails (non-`--cached`).
/// Returns [`FetchError::Io`] if a cached `config.json` cannot be read.
/// Returns [`FetchError::Io`] if the async runtime cannot be created (non-`--cached`).
/// Returns [`FetchError::SafetensorsHeader`] if a fetched `config.json` is malformed.
#[allow(clippy::too_many_arguments)] // diff-family orchestration function; mirrors run_diff's shape
fn run_diff_config(
    repo_a: &str,
    repo_b: &str,
    revision_a: Option<&str>,
    revision_b: Option<&str>,
    token: Option<&str>,
    cached: bool,
    all: bool,
    json: bool,
) -> Result<(), FetchError> {
    let (config_a, config_b) = if cached {
        (
            inspect::fetch_model_config_cached(repo_a, revision_a)?,
            inspect::fetch_model_config_cached(repo_b, revision_b)?,
        )
    } else {
        // BORROW: explicit String::from for Option<&str> → Option<String>
        let resolved_token = token.map(String::from);
        let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
            path: PathBuf::from("<runtime>"),
            source: e,
        })?;
        // Both sides are independent fetches; run them concurrently on one
        // runtime instead of building a runtime per side and serializing
        // the network round-trips.
        // BORROW: explicit .as_deref() for Option<String> → Option<&str>
        let (result_a, result_b) = rt.block_on(async {
            tokio::join!(
                inspect::fetch_model_config(repo_a, resolved_token.as_deref(), revision_a),
                inspect::fetch_model_config(repo_b, resolved_token.as_deref(), revision_b),
            )
        });
        (
            result_a.map_err(|e| enrich_gated_content_error(e, repo_a, token))?,
            result_b.map_err(|e| enrich_gated_content_error(e, repo_b, token))?,
        )
    };

    // Collect every side that's missing (not just the first) so both --json
    // and text mode report the full picture in one run, rather than the user
    // fixing repo A only to hit the same message for repo B on the next try.
    let missing: Vec<&str> = [(repo_a, &config_a), (repo_b, &config_b)]
        .into_iter()
        .filter_map(|(repo, config)| config.is_none().then_some(repo))
        .collect();

    if !missing.is_empty() {
        if json {
            let result = DiffConfigResult {
                // BORROW: explicit .to_owned() for &str → owned String
                repo_a: repo_a.to_owned(),
                // BORROW: explicit .to_owned() for &str → owned String
                repo_b: repo_b.to_owned(),
                missing: missing.into_iter().map(str::to_owned).collect(),
                fields: Vec::new(),
                differing_count: 0,
            };
            return emit_json(&result);
        }
        for repo in missing {
            println!("No config.json found in {repo}.");
            println!("{}", missing_config_hint(cached));
        }
        return Ok(());
    }
    // EXPLICIT: missing is empty, so both fetches produced Some(...) above.
    let (Some(config_a), Some(config_b)) = (config_a, config_b) else {
        unreachable!("missing.is_empty() guarantees both configs are Some")
    };

    let fields = build_config_diff_rows(&config_a, &config_b);
    let differing_count = fields.iter().filter(|r| r.differs).count();

    if json {
        let result = DiffConfigResult {
            // BORROW: explicit .to_owned() for &str → owned String
            repo_a: repo_a.to_owned(),
            // BORROW: explicit .to_owned() for &str → owned String
            repo_b: repo_b.to_owned(),
            missing: Vec::new(),
            fields,
            differing_count,
        };
        return emit_json(&result);
    }

    print_diff_repo_header(repo_a, repo_b);
    println!();

    let shown: Vec<&ConfigFieldDiff> = if all {
        fields.iter().collect()
    } else {
        fields.iter().filter(|r| r.differs).collect()
    };
    // Cells formatted (and truncated for display) once, reused for both the
    // column_width scan and the print loop below.
    let cells: Vec<(std::borrow::Cow<'_, str>, std::borrow::Cow<'_, str>)> = shown
        .iter()
        .map(|r| {
            (
                truncate_for_display(r.a.as_deref().unwrap_or("\u{2014}")),
                truncate_for_display(r.b.as_deref().unwrap_or("\u{2014}")),
            )
        })
        .collect();
    let fw = column_width("Field", shown.iter().map(|r| r.field));
    let aw = column_width("A", cells.iter().map(|(a, _)| a.as_ref()));
    let bw = column_width("B", cells.iter().map(|(_, b)| b.as_ref()));
    println!("  {:<fw$}  {:<aw$}  {:<bw$}", "Field", "A", "B");
    for (r, (a, b)) in shown.iter().zip(&cells) {
        println!("  {:<fw$}  {a:<aw$}  {b:<bw$}", r.field);
    }
    println!();
    println!("  {differing_count} of {} fields differ", fields.len());

    Ok(())
}

/// Inspects tensor file headers (`.safetensors` / `.gguf` / `.npz` / `.pth`)
/// for tensor metadata, upgrading raw 401/403 content errors into a
/// gated-repo diagnosis on the way out.
#[allow(clippy::fn_params_excessive_bools, clippy::too_many_arguments)]
fn run_inspect(
    repo_id: &str,
    filename: Option<&str>,
    variant: Option<&str>,
    revision: Option<&str>,
    token: Option<&str>,
    cached: bool,
    cache_headers: bool,
    list: bool,
    pick: bool,
    no_metadata: bool,
    json: bool,
    filter: Option<&str>,
    dtypes: bool,
    group_by: Option<&str>,
    limit: Option<usize>,
    tree: bool,
    check_gpu: Option<u32>,
    context: Option<u32>,
) -> Result<(), FetchError> {
    if list {
        return run_inspect_list(repo_id, revision, token, cached);
    }
    if pick {
        let picked = pick_inspect_file(repo_id, filename, revision, token, cached)?;
        // BORROW: explicit .as_str() for String → &str argument
        return run_inspect_single(
            repo_id,
            picked.as_str(),
            revision,
            token,
            cached,
            cache_headers,
            no_metadata,
            json,
            filter,
            dtypes,
            group_by,
            limit,
            tree,
            check_gpu,
            context,
        )
        .map_err(|e| enrich_gated_content_error(e, repo_id, token));
    }
    match filename {
        Some(f) => {
            let resolved = resolve_inspect_filename_arg(f, repo_id, revision, token, cached)?;
            // BORROW: explicit .as_str() for String → &str argument
            run_inspect_single(
                repo_id,
                resolved.as_str(),
                revision,
                token,
                cached,
                cache_headers,
                no_metadata,
                json,
                filter,
                dtypes,
                group_by,
                limit,
                tree,
                check_gpu,
                context,
            )
            .map_err(|e| enrich_gated_content_error(e, repo_id, token))
        }
        None => run_inspect_repo(
            repo_id, revision, variant, token, cached, json, filter, dtypes, group_by, limit, tree,
            check_gpu, context,
        )
        .map_err(|e| enrich_gated_content_error(e, repo_id, token)),
    }
}

/// Runs `hf-fm peek <repo> <file>` — streams a small remote file to stdout.
///
/// Resolves the raw clap flags into a [`peek::PeekOptions`]
/// ([`peek::resolve_mode`] for `--head`/`--tail`/`--bytes`,
/// [`peek::resolve_gunzip`] for `--gunzip`/`--no-gunzip`/`.gz` detection),
/// then drives [`peek::peek`] on its own `tokio` runtime (mirrors
/// `run_inspect_single`'s remote branch). Content goes to stdout via a
/// single `write_all` — peek buffers the whole (already `--max`-capped)
/// result in memory, so there's nothing to stream incrementally by the
/// time this function has it. A `--max`-driven truncation note (never a
/// `--head`/`--tail` count being naturally shorter than the file) prints
/// to stderr, keeping stdout exactly the peeked bytes and safe to pipe.
#[allow(clippy::fn_params_excessive_bools, clippy::too_many_arguments)]
fn run_peek(
    repo_id: &str,
    filename: &str,
    revision: Option<&str>,
    token: Option<&str>,
    head: Option<u64>,
    tail: Option<u64>,
    bytes: bool,
    gunzip: bool,
    no_gunzip: bool,
    max: u64,
) -> Result<(), FetchError> {
    let mode = peek::resolve_mode(head, tail, bytes)?;
    let effective_gunzip = peek::resolve_gunzip(gunzip, no_gunzip, filename);
    // BORROW: explicit .to_owned() for the owned PeekOptions::filename field
    let options = peek::PeekOptions::new(mode, effective_gunzip, max, filename.to_owned());

    // BORROW: explicit String::from for Option<&str> → Option<String>
    let owned_token = token.map(String::from);

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;
    // BORROW: explicit .as_deref() for Option<String> → Option<&str>
    let outcome = rt
        .block_on(peek::peek(
            repo_id,
            filename,
            owned_token.as_deref(),
            revision,
            options,
        ))
        .map_err(|e| enrich_gated_content_error(e, repo_id, owned_token.as_deref()))?;

    std::io::stdout()
        .write_all(&outcome.content)
        .map_err(|e| FetchError::Io {
            path: PathBuf::from("<stdout>"),
            source: e,
        })?;
    if let Some(note) = outcome.truncated {
        eprintln!("{note}");
    }
    Ok(())
}

/// Returns `true` when an inspect-path error is an HTTP `401` / `403`
/// status failure — the signature of gated-content rejection (the Hub
/// serves a gated repo's metadata publicly; only content requests carry
/// the gate, so the failure surfaces here rather than at listing time).
fn is_auth_status_error(err: &FetchError) -> bool {
    matches!(err, FetchError::Http(msg)
        if msg.contains("returned status 401") || msg.contains("returned status 403"))
}

/// Upgrades a raw 401/403 content error into a gated-repo diagnosis.
///
/// `download` has had a gated-model pre-flight since v0.9.3; the `inspect`
/// and `diff` Range paths historically surfaced the raw `403 Forbidden`
/// instead. On a status-401/403 error this makes one best-effort metadata
/// probe and, when the repo is confirmed gated, replaces the raw HTTP
/// error with the same actionable wording the download pre-flight uses
/// (license link + token guidance). Any probe failure — network error,
/// private repo, no runtime — returns the original error untouched.
/// `diff` wraps each side's fetch separately, so the failing repo is
/// always named precisely.
fn enrich_gated_content_error(err: FetchError, repo_id: &str, token: Option<&str>) -> FetchError {
    if !is_auth_status_error(&err) {
        return err;
    }

    let Ok(rt) = tokio::runtime::Runtime::new() else {
        return err;
    };
    let Ok(metadata) = rt.block_on(discover::fetch_model_card(repo_id)) else {
        return err;
    };
    if !metadata.gated.is_gated() {
        return err;
    }

    // The token the failed request carried: the given one, or the implicit
    // one every client of the library resolves (`HF_TOKEN`, the token file).
    let effective_token = hf_fetch_model::auth::resolve_token(token);

    let reason = if effective_token.is_none() {
        format!(
            "{repo_id} is a gated model — its file listing is public but content \
             requires access: accept the license at https://huggingface.co/{repo_id}, \
             then set HF_TOKEN, pass --token, or log in with `hf auth login`"
        )
    } else {
        format!(
            "{repo_id} is a gated model and your token was rejected — accept the \
             license at https://huggingface.co/{repo_id} (each gated family is \
             licensed separately) and check that the token grants gated-repo read access"
        )
    };
    FetchError::Auth { reason }
}

/// Resolves an inspect filename argument to a concrete filename.
///
/// If `arg` parses as a positive `usize`, treats it as a 1-based index into
/// the repository's alphabetically-sorted list of supported tensor files
/// (`.safetensors` / `.gguf` / `.npz` / `.pth`, same universe as `--list`)
/// and returns the corresponding filename. Otherwise returns `arg` unchanged.
///
/// When an index is resolved, a one-line `Resolving index N → <name>` note
/// is printed to stderr so the user can confirm the pick before the inspect
/// proceeds.
fn resolve_inspect_filename_arg(
    arg: &str,
    repo_id: &str,
    revision: Option<&str>,
    token: Option<&str>,
    cached: bool,
) -> Result<String, FetchError> {
    let Ok(n) = arg.parse::<usize>() else {
        // Not a number — treat as a literal filename.
        // BORROW: explicit .to_owned() for &str → owned String
        return Ok(arg.to_owned());
    };

    let (entries, commit_sha) = gather_tensor_listing(repo_id, revision, token, cached)?;

    if entries.is_empty() {
        return Err(FetchError::InvalidArgument(format!(
            "index {n} cannot be resolved: no supported tensor files \
             (.safetensors / .gguf / .npz / .pth) in repository {repo_id} \
             (run `hf-fm inspect {repo_id} --list` to confirm)"
        )));
    }

    if n == 0 || n > entries.len() {
        return Err(FetchError::InvalidArgument(format!(
            "index {n} is out of range (repository has {count} tensor files — \
             use 1..{count}; run `hf-fm inspect {repo_id} --list` to see them)",
            count = entries.len()
        )));
    }

    // INDEX: n is bounded by 1..=entries.len() checked above
    #[allow(clippy::indexing_slicing)]
    let (filename, _size) = &entries[n - 1];

    // Transparency: show what the index resolved to before proceeding.
    let rev_note = match &commit_sha {
        Some(sha) => format!(" (repo rev: {})", short_sha(sha)),
        None => String::new(),
    };
    eprintln!("Resolving index {n} → {filename}{rev_note}");

    // BORROW: explicit .clone() for owned String result
    Ok(filename.clone())
}

/// Returns a short (12-char) prefix of a commit SHA for display.
fn short_sha(sha: &str) -> String {
    // BORROW: explicit .to_owned() for &str → owned String fallback
    sha.get(..12).map_or_else(|| sha.to_owned(), str::to_owned)
}

/// Fetches the `(filename, size_bytes)` list of supported tensor files
/// (`.safetensors` / `.gguf` / `.npz` / `.pth`) for a repo, from either the
/// local cache or the `HuggingFace` API, sorted alphabetically.
///
/// Also returns the commit SHA of the resolved revision when available.
fn gather_tensor_listing(
    repo_id: &str,
    revision: Option<&str>,
    token: Option<&str>,
    cached: bool,
) -> Result<inspect::TensorFileListing, FetchError> {
    if cached {
        return inspect::list_cached_tensor_files(repo_id, revision);
    }

    // BORROW: explicit .to_owned() for Option<&str> → Option<String>
    let resolved_token = token.map(ToOwned::to_owned);

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;
    let client = hf_fetch_model::build_client(resolved_token.as_deref())?;
    let (files, commit_sha) = rt.block_on(repo::list_repo_files_with_commit(
        repo_id,
        resolved_token.as_deref(),
        revision,
        &client,
    ))?;

    let mut entries: Vec<(String, u64)> = files
        .into_iter()
        // BORROW: explicit .as_str() — predicate takes &str
        .filter(|f| inspect::is_supported_tensor_file(f.filename.as_str()))
        .map(|f| (f.filename, f.size.unwrap_or(0)))
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    Ok((entries, commit_sha))
}

/// Resolves the `--pick` file choice for `inspect`.
///
/// Narrows the repo's tensor-file listing by an optional case-insensitive
/// substring (`needle`): a unique match auto-resolves with a transparency
/// note on stderr; several matches print a numbered table and prompt on
/// stderr, reading the selection from stdin. The prompt channel is stderr
/// throughout, so `--json` output on stdout survives redirection.
fn pick_inspect_file(
    repo_id: &str,
    needle: Option<&str>,
    revision: Option<&str>,
    token: Option<&str>,
    cached: bool,
) -> Result<String, FetchError> {
    if !(std::io::stdin().is_terminal() && std::io::stderr().is_terminal()) {
        return Err(FetchError::InvalidArgument(
            "--pick requires an interactive terminal (stdin + stderr attached): \
             run `hf-fm inspect <repo> --list`, then `hf-fm inspect <repo> <n>`"
                .to_owned(),
        ));
    }

    let (entries, commit_sha) = gather_tensor_listing(repo_id, revision, token, cached)?;
    let candidates = narrow_pick_candidates(&entries, needle);

    // Same transparency suffix as the numeric-index path: show which commit
    // the listing was resolved against when known.
    let rev_note = match &commit_sha {
        Some(sha) => format!(" (repo rev: {})", short_sha(sha)),
        None => String::new(),
    };

    match candidates.as_slice() {
        [] => Err(FetchError::InvalidArgument(match needle {
            Some(n) => format!(
                "no tensor files match {n:?} in {repo_id} \
                 (run `hf-fm inspect {repo_id} --list` to see all)"
            ),
            None => format!(
                "no supported tensor files (.safetensors / .gguf / .npz / .pth) \
                 in repository {repo_id}"
            ),
        })),
        [(filename, _size)] => {
            eprintln!("Resolving to {filename}{rev_note}");
            // BORROW: explicit .clone() for owned String result
            Ok((*filename).clone())
        }
        // EXPLICIT: two or more candidates — hand off to the prompt loop
        _ => prompt_pick_selection(repo_id, needle, &candidates, &rev_note),
    }
}

/// Prints the numbered candidate table on stderr and loops the `Pick` prompt
/// until a valid selection, returning the chosen filename.
///
/// Empty input / EOF cancels with a non-zero exit (`cancelled — no file
/// picked`); unparseable or out-of-range input re-prompts without crashing.
fn prompt_pick_selection(
    repo_id: &str,
    needle: Option<&str>,
    candidates: &[&(String, u64)],
    rev_note: &str,
) -> Result<String, FetchError> {
    match needle {
        Some(n) => eprintln!("Multiple tensor files match {n:?} in {repo_id}:"),
        None => eprintln!("Tensor files in {repo_id}:"),
    }

    // Same dynamic column-width idiom as `run_inspect_list`, rendered on
    // stderr (the prompt channel) instead of stdout.
    let count = candidates.len();
    let index_width = count.to_string().len();
    let file_width = candidates.iter().map(|(f, _)| f.len()).max().unwrap_or(0);
    let size_strings: Vec<String> = candidates.iter().map(|(_, s)| format_size(*s)).collect();
    let size_width = size_strings.iter().map(String::len).max().unwrap_or(0);

    for (i, ((filename, _), size_str)) in candidates.iter().zip(size_strings.iter()).enumerate() {
        let n = i + 1;
        eprintln!("  {n:>index_width$}  {filename:<file_width$}  {size_str:>size_width$}");
    }

    // EXPLICIT: imperative retry loop — re-reads stdin until a valid pick
    // or a cancellation; an iterator idiom cannot express the re-prompt.
    loop {
        eprint!("Pick [1..{count}]: ");
        let mut input = String::new();
        let bytes_read = std::io::stdin()
            .read_line(&mut input)
            .map_err(|e| FetchError::Io {
                path: PathBuf::from("<stdin>"),
                source: e,
            })?;
        let trimmed = input.trim();
        if bytes_read == 0 || trimmed.is_empty() {
            // Ctrl-D / Ctrl-Z+Enter / bare Enter: bail rather than loop.
            return Err(FetchError::InvalidArgument(
                "cancelled — no file picked".to_owned(),
            ));
        }
        if let Some(n) = parse_pick_input(trimmed, count) {
            // INDEX: n is bounded by 1..=count via parse_pick_input
            #[allow(clippy::indexing_slicing)]
            let (filename, _size) = candidates[n - 1];
            eprintln!("Resolving to {filename}{rev_note}");
            // BORROW: explicit .clone() for owned String result
            return Ok(filename.clone());
        }
        eprintln!(
            "invalid choice {trimmed:?} — enter a number between 1 and {count}, \
             or press Enter to cancel"
        );
    }
}

/// Narrows a tensor-file listing to the entries whose filename contains
/// `needle` case-insensitively; `None` keeps the full listing.
fn narrow_pick_candidates<'a>(
    entries: &'a [(String, u64)],
    needle: Option<&str>,
) -> Vec<&'a (String, u64)> {
    match needle {
        None => entries.iter().collect(),
        Some(raw) => {
            let needle_lc = raw.to_lowercase();
            entries
                .iter()
                .filter(|(filename, _)| filename.to_lowercase().contains(&needle_lc))
                .collect()
        }
    }
}

/// Parses one line of picker input into a 1-based selection index.
///
/// Returns `None` for anything that should re-prompt: non-integer text,
/// zero, or an index above `count`. Empty / EOF input is the caller's
/// cancellation path, not this function's concern.
fn parse_pick_input(line: &str, count: usize) -> Option<usize> {
    line.trim()
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=count).contains(n))
}

/// Prints the numbered list of supported tensor files in `repo_id`.
///
/// Used for discovery: tells the user what filenames / indices they can pass
/// to a follow-up `hf-fm inspect <repo> <n>` run. Does not read file headers.
fn run_inspect_list(
    repo_id: &str,
    revision: Option<&str>,
    token: Option<&str>,
    cached: bool,
) -> Result<(), FetchError> {
    let (entries, commit_sha) = gather_tensor_listing(repo_id, revision, token, cached)?;

    println!("Repo: {repo_id}");
    let rev_label = revision.unwrap_or("main");
    match &commit_sha {
        Some(sha) => println!("Rev:  {sha} ({rev_label})"),
        None => println!("Rev:  (unknown) ({rev_label})"),
    }
    println!();

    if entries.is_empty() {
        println!(
            "No supported tensor files (.safetensors / .gguf / .npz / .pth) in this repository."
        );
        if cached {
            println!();
            println!("Hint: the repo may not be cached locally. Try without --cached.");
        }
        return Ok(());
    }

    let count = entries.len();
    // Column widths: index gutter matches the highest number; filename/size scale to data.
    let index_width = count.to_string().len();
    let file_width = entries
        .iter()
        .map(|(f, _)| f.len())
        .max()
        .unwrap_or(4)
        .max(4); // floor: "File".len()
    let size_strings: Vec<String> = entries.iter().map(|(_, s)| format_size(*s)).collect();
    let size_width = size_strings
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(4)
        .max(4); // floor: "Size".len()

    println!(
        "{:>index_width$}  {:<file_width$}  {:>size_width$}",
        "#", "File", "Size"
    );
    println!(
        "{:->index_width$}  {:-<file_width$}  {:->size_width$}",
        "", "", ""
    );
    let mut total: u64 = 0;
    for (i, ((filename, size), size_str)) in entries.iter().zip(size_strings.iter()).enumerate() {
        let n = i + 1;
        println!("{n:>index_width$}  {filename:<file_width$}  {size_str:>size_width$}");
        total = total.saturating_add(*size);
    }
    println!();
    println!(
        "{count} {}, {} total",
        pluralize(count, "file", "files"),
        format_size(total)
    );

    // Reproducibility hints: only show when the user did not pin a revision.
    if revision.is_none() {
        if let Some(sha) = commit_sha.as_deref() {
            println!();
            println!(
                "Tip: run `hf-fm inspect {repo_id} <n>` to inspect file #n.\n     \
                 Pass `--revision {sha}` on both sides to lock against this view."
            );
        } else {
            println!();
            println!("Tip: run `hf-fm inspect {repo_id} <n>` to inspect file #n.");
        }
    }

    Ok(())
}

// ============================================================================
// --tree: hierarchical tensor-name view with auto-collapsing of numeric ranges
// ============================================================================

/// One node in a displayable tensor-name tree.
#[allow(clippy::exhaustive_enums)] // EXHAUSTIVE: internal view type; crate owns all render paths
#[derive(Debug, Clone)]
enum TreeNode {
    /// A single tensor (terminal leaf).
    Leaf(LeafNode),
    /// An internal node with named children.
    Branch(BranchNode),
    /// A collapsed numeric range like `layers.[0..27]` with shared sub-structure.
    Ranged(RangedNode),
}

/// Leaf node: one tensor with its display-relevant metadata.
#[derive(Debug, Clone)]
struct LeafNode {
    /// Segment(s) of the tensor name, collapsed from any single-child ancestor chain.
    name: String,
    /// Dtype string (`"BF16"`, `"F32"`, `"F8_E4M3"`, ...).
    dtype: String,
    /// Tensor shape.
    shape: Vec<usize>,
    /// Number of elements (product of shape).
    params: u64,
    /// Byte length of the tensor data.
    bytes: u64,
}

/// Internal branch: children under a common dotted prefix.
#[derive(Debug, Clone)]
struct BranchNode {
    /// Segment(s) for this level, collapsed from single-child ancestor chains.
    segment: String,
    /// Child nodes, sorted by segment (from `BTreeMap` iteration).
    children: Vec<TreeNode>,
    /// Aggregate tensor count across the subtree.
    total_tensors: usize,
    /// Aggregate parameter count across the subtree.
    total_params: u64,
    /// Aggregate byte count across the subtree.
    total_bytes: u64,
}

/// Collapsed numeric range: `layers.[0..N]` with an N+1-instance identical sub-structure.
#[derive(Debug, Clone)]
struct RangedNode {
    /// Segment name (e.g., `"layers"`), or empty when this range is nested under
    /// its own parent `Branch` (a partial collapse tolerating an edge outlier —
    /// see `try_collapse_range`), which already carries the segment as its header.
    segment: String,
    /// Inclusive start index.
    range_start: usize,
    /// Inclusive end index.
    range_end: usize,
    /// Sub-structure appearing once; multiplied by `count` instances at display time.
    template: Vec<TreeNode>,
    /// Aggregate tensor count across all instances.
    total_tensors: usize,
    /// Aggregate parameter count across all instances.
    total_params: u64,
    /// Aggregate byte count across all instances.
    total_bytes: u64,
}

impl TreeNode {
    /// Aggregate tensor count at this subtree (including all instances for `Ranged`).
    fn total_tensors(&self) -> usize {
        match self {
            Self::Leaf(_) => 1,
            Self::Branch(b) => b.total_tensors,
            Self::Ranged(r) => r.total_tensors,
        }
    }

    /// Aggregate parameter count at this subtree.
    fn total_params(&self) -> u64 {
        match self {
            Self::Leaf(l) => l.params,
            Self::Branch(b) => b.total_params,
            Self::Ranged(r) => r.total_params,
        }
    }

    /// Aggregate byte count at this subtree.
    fn total_bytes(&self) -> u64 {
        match self {
            Self::Leaf(l) => l.bytes,
            Self::Branch(b) => b.total_bytes,
            Self::Ranged(r) => r.total_bytes,
        }
    }
}

/// Intermediate trie used while building a `TreeNode` tree.
///
/// Each node may terminate a tensor (if `tensor` is `Some`) AND/OR have children
/// (in the `BTreeMap`). Using a `BTreeMap` gives deterministic, sorted iteration.
#[derive(Debug, Default)]
struct TrieNode {
    /// Tensor whose full name terminates at this node, if any.
    tensor: Option<inspect::TensorInfo>,
    /// Child nodes keyed by segment, sorted alphabetically.
    children: BTreeMap<String, TrieNode>,
}

/// Builds a `TreeNode` forest from a slice of tensors.
///
/// Splits each tensor name on `.`, inserts into a trie, then converts to
/// `TreeNode`s, collapsing single-child chains into dotted paths.
fn build_tree(tensors: &[inspect::TensorInfo]) -> Vec<TreeNode> {
    let mut root = TrieNode::default();
    for t in tensors {
        // BORROW: explicit .as_str() instead of Deref coercion
        let segments: Vec<&str> = t.name.as_str().split('.').collect();
        insert_trie(&mut root, &segments, t.clone());
    }
    // Top-level nodes come from root's children (root itself has no segment).
    root.children
        .into_iter()
        .map(|(seg, child)| trie_to_tree(seg, child))
        .collect()
}

/// Inserts a tensor into the trie along a path of segments.
fn insert_trie(node: &mut TrieNode, segments: &[&str], tensor: inspect::TensorInfo) {
    // INDEX: slice split — first element and tail used; empty segments unreachable
    //        because .split('.') on a non-empty string always yields at least one item
    let Some((head, rest)) = segments.split_first() else {
        node.tensor = Some(tensor);
        return;
    };
    if rest.is_empty() {
        // BORROW: (*head).to_owned() for &&str → String key
        let child = node.children.entry((*head).to_owned()).or_default();
        child.tensor = Some(tensor);
    } else {
        // BORROW: (*head).to_owned() for &&str → String key
        let child = node.children.entry((*head).to_owned()).or_default();
        insert_trie(child, rest, tensor);
    }
}

/// Converts a trie node into a `TreeNode`, collapsing single-child chains.
fn trie_to_tree(segment: String, mut node: TrieNode) -> TreeNode {
    // No children: must be a leaf (or a degenerate empty node — treat as empty branch).
    if node.children.is_empty() {
        if let Some(tensor) = node.tensor {
            // Compute stats before moving out dtype/shape.
            let params = tensor.num_elements();
            let bytes = tensor.byte_len();
            return TreeNode::Leaf(LeafNode {
                name: segment,
                dtype: tensor.dtype,
                shape: tensor.shape,
                params,
                bytes,
            });
        }
        // EXPLICIT: unreachable in well-formed input; fall through to empty branch for safety
        return TreeNode::Branch(BranchNode {
            segment,
            children: Vec::new(),
            total_tensors: 0,
            total_params: 0,
            total_bytes: 0,
        });
    }

    // Single-child collapse: if no own tensor and exactly one child, merge segments.
    if node.tensor.is_none()
        && node.children.len() == 1
        && let Some((child_segment, child)) = node.children.pop_first()
    {
        let merged = format!("{segment}.{child_segment}");
        return trie_to_tree(merged, child);
    }

    // Multi-child branch: recurse into each, compute aggregates.
    //
    // `node.children` is a `BTreeMap<String, _>`, so its default iteration
    // order is lexicographic-by-string ("0", "1", "10", "11", ..., "2", "3",
    // ...) — correct for named siblings, but wrong once a purely-numeric
    // sibling set (transformer block/layer/expert indices) reaches double
    // digits. `try_collapse_range` already re-sorts numerically before
    // checking collapsibility, so a *successful* collapse always displays
    // correctly regardless of this order — but when collapse fails entirely
    // (e.g. a hybrid Mamba/Attention stack whose layer types differ
    // per-index, not just at the edges), the pre-collapse order survives
    // untouched into the rendered tree. Sorting here, once, up front, fixes
    // both paths at the source instead of only the one that happens to
    // re-derive a numeric order today.
    let mut entries: Vec<(String, TrieNode)> = node.children.into_iter().collect();
    if entries
        .iter()
        // BORROW: explicit .as_str() instead of Deref coercion
        .all(|(seg, _)| seg.as_str().parse::<usize>().is_ok())
    {
        entries.sort_by_key(|(seg, _)| {
            // `unwrap_or` never falls through in practice: every entry's
            // segment already parsed successfully per the `all()` check above.
            // BORROW: explicit .as_str() instead of Deref coercion
            seg.as_str().parse::<usize>().unwrap_or(usize::MAX)
        });
    }
    let mut children: Vec<TreeNode> = entries
        .into_iter()
        .map(|(seg, child)| trie_to_tree(seg, child))
        .collect();

    // If this node also carries its own tensor alongside children, surface it as
    // a pseudo-leaf with an empty name (rare in safetensors; kept for correctness).
    if let Some(tensor) = node.tensor {
        // Compute stats before moving out dtype/shape.
        let params = tensor.num_elements();
        let bytes = tensor.byte_len();
        children.insert(
            0,
            TreeNode::Leaf(LeafNode {
                name: String::new(),
                dtype: tensor.dtype,
                shape: tensor.shape,
                params,
                bytes,
            }),
        );
    }

    let total_tensors: usize = children.iter().map(TreeNode::total_tensors).sum();
    let total_params: u64 = children
        .iter()
        .map(TreeNode::total_params)
        .fold(0u64, u64::saturating_add);
    let total_bytes: u64 = children
        .iter()
        .map(TreeNode::total_bytes)
        .fold(0u64, u64::saturating_add);

    TreeNode::Branch(BranchNode {
        segment,
        children,
        total_tensors,
        total_params,
        total_bytes,
    })
}

/// Post-processes a tree in place, collapsing numeric-indexed sibling branches
/// into `Ranged` nodes when their sub-structures match.
fn collapse_ranges(nodes: Vec<TreeNode>) -> Vec<TreeNode> {
    nodes.into_iter().map(collapse_node).collect()
}

fn collapse_node(node: TreeNode) -> TreeNode {
    match node {
        TreeNode::Leaf(_) => node,
        TreeNode::Branch(mut branch) => {
            // Recurse first: child-level collapses before parent-level check.
            branch.children = collapse_ranges(branch.children);
            try_collapse_range(&branch).unwrap_or(TreeNode::Branch(branch))
        }
        TreeNode::Ranged(mut ranged) => {
            // Already ranged — recurse into template anyway for nested structure.
            ranged.template = collapse_ranges(ranged.template);
            TreeNode::Ranged(ranged)
        }
    }
}

/// Maximum number of structurally-different siblings tolerated at each edge of an
/// otherwise-uniform numeric range before [`try_collapse_range`] gives up on
/// collapsing it. `3` matches `DeepSeek-V3`'s `first_k_dense_replace=3` — the
/// motivating case for raising this past the `v0.11.4` value of `1`. Live
/// verification against a real `DeepSeek-V3`-class checkpoint remains
/// impractical (670B+ params, 160+ shards); this value is documented as
/// unverified-but-bounded, the same posture the `v0.11.4` `RWKV` tolerance had
/// before its own live check landed. See
/// `docs/dogfooding-feedbacks/numeric-sibling-collapse-edge-outlier-validation.md`.
const MAX_EDGE_OUTLIERS: usize = 3;

/// Checks whether a branch's children form a collapsible contiguous numeric range
/// `0..N`, tolerating up to [`MAX_EDGE_OUTLIERS`] structurally-different siblings
/// at the front and/or the back before giving up. Real tensor-naming conventions
/// commonly fuse extra state into the first or last few blocks (e.g. `RWKV`
/// folding the input-embedding `LayerNorm` into `blocks.0`, or `DeepSeek-V3`'s
/// `first_k_dense_replace=3` dense layers before the `MoE` layers begin) —
/// without this tolerance, edge outliers defeat collapsing entirely even when
/// every other sibling is identical.
///
/// Returns the branch's replacement node: a bare `Ranged` when every child
/// collapses (`v0.9.6` behavior, unchanged), a `Branch` whose children mix the
/// outlier(s) — rendered individually, in position — with one `Ranged` node for the
/// collapsed majority (`v0.11.4`; the tolerance itself widened from exactly one
/// outlier per edge to up to [`MAX_EDGE_OUTLIERS`] in `v0.12.0`), or `None` if
/// nothing worth collapsing exists, even after tolerating both edges.
///
/// Deliberately does not search for outliers anywhere but the two edges: a middle
/// outlier would mean picking among several disjoint collapsible runs — a
/// materially bigger rendering problem for a shape that does not occur in real
/// tensor-name conventions.
fn try_collapse_range(branch: &BranchNode) -> Option<TreeNode> {
    // Require at least 2 children; a single numeric child isn't a range.
    if branch.children.len() < 2 {
        return None;
    }

    // All children must be Branches with purely numeric segments.
    let mut indexed: Vec<(usize, &BranchNode)> = Vec::with_capacity(branch.children.len());
    for child in &branch.children {
        let TreeNode::Branch(sub) = child else {
            return None;
        };
        // BORROW: explicit .as_str() instead of Deref coercion
        let idx: usize = sub.segment.as_str().parse().ok()?;
        indexed.push((idx, sub));
    }

    // Indices must already be sorted ascending (BTreeMap order) — verify contiguous 0..N.
    indexed.sort_by_key(|(i, _)| *i);
    for (expected, (actual, _)) in indexed.iter().enumerate() {
        if expected != *actual {
            return None;
        }
    }

    let n = indexed.len();
    // Candidates in order of preference (most-collapsed first): ascending total
    // skip (`skip_front + skip_back`), preferring to skip from the front first
    // at equal totals — i.e. ascending `skip_back` as the tiebreak. This
    // exactly reproduces the `v0.11.4` four-case order `(0,0), (1,0), (0,1),
    // (1,1)` when `MAX_EDGE_OUTLIERS == 1`.
    let mut candidates: Vec<(usize, usize)> = (0..=MAX_EDGE_OUTLIERS)
        .flat_map(|skip_front| {
            (0..=MAX_EDGE_OUTLIERS).map(move |skip_back| (skip_front, skip_back))
        })
        .collect();
    candidates.sort_by_key(|&(skip_front, skip_back)| (skip_front + skip_back, skip_back));

    for (skip_front, skip_back) in candidates {
        if skip_front + skip_back >= n {
            continue;
        }
        // INDEX: `skip_front + skip_back < n` just checked, so this range is valid.
        #[allow(clippy::indexing_slicing)]
        let inner = &indexed[skip_front..n - skip_back];
        // A single collapsed instance isn't a range; need at least 2 to group.
        if inner.len() < 2 {
            continue;
        }
        // INDEX: inner.len() >= 2 just checked, so inner[0] and inner[1..] are valid.
        #[allow(clippy::indexing_slicing)]
        let (start_idx, template_branch) = inner[0];
        #[allow(clippy::indexing_slicing)]
        let uniform = inner[1..]
            .iter()
            .all(|(_, other)| branches_structurally_equal(template_branch, other));
        if !uniform {
            continue;
        }

        let count = inner.len();
        // CAST: usize → u64, count is bounded by tensor-name nesting width, never
        // near u64::MAX
        #[allow(clippy::as_conversions)]
        let count_u64 = count as u64;
        let ranged = RangedNode {
            // A partial collapse keeps the parent as a real `Branch` header above
            // it (see below), so the range prints as bare `[1..11]`, no repeated
            // segment. A full collapse has no wrapping `Branch` — the `Ranged`
            // node IS the branch's replacement — so it carries the original
            // segment, unchanged from `v0.9.6`'s `blocks.[0..11]` rendering.
            segment: if skip_front == 0 && skip_back == 0 {
                branch.segment.clone()
            } else {
                String::new()
            },
            range_start: start_idx,
            range_end: start_idx.saturating_add(count).saturating_sub(1),
            template: template_branch.children.clone(),
            // Structurally-equal siblings have identical per-instance totals (same
            // shapes and dtypes imply identical byte_len/params), so multiplying
            // the template's own totals by the instance count is exact, not an
            // approximation.
            total_tensors: template_branch.total_tensors.saturating_mul(count),
            total_params: template_branch.total_params.saturating_mul(count_u64),
            total_bytes: template_branch.total_bytes.saturating_mul(count_u64),
        };

        if skip_front == 0 && skip_back == 0 {
            return Some(TreeNode::Ranged(ranged));
        }

        // Partial collapse: keep the outlier(s) as individual branches, in
        // position, alongside the one collapsed range.
        let mut children =
            Vec::with_capacity(skip_front.saturating_add(1).saturating_add(skip_back));
        // INDEX: `skip_front < n` (checked via `skip_front + skip_back < n` above)
        #[allow(clippy::indexing_slicing)]
        for (_, b) in &indexed[..skip_front] {
            children.push(TreeNode::Branch((*b).clone()));
        }
        children.push(TreeNode::Ranged(ranged));
        // INDEX: `n - skip_back <= n` by construction
        #[allow(clippy::indexing_slicing)]
        for (_, b) in &indexed[n - skip_back..] {
            children.push(TreeNode::Branch((*b).clone()));
        }
        return Some(TreeNode::Branch(BranchNode {
            segment: branch.segment.clone(),
            children,
            // Unchanged: regrouping the same children into outliers + one Ranged
            // node doesn't change which tensors exist under this branch.
            total_tensors: branch.total_tensors,
            total_params: branch.total_params,
            total_bytes: branch.total_bytes,
        }));
    }

    None
}

/// Compares two branches' children for structural equivalence. Ignores the top-level
/// segment (which is the numeric index — different by construction in a range).
fn branches_structurally_equal(a: &BranchNode, b: &BranchNode) -> bool {
    if a.children.len() != b.children.len() {
        return false;
    }
    a.children
        .iter()
        .zip(b.children.iter())
        .all(|(c1, c2)| nodes_structurally_equal(c1, c2))
}

/// Full structural equality including segments and leaf dtype/shape.
fn nodes_structurally_equal(a: &TreeNode, b: &TreeNode) -> bool {
    match (a, b) {
        (TreeNode::Leaf(l1), TreeNode::Leaf(l2)) => {
            l1.name == l2.name && l1.dtype == l2.dtype && l1.shape == l2.shape
        }
        (TreeNode::Branch(b1), TreeNode::Branch(b2)) => {
            b1.segment == b2.segment && branches_structurally_equal(b1, b2)
        }
        (TreeNode::Ranged(r1), TreeNode::Ranged(r2)) => {
            r1.segment == r2.segment
                && r1.range_end == r2.range_end
                && r1.template.len() == r2.template.len()
                && r1
                    .template
                    .iter()
                    .zip(r2.template.iter())
                    .all(|(c1, c2)| nodes_structurally_equal(c1, c2))
        }
        // EXPLICIT: mismatched variants cannot be structurally equal
        _ => false,
    }
}

// --- Human-readable rendering ---

/// Renders a tree forest to stdout using Unicode box-drawing connectors.
fn render_tree(nodes: &[TreeNode]) {
    for line in render_tree_lines(nodes) {
        println!("{line}");
    }
}

/// The lines [`render_tree`] prints, built apart from printing so tests can
/// check the layout.
fn render_tree_lines(nodes: &[TreeNode]) -> Vec<String> {
    let mut lines = Vec::new();
    render_children(nodes, "", &mut lines);
    lines
}

/// Column widths shared by the leaf rows of one sibling group.
struct LeafWidths {
    /// Widest leaf name, in characters.
    name: usize,
    /// Widest dtype, in characters.
    dtype: usize,
    /// Widest shape label (`[2304, 16384]`), in characters.
    shape: usize,
    /// Widest size label (`768.00 MiB`); sizes are right-aligned to it.
    size: usize,
}

/// A leaf's shape as the tree prints it, e.g. `[2304, 16384]`.
fn shape_label(shape: &[usize]) -> String {
    format!("{shape:?}")
}

/// Renders children of a node, aligning the leaf rows of this sibling group.
///
/// Every leaf column is sized from the group's own widest entry: names,
/// dtypes and shapes are padded and sizes right-aligned, so the rows line
/// up. Until v0.12.3 the shape and size columns were not, and a group's
/// sizes were ragged.
fn render_children(children: &[TreeNode], prefix: &str, lines: &mut Vec<String>) {
    let mut widths = LeafWidths {
        name: 0,
        dtype: 0,
        shape: 0,
        size: 0,
    };
    for child in children {
        if let TreeNode::Leaf(l) = child {
            widths.name = widths.name.max(l.name.len());
            widths.dtype = widths.dtype.max(l.dtype.len());
            widths.shape = widths.shape.max(shape_label(&l.shape).len());
            widths.size = widths.size.max(format_size(l.bytes).len());
        }
    }

    for (i, child) in children.iter().enumerate() {
        let is_last = i + 1 == children.len();
        render_node(child, prefix, is_last, &widths, lines);
    }
}

fn render_node(
    node: &TreeNode,
    prefix: &str,
    is_last: bool,
    widths: &LeafWidths,
    lines: &mut Vec<String>,
) {
    let connector = if is_last { "└── " } else { "├── " };
    let indent = if is_last { "    " } else { "│   " };

    match node {
        TreeNode::Leaf(leaf) => {
            // Leaf columns: name, dtype and shape padded, size right-aligned,
            // each to the widest in this sibling group.
            lines.push(format!(
                "  {prefix}{connector}{name:<nw$}  {dtype:<dw$}  {shape:<sw$}  {size:>zw$}",
                name = leaf.name,
                dtype = leaf.dtype,
                shape = shape_label(&leaf.shape),
                size = format_size(leaf.bytes),
                nw = widths.name,
                dw = widths.dtype,
                sw = widths.shape,
                zw = widths.size,
            ));
        }
        TreeNode::Branch(branch) => {
            lines.push(format!(
                "  {prefix}{connector}{seg}.",
                seg = branch.segment.as_str(), // BORROW: explicit .as_str()
            ));
            let new_prefix = format!("{prefix}{indent}");
            render_children(&branch.children, new_prefix.as_str(), lines); // BORROW: explicit .as_str()
        }
        TreeNode::Ranged(ranged) => {
            let count = ranged.range_end - ranged.range_start + 1;
            // An empty segment means this range is nested under its own parent
            // `Branch` header (a partial collapse — see `try_collapse_range`), so
            // the range prints bare (`[1..11]`) instead of repeating the parent's
            // name (`blocks.[1..11]`).
            let range_label = format!(
                "[{start}..{end}]",
                start = ranged.range_start,
                end = ranged.range_end
            );
            if ranged.segment.is_empty() {
                lines.push(format!(
                    "  {prefix}{connector}{range_label}.   (\u{00d7}{count})"
                ));
            } else {
                lines.push(format!(
                    "  {prefix}{connector}{seg}.{range_label}.   (\u{00d7}{count})",
                    seg = ranged.segment.as_str(), // BORROW: explicit .as_str()
                ));
            }
            let new_prefix = format!("{prefix}{indent}");
            render_children(&ranged.template, new_prefix.as_str(), lines); // BORROW: explicit .as_str()
        }
    }
}

// --- JSON rendering ---

/// JSON node: tagged enum mirroring `TreeNode` for serialization.
#[derive(serde::Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TreeJsonNode<'a> {
    Leaf {
        name: &'a str,
        dtype: &'a str,
        shape: &'a [usize],
        params: u64,
        bytes: u64,
    },
    Branch {
        name: &'a str,
        tensors: usize,
        params: u64,
        bytes: u64,
        children: Vec<TreeJsonNode<'a>>,
    },
    Ranged {
        name: &'a str,
        range_start: usize,
        range_end: usize,
        count: usize,
        tensors: usize,
        params: u64,
        bytes: u64,
        template: Vec<TreeJsonNode<'a>>,
    },
}

/// Top-level JSON wrapper for `--tree --json`.
#[derive(serde::Serialize)]
struct TreeJsonOutput<'a> {
    repo_id: &'a str,
    filename: &'a str,
    total_tensors: usize,
    total_params: u64,
    tree: Vec<TreeJsonNode<'a>>,
    /// Files left out of the read, with sizes and reasons; repo-level reads only.
    #[serde(skip_serializing_if = "Option::is_none")]
    left_out: Option<&'a [inspect::LeftOutFile]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_check: Option<serde_json::Value>,
}

fn tree_to_json(nodes: &[TreeNode]) -> Vec<TreeJsonNode<'_>> {
    nodes.iter().map(node_to_json).collect()
}

/// Builds, collapses, and prints a tensor-name tree to stdout.
///
/// `total_tensor_count` and `total_params` are used only for the footer,
/// which [`listing_footer`] builds as every `inspect` listing's is.
fn print_tree_summary(
    tensors: &[inspect::TensorInfo],
    filter: Option<&str>,
    total_tensor_count: usize,
    total_params: u64,
) {
    let forest = collapse_ranges(build_tree(tensors));
    println!();
    render_tree(&forest);

    // Footer: mirror the regular inspect footer conventions.
    let shown: usize = forest.iter().map(TreeNode::total_tensors).sum();
    let shown_params: u64 = forest
        .iter()
        .map(TreeNode::total_params)
        .fold(0u64, u64::saturating_add);
    for line in listing_footer(&ListingCounts {
        shown,
        matched: shown,
        total: total_tensor_count,
        shown_params,
        matched_params: shown_params,
        total_params,
        filter,
        limit: None,
        files: None,
    }) {
        println!("{line}");
    }
}

/// Builds, collapses, and emits the tree as JSON to stdout.
fn print_tree_json(
    repo_id: &str,
    filename: &str,
    tensors: &[inspect::TensorInfo],
    total_tensor_count: usize,
    total_params: u64,
    left_out: Option<&[inspect::LeftOutFile]>,
    gpu_check: Option<serde_json::Value>,
) -> Result<(), FetchError> {
    let forest = collapse_ranges(build_tree(tensors));
    let output = TreeJsonOutput {
        repo_id,
        filename,
        total_tensors: total_tensor_count,
        total_params,
        tree: tree_to_json(&forest),
        left_out,
        gpu_check,
    };
    let serialized = serde_json::to_string_pretty(&output)
        .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?;
    println!("{serialized}");
    Ok(())
}

fn node_to_json(node: &TreeNode) -> TreeJsonNode<'_> {
    match node {
        TreeNode::Leaf(l) => TreeJsonNode::Leaf {
            name: l.name.as_str(),     // BORROW: explicit .as_str()
            dtype: l.dtype.as_str(),   // BORROW: explicit .as_str()
            shape: l.shape.as_slice(), // BORROW: explicit .as_slice()
            params: l.params,
            bytes: l.bytes,
        },
        TreeNode::Branch(b) => TreeJsonNode::Branch {
            name: b.segment.as_str(), // BORROW: explicit .as_str()
            tensors: b.total_tensors,
            params: b.total_params,
            bytes: b.total_bytes,
            children: tree_to_json(&b.children),
        },
        TreeNode::Ranged(r) => {
            let count = r.range_end - r.range_start + 1;
            TreeJsonNode::Ranged {
                name: r.segment.as_str(), // BORROW: explicit .as_str()
                range_start: r.range_start,
                range_end: r.range_end,
                count,
                tensors: r.total_tensors,
                params: r.total_params,
                bytes: r.total_bytes,
                template: tree_to_json(&r.template),
            }
        }
    }
}

// ============================================================================

/// Truncation metadata added to `--json` output when `--limit` cuts the tensor list short.
#[derive(serde::Serialize)]
struct TruncationInfo {
    /// Number of tensors in the `tensors` array (after filter and limit).
    shown: usize,
    /// Total tensors in the file (before any filter or limit).
    total: usize,
}

/// JSON wrapper that adds a top-level `truncated` field when the output was capped by `--limit`.
///
/// The field is omitted entirely when the tensor list is complete, preserving
/// the plain `SafetensorsHeaderInfo` schema for non-truncated output.
///
/// The `gpu_check` field follows the same pattern: present only when
/// `--check-gpu` was passed, omitted otherwise so v0.10.0 consumers see
/// byte-identical output for non-`--check-gpu` invocations.
#[derive(serde::Serialize)]
struct InspectJsonOutput<'a> {
    #[serde(flatten)]
    header: &'a inspect::SafetensorsHeaderInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    truncated: Option<TruncationInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_check: Option<serde_json::Value>,
}

/// Dispatches to the format-specific remote `inspect_*` entry point.
///
/// Used by the plain remote path (no `--cache-headers`). On a
/// `--cache-headers` cache miss, [`inspect_remote_with_cache`] instead calls
/// [`dispatch_inspect_remote_from_reader`], reusing the reader it already
/// opened to probe the etag rather than dispatching here and paying for a
/// second [`HttpRangeReader::open`].
async fn dispatch_inspect_remote(
    repo_id: &str,
    filename: &str,
    revision: Option<&str>,
    token: Option<&str>,
    is_npz: bool,
    is_gguf: bool,
    is_pth: bool,
) -> Result<
    (
        inspect::SafetensorsHeaderInfo,
        inspect::InspectSource,
        Option<RangeStats>,
    ),
    FetchError,
> {
    if is_npz {
        inspect::inspect_npz(repo_id, filename, token, revision).await
    } else if is_gguf {
        inspect::inspect_gguf(repo_id, filename, token, revision).await
    } else if is_pth {
        inspect::inspect_pth(repo_id, filename, token, revision).await
    } else {
        // Reachable only for is_safetensors — the caller already rejected
        // any other extension before reaching here.
        inspect::inspect_safetensors(repo_id, filename, token, revision).await
    }
}

/// Dispatches to the format-specific `inspect_*_from_reader` entry point,
/// parsing `reader` in place rather than opening a fresh one.
///
/// The reader-accepting counterpart to [`dispatch_inspect_remote`] — see
/// its callers' doc comments for why this variant exists.
async fn dispatch_inspect_remote_from_reader(
    reader: HttpRangeReader,
    filename: &str,
    is_npz: bool,
    is_gguf: bool,
    is_pth: bool,
) -> Result<
    (
        inspect::SafetensorsHeaderInfo,
        inspect::InspectSource,
        Option<RangeStats>,
    ),
    FetchError,
> {
    if is_npz {
        inspect::inspect_npz_from_reader(reader, filename).await
    } else if is_gguf {
        inspect::inspect_gguf_from_reader(reader, filename).await
    } else if is_pth {
        inspect::inspect_pth_from_reader(reader, filename).await
    } else {
        // Reachable only for is_safetensors — the caller already rejected
        // any other extension before reaching here.
        inspect::inspect_safetensors_from_reader(reader, filename).await
    }
}

/// Resolves `filename`'s remote header, transparently consulting and
/// populating the on-disk header cache when `cache_headers` is set.
///
/// With `cache_headers` off, or when `filename` already sits in the local
/// hf-hub cache (checked via [`inspect::resolve_cached_path`] — every
/// `inspect_*` entry point prefers a local file over the network, and this
/// path must not be the one place that preference is lost), this is exactly
/// [`dispatch_inspect_remote`]. Otherwise, an entry younger than
/// [`header_cache::TRUST_WINDOW`] is returned at once, with no request and
/// no stats ([`header_cache::find_recent`]). Failing that: probes for the
/// file's current etag first (one extra round trip — the same "2 extra requests" cost
/// `HttpRangeReader::open` already pays internally, paid here up front on
/// *every* call, hit or miss, since
/// the etag is the only way to tell which one this is), checks the header
/// cache keyed on `(repo, revision, filename, etag)`, and on a hit returns
/// the cached header with [`inspect::InspectSource::CachedHeader`] and the
/// probe's own stats, so the `Source:` line states that cost, with no
/// further range requests, and re-saves the entry with a fresh timestamp so
/// it is trusted for another window. On a miss, the already-open reader is handed to
/// [`dispatch_inspect_remote_from_reader`] instead of re-dispatching through
/// [`dispatch_inspect_remote`], which would open a second, redundant
/// [`HttpRangeReader`] over the same file — and the result is written to the
/// cache before returning it, removing the entries it supersedes (an older
/// etag of the same file and revision; see
/// [`header_cache::prune_superseded`]). A cache **write** or prune failure
/// is logged to stderr but never fails the inspect — the header was still
/// fetched successfully; only the opportunistic save didn't stick.
#[allow(clippy::fn_params_excessive_bools, clippy::too_many_arguments)]
async fn inspect_remote_with_cache(
    repo_id: &str,
    filename: &str,
    revision: Option<&str>,
    token: Option<&str>,
    is_npz: bool,
    is_gguf: bool,
    is_pth: bool,
    cache_headers: bool,
) -> Result<
    (
        inspect::SafetensorsHeaderInfo,
        inspect::InspectSource,
        Option<RangeStats>,
    ),
    FetchError,
> {
    let rev = revision.unwrap_or("main");
    if !cache_headers || inspect::resolve_cached_path(repo_id, rev, filename).is_some() {
        // Either the header cache is off, or the file already sits in the
        // local hf-hub cache — every `inspect_*` entry point prefers a
        // local file over the network, and `--cache-headers` must not be
        // the one path that loses that shortcut just because its cache-miss
        // branch needs an already-open reader to probe the etag.
        return dispatch_inspect_remote(
            repo_id, filename, revision, token, is_npz, is_gguf, is_pth,
        )
        .await;
    }

    let cache_dir = cache::hf_cache_dir()?;
    let repo_dir = cache_layout::repo_dir(&cache_dir, repo_id);

    // Inside the trust window an entry is used as is, before any request:
    // what lets repeat runs work through a rate limit, or offline.
    if let Some(entry) = header_cache::find_recent(
        &cache_layout::header_cache_dir(&repo_dir),
        repo_id,
        rev,
        filename,
        header_cache::TRUST_WINDOW,
    )
    .await
    {
        let age = entry.cached_at.elapsed().unwrap_or_default();
        return Ok((
            entry.info,
            inspect::InspectSource::CachedHeader { age },
            None,
        ));
    }

    let reader = HttpRangeReader::open(repo_id, revision, filename, token).await?;
    // BORROW: explicit .to_owned() — the etag is needed both to build the
    // cache-lookup key below and, later, as an owned field in the cache
    // entry written on a miss, while `reader` itself is consumed by
    // `dispatch_inspect_remote_from_reader` on that same miss path.
    let etag = reader.probe_etag().to_owned();

    let cache_path = cache_layout::header_cache_path(&repo_dir, filename, &etag);
    if let Some(mut entry) =
        header_cache::HeaderCacheEntry::load(&cache_path, repo_id, rev, filename, &etag).await
    {
        // The etag probe confirmed the entry, and was this hit's whole cost:
        // report it like any other run's, so the `Source:` line stays a
        // measured figure. Re-saving the entry with a fresh timestamp trusts
        // it for another window; failing to is only a missed shortcut.
        let age = entry.cached_at.elapsed().unwrap_or_default();
        entry.cached_at = std::time::SystemTime::now();
        if let Err(e) = entry.save_atomic(&cache_path).await {
            eprintln!("warning: failed to refresh header cache entry: {e}");
        }
        return Ok((
            entry.info,
            inspect::InspectSource::CachedHeader { age },
            Some(reader.stats()),
        ));
    }

    // Cache miss: reuse the reader already opened above for the etag probe
    // instead of dispatching through `dispatch_inspect_remote`, which would
    // open a second one over the same file.
    let (info, source, stats) =
        dispatch_inspect_remote_from_reader(reader, filename, is_npz, is_gguf, is_pth).await?;

    // BORROW: explicit .to_owned() for &str → owned String fields
    let entry = header_cache::HeaderCacheEntry::new(
        repo_id.to_owned(),
        rev.to_owned(),
        filename.to_owned(),
        etag,
        info.clone(),
    );
    if let Err(e) = entry.save_atomic(&cache_path).await {
        eprintln!("warning: failed to write header cache entry: {e}");
    } else if let Err(e) = header_cache::prune_superseded(
        &cache_layout::header_cache_dir(&repo_dir),
        repo_id,
        rev,
        filename,
        &entry.etag,
    )
    .await
    {
        eprintln!("warning: failed to remove a superseded header cache entry: {e}");
    }

    Ok((info, source, stats))
}

/// Inspects a single `.safetensors` file and prints the result.
// EXPLICIT: composes header fetch, filter/tree/dtypes/limit branching, and
// JSON-vs-table output formatting. Splitting would obscure the inspect mode
// matrix.
#[allow(
    clippy::fn_params_excessive_bools,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn run_inspect_single(
    repo_id: &str,
    filename: &str,
    revision: Option<&str>,
    token: Option<&str>,
    cached: bool,
    cache_headers: bool,
    no_metadata: bool,
    json: bool,
    filter: Option<&str>,
    dtypes: bool,
    group_by: Option<&str>,
    limit: Option<usize>,
    tree: bool,
    check_gpu: Option<u32>,
    context: Option<u32>,
) -> Result<(), FetchError> {
    // Classify extension once. All four formats (.safetensors / .npz since
    // v0.11.0/v0.11.1, .gguf since v0.11.2, .pth since v0.11.4) dispatch
    // remote-or-cached over the same `HttpRangeReader` adapter.
    let ext_lc = Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let is_safetensors = ext_lc.as_deref() == Some("safetensors");
    let is_gguf = ext_lc.as_deref() == Some("gguf");
    let is_npz = ext_lc.as_deref() == Some("npz");
    let is_pth = ext_lc.as_deref() == Some("pth");

    if !is_safetensors && !is_gguf && !is_npz && !is_pth {
        // BORROW: owned String for the error variant field
        let extension = ext_lc.unwrap_or_else(|| "unknown".to_owned());
        return Err(FetchError::UnsupportedInspectFormat {
            filename: filename.to_owned(),
            extension,
        });
    }

    let (mut info, source, range_stats) = if cached {
        let info = if is_gguf {
            inspect::inspect_gguf_cached(repo_id, filename, revision)?
        } else if is_npz {
            inspect::inspect_npz_cached(repo_id, filename, revision)?
        } else if is_pth {
            inspect::inspect_pth_cached(repo_id, filename, revision)?
        } else {
            inspect::inspect_safetensors_cached(repo_id, filename, revision)?
        };
        (info, inspect::InspectSource::Cached, None)
    } else {
        // Reachable only when is_safetensors, is_npz, is_gguf, or is_pth
        // (the unclassified branch returned earlier).
        // BORROW: explicit String::from for Option<&str> → Option<String>
        let token = token.map(String::from);

        let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
            path: PathBuf::from("<runtime>"),
            source: e,
        })?;
        // BORROW: explicit .as_deref() for Option<String> → Option<&str>
        rt.block_on(inspect_remote_with_cache(
            repo_id,
            filename,
            revision,
            token.as_deref(),
            is_npz,
            is_gguf,
            is_pth,
            cache_headers,
        ))?
    };

    // `--check-gpu` uses the unfiltered model totals — fit is a whole-model
    // question, not a per-filtered-tensor question. Capture the model-wide
    // figures BEFORE the filter / limit pass below.
    let gpu_inputs = check_gpu.map(|idx| GpuCheckInputs {
        device_index: idx,
        weight_bytes: gpu_check::sum_tensor_bytes(&info.tensors),
        dtype_label: gpu_check::dominant_dtype_label(&info.tensors),
        total_params: info.total_params(),
        kv: compute_kv_inputs(repo_id, revision, token, cached, context),
    });

    // Apply tensor name filter.
    let total_tensor_count = info.tensors.len();
    let total_params = info.total_params();
    if let Some(pattern) = filter {
        // BORROW: explicit .as_str() instead of Deref coercion
        info.tensors
            .retain(|t| matches_filter(t.name.as_str(), pattern));
    }

    // Apply limit after filter. Track matched counts to report truncation.
    let matched_count = info.tensors.len();
    let matched_params = info.total_params();
    let truncated_by_limit = limit.is_some_and(|n| matched_count > n);
    if let Some(n) = limit {
        info.tensors.truncate(n);
    }

    // Probe the GPU once (after the filter/limit pass so the JSON value built
    // here can be handed directly to the early-return branches below). The
    // probe is a few-millisecond NVML / DXGI / Metal call; no need to skip it for
    // any output mode.
    let gpu_result = gpu_inputs
        .as_ref()
        .map(|i| gpu_check::query_gpu(i.device_index));
    let gpu_check_value = gpu_inputs.as_ref().zip(gpu_result.as_ref()).map(|(i, r)| {
        gpu_check::gpu_check_json(
            r,
            i.weight_bytes,
            i.dtype_label.as_str(),
            i.total_params,
            i.kv.as_ref(),
        )
    });

    // `--tree --json`: hierarchical tree as JSON (distinct schema from plain --json).
    if tree && json {
        return print_tree_json(
            repo_id,
            filename,
            &info.tensors,
            total_tensor_count,
            total_params,
            None,
            gpu_check_value,
        );
    }

    // `--dtypes --json`: compact dtype breakdown as JSON (distinct schema from plain --json).
    if dtypes && json {
        return print_dtype_summary_json(
            &info.tensors,
            total_tensor_count,
            total_params,
            None,
            gpu_check_value,
        );
    }

    // `--group-by --json`: MATCHED/OTHER rollup as JSON (distinct schema from plain --json).
    if let Some(pattern) = group_by
        && json
    {
        let matcher = compile_group_by_pattern(pattern)?;
        let rollup = compute_group_by_rollup(&info.tensors, &matcher);
        return print_group_by_summary_json(pattern, &rollup, None, gpu_check_value);
    }

    if json {
        // `truncated` is `None` when the list is complete, which `skip_serializing_if`
        // suppresses — so non-truncated output is schema-identical to v0.9.5.
        let wrapped = InspectJsonOutput {
            header: &info,
            truncated: truncated_by_limit.then_some(TruncationInfo {
                shown: info.tensors.len(),
                total: total_tensor_count,
            }),
            gpu_check: gpu_check_value,
        };
        let output = serde_json::to_string_pretty(&wrapped)
            .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?;
        println!("{output}");
        return Ok(());
    }

    // Human-readable output. Every remote format on the `HttpRangeReader`
    // substrate (NPZ since v0.11.0, safetensors since v0.11.1, GGUF since
    // v0.11.2, PTH since v0.11.4) reports honest transfer stats — the
    // on-screen proof that the inspect read metadata, not weights.
    // `(Remote, None)` is unreachable today (every remote path now returns
    // `Some(stats)`) but stays in the match because the type doesn't
    // statically rule it out; the fallback avoids asserting a specific,
    // possibly-wrong request count.
    let source_label = match (source, range_stats) {
        (inspect::InspectSource::Cached, _) => "cached".to_owned(),
        (inspect::InspectSource::Remote, Some(stats)) => format!(
            "remote ({} range requests, {} fetched)",
            stats.requests,
            format_size(stats.bytes_fetched)
        ),
        // Unreachable via any current call path (see comment above); a
        // generic label beats guessing at a request count.
        (inspect::InspectSource::Remote, None) => "remote".to_owned(),
        (inspect::InspectSource::CachedHeader { age }, Some(stats)) => format!(
            "cached header (age: {}, {} {} to check it is current)",
            format_short_age(age),
            stats.requests,
            pluralize(
                usize::try_from(stats.requests).unwrap_or(usize::MAX),
                "request",
                "requests"
            ),
        ),
        // An entry inside the header cache's trust window: no request made.
        (inspect::InspectSource::CachedHeader { age }, None) => {
            format!(
                "cached header (age: {}, not rechecked)",
                format_short_age(age)
            )
        }
        _ => "unknown".to_owned(),
    };
    println!("  Repo:     {repo_id}");
    println!("  File:     {filename}");
    println!("  Source:   {source_label}");

    println!(
        "  {}",
        format_header_line(
            info.header_size,
            info.file_size,
            is_gguf || is_npz || is_pth
        )
    );

    // v0.10.3 Phase C: surface quantization scheme + dequantised-size
    // estimate when present. Empty for unquantized safetensors and all
    // non-safetensors formats; the absence communicates full precision.
    for line in format_quant_lines(info.quant_info.as_ref()) {
        println!("  {line}");
    }

    if !no_metadata && let Some(ref meta) = info.metadata {
        for line in format_metadata_lines(meta) {
            println!("  {line}");
        }
    }

    // Hierarchical tree mode.
    if tree {
        print_tree_summary(&info.tensors, filter, total_tensor_count, total_params);
        maybe_print_gpu_check(gpu_inputs.as_ref(), gpu_result.as_ref());
        return Ok(());
    }

    // Per-dtype summary mode.
    if dtypes {
        print_dtype_summary(&info.tensors, filter, total_tensor_count, total_params);
        maybe_print_gpu_check(gpu_inputs.as_ref(), gpu_result.as_ref());
        return Ok(());
    }

    // Name-pattern rollup mode.
    if let Some(pattern) = group_by {
        let matcher = compile_group_by_pattern(pattern)?;
        let rollup = compute_group_by_rollup(&info.tensors, &matcher);
        print_group_by_summary(pattern, &rollup);
        maybe_print_gpu_check(gpu_inputs.as_ref(), gpu_result.as_ref());
        return Ok(());
    }

    // Compute dynamic column widths from the actual data.
    let nw = info
        .tensors
        .iter()
        .map(|t| t.name.len())
        .max()
        .unwrap_or(6)
        .max(6); // floor: "Tensor".len()
    let shape_strs: Vec<String> = info
        .tensors
        .iter()
        .map(|t| format!("{:?}", t.shape))
        .collect();
    let sw = shape_strs.iter().map(String::len).max().unwrap_or(5).max(5); // floor: "Shape".len()
    let row_width = nw + 2 + 8 + sw + 2 + 10 + 2 + 10;

    println!();
    println!(
        "  {:<nw$} {:<8} {:<sw$} {:>10} {:>10}",
        "Tensor", "Dtype", "Shape", "Size", "Params",
    );

    for (t, shape_str) in info.tensors.iter().zip(shape_strs.iter()) {
        let size_str = format_size(t.byte_len());
        let params_str = inspect::format_params(t.num_elements());
        println!(
            "  {:<nw$} {:<8} {:<sw$} {:>10} {:>10}",
            t.name, t.dtype, shape_str, size_str, params_str,
        );
    }

    println!("  {}", "\u{2500}".repeat(row_width));
    for line in listing_footer(&ListingCounts {
        shown: info.tensors.len(),
        matched: matched_count,
        total: total_tensor_count,
        shown_params: info.total_params(),
        matched_params,
        total_params,
        filter,
        limit: limit.filter(|_| truncated_by_limit),
        files: None,
    }) {
        println!("{line}");
    }

    maybe_print_gpu_check(gpu_inputs.as_ref(), gpu_result.as_ref());
    Ok(())
}

/// What an `inspect` tensor listing showed, for its footer.
struct ListingCounts<'a> {
    /// Tensors listed.
    shown: usize,
    /// Tensors matching the filter; equal to `total` without one.
    matched: usize,
    /// Tensors in the whole file or repo.
    total: usize,
    /// Parameters across the listed tensors.
    shown_params: u64,
    /// Parameters across the tensors matching the filter.
    matched_params: u64,
    /// Parameters across all tensors.
    total_params: u64,
    /// The `--filter` pattern, if any.
    filter: Option<&'a str>,
    /// The `--limit`, only when it cut the listing short.
    limit: Option<usize>,
    /// How many files the listing spans, for the multi-file summary.
    files: Option<usize>,
}

/// The footer lines of an `inspect` tensor listing.
///
/// Unfiltered and untruncated, it is one line (`291 tensors, 8.25B params`).
/// Otherwise it is the labelled two-line form v0.10.2 adopted for the
/// single-file listing (Gap 6 of the anamnesis Phase 5 dogfooding report),
/// `Showing 6 of 112 tensors matching filter "gate_proj" (898 tensors total,
/// limit: 6).` then `Param counts: …`, which names every number instead of
/// leaving the reader to map `6/112/898` back to shown, matching and total.
/// Every listing prints its footer through here (single file, multi-shard
/// table, `--tree`, multi-file summary): until v0.12.3 the last three still
/// printed the slash form the single-file listing had dropped.
fn listing_footer(c: &ListingCounts<'_>) -> Vec<String> {
    let params = inspect::format_params;
    let files = c.files.map(|n| (n, if n == 1 { "file" } else { "files" }));
    match (c.filter, c.limit) {
        (None, None) => {
            let label = if c.shown == 1 { "tensor" } else { "tensors" };
            let prefix = files.map_or_else(String::new, |(n, l)| format!("{n} {l}, "));
            vec![format!(
                "  {prefix}{} {label}, {} params",
                c.shown,
                params(c.shown_params)
            )]
        }
        (Some(pattern), None) => {
            let scope = files.map_or_else(String::new, |(n, l)| format!(" (in {n} {l})"));
            vec![
                format!(
                    "  Showing {} of {} tensors matching filter {pattern:?}{scope}.",
                    c.shown, c.total
                ),
                format!(
                    "  Param counts: {} matching filter, {} total.",
                    params(c.shown_params),
                    params(c.total_params)
                ),
            ]
        }
        (None, Some(limit)) => vec![
            format!(
                "  Showing {} of {} tensors (limit: {limit}).",
                c.shown, c.total
            ),
            format!(
                "  Param counts: {} shown, {} total.",
                params(c.shown_params),
                params(c.total_params)
            ),
        ],
        (Some(pattern), Some(limit)) => vec![
            format!(
                "  Showing {} of {} tensors matching filter {pattern:?} ({} tensors total, limit: {limit}).",
                c.shown, c.matched, c.total
            ),
            format!(
                "  Param counts: {} shown, {} matching filter, {} total.",
                params(c.shown_params),
                params(c.matched_params),
                params(c.total_params)
            ),
        ],
    }
}

/// Model-side inputs for one `--check-gpu` invocation, captured **before** the
/// `--filter` / `--limit` pass so the verdict reflects the whole-model totals.
///
/// Travels in lockstep with a single [`gpu_check::GpuCheckResult`] from
/// [`gpu_check::query_gpu`]; the pair drives both the text renderer
/// ([`maybe_print_gpu_check`]) and the JSON renderer ([`gpu_check::gpu_check_json`]).
struct GpuCheckInputs {
    /// Zero-based device index the user passed via `--check-gpu N` (default 0).
    device_index: u32,
    /// Sum of tensor byte-lens across every tensor in the model (unfiltered).
    weight_bytes: u64,
    /// Display label for the `Model weights:` line — single dtype or
    /// `"<dominant> + others"`. See [`gpu_check::dominant_dtype_label`].
    dtype_label: String,
    /// Total parameter count across every tensor in the model (unfiltered).
    total_params: u64,
    /// KV-cache budget from `--context N`, or `None` when not requested.
    kv: Option<gpu_check::KvComputed>,
}

/// Renders the `--check-gpu` verdict block when both inputs are present.
///
/// `inputs` and `probe` are paired at construction in the callers — they are
/// always either both `Some` or both `None`. The two-`Option` signature is
/// preserved (rather than collapsed into one) so the caller can hold each
/// half by reference without an extra borrow dance through a wrapper struct.
fn maybe_print_gpu_check(
    inputs: Option<&GpuCheckInputs>,
    probe: Option<&gpu_check::GpuCheckResult>,
) {
    if let (Some(i), Some(result)) = (inputs, probe) {
        gpu_check::print_gpu_check(
            result,
            i.weight_bytes,
            i.dtype_label.as_str(),
            i.total_params,
            i.kv.as_ref(),
        );
    }
}

/// Display label for the KV-cache element dtype shown on the `KV cache` line.
///
/// Derived from the model's `config.json` `torch_dtype`; defaults to `"BF16"`
/// for unknown / absent dtypes, matching [`inspect::torch_dtype_bytes`]'s
/// 2-byte default.
fn torch_dtype_label(torch_dtype: Option<&str>) -> &'static str {
    match torch_dtype {
        Some("float16") => "FP16",
        Some("float32" | "float") => "FP32",
        Some("float8_e4m3fn" | "float8_e5m2") => "FP8",
        // bfloat16 and any unknown or absent dtype.
        _ => "BF16",
    }
}

/// Fetches a model's `config.json` for KV budgeting — cache-only under
/// `--cached`, else cache-first with an HTTP fallback.
///
/// Best-effort: returns `None` on any miss or error (the caller renders an
/// "unavailable" KV line). KV budgeting never fails the inspect command.
fn fetch_model_config_for_inspect(
    repo_id: &str,
    revision: Option<&str>,
    token: Option<&str>,
    cached: bool,
) -> Option<inspect::ModelConfig> {
    if cached {
        return inspect::fetch_model_config_cached(repo_id, revision)
            .ok()
            .flatten();
    }
    let rt = tokio::runtime::Runtime::new().ok()?;
    rt.block_on(inspect::fetch_model_config(repo_id, token, revision))
        .ok()
        .flatten()
}

/// Builds the KV-cache verdict bundle for `--check-gpu --context N`.
///
/// Returns `None` when `--context` was not requested. When it was, always
/// returns `Some`: an unreadable or dimension-less `config.json` yields an
/// [`gpu_check::KvCachePath::Unavailable`] bundle so the verdict can say so
/// without gating the command.
fn compute_kv_inputs(
    repo_id: &str,
    revision: Option<&str>,
    token: Option<&str>,
    cached: bool,
    context: Option<u32>,
) -> Option<gpu_check::KvComputed> {
    let ctx = context?;

    let Some(cfg) = fetch_model_config_for_inspect(repo_id, revision, token, cached) else {
        return Some(gpu_check::KvComputed {
            context: ctx,
            elem_bytes: 0,
            dtype_label: String::new(),
            bytes: None,
            path: gpu_check::KvCachePath::Unavailable {
                reason: "no config.json in repo",
            },
        });
    };

    // BORROW: explicit .as_deref() for Option<String> → Option<&str>
    let elem_bytes = inspect::torch_dtype_bytes(cfg.torch_dtype.as_deref());
    // BORROW: explicit .as_deref()/.to_owned() for the dtype display label
    let dtype_label = torch_dtype_label(cfg.torch_dtype.as_deref()).to_owned();
    let (bytes, path) = gpu_check::kv_cache_bytes(&cfg, u64::from(ctx), elem_bytes);

    Some(gpu_check::KvComputed {
        context: ctx,
        elem_bytes,
        dtype_label,
        bytes,
        path,
    })
}

/// Inspects all `.safetensors` files in a repository (summary or per-file).
///
/// When any of `dtypes`, `limit`, or `tree` is set, the shard-index fast path
/// is bypassed and every shard's header is fetched so the per-tensor data
/// can be flattened across shards and rolled up by the existing
/// `--dtypes` / `--tree` / per-tensor renderers — see
/// [`run_inspect_repo_aggregated`].
// EXPLICIT: linear cache-vs-network branching and shard-index fast path,
// followed by a flatten-and-render fallthrough. Splitting hides the
// aggregation gate.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn run_inspect_repo(
    repo_id: &str,
    revision: Option<&str>,
    variant: Option<&str>,
    token: Option<&str>,
    cached: bool,
    json: bool,
    filter: Option<&str>,
    dtypes: bool,
    group_by: Option<&str>,
    limit: Option<usize>,
    tree: bool,
    check_gpu: Option<u32>,
    context: Option<u32>,
) -> Result<(), FetchError> {
    // When the user asked for tensor-level aggregation, every shard's header
    // must be read; the shard-index file alone has no dtype or shape data.
    // `--check-gpu` also needs per-tensor data to sum weight bytes precisely
    // across shards, so it forces the aggregation path too.
    let needs_aggregation =
        dtypes || group_by.is_some() || tree || limit.is_some() || check_gpu.is_some();

    // The shard-index fast path renders a per-file rollup straight from
    // `model.safetensors.index.json` with no header reads, but it is
    // human-only — `print_shard_index_summary` takes no `json` flag. So
    // `--json` must bypass it and fall through to the header-reading
    // `print_multi_file_json`, which emits real per-tensor JSON. (v0.10.6
    // Symptom 2: `--json` was previously ignored on this path for sharded
    // repos, silently printing the human rollup instead.)
    // The root index names the plain weights, so `--variant` bypasses it too.
    let use_shard_fast_path = !needs_aggregation && !json && variant.is_none();
    let config = repo_read_config(revision, token, variant)?;

    // KV bundle for `--context` (None when not requested, so no I/O on the
    // non-aggregation fast paths). Computed once and shared by both the cached
    // and network aggregation paths below.
    let kv = compute_kv_inputs(repo_id, revision, token, cached, context);

    if cached {
        // Cache-only: try shard index first, then walk snapshot.
        if use_shard_fast_path
            && !is_cached_file(repo_id, revision, "model_index.json")
            && let Some(index) = inspect::fetch_shard_index_cached(repo_id, revision)?
        {
            print_shard_index_summary(repo_id, &index, filter);
            print_adapter_config_if_present(repo_id, revision, None, true, json);
            return Ok(());
        }

        let detailed =
            inspect::inspect_repo_safetensors_cached_detailed_with_config(repo_id, &config)?;
        print_selection_notes(None, &detailed);
        let results = detailed.shards;
        if results.is_empty() {
            println!("No cached .safetensors files found for {repo_id}.");
            println!("Hint: use `hf-fm list-files {repo_id}` to see available file types");
            return Ok(());
        }

        if needs_aggregation {
            run_inspect_repo_aggregated(
                repo_id,
                &results,
                &detailed.left_out,
                json,
                filter,
                dtypes,
                group_by,
                limit,
                tree,
                check_gpu,
                kv.as_ref(),
            )?;
            print_adapter_config_if_present(repo_id, revision, None, true, json);
            return Ok(());
        }

        if json {
            print_multi_file_json(&results, filter)?;
            print_adapter_config_if_present(repo_id, revision, None, true, true);
            return Ok(());
        }

        print_multi_file_summary(repo_id, "cached", &results, filter);
        print_adapter_config_if_present(repo_id, revision, None, true, false);
        return Ok(());
    }

    // Network-enabled: try shard index first, then full inspection.
    // BORROW: explicit String::from for Option<&str> → Option<String>
    let token = token.map(String::from);

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    if use_shard_fast_path {
        // BORROW: explicit .as_deref() for Option<String> → Option<&str>
        let shard_index = rt.block_on(inspect::fetch_shard_index(
            repo_id,
            token.as_deref(),
            revision,
        ))?;

        // BORROW: explicit .as_deref() for Option<String> → Option<&str>
        if let Some(index) = shard_index
            && !rt.block_on(has_model_index(repo_id, revision, token.as_deref()))
        {
            print_shard_index_summary(repo_id, &index, filter);
            print_adapter_config_if_present(repo_id, revision, token.as_deref(), false, json);
            return Ok(());
        }
    }

    let detailed = rt.block_on(inspect::inspect_repo_safetensors_detailed_with_config(
        repo_id, &config,
    ))?;
    print_selection_notes(None, &detailed);
    let results = detailed.shards;

    if results.is_empty() {
        println!("No .safetensors files found in {repo_id}.");
        println!("Hint: use `hf-fm list-files {repo_id}` to see available file types");
        return Ok(());
    }

    // Compute the repo-level Source label from the per-file provenance before
    // `results` is consumed by the map below. The network path resolves each
    // file cache-first, so a partially-cached repo genuinely mixes the two.
    let sources: Vec<inspect::InspectSource> = results.iter().map(|(_, _, s)| *s).collect();
    let source_label = multi_file_source_label(&sources);

    let mapped: Vec<(String, inspect::SafetensorsHeaderInfo)> = results
        .into_iter()
        .map(|(name, info, _source)| (name, info))
        .collect();

    if needs_aggregation {
        run_inspect_repo_aggregated(
            repo_id,
            &mapped,
            &detailed.left_out,
            json,
            filter,
            dtypes,
            group_by,
            limit,
            tree,
            check_gpu,
            kv.as_ref(),
        )?;
        print_adapter_config_if_present(repo_id, revision, token.as_deref(), false, json);
        return Ok(());
    }

    if json {
        print_multi_file_json(&mapped, filter)?;
        print_adapter_config_if_present(repo_id, revision, token.as_deref(), false, true);
        return Ok(());
    }

    // BORROW: explicit .as_str() instead of Deref coercion
    print_multi_file_summary(repo_id, source_label.as_str(), &mapped, filter);
    print_adapter_config_if_present(repo_id, revision, token.as_deref(), false, false);
    Ok(())
}

/// Whether `filename` is in the local cache for this revision.
fn is_cached_file(repo_id: &str, revision: Option<&str>, filename: &str) -> bool {
    inspect::resolve_cached_path(repo_id, revision.unwrap_or("main"), filename).is_some()
}

/// Whether a repo with a root shard index has a `model_index.json` too: that
/// index names one component's shards, not the whole pipeline (the
/// `nvidia/Cosmos3` repos).
///
/// When the shard index came from the cache, the cache answers, so a cached
/// repo is still summarised without a request. A listing that fails answers
/// no, for the index is already in hand.
async fn has_model_index(repo_id: &str, revision: Option<&str>, token: Option<&str>) -> bool {
    const NAME: &str = "model_index.json";
    if is_cached_file(repo_id, revision, NAME) {
        return true;
    }
    if is_cached_file(repo_id, revision, "model.safetensors.index.json") {
        return false;
    }
    let Ok(client) = hf_fetch_model::build_client(token) else {
        return false;
    };
    repo::list_repo_files_with_metadata(repo_id, token, revision, &client)
        .await
        .is_ok_and(|files| files.iter().any(|f| f.filename == NAME))
}

/// Flattens tensors across every shard of a sharded repo and dispatches to
/// the existing `--dtypes` / `--tree` / per-tensor renderers.
///
/// Reused by both the cached and the network paths in [`run_inspect_repo`].
/// `--filter` is applied first (per-tensor name match), then `--limit`
/// truncates the resulting flat list. `total_*` counters reflect the
/// pre-filter, pre-limit totals so footers can show
/// `shown/total` ratios consistent with the single-file inspect.
// EXPLICIT: branches mirror `run_inspect_single`'s mode matrix
// (`tree+json`, `dtypes+json`, `group-by+json`, plain `--json`, `tree`,
// `dtypes`, `group-by`, per-tensor table). Splitting would obscure the parity.
#[allow(
    clippy::fn_params_excessive_bools,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn run_inspect_repo_aggregated(
    repo_id: &str,
    results: &[(String, inspect::SafetensorsHeaderInfo)],
    left_out: &[inspect::LeftOutFile],
    json: bool,
    filter: Option<&str>,
    dtypes: bool,
    group_by: Option<&str>,
    limit: Option<usize>,
    tree: bool,
    check_gpu: Option<u32>,
    kv: Option<&gpu_check::KvComputed>,
) -> Result<(), FetchError> {
    // Flatten tensors across all shards. `(filename, &TensorInfo)` lets the
    // table renderer attribute each tensor to its source shard.
    let mut flat: Vec<(&str, &inspect::TensorInfo)> = Vec::new();
    for (file, info) in results {
        for t in &info.tensors {
            // BORROW: explicit .as_str() for owned String → &str
            flat.push((file.as_str(), t));
        }
    }

    let total_tensor_count = flat.len();
    let total_params: u64 = flat
        .iter()
        .map(|(_, t)| t.num_elements())
        .fold(0u64, u64::saturating_add);

    // Capture `--check-gpu` inputs BEFORE the filter / limit pass so the
    // verdict reflects the whole model. `gpu_check::{sum_tensor_bytes,
    // dominant_dtype_label}` take `&[TensorInfo]`, so we materialize an
    // owned vec once from the unfiltered `flat` slice; the heavier
    // post-filter table path below builds its own owned vec separately,
    // which we accept rather than deduplicate because `--check-gpu` is
    // opt-in and only costs a single linear clone when it is set.
    let gpu_inputs = check_gpu.map(|idx| {
        let owned_unfiltered: Vec<inspect::TensorInfo> =
            flat.iter().map(|(_, t)| (*t).clone()).collect();
        GpuCheckInputs {
            device_index: idx,
            weight_bytes: gpu_check::sum_tensor_bytes(&owned_unfiltered),
            dtype_label: gpu_check::dominant_dtype_label(&owned_unfiltered),
            total_params,
            kv: kv.cloned(),
        }
    });

    if let Some(pattern) = filter {
        // BORROW: explicit .as_str() instead of Deref coercion
        flat.retain(|(_, t)| matches_filter(t.name.as_str(), pattern));
    }

    let matched_count = flat.len();
    let matched_params: u64 = flat
        .iter()
        .map(|(_, t)| t.num_elements())
        .fold(0u64, u64::saturating_add);

    let truncated_by_limit = limit.is_some_and(|n| matched_count > n);
    if let Some(n) = limit {
        flat.truncate(n);
    }

    // BORROW: explicit .clone() to materialize owned TensorInfo for
    // renderers that take `&[TensorInfo]` rather than `&[&TensorInfo]`.
    let mut tensors_owned: Vec<inspect::TensorInfo> =
        flat.iter().map(|(_, t)| (*t).clone()).collect();

    // A tree holds one tensor per name, so names used twice get the place
    // they come from in front; otherwise one would replace the other.
    if tree {
        let folders = folders_sharing_names(results);
        let files = files_sharing_names(results);
        for ((file, _), t) in flat.iter().zip(&mut tensors_owned) {
            let folder = folder_of(file);
            if files.contains(*file) {
                // BORROW: explicit .as_str() instead of Deref coercion
                t.name = placed_name(file, t.name.as_str());
            } else if folders.contains(folder) {
                // BORROW: explicit .as_str() instead of Deref coercion
                t.name = placed_name(folder, t.name.as_str());
            }
        }
    }

    let gpu_result = gpu_inputs
        .as_ref()
        .map(|i| gpu_check::query_gpu(i.device_index));
    let gpu_check_value = gpu_inputs.as_ref().zip(gpu_result.as_ref()).map(|(i, r)| {
        gpu_check::gpu_check_json(
            r,
            i.weight_bytes,
            i.dtype_label.as_str(),
            i.total_params,
            i.kv.as_ref(),
        )
    });

    // `--tree --json`: tagged-enum tree schema (matches run_inspect_single).
    if tree && json {
        return print_tree_json(
            repo_id,
            "<all shards>",
            &tensors_owned,
            total_tensor_count,
            total_params,
            Some(left_out),
            gpu_check_value,
        );
    }

    // `--dtypes --json`: compact dtype breakdown.
    if dtypes && json {
        return print_dtype_summary_json(
            &tensors_owned,
            total_tensor_count,
            total_params,
            Some(left_out),
            gpu_check_value,
        );
    }

    // `--group-by --json`: MATCHED/OTHER rollup, aggregated across shards.
    if let Some(pattern) = group_by
        && json
    {
        let matcher = compile_group_by_pattern(pattern)?;
        let rollup = compute_group_by_rollup(&tensors_owned, &matcher);
        return print_group_by_summary_json(pattern, &rollup, Some(left_out), gpu_check_value);
    }

    // Plain `--json` at the repo level on the aggregation path (forced by
    // `--check-gpu` when neither `--tree` nor `--dtypes` is set). Emits a
    // wrapped object so the verdict can ride along — distinct from the
    // unwrapped `Vec<(name, info)>` schema used by the non-aggregation
    // fast-path. The schema variation is gated by `--check-gpu`: without
    // it, `run_inspect_repo` takes the non-aggregation path and returns
    // the historical array.
    if json {
        return print_multi_file_json_with_gpu_check(results, filter, left_out, gpu_check_value);
    }

    // `--check-gpu` alone (or with `--filter`, no `--tree` / `--dtypes` /
    // `--limit`) forces this aggregation path just to sum weight bytes
    // precisely, but the user never asked for per-tensor detail. Without
    // this branch the code fell through to the full `print_multi_shard_table`
    // dump below — for a many-shard MoE checkpoint (tens of thousands of
    // tensors) that is thousands of lines of noise before the four-line
    // verdict. `--limit` is excluded here because `print_multi_file_summary`
    // has no truncation support; that combination keeps using the table
    // below, exactly as it already did without `--check-gpu`. This mirrors
    // the non-aggregation bare/`--filter`-only path's `print_multi_file_summary`
    // call ([`run_inspect_repo`]) — `--check-gpu`'s presence no longer changes
    // which rollup shape the rest of the flags produce.
    if !tree && !dtypes && group_by.is_none() && limit.is_none() {
        let n_shards = results.len();
        let shard_label = if n_shards == 1 { "shard" } else { "shards" };
        print_multi_file_summary(
            repo_id,
            &format!("aggregated across {n_shards} {shard_label}"),
            results,
            filter,
        );
        maybe_print_gpu_check(gpu_inputs.as_ref(), gpu_result.as_ref());
        return Ok(());
    }

    // Header — same shape as the per-file inspect.
    println!("  Repo:   {repo_id}");
    let n_shards = results.len();
    let shard_label = if n_shards == 1 { "shard" } else { "shards" };
    println!("  Source: aggregated across {n_shards} {shard_label}");

    // `--tree`: hierarchical view, aggregated across shards.
    if tree {
        print_tree_summary(&tensors_owned, filter, total_tensor_count, total_params);
        maybe_print_gpu_check(gpu_inputs.as_ref(), gpu_result.as_ref());
        return Ok(());
    }

    // `--dtypes`: per-dtype histogram, aggregated across shards.
    if dtypes {
        print_dtype_summary(&tensors_owned, filter, total_tensor_count, total_params);
        maybe_print_gpu_check(gpu_inputs.as_ref(), gpu_result.as_ref());
        return Ok(());
    }

    // `--group-by`: MATCHED/OTHER rollup, aggregated across shards.
    if let Some(pattern) = group_by {
        let matcher = compile_group_by_pattern(pattern)?;
        let rollup = compute_group_by_rollup(&tensors_owned, &matcher);
        print_group_by_summary(pattern, &rollup);
        maybe_print_gpu_check(gpu_inputs.as_ref(), gpu_result.as_ref());
        return Ok(());
    }

    // Bare `--limit` (and any combination of `--filter` + `--limit`):
    // flat tensor table with a `Shard` column so the user knows which
    // file each tensor came from.
    for line in multi_shard_table_lines(
        &flat,
        filter,
        limit,
        truncated_by_limit,
        total_tensor_count,
        matched_count,
        total_params,
        matched_params,
    ) {
        println!("{line}");
    }

    maybe_print_gpu_check(gpu_inputs.as_ref(), gpu_result.as_ref());
    Ok(())
}

/// The flat tensor table for multi-shard inspect when `--limit` is set (and
/// neither `--dtypes` nor `--tree` was selected), as lines to print. Adds a
/// `Shard` column vs. the single-file table so the user can see provenance.
#[allow(clippy::too_many_arguments)]
fn multi_shard_table_lines(
    flat: &[(&str, &inspect::TensorInfo)],
    filter: Option<&str>,
    limit: Option<usize>,
    truncated_by_limit: bool,
    total_tensor_count: usize,
    matched_count: usize,
    total_params: u64,
    matched_params: u64,
) -> Vec<String> {
    // Dynamic column widths.
    let nw = flat
        .iter()
        .map(|(_, t)| t.name.len())
        .max()
        .unwrap_or(6)
        .max(6); // floor: "Tensor".len()
    let shape_strs: Vec<String> = flat.iter().map(|(_, t)| format!("{:?}", t.shape)).collect();
    let sw = shape_strs.iter().map(String::len).max().unwrap_or(5).max(5); // floor: "Shape".len()
    let fw = flat
        .iter()
        .map(|(file, _)| file.len())
        .max()
        .unwrap_or(5)
        .max(5); // floor: "Shard".len()
    let row_width = nw + 2 + 8 + 2 + sw + 2 + 10 + 2 + 10 + 2 + fw;

    // The `Shard` column is last and left-aligned, so it takes no padding:
    // until v0.12.3 it did, and the header row ended in trailing spaces.
    let mut lines = vec![
        String::new(),
        format!(
            "  {:<nw$} {:<8} {:<sw$} {:>10} {:>10}  {}",
            "Tensor", "Dtype", "Shape", "Size", "Params", "Shard",
        ),
    ];

    for ((file, t), shape_str) in flat.iter().zip(shape_strs.iter()) {
        let size_str = format_size(t.byte_len());
        let params_str = inspect::format_params(t.num_elements());
        lines.push(format!(
            "  {:<nw$} {:<8} {:<sw$} {:>10} {:>10}  {}",
            t.name, t.dtype, shape_str, size_str, params_str, file,
        ));
    }

    lines.push(format!("  {}", "\u{2500}".repeat(row_width)));

    lines.extend(listing_footer(&ListingCounts {
        shown: flat.len(),
        matched: matched_count,
        total: total_tensor_count,
        shown_params: flat
            .iter()
            .map(|(_, t)| t.num_elements())
            .fold(0u64, u64::saturating_add),
        matched_params,
        total_params,
        filter,
        limit: limit.filter(|_| truncated_by_limit),
        files: None,
    }));
    lines
}

/// Prints adapter configuration if `adapter_config.json` is found in the repository.
///
/// Silently returns if the file does not exist or cannot be fetched.
fn print_adapter_config_if_present(
    repo_id: &str,
    revision: Option<&str>,
    token: Option<&str>,
    cached: bool,
    json: bool,
) {
    let result = if cached {
        inspect::fetch_adapter_config_cached(repo_id, revision)
    } else {
        let Ok(rt) = tokio::runtime::Runtime::new() else {
            return;
        };
        rt.block_on(inspect::fetch_adapter_config(repo_id, token, revision))
    };

    let Ok(Some(config)) = result else { return };

    if json {
        if let Ok(output) = serde_json::to_string_pretty(&config) {
            println!("{output}");
        }
        return;
    }

    println!();
    println!("  Adapter config:");
    if let Some(ref peft_type) = config.peft_type {
        println!("    PEFT type:       {peft_type}");
    }
    if let Some(ref base) = config.base_model_name_or_path {
        println!("    Base model:      {base}");
    }
    if let Some(r) = config.r {
        println!("    Rank (r):        {r}");
    }
    if let Some(alpha) = config.lora_alpha {
        println!("    LoRA alpha:      {alpha}");
    }
    if let Some(ref task) = config.task_type {
        println!("    Task type:       {task}");
    }
    if !config.target_modules.is_empty() {
        println!("    Target modules:  {}", config.target_modules.join(", "));
    }
}

/// One row of a `--dtypes` summary.
#[derive(serde::Serialize)]
struct DtypeGroup<'a> {
    dtype: &'a str,
    tensors: usize,
    params: u64,
    bytes: u64,
}

/// JSON shape emitted by `inspect --dtypes --json`.
///
/// `total_tensors` and `total_params` always reflect the whole file, before any
/// filter. Summing the `dtypes` array gives the filtered totals.
#[derive(serde::Serialize)]
struct DtypeSummaryJson<'a> {
    dtypes: Vec<DtypeGroup<'a>>,
    total_tensors: usize,
    total_params: u64,
    /// Files left out of the read, with sizes and reasons; repo-level reads only.
    #[serde(skip_serializing_if = "Option::is_none")]
    left_out: Option<&'a [inspect::LeftOutFile]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_check: Option<serde_json::Value>,
}

/// Groups tensors by dtype and returns rows sorted by tensor count descending.
///
/// Each row is `(dtype, count, params, bytes)`. Generic over any iterator of
/// `&TensorInfo` so both slice callers (`inspect` paths) and HashMap-values
/// callers (`diff` paths) can use it without an intermediate `Vec`.
fn compute_dtype_groups<'a, I>(tensors: I) -> Vec<(&'a str, usize, u64, u64)>
where
    I: IntoIterator<Item = &'a inspect::TensorInfo>,
{
    let mut groups: HashMap<&str, (usize, u64, u64)> = HashMap::new();
    for t in tensors {
        let entry = groups
            .entry(t.dtype.as_str()) // BORROW: explicit .as_str()
            .or_insert((0, 0, 0));
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(t.num_elements());
        entry.2 = entry.2.saturating_add(t.byte_len());
    }
    // Flatten the nested HashMap tuple into (dtype, count, params, bytes).
    let mut rows: Vec<(&str, usize, u64, u64)> = groups
        .into_iter()
        .map(|(dtype, (count, params, bytes))| (dtype, count, params, bytes))
        .collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    rows
}

/// Emits the `--dtypes` summary as JSON.
fn print_dtype_summary_json(
    tensors: &[inspect::TensorInfo],
    total_tensor_count: usize,
    total_params: u64,
    left_out: Option<&[inspect::LeftOutFile]>,
    gpu_check: Option<serde_json::Value>,
) -> Result<(), FetchError> {
    let rows = compute_dtype_groups(tensors);
    let output = DtypeSummaryJson {
        dtypes: rows
            .into_iter()
            .map(|(dtype, tensors, params, bytes)| DtypeGroup {
                dtype,
                tensors,
                params,
                bytes,
            })
            .collect(),
        total_tensors: total_tensor_count,
        total_params,
        left_out,
        gpu_check,
    };
    let serialized = serde_json::to_string_pretty(&output)
        .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?;
    println!("{serialized}");
    Ok(())
}

/// Prints a per-dtype summary table (tensor count, param count, byte size per dtype).
fn print_dtype_summary(
    tensors: &[inspect::TensorInfo],
    filter: Option<&str>,
    total_tensor_count: usize,
    total_params: u64,
) {
    let rows = compute_dtype_groups(tensors);

    // Dynamic column widths.
    let dw = rows
        .iter()
        .map(|(d, _, _, _)| d.len())
        .max()
        .unwrap_or(5)
        .max(5); // floor: "Dtype".len()
    let row_width = dw + 2 + 8 + 2 + 12 + 2 + 10;

    println!();
    println!(
        "  {:<dw$} {:>8} {:>12} {:>10}",
        "Dtype", "Tensors", "Params", "Size",
    );

    for (dtype, count, params, bytes) in &rows {
        println!(
            "  {:<dw$} {:>8} {:>12} {:>10}",
            dtype,
            count,
            inspect::format_params(*params),
            format_size(*bytes),
        );
    }

    println!("  {}", "\u{2500}".repeat(row_width));

    let filtered_count: usize = rows.iter().map(|(_, count, _, _)| count).sum();
    let filtered_params: u64 = rows.iter().map(|(_, _, params, _)| params).sum();
    let tensor_label = if filtered_count == 1 {
        "tensor"
    } else {
        "tensors"
    };

    if filter.is_some() {
        println!(
            "  {filtered_count}/{total_tensor_count} {tensor_label}, {}/{} params",
            inspect::format_params(filtered_params),
            inspect::format_params(total_params),
        );
    } else {
        println!(
            "  {filtered_count} {tensor_label}, {} params",
            inspect::format_params(filtered_params),
        );
    }
}

/// Compiles a single `--group-by` glob pattern into a matcher.
///
/// Uses `globset` directly (rather than `config::compile_glob_patterns`,
/// which is shaped for a list of download-filter patterns) since `--group-by`
/// always has exactly one pattern.
fn compile_group_by_pattern(pattern: &str) -> Result<globset::GlobMatcher, FetchError> {
    globset::Glob::new(pattern)
        .map(|g| g.compile_matcher())
        .map_err(|e| FetchError::InvalidPattern {
            // BORROW: explicit .to_owned() for &str → owned String field
            pattern: pattern.to_owned(),
            reason: e.to_string(),
        })
}

/// Distinct integer values found at the single tensor-name segment position
/// that varies across `names` (e.g. the layer index `3` in
/// `blk.3.ffn_gate_exps.weight`).
///
/// Splits each name on `.` and looks for exactly one segment position whose
/// parsed integer varies across `names`; every other position must be either
/// non-numeric or constant. Returns `None` when zero or more than one varying
/// numeric position is found — ambiguous (could be a layer index, an expert
/// index, or something else) — so callers never guess at a layer count.
fn distinct_layer_indices(names: &[&str]) -> Option<Vec<usize>> {
    let segment_count = names.first()?.split('.').count();
    let split: Vec<Vec<&str>> = names.iter().map(|n| n.split('.').collect()).collect();
    if split.iter().any(|s| s.len() != segment_count) {
        return None;
    }

    let mut varying: Option<Vec<usize>> = None;
    // EXPLICIT: imperative loop instead of an iterator chain — must bail out
    // early (return None) as soon as a second varying position is found,
    // which a `.find_map()`/`.fold()` chain would obscure.
    for pos in 0..segment_count {
        let parsed: Option<Vec<usize>> = split
            .iter()
            .map(|s| s.get(pos).and_then(|seg| seg.parse::<usize>().ok()))
            .collect();
        let Some(values) = parsed else {
            continue; // EXPLICIT: non-numeric segment at this position, not a candidate layer index
        };
        let unique: std::collections::BTreeSet<usize> = values.iter().copied().collect();
        if unique.len() <= 1 {
            continue; // EXPLICIT: constant at this position, not a layer index
        }
        if varying.is_some() {
            return None; // more than one varying numeric position: ambiguous
        }
        varying = Some(unique.into_iter().collect());
    }
    varying
}

/// Aggregated MATCHED/OTHER byte rollup produced by `--group-by`, plus an
/// optional per-layer average when matched tensor names carry a single,
/// unambiguous numeric layer index.
struct GroupByRollup {
    matched_tensors: usize,
    matched_params: u64,
    matched_bytes: u64,
    other_tensors: usize,
    other_params: u64,
    other_bytes: u64,
    total_tensors: usize,
    total_params: u64,
    total_bytes: u64,
    layer_count: Option<usize>,
    per_layer_bytes: Option<u64>,
}

/// Buckets tensors into MATCHED (name matches `matcher`) and OTHER, summing
/// tensor counts, param counts, and byte totals for each bucket. Generic over
/// any iterator of `&TensorInfo`, mirroring `compute_dtype_groups`.
fn compute_group_by_rollup<'a, I>(tensors: I, matcher: &globset::GlobMatcher) -> GroupByRollup
where
    I: IntoIterator<Item = &'a inspect::TensorInfo>,
{
    let mut matched_tensors = 0usize;
    let mut matched_params = 0u64;
    let mut matched_bytes = 0u64;
    let mut other_tensors = 0usize;
    let mut other_params = 0u64;
    let mut other_bytes = 0u64;
    let mut matched_names: Vec<&str> = Vec::new();

    for t in tensors {
        if matcher.is_match(&t.name) {
            matched_tensors += 1;
            matched_params = matched_params.saturating_add(t.num_elements());
            matched_bytes = matched_bytes.saturating_add(t.byte_len());
            matched_names.push(t.name.as_str()); // BORROW: explicit .as_str()
        } else {
            other_tensors += 1;
            other_params = other_params.saturating_add(t.num_elements());
            other_bytes = other_bytes.saturating_add(t.byte_len());
        }
    }

    let layer_count = distinct_layer_indices(&matched_names).map(|v| v.len());
    let per_layer_bytes = layer_count.and_then(|n| {
        if n == 0 {
            None
        } else {
            // CAST: usize -> u64, layer count is a small tensor-name-derived count, fits comfortably
            #[allow(clippy::as_conversions)]
            let n = n as u64;
            Some(matched_bytes / n)
        }
    });

    GroupByRollup {
        matched_tensors,
        matched_params,
        matched_bytes,
        other_tensors,
        other_params,
        other_bytes,
        total_tensors: matched_tensors + other_tensors,
        total_params: matched_params.saturating_add(other_params),
        total_bytes: matched_bytes.saturating_add(other_bytes),
        layer_count,
        per_layer_bytes,
    }
}

/// Prints a `--group-by` rollup table: MATCHED / OTHER / TOTAL rows, plus an
/// optional per-MoE-layer average line.
fn print_group_by_summary(pattern: &str, rollup: &GroupByRollup) {
    let matched_label = format!("MATCHED ({pattern})");
    let label_width = matched_label.len().max("OTHER".len()).max("TOTAL".len());
    let row_width = label_width + 2 + 8 + 2 + 12 + 2 + 8;

    let pct = |bytes: u64| -> f64 {
        if rollup.total_bytes == 0 {
            0.0
        } else {
            // CAST: u64 -> f64, percentage display only, precision loss acceptable
            #[allow(clippy::cast_precision_loss, clippy::as_conversions)]
            let ratio = bytes as f64 / rollup.total_bytes as f64;
            ratio * 100.0
        }
    };

    println!();
    println!(
        "  {:<label_width$} {:>8} {:>12} {:>8}",
        "Group", "Tensors", "Size", "Percent"
    );
    println!(
        "  {:<label_width$} {:>8} {:>12} {:>7.1}%",
        matched_label,
        rollup.matched_tensors,
        format_size(rollup.matched_bytes),
        pct(rollup.matched_bytes),
    );
    println!(
        "  {:<label_width$} {:>8} {:>12} {:>7.1}%",
        "OTHER",
        rollup.other_tensors,
        format_size(rollup.other_bytes),
        pct(rollup.other_bytes),
    );
    println!("  {}", "\u{2500}".repeat(row_width));
    println!(
        "  {:<label_width$} {:>8} {:>12} {:>7.1}%",
        "TOTAL",
        rollup.total_tensors,
        format_size(rollup.total_bytes),
        pct(rollup.total_bytes),
    );

    if let (Some(layer_count), Some(per_layer)) = (rollup.layer_count, rollup.per_layer_bytes) {
        println!();
        println!(
            "  per-MoE-layer expert cost: {} ({layer_count} layers)",
            format_size(per_layer)
        );
    }
}

/// One bucket (`matched` or `other`) of a `--group-by --json` rollup.
#[derive(serde::Serialize)]
struct GroupByBucketJson {
    tensors: usize,
    params: u64,
    bytes: u64,
}

/// JSON shape emitted by `inspect --group-by --json`.
#[derive(serde::Serialize)]
struct GroupByJson<'a> {
    pattern: &'a str,
    matched: GroupByBucketJson,
    other: GroupByBucketJson,
    total_tensors: usize,
    total_params: u64,
    total_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    layer_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    per_layer_bytes: Option<u64>,
    /// Files left out of the read, with sizes and reasons; repo-level reads only.
    #[serde(skip_serializing_if = "Option::is_none")]
    left_out: Option<&'a [inspect::LeftOutFile]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_check: Option<serde_json::Value>,
}

/// Emits the `--group-by` rollup as JSON.
fn print_group_by_summary_json(
    pattern: &str,
    rollup: &GroupByRollup,
    left_out: Option<&[inspect::LeftOutFile]>,
    gpu_check: Option<serde_json::Value>,
) -> Result<(), FetchError> {
    let output = GroupByJson {
        pattern,
        matched: GroupByBucketJson {
            tensors: rollup.matched_tensors,
            params: rollup.matched_params,
            bytes: rollup.matched_bytes,
        },
        other: GroupByBucketJson {
            tensors: rollup.other_tensors,
            params: rollup.other_params,
            bytes: rollup.other_bytes,
        },
        total_tensors: rollup.total_tensors,
        total_params: rollup.total_params,
        total_bytes: rollup.total_bytes,
        layer_count: rollup.layer_count,
        per_layer_bytes: rollup.per_layer_bytes,
        left_out,
        gpu_check,
    };
    let serialized = serde_json::to_string_pretty(&output)
        .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?;
    println!("{serialized}");
    Ok(())
}

/// Prints the shard-index rollup: tensor counts per shard, plus the matched
/// tensor names nested under each shard when a `filter` is active (the names
/// come free from the index's `weight_map` — no header reads).
fn print_shard_index_summary(repo_id: &str, index: &inspect::ShardedIndex, filter: Option<&str>) {
    println!("  Repo:   {repo_id}");
    println!("  Source: shard index (model.safetensors.index.json)");
    println!();

    // Count tensors per shard, optionally filtering by tensor name. When a
    // filter is active we also collect the matched names per shard: they are
    // free here (the shard index maps every name to its shard with no header
    // reads), so the rollup can list them instead of hiding them behind a
    // count (v0.10.6 Symptom 1).
    let total_tensors = index.weight_map.len();
    let mut by_shard: HashMap<&str, usize> = HashMap::new();
    let mut names_by_shard: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut filtered_total: usize = 0;
    for (tensor_name, shard_name) in &index.weight_map {
        if let Some(pattern) = filter {
            if !matches_filter(tensor_name, pattern) {
                continue;
            }
            // BORROW: explicit .as_str() for &String → &str map key + value
            names_by_shard
                .entry(shard_name.as_str())
                .or_default()
                .push(tensor_name.as_str());
        }
        // BORROW: explicit .as_str() for &String → &str map key
        *by_shard.entry(shard_name.as_str()).or_default() += 1;
        filtered_total += 1;
    }

    let fw = index
        .shards
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(4)
        .max(4); // floor: "File".len()
    let row_width = fw + 2 + 8;
    println!("  {:<fw$} {:>8}", "File", "Tensors");

    for shard in &index.shards {
        // BORROW: explicit .as_str() for &String → &str map lookup
        let count = by_shard.get(shard.as_str()).copied().unwrap_or(0);
        if filter.is_some() && count == 0 {
            continue;
        }
        println!("  {shard:<fw$} {count:>8}");
        // Filtered: list this shard's matched tensor names beneath its row.
        if filter.is_some()
            && let Some(names) = names_by_shard.get(shard.as_str())
        {
            let mut sorted = names.clone();
            sorted.sort_unstable();
            for tname in sorted {
                println!("    {tname}");
            }
        }
    }

    println!("  {}", "\u{2500}".repeat(row_width));

    let displayed_shards = if filter.is_some() {
        by_shard.len()
    } else {
        index.shards.len()
    };
    let shard_label = if displayed_shards == 1 {
        "shard"
    } else {
        "shards"
    };
    let tensor_label = if filtered_total == 1 {
        "tensor"
    } else {
        "tensors"
    };

    if filter.is_some() {
        println!(
            "  {displayed_shards} {shard_label}, {filtered_total}/{total_tensors} {tensor_label} (filter: {:?})",
            filter.unwrap_or_default(),
        );
        println!(
            "  Hint: names shown above \u{2014} for shapes/dtypes/sizes run \
             `hf-fm inspect {repo_id} <filename> --tree` (or `--dtypes`), or add \
             `--limit N` to cap a broad match."
        );
    } else {
        println!("  {displayed_shards} {shard_label}, {filtered_total} {tensor_label}");
        println!(
            "  Hint: this rollup hides tensor names \u{2014} run \
             `hf-fm inspect {repo_id} <filename> --tree` (or `--dtypes`) for per-tensor detail."
        );
    }
}

/// Prints multi-file inspection results as JSON, optionally filtering tensors.
fn print_multi_file_json(
    results: &[(String, inspect::SafetensorsHeaderInfo)],
    filter: Option<&str>,
) -> Result<(), FetchError> {
    if let Some(pattern) = filter {
        // Filter tensors before cloning to avoid O(T) clone-then-discard.
        let filtered: Vec<(String, inspect::SafetensorsHeaderInfo)> = results
            .iter()
            .filter_map(|(name, info)| {
                let matching: Vec<inspect::TensorInfo> = info
                    .tensors
                    .iter()
                    .filter(|t| matches_filter(t.name.as_str(), pattern)) // BORROW: explicit .as_str()
                    .cloned()
                    .collect();
                if matching.is_empty() {
                    return None;
                }
                Some((
                    name.clone(), // BORROW: explicit .clone() for owned String
                    // `SafetensorsHeaderInfo` is `#[non_exhaustive]` since
                    // v0.10.3 — use the public `new()` constructor instead
                    // of struct-literal syntax. Quant info is preserved
                    // across the filter (it summarises the whole file,
                    // independent of which tensor subset we're rendering).
                    inspect::SafetensorsHeaderInfo::new(
                        matching,
                        info.metadata.clone(),
                        info.header_size,
                        info.file_size,
                        info.quant_info.clone(),
                    ),
                ))
            })
            .collect();
        let output = serde_json::to_string_pretty(&filtered)
            .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?;
        println!("{output}");
    } else {
        let output = serde_json::to_string_pretty(results)
            .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?;
        println!("{output}");
    }
    Ok(())
}

/// Same as [`print_multi_file_json`] but wraps the file array in a top-level
/// object so a `gpu_check` field can ride along.
///
/// Schema:
///
/// ```jsonc
/// {
///   "files": [["filename", { /* SafetensorsHeaderInfo */ }], ...],
///   "left_out": [{ "filename": "...", "size": 1, "reason": "variant" }, ...],
///   "gpu_check": { /* see gpu_check::gpu_check_json */ }  // omitted when --check-gpu absent
/// }
/// ```
///
/// Only reached from [`run_inspect_repo_aggregated`] when `--check-gpu` was
/// what forced the aggregation path; without `--check-gpu` the unwrapped
/// `Vec` schema from [`print_multi_file_json`] is preserved for backwards
/// compatibility.
fn print_multi_file_json_with_gpu_check(
    results: &[(String, inspect::SafetensorsHeaderInfo)],
    filter: Option<&str>,
    left_out: &[inspect::LeftOutFile],
    gpu_check: Option<serde_json::Value>,
) -> Result<(), FetchError> {
    let files_payload: Vec<(String, inspect::SafetensorsHeaderInfo)> = if let Some(pattern) = filter
    {
        results
            .iter()
            .filter_map(|(name, info)| {
                let matching: Vec<inspect::TensorInfo> = info
                    .tensors
                    .iter()
                    // BORROW: explicit .as_str() for &String → &str
                    .filter(|t| matches_filter(t.name.as_str(), pattern))
                    .cloned()
                    .collect();
                if matching.is_empty() {
                    return None;
                }
                Some((
                    name.clone(),
                    // `SafetensorsHeaderInfo` is `#[non_exhaustive]` since
                    // v0.10.3 — use the public `new()` constructor.
                    inspect::SafetensorsHeaderInfo::new(
                        matching,
                        info.metadata.clone(),
                        info.header_size,
                        info.file_size,
                        info.quant_info.clone(),
                    ),
                ))
            })
            .collect()
    } else {
        results.to_vec()
    };

    let mut top = serde_json::Map::new();
    top.insert(
        "files".to_owned(),
        serde_json::to_value(&files_payload)
            .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?,
    );
    top.insert(
        // BORROW: explicit .to_owned() for &str → owned String key
        "left_out".to_owned(),
        serde_json::to_value(left_out)
            .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?,
    );
    if let Some(gc) = gpu_check {
        top.insert("gpu_check".to_owned(), gc);
    }

    let output = serde_json::to_string_pretty(&serde_json::Value::Object(top))
        .map_err(|e| FetchError::Http(format!("failed to serialize JSON: {e}")))?;
    println!("{output}");
    Ok(())
}

/// Computes the repo-level `Source:` label for the multi-file inspect summary
/// from the per-file [`inspect::InspectSource`] values.
///
/// Returns `"cached"` when every file was read from the local cache, `"remote"`
/// when every file was fetched via HTTP Range, and `"mixed (N cached, M remote)"`
/// for a genuine split — the network inspect path resolves each file
/// cache-first (range request only on a miss), so a partially-cached repo
/// legitimately mixes the two. An empty slice yields `"unknown"`: there are no
/// files to classify.
fn multi_file_source_label(sources: &[inspect::InspectSource]) -> String {
    let cached = sources
        .iter()
        .filter(|s| matches!(s, inspect::InspectSource::Cached))
        .count();
    let remote = sources
        .iter()
        .filter(|s| matches!(s, inspect::InspectSource::Remote))
        .count();
    match (cached, remote) {
        (0, 0) => "unknown".to_owned(),
        (_, 0) => "cached".to_owned(),
        (0, _) => "remote".to_owned(),
        (c, r) => format!("mixed ({c} cached, {r} remote)"),
    }
}

/// Prints the multi-file rollup: per-file tensor counts and params, plus the
/// matched tensor names nested under each file when a `filter` is active.
fn print_multi_file_summary(
    repo_id: &str,
    source: &str,
    results: &[(String, inspect::SafetensorsHeaderInfo)],
    filter: Option<&str>,
) {
    println!("  Repo:   {repo_id}");
    println!("  Source: {source}");
    println!();

    let fw = results
        .iter()
        .map(|(name, _)| name.len())
        .max()
        .unwrap_or(4)
        .max(4); // floor: "File".len()
    let row_width = fw + 2 + 8 + 1 + 12;
    println!("  {:<fw$} {:>8} {:>12}", "File", "Tensors", "Params");

    let mut total_tensors_unfiltered: usize = 0;
    let mut total_params_unfiltered: u64 = 0;
    let mut total_tensors_filtered: usize = 0;
    let mut total_params_filtered: u64 = 0;
    let mut files_with_matches: usize = 0;

    for (name, info) in results {
        total_tensors_unfiltered = total_tensors_unfiltered.saturating_add(info.tensors.len());
        total_params_unfiltered = total_params_unfiltered.saturating_add(info.total_params());

        let (tensor_count, params, matched_names) = if let Some(pattern) = filter {
            let matching: Vec<&inspect::TensorInfo> = info
                .tensors
                .iter()
                // BORROW: explicit .as_str() instead of Deref coercion
                .filter(|t| matches_filter(t.name.as_str(), pattern))
                .collect();
            let p: u64 = matching.iter().map(|t| t.num_elements()).sum();
            // BORROW: explicit .as_str() for &String → &str
            let mut names: Vec<&str> = matching.iter().map(|t| t.name.as_str()).collect();
            names.sort_unstable();
            (matching.len(), p, names)
        } else {
            (info.tensors.len(), info.total_params(), Vec::new())
        };

        if filter.is_some() && tensor_count == 0 {
            continue;
        }

        files_with_matches += 1;
        total_tensors_filtered = total_tensors_filtered.saturating_add(tensor_count);
        total_params_filtered = total_params_filtered.saturating_add(params);
        println!(
            "  {name:<fw$} {tensor_count:>8} {:>12}",
            inspect::format_params(params)
        );
        // Filtered: list this file's matched tensor names beneath its row
        // (v0.10.6 Symptom 1). Names only — shapes/dtypes stay in the per-file
        // form the Hint points at, for parity with the shard-index path.
        for tname in &matched_names {
            println!("    {tname}");
        }
    }

    println!("  {}", "\u{2500}".repeat(row_width));

    for line in listing_footer(&ListingCounts {
        shown: total_tensors_filtered,
        matched: total_tensors_filtered,
        total: total_tensors_unfiltered,
        shown_params: total_params_filtered,
        matched_params: total_params_filtered,
        total_params: total_params_unfiltered,
        filter,
        limit: None,
        files: Some(files_with_matches),
    }) {
        println!("{line}");
    }

    // Discoverability nudge. When filtered, the matched names are listed
    // above, so the hint pivots to the shapes/dtypes the rollup still omits
    // (and to `--limit` for capping a broad match). When unfiltered, names are
    // hidden behind counts; nudge the common single-`.safetensors` repo (least
    // informative — one row, a param count, nothing else) toward the per-tensor
    // views. Multi-file unfiltered rollups keep their per-file breakdown as the
    // useful signal, so they get no hint.
    if filter.is_some() {
        println!(
            "  Hint: names shown above \u{2014} for shapes/dtypes/sizes run \
             `hf-fm inspect {repo_id} <filename> --tree` (or `--dtypes`), or add \
             `--limit N` to cap a broad match."
        );
    } else if let [(name, _)] = results {
        println!(
            "  Hint: this rollup hides tensor names \u{2014} run \
             `hf-fm inspect {repo_id} {name} --tree` (or `--dtypes`) for per-tensor detail."
        );
    }
}

/// The download `status` compares the cache with: the `--preset` given, or
/// the one the sidecar recorded; `None` when there is neither.
///
/// The sidecar's `--variant`, `--filter` and `--exclude` belong to the
/// download that wrote it, so they count only when its preset is the one used.
/// `with_variant` is `false` to ignore the recorded variant.
///
/// # Errors
///
/// Returns [`FetchError::Io`] or [`FetchError::InvalidArgument`] if the
/// sidecar cannot be read or parsed.
/// Returns [`FetchError::InvalidPattern`] if a recorded pattern is invalid.
fn status_config(
    repo_dir: &Path,
    revision: Option<&str>,
    token: Option<&str>,
    preset: Option<&Preset>,
    with_variant: bool,
) -> Result<Option<FetchConfig>, FetchError> {
    let sidecar = cache::read_snapshot(repo_dir)?;
    let recorded = sidecar
        .as_ref()
        // BORROW: explicit .as_deref() for Option<String> → Option<&str>
        .and_then(|s| s.preset.as_deref());
    let Some(name) = preset.map(preset_name).or(recorded) else {
        return Ok(None);
    };
    // A preset this version does not know says nothing about the files.
    let Ok(known) = <Preset as clap::ValueEnum>::from_str(name, false) else {
        return Ok(None);
    };
    let mut builder = preset_builder(Some(&known));
    if recorded == Some(name)
        && let Some(sidecar) = &sidecar
    {
        for pattern in &sidecar.filter {
            builder = builder.filter(pattern);
        }
        for pattern in &sidecar.exclude {
            builder = builder.exclude(pattern);
        }
        if with_variant && let Some(variant) = cache::read_snapshot_variant(repo_dir)? {
            builder = builder.variant(&variant);
        }
    }
    if let Some(revision) = revision {
        builder = builder.revision(revision);
    }
    if let Some(token) = token {
        builder = builder.token(token);
    }
    builder.build().map(Some)
}

#[allow(clippy::too_many_lines)]
fn run_status(
    repo_id: &str,
    revision: Option<&str>,
    token: Option<&str>,
    preset: Option<&Preset>,
    json: bool,
) -> Result<(), FetchError> {
    // BORROW: explicit String::from (equivalent to .to_owned()) for Option<&str> → Option<String>
    let token = token.map(String::from);

    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;

    // The sidecar lookup needs the repo cache dir; reuse the same helper
    // `cache::repo_status` uses internally so paths stay in lockstep.
    let cache_root = cache::hf_cache_dir()?;
    let repo_dir = hf_fetch_model::cache_layout::repo_dir(&cache_root, repo_id);
    // A link that does not resolve would list every file as missing, as if
    // the repo had never been downloaded: say what it is instead (v0.13.1).
    if cache::relocated_target_missing(&repo_dir) {
        return Err(unreadable_repo_error(repo_id, &repo_dir));
    }
    // BORROW: explicit .as_deref() for Option<String> → Option<&str>
    let config =
        |with_variant| status_config(&repo_dir, revision, token.as_deref(), preset, with_variant);
    let status = match config(true)? {
        Some(recorded) => {
            let status = rt.block_on(cache::repo_status_with_config(repo_id, &recorded));
            // The variant comes from the download that wrote the sidecar, not
            // from this command: its absence is news, not an error.
            if let Err(FetchError::InvalidArgument(reason)) = &status
                && recorded.variant().is_some()
                && let Some(plain) = config(false)?
            {
                eprintln!(
                    "Note: {reason}; the last download asked for it, so this compares \
                     with the plain files instead"
                );
                rt.block_on(cache::repo_status_with_config(repo_id, &plain))?
            } else {
                status?
            }
        }
        // BORROW: explicit .as_deref() for Option<String> → Option<&str>
        None => rt.block_on(cache::repo_status(
            repo_id,
            token.as_deref(),
            revision,
            None,
        ))?,
    };

    if json {
        return print_status_json(&status, revision.unwrap_or("main"));
    }

    // Header
    let rev_display = revision.unwrap_or("main");
    match &status.commit_hash {
        Some(hash) => println!("{repo_id} ({rev_display} @ {hash})"),
        None => println!("{repo_id} ({rev_display}, not yet cached)"),
    }
    println!("Cache: {}\n", status.cache_path.display());

    if status.files.is_empty() {
        println!("  (no files found in remote repository)");
        return Ok(());
    }

    // File table
    let fw = status
        .files
        .iter()
        .map(|(name, _)| name.len())
        .max()
        .unwrap_or(4)
        .max(4); // floor: a short filename's width (this table prints no header)
    for (filename, file_status) in &status.files {
        match file_status {
            cache::FileStatus::Complete { local_size } => {
                println!(
                    "  {:<fw$} {:>10}  complete",
                    filename,
                    format_size(*local_size)
                );
            }
            cache::FileStatus::Partial {
                local_size,
                expected_size,
            } => {
                println!(
                    "  {:<fw$} {:>10} / {:<10}  PARTIAL",
                    filename,
                    format_size(*local_size),
                    format_size(*expected_size)
                );
            }
            cache::FileStatus::Missing { expected_size } => {
                if *expected_size > 0 {
                    println!(
                        "  {:<fw$} {:>10}  MISSING",
                        filename,
                        format_size(*expected_size)
                    );
                } else {
                    println!("  {filename:<fw$} {:>10}  MISSING", "\u{2014}");
                }
            }
            cache::FileStatus::Excluded { expected_size } => {
                if *expected_size > 0 {
                    println!(
                        "  {:<fw$} {:>10}  excluded",
                        filename,
                        format_size(*expected_size)
                    );
                } else {
                    println!("  {filename:<fw$} {:>10}  excluded", "\u{2014}");
                }
            }
            // EXPLICIT: future FileStatus variants display as UNKNOWN
            _ => {
                println!("  {filename:<fw$}              UNKNOWN");
            }
        }
    }

    // Summary
    let total = status.files.len();
    let complete = status.complete_count();
    let partial = status.partial_count();
    let missing = status.missing_count();
    let excluded = status.excluded_count();
    println!();
    if excluded > 0 {
        println!(
            "{complete}/{total} complete, {partial} partial, {missing} missing, {excluded} excluded"
        );
    } else {
        println!("{complete}/{total} complete, {partial} partial, {missing} missing");
    }

    Ok(())
}

/// Per-repo summary entry for `status --json` (all repos).
#[derive(serde::Serialize)]
struct StatusRepoSummaryJson {
    /// Repository identifier.
    repo_id: String,
    /// Number of files listed across the repo's snapshots.
    file_count: usize,
    /// Total size on disk in bytes.
    size: u64,
    /// Whether the repo has incomplete `.chunked.part` downloads.
    has_partial: bool,
    /// `true` when the repo's cache entry is a link that does not resolve,
    /// so `file_count` and `size` read `0` whatever it holds; the text view's
    /// `TARGET MISSING` (new in v0.13.1). Omitted when `false`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    target_missing: bool,
}

/// Top-level shape for `status --json` (all repos).
#[derive(serde::Serialize)]
struct StatusAllJson {
    /// HF cache directory.
    cache_dir: String,
    /// Per-repo summaries, in cache-scan order.
    repos: Vec<StatusRepoSummaryJson>,
    /// Number of cached models.
    model_count: usize,
}

/// Per-file entry for `status <repo> --json`.
#[derive(serde::Serialize)]
struct StatusFileJson {
    /// Repo-relative filename.
    filename: String,
    /// One of `complete` / `partial` / `missing` / `excluded` (or `unknown`).
    state: &'static str,
    /// Local size in bytes; present for `complete` / `partial`.
    #[serde(skip_serializing_if = "Option::is_none")]
    local_size: Option<u64>,
    /// Expected size in bytes; present for `partial` / `missing` / `excluded`.
    #[serde(skip_serializing_if = "Option::is_none")]
    expected_size: Option<u64>,
}

/// Category counts for `status <repo> --json`.
#[derive(serde::Serialize)]
struct StatusSummaryJson {
    /// Total files reported.
    total: usize,
    /// Files fully present.
    complete: usize,
    /// Files present but smaller than expected.
    partial: usize,
    /// Files absent from the local snapshot.
    missing: usize,
    /// Files deliberately excluded by the active preset / filter.
    excluded: usize,
}

/// Top-level shape for `status <repo> --json` (single repo).
#[derive(serde::Serialize)]
struct StatusRepoJson {
    /// Repository identifier.
    repo_id: String,
    /// Requested revision (branch / tag / SHA, default `main`).
    revision: String,
    /// Resolved commit hash, if the repo is cached.
    #[serde(skip_serializing_if = "Option::is_none")]
    commit_hash: Option<String>,
    /// The repo's cache snapshot path.
    cache_path: String,
    /// Per-file status entries, sorted by filename.
    files: Vec<StatusFileJson>,
    /// Category counts.
    summary: StatusSummaryJson,
}

/// Prints the `status` all-repos summary as JSON.
fn print_status_all_json(
    summaries: &[cache::CachedModelSummary],
    cache_dir: &std::path::Path,
) -> Result<(), FetchError> {
    let repos: Vec<StatusRepoSummaryJson> = summaries
        .iter()
        .map(|s| StatusRepoSummaryJson {
            // BORROW: explicit .clone() for owned String field
            repo_id: s.repo_id.clone(),
            file_count: s.file_count,
            size: s.total_size,
            has_partial: s.has_partial,
            target_missing: target_missing(s, cache_dir),
        })
        .collect();
    let result = StatusAllJson {
        // BORROW: explicit .to_string() for Path → String
        cache_dir: cache_dir.display().to_string(),
        model_count: repos.len(),
        repos,
    };
    emit_json(&result)
}

/// Maps a [`FileStatus`](cache::FileStatus) to its JSON
/// `(state, local_size, expected_size)` tuple.
fn file_status_json_fields(status: &cache::FileStatus) -> (&'static str, Option<u64>, Option<u64>) {
    match status {
        cache::FileStatus::Complete { local_size } => ("complete", Some(*local_size), None),
        cache::FileStatus::Partial {
            local_size,
            expected_size,
        } => ("partial", Some(*local_size), Some(*expected_size)),
        cache::FileStatus::Missing { expected_size } => ("missing", None, Some(*expected_size)),
        cache::FileStatus::Excluded { expected_size } => ("excluded", None, Some(*expected_size)),
        // EXPLICIT: FileStatus is #[non_exhaustive]; future variants serialize as "unknown".
        _ => ("unknown", None, None),
    }
}

/// Prints a single repo's cache status as JSON.
fn print_status_json(status: &cache::RepoStatus, revision: &str) -> Result<(), FetchError> {
    let files: Vec<StatusFileJson> = status
        .files
        .iter()
        .map(|(filename, fs)| {
            let (state, local_size, expected_size) = file_status_json_fields(fs);
            StatusFileJson {
                // BORROW: explicit .clone() for owned String field
                filename: filename.clone(),
                state,
                local_size,
                expected_size,
            }
        })
        .collect();
    let summary = StatusSummaryJson {
        total: status.files.len(),
        complete: status.complete_count(),
        partial: status.partial_count(),
        missing: status.missing_count(),
        excluded: status.excluded_count(),
    };
    let result = StatusRepoJson {
        // BORROW: explicit .clone()/.to_owned()/.to_string() for owned fields
        repo_id: status.repo_id.clone(),
        revision: revision.to_owned(),
        commit_hash: status.commit_hash.clone(),
        cache_path: status.cache_path.display().to_string(),
        files,
        summary,
    };
    emit_json(&result)
}

/// Cache state of a listed file relative to the local snapshot.
///
/// Shared by the `list-files` human table (rendered as a glyph) and `--json`
/// output (rendered as a word), so the two never disagree on how a file's cache
/// status is classified.
// EXHAUSTIVE: internal list-files state enum; crate owns and matches all variants
#[derive(Clone, Copy)]
enum FileCacheState {
    /// Local file present and at least the expected size.
    Complete,
    /// Local file present but smaller than the expected size.
    Partial,
    /// No local file present in the snapshot.
    Missing,
}

impl FileCacheState {
    /// Marker shown in the human table's Cached column (check mark for
    /// complete, the word `partial`, cross mark for missing).
    const fn glyph(self) -> &'static str {
        match self {
            Self::Complete => "\u{2713}",
            Self::Partial => "partial",
            Self::Missing => "\u{2717}",
        }
    }

    /// Machine-readable word for `--json` (`complete` / `partial` / `missing`).
    const fn word(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Partial => "partial",
            Self::Missing => "missing",
        }
    }
}

/// Lists files in a remote `HuggingFace` repository without downloading.
// EXPLICIT: composes filter compilation, file enumeration, optional checksum
// fetch, optional cache cross-reference, and table formatting. Sequential
// pipeline; splitting hides the listing flow.
#[allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::too_many_lines
)]
fn run_list_files(
    repo_id: &str,
    revision: Option<&str>,
    token: Option<&str>,
    filter_patterns: &[String],
    exclude_patterns: &[String],
    preset: Option<&Preset>,
    no_checksum: bool,
    show_cached: bool,
    json: bool,
) -> Result<(), FetchError> {
    if !repo_id.contains('/') {
        return Err(FetchError::InvalidArgument(format!(
            "invalid REPO_ID \"{repo_id}\": expected \"org/model\" format \
             (e.g., \"google/gemma-2-2b-it\")"
        )));
    }

    // Build glob filters from preset + explicit patterns.
    let mut include_patterns: Vec<String> = preset
        .map(preset_name)
        .and_then(hf_fetch_model::config::preset_globs)
        .unwrap_or_default()
        .iter()
        // BORROW: explicit .to_owned() for &str → owned String
        .map(|glob| (*glob).to_owned())
        .collect();
    for p in filter_patterns {
        // BORROW: explicit .clone() for owned String
        include_patterns.push(p.clone());
    }
    let include = compile_glob_patterns(&include_patterns)?;
    let exclude = compile_glob_patterns(exclude_patterns)?;

    // Only an explicit --token is passed on; without one the library resolves
    // `HF_TOKEN` or the token file itself (see `auth`).
    // BORROW: explicit .to_owned() for Option<&str> → Option<String>
    let resolved_token = token.map(ToOwned::to_owned);

    // Fetch remote file list with metadata.
    let rt = tokio::runtime::Runtime::new().map_err(|e| FetchError::Io {
        path: PathBuf::from("<runtime>"),
        source: e,
    })?;
    let client = hf_fetch_model::build_client(resolved_token.as_deref())?;
    let files = rt.block_on(repo::list_repo_files_with_metadata(
        repo_id,
        resolved_token.as_deref(),
        revision,
        &client,
    ))?;

    // List what the preset downloads, so ask the plan what it leaves out.
    let left_out = if matches!(preset, Some(Preset::Safetensors)) {
        let mut builder = preset_builder(preset);
        for pattern in filter_patterns {
            builder = builder.filter(pattern);
        }
        for pattern in exclude_patterns {
            builder = builder.exclude(pattern);
        }
        if let Some(revision) = revision {
            builder = builder.revision(revision);
        }
        if let Some(token) = token {
            builder = builder.token(token);
        }
        let detailed = rt.block_on(hf_fetch_model::download_plan_detailed(
            repo_id,
            &builder.build()?,
        ))?;
        print_plan_notes(&detailed);
        Some(detailed.left_out)
    } else {
        None
    };

    // Apply glob filters.
    let filtered: Vec<_> = files
        .into_iter()
        .filter(|f| {
            // BORROW: explicit .as_str() instead of Deref coercion
            file_matches(f.filename.as_str(), include.as_ref(), exclude.as_ref())
                && !left_out
                    .iter()
                    .flatten()
                    .any(|out| out.filename == f.filename)
        })
        .collect();

    // Resolve cache state if requested.
    // Three states: "✓" (complete), "partial" (local < expected), "✗" (missing).
    // Uses the same size-comparison logic as `status` (cache.rs).
    let cache_marks: Vec<FileCacheState> = if show_cached {
        let cache_dir = cache::hf_cache_dir()?;
        let repo_dir = hf_fetch_model::cache_layout::repo_dir(&cache_dir, repo_id);
        let revision_str = revision.unwrap_or("main");
        let commit_hash = cache::read_ref(&repo_dir, revision_str);
        let snapshot_dir =
            commit_hash.map(|h| hf_fetch_model::cache_layout::snapshot_dir(&repo_dir, &h));

        filtered
            .iter()
            .map(|f| {
                let local_path = snapshot_dir
                    .as_ref()
                    // BORROW: explicit .as_str() instead of Deref coercion
                    .map(|dir| dir.join(f.filename.as_str()));
                match local_path {
                    Some(ref path) if path.exists() => {
                        let local_size = std::fs::metadata(path).map_or(0, |m| m.len());
                        let expected = f.size.unwrap_or(0);
                        if expected > 0 && local_size < expected {
                            FileCacheState::Partial
                        } else {
                            FileCacheState::Complete
                        }
                    }
                    _ => FileCacheState::Missing,
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    // JSON output mode: serialize the filtered list (and cache state, when
    // requested) instead of printing the human table.
    if json {
        return print_list_files_json(
            repo_id,
            &filtered,
            left_out.as_deref(),
            &cache_marks,
            show_cached,
        );
    }

    // Compute file-name column width from the actual data.
    let fw = filtered
        .iter()
        .map(|f| f.filename.len())
        .max()
        .unwrap_or(4)
        .max(4); // floor: "File".len()

    // Print table header.
    if no_checksum {
        if show_cached {
            println!("  {:<fw$} {:>10}  Cached", "File", "Size");
            println!("  {:<fw$} {:>10}  {:-<6}", "", "", "");
        } else {
            println!("  {:<fw$} {:>10}", "File", "Size");
            println!("  {:<fw$} {:>10}", "", "");
        }
    } else if show_cached {
        println!("  {:<fw$} {:>10}  {:<12}  Cached", "File", "Size", "SHA256");
        println!("  {:<fw$} {:>10}  {:<12}  {:-<6}", "", "", "", "");
    } else {
        println!("  {:<fw$} {:>10}  {:<12}", "File", "Size", "SHA256");
        println!("  {:<fw$} {:>10}  {:<12}", "", "", "");
    }

    // Print each file row.
    let mut total_bytes: u64 = 0;
    let mut cached_count: usize = 0;
    let mut any_no_sha = false;

    for (i, f) in filtered.iter().enumerate() {
        let size = f.size.unwrap_or(0);
        total_bytes = total_bytes.saturating_add(size);

        let size_str = format_size(size);
        let sha_str = if no_checksum {
            String::new()
        } else if let Some(hash) = f.sha256.as_deref().and_then(|s| s.get(..12)) {
            hash.to_owned() // BORROW: &str → String for column display
        } else {
            any_no_sha = true;
            "\u{2014}".to_owned()
        };

        if show_cached {
            let state = cache_marks
                .get(i)
                .copied()
                .unwrap_or(FileCacheState::Missing);
            if matches!(state, FileCacheState::Complete) {
                cached_count += 1;
            }
            let mark = state.glyph();
            if no_checksum {
                println!("  {:<fw$} {:>10}  {mark}", f.filename, size_str);
            } else {
                println!(
                    "  {:<fw$} {:>10}  {:<12}  {mark}",
                    f.filename, size_str, sha_str
                );
            }
        } else if no_checksum {
            println!("  {:<fw$} {:>10}", f.filename, size_str);
        } else {
            println!("  {:<fw$} {:>10}  {sha_str}", f.filename, size_str);
        }
    }

    // Summary line. A repo holding N mutually-exclusive `.gguf` quant
    // alternatives gets a min/max range instead of a total — summing them
    // implies a single download nobody would make (unlike a genuinely
    // sharded file, where the total is correct because every shard is
    // needed). See `discover::gguf_size_range`.
    let count = filtered.len();
    let file_label = pluralize(count, "file", "files");
    let row_width = fw + 2 + 10 + 2 + 12;
    println!("  {:\u{2500}<row_width$}", "");
    // BORROW: explicit .as_str() instead of Deref coercion
    let sized: Vec<(&str, Option<u64>)> = filtered
        .iter()
        .map(|f| (f.filename.as_str(), f.size))
        .collect();
    if let Some((min, max)) = discover::gguf_size_range(sized) {
        let cached_suffix = if show_cached {
            format!(" ({cached_count} cached)")
        } else {
            String::new()
        };
        println!(
            "  {count} {file_label}, {} to {} (mutually exclusive quants){cached_suffix}",
            format_size(min),
            format_size(max),
        );
    } else if show_cached {
        println!(
            "  {count} {file_label}, {} total ({cached_count} cached)",
            format_size(total_bytes)
        );
    } else {
        println!("  {count} {file_label}, {} total", format_size(total_bytes));
    }
    if any_no_sha && !no_checksum {
        println!("  \u{2014} = not an LFS file (no SHA256 tracked by the Hub)");
    }

    Ok(())
}

/// Serializable per-file entry for `list-files --json`.
#[derive(serde::Serialize)]
struct ListFileEntry {
    /// Repo-relative filename.
    filename: String,
    /// File size in bytes (`0` when the Hub reports no size).
    size: u64,
    /// Full SHA256 hex digest, or `null` for non-LFS files. Always emitted,
    /// independent of `--no-checksum`.
    sha256: Option<String>,
    /// Cache state (`complete` / `partial` / `missing`); present only with
    /// `--show-cached`.
    #[serde(skip_serializing_if = "Option::is_none")]
    cached: Option<String>,
}

/// Serializable result for `list-files --json`.
#[derive(serde::Serialize)]
struct ListFilesResult<'a> {
    /// Repository identifier.
    repo_id: String,
    /// Per-file entries (after `--filter` / `--exclude` / `--preset`).
    files: Vec<ListFileEntry>,
    /// Files `--preset safetensors` leaves out, with sizes and reasons;
    /// present only with that preset. Not counted in the totals.
    #[serde(skip_serializing_if = "Option::is_none")]
    left_out: Option<&'a [inspect::LeftOutFile]>,
    /// Total bytes across all listed files (equals the sum of `files[].size`).
    total_bytes: u64,
    /// Number of files listed.
    file_count: usize,
    /// Number of fully-cached files; present only with `--show-cached`.
    #[serde(skip_serializing_if = "Option::is_none")]
    cached_count: Option<usize>,
    /// `true` when the listed `.gguf` files are mutually-exclusive quant
    /// alternatives rather than shards of one logical file — `total_bytes`
    /// stays a well-defined sum either way, but is misleading in this case;
    /// prefer `size_min`/`size_max`. A new, additive field — existing
    /// consumers reading only `total_bytes` are unaffected either way.
    quant_alternatives: bool,
    /// Smallest listed `.gguf` file's size, present only when `quant_alternatives` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    size_min: Option<u64>,
    /// Largest listed `.gguf` file's size, present only when `quant_alternatives` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    size_max: Option<u64>,
}

/// Prints the `list-files` result as JSON.
fn print_list_files_json(
    repo_id: &str,
    files: &[repo::RepoFile],
    left_out: Option<&[inspect::LeftOutFile]>,
    cache_marks: &[FileCacheState],
    show_cached: bool,
) -> Result<(), FetchError> {
    let mut entries: Vec<ListFileEntry> = Vec::with_capacity(files.len());
    let mut total_bytes: u64 = 0;
    let mut cached_count: usize = 0;

    // EXPLICIT: accumulates total_bytes / cached_count alongside entry
    // construction; an iterator chain would hide the running totals.
    for (i, f) in files.iter().enumerate() {
        let size = f.size.unwrap_or(0);
        total_bytes = total_bytes.saturating_add(size);

        let cached = if show_cached {
            let state = cache_marks
                .get(i)
                .copied()
                .unwrap_or(FileCacheState::Missing);
            if matches!(state, FileCacheState::Complete) {
                cached_count += 1;
            }
            // BORROW: explicit .to_owned() for &'static str → owned String
            Some(state.word().to_owned())
        } else {
            None
        };

        entries.push(ListFileEntry {
            // BORROW: explicit .clone() for owned String field
            filename: f.filename.clone(),
            size,
            // BORROW: explicit .clone() for Option<String> field
            sha256: f.sha256.clone(),
            cached,
        });
    }

    // BORROW: explicit .as_str() instead of Deref coercion
    let sized: Vec<(&str, Option<u64>)> = files
        .iter()
        .map(|f| (f.filename.as_str(), f.size))
        .collect();
    let range = discover::gguf_size_range(sized);
    let quant_alternatives = range.is_some();
    let size_min = range.map(|(min, _)| min);
    let size_max = range.map(|(_, max)| max);

    let result = ListFilesResult {
        // BORROW: explicit .to_owned() for &str → owned String
        repo_id: repo_id.to_owned(),
        file_count: entries.len(),
        files: entries,
        left_out,
        total_bytes,
        cached_count: if show_cached {
            Some(cached_count)
        } else {
            None
        },
        quant_alternatives,
        size_min,
        size_max,
    };

    emit_json(&result)
}

/// Parses a size string with binary suffix into a byte count.
///
/// Accepted forms (case-insensitive):
/// - Plain integer: `"1024"` → 1024 bytes.
/// - Integer with suffix: `"5GiB"`, `"500MiB"`, `"100KiB"`, `"2tib"`.
/// - Decimal with suffix: `"1.5GiB"`, `"0.5MiB"`.
///
/// Suffixes recognized: `B`, `KiB`, `MiB`, `GiB`, `TiB`. Decimal-prefixed
/// suffixes (`KB`, `MB`, `GB`, `TB`) are rejected with an error pointing at
/// the binary spelling — the rest of `hf-fm` formats sizes in binary units
/// and silent reinterpretation would mislead users. Used by the
/// `cache gc --max-size` clap value parser.
///
/// # Errors
///
/// Returns a clap-compatible error string when:
/// - the input is empty or has no digits,
/// - the numeric portion fails to parse as a non-negative finite number,
/// - the suffix is unrecognized or a decimal alias (`KB`/`MB`/`GB`/`TB`),
/// - the resulting byte count overflows [`u64`].
fn parse_size_arg(s: &str) -> Result<u64, String> {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    const TIB: u64 = 1024 * GIB;

    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("empty size value".to_owned());
    }

    // Split numeric prefix from optional suffix at the first non-digit, non-dot char.
    let split_at = trimmed
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(trimmed.len());
    let (number_part, suffix_part) = trimmed.split_at(split_at);

    if number_part.is_empty() {
        return Err(format!("missing number in size value {s:?}"));
    }

    let suffix = suffix_part.trim();
    // BORROW: explicit .as_str() on the lowercased temporary String for match scrutinee.
    let unit: u64 = match suffix.to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "kib" => KIB,
        "mib" => MIB,
        "gib" => GIB,
        "tib" => TIB,
        "kb" | "mb" | "gb" | "tb" => {
            return Err(format!(
                "decimal size unit {suffix:?} not supported (use binary units: KiB, MiB, GiB, TiB)"
            ));
        }
        _ => {
            return Err(format!(
                "unrecognized size unit {suffix:?} (expected B, KiB, MiB, GiB, TiB)"
            ));
        }
    };

    // Integer fast path — avoids any float casts.
    if !number_part.contains('.') {
        let n: u64 = number_part
            .parse()
            .map_err(|e| format!("invalid number in size value {s:?}: {e}"))?;
        return n
            .checked_mul(unit)
            .ok_or_else(|| format!("size value {s:?} overflows u64"));
    }

    // Fractional path: parse as f64, multiply, narrow to u64.
    let n: f64 = number_part
        .parse()
        .map_err(|e| format!("invalid number in size value {s:?}: {e}"))?;
    if !n.is_finite() || n < 0.0 {
        return Err(format!("invalid number in size value {s:?}"));
    }
    // CAST: u64 → f64. The `KIB`..`TIB` constants are powers of 2 ≤ 2^40,
    // exactly representable in an f64 mantissa (53 bits).
    #[allow(clippy::cast_precision_loss, clippy::as_conversions)]
    let unit_f = unit as f64;
    let bytes_f = n * unit_f;
    // CAST: u64 → f64 for the upper bound. `u64::MAX` rounds up to ≈1.8e19;
    // the comparison is conservative — values up to that f64 boundary pass.
    #[allow(clippy::cast_precision_loss, clippy::as_conversions)]
    let max_f = u64::MAX as f64;
    if !bytes_f.is_finite() || bytes_f < 0.0 || bytes_f > max_f {
        return Err(format!("size value {s:?} overflows u64"));
    }
    // CAST: f64 → u64. Range checked above; truncation toward zero is the
    // intended rounding mode for fractional bytes (`"0.5KiB"` → 512).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::as_conversions
    )]
    let bytes = bytes_f as u64;
    Ok(bytes)
}

// `format_size` lives in `src/format.rs` and is imported at the top of this
// file via `use format::format_size;`. Extraction (v0.10.1) was prompted by
// `src/gpu_check.rs` needing the same formatter for the `--check-gpu` verdict
// block; further binary-internal display helpers belong in that module.

/// Formats a [`SystemTime`] as a human-readable relative age string.
///
/// Buckets: `"< 1 hour"`, `"N hours ago"`, `"N days ago"`,
/// `"N months ago"`, `"N years ago"`.
///
/// [`SystemTime`]: std::time::SystemTime
fn format_age(time: std::time::SystemTime) -> String {
    const HOUR: u64 = 3600;
    const DAY: u64 = 86_400;
    const MONTH: u64 = 30 * DAY;
    const YEAR: u64 = 365 * DAY;

    let Ok(elapsed) = time.elapsed() else {
        return "\u{2014}".to_owned(); // clock skew or future timestamp
    };
    let secs = elapsed.as_secs();

    if secs < HOUR {
        "< 1 hour".to_owned()
    } else if secs < DAY {
        let hours = secs / HOUR;
        if hours == 1 {
            "1 hour ago".to_owned()
        } else {
            format!("{hours} hours ago")
        }
    } else if secs < MONTH {
        let days = secs / DAY;
        if days == 1 {
            "1 day ago".to_owned()
        } else {
            format!("{days} days ago")
        }
    } else if secs < YEAR {
        let months = secs / MONTH;
        if months == 1 {
            "1 month ago".to_owned()
        } else {
            format!("{months} months ago")
        }
    } else {
        let years = secs / YEAR;
        if years == 1 {
            "1 year ago".to_owned()
        } else {
            format!("{years} years ago")
        }
    }
}

/// Formats a [`Duration`] as a compact age string with
/// minute granularity (`"32s"`, `"5m"`, `"3h"`, `"2d"`).
///
/// Distinct from [`format_age`]: that one formats a [`SystemTime`] with
/// hour-or-coarser buckets for `du --age`'s day-to-day cache freshness;
/// `inspect --cache-headers`'s `Source:` line wants finer resolution for the
/// "I re-ran this five minutes ago" case the header cache specifically
/// targets, so it gets its own formatter rather than a `format_age` change
/// that would also affect `du --age`'s unrelated display.
///
/// [`SystemTime`]: std::time::SystemTime
fn format_short_age(age: std::time::Duration) -> String {
    const MINUTE: u64 = 60;
    const HOUR: u64 = 60 * MINUTE;
    const DAY: u64 = 24 * HOUR;

    let secs = age.as_secs();
    if secs < MINUTE {
        format!("{secs}s")
    } else if secs < HOUR {
        format!("{}m", secs / MINUTE)
    } else if secs < DAY {
        format!("{}h", secs / HOUR)
    } else {
        format!("{}d", secs / DAY)
    }
}

/// Resolves the flat-copy target directory from an optional `--output-dir`.
///
/// Falls back to the current working directory when no explicit directory is given.
///
/// # Errors
///
/// Returns [`FetchError::Io`] if the current directory cannot be determined.
fn resolve_flat_target(output_dir: Option<&Path>) -> Result<PathBuf, FetchError> {
    match output_dir {
        // BORROW: explicit .to_path_buf() for &Path → owned PathBuf
        Some(dir) => Ok(dir.to_path_buf()),
        None => std::env::current_dir().map_err(|e| FetchError::Io {
            path: PathBuf::from("."),
            source: e,
        }),
    }
}

/// Copies downloaded files to a flat directory layout.
///
/// Each file is copied from the HF cache to `{target_dir}/{basename}`.
///
/// # Errors
///
/// Returns [`FetchError::Io`] if directory creation or file copy fails.
fn flatten_files(
    file_map: &HashMap<String, PathBuf>,
    target_dir: &Path,
) -> Result<Vec<PathBuf>, FetchError> {
    // BORROW: explicit .to_path_buf() for &Path → owned PathBuf
    std::fs::create_dir_all(target_dir).map_err(|e| FetchError::Io {
        path: target_dir.to_path_buf(),
        source: e,
    })?;

    let mut flat_paths = Vec::with_capacity(file_map.len());
    for (filename, cache_path) in file_map {
        // BORROW: explicit .as_str() instead of Deref coercion
        let basename = Path::new(filename)
            .file_name()
            .unwrap_or(std::ffi::OsStr::new(filename.as_str()));
        let flat_path = target_dir.join(basename);
        // BORROW: explicit .clone() for owned PathBuf
        std::fs::copy(cache_path, &flat_path).map_err(|e| FetchError::Io {
            path: flat_path.clone(),
            source: e,
        })?;
        flat_paths.push(flat_path);
    }
    Ok(flat_paths)
}

/// Copies a single downloaded file to a flat directory layout.
///
/// # Errors
///
/// Returns [`FetchError::Io`] if directory creation or file copy fails.
fn flatten_single_file(cache_path: &Path, target_dir: &Path) -> Result<PathBuf, FetchError> {
    // BORROW: explicit .to_path_buf() for &Path → owned PathBuf
    std::fs::create_dir_all(target_dir).map_err(|e| FetchError::Io {
        path: target_dir.to_path_buf(),
        source: e,
    })?;

    let basename = cache_path
        .file_name()
        .unwrap_or(std::ffi::OsStr::new("file"));
    let flat_path = target_dir.join(basename);
    // BORROW: explicit .clone() for owned PathBuf
    std::fs::copy(cache_path, &flat_path).map_err(|e| FetchError::Io {
        path: flat_path.clone(),
        source: e,
    })?;
    Ok(flat_path)
}

/// Warns when `--filter` globs are redundant with the active `--preset`.
///
/// `*.safetensors` is not, with the preset of that name: it brings back the
/// files the preset leaves out.
fn warn_redundant_filters(preset: &Preset, filters: &[String]) {
    let (preset_globs, preset_name): (&[&str], &str) = match preset {
        Preset::Safetensors => (&["*.json", "*.txt"], "safetensors"),
        Preset::Gguf => (&["*.gguf", "*.json", "*.txt"], "gguf"),
        Preset::Npz => {
            let globs: &[&str] = &["*.npz", "*.npy", "config.yaml", "*.json", "*.txt"];
            (globs, "npz")
        }
        Preset::Pth => {
            let globs: &[&str] = &["pytorch_model*.bin", "*.json", "*.txt"];
            (globs, "pth")
        }
        Preset::ConfigOnly => (&["*.json", "*.txt", "*.md"], "config-only"),
    };
    for filter in filters {
        // BORROW: explicit .as_str() instead of Deref coercion
        if preset_globs.contains(&filter.as_str()) {
            eprintln!("warning: --filter \"{filter}\" is redundant with --preset {preset_name}");
        }
    }
}

/// Recursively sums the sizes of all files under `dir`.
///
/// Returns `0` if the directory cannot be read.
fn walk_dir_size(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total: u64 = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        // Classify without following, so a symlinked directory cannot send
        // this into a loop; file sizes are resolved through the link below.
        let Ok(link_meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if link_meta.is_dir() {
            total = total.saturating_add(walk_dir_size(&path));
        } else {
            // `cache::resolved_file_size`, not `metadata().len()`: a freshly
            // downloaded snapshot is symlinks into `blobs/` on the usual Unix
            // layout, and reading each link's own length made this summary
            // report a few dozen bytes for a multi-GiB download (or print
            // nothing, being guarded on `total_bytes > 0`). Same root cause
            // as issue #16.
            total = total.saturating_add(cache::resolved_file_size(&path).unwrap_or(0));
        }
    }
    total
}

/// Prints a download summary line showing total size, elapsed time, and throughput.
fn print_download_summary(path: &Path, elapsed: Duration) {
    let total_bytes = if path.is_dir() {
        walk_dir_size(path)
    } else {
        std::fs::metadata(path).map_or(0, |m| m.len())
    };
    let elapsed_secs = elapsed.as_secs_f64();
    if total_bytes > 0 && elapsed_secs > 0.0 {
        // CAST: u64 → f64, precision loss acceptable; display-only throughput
        #[allow(clippy::cast_precision_loss, clippy::as_conversions)]
        let throughput = total_bytes as f64 / elapsed_secs / (1024.0 * 1024.0);
        println!(
            "  {} in {:.1}s ({:.1} MiB/s)",
            format_size(total_bytes),
            elapsed_secs,
            throughput
        );
    }
}

/// Formats a download count with thousand separators (e.g., `1,234,567`).
fn format_downloads(n: u64) -> String {
    // BORROW: explicit .to_string() for u64 → String
    let s = n.to_string();
    let mut result = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            result.push(',');
        }
        result.push(ch);
    }
    result
}

#[cfg(test)]
#[allow(
    clippy::panic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;

    // ---------- walk_dir_size ----------

    #[test]
    fn walk_dir_size_sums_nested_regular_files() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("a.bin"), vec![b'a'; 100]).unwrap();
        std::fs::create_dir_all(tmp.path().join("sub")).unwrap();
        std::fs::write(tmp.path().join("sub/b.bin"), vec![b'b'; 50]).unwrap();

        assert_eq!(walk_dir_size(tmp.path()), 150);
    }

    /// A freshly downloaded snapshot is symlinks into `blobs/` on the usual
    /// Unix layout. Reading each link's own length made the post-download
    /// summary report a few dozen bytes for a multi-GiB download, or print
    /// nothing at all, being guarded on `total_bytes > 0`. Same root cause as
    /// issue #16.
    #[cfg(unix)]
    #[test]
    fn walk_dir_size_resolves_pointer_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("blob"), vec![b'x'; 1_000_000]).unwrap();
        let snap = tmp.path().join("snap");
        std::fs::create_dir_all(&snap).unwrap();
        std::os::unix::fs::symlink("../blob", snap.join("model.bin")).unwrap();

        assert_eq!(
            walk_dir_size(&snap),
            1_000_000,
            "must resolve to the target's size, not the link's"
        );
    }

    // ---------- is_auth_status_error / enrich_gated_content_error ----------

    #[test]
    fn auth_status_error_detects_401_and_403_http_errors() {
        let forbidden = FetchError::Http(
            "Range request for model-00002-of-00004.safetensors returned status 403 Forbidden"
                .to_owned(),
        );
        let unauthorized = FetchError::Http(
            "shard index request for org/model returned status 401 Unauthorized".to_owned(),
        );
        assert!(is_auth_status_error(&forbidden));
        assert!(is_auth_status_error(&unauthorized));
    }

    // ---------- count_column_width ----------

    #[test]
    fn count_column_width_grows_past_its_floor_only_when_a_count_needs_it() {
        // `FILES`: 5 wide until a repo holds 100,000 files.
        assert_eq!(count_column_width([99_999, 3].into_iter(), 5), 5);
        assert_eq!(count_column_width([100_000, 3].into_iter(), 5), 6);
        // `#`: 3 wide until the 1,000th row.
        assert_eq!(count_column_width(std::iter::once(999), 3), 3);
        assert_eq!(count_column_width(std::iter::once(1000), 3), 4);
        // No counts at all: the floor.
        assert_eq!(count_column_width(std::iter::empty(), 5), 5);
    }

    // ---------- du_repo_gap_note ----------

    #[test]
    fn du_repo_gap_note_names_shared_blobs_when_the_listing_is_larger() {
        // Less on disk than listed: symlinked entries sharing one blob. This
        // wins over a partial download, which only ever adds bytes on disk.
        for has_partial in [false, true] {
            let note = du_repo_gap_note(6144, 3072, has_partial);
            assert!(note.contains("share their bytes on disk"), "{note}");
            assert!(!note.contains("holds more on disk"), "{note}");
        }
    }

    #[test]
    fn du_repo_gap_note_names_the_extra_bytes_when_disk_is_larger() {
        let partial = du_repo_gap_note(1024, 10240, true);
        assert!(
            partial.contains("an unfinished download's temp files"),
            "{partial}"
        );
        let copies = du_repo_gap_note(3072, 6144, false);
        for cause in [
            "a second copy of each (as on Windows)",
            "blobs that no snapshot points at",
            "refs/ and hf-fm's header cache",
        ] {
            assert!(copies.contains(cause), "{cause:?} missing from {copies}");
        }
        for note in [partial, copies] {
            assert!(
                note.starts_with("the repo holds more on disk than the files listed above"),
                "{note}"
            );
        }
    }

    // ---------- dot_leader ----------

    #[test]
    fn dot_leader_stops_two_spaces_short_of_a_full_width_size() {
        // The size column starts 9 columns on, and the size fills it. The
        // previous filler put its last dot flush against the size.
        assert_eq!(dot_leader(9, 9), "   .  .  ");
    }

    #[test]
    fn dot_leader_runs_into_the_column_of_a_narrower_size() {
        // The size column starts 9 columns on, and the size is 1, 2 or 3
        // characters narrower than the column, so it starts further right.
        // The previous filler stopped at the column and left a blank run.
        assert_eq!(dot_leader(10, 9), "   .  .   ");
        assert_eq!(dot_leader(11, 9), "   .  .    ");
        assert_eq!(dot_leader(12, 9), "   .  .  .  ");
    }

    #[test]
    fn dot_leader_is_blank_when_there_is_no_room_for_a_dot() {
        assert_eq!(dot_leader(2, 2), "  ");
        assert_eq!(dot_leader(4, 4), "    ");
    }

    #[test]
    fn dot_leader_dots_line_up_across_branch_lines() {
        // Branch lines whose repo ids end at different columns, before a
        // size column starting at column 40, with sizes from full width
        // down to 5 characters narrower. Every dot must land on one
        // 3-column grid, keep two spaces after the repo id, and stop two to
        // four spaces before the size.
        let size_column = 40;
        for repo_end in 20..=38 {
            for narrower in 0..=5 {
                let to_size_column = size_column - repo_end;
                let leader = dot_leader(to_size_column + narrower, to_size_column);
                assert_eq!(leader.len(), to_size_column + narrower, "{leader:?}");
                assert!(leader.starts_with("  "), "{leader:?}");
                for (j, c) in leader.char_indices() {
                    if c == '.' {
                        assert_eq!((repo_end + j) % 3, size_column % 3, "{leader:?}");
                    }
                }
                if let Some(last) = leader.rfind('.') {
                    let gap = leader.len() - last - 1;
                    assert!((2..=4).contains(&gap), "gap {gap} in {leader:?}");
                }
            }
        }
    }

    // ---------- matches_filter (case-insensitive substring) ----------

    #[test]
    fn matches_filter_is_case_insensitive() {
        // Exact-case substring still matches — no regression vs the old
        // case-sensitive `contains`.
        assert!(matches_filter(
            "model.layers.0.mlp.down_proj.weight",
            "layers.0"
        ));
        // Mixed-/upper-case pattern now matches a lower-case name: the v0.10.6
        // alignment with the case-insensitive `inspect --pick` contract.
        assert!(matches_filter(
            "model.layers.0.mlp.down_proj.weight",
            "Layers.0"
        ));
        assert!(matches_filter(
            "model.layers.0.mlp.down_proj.weight",
            "LAYERS"
        ));
        // Upper-case name, lower-case pattern (GGUF `blk.` style).
        assert!(matches_filter("BLK.0.ATTN_Q.weight", "blk.0"));
        // Non-substring still fails.
        assert!(!matches_filter("model.embed_tokens.weight", "layers.0"));
        // Empty pattern is a substring of every name.
        assert!(matches_filter("anything", ""));
    }

    #[test]
    fn auth_status_error_ignores_other_errors() {
        let not_found = FetchError::Http(
            "Range request for x.safetensors returned status 404 Not Found".to_owned(),
        );
        let io_like = FetchError::InvalidArgument("403 in a filename is not a status".to_owned());
        assert!(!is_auth_status_error(&not_found));
        assert!(!is_auth_status_error(&io_like));
    }

    #[test]
    fn enrich_gated_content_error_passes_non_auth_errors_through() {
        // Non-401/403 errors must come back untouched (and without any
        // network probe — the early return precedes the metadata fetch).
        let original =
            FetchError::Http("Range request for x returned status 404 Not Found".to_owned());
        let enriched = enrich_gated_content_error(original, "org/model", None);
        assert!(
            matches!(&enriched, FetchError::Http(msg) if msg.contains("404")),
            "expected the original Http error to pass through, got: {enriched}"
        );
    }

    // ---------- narrow_pick_candidates / parse_pick_input ----------

    fn sample_listing() -> Vec<(String, u64)> {
        vec![
            ("model-00001-of-00002.safetensors".to_owned(), 100),
            ("model-00002-of-00002.safetensors".to_owned(), 200),
            ("params.npz".to_owned(), 50),
            (
                "transformer/demonCORESFWNSFW_fluxV13.safetensors".to_owned(),
                300,
            ),
        ]
    }

    #[test]
    fn narrow_pick_candidates_no_needle_keeps_all() {
        let entries = sample_listing();
        assert_eq!(narrow_pick_candidates(&entries, None).len(), entries.len());
    }

    #[test]
    fn narrow_pick_candidates_substring_is_case_insensitive() {
        let entries = sample_listing();
        let hits = narrow_pick_candidates(&entries, Some("demoncore"));
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].0,
            "transformer/demonCORESFWNSFW_fluxV13.safetensors"
        );
    }

    #[test]
    fn narrow_pick_candidates_matches_path_prefix_too() {
        // The substring contract covers the full repo-relative name,
        // directories included.
        let entries = sample_listing();
        let hits = narrow_pick_candidates(&entries, Some("TRANSFORMER/"));
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn narrow_pick_candidates_multiple_matches_preserve_order() {
        let entries = sample_listing();
        let hits = narrow_pick_candidates(&entries, Some("model-0000"));
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, "model-00001-of-00002.safetensors");
        assert_eq!(hits[1].0, "model-00002-of-00002.safetensors");
    }

    #[test]
    fn narrow_pick_candidates_no_match_is_empty() {
        let entries = sample_listing();
        let hits = narrow_pick_candidates(&entries, Some("gguf"));
        assert!(
            hits.is_empty(),
            "no listing entry is a .gguf, so the filter must match nothing, got {hits:?}"
        );
    }

    #[test]
    fn parse_pick_input_accepts_in_range_with_whitespace() {
        assert_eq!(parse_pick_input("2", 3), Some(2));
        assert_eq!(parse_pick_input("  3 \n", 3), Some(3));
        assert_eq!(parse_pick_input("1", 1), Some(1));
    }

    #[test]
    fn parse_pick_input_rejects_zero_out_of_range_and_garbage() {
        assert_eq!(parse_pick_input("0", 3), None);
        assert_eq!(parse_pick_input("4", 3), None);
        assert_eq!(parse_pick_input("foo", 3), None);
        assert_eq!(parse_pick_input("-1", 3), None);
        assert_eq!(parse_pick_input("2.5", 3), None);
        assert_eq!(parse_pick_input("", 3), None);
    }

    // ---------- multi_file_source_label ----------

    #[test]
    fn multi_file_source_label_empty_is_unknown() {
        assert_eq!(multi_file_source_label(&[]), "unknown");
    }

    #[test]
    fn multi_file_source_label_all_cached() {
        use inspect::InspectSource::Cached;
        assert_eq!(multi_file_source_label(&[Cached, Cached]), "cached");
    }

    #[test]
    fn multi_file_source_label_all_remote() {
        use inspect::InspectSource::Remote;
        assert_eq!(multi_file_source_label(&[Remote, Remote, Remote]), "remote");
    }

    #[test]
    fn multi_file_source_label_mixed_reports_counts() {
        use inspect::InspectSource::{Cached, Remote};
        assert_eq!(
            multi_file_source_label(&[Cached, Remote, Remote]),
            "mixed (1 cached, 2 remote)"
        );
    }

    #[test]
    fn multi_file_source_label_single_cached() {
        use inspect::InspectSource::Cached;
        assert_eq!(multi_file_source_label(&[Cached]), "cached");
    }

    // ---------- parse_size_arg ----------

    #[test]
    fn parse_size_arg_plain_integer() {
        assert_eq!(parse_size_arg("1024").unwrap(), 1024);
        assert_eq!(parse_size_arg("0").unwrap(), 0);
    }

    #[test]
    fn parse_size_arg_bytes_suffix() {
        assert_eq!(parse_size_arg("512B").unwrap(), 512);
        assert_eq!(parse_size_arg("512b").unwrap(), 512);
    }

    #[test]
    fn parse_size_arg_binary_suffixes() {
        assert_eq!(parse_size_arg("1KiB").unwrap(), 1024);
        assert_eq!(parse_size_arg("1MiB").unwrap(), 1024 * 1024);
        assert_eq!(parse_size_arg("1GiB").unwrap(), 1024 * 1024 * 1024);
        assert_eq!(parse_size_arg("1TiB").unwrap(), 1024_u64.pow(4));
    }

    #[test]
    fn parse_size_arg_case_insensitive() {
        assert_eq!(parse_size_arg("5gib").unwrap(), 5 * 1024 * 1024 * 1024);
        assert_eq!(parse_size_arg("5GIB").unwrap(), 5 * 1024 * 1024 * 1024);
        assert_eq!(parse_size_arg("5GiB").unwrap(), 5 * 1024 * 1024 * 1024);
    }

    #[test]
    fn parse_size_arg_whitespace_tolerant() {
        assert_eq!(parse_size_arg("  5GiB  ").unwrap(), 5 * 1024 * 1024 * 1024);
        assert_eq!(parse_size_arg("5  GiB").unwrap(), 5 * 1024 * 1024 * 1024);
    }

    #[test]
    fn parse_size_arg_fractional() {
        assert_eq!(
            parse_size_arg("1.5GiB").unwrap(),
            1024 * 1024 * 1024 * 3 / 2
        );
        assert_eq!(parse_size_arg("0.5KiB").unwrap(), 512);
        assert_eq!(parse_size_arg(".5MiB").unwrap(), 512 * 1024);
    }

    #[test]
    fn parse_size_arg_rejects_decimal_suffix() {
        for input in ["5KB", "5MB", "5GB", "5TB", "5gb"] {
            let err = parse_size_arg(input).unwrap_err();
            assert!(
                err.contains("decimal size unit") && err.contains("binary units"),
                "input {input:?} should be rejected as decimal, got: {err}"
            );
        }
    }

    #[test]
    fn parse_size_arg_rejects_unknown_suffix() {
        let err = parse_size_arg("5xyz").unwrap_err();
        assert!(err.contains("unrecognized size unit"), "got: {err}");
    }

    #[test]
    fn parse_size_arg_rejects_empty() {
        assert!(parse_size_arg("").unwrap_err().contains("empty"));
        assert!(parse_size_arg("   ").unwrap_err().contains("empty"));
    }

    #[test]
    fn parse_size_arg_rejects_missing_digits() {
        assert!(
            parse_size_arg("GiB")
                .unwrap_err()
                .contains("missing number")
        );
        assert!(
            parse_size_arg("-5GiB")
                .unwrap_err()
                .contains("missing number")
        );
    }

    #[test]
    fn parse_size_arg_rejects_malformed_number() {
        assert!(parse_size_arg("1.2.3GiB").is_err());
    }

    #[test]
    fn parse_size_arg_overflow() {
        // Integer overflow path: 2^54 KiB > u64::MAX.
        let huge = format!("{}KiB", u64::MAX);
        assert!(
            parse_size_arg(huge.as_str())
                .unwrap_err()
                .contains("overflow")
        );
    }

    // ---------- gc fixtures ----------

    use std::time::{Duration, SystemTime};

    fn make_summary(
        repo_id: &str,
        size: u64,
        mtime: Option<SystemTime>,
        has_partial: bool,
    ) -> cache::CachedModelSummary {
        cache::CachedModelSummary {
            repo_id: repo_id.to_owned(),
            file_count: 1,
            total_size: size,
            shared_size: 0,
            has_partial,
            // A partial is taken to be as fresh as the repo, which is how
            // these fixtures model an active download.
            partial_modified: if has_partial { mtime } else { None },
            last_modified: mtime,
            gguf_size_range: None,
            repo_type: cache::RepoType::Model,
            duplicated_bytes: 0,
            relocated_to: None,
        }
    }

    /// Returns a fixed reference point so tests aren't sensitive to wall clock.
    fn fixed_now() -> SystemTime {
        // SystemTime::UNIX_EPOCH + 1_700_000_000 secs ≈ Nov 2023.
        SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000)
    }

    // ---------- select_age_evictions ----------

    #[test]
    fn select_age_evictions_skips_none_mtime() {
        let summaries = [make_summary("a/b", 100, None, false)];
        let set = select_age_evictions(&summaries, 86_400, fixed_now());
        assert!(set.is_empty(), "None mtime must not be age-evicted");
    }

    #[test]
    fn select_age_evictions_skips_future_mtime() {
        let now = fixed_now();
        let future = now + Duration::from_secs(86_400);
        let summaries = [make_summary("a/b", 100, Some(future), false)];
        let set = select_age_evictions(&summaries, 0, now);
        assert!(
            set.is_empty(),
            "future-dated mtime should be treated as age 0, not selected"
        );
    }

    #[test]
    fn select_age_evictions_includes_older_excludes_recent() {
        let now = fixed_now();
        let old = now - Duration::from_secs(86_400 * 31);
        let recent = now - Duration::from_secs(86_400 * 5);
        let summaries = [
            make_summary("old/repo", 100, Some(old), false),
            make_summary("recent/repo", 100, Some(recent), false),
        ];
        let set = select_age_evictions(&summaries, 86_400 * 30, now);
        assert!(set.contains("old/repo"));
        assert!(!set.contains("recent/repo"));
    }

    #[test]
    fn select_age_evictions_zero_threshold_evicts_everything_with_known_mtime() {
        let now = fixed_now();
        let summaries = [
            make_summary("a/b", 100, Some(now - Duration::from_secs(1)), false),
            make_summary("c/d", 100, None, false),
        ];
        let set = select_age_evictions(&summaries, 0, now);
        assert!(set.contains("a/b"));
        assert!(
            !set.contains("c/d"),
            "None mtime still skipped at threshold 0"
        );
    }

    // ---------- compute_gc_plan ----------

    fn empty_criteria() -> GcCriteria {
        GcCriteria {
            older_than_secs: None,
            max_size: None,
            except: HashSet::new(),
        }
    }

    /// A repo whose cache entry is a link to another directory is never
    /// evicted, by age or by budget: its bytes are not here to free.
    #[test]
    fn compute_gc_plan_skips_a_relocated_repo() {
        let now = fixed_now();
        let mut moved = make_summary(
            "old/moved",
            5_000,
            Some(now - Duration::from_secs(86_400 * 60)),
            false,
        );
        moved.relocated_to = Some(PathBuf::from("elsewhere/models--old--moved"));
        let summaries = [
            moved,
            make_summary(
                "old/here",
                1_000,
                Some(now - Duration::from_secs(86_400 * 60)),
                false,
            ),
        ];
        let mut crit = empty_criteria();
        crit.older_than_secs = Some(86_400 * 30);
        crit.max_size = Some(1);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);

        let evicted: Vec<&str> = plan.evict.iter().map(|e| e.repo_id.as_str()).collect();
        assert_eq!(evicted, ["old/here"]);
        let skipped: Vec<&str> = plan
            .skipped_relocated
            .iter()
            .map(|e| e.repo_id.as_str())
            .collect();
        assert_eq!(skipped, ["old/moved"]);
        assert_eq!(
            plan.size_before, 6_000,
            "it still counts in the cache's size"
        );
    }

    /// A file on the Hub that was never downloaded reads `not cached`, which
    /// is what it is, rather than `MISSING`, which read as "lost".
    #[test]
    fn verify_says_not_cached_for_a_file_never_downloaded() {
        let line = format_verify_line("tf_model.h5", 0, &cache::VerifyStatus::Missing, 12);
        assert!(line.ends_with("  not cached"), "got {line:?}");
        assert!(!line.contains("MISSING"), "got {line:?}");
    }

    /// A large file the Hub gives no SHA-256 for is counted apart from the
    /// small git-stored ones, and warned about; without one, the summary is
    /// what it was before v0.14.5.
    #[test]
    fn verify_counts_the_large_files_it_could_not_check() {
        let file = |size, status| cache::FileVerification {
            // BORROW: explicit .to_owned() for &str → owned String
            filename: "f".to_owned(),
            size,
            status,
        };
        let mut results = vec![
            file(5, cache::VerifyStatus::Ok),
            file(5, cache::VerifyStatus::Skipped),
            file(5, cache::VerifyStatus::Missing),
        ];
        let totals = VerifyTotals::of(&results);
        assert_eq!(
            totals.summary(),
            "3 files: 1 SHA256 OK, 0 mismatch, 1 skipped, 1 not cached"
        );
        assert_eq!(totals.warning(), None);

        results.push(file(3 << 30, cache::VerifyStatus::NoSha256));
        let totals = VerifyTotals::of(&results);
        assert_eq!(
            totals.summary(),
            "4 files: 1 SHA256 OK, 0 mismatch, 1 skipped, 1 not cached, 1 not checked (3.00 GiB)"
        );
        let warning = totals.warning().unwrap();
        assert!(
            warning.starts_with("warning: 1 file (3.00 GiB) could not be checked"),
            "{warning}"
        );
        let line = format_verify_line("m.bin", 3 << 30, &cache::VerifyStatus::NoSha256, 5);
        assert!(line.contains("NOT CHECKED"), "{line}");
    }

    /// `--strict` fails only when asked to and when a link does not resolve,
    /// and its error counts them in the right number.
    #[test]
    fn strict_verdict_counts_the_links_that_do_not_resolve() {
        assert!(strict_verdict(false, 2).is_ok(), "off, it never fails");
        assert!(strict_verdict(true, 0).is_ok(), "nothing to report");
        let one = strict_verdict(true, 1).unwrap_err().to_string();
        assert!(
            one.contains("1 repo is behind a link that does not resolve (--strict)"),
            "got {one:?}"
        );
        let two = strict_verdict(true, 2).unwrap_err().to_string();
        assert!(
            two.contains("2 repos are behind links that do not resolve (--strict)"),
            "got {two:?}"
        );
    }

    #[test]
    fn resolve_index_is_one_based_and_bounded_by_the_listing() {
        let summaries = [
            make_summary("org/first", 3, None, false),
            make_summary("org/second", 2, None, false),
        ];

        assert_eq!(
            resolve_index(1, &summaries).unwrap(),
            (cache::RepoType::Model, "org/first".to_owned())
        );
        assert_eq!(
            resolve_index(2, &summaries).unwrap().1,
            "org/second".to_owned()
        );
        for n in [0, 3] {
            let err = resolve_index(n, &summaries).unwrap_err().to_string();
            assert!(
                err.contains(&format!("index {n} is out of range (cache has 2 repos")),
                "{err}"
            );
        }
    }

    /// A second directory on a different volume from `reference`, when the
    /// machine has one: `D:\` on Windows, `/dev/shm` on Linux. `None` (and the
    /// test returns) on a machine with a single volume.
    fn tempdir_on_another_volume(reference: &Path) -> Option<tempfile::TempDir> {
        let candidates: [&str; 3] = [r"D:\", r"E:\", "/dev/shm"];
        let home = cache::volume_label(&std::fs::canonicalize(reference).ok()?)?;
        candidates.iter().find_map(|root| {
            let dir = tempfile::Builder::new().tempdir_in(root).ok()?;
            let label = cache::volume_label(&std::fs::canonicalize(dir.path()).ok()?)?;
            (label != home).then_some(dir)
        })
    }

    /// The path behind `By volume:`: a relocated repo's own bytes go to its
    /// target's volume, everything else (and the shared store) stays on the
    /// cache's, and the result is largest first. Needs a second volume.
    #[test]
    fn volume_totals_split_a_relocated_repos_own_bytes_from_the_cache_volume() {
        let cache_root = tempfile::tempdir().unwrap();
        let cache_dir = cache_root.path().join("hub");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let Some(elsewhere) = tempdir_on_another_volume(&cache_dir) else {
            eprintln!("skipped: this machine has no second volume to place a target on");
            return;
        };
        let target = elsewhere.path().join("models--org--moved");
        std::fs::create_dir_all(&target).unwrap();
        let home = cache::volume_label(&std::fs::canonicalize(&cache_dir).unwrap()).unwrap();
        let away = cache::volume_label(&std::fs::canonicalize(&target).unwrap()).unwrap();

        // (total, shared, relocated_to): a relocated repo of 100 bytes, and a
        // local one of 50 of which 10 are in the shared store (7 bytes).
        let repos = [(100_u64, 0_u64, Some(target.as_path())), (50, 10, None)];
        let volumes = volume_totals(repos.iter().copied(), 7, &cache_dir).unwrap();

        // Local: 7 (store) + 50 - 10 = 47; away: 100. Largest first.
        assert_eq!(volumes, vec![(away, 100), (home, 47)]);
        let total: u64 = volumes.iter().map(|&(_, bytes)| bytes).sum();
        assert_eq!(
            total,
            cache_bytes_on_disk(repos.iter().map(|&(t, sh, _)| (t, sh)), 7),
            "the split adds up to the cache's total"
        );
    }

    #[test]
    fn volume_totals_stay_silent_when_the_cache_is_on_one_volume() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().join("hub");
        std::fs::create_dir_all(&cache_dir).unwrap();

        // One volume: nothing to split, whatever the repos are.
        let plain = [(100_u64, 0_u64, None), (50, 10, None)];
        assert_eq!(
            volume_totals(plain.iter().copied(), 7, &cache_dir),
            None,
            "a cache on one volume prints no per-volume line"
        );

        // A relocated repo on another volume is only checkable where one
        // exists; the bookkeeping that is not is covered above.
        let same_volume_target = tmp.path();
        let linked = [(100_u64, 0_u64, Some(same_volume_target))];
        assert_eq!(
            volume_totals(linked.iter().copied(), 0, &cache_dir),
            None,
            "a relocated repo on the cache's own volume does not split it"
        );

        // A target that cannot be reached adds no volume: an unplugged disk
        // must not grow a `D: 0 B` cell where there was none.
        let gone = tmp.path().join("gone").join("models--org--name");
        let dangling = [(0_u64, 0_u64, Some(gone.as_path()))];
        assert_eq!(
            volume_totals(dangling.iter().copied(), 0, &cache_dir),
            None,
            "a dangling target is not a volume of its own"
        );
    }

    #[test]
    fn volume_of_labels_a_letterless_volume_by_its_name_and_skips_a_missing_one() {
        let volume = Path::new(r"\\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}\hf-cache\x");
        assert_eq!(
            volume_of(volume, None, false),
            None,
            "a target that cannot be reached has no label"
        );
        #[cfg(windows)]
        {
            assert_eq!(
                volume_of(volume, Some(PathBuf::from(r"\\?\D:\hf-cache\x")), true).as_deref(),
                Some("D:"),
                "a volume with a letter is labelled by it"
            );
            assert_eq!(
                volume_of(volume, None, true).as_deref(),
                Some(r"\\?\Volume{8061e7a2-67ea-4338-9a52-5db11332ee1e}"),
                "a volume with no letter is labelled by the volume its link names"
            );
        }
    }

    #[test]
    fn dangling_reason_tells_a_volume_link_s_causes_apart() {
        assert_eq!(
            dangling_reason(Path::new(
                r"\\?\Volume{00000000-1111-2222-3333-444444444444}\hf-cache\x"
            )),
            "the volume it names is not connected"
        );
        assert_eq!(
            dangling_reason(Path::new(r"D:\hf-cache\x")),
            "its disk may be unplugged or have another drive letter",
            "a drive-letter link keeps the wording of v0.13.1"
        );
    }

    #[test]
    fn compute_gc_plan_age_only() {
        let now = fixed_now();
        let summaries = [
            make_summary(
                "old/a",
                1_000,
                Some(now - Duration::from_secs(86_400 * 60)),
                false,
            ),
            make_summary(
                "new/b",
                2_000,
                Some(now - Duration::from_secs(86_400 * 5)),
                false,
            ),
        ];
        let mut crit = empty_criteria();
        crit.older_than_secs = Some(86_400 * 30);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        assert_eq!(plan.evict.len(), 1);
        assert_eq!(plan.evict[0].repo_id, "old/a");
        assert_eq!(plan.size_before, 3_000);
        assert_eq!(plan.size_after, 2_000);
        assert!(!plan.budget_shortfall);
    }

    #[test]
    fn compute_gc_plan_size_only_oldest_first() {
        let now = fixed_now();
        let summaries = [
            make_summary(
                "newest/c",
                500,
                Some(now - Duration::from_secs(86_400)),
                false,
            ),
            make_summary(
                "oldest/a",
                400,
                Some(now - Duration::from_secs(86_400 * 30)),
                false,
            ),
            make_summary(
                "middle/b",
                300,
                Some(now - Duration::from_secs(86_400 * 10)),
                false,
            ),
        ];
        let mut crit = empty_criteria();
        crit.max_size = Some(700); // total 1200, must drop ≥ 500.
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        // Oldest evicted first, then middle (300+400=700 freed; 1200-700=500 ≤ 700).
        assert_eq!(plan.evict.len(), 2);
        assert_eq!(plan.evict[0].repo_id, "oldest/a");
        assert_eq!(plan.evict[1].repo_id, "middle/b");
        assert_eq!(plan.size_after, 500);
        assert!(!plan.budget_shortfall);
    }

    #[test]
    fn compute_gc_plan_combined_age_first_then_budget() {
        let now = fixed_now();
        let summaries = [
            make_summary(
                "ancient/a",
                100,
                Some(now - Duration::from_secs(86_400 * 90)),
                false,
            ),
            make_summary(
                "old/b",
                100,
                Some(now - Duration::from_secs(86_400 * 60)),
                false,
            ),
            make_summary(
                "midage/c",
                400,
                Some(now - Duration::from_secs(86_400 * 20)),
                false,
            ),
            make_summary(
                "fresh/d",
                400,
                Some(now - Duration::from_secs(86_400)),
                false,
            ),
        ];
        let mut crit = empty_criteria();
        crit.older_than_secs = Some(86_400 * 30); // catches ancient + old.
        crit.max_size = Some(500); // after age: total 1000-200=800; need 800-500=300 more.
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        // Age step removes ancient + old (200 freed). Budget step adds midage (400)
        // → cache_after = 1000-200-400 = 400 ≤ 500.
        let evicted_ids: Vec<&str> = plan.evict.iter().map(|e| e.repo_id.as_str()).collect();
        assert_eq!(evicted_ids, vec!["ancient/a", "old/b", "midage/c"]);
        assert_eq!(plan.size_after, 400);
        assert!(!plan.budget_shortfall);
    }

    #[test]
    fn compute_gc_plan_except_protects_repo() {
        let now = fixed_now();
        let summaries = [
            make_summary(
                "old/a",
                500,
                Some(now - Duration::from_secs(86_400 * 60)),
                false,
            ),
            make_summary(
                "old/b",
                500,
                Some(now - Duration::from_secs(86_400 * 60)),
                false,
            ),
        ];
        let mut crit = empty_criteria();
        crit.older_than_secs = Some(86_400 * 30);
        crit.except = HashSet::from(["old/a".to_owned()]);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        assert_eq!(plan.evict.len(), 1);
        assert_eq!(plan.evict[0].repo_id, "old/b");
        assert_eq!(plan.protected.len(), 1);
        assert_eq!(plan.protected[0].repo_id, "old/a");
    }

    #[test]
    fn compute_gc_plan_except_causes_budget_shortfall() {
        let now = fixed_now();
        let summaries = [
            make_summary(
                "huge/a",
                1_000,
                Some(now - Duration::from_secs(86_400)),
                false,
            ),
            make_summary(
                "tiny/b",
                10,
                Some(now - Duration::from_secs(86_400 * 60)),
                false,
            ),
        ];
        let mut crit = empty_criteria();
        crit.max_size = Some(500); // unreachable while huge/a is protected.
        crit.except = HashSet::from(["huge/a".to_owned()]);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        // tiny/b gets evicted; huge/a stays → cache = 1000 > 500.
        assert_eq!(plan.evict.len(), 1);
        assert!(plan.budget_shortfall);
    }

    #[test]
    fn compute_gc_plan_skips_fresh_partial() {
        let now = fixed_now();
        let summaries = [make_summary(
            "active/repo",
            1_000,
            Some(now - Duration::from_secs(60 * 30)), // 30 min ago
            true,
        )];
        let mut crit = empty_criteria();
        crit.max_size = Some(0);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        assert!(plan.evict.is_empty());
        assert_eq!(plan.skipped_partials.len(), 1);
        assert!(plan.budget_shortfall);
    }

    #[test]
    fn compute_gc_plan_evicts_stale_partial() {
        let now = fixed_now();
        let summaries = [make_summary(
            "stale/repo",
            1_000,
            Some(now - Duration::from_secs(86_400 * 60)),
            true, // partial, but 60 days old → stale.
        )];
        let mut crit = empty_criteria();
        crit.older_than_secs = Some(86_400 * 30);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        assert_eq!(plan.evict.len(), 1);
        assert!(plan.skipped_partials.is_empty());
    }

    #[test]
    fn compute_gc_plan_counts_the_shared_store_once_and_frees_only_own_bytes() {
        // Two repos each hold 1000 bytes of their own and link the same
        // 5000-byte payload in huggingface_hub's shared blob store.
        let now = fixed_now();
        let old = Some(now - Duration::from_secs(86_400 * 60));
        let mut a = make_summary("shared/a", 6_000, old, false);
        a.shared_size = 5_000;
        let mut b = make_summary("shared/b", 6_000, old, false);
        b.shared_size = 5_000;
        let summaries = [a, b];

        let mut crit = empty_criteria();
        crit.max_size = Some(6_000);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 5_000);
        // 1000 + 1000 + the store once, not 6000 + 6000.
        assert_eq!(plan.size_before, 7_000);
        assert_eq!(plan.shared_store, 5_000);
        // One eviction frees its 1000 own bytes, which meets the budget.
        assert_eq!(plan.evict.len(), 1);
        assert_eq!(plan.evict[0].size, 1_000);
        assert_eq!(plan.size_after, 6_000);
        assert!(!plan.budget_shortfall);

        // Below the store's own size, evicting repos cannot meet the budget.
        crit.max_size = Some(4_000);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 5_000);
        assert_eq!(plan.evict.len(), 2);
        assert_eq!(plan.size_after, 5_000);
        assert!(plan.budget_shortfall);
    }

    #[test]
    fn compute_gc_plan_spares_a_fresh_partial_in_a_repo_with_old_snapshots() {
        // The repo's snapshot files are 60 days old, but a download into it
        // wrote its temp file 5 minutes ago. Until v0.12.2 the guard read
        // the snapshot age, saw a stale repo, and evicted it mid-download.
        let now = fixed_now();
        let mut summary = make_summary(
            "old/but-downloading",
            1_000,
            Some(now - Duration::from_secs(86_400 * 60)),
            true,
        );
        summary.partial_modified = Some(now - Duration::from_secs(60 * 5));
        let mut crit = empty_criteria();
        crit.older_than_secs = Some(86_400 * 30);
        let plan = compute_gc_plan(&[summary], &crit, now, false, 0);
        assert!(
            plan.evict.is_empty(),
            "an active download must not be evicted"
        );
        assert_eq!(plan.skipped_partials.len(), 1);
    }

    #[test]
    fn compute_gc_plan_deterministic_order_on_tied_mtime() {
        let now = fixed_now();
        let mtime = Some(now - Duration::from_secs(86_400 * 60));
        // Insertion order is reversed alphabetically; expect output sorted ascending.
        let summaries = [
            make_summary("zzz/last", 100, mtime, false),
            make_summary("aaa/first", 100, mtime, false),
            make_summary("mmm/middle", 100, mtime, false),
        ];
        let mut crit = empty_criteria();
        crit.older_than_secs = Some(86_400 * 30);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        let order: Vec<&str> = plan.evict.iter().map(|e| e.repo_id.as_str()).collect();
        assert_eq!(order, vec!["aaa/first", "mmm/middle", "zzz/last"]);
    }

    #[test]
    fn compute_gc_plan_lists_kept_when_flag_set() {
        let now = fixed_now();
        let summaries = [
            make_summary(
                "old/a",
                100,
                Some(now - Duration::from_secs(86_400 * 60)),
                false,
            ),
            make_summary("new/b", 100, Some(now - Duration::from_secs(86_400)), false),
        ];
        let mut crit = empty_criteria();
        crit.older_than_secs = Some(86_400 * 30);
        let plan = compute_gc_plan(&summaries, &crit, now, true, 0);
        assert_eq!(plan.kept.len(), 1);
        assert_eq!(plan.kept[0].repo_id, "new/b");
    }

    #[test]
    fn compute_gc_plan_omits_kept_by_default() {
        let now = fixed_now();
        let summaries = [
            make_summary(
                "old/a",
                100,
                Some(now - Duration::from_secs(86_400 * 60)),
                false,
            ),
            make_summary("new/b", 100, Some(now - Duration::from_secs(86_400)), false),
        ];
        let mut crit = empty_criteria();
        crit.older_than_secs = Some(86_400 * 30);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        assert!(
            plan.kept.is_empty(),
            "kept list should be empty when list_kept=false"
        );
    }

    #[test]
    fn compute_gc_plan_zero_byte_repo_handled() {
        let now = fixed_now();
        let summaries = [
            make_summary(
                "empty/a",
                0,
                Some(now - Duration::from_secs(86_400 * 60)),
                false,
            ),
            make_summary(
                "real/b",
                100,
                Some(now - Duration::from_secs(86_400 * 60)),
                false,
            ),
        ];
        let mut crit = empty_criteria();
        crit.older_than_secs = Some(86_400 * 30);
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        assert_eq!(plan.evict.len(), 2);
        assert_eq!(plan.size_before, 100);
        assert_eq!(plan.size_after, 0);
    }

    #[test]
    fn compute_gc_plan_unknown_mtime_sorted_first_for_budget() {
        let now = fixed_now();
        let summaries = [
            make_summary(
                "known/a",
                400,
                Some(now - Duration::from_secs(86_400 * 30)),
                false,
            ),
            make_summary("unknown/b", 400, None, false),
        ];
        let mut crit = empty_criteria();
        crit.max_size = Some(500); // total 800, drop ≥ 300.
        let plan = compute_gc_plan(&summaries, &crit, now, false, 0);
        // unknown/b evicted first (None < Some).
        assert_eq!(plan.evict.len(), 1);
        assert_eq!(plan.evict[0].repo_id, "unknown/b");
    }

    // ---------- diff --dtypes ----------

    fn make_tensor_info(
        name: &str,
        dtype: &str,
        shape: Vec<usize>,
        byte_len: u64,
    ) -> inspect::TensorInfo {
        inspect::TensorInfo {
            name: name.to_owned(),
            dtype: dtype.to_owned(),
            shape,
            data_offsets: (0, byte_len),
        }
    }

    #[test]
    fn compute_dtype_groups_generic_works_with_hashmap_values() {
        let mut map: HashMap<String, inspect::TensorInfo> = HashMap::new();
        map.insert(
            "a".to_owned(),
            make_tensor_info("a", "BF16", vec![100, 100], 20_000),
        );
        map.insert(
            "b".to_owned(),
            make_tensor_info("b", "BF16", vec![50, 50], 5_000),
        );
        map.insert(
            "c".to_owned(),
            make_tensor_info("c", "F32", vec![10, 10], 400),
        );

        let vec_view: Vec<inspect::TensorInfo> = map.values().cloned().collect();
        let from_slice = compute_dtype_groups(&vec_view);
        let from_iter = compute_dtype_groups(map.values());

        assert_eq!(from_slice.len(), from_iter.len());
        for (dt, cnt, params, bytes) in &from_slice {
            let row = from_iter
                .iter()
                .find(|r| r.0 == *dt)
                .expect("dtype present in iter-based aggregation");
            assert_eq!(row.1, *cnt);
            assert_eq!(row.2, *params);
            assert_eq!(row.3, *bytes);
        }
    }

    // ---------- inspect --group-by ----------

    #[test]
    fn group_by_rollup_buckets_matched_and_other() {
        let tensors = vec![
            make_tensor_info("blk.0.ffn_gate_exps.weight", "Q4_K", vec![256, 2048], 3_000),
            make_tensor_info("blk.1.ffn_gate_exps.weight", "Q4_K", vec![256, 2048], 3_000),
            make_tensor_info("blk.0.attn_output.weight", "F16", vec![2048, 2048], 1_000),
        ];
        let matcher =
            compile_group_by_pattern("blk.*.ffn_*_exps.weight").expect("pattern compiles");
        let rollup = compute_group_by_rollup(&tensors, &matcher);

        assert_eq!(rollup.matched_tensors, 2);
        assert_eq!(rollup.matched_bytes, 6_000);
        assert_eq!(rollup.other_tensors, 1);
        assert_eq!(rollup.other_bytes, 1_000);
        assert_eq!(rollup.total_tensors, 3);
        assert_eq!(rollup.total_bytes, 7_000);
    }

    #[test]
    fn group_by_rollup_computes_per_layer_average_when_unambiguous() {
        let tensors = vec![
            make_tensor_info("blk.0.ffn_gate_exps.weight", "Q4_K", vec![256, 2048], 1_000),
            make_tensor_info("blk.1.ffn_gate_exps.weight", "Q4_K", vec![256, 2048], 1_500),
            make_tensor_info("blk.2.ffn_gate_exps.weight", "Q4_K", vec![256, 2048], 500),
        ];
        let matcher =
            compile_group_by_pattern("blk.*.ffn_*_exps.weight").expect("pattern compiles");
        let rollup = compute_group_by_rollup(&tensors, &matcher);

        assert_eq!(rollup.layer_count, Some(3));
        assert_eq!(rollup.per_layer_bytes, Some(1_000)); // 3_000 / 3 layers
    }

    #[test]
    fn group_by_rollup_omits_per_layer_average_when_no_layer_matched() {
        let tensors = vec![make_tensor_info(
            "model.embed_tokens.weight",
            "F16",
            vec![100, 100],
            1_000,
        )];
        let matcher =
            compile_group_by_pattern("blk.*.ffn_*_exps.weight").expect("pattern compiles");
        let rollup = compute_group_by_rollup(&tensors, &matcher);

        assert_eq!(rollup.matched_tensors, 0);
        assert_eq!(rollup.layer_count, None);
        assert_eq!(rollup.per_layer_bytes, None);
    }

    #[test]
    fn distinct_layer_indices_returns_none_when_two_positions_vary() {
        // Both the layer index (position 1) and the expert index (position 3)
        // vary — ambiguous, so no single layer count can be derived.
        let names = [
            "blk.0.ffn_gate_exps.0.weight",
            "blk.1.ffn_gate_exps.1.weight",
        ];
        assert_eq!(distinct_layer_indices(&names), None);
    }

    #[test]
    fn distinct_layer_indices_returns_none_when_nothing_varies() {
        let names = ["blk.0.ffn_gate_exps.weight"];
        assert_eq!(distinct_layer_indices(&names), None);
    }

    #[test]
    fn distinct_layer_indices_finds_the_single_varying_position() {
        let names = [
            "blk.3.ffn_gate_exps.weight",
            "blk.7.ffn_gate_exps.weight",
            "blk.1.ffn_gate_exps.weight",
        ];
        assert_eq!(distinct_layer_indices(&names), Some(vec![1, 3, 7]));
    }

    #[test]
    fn compile_group_by_pattern_rejects_invalid_glob() {
        let err = compile_group_by_pattern("blk.[.weight").expect_err("malformed glob rejected");
        assert!(matches!(err, FetchError::InvalidPattern { .. }));
    }

    // ---------- inspect --cache-headers ----------

    #[test]
    fn format_short_age_buckets_by_unit() {
        assert_eq!(format_short_age(Duration::from_secs(5)), "5s");
        assert_eq!(format_short_age(Duration::from_secs(59)), "59s");
        assert_eq!(format_short_age(Duration::from_secs(60)), "1m");
        assert_eq!(format_short_age(Duration::from_secs(150)), "2m");
        assert_eq!(format_short_age(Duration::from_secs(3600)), "1h");
        assert_eq!(format_short_age(Duration::from_secs(7200)), "2h");
        assert_eq!(format_short_age(Duration::from_secs(86_400)), "1d");
        assert_eq!(format_short_age(Duration::from_secs(2 * 86_400)), "2d");
    }

    // ---------- quants / --fits ----------

    #[test]
    fn moe_expert_pattern_compiles() {
        assert!(compile_group_by_pattern(MOE_EXPERT_PATTERN).is_ok());
    }

    #[test]
    fn bits_for_artifact_recognizes_specific_gguf_scheme_over_generic_prefix() {
        // "Q4_K_M" must win over the more general "Q4_K" / "Q4_0" fallbacks.
        assert_eq!(bits_for_artifact("Laguna-XS-2.1-Q4_K_M.gguf"), Some(4.85));
        assert_eq!(bits_for_artifact("Laguna-XS-2.1.i1-IQ3_XS.gguf"), Some(3.3));
        assert_eq!(bits_for_artifact("model-Q8_0.gguf"), Some(8.5));
    }

    #[test]
    fn bits_for_artifact_recognizes_safetensors_suffixes() {
        assert_eq!(bits_for_artifact("Laguna-XS-2.1-NVFP4"), Some(4.0));
        assert_eq!(bits_for_artifact("Laguna-XS-2.1-FP8"), Some(8.0));
        assert_eq!(bits_for_artifact("Laguna-XS-2.1-INT4"), Some(4.0));
    }

    #[test]
    fn bits_for_artifact_returns_none_for_unknown_scheme() {
        assert_eq!(bits_for_artifact("Laguna-XS-2.1-custom-quant-v9"), None);
    }

    fn make_repo_file(filename: &str, size: u64) -> repo::RepoFile {
        repo::RepoFile {
            filename: filename.to_owned(),
            size: Some(size),
            sha256: None,
        }
    }

    #[test]
    fn build_quant_rows_emits_one_row_per_gguf_file() {
        let candidates = vec![discover::QuantCandidate::new(
            "bartowski/Laguna-XS-2.1-GGUF".to_owned(),
            discover::QuantVerification::Verified,
            vec![
                make_repo_file("Laguna-XS-2.1-Q4_K_M.gguf", 20_000),
                make_repo_file("Laguna-XS-2.1-Q3_K_S.gguf", 14_000),
                make_repo_file("config.json", 500),
            ],
        )];
        let rows = build_quant_rows(candidates);
        assert_eq!(rows.len(), 2);
        // Sorted by size ascending.
        assert_eq!(rows[0].artifact, "Laguna-XS-2.1-Q3_K_S.gguf"); // INDEX: length checked above
        assert_eq!(rows[0].size, 14_000); // INDEX: length checked above
        assert!(rows[0].is_gguf); // INDEX: length checked above
        assert_eq!(rows[1].artifact, "Laguna-XS-2.1-Q4_K_M.gguf"); // INDEX: length checked above
    }

    #[test]
    fn build_quant_rows_aggregates_safetensors_only_candidate_into_one_row() {
        let candidates = vec![discover::QuantCandidate::new(
            "poolside/Laguna-XS-2.1-NVFP4".to_owned(),
            discover::QuantVerification::Unverified,
            vec![
                make_repo_file("model-00001-of-00002.safetensors", 10_000),
                make_repo_file("model-00002-of-00002.safetensors", 10_000),
                make_repo_file("tokenizer.json", 100),
            ],
        )];
        let rows = build_quant_rows(candidates);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].artifact, "Laguna-XS-2.1-NVFP4"); // INDEX: length checked above
        assert_eq!(rows[0].size, 20_000); // INDEX: length checked above
        assert!(!rows[0].is_gguf); // INDEX: length checked above
        assert_eq!(rows[0].bits, Some(4.0)); // INDEX: length checked above
    }

    #[test]
    fn build_quant_rows_skips_candidate_with_no_recognized_weight_files() {
        let candidates = vec![discover::QuantCandidate::new(
            "someone/not-actually-a-quant".to_owned(),
            discover::QuantVerification::Unverified,
            vec![make_repo_file("README.md", 100)],
        )];
        assert!(build_quant_rows(candidates).is_empty());
    }

    #[test]
    fn compute_offload_plan_fits_after_partial_offload() {
        // 1000 bytes total, 800 expert bytes over 8 layers (100/layer),
        // budget 550 after reserve.
        let verdict = compute_offload_plan(1_000, 800, 8, 100, 550);
        match verdict {
            FitVerdict::Offload {
                n_cpu_moe,
                moved_bytes,
                resident_bytes,
            } => {
                assert_eq!(n_cpu_moe, 5); // ceil((1000-550)/100) = 5
                assert_eq!(moved_bytes, 500);
                assert_eq!(resident_bytes, 500);
            }
            FitVerdict::FullGpu => panic!("expected Offload, got FullGpu"),
            FitVerdict::DoesNotFit { reason } => {
                panic!("expected Offload, got DoesNotFit({reason})")
            }
        }
    }

    #[test]
    fn compute_offload_plan_rounds_shortfall_up_to_next_whole_layer() {
        // shortfall = 1000 - 555 = 445; 445 / 90 = 4.944.. -> ceil to 5
        let verdict = compute_offload_plan(1_000, 900, 10, 90, 555);
        match verdict {
            FitVerdict::Offload {
                n_cpu_moe,
                moved_bytes,
                ..
            } => {
                assert_eq!(n_cpu_moe, 5);
                assert_eq!(moved_bytes, 450);
            }
            FitVerdict::FullGpu => panic!("expected Offload, got FullGpu"),
            FitVerdict::DoesNotFit { reason } => {
                panic!("expected Offload, got DoesNotFit({reason})")
            }
        }
    }

    #[test]
    fn compute_offload_plan_clamps_to_layer_count_and_reports_does_not_fit() {
        // Only 20% of the file is expert weight (4 layers, 1 byte/layer) —
        // offloading every expert still leaves it far over budget.
        let verdict = compute_offload_plan(20, 4, 4, 1, 10);
        match verdict {
            FitVerdict::DoesNotFit { reason } => {
                assert!(reason.contains("full expert offload"), "got: {reason}");
            }
            FitVerdict::FullGpu => panic!("expected DoesNotFit, got FullGpu"),
            FitVerdict::Offload { n_cpu_moe, .. } => {
                panic!("expected DoesNotFit, got Offload(n_cpu_moe={n_cpu_moe})")
            }
        }
    }

    #[tokio::test]
    async fn compute_fit_verdicts_concurrent_preserves_row_order() {
        // Non-GGUF rows never reach a header fetch (see `compute_fit_verdict`),
        // so this stays fully offline while still exercising the real
        // `JoinSet`-based fan-out: completion order is not index order, so
        // the index-slotting logic in `compute_fit_verdicts_concurrent` is
        // what makes this pass.
        let rows: Vec<QuantArtifactRow> = (0..16)
            .map(|i| QuantArtifactRow {
                artifact: format!("artifact-{i}.safetensors"),
                // Even rows fit under the budget (500), odd rows don't but
                // aren't GGUF either, so both land in a distinct, checkable
                // verdict without any network access.
                size: if i % 2 == 0 { 100 } else { 900 },
                repo: "someone/repo".to_owned(),
                is_gguf: false,
                bits: None,
                verification: discover::QuantVerification::Unverified,
            })
            .collect();

        let (verdicts, from_cache) =
            compute_fit_verdicts_concurrent(&rows, 500, 0, None, false).await;
        assert_eq!(
            from_cache, 0,
            "nothing is read from the header cache without the flag"
        );

        assert_eq!(verdicts.len(), rows.len());
        for (i, verdict) in verdicts.iter().enumerate() {
            if i % 2 == 0 {
                assert!(
                    matches!(verdict, FitVerdict::FullGpu),
                    "row {i} (size 100, under budget): expected FullGpu, got {verdict:?}"
                );
            } else {
                assert!(
                    matches!(verdict, FitVerdict::DoesNotFit { .. }),
                    "row {i} (size 900, non-GGUF): expected DoesNotFit, got {verdict:?}"
                );
            }
        }
    }

    #[test]
    fn aggregate_diff_dtypes_scaled_sibling() {
        // A and B share the same dtype mix; A is larger.
        let mut a: HashMap<String, inspect::TensorInfo> = HashMap::new();
        a.insert(
            "w1".to_owned(),
            make_tensor_info("w1", "BF16", vec![1000, 1000], 2_000_000),
        );
        a.insert(
            "w2".to_owned(),
            make_tensor_info("w2", "BF16", vec![1000, 1000], 2_000_000),
        );
        a.insert(
            "g".to_owned(),
            make_tensor_info("g", "F32", vec![1000], 4_000),
        );

        let mut b: HashMap<String, inspect::TensorInfo> = HashMap::new();
        b.insert(
            "w1".to_owned(),
            make_tensor_info("w1", "BF16", vec![500, 500], 500_000),
        );
        b.insert(
            "g".to_owned(),
            make_tensor_info("g", "F32", vec![500], 2_000),
        );

        let (rows_a, rows_b) = aggregate_diff_dtypes(&a, &b, None);
        let dtypes_a: BTreeSet<&str> = rows_a.iter().map(|r| r.dtype.as_str()).collect();
        let dtypes_b: BTreeSet<&str> = rows_b.iter().map(|r| r.dtype.as_str()).collect();
        assert_eq!(dtypes_a, dtypes_b);
        assert!(dtypes_a.contains("BF16"));
        assert!(dtypes_a.contains("F32"));
        let a_bf16 = rows_a
            .iter()
            .find(|r| r.dtype == "BF16")
            .expect("BF16 present in A");
        let b_bf16 = rows_b
            .iter()
            .find(|r| r.dtype == "BF16")
            .expect("BF16 present in B");
        assert!(a_bf16.bytes > b_bf16.bytes);
        assert!(a_bf16.tensors > b_bf16.tensors);
    }

    #[test]
    fn aggregate_diff_dtypes_architectural_variant() {
        // A has an F8_E4M3 tensor that B doesn't — the architectural-variant signature.
        let mut a: HashMap<String, inspect::TensorInfo> = HashMap::new();
        a.insert(
            "w".to_owned(),
            make_tensor_info("w", "BF16", vec![1000, 1000], 2_000_000),
        );
        a.insert(
            "expert".to_owned(),
            make_tensor_info("expert", "F8_E4M3", vec![100, 100], 10_000),
        );

        let mut b: HashMap<String, inspect::TensorInfo> = HashMap::new();
        b.insert(
            "w".to_owned(),
            make_tensor_info("w", "BF16", vec![1000, 1000], 2_000_000),
        );

        let (rows_a, rows_b) = aggregate_diff_dtypes(&a, &b, None);
        let dtypes_a: BTreeSet<&str> = rows_a.iter().map(|r| r.dtype.as_str()).collect();
        let dtypes_b: BTreeSet<&str> = rows_b.iter().map(|r| r.dtype.as_str()).collect();
        assert!(dtypes_a.contains("F8_E4M3"));
        assert!(!dtypes_b.contains("F8_E4M3"));
        // Both sides share BF16.
        assert!(dtypes_a.contains("BF16"));
        assert!(dtypes_b.contains("BF16"));
    }

    #[test]
    fn aggregate_diff_dtypes_with_filter() {
        let mut a: HashMap<String, inspect::TensorInfo> = HashMap::new();
        a.insert(
            "expert.w".to_owned(),
            make_tensor_info("expert.w", "BF16", vec![100], 200),
        );
        a.insert(
            "attn.q".to_owned(),
            make_tensor_info("attn.q", "BF16", vec![1000], 2_000),
        );

        let mut b: HashMap<String, inspect::TensorInfo> = HashMap::new();
        b.insert(
            "expert.w".to_owned(),
            make_tensor_info("expert.w", "BF16", vec![50], 100),
        );
        b.insert(
            "attn.q".to_owned(),
            make_tensor_info("attn.q", "BF16", vec![500], 1_000),
        );

        let (rows_a, rows_b) = aggregate_diff_dtypes(&a, &b, Some("expert"));
        // Filter retains only "expert.w" on both sides.
        assert_eq!(rows_a.len(), 1);
        assert_eq!(rows_b.len(), 1);
        assert_eq!(rows_a[0].dtype, "BF16");
        assert_eq!(rows_a[0].tensors, 1);
        assert_eq!(rows_a[0].bytes, 200);
        assert_eq!(rows_b[0].tensors, 1);
        assert_eq!(rows_b[0].bytes, 100);
    }

    // ---------- diff --collapse ----------

    #[test]
    fn collapse_numeric_segments_empty_string() {
        assert_eq!(collapse_numeric_segments(""), "");
    }

    #[test]
    fn collapse_numeric_segments_no_digits() {
        assert_eq!(
            collapse_numeric_segments("model.embed_tokens.weight"),
            "model.embed_tokens.weight"
        );
    }

    #[test]
    fn collapse_numeric_segments_single_digit() {
        assert_eq!(
            collapse_numeric_segments("model.layers.3.mlp.weight"),
            "model.layers.{N}.mlp.weight"
        );
    }

    #[test]
    fn collapse_numeric_segments_multi_digit_run() {
        assert_eq!(
            collapse_numeric_segments("model.layers.123.mlp.weight"),
            "model.layers.{N}.mlp.weight"
        );
    }

    #[test]
    fn collapse_numeric_segments_multiple_runs() {
        assert_eq!(
            collapse_numeric_segments("block.24.attn.qkv.weight.blocks.7"),
            "block.{N}.attn.qkv.weight.blocks.{N}"
        );
    }

    #[test]
    fn aggregate_diff_collapse_only_a_groups_and_sums_by_pattern() {
        // The scaled-sibling shape: many layer-indexed tensors sharing a
        // pattern once digits are collapsed, plus one unrelated tensor.
        let tensors_a: HashMap<String, inspect::TensorInfo> = [
            (
                "model.layers.0.mlp.gate_proj.weight_scale".to_owned(),
                make_tensor_info(
                    "model.layers.0.mlp.gate_proj.weight_scale",
                    "F32",
                    vec![1],
                    4,
                ),
            ),
            (
                "model.layers.1.mlp.gate_proj.weight_scale".to_owned(),
                make_tensor_info(
                    "model.layers.1.mlp.gate_proj.weight_scale",
                    "F32",
                    vec![1],
                    4,
                ),
            ),
            (
                "lm_head.weight".to_owned(),
                make_tensor_info("lm_head.weight", "BF16", vec![100, 100], 20_000),
            ),
        ]
        .into_iter()
        .collect();
        let names: Vec<&str> = vec![
            "model.layers.0.mlp.gate_proj.weight_scale",
            "model.layers.1.mlp.gate_proj.weight_scale",
            "lm_head.weight",
        ];

        let rows = aggregate_diff_collapse(&names, &tensors_a, None);
        assert_eq!(rows.len(), 2, "two distinct patterns");
        let layer_row = rows
            .iter()
            .find(|r| r.pattern == "model.layers.{N}.mlp.gate_proj.weight_scale")
            .expect("layer pattern present");
        assert_eq!(layer_row.tensors, 2);
        assert_eq!(layer_row.bytes, 8);
        assert!(layer_row.bytes_b.is_none(), "only-A rows carry no B total");
        let head_row = rows
            .iter()
            .find(|r| r.pattern == "lm_head.weight")
            .expect("lm_head pattern present, unchanged by digit collapse");
        assert_eq!(head_row.tensors, 1);
        assert_eq!(head_row.bytes, 20_000);
    }

    #[test]
    fn aggregate_diff_collapse_only_b_sums_from_b_side() {
        let tensors_b: HashMap<String, inspect::TensorInfo> = [
            (
                "model.layers.0.mlp.down_proj.qweight".to_owned(),
                make_tensor_info("model.layers.0.mlp.down_proj.qweight", "I32", vec![10], 40),
            ),
            (
                "model.layers.1.mlp.down_proj.qweight".to_owned(),
                make_tensor_info("model.layers.1.mlp.down_proj.qweight", "I32", vec![10], 40),
            ),
        ]
        .into_iter()
        .collect();
        let names: Vec<&str> = vec![
            "model.layers.0.mlp.down_proj.qweight",
            "model.layers.1.mlp.down_proj.qweight",
        ];

        let rows = aggregate_diff_collapse(&names, &tensors_b, None);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].pattern, "model.layers.{N}.mlp.down_proj.qweight");
        assert_eq!(rows[0].tensors, 2);
        assert_eq!(rows[0].bytes, 80);
        assert!(rows[0].bytes_b.is_none());
    }

    #[test]
    fn aggregate_diff_collapse_differ_populates_both_sides_and_sorts_by_bytes_desc() {
        let tensors_a: HashMap<String, inspect::TensorInfo> = [
            (
                "model.layers.0.input_layernorm.weight".to_owned(),
                make_tensor_info(
                    "model.layers.0.input_layernorm.weight",
                    "F16",
                    vec![100],
                    200,
                ),
            ),
            (
                "model.embed_tokens.weight".to_owned(),
                make_tensor_info("model.embed_tokens.weight", "F16", vec![1000, 100], 200_000),
            ),
        ]
        .into_iter()
        .collect();
        let tensors_b: HashMap<String, inspect::TensorInfo> = [
            (
                "model.layers.0.input_layernorm.weight".to_owned(),
                make_tensor_info(
                    "model.layers.0.input_layernorm.weight",
                    "BF16",
                    vec![100],
                    200,
                ),
            ),
            (
                "model.embed_tokens.weight".to_owned(),
                make_tensor_info(
                    "model.embed_tokens.weight",
                    "BF16",
                    vec![1000, 100],
                    200_000,
                ),
            ),
        ]
        .into_iter()
        .collect();
        let names: Vec<&str> = vec![
            "model.layers.0.input_layernorm.weight",
            "model.embed_tokens.weight",
        ];

        let rows = aggregate_diff_collapse(&names, &tensors_a, Some(&tensors_b));
        assert_eq!(rows.len(), 2);
        // Sorted by bytes descending — the larger embed_tokens row comes first.
        assert_eq!(rows[0].pattern, "model.embed_tokens.weight");
        assert_eq!(rows[0].bytes, 200_000);
        assert_eq!(rows[0].bytes_b, Some(200_000));
        assert_eq!(rows[1].pattern, "model.layers.{N}.input_layernorm.weight");
        assert_eq!(rows[1].bytes, 200);
        assert_eq!(rows[1].bytes_b, Some(200));
    }

    // ---------- diff-config ----------

    /// Builds a minimal `ModelConfig` for `diff-config` tests. `ModelConfig`
    /// is `#[non_exhaustive]` (it lives in the library crate), so
    /// struct-literal construction is unavailable here — fields are set on a
    /// `default()` instance instead, mirroring `gpu_check::tests::model`.
    #[allow(clippy::field_reassign_with_default)] // EXPLICIT: non_exhaustive struct, literal unavailable
    fn base_model_config() -> inspect::ModelConfig {
        let mut c = inspect::ModelConfig::default();
        c.model_type = Some("llama".to_owned());
        c.num_hidden_layers = Some(16);
        c.hidden_size = Some(2048);
        c
    }

    #[test]
    fn build_config_diff_rows_identical_configs_report_no_differences() {
        let a = base_model_config();
        let b = base_model_config();
        let rows = build_config_diff_rows(&a, &b);
        assert_eq!(rows.len(), 26, "one row per ModelConfig field");
        assert_eq!(rows.iter().filter(|r| r.differs).count(), 0);
    }

    #[test]
    fn build_config_diff_rows_detects_differing_numeric_field() {
        let a = base_model_config();
        let mut b = base_model_config();
        b.num_hidden_layers = Some(32);
        let rows = build_config_diff_rows(&a, &b);
        let differing: Vec<&ConfigFieldDiff> = rows.iter().filter(|r| r.differs).collect();
        assert_eq!(differing.len(), 1, "only num_hidden_layers should differ");
        assert_eq!(differing[0].field, "num_hidden_layers");
        assert_eq!(differing[0].a.as_deref(), Some("16"));
        assert_eq!(differing[0].b.as_deref(), Some("32"));
    }

    #[test]
    fn build_config_diff_rows_field_present_on_one_side_counts_as_differing() {
        let a = base_model_config();
        let mut b = base_model_config();
        b.sliding_window = Some(4096);
        let rows = build_config_diff_rows(&a, &b);
        let row = rows
            .iter()
            .find(|r| r.field == "sliding_window")
            .expect("sliding_window row present");
        assert!(row.differs, "None vs Some(4096) must count as differing");
        assert!(row.a.is_none());
        assert_eq!(row.b.as_deref(), Some("4096"));
    }

    #[test]
    fn build_config_diff_rows_vec_field_detects_a_late_difference() {
        // A difference past the text table's CONFIG_CELL_DISPLAY_CAP-worth of
        // characters must still be detected — differs is computed from the
        // full untruncated value, never from a display-truncated string.
        let mut a = base_model_config();
        a.layer_types = Some(vec!["attention".to_owned(); 20]);
        let mut b = base_model_config();
        let mut layer_types_b = vec!["attention".to_owned(); 20];
        // INDEX: literal 19 < len 20 by construction above
        #[allow(clippy::indexing_slicing)]
        {
            layer_types_b[19] = "mamba".to_owned();
        }
        b.layer_types = Some(layer_types_b);

        let rows = build_config_diff_rows(&a, &b);
        let row = rows
            .iter()
            .find(|r| r.field == "layer_types")
            .expect("layer_types row present");
        assert!(
            row.differs,
            "a difference in the 20th element must still be detected"
        );
    }

    #[test]
    fn truncate_for_display_short_string_unchanged() {
        assert_eq!(truncate_for_display("llama"), "llama");
    }

    #[test]
    fn truncate_for_display_long_string_truncates_with_ellipsis() {
        let long = "a".repeat(CONFIG_CELL_DISPLAY_CAP + 10);
        let shown = truncate_for_display(&long);
        assert_eq!(shown.chars().count(), CONFIG_CELL_DISPLAY_CAP + 1); // + 1 for the ellipsis
        assert!(shown.ends_with('\u{2026}'));
    }

    #[test]
    fn diff_tensor_side_serializes_byte_count() {
        // The enrichment that powers the jq recipe planned for commit 3 of v0.10.2.
        let side = DiffTensorSide {
            dtype: "BF16".to_owned(),
            shape: vec![10, 10],
            byte_count: 200,
        };
        let json_str = serde_json::to_string(&side).expect("DiffTensorSide serializes cleanly");
        assert!(
            json_str.contains("\"byte_count\":200"),
            "expected byte_count in JSON, got: {json_str}"
        );
        assert!(json_str.contains("\"dtype\":\"BF16\""));
        assert!(json_str.contains("\"shape\":[10,10]"));
    }

    #[test]
    fn diff_dtypes_canonical_case_fits_design_width() {
        // Canonical scaled-sibling case for the candle #3530 use case:
        // three dtypes (BF16, U8, F32), GiB-range sizes. If a future column-format
        // change blows past the 75-char design budget on this shape, fail here so
        // the regression is caught before users see it.
        let rows_a = vec![
            DiffDtypeGroup {
                dtype: "BF16".to_owned(),
                tensors: 630,
                params: 3_610_000_000,
                bytes: 7_213_120_000,
            },
            DiffDtypeGroup {
                dtype: "U8".to_owned(),
                tensors: 192,
                params: 20_300_000_000,
                bytes: 20_303_437_824,
            },
            DiffDtypeGroup {
                dtype: "F32".to_owned(),
                tensors: 50,
                params: 70_000_000,
                bytes: 322_122_547,
            },
        ];
        let rows_b = vec![
            DiffDtypeGroup {
                dtype: "BF16".to_owned(),
                tensors: 126,
                params: 720_000_000,
                bytes: 1_438_986_240,
            },
            DiffDtypeGroup {
                dtype: "U8".to_owned(),
                tensors: 192,
                params: 16_000_000_000,
                bytes: 15_351_808_000,
            },
            DiffDtypeGroup {
                dtype: "F32".to_owned(),
                tensors: 40,
                params: 40_000_000,
                bytes: 268_435_456,
            },
        ];
        let w = diff_dtypes_column_widths(&rows_a, &rows_b);
        let total = w.total_width();
        assert!(
            total <= DIFF_DTYPES_DESIGN_WIDTH,
            "canonical histogram width = {total} chars, design target {DIFF_DTYPES_DESIGN_WIDTH}",
        );
    }

    // ---------- inspect --tree (numeric-sibling collapse) ----------

    /// Builds `count` uniform `blocks.<i>.x.weight` / `blocks.<i>.y.weight`
    /// tensors starting at `start`, optionally appending one extra
    /// `blocks.<i>.z.weight` tensor for each `i` in `outlier_indices` that
    /// makes that block structurally different from the rest (an extra
    /// child throws off `branches_structurally_equal`'s `children.len()`
    /// check). Every block needs at least two tensors so its trie node
    /// stays a `Branch` rather than single-child-collapsing straight down
    /// into a `Leaf` — the same shape real multi-tensor transformer blocks
    /// have.
    fn make_block_tensors(
        start: usize,
        count: usize,
        outlier_indices: &[usize],
    ) -> Vec<inspect::TensorInfo> {
        let mut tensors = Vec::new();
        for i in start..start + count {
            tensors.push(make_tensor_info(
                &format!("blocks.{i}.x.weight"),
                "F32",
                vec![4],
                16,
            ));
            tensors.push(make_tensor_info(
                &format!("blocks.{i}.y.weight"),
                "F32",
                vec![8],
                32,
            ));
            if outlier_indices.contains(&i) {
                tensors.push(make_tensor_info(
                    &format!("blocks.{i}.z.weight"),
                    "F32",
                    vec![2],
                    8,
                ));
            }
        }
        tensors
    }

    /// Finds the `"blocks"` branch in a collapsed forest and returns its children.
    fn blocks_children(forest: &[TreeNode]) -> &[TreeNode] {
        forest
            .iter()
            .find_map(|n| match n {
                TreeNode::Branch(b) if b.segment == "blocks" => Some(b.children.as_slice()),
                // EXPLICIT: only the "blocks" branch is of interest; every other
                // node (a differently-named branch, a leaf, or an already-ranged
                // node) is skipped.
                TreeNode::Leaf(_) | TreeNode::Branch(_) | TreeNode::Ranged(_) => None,
            })
            .expect("forest must contain a top-level `blocks` branch")
    }

    /// Counts for a listing of `shown` / `matched` / `total` tensors, with
    /// parameters a thousand per tensor so each figure is easy to read.
    fn counts(shown: usize, matched: usize, total: usize) -> ListingCounts<'static> {
        let per = |n: usize| u64::try_from(n).unwrap() * 1000;
        ListingCounts {
            shown,
            matched,
            total,
            shown_params: per(shown),
            matched_params: per(matched),
            total_params: per(total),
            filter: None,
            limit: None,
            files: None,
        }
    }

    #[test]
    fn listing_footer_names_every_number() {
        // Every listing (single file, multi-shard table, --tree, multi-file
        // summary) prints through this; until v0.12.3 three of them still
        // printed the slash form (`6/112/898 tensors shown, …`).
        assert_eq!(
            listing_footer(&counts(291, 291, 291)),
            ["  291 tensors, 291.0K params"]
        );
        assert_eq!(
            listing_footer(&counts(1, 1, 1)),
            ["  1 tensor, 1.0K params"]
        );
        assert_eq!(
            listing_footer(&ListingCounts {
                filter: Some("lm_head"),
                ..counts(1, 1, 291)
            }),
            [
                r#"  Showing 1 of 291 tensors matching filter "lm_head"."#,
                "  Param counts: 1.0K matching filter, 291.0K total.",
            ]
        );
        assert_eq!(
            listing_footer(&ListingCounts {
                limit: Some(5),
                ..counts(5, 291, 291)
            }),
            [
                "  Showing 5 of 291 tensors (limit: 5).",
                "  Param counts: 5.0K shown, 291.0K total.",
            ]
        );
        assert_eq!(
            listing_footer(&ListingCounts {
                filter: Some("gate_proj"),
                limit: Some(6),
                ..counts(6, 112, 898)
            }),
            [
                r#"  Showing 6 of 112 tensors matching filter "gate_proj" (898 tensors total, limit: 6)."#,
                "  Param counts: 6.0K shown, 112.0K matching filter, 898.0K total.",
            ]
        );
    }

    #[test]
    fn listing_footer_scopes_a_multi_file_summary() {
        assert_eq!(
            listing_footer(&ListingCounts {
                files: Some(4),
                ..counts(291, 291, 291)
            }),
            ["  4 files, 291 tensors, 291.0K params"]
        );
        assert_eq!(
            listing_footer(&ListingCounts {
                filter: Some("q_proj"),
                files: Some(1),
                ..counts(32, 32, 291)
            }),
            [
                r#"  Showing 32 of 291 tensors matching filter "q_proj" (in 1 file)."#,
                "  Param counts: 32.0K matching filter, 291.0K total.",
            ]
        );
    }

    #[test]
    fn multi_shard_table_has_no_trailing_whitespace() {
        // The `Shard` column is last: padding it left the header row (and any
        // row with a shorter shard name) ending in spaces until v0.12.3.
        let t = |name: &str| inspect::TensorInfo {
            name: name.to_owned(),
            dtype: "BF16".to_owned(),
            shape: vec![4096],
            data_offsets: (0, 8192),
        };
        let (a, b) = (t("model.norm.weight"), t("lm_head.weight"));
        let flat = [
            ("model-00001-of-00002.safetensors", &a),
            ("model.safetensors", &b),
        ];
        let lines = multi_shard_table_lines(&flat, None, Some(2), false, 2, 2, 8192, 8192);
        for line in &lines {
            assert_eq!(line.trim_end(), line, "trailing whitespace in {line:?}");
        }
        assert!(lines.iter().any(|l| l.ends_with("Shard")), "{lines:#?}");
    }

    /// A tree leaf for the rendering tests; `params` is not rendered.
    fn render_leaf(name: &str, dtype: &str, shape: &[usize], bytes: u64) -> TreeNode {
        TreeNode::Leaf(LeafNode {
            name: name.to_owned(),
            dtype: dtype.to_owned(),
            shape: shape.to_vec(),
            params: 0,
            bytes,
        })
    }

    #[test]
    fn tree_leaf_rows_align_shape_and_size_within_a_sibling_group() {
        // `google/gemma-4-E2B-it`'s `vision_tower.patch_embedder.` group:
        // shapes of 10 and 15 characters, sizes of 8 and 9. Until v0.12.3 the
        // shape column was not padded nor the size right-aligned, so the two
        // sizes ended 5 characters apart.
        let lines = render_tree_lines(&[
            render_leaf("input_proj.weight", "BF16", &[768, 768], 1_179_648),
            render_leaf(
                "position_embedding_table",
                "BF16",
                &[2, 10240, 768],
                31_457_280,
            ),
        ]);
        assert_eq!(
            lines,
            [
                "  ├── input_proj.weight         BF16  [768, 768]        1.12 MiB",
                "  └── position_embedding_table  BF16  [2, 10240, 768]  30.00 MiB",
            ]
        );
    }

    #[test]
    fn tree_leaf_alignment_is_per_sibling_group() {
        // A nested group's long names and wide sizes must not widen the
        // top-level columns, and a branch line takes no padding at all.
        let sub = TreeNode::Branch(BranchNode {
            segment: "language_model".to_owned(),
            children: vec![
                render_leaf("embed_tokens.weight", "BF16", &[262_144, 1536], 805_306_368),
                render_leaf("norm", "F32", &[1536], 6144),
            ],
            total_tensors: 2,
            total_params: 0,
            total_bytes: 805_312_512,
        });
        let lines = render_tree_lines(&[
            render_leaf("a", "BF16", &[4], 8),
            sub,
            render_leaf("bb", "F32", &[1024, 1024], 4_194_304),
        ]);
        let width = |i: usize| lines[i].chars().count();
        assert_eq!(lines.len(), 5);
        assert_eq!(lines[1], "  ├── language_model.");
        assert_eq!(width(0), width(4), "top-level leaves line up: {lines:#?}");
        assert_eq!(width(2), width(3), "nested leaves line up: {lines:#?}");
        assert_eq!(
            lines[0], "  ├── a   BF16  [4]                8 B",
            "the top level is sized from its own leaves only"
        );
    }

    #[test]
    fn tree_collapse_full_range_unchanged_with_no_outlier() {
        // Regression guard: 4 uniform blocks still collapse into one bare
        // `Ranged` node exactly as before this change (v0.9.6 behavior).
        let tensors = make_block_tensors(0, 4, &[]);
        let forest = collapse_ranges(build_tree(&tensors));
        assert_eq!(forest.len(), 1, "expected one top-level `blocks` node");
        match &forest[0] {
            TreeNode::Ranged(r) => {
                assert_eq!(r.segment, "blocks");
                assert_eq!((r.range_start, r.range_end), (0, 3));
                assert_eq!(r.template.len(), 2, "template is one block's 2 tensors");
            }
            // EXPLICIT: test assertion — any non-Ranged result is a failure to report
            other @ (TreeNode::Leaf(_) | TreeNode::Branch(_)) => {
                panic!("expected a bare Ranged node, got {other:?}")
            }
        }
    }

    #[test]
    fn tree_collapse_tolerates_leading_outlier() {
        // Block 0 has an extra tensor (mirrors RWKV's blocks.0.ln0.*); blocks
        // 1..3 are uniform. Expect blocks. to stay a real Branch with a
        // standalone block-0 child plus one Ranged([1..3]) child.
        let tensors = make_block_tensors(0, 4, &[0]);
        let forest = collapse_ranges(build_tree(&tensors));
        let children = blocks_children(&forest);
        assert_eq!(children.len(), 2, "outlier + one collapsed range");

        match &children[0] {
            TreeNode::Branch(b) => {
                assert_eq!(b.segment, "0");
                assert_eq!(b.children.len(), 3, "block 0 has its extra z.weight tensor");
            }
            // EXPLICIT: test assertion — any non-Branch result is a failure to report
            other @ (TreeNode::Leaf(_) | TreeNode::Ranged(_)) => {
                panic!("expected block 0 rendered standalone, got {other:?}")
            }
        }
        match &children[1] {
            TreeNode::Ranged(r) => {
                assert_eq!(
                    r.segment, "",
                    "nested range omits the repeated `blocks` segment"
                );
                assert_eq!((r.range_start, r.range_end), (1, 3));
                assert_eq!(r.template.len(), 2);
            }
            // EXPLICIT: test assertion — any non-Ranged result is a failure to report
            other @ (TreeNode::Leaf(_) | TreeNode::Branch(_)) => {
                panic!("expected the [1..3] range, got {other:?}")
            }
        }
    }

    #[test]
    fn tree_collapse_tolerates_trailing_outlier() {
        // Mirror case: the LAST block is the outlier, blocks 0..2 are uniform.
        let tensors = make_block_tensors(0, 4, &[3]);
        let forest = collapse_ranges(build_tree(&tensors));
        let children = blocks_children(&forest);
        assert_eq!(children.len(), 2, "one collapsed range + outlier");

        match &children[0] {
            TreeNode::Ranged(r) => {
                assert_eq!(r.segment, "");
                assert_eq!((r.range_start, r.range_end), (0, 2));
            }
            // EXPLICIT: test assertion — any non-Ranged result is a failure to report
            other @ (TreeNode::Leaf(_) | TreeNode::Branch(_)) => {
                panic!("expected the [0..2] range, got {other:?}")
            }
        }
        match &children[1] {
            TreeNode::Branch(b) => {
                assert_eq!(b.segment, "3");
                assert_eq!(b.children.len(), 3);
            }
            // EXPLICIT: test assertion — any non-Branch result is a failure to report
            other @ (TreeNode::Leaf(_) | TreeNode::Ranged(_)) => {
                panic!("expected block 3 rendered standalone, got {other:?}")
            }
        }
    }

    #[test]
    fn tree_collapse_tolerates_outlier_at_both_edges() {
        // Both the first AND last block are outliers (distinct blocks, so
        // both extra-tensor markers are present); blocks 1..3 are uniform.
        let mut tensors = make_block_tensors(0, 5, &[0]);
        tensors.push(make_tensor_info("blocks.4.w.weight", "F32", vec![1], 4));
        let forest = collapse_ranges(build_tree(&tensors));
        let children = blocks_children(&forest);
        assert_eq!(
            children.len(),
            3,
            "leading outlier + range + trailing outlier"
        );

        match &children[0] {
            TreeNode::Branch(b) => assert_eq!(b.segment, "0"),
            // EXPLICIT: test assertion — any non-Branch result is a failure to report
            other @ (TreeNode::Leaf(_) | TreeNode::Ranged(_)) => {
                panic!("expected block 0 standalone, got {other:?}")
            }
        }
        match &children[1] {
            TreeNode::Ranged(r) => assert_eq!((r.range_start, r.range_end), (1, 3)),
            // EXPLICIT: test assertion — any non-Ranged result is a failure to report
            other @ (TreeNode::Leaf(_) | TreeNode::Branch(_)) => {
                panic!("expected the [1..3] range, got {other:?}")
            }
        }
        match &children[2] {
            TreeNode::Branch(b) => assert_eq!(b.segment, "4"),
            // EXPLICIT: test assertion — any non-Branch result is a failure to report
            other @ (TreeNode::Leaf(_) | TreeNode::Ranged(_)) => {
                panic!("expected block 4 standalone, got {other:?}")
            }
        }
    }

    #[test]
    fn tree_collapse_tolerates_k_outliers_per_edge() {
        // MAX_EDGE_OUTLIERS leading outliers (mirrors DeepSeek-V3's
        // first_k_dense_replace=3 dense-layer prefix); blocks 3..6 are
        // uniform. Expect the 3 outliers rendered standalone, in position,
        // plus one Ranged([3..6]) child.
        let tensors = make_block_tensors(0, 7, &[0, 1, 2]);
        let forest = collapse_ranges(build_tree(&tensors));
        let children = blocks_children(&forest);
        assert_eq!(children.len(), 4, "3 outliers + one collapsed range");

        for (i, child) in children.iter().take(3).enumerate() {
            match child {
                TreeNode::Branch(b) => assert_eq!(b.segment, i.to_string()),
                // EXPLICIT: test assertion — any non-Branch result is a failure to report
                other @ (TreeNode::Leaf(_) | TreeNode::Ranged(_)) => {
                    panic!("expected block {i} standalone, got {other:?}")
                }
            }
        }
        // INDEX: children.len() == 4 just asserted above.
        #[allow(clippy::indexing_slicing)]
        match &children[3] {
            TreeNode::Ranged(r) => assert_eq!((r.range_start, r.range_end), (3, 6)),
            // EXPLICIT: test assertion — any non-Ranged result is a failure to report
            other @ (TreeNode::Leaf(_) | TreeNode::Branch(_)) => {
                panic!("expected the [3..6] range, got {other:?}")
            }
        }
    }

    #[test]
    fn tree_collapse_refuses_more_than_k_outliers_at_one_edge() {
        // MAX_EDGE_OUTLIERS + 1 leading outliers exceeds the tolerance —
        // must fall back to full expansion, same as a middle outlier.
        let tensors = make_block_tensors(0, 8, &[0, 1, 2, 3]);
        let forest = collapse_ranges(build_tree(&tensors));
        let children = blocks_children(&forest);
        assert_eq!(
            children.len(),
            8,
            "no collapse at all — every block stands alone"
        );
        for child in children {
            assert!(
                matches!(child, TreeNode::Branch(_)),
                "expected every child to remain an individual Branch, got {child:?}"
            );
        }
    }

    #[test]
    fn tree_collapse_tolerates_k_outliers_at_both_edges() {
        // MAX_EDGE_OUTLIERS outliers at the front AND MAX_EDGE_OUTLIERS at
        // the back, with a uniform run in between.
        let tensors = make_block_tensors(0, 9, &[0, 1, 2, 6, 7, 8]);
        let forest = collapse_ranges(build_tree(&tensors));
        let children = blocks_children(&forest);
        assert_eq!(
            children.len(),
            7,
            "3 leading outliers + range + 3 trailing outliers"
        );

        for (i, child) in children.iter().take(3).enumerate() {
            match child {
                TreeNode::Branch(b) => assert_eq!(b.segment, i.to_string()),
                // EXPLICIT: test assertion — any non-Branch result is a failure to report
                other @ (TreeNode::Leaf(_) | TreeNode::Ranged(_)) => {
                    panic!("expected block {i} standalone, got {other:?}")
                }
            }
        }
        // INDEX: children.len() == 7 just asserted above.
        #[allow(clippy::indexing_slicing)]
        match &children[3] {
            TreeNode::Ranged(r) => assert_eq!((r.range_start, r.range_end), (3, 5)),
            // EXPLICIT: test assertion — any non-Ranged result is a failure to report
            other @ (TreeNode::Leaf(_) | TreeNode::Branch(_)) => {
                panic!("expected the [3..5] range, got {other:?}")
            }
        }
        for (offset, i) in (6..9).enumerate() {
            // INDEX: children.len() == 7 just asserted above; 4 + offset < 7.
            #[allow(clippy::indexing_slicing)]
            match &children[4 + offset] {
                TreeNode::Branch(b) => assert_eq!(b.segment, i.to_string()),
                // EXPLICIT: test assertion — any non-Branch result is a failure to report
                other @ (TreeNode::Leaf(_) | TreeNode::Ranged(_)) => {
                    panic!("expected block {i} standalone, got {other:?}")
                }
            }
        }
    }

    #[test]
    fn tree_collapse_refuses_a_middle_outlier() {
        // Only edge outliers are tolerated by design (see try_collapse_range's
        // doc comment) — a mismatch in the middle must fall back to the fully
        // expanded tree, not a partial collapse around it. With
        // MAX_EDGE_OUTLIERS = 3, "the middle" means more than 3 blocks away
        // from both edges — block 4 of 9 (index 4, 4 blocks from the front
        // and 4 from the back) is out of reach of either edge's skip budget.
        let tensors = make_block_tensors(0, 9, &[4]);
        let forest = collapse_ranges(build_tree(&tensors));
        let children = blocks_children(&forest);
        assert_eq!(
            children.len(),
            9,
            "no collapse at all — every block stands alone"
        );
        for child in children {
            assert!(
                matches!(child, TreeNode::Branch(_)),
                "expected every child to remain an individual Branch, got {child:?}"
            );
        }
    }

    #[test]
    fn tree_collapse_refuses_when_too_few_survive() {
        // 2 blocks total, one is an outlier: removing it leaves only 1
        // survivor, which isn't a "range" — no collapse should occur.
        let tensors = make_block_tensors(0, 2, &[0]);
        let forest = collapse_ranges(build_tree(&tensors));
        let children = blocks_children(&forest);
        assert_eq!(children.len(), 2);
        for child in children {
            assert!(matches!(child, TreeNode::Branch(_)));
        }
    }

    #[test]
    fn tree_collapse_partial_totals_match_full_expansion() {
        // The wrapping Branch's aggregate totals must equal the sum over
        // every block regardless of how the children are grouped for display.
        let tensors = make_block_tensors(0, 6, &[0]);
        let expected_tensors = tensors.len();
        let expected_params: u64 = tensors.iter().map(inspect::TensorInfo::num_elements).sum();
        let forest = collapse_ranges(build_tree(&tensors));
        let TreeNode::Branch(blocks) = forest
            .iter()
            .find(|n| matches!(n, TreeNode::Branch(b) if b.segment == "blocks"))
            .expect("blocks branch present")
        else {
            unreachable!("matched above");
        };
        assert_eq!(blocks.total_tensors, expected_tensors);
        assert_eq!(blocks.total_params, expected_params);

        // And the Ranged child's own totals must equal count * one instance.
        let TreeNode::Ranged(ranged) = blocks
            .children
            .iter()
            .find(|c| matches!(c, TreeNode::Ranged(_)))
            .expect("one Ranged child present")
        else {
            unreachable!("matched above");
        };
        let count = ranged.range_end - ranged.range_start + 1;
        assert_eq!(ranged.total_tensors, 2 * count);
    }

    #[test]
    fn tree_children_sort_numerically_even_when_collapse_fails() {
        // Mirrors the real `ai21labs/Jamba-tiny-dev` shape found live: >= 10
        // numeric siblings where two non-edge indices are periodically
        // structurally different (a hybrid Mamba/Attention stack — layers 4
        // and 8 carry an extra `attn.weight` tensor the other 10 lack).
        // Middle outliers are never tolerated, so collapse must fail
        // entirely — and the fallback must still render children in numeric
        // order, not `BTreeMap`'s lexicographic string order
        // ("0, 1, 10, 11, 2, 3, ..."), which is exactly the bug this test
        // guards against.
        let mut tensors = Vec::new();
        for i in 0..12 {
            tensors.push(make_tensor_info(
                &format!("layers.{i}.mlp.weight"),
                "F32",
                vec![4],
                16,
            ));
            tensors.push(make_tensor_info(
                &format!("layers.{i}.norm.weight"),
                "F32",
                vec![4],
                16,
            ));
            if i == 4 || i == 8 {
                tensors.push(make_tensor_info(
                    &format!("layers.{i}.attn.weight"),
                    "F32",
                    vec![2],
                    8,
                ));
            }
        }

        let forest = collapse_ranges(build_tree(&tensors));
        assert_eq!(forest.len(), 1);
        let TreeNode::Branch(layers) = &forest[0] else {
            panic!(
                "expected the layers branch to remain uncollapsed, got {:?}",
                forest[0]
            );
        };
        assert_eq!(layers.segment, "layers");
        assert_eq!(
            layers.children.len(),
            12,
            "middle outliers must never collapse — every layer stands alone"
        );

        let order: Vec<usize> = layers
            .children
            .iter()
            .map(|c| {
                let TreeNode::Branch(b) = c else {
                    panic!("expected every child to remain an individual Branch, got {c:?}");
                };
                b.segment
                    .parse::<usize>()
                    .expect("every child segment is numeric by construction")
            })
            .collect();
        assert_eq!(
            order,
            (0..12).collect::<Vec<_>>(),
            "children must render in numeric order, not lexicographic (0,1,10,11,...)"
        );
    }

    // ---------- looks_like_default_template ----------

    #[test]
    fn template_detector_fires_on_default_hf_card() {
        // Verbatim opening of the HuggingFace default model card.
        let body = "\
# Model Card for Model ID

<!-- Provide a quick summary of what the model is/does. -->

## Model Details

### Model Description

<!-- Provide a longer summary of what this model is. -->
";
        assert!(looks_like_default_template(body));
    }

    #[test]
    fn template_detector_clears_a_real_readme() {
        // A content-rich README excerpt (no template markers, no HTML comments).
        let body = "\
# Llama 3.2 1B Instruct

A 1B-parameter instruction-tuned Llama 3.2 model trained on a mixture of
public and proprietary data. Optimized for low-latency on-device inference.

## Usage

```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(\"meta-llama/Llama-3.2-1B\")
```

## License

This model is released under the Llama 3.2 community license.
";
        assert!(!looks_like_default_template(body));
    }

    #[test]
    fn template_detector_is_robust_to_blank_input() {
        assert!(!looks_like_default_template(""));
    }

    #[test]
    fn template_detector_fires_on_high_comment_density() {
        // 5 HTML comments out of 12 lines = 41% — above the 30% threshold.
        let body = "\
# Random Custom Title

Some intro text here.
<!-- comment 1 -->
<!-- comment 2 -->
<!-- comment 3 -->
<!-- comment 4 -->
<!-- comment 5 -->
More content.
More content.
More content.
More content.
";
        assert!(looks_like_default_template(body));
    }

    // ---------- format_header_line ----------

    #[test]
    fn format_header_line_safetensors_with_total() {
        let line = format_header_line(64_768, Some(1_073_741_824), false);
        assert!(line.starts_with("Header:"), "got: {line}");
        assert!(
            line.contains("(JSON)"),
            "safetensors line should keep `(JSON)` suffix, got: {line}"
        );
        assert!(
            line.contains("total"),
            "safetensors line with file_size should include `total`, got: {line}"
        );
    }

    #[test]
    fn format_header_line_safetensors_without_total() {
        let line = format_header_line(64_768, None, false);
        assert!(line.starts_with("Header:"), "got: {line}");
        assert!(line.contains("(JSON)"), "got: {line}");
        assert!(
            !line.contains("total"),
            "no file_size → no `total` clause, got: {line}"
        );
    }

    #[test]
    fn format_header_line_headerless_with_total() {
        // Shared branch for GGUF / NPZ / PTH (v0.11.1) — all three report
        // header_size == 0 and pass is_headerless == true.
        let line = format_header_line(0, Some(3_705_032_704), true);
        assert!(
            line.starts_with("Size:"),
            "headerless-format line should use `Size:` label, got: {line}"
        );
        assert!(
            !line.contains("(JSON)"),
            "headerless-format line must not have safetensors-flavoured `(JSON)`, got: {line}"
        );
        assert!(
            !line.contains(" 0 B "),
            "headerless-format line must not show the meaningless `0 B` prefix, got: {line}"
        );
    }

    #[test]
    fn format_header_line_headerless_without_total() {
        let line = format_header_line(0, None, true);
        assert_eq!(line, "Size:     (size unknown)");
    }

    // ---------- format_metadata_lines ----------

    #[test]
    fn format_metadata_lines_empty_returns_empty_vec() {
        let meta: HashMap<String, String> = HashMap::new();
        let lines = format_metadata_lines(&meta);
        assert!(
            lines.is_empty(),
            "empty metadata → no lines, got: {lines:?}"
        );
    }

    #[test]
    fn format_metadata_lines_inline_under_threshold() {
        let mut meta: HashMap<String, String> = HashMap::new();
        meta.insert("quant_method".to_owned(), "gptq".to_owned());
        meta.insert("bits".to_owned(), "4".to_owned());
        meta.insert("group_size".to_owned(), "128".to_owned());
        let lines = format_metadata_lines(&meta);
        assert_eq!(
            lines.len(),
            1,
            "≤ 6 keys → single inline line, got: {lines:?}"
        );
        let line = &lines[0];
        assert!(
            line.starts_with("Metadata: "),
            "inline form starts with `Metadata: `, got: {line}"
        );
        // All three k=v pairs must appear; ordering is alphabetical-sorted so deterministic.
        assert!(line.contains("bits=4"), "got: {line}");
        assert!(line.contains("group_size=128"), "got: {line}");
        assert!(line.contains("quant_method=gptq"), "got: {line}");
        // Sort check: `bits` < `group_size` < `quant_method` alphabetically.
        let bits_pos = line.find("bits=").expect("bits=");
        let group_pos = line.find("group_size=").expect("group_size=");
        let quant_pos = line.find("quant_method=").expect("quant_method=");
        assert!(bits_pos < group_pos, "expected alphabetical order");
        assert!(group_pos < quant_pos, "expected alphabetical order");
    }

    #[test]
    fn format_metadata_lines_tabular_over_threshold() {
        // 7 keys → above the threshold; switches to tabular block.
        let mut meta: HashMap<String, String> = HashMap::new();
        meta.insert("general.architecture".to_owned(), "llama".to_owned());
        meta.insert("general.name".to_owned(), "Mistral-7B".to_owned());
        meta.insert("general.quantization".to_owned(), "Q4_K_M".to_owned());
        meta.insert("llama.context_length".to_owned(), "32768".to_owned());
        meta.insert("llama.head_count".to_owned(), "32".to_owned());
        meta.insert("tokenizer.ggml.bos_token_id".to_owned(), "1".to_owned());
        meta.insert("gguf.version".to_owned(), "3".to_owned());

        let lines = format_metadata_lines(&meta);
        assert!(lines.len() > 1, "> 6 keys → tabular block, got: {lines:?}");
        assert_eq!(
            lines[0], "Metadata:",
            "first line is the `Metadata:` header"
        );
        // Sort clusters by prefix automatically: `general.*` then `gguf.*` then `llama.*` then `tokenizer.*`.
        let body = lines[1..].join("\n");
        let arch_pos = body
            .find("general.architecture=")
            .expect("general.architecture");
        let name_pos = body.find("general.name=").expect("general.name");
        let gguf_pos = body.find("gguf.version=").expect("gguf.version");
        let llama_pos = body
            .find("llama.context_length=")
            .expect("llama.context_length");
        let tok_pos = body
            .find("tokenizer.ggml.bos_token_id=")
            .expect("tokenizer.*");
        assert!(arch_pos < name_pos, "alphabetical within `general.*`");
        assert!(name_pos < gguf_pos, "`general.*` precedes `gguf.*`");
        assert!(gguf_pos < llama_pos, "`gguf.*` precedes `llama.*`");
        assert!(llama_pos < tok_pos, "`llama.*` precedes `tokenizer.*`");
        // Every key line has the two-space indent.
        for line in &lines[1..] {
            assert!(
                line.starts_with("  "),
                "tabular value line must be indented, got: {line:?}"
            );
        }
    }

    #[test]
    fn format_metadata_lines_multiline_value_renders_as_block() {
        // ≥ 7 keys so we're in tabular mode; one value contains newlines.
        let chat_template = "{%- for message in messages %}\n{{- '<|im_start|>' + message['role'] + '\\n' }}\n{%- endfor -%}";
        let mut meta: HashMap<String, String> = HashMap::new();
        meta.insert("a".to_owned(), "1".to_owned());
        meta.insert("b".to_owned(), "2".to_owned());
        meta.insert("c".to_owned(), "3".to_owned());
        meta.insert("d".to_owned(), "4".to_owned());
        meta.insert("e".to_owned(), "5".to_owned());
        meta.insert("f".to_owned(), "6".to_owned());
        meta.insert("z_chat_template".to_owned(), chat_template.to_owned());

        let lines = format_metadata_lines(&meta);
        // The multi-line key should appear as `  z_chat_template=` (no value on the same line)
        // followed by indented continuation lines.
        let key_line_idx = lines
            .iter()
            .position(|l| l == "  z_chat_template=")
            .expect("multi-line key gets its own header line");
        let next = lines
            .get(key_line_idx + 1)
            .expect("at least one continuation line");
        assert!(
            next.starts_with("    "),
            "continuation lines have 4-space indent, got: {next:?}"
        );
        assert!(
            next.contains("for message"),
            "first continuation line carries the value, got: {next:?}"
        );
    }

    #[test]
    fn format_metadata_lines_sort_is_deterministic() {
        let mut meta: HashMap<String, String> = HashMap::new();
        for i in 0..10 {
            meta.insert(format!("key_{i:02}"), format!("value_{i}"));
        }
        let first = format_metadata_lines(&meta);
        let second = format_metadata_lines(&meta);
        assert_eq!(first, second, "sort must be deterministic across runs");
    }

    // ---------- format_quant_lines ----------

    #[test]
    fn format_quant_lines_returns_empty_for_none() {
        let lines = format_quant_lines(None);
        assert!(lines.is_empty(), "None input → no lines, got: {lines:?}");
    }

    #[test]
    fn format_quant_lines_returns_two_lines_for_some() {
        let q = inspect::QuantInfo {
            scheme: "Bnb4".to_owned(),
            stored_bytes: 4_400_000_000,      // ~4.10 GiB
            dequantized_bytes: 8_810_000_000, // ~8.21 GiB
        };
        let lines = format_quant_lines(Some(&q));
        assert_eq!(
            lines.len(),
            2,
            "Some input → exactly two lines, got: {lines:?}"
        );
        assert!(
            lines[0].starts_with("Format:"),
            "first line is the Format: header, got: {}",
            lines[0]
        );
        assert!(
            lines[0].contains("Bnb4"),
            "Format line carries the scheme string, got: {}",
            lines[0]
        );
        assert!(
            lines[1].starts_with("Size:"),
            "second line is the Size: header, got: {}",
            lines[1]
        );
    }

    #[test]
    fn format_quant_lines_size_uses_stored_arrow_dequantised() {
        let q = inspect::QuantInfo {
            scheme: "FineGrainedFp8".to_owned(),
            stored_bytes: 4_400_000_000,
            dequantized_bytes: 8_810_000_000,
        };
        let lines = format_quant_lines(Some(&q));
        let size_line = &lines[1];
        assert!(
            size_line.contains(" stored -> "),
            "Size line must use the `stored -> ` arrow separator, got: {size_line}"
        );
        assert!(
            size_line.ends_with("(BF16)"),
            "Size line must annotate the dequantised side with `(BF16)`, got: {size_line}"
        );
    }
    #[test]
    fn left_out_note_is_empty_without_files() {
        assert_eq!(left_out_note(None, "extra", &[]), None);
        assert_eq!(left_out_notes(None, &[]), Vec::<String>::new());
    }

    #[test]
    fn left_out_note_names_one_file_with_its_size() {
        assert_eq!(
            left_out_note(
                None,
                "not named by the shard index",
                &[("original/model.safetensors", Some(2048))]
            )
            .as_deref(),
            Some(
                "Left out 1 file (2.0 KiB) not named by the shard index: \
                 original/model.safetensors"
            )
        );
    }

    #[test]
    fn left_out_note_names_three_then_counts_the_rest() {
        let files = [
            ("original/a.safetensors", Some(1)),
            ("original/b.safetensors", Some(2)),
            ("original/c.safetensors", Some(3)),
            ("original/d.safetensors", Some(4)),
            ("original/e.safetensors", Some(5)),
        ];
        assert_eq!(
            left_out_note(Some("org/model"), "not named by the shard index", &files).as_deref(),
            Some(
                "Left out 5 files (15 B) not named by the shard index in org/model: \
                 original/a.safetensors, original/b.safetensors, original/c.safetensors \
                 and 2 more"
            )
        );
    }

    #[test]
    fn left_out_note_drops_the_total_when_a_size_is_unknown() {
        let files = [("a.safetensors", Some(1)), ("b.safetensors", None)];
        assert_eq!(
            left_out_note(None, "not named by the shard index", &files).as_deref(),
            Some("Left out 2 files not named by the shard index: a.safetensors, b.safetensors")
        );
    }

    #[test]
    fn status_compares_with_the_download_the_sidecar_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let config = |preset| status_config(dir.path(), Some("v1"), None, preset, true).unwrap();
        assert!(config(None).is_none(), "no preset anywhere");
        assert!(config(Some(&Preset::Gguf)).is_some());

        let snapshot = |preset: &str| cache::Snapshot {
            version: cache::SNAPSHOT_VERSION,
            revision: "main".to_owned(),
            preset: Some(preset.to_owned()),
            filter: vec!["*.md".to_owned()],
            exclude: Vec::new(),
        };
        cache::write_snapshot_with_variant(dir.path(), &snapshot("safetensors"), Some("fp16"))
            .unwrap();
        for preset in [None, Some(&Preset::Safetensors)] {
            let config = config(preset).unwrap();
            assert_eq!(config.variant(), Some("fp16"));
            assert_eq!(config.revision(), Some("v1"));
        }
        let other = config(Some(&Preset::Gguf)).unwrap();
        assert_eq!(other.variant(), None, "recorded for another preset");
        let plain = status_config(dir.path(), None, None, None, false)
            .unwrap()
            .unwrap();
        assert_eq!(plain.variant(), None, "asked to ignore it");

        cache::write_snapshot(dir.path(), &snapshot("from-the-future")).unwrap();
        assert!(config(None).is_none(), "an unknown preset says nothing");
    }

    #[test]
    fn preset_names_read_back_as_the_same_preset() {
        for preset in <Preset as clap::ValueEnum>::value_variants() {
            let name = preset_name(preset);
            let back = <Preset as clap::ValueEnum>::from_str(name, false).unwrap();
            assert_eq!(preset_name(&back), name);
        }
    }
}
