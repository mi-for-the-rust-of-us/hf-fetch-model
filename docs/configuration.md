# Configuration

All download functions accept a `FetchConfig` built via the builder pattern.

## Quick start

```rust
use hf_fetch_model::{FetchConfig, Filter};

// Preset — safetensors + config files
let config = Filter::safetensors()
    .on_progress(|e| println!("{}: {:.1}%", e.filename, e.percent))
    .build()?;

let outcome = hf_fetch_model::download_with_config(
    "google/gemma-2-2b-it".to_owned(),
    &config,
).await?;
```

## Builder methods

| Method | Description | Default |
|--------|-------------|---------|
| `.revision(rev)` | Git revision (branch, tag, SHA) | `"main"` |
| `.token(tok)` | Auth token | `HF_TOKEN`, else the `hf auth login` token file (see below) |
| `.token_from_env()` | Read `HF_TOKEN` env var explicitly | — |
| `.filter(glob)` | Include pattern (repeatable) | all files |
| `.exclude(glob)` | Exclude pattern (repeatable) | none |
| `.concurrency(n)` | Parallel file downloads | auto-tuned |
| `.output_dir(path)` | Custom cache directory, for downloads and for the `inspect` functions' `_with_config` twins | HF default |
| `.timeout_per_file(dur)` | Ceiling on any single file transfer | 300s |
| `.timeout_total(dur)` | Hard wall-clock cap on the whole batch (including retries and in-flight files), independent of the per-file timeout | unlimited |
| `.max_retries(n)` | Retries per file | 3 |
| `.verify_checksums(bool)` | SHA256 verification | true |
| `.chunk_threshold(bytes)` | Min file size for multi-connection download | auto-tuned |
| `.connections_per_file(n)` | Parallel connections per large file | auto-tuned |
| `.on_progress(closure)` | Progress callback (sync) | — |
| `.progress_channel()` | Returns `(self, ProgressReceiver)` for async consumers | — |

## Authentication

Without `.token(..)`, every request carries the token the Python tools would use: `HF_TOKEN` (or the legacy `HUGGING_FACE_HUB_TOKEN`), else the token file, which is `HF_TOKEN_PATH` or `token` in the HuggingFace home (`HF_HOME`, else `$XDG_CACHE_HOME/huggingface`, else `~/.cache/huggingface`), where `hf auth login` writes it. `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` turns that lookup off; an explicit token is still sent. `hf_fetch_model::auth::resolve_token(None)` returns the token a request would carry.

## Reading a config back

A built `FetchConfig` returns what was set: `token()`, `revision()` and `output_dir()` (since v0.12.3), beside `concurrency()`, `connections_per_file()` and `chunk_threshold()`. `token()` returns only an explicit token; `None` means each request resolves one as described above, so `auth::resolve_token(config.token())` gives the token a request would actually carry.

```rust
use hf_fetch_model::{FetchConfig, auth};

let config = FetchConfig::builder().revision("v1.0").build()?;
assert_eq!(config.revision(), Some("v1.0"));
assert_eq!(config.output_dir(), None); // the default HF cache
let effective = auth::resolve_token(config.token());
```

## Filter presets

Five presets cover common patterns:

```rust
// Safetensors weights + configs (*.safetensors, *.json, *.txt)
let config = Filter::safetensors().build()?;

// GGUF quantized models (*.gguf, *.json, *.txt)
let config = Filter::gguf().build()?;

// NumPy weights, e.g. GemmaScope transcoders (*.npz, *.npy, config.yaml, *.json, *.txt)
let config = Filter::npz().build()?;

// PyTorch .bin weights (pytorch_model*.bin, *.json, *.txt)
let config = Filter::pth().build()?;

// Config files only, no weights (*.json, *.txt, *.md)
let config = Filter::config_only().build()?;
```

Since v0.14.4 `Filter::safetensors()` no longer downloads the copies it can recognise. It leaves out a precision variant beside its plain file, the files a `diffusers` pipeline does not use, and a second copy of the root weights; the [CLI reference](cli-reference.md#what---preset-safetensors-leaves-out) gives the rules. It does so by turning on `follow_loader`, which you can set on any builder:

```rust
// The fp16 files where a folder has them, the plain ones elsewhere
let config = Filter::safetensors().variant("fp16").build()?;

// Every .safetensors file, as before v0.14.4
let config = Filter::safetensors().follow_loader(false).build()?;

// The preset's choice, and this folder whatever the rules say
let config = Filter::safetensors().filter("original/*").build()?;
```

A file that matches a pattern added with `.filter()` is always downloaded. To see what is left out, ask for the [detailed plan](#download-plan-dry-run-api).

Presets are starting points — chain additional builder calls to customize:

```rust
let config = Filter::safetensors()
    .revision("v1.0")
    .token_from_env()
    .concurrency(2)
    .build()?;
```

## Single-file download

```rust
use hf_fetch_model::FetchConfig;

let config = FetchConfig::builder()
    .on_progress(|e| println!("{}: {:.1}%", e.filename, e.percent))
    .build()?;

let outcome = hf_fetch_model::download_file(
    "mntss/clt-gemma-2-2b-426k".to_owned(),
    "W_enc_0.safetensors",
    &config,
).await?;
```

## Async progress channel

For async consumers (GUI/TUI apps), use `progress_channel()` instead of `on_progress()` to receive updates via a `tokio::sync::watch` receiver:

```rust
use hf_fetch_model::{FetchConfig, Filter};

let (builder, mut progress_rx) = Filter::safetensors()
    .progress_channel();
let config = builder.build()?;

// Spawn a task to consume progress updates
tokio::spawn(async move {
    while progress_rx.changed().await.is_ok() {
        let event = progress_rx.borrow();
        println!("{}: {:.1}%", event.filename, event.percent);
    }
});

let outcome = hf_fetch_model::download_with_config(
    "google/gemma-2-2b-it".to_owned(),
    &config,
).await?;
```

Both `on_progress()` and `progress_channel()` can be active simultaneously — the callback fires synchronously in the download task, while the watch channel coalesces updates for async polling.

## Blocking wrappers

For non-async callers, every download function has a `_blocking` variant:

```rust
let outcome = hf_fetch_model::download_blocking(
    "google/gemma-2-2b-it".to_owned(),
)?;

let outcome = hf_fetch_model::download_file_blocking(
    "mntss/clt-gemma-2-2b-426k".to_owned(),
    "config.yaml",
    &config,
)?;
```

## Download plan (dry-run API)

Before downloading, you can compute a plan that shows what needs downloading vs. what is already cached:

```rust
use hf_fetch_model::{FetchConfig, Filter, download_plan};

let config = Filter::safetensors().build()?;
let plan = download_plan("google/gemma-2-2b-it", &config).await?;

println!("Total: {} bytes", plan.total_bytes);
println!("Cached: {} bytes", plan.cached_bytes);
println!("To download: {} bytes ({} files)",
    plan.download_bytes, plan.files_to_download());
```

`download_plan_detailed` (since v0.14.4) returns the same plan with what the preset leaves out, and why:

```rust
let detailed = hf_fetch_model::download_plan_detailed("openai/gpt-oss-20b", &config).await?;
println!("To download: {} bytes", detailed.plan.download_bytes);
for file in &detailed.left_out {
    println!("left out: {} ({:?})", file.filename, file.reason);
}
```

Its `variant_missing` lists the folders that lack the variant asked for, and `pipeline_unread` says why a `model_index.json` could not be read.

The plan also computes an optimized config based on the file size distribution:

```rust
// Get recommended settings (concurrency, connections/file, chunk threshold)
let optimized = plan.recommended_config()?;

// Or customize from the recommended baseline
let custom = plan.recommended_config_builder()
    .concurrency(2)
    .build()?;

// Download with the config the plan was made with: it decides which files
let outcome = hf_fetch_model::download_with_plan(&plan, &config).await?;
```

The recommended config holds performance settings only. It has no filters, so passing it to `download_with_plan` fetches the whole repo, including what the plan leaves out: add your own filters to `recommended_config_builder()` first.

When no explicit plan is used, `download_with_config()` internally computes a plan and applies recommended settings for any fields the caller did not explicitly set.

## Cache and download outcome

All download functions return `DownloadOutcome<T>`, which distinguishes cache hits from network downloads:

```rust
let outcome = hf_fetch_model::download(
    "google/gemma-2-2b-it".to_owned(),
).await?;

if outcome.is_cached() {
    println!("Resolved from local cache (no network).");
}

let path = outcome.into_inner();
```

## Header inspection

Read tensor metadata without downloading full weight files. The library checks the local cache first and only makes HTTP Range requests on cache miss. Since v0.12.3 the eight cache-first entry points that take a repo id, and their `_with_config` twins, are re-exported at the crate root as well as living in `inspect`.

```rust
use hf_fetch_model::inspect;
use std::path::Path;

// Single file: cache-first; on a miss, typically 3–4 HTTP Range requests,
// counted in `stats` (`None` when the header came from the cache)
let (info, source, stats) = hf_fetch_model::inspect_safetensors(
    "google/gemma-2-2b-it",
    "model-00001-of-00002.safetensors",
    None,  // token
    None,  // revision (defaults to "main")
).await?;

for tensor in &info.tensors {
    println!("{}: {:?} {}", tensor.name, tensor.shape, tensor.dtype);
}
println!("{} tensors, {} params", info.tensors.len(), info.total_params());

// Local file only (no network)
let info = inspect::inspect_safetensors_local(Path::new("model.safetensors"))?;

// Cache-only (fail if not cached)
let info = inspect::inspect_safetensors_cached("google/gemma-2-2b-it", "model.safetensors", None)?;

// Shard index for sharded models (1 request instead of 2×N)
if let Some(index) = inspect::fetch_shard_index("google/gemma-2-2b-it", None, None).await? {
    println!("{} shards, {} tensors", index.shards.len(), index.weight_map.len());
}
```

`TensorInfo` provides helpers: `num_elements()` (product of shape), `byte_len()` (data size from offsets), and `dtype_bytes()` (bytes per element for known dtypes).

All types derive `serde::Serialize` for JSON output.

The other three formats take the same arguments and return the same triple: `inspect_gguf`, `inspect_npz` and `inspect_pth`, each cache-first with a remote fallback over HTTP Range.

Those four, `inspect_repo_safetensors`, `fetch_shard_index`, `fetch_model_config` and `fetch_adapter_config` each have a `_with_config` twin (since v0.12.3) that takes the token, the revision and the cache directory from a `FetchConfig`. Its cache-first lookup reads `output_dir`, the cache a download with the same config writes to, so files you downloaded into a custom directory are inspected from disk instead of over the network. The config's other settings have no meaning for a header read and are ignored:

```rust
use hf_fetch_model::FetchConfig;
use std::path::PathBuf;

let config = FetchConfig::builder()
    .output_dir(PathBuf::from("/data/hf-cache"))
    .build()?;

let (info, source, stats) = hf_fetch_model::inspect_safetensors_with_config(
    "google/gemma-2-2b-it",
    "model-00001-of-00002.safetensors",
    &config,
).await?;
```

The cache-only functions (`inspect_*_cached`, `fetch_*_cached`, `list_cached_*`) take no config and always read the default cache.

A repo-level read counts each weight once. `inspect_repo_safetensors` and `inspect::inspect_repo_safetensors_cached` read the files `transformers` or `diffusers` would load: the shards an index names (since v0.14.3), and since v0.14.4 a pipeline's components and the plain file rather than a variant beside it. A second copy of the weights (`openai/gpt-oss-20b`'s `original/model.safetensors`) is not counted twice. The `_detailed` variants return the same shards in a `RepoSafetensors`, with the files left out in its `left_out` field:

```rust
let repo = hf_fetch_model::inspect_repo_safetensors_detailed("openai/gpt-oss-20b", None, None).await?;
println!("{} shards read", repo.shards.len());
for file in &repo.left_out {
    println!("left out: {} ({:?} bytes, {:?})", file.filename, file.size, file.reason);
}
```

A rule that would leave nothing to read does not apply, so a cache holding only some other `.safetensors` file still shows it. To read a precision variant, pass a config built with `.variant("fp16")` to `inspect_repo_safetensors_detailed_with_config`, or to `inspect::inspect_repo_safetensors_cached_detailed_with_config` for the cache alone.

## Shared HTTP client

`repo::list_repo_files_with_metadata()` takes a `&reqwest::Client` parameter to reuse TCP/TLS connections. Use `build_client()` to create one with the standard connect timeout and auth headers:

```rust
use hf_fetch_model::{build_client, repo};

let client = build_client(Some("hf_..."))?;
let files = repo::list_repo_files_with_metadata(
    "google/gemma-2-2b-it", Some("hf_..."), None, &client,
).await?;
```

Its TLS is `reqwest`'s `rustls`, which since v0.14.1 hf-fm requires at 0.23.49 or later, a version that offers the post-quantum hybrid `X25519MLKEM768` first ([FAQ](FAQ.md#are-hf-fms-connections-post-quantum)). That holds for a `reqwest::Client` you build yourself too, since the floor applies to the one `rustls` in your dependency graph, unless your program installs its own process-wide `rustls::crypto::CryptoProvider` or hands `reqwest` its own `rustls` configuration.

## Cache disk usage

```rust
use hf_fetch_model::cache;

// Per-repo file breakdown (sorted by size descending)
let files = cache::cache_repo_usage("google/gemma-2-2b-it")?;
for f in &files {
    println!("{}: {} bytes", f.filename, f.size);
}

// Cache-wide summary (all repos)
let summaries = cache::cache_summary()?;
for s in &summaries {
    println!("{}: {} bytes, {} files", s.repo_id, s.total_size, s.file_count);
}
```

To compare a cache with the Hub, `cache::repo_status_with_config` (since v0.14.4) takes the `FetchConfig` of a download: a file that config would not fetch is `Excluded`, not `Missing`.

The first two answer different questions. `cache_repo_usage` lists a repo's logical files, each at its own size. Since v0.12.2, `total_size` is the bytes the repo's whole directory occupies on disk, which is what deleting it would free. The two can differ: on Windows, where snapshot files written before v0.12.6 are copies of their blobs rather than links, the repo holds those bytes twice. `cache::plan_dedupe` and `cache::apply_dedupe` (since v0.12.6) replace each such copy with a hard link to its blob, after comparing the two byte for byte:

```rust
use hf_fetch_model::cache;

let plan = cache::plan_dedupe("microsoft/Phi-3.5-mini-instruct")?;
println!("up to {} bytes", plan.reclaimable_bytes());
let report = cache::apply_dedupe(&plan, false); // `true` also hashes each copy
println!("reclaimed {} bytes in {} files", report.reclaimed_bytes, report.linked);
for skip in &report.skipped {
    println!("left alone {}: {}", skip.path.display(), skip.reason);
}
```

`cache::plan_move` and `cache::apply_move` (since v0.13.0) move a repo to another disk and leave a link to it in the cache, as `hf-fm cache move` does. The plan only reads, refuses what the move could not do safely, and counts what an interrupted earlier run already copied. The apply step copies and verifies every file, swaps the cache entry for a link, checks it, and drops the original (or keeps it, with `true`). `cache::plan_move_back` plans the way home, and `cache::apply_move_with_progress` reports each step to a callback:

```rust
use hf_fetch_model::cache;
use std::path::Path;

let plan = cache::plan_move(
    cache::RepoType::Model,
    "mntss/clt-gemma-2-2b-2.5M",
    Path::new("D:/hf-cache"),
)?;
println!("{} bytes to copy into {}", plan.bytes_to_copy(), plan.destination.display());
let report = cache::apply_move_with_progress(&plan, false, |event| {
    if let cache::MoveEvent::Progress { done, total } = event {
        eprint!("\r{done}/{total}");
    }
})?;
println!("copied {} bytes, {} resumed", report.copied_bytes, report.resumed_bytes);
```

A moved repo depends on the disk it was moved to. While that disk is unplugged (or, for a link that holds a drive letter, has another one), the link in the cache leads nowhere and every size reads `0`; `cache::relocated_target_missing` and its by-ID twin `cache::repo_relocated_target_missing` (both since v0.13.1) tell that case from an empty repo, as `hf-fm du` does when it marks the row `TARGET MISSING`:

```rust
use hf_fetch_model::cache;

if cache::repo_relocated_target_missing(cache::RepoType::Model, "gpt2")? {
    if let Some(target) = cache::repo_relocated_to(cache::RepoType::Model, "gpt2")? {
        eprintln!("gpt2 links to {}, which does not resolve", target.display());
    }
}
```

On Windows, a link that `apply_move` writes since v0.14.0 names the volume (`\\?\Volume{GUID}\…`), found with `mountvol`, so it follows the disk under any drive letter. `MovePlan::link_target` is the path the link will hold, and `MovePlan::link_fallback` the reason it holds the drive letter instead, when `mountvol` names no volume; `MoveReport` carries both for the link actually written. For such a link, once it is known not to resolve, `cache::relocated_volume_connected` (since v0.14.0) says which cause leaves it dangling (it looks at the volume only, so ask `relocated_target_missing` first), `Some(false)` for a volume that is not connected and `Some(true)` for a directory gone from one that is; it returns `None` for a link that holds a drive letter, where a letter that is back may belong to another disk:

```rust
use hf_fetch_model::cache;

let dangling = cache::repo_relocated_target_missing(cache::RepoType::Model, "gpt2")?;
if let (true, Some(target)) = (dangling, cache::repo_relocated_to(cache::RepoType::Model, "gpt2")?) {
    match cache::relocated_volume_connected(&target) {
        Some(false) => eprintln!("reconnect the disk, under any drive letter"),
        Some(true) => eprintln!("the directory is gone from {}", target.display()),
        None => {} // a drive-letter link, or not Windows
    }
}
```

`cache::plan_relink` (since v0.14.0) plans `hf-fm cache move --relink`: pointing a repo's link, live or dangling, at a copy of its bytes already at `<dir>/<folder>`, made by other means. The plan only reads; nothing is hashed until `apply_move` runs, which checks the copy offline against the SHA-256 names of its files (`MoveEvent::Checking`, then `File` and `Progress` events), refuses a copy that differs from what a live link leads to, and swaps the link. It copies nothing and deletes nothing, so `keep_original` does not apply, and the old target, when it still resolves to another directory, is reported as `MoveOriginal::Kept`:

```rust
use hf_fetch_model::cache;
use std::path::Path;

let plan = cache::plan_relink(cache::RepoType::Model, "gpt2", Path::new("E:/hf-cache"))?;
println!(
    "{} files ({} bytes) to hash, {} no SHA-256 name covers",
    plan.files_to_hash, plan.bytes_to_hash, plan.unchecked_files
);
let report = cache::apply_move(&plan, false)?;
println!(
    "checked {} files; {} snapshot files are copies `cache dedupe` can link",
    report.hashed_files, report.duplicated_copies
);
```
