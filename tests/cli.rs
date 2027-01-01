// SPDX-License-Identifier: MIT OR Apache-2.0

//! CLI integration tests for `hf-fetch-model`.
//!
//! These tests exercise the binary output directly using `std::process::Command`.
//! They require the `cli` feature to compile (the binary needs `clap`).
//! Network tests use `julien-c/dummy-unknown`, a tiny public `HuggingFace` Hub repo.
//! Run with: `cargo test --all-features`

#![cfg(feature = "cli")]
#![allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]

use serde_json::Value;
use std::process::Command;

/// Builds a `Command` targeting the `hf-fetch-model` binary.
fn hf_fm() -> Command {
    Command::new(env!("CARGO_BIN_EXE_hf-fetch-model"))
}

/// Runs a command and returns `(stdout, stderr, success)`.
fn run(cmd: &mut Command) -> (String, String, bool) {
    let output = cmd
        .output()
        .expect("failed to execute hf-fetch-model binary");
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    (stdout, stderr, output.status.success())
}

/// Parses `--json` command stdout into a [`Value`], failing the test (with the
/// raw output) when it is not valid JSON.
///
/// The real-validation counterpart to substring-matching: a malformed object,
/// truncated stream, or stray human banner fails here instead of slipping past
/// a `.contains()` check.
fn parse_json(stdout: &str) -> Value {
    serde_json::from_str(stdout)
        .unwrap_or_else(|e| panic!("output must be valid JSON ({e}), got:\n{stdout}"))
}

/// Creates a fresh, empty temp directory to use as an isolated `HF_HOME`.
fn temp_hf_home() -> tempfile::TempDir {
    tempfile::tempdir().expect("failed to create temp HF_HOME")
}

/// Runs a command with `HF_HOME` pointed at a fresh, empty temp directory,
/// isolating it from the shared global cache other tests read.
///
/// Returns the `TempDir` guard alongside the usual `run()` output — callers
/// must keep the guard alive (and pass its path to `HF_HOME` on any further
/// commands sharing the same isolated cache) for the duration of the test;
/// dropping it deletes the directory.
fn run_isolated(cmd: &mut Command) -> (tempfile::TempDir, String, String, bool) {
    let dir = temp_hf_home();
    cmd.env("HF_HOME", dir.path());
    let (stdout, stderr, success) = run(cmd);
    (dir, stdout, stderr, success)
}

// -----------------------------------------------------------------------
// Help text (offline — no network needed)
// -----------------------------------------------------------------------

#[test]
fn help_shows_download_description() {
    let (stdout, stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "--help failed: {stderr}");
    assert!(
        stdout.contains("Downloads all files"),
        "help should describe default download behavior, got:\n{stdout}"
    );
}

#[test]
fn help_shows_list_files_subcommand() {
    let (stdout, stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "--help failed: {stderr}");
    assert!(
        stdout.contains("list-files"),
        "help should list the list-files subcommand, got:\n{stdout}"
    );
}

#[test]
fn help_shows_version_number() {
    let (stdout, stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "--help failed: {stderr}");
    let version = env!("CARGO_PKG_VERSION");
    assert!(
        stdout.contains(version),
        "help should contain version {version}, got:\n{stdout}"
    );
}

#[test]
fn help_shows_pth_preset() {
    let (stdout, stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "--help failed: {stderr}");
    assert!(
        stdout.contains("pth"),
        "help should mention pth preset, got:\n{stdout}"
    );
}

#[test]
fn help_shows_dry_run_flag() {
    let (stdout, stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "--help failed: {stderr}");
    assert!(
        stdout.contains("--dry-run"),
        "help should list the --dry-run flag, got:\n{stdout}"
    );
}

#[test]
fn help_shows_flat_flag() {
    let (stdout, stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "--help failed: {stderr}");
    assert!(
        stdout.contains("--flat"),
        "help should show --flat flag, got:\n{stdout}"
    );
}

#[test]
fn download_file_help_shows_flat_flag() {
    let (stdout, stderr, success) = run(hf_fm().args(["download-file", "--help"]));
    assert!(success, "download-file --help failed: {stderr}");
    assert!(
        stdout.contains("--flat"),
        "download-file help should show --flat flag, got:\n{stdout}"
    );
}

#[test]
fn download_file_help_mentions_glob() {
    let (stdout, stderr, success) = run(hf_fm().args(["download-file", "--help"]));
    assert!(success, "download-file --help failed: {stderr}");
    assert!(
        stdout.contains("glob"),
        "download-file help should mention glob support, got:\n{stdout}"
    );
}

#[test]
fn download_file_help_shows_dry_run_flag() {
    let (stdout, stderr, success) = run(hf_fm().args(["download-file", "--help"]));
    assert!(success, "download-file --help failed: {stderr}");
    assert!(
        stdout.contains("--dry-run"),
        "download-file help should show --dry-run flag, got:\n{stdout}"
    );
}

#[test]
fn download_file_dry_run_invalid_repo_format() {
    // Validation rejects a repo id without a slash before any network call.
    let (_stdout, stderr, success) =
        run(hf_fm().args(["download-file", "noSlash", "model.safetensors", "--dry-run"]));
    assert!(
        !success,
        "download-file --dry-run with invalid repo should fail"
    );
    assert!(
        stderr.contains("org/model"),
        "error should mention expected format, got:\n{stderr}"
    );
}

#[test]
fn help_shows_timeout_flags() {
    let (stdout, stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "--help failed: {stderr}");
    for flag in ["--timeout-per-file-secs", "--timeout-total-secs"] {
        assert!(
            stdout.contains(flag),
            "help should show {flag} flag, got:\n{stdout}"
        );
    }
}

#[test]
fn download_file_help_shows_timeout_flags() {
    let (stdout, stderr, success) = run(hf_fm().args(["download-file", "--help"]));
    assert!(success, "download-file --help failed: {stderr}");
    for flag in ["--timeout-per-file-secs", "--timeout-total-secs"] {
        assert!(
            stdout.contains(flag),
            "download-file help should show {flag} flag, got:\n{stdout}"
        );
    }
}

#[test]
fn timeout_flags_accept_numeric_values() {
    // Sanity check: clap should parse the values without erroring.
    // We pass --dry-run so no network call is attempted.
    let (_stdout, stderr, _success) = run(hf_fm().args([
        "--timeout-per-file-secs",
        "1800",
        "--timeout-total-secs",
        "3600",
        "--dry-run",
        "julien-c/dummy-unknown",
    ]));
    // We don't require success here — the dry-run still hits the API to list
    // files and may fail offline. We only require that clap accepted the
    // flags (no "error: invalid value" parse failure).
    assert!(
        !stderr.contains("error: invalid value"),
        "timeout flags should parse cleanly, got:\n{stderr}"
    );
    assert!(
        !stderr.contains("error: unexpected argument"),
        "timeout flags should be recognized, got:\n{stderr}"
    );
}

#[test]
fn list_files_help_shows_all_flags() {
    let (stdout, stderr, success) = run(hf_fm().args(["list-files", "--help"]));
    assert!(success, "list-files --help failed: {stderr}");
    for flag in [
        "--no-checksum",
        "--show-cached",
        "--filter",
        "--preset",
        "--json",
    ] {
        assert!(
            stdout.contains(flag),
            "list-files help should contain {flag}, got:\n{stdout}"
        );
    }
    // --show-cached help should describe the three cache states.
    assert!(
        stdout.contains("partial"),
        "list-files help should describe partial state, got:\n{stdout}"
    );
}

// -----------------------------------------------------------------------
// Error handling (offline or fast-fail)
// -----------------------------------------------------------------------

#[test]
fn list_files_invalid_repo_format() {
    let (_stdout, stderr, success) = run(hf_fm().args(["list-files", "noSlash"]));
    assert!(!success, "list-files with invalid repo should fail");
    assert!(
        stderr.contains("org/model"),
        "error should mention expected format, got:\n{stderr}"
    );
}

#[test]
fn dry_run_invalid_repo_format() {
    let (_stdout, stderr, success) = run(hf_fm().args(["noSlash", "--dry-run"]));
    assert!(!success, "--dry-run with invalid repo should fail");
    assert!(
        stderr.contains("org/model"),
        "error should mention expected format, got:\n{stderr}"
    );
}

#[test]
fn list_files_nonexistent_repo() {
    let (_stdout, stderr, success) =
        run(hf_fm().args(["list-files", "fake/nonexistent-repo-12345"]));
    assert!(!success, "list-files with nonexistent repo should fail");
    // CI environments without HF_TOKEN may get 401 instead of 404.
    assert!(
        stderr.contains("not found") || stderr.contains("401") || stderr.contains("Unauthorized"),
        "error should indicate repo inaccessible, got:\n{stderr}"
    );
}

// -----------------------------------------------------------------------
// list-files (network — uses julien-c/dummy-unknown)
// -----------------------------------------------------------------------

#[test]
fn list_files_default_output() {
    let (stdout, stderr, success) = run(hf_fm().args(["list-files", "julien-c/dummy-unknown"]));
    assert!(success, "list-files failed: {stderr}");

    // Should contain known filenames.
    assert!(
        stdout.contains("config.json"),
        "output should contain config.json, got:\n{stdout}"
    );
    assert!(
        stdout.contains("pytorch_model.bin"),
        "output should contain pytorch_model.bin, got:\n{stdout}"
    );

    // Should contain summary line with file count and "total".
    assert!(
        stdout.contains("files") && stdout.contains("total"),
        "output should contain summary with file count and total, got:\n{stdout}"
    );

    // Should contain SHA256 header by default.
    assert!(
        stdout.contains("SHA256"),
        "default output should contain SHA256 header, got:\n{stdout}"
    );
}

#[test]
fn list_files_quant_repo_shows_range_not_misleading_total() {
    // bartowski/gemma-2-2b-it-GGUF holds ~11 mutually-exclusive .gguf quant
    // files, not shards of one logical file — the footer must show a
    // min-to-max range, not a "31 files, 509 GiB total"-style sum nobody
    // would ever download.
    let (stdout, stderr, success) = run(hf_fm().args([
        "list-files",
        "bartowski/gemma-2-2b-it-GGUF",
        "--preset",
        "gguf",
    ]));
    assert!(
        success,
        "list-files on a quant repo should succeed: {stderr}"
    );
    assert!(
        stdout.contains("mutually exclusive quants"),
        "got:\n{stdout}"
    );
    assert!(
        stdout.contains(" to "),
        "expected a size range, got:\n{stdout}"
    );
    assert!(
        !stdout.contains(" total"),
        "a quant repo's footer should not claim a misleading total, got:\n{stdout}"
    );
}

#[test]
fn list_files_quant_repo_json_has_range_fields() {
    let (stdout, stderr, success) = run(hf_fm().args([
        "list-files",
        "bartowski/gemma-2-2b-it-GGUF",
        "--preset",
        "gguf",
        "--json",
    ]));
    assert!(
        success,
        "list-files --json on a quant repo should succeed: {stderr}"
    );
    let v = parse_json(&stdout);
    assert_eq!(
        v.get("quant_alternatives").and_then(Value::as_bool),
        Some(true),
        "got:\n{stdout}"
    );
    assert!(
        v.get("size_min").and_then(Value::as_u64).is_some(),
        "got:\n{stdout}"
    );
    assert!(
        v.get("size_max").and_then(Value::as_u64).is_some(),
        "got:\n{stdout}"
    );
    // `total_bytes` stays present and well-defined even though it's not the
    // useful number for this repo shape — additive schema change.
    assert!(v.get("total_bytes").and_then(Value::as_u64).is_some());
}

#[test]
fn list_files_non_quant_repo_json_omits_range_fields() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["list-files", "julien-c/dummy-unknown", "--json"]));
    assert!(success, "list-files --json failed: {stderr}");
    let v = parse_json(&stdout);
    assert_eq!(
        v.get("quant_alternatives").and_then(Value::as_bool),
        Some(false),
        "got:\n{stdout}"
    );
    assert!(v.get("size_min").is_none(), "got:\n{stdout}");
    assert!(v.get("size_max").is_none(), "got:\n{stdout}");
}

#[test]
fn search_show_size_renders_range_for_quant_repo() {
    let (stdout, stderr, success) = run(hf_fm().args([
        "search",
        "bartowski/gemma-2-2b-it-GGUF",
        "--exact",
        "--show",
        "size",
    ]));
    assert!(
        success,
        "search --exact --show size on a quant repo should succeed: {stderr}"
    );
    assert!(
        stdout.contains(" to "),
        "expected a size range for a multi-quant repo, got:\n{stdout}"
    );
}

#[test]
fn search_help_shows_token_flag() {
    let (stdout, stderr, success) = run(hf_fm().args(["search", "--help"]));
    assert!(success, "search --help failed: {stderr}");
    assert!(
        stdout.contains("--token"),
        "search help should show the --token flag, got:\n{stdout}"
    );
}

#[test]
fn search_show_size_with_explicit_token_still_succeeds() {
    // Regression pin: search --show size's concurrent size fan-out used to
    // build an unauthenticated client regardless of --token. This doesn't
    // assert on auth actually taking effect (would need a real gated/private
    // fixture), just that passing --token doesn't break the happy path for
    // a public repo.
    let (stdout, stderr, success) = run(hf_fm().args([
        "search",
        "bartowski/gemma-2-2b-it-GGUF",
        "--exact",
        "--show",
        "size",
        "--token",
        "not-a-real-token-but-should-not-crash",
    ]));
    assert!(
        success,
        "search --show size --token should still succeed for a public repo: {stderr}"
    );
    assert!(
        stdout.contains(" to "),
        "expected a size range for a multi-quant repo, got:\n{stdout}"
    );
}

#[test]
fn list_files_no_checksum_hides_sha256() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["list-files", "julien-c/dummy-unknown", "--no-checksum"]));
    assert!(success, "list-files --no-checksum failed: {stderr}");
    assert!(
        !stdout.contains("SHA256"),
        "--no-checksum should hide SHA256 header, got:\n{stdout}"
    );
}

#[test]
fn list_files_show_cached_adds_column() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["list-files", "julien-c/dummy-unknown", "--show-cached"]));
    assert!(success, "list-files --show-cached failed: {stderr}");
    assert!(
        stdout.contains("Cached"),
        "--show-cached should add Cached header, got:\n{stdout}"
    );
}

#[test]
fn list_files_show_cached_marks_complete_files() {
    // Self-sufficient: downloads julien-c/dummy-unknown into an isolated
    // HF_HOME first, rather than assuming some other test already cached it
    // in the shared default cache -- the same order-dependent race the
    // dry_run_cached_repo_shows_zero_download / cache_delete_nonexistent_repo
    // fix addressed for two other tests (see CHANGELOG.md [0.11.3] "Known
    // issue"), missed here originally.
    let (dir, _, download_stderr, download_success) =
        run_isolated(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(download_success, "setup download failed: {download_stderr}");

    // Complete files must show ✓, never "partial".
    let (stdout, stderr, success) = run(hf_fm()
        .args(["list-files", "julien-c/dummy-unknown", "--show-cached"])
        .env("HF_HOME", dir.path()));
    assert!(success, "list-files --show-cached failed: {stderr}");
    assert!(
        stdout.contains('\u{2713}'),
        "cached files should show \u{2713} mark, got:\n{stdout}"
    );
    assert!(
        !stdout.contains("partial"),
        "fully cached files should not show 'partial', got:\n{stdout}"
    );
    // Summary should report cached count.
    assert!(
        stdout.contains("cached"),
        "summary should mention cached count, got:\n{stdout}"
    );
}

#[test]
fn list_files_filter_limits_output() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["list-files", "julien-c/dummy-unknown", "--filter", "*.json"]));
    assert!(success, "list-files --filter failed: {stderr}");
    assert!(
        stdout.contains("config.json"),
        "filtered output should contain config.json, got:\n{stdout}"
    );
    assert!(
        !stdout.contains("pytorch_model.bin"),
        "filtered output should NOT contain pytorch_model.bin, got:\n{stdout}"
    );
}

#[test]
fn list_files_json_output() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["list-files", "julien-c/dummy-unknown", "--json"]));
    assert!(success, "list-files --json failed: {stderr}");

    // REAL validation: parse the output, then assert schema + invariants
    // (a malformed object, wrong type, or broken total fails the parse/asserts).
    let v = parse_json(&stdout);

    assert_eq!(
        v.get("repo_id").and_then(Value::as_str),
        Some("julien-c/dummy-unknown"),
        "repo_id should echo the requested repo, got:\n{stdout}"
    );
    let files = v
        .get("files")
        .and_then(Value::as_array)
        .expect("files must be a JSON array");
    assert!(!files.is_empty(), "files array should not be empty");

    // Invariant: total_bytes == sum(files[].size); file_count == files.len().
    let sum: u64 = files
        .iter()
        .map(|f| {
            f.get("size")
                .and_then(Value::as_u64)
                .expect("size must be a u64")
        })
        .sum();
    assert_eq!(
        v.get("total_bytes").and_then(Value::as_u64),
        Some(sum),
        "total_bytes must equal the sum of file sizes"
    );
    assert_eq!(
        v.get("file_count").and_then(Value::as_u64),
        Some(u64::try_from(files.len()).expect("file count fits u64")),
        "file_count must equal files.len()"
    );

    // sha256 present on every entry as string-or-null; cached absent here.
    for f in files {
        let sha = f
            .get("sha256")
            .expect("every file must carry a sha256 field");
        assert!(
            sha.is_string() || sha.is_null(),
            "sha256 must be a string or null, got:\n{stdout}"
        );
        assert!(
            f.get("cached").is_none(),
            "cached must be absent without --show-cached, got:\n{stdout}"
        );
    }
    assert!(
        v.get("cached_count").is_none(),
        "cached_count must be absent without --show-cached, got:\n{stdout}"
    );
}

#[test]
fn list_files_json_show_cached_has_cached_fields() {
    let (stdout, stderr, success) = run(hf_fm().args([
        "list-files",
        "julien-c/dummy-unknown",
        "--json",
        "--show-cached",
    ]));
    assert!(success, "list-files --json --show-cached failed: {stderr}");

    let v = parse_json(&stdout);
    let files = v
        .get("files")
        .and_then(Value::as_array)
        .expect("files must be a JSON array");

    // Every file carries a cached word from the documented vocabulary, and
    // cached_count equals the number of complete entries.
    let mut complete: u64 = 0;
    for f in files {
        let cached = f
            .get("cached")
            .and_then(Value::as_str)
            .expect("cached must be a string");
        assert!(
            matches!(cached, "complete" | "partial" | "missing"),
            "cached must be complete/partial/missing, got {cached:?}"
        );
        if cached == "complete" {
            complete += 1;
        }
    }
    assert_eq!(
        v.get("cached_count").and_then(Value::as_u64),
        Some(complete),
        "cached_count must equal the count of complete files"
    );
}

// -----------------------------------------------------------------------
// --dry-run (network — uses julien-c/dummy-unknown, likely cached)
// -----------------------------------------------------------------------

#[test]
fn dry_run_shows_repo_and_revision() {
    let (stdout, stderr, success) = run(hf_fm().args(["julien-c/dummy-unknown", "--dry-run"]));
    assert!(success, "--dry-run failed: {stderr}");
    assert!(
        stdout.contains("Repo:"),
        "dry-run should show Repo: header, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Revision:"),
        "dry-run should show Revision: header, got:\n{stdout}"
    );
}

#[test]
fn dry_run_cached_repo_shows_zero_download() {
    // Self-sufficient: downloads julien-c/dummy-unknown into an isolated
    // HF_HOME first, rather than assuming some other test already
    // populated the shared global cache (the old assumption raced under
    // parallel test execution — see CHANGELOG.md [0.11.3] "Known issue").
    let (dir, _, download_stderr, download_success) =
        run_isolated(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(download_success, "setup download failed: {download_stderr}");

    let (stdout, stderr, success) = run(hf_fm()
        .args(["julien-c/dummy-unknown", "--dry-run"])
        .env("HF_HOME", dir.path()));
    assert!(success, "--dry-run failed: {stderr}");
    assert!(
        stdout.contains("0 to download"),
        "cached repo should show 0 to download, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Download: 0 B"),
        "cached repo should show Download: 0 B, got:\n{stdout}"
    );
}

#[test]
fn dry_run_no_astronomical_chunk_threshold() {
    // Regression test: chunk threshold must not display a galactic number.
    // Run against a repo with mixed file sizes to exercise the optimizer.
    let (stdout, stderr, success) = run(hf_fm().args([
        "mistralai/Ministral-3-3B-Instruct-2512",
        "--preset",
        "safetensors",
        "--dry-run",
    ]));
    assert!(success, "--dry-run failed: {stderr}");

    // Find the chunk threshold line and verify the number is sane.
    for line in stdout.lines() {
        if line.contains("chunk threshold") {
            // Either "disabled" or a number ≤ 10000 MiB (10 GiB).
            let is_disabled = line.contains("disabled");
            let has_sane_number = line
                .split_whitespace()
                .filter_map(|w| w.parse::<u64>().ok())
                .all(|n| n <= 10_000);
            assert!(
                is_disabled || has_sane_number,
                "chunk threshold should be sane or disabled, got:\n{line}"
            );
        }
    }
}

#[test]
fn dry_run_with_filter_shows_filter_info() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["julien-c/dummy-unknown", "--dry-run", "--filter", "*.json"]));
    assert!(success, "--dry-run --filter failed: {stderr}");
    assert!(
        stdout.contains("Filter:"),
        "filtered dry-run should show Filter: line, got:\n{stdout}"
    );
    // Should only show JSON files.
    assert!(
        stdout.contains("config.json"),
        "filtered dry-run should contain config.json, got:\n{stdout}"
    );
    assert!(
        !stdout.contains("pytorch_model.bin"),
        "filtered dry-run should NOT contain pytorch_model.bin, got:\n{stdout}"
    );
}

// -----------------------------------------------------------------------
// du subcommand
// -----------------------------------------------------------------------

#[test]
fn cache_delete_help_shows_flags() {
    let (stdout, stderr, success) = run(hf_fm().args(["cache", "delete", "--help"]));
    assert!(success, "cache delete --help failed: {stderr}");
    assert!(
        stdout.contains("--yes"),
        "cache delete help should contain --yes, got:\n{stdout}"
    );
}

#[test]
fn cache_delete_nonexistent_repo() {
    // Self-sufficient: `run_cache_delete` early-returns success ("No
    // HuggingFace cache found") when the whole hub directory is absent
    // (src/bin/main.rs `run_cache_delete`), so this test must pre-create
    // an (empty) hub dir itself to actually reach the per-repo "not
    // cached" branch it asserts on — relying on some other test having
    // already created the shared global cache raced under parallel test
    // execution and, worse, could pass without exercising this path at
    // all (see CHANGELOG.md [0.11.3] "Known issue").
    let dir = temp_hf_home();
    std::fs::create_dir_all(dir.path().join("hub")).expect("failed to create hub dir");

    let (_, stderr, success) = run(hf_fm()
        .args([
            "cache",
            "delete",
            "nonexistent-org/nonexistent-model-xyz",
            "--yes",
        ])
        .env("HF_HOME", dir.path()));
    assert!(!success, "cache delete of missing repo should fail");
    assert!(
        stderr.contains("not cached"),
        "cache delete should report not cached, got:\n{stderr}"
    );
}

#[test]
fn cache_delete_no_cache_at_all_reports_and_succeeds() {
    // Locks in `run_cache_delete`'s early-return branch explicitly: a
    // fresh HF_HOME with no `hub` directory at all (never downloaded
    // anything) is a distinct case from "hub exists but this repo isn't
    // in it" (cache_delete_nonexistent_repo, above) and must still exit
    // successfully rather than error.
    let (_dir, stdout, stderr, success) = run_isolated(hf_fm().args([
        "cache",
        "delete",
        "nonexistent-org/nonexistent-model-xyz",
        "--yes",
    ]));
    assert!(
        success,
        "cache delete with no cache at all should succeed: {stderr}"
    );
    assert!(
        stdout.contains("No HuggingFace cache found"),
        "should report no cache found, got:\n{stdout}"
    );
}

#[test]
fn help_shows_cache_delete() {
    let (stdout, stderr, success) = run(hf_fm().args(["cache", "--help"]));
    assert!(success, "cache --help failed: {stderr}");
    assert!(
        stdout.contains("delete"),
        "cache help should mention delete subcommand, got:\n{stdout}"
    );
}

#[test]
fn help_shows_cache_subcommand() {
    let (stdout, _stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "help should succeed");
    assert!(
        stdout.contains("cache"),
        "help should mention cache subcommand, got:\n{stdout}"
    );
}

#[test]
fn cache_clean_partial_help_shows_flags() {
    let (stdout, stderr, success) = run(hf_fm().args(["cache", "clean-partial", "--help"]));
    assert!(success, "cache clean-partial --help failed: {stderr}");
    for flag in ["--yes", "--dry-run"] {
        assert!(
            stdout.contains(flag),
            "cache clean-partial help should contain {flag}, got:\n{stdout}"
        );
    }
}

#[test]
fn cache_clean_partial_dry_run_is_nondestructive() {
    // --dry-run, NOT --yes: this test runs against the developer's real
    // HuggingFace cache, and a --yes sweep silently destroys real resume
    // state for any download interrupted on this machine (it wiped two
    // deliberately-staged partials during the 2026-06-12 cache-tutorial
    // capture session). The dry run exercises the same scan and renders
    // either the no-partials notice or the removal preview. The preview reads
    // "Would remove N file(s)": until 2026-12-19 the test looked for "partial
    // download" there instead, so it failed on any machine holding a real
    // partial, which a download running beside `cargo test` is.
    let (stdout, stderr, success) = run(hf_fm().args(["cache", "clean-partial", "--dry-run"]));
    assert!(success, "cache clean-partial should succeed: {stderr}");
    assert!(
        stdout.contains("No partial downloads found")
            || stdout.contains("No other partial downloads found")
            || stdout.contains("No HuggingFace cache found")
            || stdout.contains("Would remove "),
        "cache clean-partial --dry-run should report the cache's partial state, got:\n{stdout}"
    );
}

#[test]
fn cache_clean_partial_removes_incomplete_files_but_not_one_still_downloading() {
    // `hf-hub` and `huggingface_hub` download into `blobs/<etag>.incomplete`
    // (or `<etag>.<attempt>.incomplete`) while holding an OS lock on
    // `.locks/<repo>/<etag>.lock`. Until v0.12.2 clean-partial saw only
    // hf-fm's own `.chunked.part`. Isolated HF_HOME, so `--yes` is safe here.
    let dir = temp_hf_home();
    let hub = dir.path().join("hub");
    let blobs = hub.join("models--test-org--partials").join("blobs");
    std::fs::create_dir_all(&blobs).expect("create blobs dir");
    std::fs::write(blobs.join("beef.incomplete"), vec![0u8; 100]).expect("write abandoned");
    std::fs::write(blobs.join("cafe.chunked.part"), vec![0u8; 200]).expect("write chunked");
    std::fs::write(blobs.join("cafe.chunked.part.state"), b"{}").expect("write sidecar");
    std::fs::write(blobs.join("dead.1a2b3c4d.incomplete"), vec![0u8; 300]).expect("write active");

    // A download still running holds the lock for `dead`.
    let locks = hub.join(".locks").join("models--test-org--partials");
    std::fs::create_dir_all(&locks).expect("create locks dir");
    let lock = std::fs::File::create(locks.join("dead.lock")).expect("create lock file");
    lock.lock().expect("take the download lock");

    let (stdout, stderr, success) =
        run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["cache", "clean-partial", "--yes"]));
    lock.unlock().expect("release the download lock");

    assert!(success, "cache clean-partial should succeed: {stderr}");
    assert!(
        !blobs.join("beef.incomplete").exists(),
        "abandoned .incomplete removed:\n{stdout}"
    );
    assert!(
        !blobs.join("cafe.chunked.part").exists(),
        "chunked part removed:\n{stdout}"
    );
    assert!(
        !blobs.join("cafe.chunked.part.state").exists(),
        "its sidecar removed:\n{stdout}"
    );
    assert!(
        blobs.join("dead.1a2b3c4d.incomplete").exists(),
        "the file a running download is writing must be kept:\n{stdout}"
    );
    assert!(
        stdout.contains("Skipping 1 file still being written by a running download")
            && stdout.contains("dead.1a2b3c4d.incomplete"),
        "the skipped file should be named, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Removed 2 files"),
        "two files should be removed (the sidecar is not counted), got:\n{stdout}"
    );
}

#[test]
fn du_marks_a_repo_whose_partial_is_an_incomplete_file() {
    let dir = temp_hf_home();
    let repo = dir.path().join("hub").join("models--test-org--py-partial");
    let snapshot = repo
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
    std::fs::write(snapshot.join("config.json"), b"{}").expect("write file");
    std::fs::create_dir_all(repo.join("blobs")).expect("create blobs dir");
    std::fs::write(repo.join("blobs").join("beef.incomplete"), vec![0u8; 64])
        .expect("write .incomplete");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("test-org/py-partial") && l.ends_with('\u{25cf}')),
        "the repo row should carry the partial marker, got:\n{stdout}"
    );
}

/// Creates a file symlink `link` → `target`, or returns `false` where the
/// platform refuses one (Windows without Developer Mode), so a test can skip.
/// CI runs these tests in full on Linux and on Windows, whose runners may
/// create symlinks.
fn try_symlink(target: &std::path::Path, link: &std::path::Path) -> bool {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link).is_ok()
    }
    #[cfg(windows)]
    {
        std::os::windows::fs::symlink_file(target, link).is_ok()
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (target, link);
        false
    }
}

/// A relative symlink target built from its components, so it carries the
/// platform's separator: Windows stores a target verbatim and cannot follow a
/// relative one written with `/`.
fn rel(parts: &[&str]) -> std::path::PathBuf {
    parts.iter().collect()
}

/// Lays out `huggingface_hub` 1.32's shared blob store under `hub`: one
/// 5000-byte payload at `blobs/9a/payload`, and a repo `test-org/<name>`
/// whose `blobs/e1` links to it and whose snapshot entry links to that.
/// Returns the repo directory, or `None` when symlinks are unavailable.
fn repo_linking_shared_payload(hub: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
    let payload = hub.join("blobs").join("9a").join("payload");
    if !payload.exists() {
        std::fs::create_dir_all(payload.parent()?).expect("create store dir");
        std::fs::write(&payload, vec![b'x'; 5000]).expect("write payload");
    }
    let repo = hub.join(format!("models--test-org--{name}"));
    let blobs = repo.join("blobs");
    let snapshot = repo
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(&blobs).expect("create blobs dir");
    std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
    (try_symlink(
        &rel(&["..", "..", "blobs", "9a", "payload"]),
        &blobs.join("e1"),
    ) && try_symlink(
        &rel(&["..", "..", "blobs", "e1"]),
        &snapshot.join("model.safetensors"),
    ))
    .then_some(repo)
}

#[test]
fn du_counts_the_shared_blob_store_once_across_repos() {
    // Two repos link the same payload in huggingface_hub's shared store.
    // Until v0.12.2 each repo's blob symlink was skipped, so both counted 0.
    let dir = temp_hf_home();
    let hub = dir.path().join("hub");
    if repo_linking_shared_payload(&hub, "a").is_none()
        || repo_linking_shared_payload(&hub, "b").is_none()
    {
        eprintln!("skipped: this platform refuses symlinks");
        return;
    }

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    for repo in ["test-org/a", "test-org/b"] {
        assert!(
            stdout
                .lines()
                .any(|l| l.contains(repo) && l.contains("4.9 KiB")),
            "{repo} should count the payload it links, got:\n{stdout}"
        );
    }
    assert!(
        stdout.contains("4.9 KiB  total (2 repos"),
        "the total should count the shared payload once, got:\n{stdout}"
    );
    assert!(
        stdout.contains("shared blob store"),
        "a note should explain, got:\n{stdout}"
    );

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--json"]));
    assert!(success, "du --json should succeed: {stderr}");
    let json = parse_json(&stdout);
    let field = |v: &Value, k: &str| v.get(k).and_then(Value::as_u64);
    assert_eq!(field(&json, "total_bytes"), Some(5000), "{json}");
    assert_eq!(field(&json, "shared_store_bytes"), Some(5000), "{json}");
    let repos = json
        .get("repos")
        .and_then(Value::as_array)
        .expect("repos array");
    assert_eq!(repos.len(), 2, "{json}");
    for repo in repos {
        assert_eq!(field(repo, "size"), Some(5000), "{repo}");
        assert_eq!(field(repo, "shared_bytes"), Some(5000), "{repo}");
    }

    // The snapshot entry resolves through the repo's blob symlink to the
    // payload, so the file is listed at its real size, not as a dangling 0.
    let (stdout, stderr, success) =
        run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["du", "test-org/a", "--json"]));
    assert!(success, "du <repo> --json should succeed: {stderr}");
    let json = parse_json(&stdout);
    assert_eq!(field(&json, "listed_bytes"), Some(5000), "{json}");
    assert_eq!(field(&json, "total_bytes"), Some(5000), "{json}");
    assert_eq!(field(&json, "shared_bytes"), Some(5000), "{json}");
}

#[test]
fn cache_delete_frees_only_what_the_repo_owns_beside_the_shared_store() {
    let dir = temp_hf_home();
    let hub = dir.path().join("hub");
    let Some(repo) = repo_linking_shared_payload(&hub, "a") else {
        eprintln!("skipped: this platform refuses symlinks");
        return;
    };
    // 1000 bytes the repo holds itself.
    std::fs::write(repo.join("blobs").join("own"), vec![0u8; 1000]).expect("write own blob");

    let (stdout, stderr, success) =
        run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["cache", "delete", "test-org/a", "--yes"]));
    assert!(success, "cache delete should succeed: {stderr}");
    assert!(
        stdout.contains("(5.9 KiB, 1 file)"),
        "the preview shows the repo's whole footprint, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Freed 1000 B."),
        "only the repo's own bytes are freed, got:\n{stdout}"
    );
    assert!(!repo.exists(), "the repo directory is gone");
    assert!(
        hub.join("blobs").join("9a").join("payload").exists(),
        "the shared payload stays for `hf cache prune`"
    );
}

#[test]
fn cache_gc_help_shows_flags() {
    let (stdout, stderr, success) = run(hf_fm().args(["cache", "gc", "--help"]));
    assert!(success, "cache gc --help failed: {stderr}");
    for flag in [
        "--older-than",
        "--max-size",
        "--except",
        "--dry-run",
        "--yes",
        "--list-kept",
    ] {
        assert!(
            stdout.contains(flag),
            "cache gc help should contain {flag}, got:\n{stdout}"
        );
    }
}

#[test]
fn help_shows_cache_gc() {
    let (stdout, stderr, success) = run(hf_fm().args(["cache", "--help"]));
    assert!(success, "cache --help failed: {stderr}");
    assert!(
        stdout.contains("gc"),
        "cache help should mention gc subcommand, got:\n{stdout}"
    );
}

#[test]
fn cache_gc_requires_strategy() {
    let (_, stderr, success) = run(hf_fm().args(["cache", "gc"]));
    assert!(!success, "bare `cache gc` should be rejected by clap");
    // clap's ArgGroup error mentions both required-arg names.
    assert!(
        stderr.contains("--older-than") && stderr.contains("--max-size"),
        "cache gc with no flags should mention --older-than and --max-size, got:\n{stderr}"
    );
}

#[test]
fn cache_gc_rejects_decimal_size() {
    let (_, stderr, success) = run(hf_fm().args(["cache", "gc", "--max-size", "5GB", "--dry-run"]));
    assert!(!success, "--max-size 5GB should be rejected");
    assert!(
        stderr.contains("decimal size unit") && stderr.contains("binary units"),
        "cache gc should reject decimal units with helpful error, got:\n{stderr}"
    );
}

#[test]
fn cache_gc_dry_run_no_matches() {
    // 99999 days ≈ 273 years — older than any plausible cache entry.
    let (stdout, stderr, success) =
        run(hf_fm().args(["cache", "gc", "--older-than", "99999", "--dry-run"]));
    assert!(success, "cache gc --dry-run should succeed: {stderr}");
    assert!(
        stdout.contains("No repos matched eviction criteria")
            || stdout.contains("No models in cache")
            || stdout.contains("No HuggingFace cache found"),
        "cache gc --older-than 99999 should report no matches, got:\n{stdout}"
    );
}

#[test]
fn cache_verify_help_shows_flags() {
    let (stdout, stderr, success) = run(hf_fm().args(["cache", "verify", "--help"]));
    assert!(success, "cache verify --help failed: {stderr}");
    for flag in ["--revision", "--token"] {
        assert!(
            stdout.contains(flag),
            "cache verify help should contain {flag}, got:\n{stdout}"
        );
    }
}

#[test]
fn help_shows_cache_verify() {
    let (stdout, stderr, success) = run(hf_fm().args(["cache", "--help"]));
    assert!(success, "cache --help failed: {stderr}");
    assert!(
        stdout.contains("verify"),
        "cache help should mention verify subcommand, got:\n{stdout}"
    );
}

#[test]
fn cache_verify_nonexistent_repo() {
    let (_, stderr, success) =
        run(hf_fm().args(["cache", "verify", "nonexistent-org/nonexistent-model-xyz"]));
    assert!(!success, "cache verify of missing repo should fail");
    assert!(
        stderr.contains("not cached"),
        "cache verify should report not cached, got:\n{stderr}"
    );
}

#[test]
fn cache_verify_against_dummy_unknown() {
    // Pre-cache the test repo so verify has files to look at.
    let (_, _, dl_success) = run(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(dl_success, "download should succeed to populate cache");

    let (stdout, stderr, success) =
        run(hf_fm().args(["cache", "verify", "julien-c/dummy-unknown"]));
    assert!(success, "cache verify should succeed: {stderr}\n{stdout}");
    // The dummy repo's small JSON files have no LFS metadata, so every file
    // is reported as `no LFS hash`. Either marker satisfies the test.
    assert!(
        stdout.contains("SHA256 OK") || stdout.contains("no LFS hash"),
        "cache verify should show OK or no-LFS-hash markers, got:\n{stdout}"
    );
    // Footer must always be present.
    assert!(
        stdout.contains("SHA256 OK") && stdout.contains("skipped"),
        "cache verify footer should mention OK and skipped counts, got:\n{stdout}"
    );
}

#[test]
fn help_shows_du_subcommand() {
    let (stdout, _stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "help should succeed");
    assert!(
        stdout.contains("du"),
        "help should mention du subcommand, got:\n{stdout}"
    );
}

#[test]
fn du_summary_lists_cached_repos() {
    // Pre-cache the test repo (list-files triggers a cache entry via API, but
    // a download ensures files exist in snapshots). Use dry-run to avoid
    // large downloads — the cache_summary() function only reads snapshot dirs,
    // so the repo must have been downloaded at least once.
    // Rely on previous test runs having cached julien-c/dummy-unknown.
    let (stdout, stderr, success) = run(hf_fm().args(["du"]));
    // du should succeed even if no models are cached (prints "No models found").
    assert!(success, "du should succeed: {stderr}");
    // If models are cached, output contains numbered header and total.
    assert!(
        stdout.contains("total") || stdout.contains("No models found"),
        "du should show total or empty message, got:\n{stdout}"
    );
    // Numbered output: header row should contain column labels.
    if stdout.contains("total") {
        assert!(
            stdout.contains('#') && stdout.contains("SIZE") && stdout.contains("REPO"),
            "du should show numbered column headers, got:\n{stdout}"
        );
    }
}

#[test]
fn du_repo_shows_files() {
    // First ensure the test repo is cached by downloading it.
    let (_, _, dl_success) = run(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(dl_success, "download should succeed to populate cache");

    let (stdout, stderr, success) = run(hf_fm().args(["du", "julien-c/dummy-unknown"]));
    assert!(success, "du repo should succeed: {stderr}");
    assert!(
        stdout.contains("julien-c/dummy-unknown:"),
        "du repo should show repo name header, got:\n{stdout}"
    );
    assert!(
        stdout.contains('#') && stdout.contains("SIZE") && stdout.contains("FILE"),
        "du repo should show numbered column headers, got:\n{stdout}"
    );
    assert!(
        stdout.contains("config.json"),
        "du repo should list config.json, got:\n{stdout}"
    );
    assert!(
        stdout.contains("total"),
        "du repo should show total line, got:\n{stdout}"
    );
}

#[test]
fn du_numeric_index_drills_down() {
    // Ensure the test repo is cached.
    let (_, _, dl_success) = run(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(dl_success, "download should succeed to populate cache");

    // du 1 should drill into the first (largest) repo — same as du <repo_id>.
    let (stdout, stderr, success) = run(hf_fm().args(["du", "1"]));
    assert!(success, "du 1 should succeed: {stderr}");
    assert!(
        stdout.contains("total"),
        "du 1 should show per-file total, got:\n{stdout}"
    );
    assert!(
        stdout.contains("FILE"),
        "du 1 should show file column header, got:\n{stdout}"
    );
}

#[test]
fn du_invalid_index_fails() {
    let (_, stderr, success) = run(hf_fm().args(["du", "99999"]));
    assert!(!success, "du 99999 should fail");
    assert!(
        stderr.contains("out of range"),
        "du 99999 should report out of range, got:\n{stderr}"
    );
}

#[test]
fn du_nonexistent_repo_shows_empty() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["du", "nonexistent-org/nonexistent-model-xyz"]));
    assert!(success, "du for missing repo should succeed: {stderr}");
    assert!(
        stdout.contains("No cached files found"),
        "du for missing repo should say no files found, got:\n{stdout}"
    );
}

#[test]
fn du_tree_succeeds() {
    // Ensure julien-c/dummy-unknown is cached so the tree has at least one branch.
    let (_, _, dl_success) = run(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(dl_success, "download for du-tree fixture should succeed");

    let (stdout, stderr, success) = run(hf_fm().args(["du", "--tree"]));
    assert!(success, "du --tree should succeed: {stderr}");
    assert!(
        stdout.starts_with("Cache: "),
        "du --tree should announce the cache path, got:\n{stdout}"
    );
    assert!(
        stdout.contains("\u{251c}\u{2500}\u{2500} ")
            || stdout.contains("\u{2514}\u{2500}\u{2500} "),
        "du --tree should render box-drawing connectors, got:\n{stdout}"
    );
    assert!(
        stdout.contains("total ("),
        "du --tree should print a totals line, got:\n{stdout}"
    );
}

#[test]
fn du_tree_with_age_succeeds() {
    let (_, _, dl_success) = run(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(dl_success, "download for du-tree fixture should succeed");

    let (stdout, stderr, success) = run(hf_fm().args(["du", "--tree", "--age"]));
    assert!(success, "du --tree --age should succeed: {stderr}");
    // `julien-c/dummy-unknown` was just downloaded, so an age string must
    // appear somewhere on the repo branch line.
    assert!(
        stdout.contains("hour") || stdout.contains("day") || stdout.contains("month"),
        "du --tree --age should include a relative age, got:\n{stdout}"
    );
}

#[test]
fn du_tree_conflicts_with_repo_arg() {
    let (_, stderr, success) = run(hf_fm().args(["du", "--tree", "julien-c/dummy-unknown"]));
    assert!(!success, "du --tree <REPO> should be rejected by clap");
    assert!(
        stderr.contains("cannot be used with") || stderr.contains("conflict"),
        "du --tree <REPO> should report a clap conflict, got:\n{stderr}"
    );
}

#[test]
fn du_help_shows_json_flag() {
    let (stdout, stderr, success) = run(hf_fm().args(["du", "--help"]));
    assert!(success, "du --help failed: {stderr}");
    assert!(
        stdout.contains("--json"),
        "du help should show --json flag, got:\n{stdout}"
    );
}

#[test]
fn status_help_shows_json_flag() {
    let (stdout, stderr, success) = run(hf_fm().args(["status", "--help"]));
    assert!(success, "status --help failed: {stderr}");
    assert!(
        stdout.contains("--json"),
        "status help should show --json flag, got:\n{stdout}"
    );
}

#[test]
fn du_json_all() {
    let (_, _, dl) = run(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(dl, "download fixture should succeed");
    let (stdout, stderr, success) = run(hf_fm().args(["du", "--json"]));
    assert!(success, "du --json should succeed: {stderr}");

    let v = parse_json(&stdout);
    let repos = v
        .get("repos")
        .and_then(Value::as_array)
        .expect("repos array");
    assert!(
        !repos.is_empty(),
        "repos should not be empty (fixture cached)"
    );
    assert_eq!(
        v.get("repo_count").and_then(Value::as_u64),
        Some(u64::try_from(repos.len()).expect("repo count fits u64")),
        "repo_count must equal repos.len()"
    );
    // total_bytes == Σ repos[].size; total_files == Σ repos[].file_count.
    let sum_size: u64 = repos
        .iter()
        .map(|r| r.get("size").and_then(Value::as_u64).expect("size u64"))
        .sum();
    let sum_files: u64 = repos
        .iter()
        .map(|r| {
            r.get("file_count")
                .and_then(Value::as_u64)
                .expect("file_count u64")
        })
        .sum();
    assert_eq!(
        v.get("total_bytes").and_then(Value::as_u64),
        Some(sum_size),
        "total_bytes must equal the sum of repo sizes"
    );
    assert_eq!(
        v.get("total_files").and_then(Value::as_u64),
        Some(sum_files),
        "total_files must equal the sum of repo file counts"
    );
    for r in repos {
        assert!(
            r.get("repo_id").and_then(Value::as_str).is_some(),
            "repo needs repo_id, got:\n{stdout}"
        );
        assert!(
            r.get("has_partial").and_then(Value::as_bool).is_some(),
            "repo needs has_partial, got:\n{stdout}"
        );
        assert!(
            r.get("files").is_none(),
            "flat du --json must omit per-repo files, got:\n{stdout}"
        );
    }
}

#[test]
fn du_json_repo() {
    let (_, _, dl) = run(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(dl, "download fixture should succeed");
    let (stdout, stderr, success) = run(hf_fm().args(["du", "julien-c/dummy-unknown", "--json"]));
    assert!(success, "du <repo> --json should succeed: {stderr}");

    let v = parse_json(&stdout);
    assert_eq!(
        v.get("repo_id").and_then(Value::as_str),
        Some("julien-c/dummy-unknown")
    );
    let files = v
        .get("files")
        .and_then(Value::as_array)
        .expect("files array");
    assert!(!files.is_empty(), "files should not be empty");
    // Rock-solid invariant: listed_bytes == Σ files[].size (same source).
    // Before v0.12.2 this was total_bytes; total_bytes is now bytes on disk
    // (#16), which the isolated `du_repo_*` tests below pin exactly. Here, on
    // the shared global cache, its relation to listed_bytes depends on the
    // layout (copies make it larger, revisions sharing a symlinked blob make
    // it smaller), so only that it is positive is asserted.
    let sum: u64 = files
        .iter()
        .map(|f| f.get("size").and_then(Value::as_u64).expect("size u64"))
        .sum();
    assert_eq!(
        v.get("listed_bytes").and_then(Value::as_u64),
        Some(sum),
        "listed_bytes must equal the sum of file sizes"
    );
    let total = v
        .get("total_bytes")
        .and_then(Value::as_u64)
        .expect("total_bytes u64");
    assert!(
        total > 0,
        "total_bytes (on disk) should be positive for a downloaded repo"
    );
    assert_eq!(
        v.get("file_count").and_then(Value::as_u64),
        Some(u64::try_from(files.len()).expect("file count fits u64")),
        "file_count must equal files.len()"
    );
}

#[test]
fn du_tree_json() {
    let (_, _, dl) = run(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(dl, "download fixture should succeed");
    let (stdout, stderr, success) = run(hf_fm().args(["du", "--tree", "--json"]));
    assert!(success, "du --tree --json should succeed: {stderr}");

    let v = parse_json(&stdout);
    let repos = v
        .get("repos")
        .and_then(Value::as_array)
        .expect("repos array");
    assert!(!repos.is_empty(), "repos should not be empty");
    let sum_size: u64 = repos
        .iter()
        .map(|r| r.get("size").and_then(Value::as_u64).expect("size u64"))
        .sum();
    assert_eq!(
        v.get("total_bytes").and_then(Value::as_u64),
        Some(sum_size),
        "total_bytes must equal the sum of repo sizes"
    );
    // The tree view nests per-repo files; the flat view does not.
    for r in repos {
        assert!(
            r.get("files").and_then(Value::as_array).is_some(),
            "tree du --json must nest a files array per repo, got:\n{stdout}"
        );
    }
}

#[test]
fn status_json_all() {
    let (_, _, dl) = run(hf_fm().args(["julien-c/dummy-unknown"]));
    assert!(dl, "download fixture should succeed");
    let (stdout, stderr, success) = run(hf_fm().args(["status", "--json"]));
    assert!(success, "status --json should succeed: {stderr}");

    let v = parse_json(&stdout);
    let repos = v
        .get("repos")
        .and_then(Value::as_array)
        .expect("repos array");
    assert!(!repos.is_empty(), "repos should not be empty");
    assert_eq!(
        v.get("model_count").and_then(Value::as_u64),
        Some(u64::try_from(repos.len()).expect("model count fits u64")),
        "model_count must equal repos.len()"
    );
    for r in repos {
        assert!(r.get("repo_id").and_then(Value::as_str).is_some());
        assert!(r.get("file_count").and_then(Value::as_u64).is_some());
        assert!(r.get("size").and_then(Value::as_u64).is_some());
        assert!(r.get("has_partial").and_then(Value::as_bool).is_some());
    }
}

#[test]
fn status_json_repo() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["status", "julien-c/dummy-unknown", "--json"]));
    assert!(success, "status <repo> --json should succeed: {stderr}");

    let v = parse_json(&stdout);
    assert_eq!(
        v.get("repo_id").and_then(Value::as_str),
        Some("julien-c/dummy-unknown")
    );
    let files = v
        .get("files")
        .and_then(Value::as_array)
        .expect("files array");

    // Tally per-file states and cross-check against the summary block.
    let (mut complete, mut partial, mut missing, mut excluded) = (0u64, 0u64, 0u64, 0u64);
    for f in files {
        let state = f
            .get("state")
            .and_then(Value::as_str)
            .expect("state string");
        match state {
            "complete" => complete += 1,
            "partial" => partial += 1,
            "missing" => missing += 1,
            "excluded" => excluded += 1,
            other => panic!("unexpected file state {other:?}, got:\n{stdout}"),
        }
    }
    let summary = v
        .get("summary")
        .and_then(Value::as_object)
        .expect("summary object");
    let field = |k: &str| {
        summary
            .get(k)
            .and_then(Value::as_u64)
            .unwrap_or_else(|| panic!("summary.{k} must be a u64, got:\n{stdout}"))
    };
    assert_eq!(
        field("total"),
        u64::try_from(files.len()).expect("file count fits u64"),
        "summary.total must equal files.len()"
    );
    assert_eq!(
        field("complete") + field("partial") + field("missing") + field("excluded"),
        field("total"),
        "category counts must sum to total"
    );
    assert_eq!(
        (
            field("complete"),
            field("partial"),
            field("missing"),
            field("excluded")
        ),
        (complete, partial, missing, excluded),
        "summary counts must match the per-file states"
    );
}

// -----------------------------------------------------------------------
// inspect subcommand (cache-only tests — no network)
// -----------------------------------------------------------------------

#[test]
fn help_shows_inspect_subcommand() {
    let (stdout, _stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "help should succeed");
    assert!(
        stdout.contains("inspect"),
        "help should mention inspect subcommand, got:\n{stdout}"
    );
}

/// Finds a cached repo with `.safetensors` files by scanning the HF cache.
///
/// Returns `(repo_id, safetensors_filename)` or `None` if no suitable repo
/// is cached.
fn find_cached_safetensors_repo() -> Option<(String, String)> {
    let cache_dir = dirs::home_dir()?.join(".cache/huggingface/hub");
    if !cache_dir.exists() {
        return None;
    }
    for entry in std::fs::read_dir(&cache_dir).ok()? {
        let entry = entry.ok()?;
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let Some(repo_part) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let repo_id = match repo_part.find("--") {
            Some(pos) => {
                let (org, name_with_sep) = repo_part.split_at(pos);
                let name = name_with_sep.get(2..).unwrap_or_default();
                format!("{org}/{name}")
            }
            None => continue,
        };
        // Walk snapshots to find a .safetensors file.
        let snapshots_dir = entry.path().join("snapshots");
        let Ok(snapshots) = std::fs::read_dir(&snapshots_dir) else {
            continue;
        };
        for snap in snapshots.flatten() {
            if !snap.path().is_dir() {
                continue;
            }
            let Ok(files) = std::fs::read_dir(snap.path()) else {
                continue;
            };
            for file in files.flatten() {
                let fname = file.file_name().to_string_lossy().to_string();
                if fname.ends_with(".safetensors") {
                    return Some((repo_id, fname));
                }
            }
        }
    }
    None
}

/// Returns `(repo_id, filename)` of the first cached `.gguf` file found
/// across all locally-cached repos, or `None` if the local cache has none.
///
/// Used by GGUF-flavoured `inspect --cached` integration tests; these tests
/// SKIP on CI / fresh machines where no `.gguf` has been downloaded. Mirrors
/// the shape of `find_cached_safetensors_repo` exactly so future GGUF tests
/// can drop in the same skip-pattern.
fn find_cached_gguf_repo() -> Option<(String, String)> {
    let cache_dir = dirs::home_dir()?.join(".cache/huggingface/hub");
    if !cache_dir.exists() {
        return None;
    }
    for entry in std::fs::read_dir(&cache_dir).ok()? {
        let entry = entry.ok()?;
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let Some(repo_part) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let repo_id = match repo_part.find("--") {
            Some(pos) => {
                let (org, name_with_sep) = repo_part.split_at(pos);
                let name = name_with_sep.get(2..).unwrap_or_default();
                format!("{org}/{name}")
            }
            None => continue,
        };
        let snapshots_dir = entry.path().join("snapshots");
        let Ok(snapshots) = std::fs::read_dir(&snapshots_dir) else {
            continue;
        };
        for snap in snapshots.flatten() {
            if !snap.path().is_dir() {
                continue;
            }
            let Ok(files) = std::fs::read_dir(snap.path()) else {
                continue;
            };
            for file in files.flatten() {
                let path = file.path();
                if path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                {
                    let fname = file.file_name().to_string_lossy().to_string();
                    return Some((repo_id, fname));
                }
            }
        }
    }
    None
}

/// Returns `(repo_id, filename)` of the first cached `.pth` file found
/// across all locally-cached repos, or `None` if the local cache has none.
///
/// Used by PTH-flavoured `inspect --cached` integration tests; these tests
/// SKIP on CI / fresh machines where no `.pth` has been downloaded.
fn find_cached_pth_repo() -> Option<(String, String)> {
    let cache_dir = dirs::home_dir()?.join(".cache/huggingface/hub");
    if !cache_dir.exists() {
        return None;
    }
    for entry in std::fs::read_dir(&cache_dir).ok()? {
        let entry = entry.ok()?;
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let Some(repo_part) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let repo_id = match repo_part.find("--") {
            Some(pos) => {
                let (org, name_with_sep) = repo_part.split_at(pos);
                let name = name_with_sep.get(2..).unwrap_or_default();
                format!("{org}/{name}")
            }
            None => continue,
        };
        let snapshots_dir = entry.path().join("snapshots");
        let Ok(snapshots) = std::fs::read_dir(&snapshots_dir) else {
            continue;
        };
        for snap in snapshots.flatten() {
            if !snap.path().is_dir() {
                continue;
            }
            let Ok(files) = std::fs::read_dir(snap.path()) else {
                continue;
            };
            for file in files.flatten() {
                let path = file.path();
                if path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("pth"))
                {
                    let fname = file.file_name().to_string_lossy().to_string();
                    return Some((repo_id, fname));
                }
            }
        }
    }
    None
}

/// Returns `(repo_id, filename)` of the first cached `.npz` file found
/// across all locally-cached repos, or `None` if the local cache has none.
///
/// Used by NPZ-flavoured `inspect --cached` integration tests; these tests
/// SKIP on CI / fresh machines where no `.npz` has been downloaded. Mirrors
/// the shape of `find_cached_gguf_repo` exactly.
fn find_cached_npz_repo() -> Option<(String, String)> {
    let cache_dir = dirs::home_dir()?.join(".cache/huggingface/hub");
    if !cache_dir.exists() {
        return None;
    }
    for entry in std::fs::read_dir(&cache_dir).ok()? {
        let entry = entry.ok()?;
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let Some(repo_part) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let repo_id = match repo_part.find("--") {
            Some(pos) => {
                let (org, name_with_sep) = repo_part.split_at(pos);
                let name = name_with_sep.get(2..).unwrap_or_default();
                format!("{org}/{name}")
            }
            None => continue,
        };
        let snapshots_dir = entry.path().join("snapshots");
        let Ok(snapshots) = std::fs::read_dir(&snapshots_dir) else {
            continue;
        };
        for snap in snapshots.flatten() {
            if !snap.path().is_dir() {
                continue;
            }
            let Ok(files) = std::fs::read_dir(snap.path()) else {
                continue;
            };
            for file in files.flatten() {
                let path = file.path();
                if path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("npz"))
                {
                    let fname = file.file_name().to_string_lossy().to_string();
                    return Some((repo_id, fname));
                }
            }
        }
    }
    None
}

/// Finds all cached repos that have at least one `.safetensors` file.
fn find_all_cached_safetensors_repos() -> Vec<String> {
    let mut repos = Vec::new();
    let Some(cache_dir) = dirs::home_dir().map(|h| h.join(".cache/huggingface/hub")) else {
        return repos;
    };
    if !cache_dir.exists() {
        return repos;
    }
    let Ok(entries) = std::fs::read_dir(&cache_dir) else {
        return repos;
    };
    for entry in entries.flatten() {
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let Some(repo_part) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let repo_id = match repo_part.find("--") {
            Some(pos) => {
                let (org, name_with_sep) = repo_part.split_at(pos);
                let name = name_with_sep.get(2..).unwrap_or_default();
                format!("{org}/{name}")
            }
            None => continue,
        };
        let snapshots_dir = entry.path().join("snapshots");
        let Ok(snapshots) = std::fs::read_dir(&snapshots_dir) else {
            continue;
        };
        'snap: for snap in snapshots.flatten() {
            if !snap.path().is_dir() {
                continue;
            }
            let Ok(files) = std::fs::read_dir(snap.path()) else {
                continue;
            };
            for file in files.flatten() {
                let fname = file.file_name().to_string_lossy().to_string();
                if fname.ends_with(".safetensors") {
                    repos.push(repo_id.clone());
                    break 'snap;
                }
            }
        }
    }
    repos
}

/// Finds a cached .safetensors file that has `__metadata__` in its header.
///
/// Reads the raw header JSON and checks for the `__metadata__` key.
fn find_cached_safetensors_with_metadata() -> Option<(String, String)> {
    use std::io::Read;

    let cache_dir = dirs::home_dir()?.join(".cache/huggingface/hub");
    if !cache_dir.exists() {
        return None;
    }
    for entry in std::fs::read_dir(&cache_dir).ok()? {
        let entry = entry.ok()?;
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let Some(repo_part) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let repo_id = match repo_part.find("--") {
            Some(pos) => {
                let (org, name_with_sep) = repo_part.split_at(pos);
                let name = name_with_sep.get(2..).unwrap_or_default();
                format!("{org}/{name}")
            }
            None => continue,
        };
        let snapshots_dir = entry.path().join("snapshots");
        let Ok(snapshots) = std::fs::read_dir(&snapshots_dir) else {
            continue;
        };
        for snap in snapshots.flatten() {
            if !snap.path().is_dir() {
                continue;
            }
            let Ok(files) = std::fs::read_dir(snap.path()) else {
                continue;
            };
            for file in files.flatten() {
                let fname = file.file_name().to_string_lossy().to_string();
                if !fname.ends_with(".safetensors") {
                    continue;
                }
                // Read header and check for __metadata__.
                let Ok(mut f) = std::fs::File::open(file.path()) else {
                    continue;
                };
                let mut len_buf = [0u8; 8];
                if f.read_exact(&mut len_buf).is_err() {
                    continue;
                }
                let Ok(header_size) = usize::try_from(u64::from_le_bytes(len_buf)) else {
                    continue;
                };
                if header_size > 10_000_000 {
                    continue; // Skip unreasonably large headers
                }
                let mut json_buf = vec![0u8; header_size];
                if f.read_exact(&mut json_buf).is_err() {
                    continue;
                }
                if let Ok(text) = std::str::from_utf8(&json_buf)
                    && text.contains("__metadata__")
                {
                    return Some((repo_id, fname));
                }
            }
        }
    }
    None
}

/// Finds a cached `.safetensors` file whose header contains BnB-quantized
/// tensor names — the positive signals anamnesis keys on for
/// `QuantScheme::Bnb4` / `BnbInt8` detection (`.weight.quant_map`,
/// `.weight.absmax`, `.SCB`).
///
/// Stronger than `find_cached_safetensors_with_metadata`: that helper only
/// requires the universal `__metadata__` block, which is present on
/// every transformers safetensors export regardless of quantization. The
/// `BnB` markers below only appear on actually-bitsandbytes-quantized files,
/// so a test built on this helper can ASSERT the Format/Size lines
/// instead of conditionally checking them — closing the regression gap
/// where the v0.10.3 Phase C feature shipped silently no-op for `BnB`
/// because hf-fm's `anamnesis` dep was missing `features = ["bnb"]`.
fn find_cached_bnb_safetensors_repo() -> Option<(String, String)> {
    use std::io::Read;

    let cache_dir = dirs::home_dir()?.join(".cache/huggingface/hub");
    if !cache_dir.exists() {
        return None;
    }
    for entry in std::fs::read_dir(&cache_dir).ok()? {
        let entry = entry.ok()?;
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let Some(repo_part) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let repo_id = match repo_part.find("--") {
            Some(pos) => {
                let (org, name_with_sep) = repo_part.split_at(pos);
                let name = name_with_sep.get(2..).unwrap_or_default();
                format!("{org}/{name}")
            }
            None => continue,
        };
        let snapshots_dir = entry.path().join("snapshots");
        let Ok(snapshots) = std::fs::read_dir(&snapshots_dir) else {
            continue;
        };
        for snap in snapshots.flatten() {
            if !snap.path().is_dir() {
                continue;
            }
            let Ok(files) = std::fs::read_dir(snap.path()) else {
                continue;
            };
            for file in files.flatten() {
                let fname = file.file_name().to_string_lossy().to_string();
                if !fname.ends_with(".safetensors") {
                    continue;
                }
                let Ok(mut f) = std::fs::File::open(file.path()) else {
                    continue;
                };
                let mut len_buf = [0u8; 8];
                if f.read_exact(&mut len_buf).is_err() {
                    continue;
                }
                let Ok(header_size) = usize::try_from(u64::from_le_bytes(len_buf)) else {
                    continue;
                };
                if header_size > 10_000_000 {
                    continue;
                }
                let mut json_buf = vec![0u8; header_size];
                if f.read_exact(&mut json_buf).is_err() {
                    continue;
                }
                if let Ok(text) = std::str::from_utf8(&json_buf) {
                    // Match against tensor-name markers anamnesis classifies
                    // as BnB (NF4/FP4: `.weight.quant_map`; INT8: `.SCB`).
                    // `.weight.absmax` would also work but `.weight.quant_map`
                    // is the definitive NF4/FP4 marker per
                    // anamnesis::parse::safetensors::detect_scheme.
                    if text.contains(".weight.quant_map") || text.contains(".SCB\"") {
                        return Some((repo_id, fname));
                    }
                }
            }
        }
    }
    None
}

/// Finds a cached repo that has a `model.safetensors.index.json` (sharded model).
fn find_cached_sharded_repo() -> Option<String> {
    let cache_dir = dirs::home_dir()?.join(".cache/huggingface/hub");
    if !cache_dir.exists() {
        return None;
    }
    for entry in std::fs::read_dir(&cache_dir).ok()? {
        let entry = entry.ok()?;
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let Some(repo_part) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let repo_id = match repo_part.find("--") {
            Some(pos) => {
                let (org, name_with_sep) = repo_part.split_at(pos);
                let name = name_with_sep.get(2..).unwrap_or_default();
                format!("{org}/{name}")
            }
            None => continue,
        };
        let snapshots_dir = entry.path().join("snapshots");
        let Ok(snapshots) = std::fs::read_dir(&snapshots_dir) else {
            continue;
        };
        for snap in snapshots.flatten() {
            if !snap.path().is_dir() {
                continue;
            }
            if snap.path().join("model.safetensors.index.json").exists() {
                return Some(repo_id);
            }
        }
    }
    None
}

#[test]
fn inspect_cached_single_file() {
    let Some((repo_id, filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args(["inspect", &repo_id, &filename, "--cached"]));
    assert!(
        success,
        "inspect --cached should succeed for {repo_id}/{filename}: {stderr}"
    );
    assert!(
        stdout.contains("Source:   cached"),
        "should report cached source, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Tensor") && stdout.contains("Dtype") && stdout.contains("Shape"),
        "should show tensor table headers, got:\n{stdout}"
    );
    assert!(
        stdout.contains("tensors"),
        "should show tensor count summary, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_json_output() {
    let Some((repo_id, filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, &filename, "--cached", "--json"]));
    assert!(success, "inspect --cached --json should succeed: {stderr}");
    // REAL validation: parse + assert the SafetensorsHeaderInfo schema.
    let v = parse_json(&stdout);
    let tensors = v
        .get("tensors")
        .and_then(Value::as_array)
        .expect("tensors must be a JSON array");
    assert!(!tensors.is_empty(), "tensors array should not be empty");
    for t in tensors {
        assert!(
            t.get("name").and_then(Value::as_str).is_some(),
            "each tensor needs a string name, got:\n{stdout}"
        );
        assert!(
            t.get("dtype").and_then(Value::as_str).is_some(),
            "each tensor needs a string dtype, got:\n{stdout}"
        );
        assert!(
            t.get("shape").and_then(Value::as_array).is_some(),
            "each tensor needs a shape array, got:\n{stdout}"
        );
    }
    assert!(
        v.get("header_size").and_then(Value::as_u64).is_some(),
        "header_size must be a u64, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_tree_json_output() {
    let Some((repo_id, filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args([
        "inspect", &repo_id, &filename, "--cached", "--tree", "--json",
    ]));
    assert!(success, "inspect --tree --json should succeed: {stderr}");
    // REAL validation: TreeJsonOutput schema.
    let v = parse_json(&stdout);
    assert!(
        v.get("repo_id").and_then(Value::as_str).is_some(),
        "tree json needs a repo_id string, got:\n{stdout}"
    );
    assert!(
        v.get("tree").and_then(Value::as_array).is_some(),
        "tree json needs a tree array, got:\n{stdout}"
    );
    assert!(
        v.get("total_tensors").and_then(Value::as_u64).is_some(),
        "tree json needs total_tensors, got:\n{stdout}"
    );
}

#[test]
fn inspect_check_gpu_context_renders_kv_line() {
    // The KV-cache line prints before the GPU probe, so this assertion is
    // GPU-agnostic: it holds whether the device is present, absent, or the
    // config is unavailable (the line then reads "unavailable"/"skipped").
    let Some((repo_id, filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args([
        "inspect",
        &repo_id,
        &filename,
        "--cached",
        "--check-gpu",
        "--context",
        "8192",
    ]));
    // `--check-gpu` is informational and never gates — always exit 0.
    assert!(
        success,
        "inspect --check-gpu --context should succeed: {stderr}"
    );
    assert!(
        stdout.contains("KV cache"),
        "should render a KV cache line, got:\n{stdout}"
    );
}

#[test]
fn inspect_context_requires_check_gpu() {
    // `--context` without `--check-gpu` is rejected at parse time (clap
    // `requires`), before any network/cache access — so a placeholder repo is
    // fine and no cache is needed.
    let (_stdout, stderr, success) = run(hf_fm().args([
        "inspect",
        "kvtest/placeholder",
        "--cached",
        "--context",
        "4096",
    ]));
    assert!(!success, "missing --check-gpu should fail at parse time");
    assert!(
        stderr.contains("--check-gpu"),
        "error should name the required --check-gpu flag, got:\n{stderr}"
    );
}

#[test]
fn inspect_check_gpu_context_json_has_kv_cache() {
    // With `--context`, the JSON verdict always carries a `kv_cache` object
    // (computed, skipped, or unavailable) — independent of GPU presence.
    let Some((repo_id, filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args([
        "inspect",
        &repo_id,
        &filename,
        "--cached",
        "--check-gpu",
        "--context",
        "4096",
        "--json",
    ]));
    assert!(
        success,
        "inspect --check-gpu --context --json should succeed: {stderr}"
    );
    // REAL validation: gpu_check rides along, and --context puts a kv_cache
    // object inside it (computed, skipped, or unavailable — GPU-agnostic).
    let v = parse_json(&stdout);
    let gpu_check = v
        .get("gpu_check")
        .and_then(Value::as_object)
        .expect("--check-gpu must add a gpu_check object");
    assert!(
        gpu_check.contains_key("kv_cache"),
        "--context must add a kv_cache object under gpu_check, got:\n{stdout}"
    );
    assert!(
        gpu_check.contains_key("model"),
        "gpu_check must carry a model object, got:\n{stdout}"
    );
}

#[test]
fn inspect_check_gpu_without_context_omits_kv() {
    // Regression: without `--context`, no KV/Total lines appear (GPU-agnostic —
    // both print before the GPU probe). Guards the byte-identical legacy path.
    let Some((repo_id, filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, &filename, "--cached", "--check-gpu"]));
    assert!(success, "inspect --check-gpu should succeed: {stderr}");
    // The `Total:` line and the `KV cache @ ctx=` line are unique to the
    // `--context` path. (The plain weights-only note legitimately mentions
    // "KV cache", so we discriminate on these markers, not the bare phrase.)
    assert!(
        !stdout.contains("Total:") && !stdout.contains("KV cache @"),
        "no-context output must omit the KV/Total lines, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_no_metadata() {
    let Some((repo_id, filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, &filename, "--cached", "--no-metadata"]));
    assert!(
        success,
        "inspect --cached --no-metadata should succeed: {stderr}"
    );
    assert!(
        !stdout.contains("Metadata:"),
        "--no-metadata should suppress Metadata line, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_repo_summary() {
    let Some((repo_id, _filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args(["inspect", &repo_id, "--cached"]));
    assert!(
        success,
        "inspect --cached repo summary should succeed: {stderr}"
    );
    // Should show either shard index or multi-file summary.
    assert!(
        stdout.contains("tensors") || stdout.contains("Tensors"),
        "should mention tensors in output, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_metadata_present() {
    // Find a cached safetensors file that has __metadata__ in its header.
    let Some((repo_id, filename)) = find_cached_safetensors_with_metadata() else {
        eprintln!("SKIP: no cached safetensors file with __metadata__ found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args(["inspect", &repo_id, &filename, "--cached"]));
    assert!(
        success,
        "inspect --cached should succeed for {repo_id}/{filename}: {stderr}"
    );
    assert!(
        stdout.contains("Metadata:"),
        "output should contain Metadata: line by default, got:\n{stdout}"
    );
    // Output should contain at least one `key=value` pair. v0.10.3's render
    // polish switched metadata blocks with >6 keys to a tabular form where
    // the `Metadata:` line is just the header and `key=value` pairs live on
    // subsequent indented lines — so we check across all lines, not just the
    // header line itself.
    let has_kv = stdout.lines().any(|l| l.contains('='));
    assert!(
        has_kv,
        "should contain at least one key=value pair, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_sharded_model() {
    let Some(repo_id) = find_cached_sharded_repo() else {
        eprintln!("SKIP: no cached sharded safetensors model found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args(["inspect", &repo_id, "--cached"]));
    assert!(
        success,
        "inspect --cached sharded model should succeed: {stderr}"
    );
    assert!(
        stdout.contains("shard index"),
        "sharded model should show shard index source, got:\n{stdout}"
    );
    assert!(
        stdout.contains("shards") || stdout.contains("shard,"),
        "should show shard count, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Hint:"),
        "should show per-tensor detail hint, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_sharded_dtypes_aggregates() {
    let Some(repo_id) = find_cached_sharded_repo() else {
        eprintln!("SKIP: no cached sharded safetensors model found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, "--cached", "--dtypes"]));
    assert!(
        success,
        "inspect --cached --dtypes sharded model should succeed: {stderr}"
    );
    // Bypassing the shard-index fast path replaces "Source: shard index" with
    // the aggregator's "Source: aggregated across N shards".
    assert!(
        stdout.contains("aggregated across"),
        "sharded --dtypes should report aggregated source, got:\n{stdout}"
    );
    // The dtype histogram header is the marker that the renderer ran.
    assert!(
        stdout.contains("Dtype") && stdout.contains("Tensors") && stdout.contains("Params"),
        "sharded --dtypes should show histogram columns, got:\n{stdout}"
    );
    assert!(
        !stdout.contains("Hint: use `hf-fm inspect"),
        "aggregated --dtypes should NOT print the per-file hint, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_sharded_tree_aggregates() {
    let Some(repo_id) = find_cached_sharded_repo() else {
        eprintln!("SKIP: no cached sharded safetensors model found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args(["inspect", &repo_id, "--cached", "--tree"]));
    assert!(
        success,
        "inspect --cached --tree sharded model should succeed: {stderr}"
    );
    assert!(
        stdout.contains("aggregated across"),
        "sharded --tree should report aggregated source, got:\n{stdout}"
    );
    // Tree connectors are the unambiguous marker that the renderer ran.
    assert!(
        stdout.contains("├──") || stdout.contains("└──"),
        "sharded --tree should render box-drawing connectors, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_gguf_tree_renders() {
    // v0.10.3 Phase A commit 2: confirm `--tree` works for cached GGUF.
    // The tree pipeline (`build_tree` → `collapse_ranges`) is format-agnostic;
    // GGUF's `blk.<N>.<part>` naming should collapse the same way safetensors'
    // `model.layers.<N>.<part>` does. We do not assert on specific tensor names
    // because different cached GGUFs have different structures; the
    // box-drawing-and-footer check confirms the renderer ran end-to-end.
    let Some((repo_id, filename)) = find_cached_gguf_repo() else {
        eprintln!("SKIP: no cached .gguf file found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, &filename, "--cached", "--tree"]));
    assert!(
        success,
        "inspect --cached --tree on GGUF should succeed: {stderr}"
    );
    assert!(
        stdout.contains('\u{2500}') || stdout.contains('\u{2514}') || stdout.contains('\u{251c}'),
        "GGUF --tree output should contain box-drawing connectors, got:\n{stdout}"
    );
    assert!(
        stdout.contains("tensor"),
        "GGUF --tree should print a tensor-count footer, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_gguf_dtypes_renders() {
    // v0.10.3 Phase A commit 3: confirm `--dtypes` works for cached GGUF.
    // `compute_dtype_groups` already buckets by `t.dtype` string and sums
    // `t.byte_len()` directly (no `dtype_bytes()` lookup), so GGUF
    // quantization dtypes (`Q4_K_M`, `Q2_K`, `IQ4_NL`, `F32`, …) bucket
    // transparently with the byte counts anamnesis populates at parse time.
    let Some((repo_id, filename)) = find_cached_gguf_repo() else {
        eprintln!("SKIP: no cached .gguf file found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, &filename, "--cached", "--dtypes"]));
    assert!(
        success,
        "inspect --cached --dtypes on GGUF should succeed: {stderr}"
    );
    assert!(
        stdout.contains("Dtype") && stdout.contains("Tensors") && stdout.contains("Params"),
        "GGUF --dtypes should show histogram columns, got:\n{stdout}"
    );
    // Any cached GGUF will have at least one row matching one of the
    // common dtype prefixes — the OR chain stays robust across quantizations
    // (Q4_K_M, Q5_0, Q8_0, IQ4_NL, …) and the F32 / F16 passthrough types.
    let has_gguf_dtype = stdout.lines().any(|l| {
        l.contains("Q4_")
            || l.contains("Q5_")
            || l.contains("Q6_")
            || l.contains("Q8_")
            || l.contains("Q2_K")
            || l.contains("Q3_K")
            || l.contains("IQ")
            || l.contains("F32")
            || l.contains("F16")
    });
    assert!(
        has_gguf_dtype,
        "GGUF --dtypes should bucket GGUF dtype names, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_gguf_group_by_renders() {
    // `*` matches every tensor, so MATCHED == TOTAL and OTHER == 0 regardless
    // of the cached fixture's actual naming — this exercises the renderer
    // end-to-end without depending on a specific model's tensor names.
    let Some((repo_id, filename)) = find_cached_gguf_repo() else {
        eprintln!("SKIP: no cached .gguf file found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args([
        "inspect",
        &repo_id,
        &filename,
        "--cached",
        "--group-by",
        "*",
    ]));
    assert!(
        success,
        "inspect --cached --group-by on GGUF should succeed: {stderr}"
    );
    assert!(
        stdout.contains("MATCHED") && stdout.contains("OTHER") && stdout.contains("TOTAL"),
        "GGUF --group-by should show the rollup rows, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_gguf_group_by_json_renders() {
    let Some((repo_id, filename)) = find_cached_gguf_repo() else {
        eprintln!("SKIP: no cached .gguf file found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args([
        "inspect",
        &repo_id,
        &filename,
        "--cached",
        "--group-by",
        "*",
        "--json",
    ]));
    assert!(
        success,
        "inspect --cached --group-by --json on GGUF should succeed: {stderr}"
    );
    let v = parse_json(&stdout);
    assert_eq!(v.get("pattern").and_then(Value::as_str), Some("*"));
    let matched = v
        .get("matched")
        .and_then(Value::as_object)
        .expect("matched object present");
    assert!(matched.contains_key("tensors"));
    assert!(matched.contains_key("bytes"));
    // `*` matches every tensor, so OTHER is empty.
    assert_eq!(
        v.get("other")
            .and_then(|o| o.get("tensors"))
            .and_then(Value::as_u64),
        Some(0)
    );
}

#[test]
fn inspect_cached_sharded_group_by_aggregates() {
    let Some(repo_id) = find_cached_sharded_repo() else {
        eprintln!("SKIP: no cached sharded safetensors model found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, "--cached", "--group-by", "*"]));
    assert!(
        success,
        "inspect --cached --group-by sharded model should succeed: {stderr}"
    );
    assert!(
        stdout.contains("aggregated across"),
        "sharded --group-by should report aggregated source, got:\n{stdout}"
    );
    assert!(
        stdout.contains("MATCHED") && stdout.contains("TOTAL"),
        "sharded --group-by should show the rollup rows, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_npz_renders() {
    // v0.10.3 Phase B commit 5: confirm `--cached` inspect works for `.npz`.
    // Delegates to `anamnesis::inspect_npz` which reads only the ZIP central
    // directory + per-entry NPY headers (no tensor data). hf-fm synthesises
    // cumulative `(start, end)` offsets from per-tensor `byte_len`.
    let Some((repo_id, filename)) = find_cached_npz_repo() else {
        eprintln!("SKIP: no cached .npz file found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args(["inspect", &repo_id, &filename, "--cached"]));
    assert!(success, "inspect --cached on NPZ should succeed: {stderr}");
    assert!(
        stdout.contains("Tensor") && stdout.contains("Dtype"),
        "NPZ inspect should print the standard tensor table, got:\n{stdout}"
    );
    // v0.11.1: NPZ has no discrete header (like GGUF), so it must use the
    // `Size:` label, not the safetensors-flavoured `Header: 0 B (JSON)`.
    assert!(
        stdout.contains("Size:") && !stdout.contains("(JSON)"),
        "NPZ has no discrete header — expected a `Size:` line and no \
         safetensors-flavoured `(JSON)` suffix, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_pth_renders() {
    // v0.10.3 Phase B commit 6: confirm `--cached` inspect works for `.pth`.
    // Delegates to `anamnesis::parse_pth` + `ParsedPth::tensor_info()` (new
    // in anamnesis 0.5.0 — metadata-only, no data materialisation). hf-fm
    // synthesises cumulative `(start, end)` offsets from per-tensor
    // `byte_len`, same pattern as NPZ.
    let Some((repo_id, filename)) = find_cached_pth_repo() else {
        eprintln!("SKIP: no cached .pth file found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args(["inspect", &repo_id, &filename, "--cached"]));
    assert!(success, "inspect --cached on PTH should succeed: {stderr}");
    assert!(
        stdout.contains("Tensor") && stdout.contains("Dtype"),
        "PTH inspect should print the standard tensor table, got:\n{stdout}"
    );
    // v0.11.1: PTH has no discrete header (like GGUF), so it must use the
    // `Size:` label, not the safetensors-flavoured `Header: 0 B (JSON)`.
    assert!(
        stdout.contains("Size:") && !stdout.contains("(JSON)"),
        "PTH has no discrete header — expected a `Size:` line and no \
         safetensors-flavoured `(JSON)` suffix, got:\n{stdout}"
    );
}

#[test]
fn inspect_remote_pth_reaches_the_network_layer() {
    // v0.11.4: `.pth` left the cached-only gate (remote PTH rides the same
    // `HttpRangeReader` adapter as NPZ/safetensors/GGUF, via anamnesis
    // 0.7.5's `parse_pth_front_matter_from_reader`) — the old synchronous
    // "not yet supported" rejection is gone, so a remote `.pth` inspect
    // against a nonexistent repo now fails with a network-shaped error
    // instead of the static pre-v0.11.4 message.
    let (_stdout, stderr, success) =
        run(hf_fm().args(["inspect", "fake/nonexistent-repo-12345", "weights.pth"]));
    assert!(!success, "inspect of a nonexistent repo should fail");
    assert!(
        !stderr.contains("remote PTH inspect not yet supported"),
        "the pre-v0.11.4 static rejection must be gone, got:\n{stderr}"
    );
    // The probe in `HttpRangeReader::open` / `classify_no_range_support`
    // (src/http_range.rs) always formats a 4xx/5xx as "Range request for
    // <file> returned status <code + reqwest's Title-Case reason phrase>"
    // (e.g. "401 Unauthorized", "403 Forbidden", "404 Not Found") or, for a
    // connection-level failure, "failed to probe <file>: <e>". Checking the
    // fixed "returned status" substring — rather than a specific status
    // code or a lowercase "not found" — is deterministic regardless of
    // whether the CI environment's token state makes HF return 401/403/404
    // for this fake repo, unlike matching on a particular code's exact,
    // differently-cased reason phrase.
    assert!(
        stderr.contains("returned status") || stderr.contains("failed to probe"),
        "error should indicate the repo/file is inaccessible over HTTP, got:\n{stderr}"
    );
}

#[test]
fn inspect_cached_quantized_renders_format_line() {
    // v0.10.3 Phase C: confirm the `Format:` + `Size: <stored> stored -> <deq> (BF16)`
    // lines appear on quantized safetensors. `find_cached_safetensors_with_metadata`
    // locates a `__metadata__`-bearing file (typical for GPTQ/AWQ/BnB-quantized
    // models); any returned file may or may not be detected as quantized by
    // anamnesis (unquantized files with __metadata__ exist), so we only assert
    // that IF the Format: line appears, it's paired with a Size: line carrying
    // the `stored -> … (BF16)` shape.
    let Some((repo_id, filename)) = find_cached_safetensors_with_metadata() else {
        eprintln!("SKIP: no cached safetensors file with __metadata__ found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args(["inspect", &repo_id, &filename, "--cached"]));
    assert!(
        success,
        "inspect --cached on metadata-bearing safetensors should succeed: {stderr}"
    );
    if stdout
        .lines()
        .any(|l| l.trim_start().starts_with("Format:"))
    {
        // Quantization was detected — the paired Size: line MUST follow the
        // anamnesis-flavoured `stored -> ... (BF16)` shape.
        let has_size_line = stdout
            .lines()
            .any(|l| l.contains(" stored -> ") && l.contains("(BF16)"));
        assert!(
            has_size_line,
            "Format: line present but no `Size: <stored> stored -> <deq> (BF16)` companion, got:\n{stdout}"
        );
    } else {
        eprintln!(
            "SKIP-DETAIL: quantization not detected on {repo_id}/{filename}; \
             cannot exercise the Format/Size pair (file may be unquantized \
             despite carrying __metadata__)."
        );
    }
}

#[test]
fn inspect_cached_bnb_renders_format_and_size_lines() {
    // Regression guard for the v0.10.3 → unreleased fix: prior to enabling
    // the `bnb` feature on the `anamnesis` dep, this exact invocation
    // returned no Format:/Size: lines and `quant_info: None` in JSON for
    // every BnB-quantized cached file — silently. Unlike
    // `inspect_cached_quantized_renders_format_line` (which conditionally
    // checks the lines IF present), this test asserts they MUST be present
    // when the source file's header contains BnB tensor-name markers.
    let Some((repo_id, filename)) = find_cached_bnb_safetensors_repo() else {
        eprintln!("SKIP: no cached BnB-quantized safetensors file found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, &filename, "--cached", "--limit", "1"]));
    assert!(
        success,
        "inspect --cached on BnB safetensors should succeed: {stderr}"
    );
    let has_format_line = stdout
        .lines()
        .any(|l| l.trim_start().starts_with("Format:") && l.contains("BitsAndBytes"));
    assert!(
        has_format_line,
        "BnB-quantized {repo_id}/{filename} must render a `Format: BitsAndBytes …` line \
         (regression guard: missing `bnb` feature on the anamnesis dep silently \
         disables this), got:\n{stdout}"
    );
    let has_size_line = stdout
        .lines()
        .any(|l| l.contains(" stored -> ") && l.contains("(BF16)"));
    assert!(
        has_size_line,
        "BnB-quantized {repo_id}/{filename} must render a `Size: <stored> stored -> <deq> (BF16)` \
         line companion to Format:, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_bnb_json_carries_quant_info() {
    // JSON-shape sibling of the above. The `quant_info` field is gated
    // `#[serde(skip_serializing_if = "Option::is_none")]` so its absence
    // on a known-BnB file is the exact JSON-side signature of the
    // missing-feature-flag regression this guards against.
    let Some((repo_id, filename)) = find_cached_bnb_safetensors_repo() else {
        eprintln!("SKIP: no cached BnB-quantized safetensors file found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args([
        "inspect", &repo_id, &filename, "--cached", "--json", "--limit", "1",
    ]));
    assert!(
        success,
        "inspect --cached --json on BnB safetensors should succeed: {stderr}"
    );
    // REAL validation: quant_info present and non-null (its absence is the
    // exact JSON-side signature of the missing-`bnb`-feature regression).
    let v = parse_json(&stdout);
    let quant_info = v.get("quant_info").unwrap_or_else(|| {
        panic!(
            "BnB-quantized {repo_id}/{filename} JSON must carry the quant_info field \
             (regression guard: silent None on BnB indicated a missing bnb feature on \
             the anamnesis dep), got:\n{stdout}"
        )
    });
    assert!(
        !quant_info.is_null(),
        "quant_info must be a non-null object on BnB {repo_id}/{filename}, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_sharded_dtypes_json_aggregates() {
    let Some(repo_id) = find_cached_sharded_repo() else {
        eprintln!("SKIP: no cached sharded safetensors model found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, "--cached", "--dtypes", "--json"]));
    assert!(
        success,
        "inspect --cached --dtypes --json sharded model should succeed: {stderr}"
    );
    // REAL validation: DtypeSummaryJson schema.
    let v = parse_json(&stdout);
    let dtypes = v
        .get("dtypes")
        .and_then(Value::as_array)
        .expect("dtypes must be a JSON array");
    assert!(!dtypes.is_empty(), "dtypes array should not be empty");
    for g in dtypes {
        for key in ["dtype", "tensors", "params", "bytes"] {
            assert!(
                g.get(key).is_some(),
                "each dtype group needs a {key} field, got:\n{stdout}"
            );
        }
    }
    assert!(
        v.get("total_tensors").and_then(Value::as_u64).is_some(),
        "total_tensors must be a u64, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_sharded_json_emits_json() {
    // v0.10.6 (Symptom 2 fix): `--json` with no aggregation flag must emit
    // JSON on the shard-index fast path, not the human shard rollup. Before
    // the fix, `print_shard_index_summary` returned before the `if json`
    // branch, so a sharded repo silently printed the human table. No filter
    // needed — bare `--json` exercises the same fast path the filtered form
    // hits, and stays robust regardless of which sharded repo is cached.
    let Some(repo_id) = find_cached_sharded_repo() else {
        eprintln!("SKIP: no cached sharded safetensors model found");
        return;
    };
    let (stdout, stderr, success) = run(hf_fm().args(["inspect", &repo_id, "--cached", "--json"]));
    assert!(
        success,
        "inspect --cached --json sharded model should succeed: {stderr}"
    );
    // REAL validation: a top-level array of [filename, SafetensorsHeaderInfo]
    // pairs, each header carrying tensors + header_size.
    let v = parse_json(&stdout);
    let files = v
        .as_array()
        .expect("sharded --json must be a top-level array");
    assert!(!files.is_empty(), "file array should not be empty");
    let first = files
        .first()
        .and_then(Value::as_array)
        .expect("each entry is a [filename, header] pair");
    assert!(
        first.first().and_then(Value::as_str).is_some(),
        "pair[0] must be the filename string, got:\n{stdout}"
    );
    let header = first.get(1).expect("pair[1] must be the header object");
    assert!(
        header.get("tensors").and_then(Value::as_array).is_some()
            && header.get("header_size").and_then(Value::as_u64).is_some(),
        "header must carry tensors + header_size, got:\n{stdout}"
    );
    // ...and must NOT be the human shard summary.
    assert!(
        !stdout.contains("shard index"),
        "sharded --json must not print the human shard summary, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_sharded_limit_shows_shard_column() {
    let Some(repo_id) = find_cached_sharded_repo() else {
        eprintln!("SKIP: no cached sharded safetensors model found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, "--cached", "--limit", "3"]));
    assert!(
        success,
        "inspect --cached --limit sharded model should succeed: {stderr}"
    );
    assert!(
        stdout.contains("aggregated across"),
        "sharded --limit should report aggregated source, got:\n{stdout}"
    );
    // The Shard column is the marker that distinguishes the multi-shard
    // table from the single-file inspect table.
    assert!(
        stdout.contains("Shard"),
        "sharded --limit table should include a Shard column, got:\n{stdout}"
    );
    assert!(
        stdout.contains("limit: 3"),
        "footer should mention the active limit, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_sharded_check_gpu_shows_compact_rollup_not_full_table() {
    // Regression: `--check-gpu` alone (no `--tree` / `--dtypes` / `--limit`)
    // used to force the aggregation path into dumping every tensor via
    // `print_multi_shard_table` before the verdict — thousands of lines of
    // noise on a many-tensor repo. It must now show the same compact
    // per-file rollup `inspect <repo> --cached` (no `--check-gpu`) already
    // shows, with the verdict appended.
    let Some(repo_id) = find_cached_sharded_repo() else {
        eprintln!("SKIP: no cached sharded safetensors model found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, "--cached", "--check-gpu"]));
    assert!(
        success,
        "inspect --cached --check-gpu should succeed: {stderr}"
    );
    assert!(
        stdout.contains("aggregated across"),
        "should still report the aggregated source, got:\n{stdout}"
    );
    // `Dtype` only appears in the full per-tensor table's column header
    // (`print_multi_shard_table`); the compact rollup (`print_multi_file_summary`)
    // never prints per-tensor rows at all.
    assert!(
        !stdout.contains("Dtype"),
        "check-gpu alone must not force the full per-tensor table, got:\n{stdout}"
    );
    assert!(
        stdout.contains("File") && stdout.contains("Tensors") && stdout.contains("Params"),
        "should show the compact per-file rollup header, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_filter() {
    let Some((repo_id, filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    // Run unfiltered to get total tensor count.
    let (stdout_all, _stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, &filename, "--cached"]));
    assert!(success, "inspect --cached should succeed");
    // Extract total from summary line (e.g., "364 tensors").
    let has_tensors = stdout_all.contains("tensor");
    assert!(has_tensors, "unfiltered output should show tensors");

    // Run with --filter "embed" (most models have an embedding tensor).
    let (stdout, stderr, success) = run(hf_fm().args([
        "inspect", &repo_id, &filename, "--cached", "--filter", "embed",
    ]));
    assert!(
        success,
        "inspect --cached --filter should succeed: {stderr}"
    );
    // Every displayed tensor name should contain "embed".
    for line in stdout.lines() {
        // Skip header, separator, summary, and metadata lines.
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("Repo:")
            || trimmed.starts_with("File:")
            || trimmed.starts_with("Source:")
            || trimmed.starts_with("Header:")
            || trimmed.starts_with("Metadata:")
            || trimmed.starts_with("Tensor")
            || trimmed.starts_with('\u{2500}')
            || trimmed.starts_with("Showing ")
            || trimmed.starts_with("Param counts:")
        {
            continue;
        }
        assert!(
            trimmed.contains("embed"),
            "filtered line should contain 'embed': {trimmed}"
        );
    }
    // Summary line should use the labelled "Showing X of Y tensors matching
    // filter ..." form introduced in v0.10.3.
    assert!(
        stdout.contains("Showing ") && stdout.contains("matching filter"),
        "filtered summary should show 'Showing X of Y tensors matching filter ...', got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_sharded_repo_filter_lists_names() {
    // v0.10.6 (Symptom 1): a filtered repo-level inspect (no FILE) lists the
    // matched tensor NAMES nested under each shard, not just a per-shard count.
    // Exercises print_shard_index_summary, whose names come free from the shard
    // index's weight_map (no header reads).
    let Some(repo_id) = find_cached_sharded_repo() else {
        eprintln!("SKIP: no cached sharded safetensors model found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, "--cached", "--filter", "weight"]));
    assert!(
        success,
        "repo-level sharded inspect --filter should succeed: {stderr}"
    );
    assert!(
        stdout.contains("shard index"),
        "should take the shard-index path, got:\n{stdout}"
    );
    // At least one matched tensor name is listed, nested (4-space indent)
    // beneath its shard row; "weight" is the filter so every listed name has it.
    let has_nested_name = stdout
        .lines()
        .any(|l| l.starts_with("    ") && l.trim().contains("weight"));
    assert!(
        has_nested_name,
        "filtered shard rollup should list matched tensor names, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_repo_filter_lists_names() {
    // Companion to the sharded test: a filtered repo-level inspect (no FILE) on
    // any cached repo lists matched names. A single-`.safetensors` repo with no
    // index takes the multi-file path (print_multi_file_summary); the assertion
    // holds for either rollup.
    let Some((repo_id, _filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["inspect", &repo_id, "--cached", "--filter", "weight"]));
    assert!(
        success,
        "repo-level inspect --filter should succeed: {stderr}"
    );
    // The summary still echoes the active filter, in the labelled footer
    // every listing prints since v0.12.3...
    assert!(
        stdout.contains(r#"matching filter "weight""#),
        "filtered rollup should echo the filter, got:\n{stdout}"
    );
    // ...and at least one matched name is listed nested beneath its file row.
    let has_nested_name = stdout
        .lines()
        .any(|l| l.starts_with("    ") && l.trim().contains("weight"));
    assert!(
        has_nested_name,
        "filtered rollup should list matched tensor names, got:\n{stdout}"
    );
}

// -----------------------------------------------------------------------
// peek subcommand
// -----------------------------------------------------------------------
//
// v0.11.5. Network tests reuse `julien-c/dummy-unknown` (the file listing
// verified live 2026-08-22: `.gitattributes` 391 B, `README.md` 1114 B,
// `config.json` 496 B, `merges.txt` 36 B, `vocab.json` 239 B,
// `tf_model.h5` 157312 B, `pytorch_model.bin` 65074 B — none of the last
// two are a supported tensor extension, so they're used for the
// oversized-cap footgun test rather than tripping `inspect`'s own gate).
// The same live pass caught and fixed a real pre-existing bug in
// `chunked::probe_range_support` (see `resolve_redirect_url` in
// `src/chunked.rs`): non-LFS files redirect through a relative
// `/api/resolve-cache/...` `Location`, which `reqwest::Client::get`
// cannot resolve on its own. `inspect` never exercised this path — every
// tensor format it targets is Git-LFS, whose redirects are absolute.

#[test]
fn peek_cat_streams_full_content() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["peek", "julien-c/dummy-unknown", "README.md"]));
    assert!(success, "peek README.md should succeed: {stderr}");
    assert!(
        stdout.contains("Dummy model used for unit testing"),
        "got:\n{stdout}"
    );
    assert!(stderr.is_empty(), "no truncation note expected: {stderr}");
}

#[test]
fn peek_head_lines_stops_at_n() {
    let (stdout, stderr, success) = run(hf_fm().args([
        "peek",
        "julien-c/dummy-unknown",
        "config.json",
        "--head",
        "3",
    ]));
    assert!(success, "peek --head should succeed: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3, "got:\n{stdout}");
    assert_eq!(lines.first().map(|l| l.trim()), Some("{"), "got:\n{stdout}");
}

#[test]
fn peek_head_bytes_exact_count() {
    let (stdout, stderr, success) = run(hf_fm().args([
        "peek",
        "julien-c/dummy-unknown",
        "merges.txt",
        "--head",
        "10",
        "--bytes",
    ]));
    assert!(success, "peek --head --bytes should succeed: {stderr}");
    assert_eq!(stdout.len(), 10, "got:\n{stdout:?}");
}

#[test]
fn peek_tail_bytes_matches_the_real_end_of_file() {
    // README.md's last three bytes ("`\n" preceded by one more backtick,
    // verified live) — a direct Range-from-end request, no line scanning.
    let (stdout, stderr, success) = run(hf_fm().args([
        "peek",
        "julien-c/dummy-unknown",
        "README.md",
        "--tail",
        "3",
        "--bytes",
    ]));
    assert!(success, "peek --tail --bytes should succeed: {stderr}");
    assert_eq!(stdout.len(), 3, "got:\n{stdout:?}");
    assert!(stdout.ends_with('\n'), "got:\n{stdout:?}");
}

#[test]
fn peek_tail_lines_matches_the_real_end_of_file() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["peek", "julien-c/dummy-unknown", "README.md", "--tail", "1"]));
    assert!(success, "peek --tail should succeed: {stderr}");
    assert_eq!(stdout.trim_end(), "```", "got:\n{stdout:?}");
}

#[test]
fn peek_footgun_guard_rejects_oversized_cat_with_max_hint() {
    // pytorch_model.bin (65074 B) is not a supported tensor extension
    // (`.safetensors`/`.gguf`/`.npz`/`.pth`), so the error should point at
    // raising `--max`, not at `hf-fm inspect`.
    let (_stdout, stderr, success) = run(hf_fm().args([
        "peek",
        "julien-c/dummy-unknown",
        "pytorch_model.bin",
        "--max",
        "100B",
    ]));
    assert!(!success, "oversized bare peek should be rejected");
    assert!(stderr.contains("exceeds --max"), "got:\n{stderr}");
    assert!(stderr.contains("pass --max"), "got:\n{stderr}");
    assert!(!stderr.contains("hf-fm inspect"), "got:\n{stderr}");
}

#[test]
fn peek_head_survives_a_tiny_max_with_a_stderr_truncation_note() {
    let (stdout, stderr, success) = run(hf_fm().args([
        "peek",
        "julien-c/dummy-unknown",
        "README.md",
        "--head",
        "500",
        "--max",
        "50B",
    ]));
    assert!(success, "a --max-bounded --head still exits 0: {stderr}");
    assert_eq!(
        stdout.len(),
        50,
        "stdout must be exactly the cap: {stdout:?}"
    );
    assert!(
        stderr.contains("truncated") && stderr.contains("--max"),
        "got:\n{stderr}"
    );
}

#[test]
fn peek_nonexistent_repo_fails_network_shaped() {
    let (_stdout, stderr, success) =
        run(hf_fm().args(["peek", "fake/nonexistent-repo-12345", "anything.txt"]));
    assert!(!success, "peek of a nonexistent repo should fail");
    assert!(
        stderr.contains("returned status") || stderr.contains("failed to probe"),
        "got:\n{stderr}"
    );
}

#[test]
fn peek_tail_bytes_over_max_is_rejected_before_any_content_fetch() {
    let (_stdout, stderr, success) = run(hf_fm().args([
        "peek",
        "julien-c/dummy-unknown",
        "config.json",
        "--tail",
        "999999999",
        "--bytes",
        "--max",
        "10B",
    ]));
    assert!(
        !success,
        "an over-cap --tail --bytes count should be rejected"
    );
    assert!(stderr.contains("--max"), "got:\n{stderr}");
}

// ---------- clap-level conflicts (offline — no network) ----------

#[test]
fn peek_head_and_tail_conflict() {
    let (_stdout, stderr, success) = run(hf_fm().args([
        "peek",
        "julien-c/dummy-unknown",
        "config.json",
        "--head",
        "1",
        "--tail",
        "1",
    ]));
    assert!(!success, "--head and --tail must conflict");
    assert!(stderr.contains("cannot be used with"), "got:\n{stderr}");
}

#[test]
fn peek_gunzip_and_tail_conflict() {
    let (_stdout, stderr, success) = run(hf_fm().args([
        "peek",
        "julien-c/dummy-unknown",
        "config.json",
        "--gunzip",
        "--tail",
        "1",
    ]));
    assert!(!success, "--gunzip and --tail must conflict");
    assert!(stderr.contains("cannot be used with"), "got:\n{stderr}");
}

#[test]
fn peek_gunzip_and_no_gunzip_conflict() {
    let (_stdout, stderr, success) = run(hf_fm().args([
        "peek",
        "julien-c/dummy-unknown",
        "config.json",
        "--gunzip",
        "--no-gunzip",
    ]));
    assert!(!success, "--gunzip and --no-gunzip must conflict");
    assert!(stderr.contains("cannot be used with"), "got:\n{stderr}");
}

#[test]
fn peek_bytes_without_head_or_tail_is_rejected() {
    let (_stdout, stderr, success) =
        run(hf_fm().args(["peek", "julien-c/dummy-unknown", "config.json", "--bytes"]));
    assert!(!success, "--bytes with no bound should be rejected");
    assert!(
        stderr.contains("--bytes requires --head or --tail"),
        "got:\n{stderr}"
    );
}

#[test]
fn diff_collapse_and_dtypes_conflict() {
    let (_stdout, stderr, success) =
        run(hf_fm().args(["diff", "a/b", "c/d", "--collapse", "--dtypes"]));
    assert!(!success, "--collapse and --dtypes must conflict");
    assert!(stderr.contains("cannot be used with"), "got:\n{stderr}");
}

#[test]
fn diff_collapse_and_summary_conflict() {
    let (_stdout, stderr, success) =
        run(hf_fm().args(["diff", "a/b", "c/d", "--collapse", "--summary"]));
    assert!(!success, "--collapse and --summary must conflict");
    assert!(stderr.contains("cannot be used with"), "got:\n{stderr}");
}

// -----------------------------------------------------------------------
// diff subcommand (cache-only tests — no network)
// -----------------------------------------------------------------------

#[test]
fn help_shows_diff_subcommand() {
    let (stdout, _stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "help should succeed");
    assert!(
        stdout.contains("diff"),
        "help should mention diff subcommand, got:\n{stdout}"
    );
}

#[test]
fn diff_json_on_repo_with_no_safetensors_is_valid_json() {
    // REAL validation: a repo with no .safetensors files under --json must
    // still emit valid, parseable JSON (not the plain-text hint), or a
    // script piping through `| jq` breaks despite the process exiting 0.
    // bluelightai/clt-qwen3-1.7b-base-20k has no .safetensors of its own.
    let (stdout, stderr, success) = run(hf_fm().args([
        "diff",
        "bluelightai/clt-qwen3-1.7b-base-20k",
        "openai/gpt-oss-20b",
        "--json",
    ]));
    assert!(success, "diff --json should still exit 0: {stderr}");
    let v = parse_json(&stdout);
    assert!(
        v.get("only_a").and_then(Value::as_array).is_some(),
        "only_a must be a valid array, not a plain-text hint, got:\n{stdout}"
    );
    assert!(
        v.get("only_b").and_then(Value::as_array).is_some(),
        "only_b must be a valid array, got:\n{stdout}"
    );
}

#[test]
fn diff_both_sides_empty_reports_both() {
    // REAL validation: when both repos have no .safetensors files, both
    // must be named -- not just the first.
    let (stdout, stderr, success) =
        run(hf_fm().args(["diff", "julien-c/dummy-unknown", "julien-c/dummy-unknown"]));
    assert!(success, "should still exit 0: {stderr}");
    let occurrences = stdout.matches("No .safetensors files found").count();
    assert_eq!(
        occurrences, 2,
        "should report the missing files message once per side, got:\n{stdout}"
    );
}

#[test]
fn diff_cached_identical_model() {
    let Some((repo_id, _filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    // Diff a model against itself — everything should match.
    let (stdout, stderr, success) = run(hf_fm().args(["diff", &repo_id, &repo_id, "--cached"]));
    assert!(success, "diff --cached self-diff should succeed: {stderr}");
    // Should show zero only-A, only-B, and differ.
    assert!(
        stdout.contains("only-A: 0"),
        "self-diff should have 0 only-A, got:\n{stdout}"
    );
    assert!(
        stdout.contains("only-B: 0"),
        "self-diff should have 0 only-B, got:\n{stdout}"
    );
    assert!(
        stdout.contains("differ: 0"),
        "self-diff should have 0 differ, got:\n{stdout}"
    );
    // Match count should be > 0.
    assert!(
        stdout.contains("Matching:") && !stdout.contains("Matching: 0"),
        "self-diff should have matching tensors, got:\n{stdout}"
    );
}

#[test]
fn diff_cached_different_models() {
    // Find two different cached repos with safetensors.
    let repos = find_all_cached_safetensors_repos();
    // INDEX: length checked before access
    let (Some(repo_a), Some(repo_b)) = (repos.first(), repos.get(1)) else {
        eprintln!("SKIP: need at least 2 cached safetensors repos for diff test");
        return;
    };

    let (stdout, stderr, success) =
        run(hf_fm().args(["diff", repo_a.as_str(), repo_b.as_str(), "--cached"]));
    assert!(
        success,
        "diff --cached different models should succeed: {stderr}"
    );
    // Should have the A: and B: labels.
    assert!(
        stdout.contains(&format!("A: {repo_a}")),
        "should show repo A label, got:\n{stdout}"
    );
    assert!(
        stdout.contains(&format!("B: {repo_b}")),
        "should show repo B label, got:\n{stdout}"
    );
    // Summary line should be present.
    assert!(
        stdout.contains("A:") && stdout.contains("tensors"),
        "should show summary line, got:\n{stdout}"
    );
}

#[test]
fn diff_cached_json_self_diff() {
    let Some((repo_id, _filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["diff", &repo_id, &repo_id, "--cached", "--json"]));
    assert!(
        success,
        "diff --cached --json self-diff should succeed: {stderr}"
    );
    // REAL validation: DiffResult schema + self-diff invariants (all matches).
    let v = parse_json(&stdout);
    assert_eq!(
        v.get("repo_a").and_then(Value::as_str),
        Some(repo_id.as_str()),
        "repo_a must echo the input, got:\n{stdout}"
    );
    assert_eq!(
        v.get("repo_b").and_then(Value::as_str),
        Some(repo_id.as_str()),
        "repo_b must echo the input, got:\n{stdout}"
    );
    for empty in ["only_a", "only_b", "differ"] {
        let arr = v
            .get(empty)
            .and_then(Value::as_array)
            .unwrap_or_else(|| panic!("{empty} must be an array, got:\n{stdout}"));
        assert!(
            arr.is_empty(),
            "self-diff {empty} must be empty, got:\n{stdout}"
        );
    }
    let matching = v
        .get("matching_count")
        .and_then(Value::as_u64)
        .expect("matching_count must be a u64");
    assert!(
        matching > 0,
        "self-diff must have matching tensors, got:\n{stdout}"
    );
    // No --limit and nothing to cut -> truncated must be omitted entirely.
    assert!(
        v.get("truncated").is_none(),
        "truncated must be absent without --limit, got:\n{stdout}"
    );
}

#[test]
fn diff_cached_dtypes_json_has_histograms() {
    let Some((repo_id, _filename)) = find_cached_safetensors_repo() else {
        eprintln!("SKIP: no cached safetensors repo found");
        return;
    };
    let (stdout, stderr, success) =
        run(hf_fm().args(["diff", &repo_id, &repo_id, "--cached", "--dtypes", "--json"]));
    assert!(success, "diff --dtypes --json should succeed: {stderr}");
    // REAL validation: the --dtypes variant adds a two-sided histogram object.
    let v = parse_json(&stdout);
    let hist = v
        .get("dtype_histograms")
        .and_then(Value::as_object)
        .expect("--dtypes --json must add a dtype_histograms object");
    assert!(
        hist.contains_key("a") && hist.contains_key("b"),
        "dtype_histograms must carry a and b sides, got:\n{stdout}"
    );
}

#[test]
fn diff_cached_collapse_json_is_additive() {
    // gpt-oss 20b/120b: the real scaled-sibling pair used for --collapse's
    // own live validation during implementation and documented in
    // README.md/docs/FAQ.md — deterministic across machines (network, not
    // --cached) unlike an arbitrary pair of whatever happens to be cached.
    // The exact counts below are live-verified against the real Hub state;
    // if the upstream repos ever change shape, this test is the tripwire.
    // Both repos keep a second copy of their weights in `original/`, which
    // their shard index does not name; until v0.14.3 diff read it too and
    // reported 408 only-B tensors in 31 patterns, 180 of those tensors and
    // 12 of those patterns being that copy's `block.{N}` names.
    let (stdout, stderr, success) = run(hf_fm().args([
        "diff",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "--collapse",
        "--json",
    ]));
    assert!(success, "diff --collapse --json should succeed: {stderr}");
    for note in [
        "Left out 1 file (12.82 GiB) not named by the shard index \
         in openai/gpt-oss-20b: original/model.safetensors\n",
        "Left out 7 files (60.77 GiB) not named by the shard index \
         in openai/gpt-oss-120b: original/model--00001-of-00007.safetensors, \
         original/model--00002-of-00007.safetensors, \
         original/model--00003-of-00007.safetensors and 4 more\n",
    ] {
        assert!(
            stderr.contains(note),
            "stderr must name the files the index leaves out, got:\n{stderr}"
        );
    }

    // REAL validation: `collapsed` is additive — the flat only_a/only_b/differ
    // arrays stay populated exactly as without --collapse, so existing `jq`
    // recipes against them keep working.
    let v = parse_json(&stdout);
    let flat_only_b = v
        .get("only_b")
        .and_then(Value::as_array)
        .expect("flat only_b array must still be present under --collapse");
    assert_eq!(
        flat_only_b.len(),
        228,
        "known only-B tensor count for this pair, got:\n{stdout}"
    );
    let collapsed = v
        .get("collapsed")
        .and_then(Value::as_object)
        .expect("--collapse --json must add a collapsed object");
    for section in ["only_a", "only_b", "differ"] {
        assert!(
            collapsed.contains_key(section),
            "collapsed must carry {section}, got:\n{stdout}"
        );
    }
    let collapsed_only_b = collapsed
        .get("only_b")
        .and_then(Value::as_array)
        .expect("collapsed.only_b must be an array");
    assert_eq!(
        collapsed_only_b.len(),
        19,
        "known only-B pattern count for this pair, got:\n{stdout}"
    );
    assert!(
        collapsed_only_b.iter().all(|row| row
            .get("pattern")
            .and_then(Value::as_str)
            .is_some_and(|p| p.starts_with("model.layers.{N}."))),
        "no pattern may come from the unindexed original/ copy, got:\n{stdout}"
    );
    // Every group row carries the expected shape.
    for row in collapsed_only_b {
        assert!(row.get("pattern").and_then(Value::as_str).is_some());
        assert!(row.get("tensors").and_then(Value::as_u64).is_some());
        assert!(row.get("bytes").and_then(Value::as_u64).is_some());
    }
}

#[test]
fn diff_cached_collapse_human_output_shows_patterns() {
    let (stdout, stderr, success) = run(hf_fm().args([
        "diff",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "--collapse",
    ]));
    assert!(success, "diff --collapse should succeed: {stderr}");
    // The footer line always names pattern counts per section, even when a
    // section is empty (e.g. "only-A: 0 tensors (0 patterns)").
    assert!(
        stdout.contains("patterns"),
        "collapse output should mention pattern grouping, got:\n{stdout}"
    );
    // Known collapsed pattern for this pair (a MoE expert-weight tensor
    // family), live-verified during implementation.
    assert!(
        stdout.contains("model.layers.{N}.mlp.experts"),
        "collapse output should show the known expert-weight pattern, got:\n{stdout}"
    );
}

// -----------------------------------------------------------------------
// Repo-level reads follow model.safetensors.index.json (v0.14.3)
// -----------------------------------------------------------------------

/// A `.safetensors` file holding one `F32` tensor named `name`.
fn safetensors_named(name: &str) -> Vec<u8> {
    let header = format!(r#"{{"{name}":{{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}}}"#);
    let mut file = u64::try_from(header.len())
        .expect("header length fits u64")
        .to_le_bytes()
        .to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&[0u8; 8]);
    file
}

/// Stages `test-org/twin-copy` in `hf_home`, laid out as `openai/gpt-oss-20b`
/// is: three root shards numbered from `00000`, which the shard index names,
/// and a second copy of the weights in `original/`, which it does not.
/// Returns the size of that copy.
fn stage_twin_copy_repo(hf_home: &std::path::Path) -> usize {
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    let repo = hf_home.join("hub").join("models--test-org--twin-copy");
    std::fs::create_dir_all(repo.join("refs")).expect("create refs dir");
    std::fs::write(repo.join("refs").join("main"), COMMIT).expect("write ref");
    let snapshot = repo.join("snapshots").join(COMMIT);
    std::fs::create_dir_all(snapshot.join("original")).expect("create snapshot dir");
    let shards = [
        "model-00000-of-00002.safetensors",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    let mut weight_map = Vec::new();
    for (i, shard) in shards.iter().enumerate() {
        std::fs::write(snapshot.join(shard), safetensors_named(&format!("t{i}")))
            .expect("write shard");
        weight_map.push(format!(r#""t{i}":"{shard}""#));
    }
    let original = safetensors_named("block.0.attn.qkv.weight");
    std::fs::write(
        snapshot.join("original").join("model.safetensors"),
        &original,
    )
    .expect("write original copy");
    std::fs::write(
        snapshot.join("model.safetensors.index.json"),
        format!(
            r#"{{"metadata":{{}},"weight_map":{{{}}}}}"#,
            weight_map.join(",")
        ),
    )
    .expect("write index");
    original.len()
}

#[test]
fn inspect_cached_repo_reads_only_the_indexed_shards() {
    // Until v0.14.3 the `original/` copy was read as a fourth shard, so
    // `--dtypes` counted 4 tensors and the copy's `block.0...` among them.
    let dir = temp_hf_home();
    let original = stage_twin_copy_repo(dir.path());
    let note = format!(
        "Left out 1 file ({original} B) not named by the shard index: \
         original/model.safetensors\n"
    );

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "inspect",
        "test-org/twin-copy",
        "--cached",
        "--dtypes",
    ]));
    assert!(
        success,
        "inspect --cached --dtypes should succeed: {stderr}"
    );
    assert!(
        stdout.contains("aggregated across 3 shards") && stdout.contains("3 tensors"),
        "only the three indexed shards are read, got:\n{stdout}"
    );
    assert_eq!(stderr, note, "stderr names the file left out");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "inspect",
        "test-org/twin-copy",
        "--cached",
        "--json",
    ]));
    assert!(success, "inspect --cached --json should succeed: {stderr}");
    assert!(
        !stdout.contains("original/") && !stdout.contains("block.0"),
        "the JSON leaves the original/ copy out, got:\n{stdout}"
    );
    parse_json(&stdout);
    assert_eq!(stderr, note, "the note stays on stderr under --json");
}

#[test]
fn diff_cached_repo_reads_only_the_indexed_shards() {
    let dir = temp_hf_home();
    let original = stage_twin_copy_repo(dir.path());

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "diff",
        "test-org/twin-copy",
        "test-org/twin-copy",
        "--cached",
        "--summary",
    ]));
    assert!(success, "diff --cached --summary should succeed: {stderr}");
    assert!(
        stdout.contains("A: 3 tensors | B: 3 tensors"),
        "each side counts the three indexed tensors, got:\n{stdout}"
    );
    let note = format!(
        "Left out 1 file ({original} B) not named by the shard index \
         in test-org/twin-copy: original/model.safetensors\n"
    );
    assert_eq!(stderr, format!("{note}{note}"), "one note per side");
}

/// Stages `test-org/pipe` in `hf_home`: a `diffusers` pipeline with one
/// component, its fp16 twin and a root single-file checkpoint. Returns the
/// snapshot directory.
fn stage_pipeline_repo(hf_home: &std::path::Path) -> std::path::PathBuf {
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    let repo = hf_home.join("hub").join("models--test-org--pipe");
    std::fs::create_dir_all(repo.join("refs")).expect("create refs dir");
    std::fs::write(repo.join("refs").join("main"), COMMIT).expect("write ref");
    let snapshot = repo.join("snapshots").join(COMMIT);
    std::fs::create_dir_all(snapshot.join("unet")).expect("create snapshot dir");
    let put = |path: std::path::PathBuf, bytes: &[u8]| {
        std::fs::write(path, bytes).expect("write file");
    };
    put(
        snapshot.join("model_index.json"),
        br#"{"_class_name":"P","unet":["diffusers","UNet2DConditionModel"]}"#,
    );
    put(
        snapshot.join("all_in_one.safetensors"),
        &safetensors_named("single"),
    );
    let unet = snapshot.join("unet");
    put(
        unet.join("diffusion_pytorch_model.safetensors"),
        &safetensors_named("plain"),
    );
    put(
        unet.join("diffusion_pytorch_model.fp16.safetensors"),
        &safetensors_named("half"),
    );
    snapshot
}

#[test]
fn inspect_cached_reads_a_pipeline_that_has_a_root_index_whole() {
    // The `nvidia/Cosmos3` layout: the root index names the transformer's
    // shard, and `vae/` is a component beside it.
    let dir = temp_hf_home();
    let snapshot = stage_pipeline_repo(dir.path());
    std::fs::write(
        snapshot.join("model_index.json"),
        br#"{"_class_name":"P","transformer":["diffusers","T"],"unet":["diffusers","U"]}"#,
    )
    .expect("write pipeline index");
    std::fs::write(
        snapshot.join("model-00001-of-00001.safetensors"),
        safetensors_named("root"),
    )
    .expect("write root shard");
    std::fs::write(
        snapshot.join("model.safetensors.index.json"),
        br#"{"weight_map":{"root":"model-00001-of-00001.safetensors"}}"#,
    )
    .expect("write root index");
    let (stdout, stderr, success) =
        run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["inspect", "test-org/pipe", "--cached"]));
    assert!(success, "inspect should succeed: {stderr}");
    assert!(
        stdout.contains("unet/diffusion_pytorch_model.safetensors")
            && stdout.contains("model-00001-of-00001.safetensors"),
        "both components should be read, got:\n{stdout}"
    );
}

#[test]
fn inspect_cached_pipeline_names_each_reason() {
    let dir = temp_hf_home();
    let snapshot = stage_pipeline_repo(dir.path());
    let inspect = || {
        run(hf_fm().env("HF_HOME", dir.path()).args([
            "inspect",
            "test-org/pipe",
            "--cached",
            "--dtypes",
        ]))
    };
    let (stdout, stderr, success) = inspect();
    assert!(success, "inspect should succeed: {stderr}");
    assert!(
        stdout.contains("aggregated across 1 shard") && stdout.contains("1 tensor"),
        "only the plain component is read, got:\n{stdout}"
    );
    let size = safetensors_named("half").len();
    let single = safetensors_named("single").len();
    assert_eq!(
        stderr,
        format!(
            "Left out 1 file ({size} B) holding another variant of the weights: \
             unet/diffusion_pytorch_model.fp16.safetensors\n\
             Left out 1 file ({single} B) not read by the pipeline in model_index.json: \
             all_in_one.safetensors\n"
        )
    );

    std::fs::write(snapshot.join("model_index.json"), "{").expect("break the index");
    let (_stdout, stderr, success) = inspect();
    assert!(
        success,
        "a malformed model_index.json is not fatal: {stderr}"
    );
    assert!(
        stderr.contains("Note: model_index.json could not be read"),
        "and it is said, got:\n{stderr}"
    );
}

#[test]
fn inspect_and_diff_read_the_variant_asked_for() {
    let dir = temp_hf_home();
    stage_pipeline_repo(dir.path());
    let hf = |args: &[&str]| run(hf_fm().env("HF_HOME", dir.path()).args(args));

    let (stdout, stderr, success) = hf(&[
        "inspect",
        "test-org/pipe",
        "--cached",
        "--variant",
        "fp16",
        "--json",
    ]);
    assert!(success, "inspect --variant should succeed: {stderr}");
    let names: Vec<String> = parse_json(&stdout)
        .as_array()
        .expect("an array of files")
        .iter()
        .map(|f| f[0].as_str().expect("a file name").to_owned())
        .collect();
    assert_eq!(names, ["unet/diffusion_pytorch_model.fp16.safetensors"]);

    let (_stdout, stderr, success) =
        hf(&["inspect", "test-org/pipe", "--cached", "--variant", "fp8"]);
    assert!(!success, "an unknown variant is refused");
    assert!(
        stderr.contains("variant \"fp8\" not found (the repository has fp16)"),
        "got:\n{stderr}"
    );

    // The same repo twice: its plain weights against its fp16 ones.
    let (stdout, stderr, success) = hf(&[
        "diff",
        "test-org/pipe",
        "test-org/pipe",
        "--cached",
        "--variant-b",
        "fp16",
        "--json",
    ]);
    assert!(success, "diff --variant-b should succeed: {stderr}");
    let diff = parse_json(&stdout);
    assert_eq!(
        diff.pointer("/only_a/0/name")
            .and_then(serde_json::Value::as_str),
        Some("plain")
    );
    assert_eq!(
        diff.pointer("/only_b/0/name")
            .and_then(serde_json::Value::as_str),
        Some("half")
    );
}

/// Stages a cached pipeline whose two text encoders use the same tensor
/// name, as `SDXL`'s do, beside a `unet` with its own.
fn stage_two_encoder_repo(hf_home: &std::path::Path, repo: &str) -> std::path::PathBuf {
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    let repo = hf_home
        .join("hub")
        .join(format!("models--test-org--{repo}"));
    std::fs::create_dir_all(repo.join("refs")).expect("create refs dir");
    std::fs::write(repo.join("refs").join("main"), COMMIT).expect("write ref");
    let snapshot = repo.join("snapshots").join(COMMIT);
    for (folder, file, tensor) in [
        ("text_encoder", "model.safetensors", "norm.weight"),
        ("text_encoder_2", "model.safetensors", "norm.weight"),
        ("unet", "diffusion_pytorch_model.safetensors", "conv.weight"),
    ] {
        std::fs::create_dir_all(snapshot.join(folder)).expect("create component dir");
        std::fs::write(snapshot.join(folder).join(file), safetensors_named(tensor))
            .expect("write weights");
    }
    std::fs::write(
        snapshot.join("model_index.json"),
        br#"{"_class_name":"P","text_encoder":["t","A"],"text_encoder_2":["t","B"],"unet":["d","U"]}"#,
    )
    .expect("write model index");
    snapshot
}

#[test]
fn components_sharing_a_tensor_name_are_all_counted() {
    let dir = temp_hf_home();
    stage_two_encoder_repo(dir.path(), "two");
    let other = stage_two_encoder_repo(dir.path(), "one");
    std::fs::remove_dir_all(other.join("text_encoder_2")).expect("drop the second encoder");
    let hf = |args: &[&str]| run(hf_fm().env("HF_HOME", dir.path()).args(args));

    let (stdout, stderr, success) = hf(&["inspect", "test-org/two", "--cached", "--tree"]);
    assert!(success, "inspect --tree should succeed: {stderr}");
    for expected in [
        "text_encoder/norm.weight",
        "text_encoder_2/norm.weight",
        " conv.weight",
        "3 tensors",
    ] {
        assert!(stdout.contains(expected), "no {expected:?} in:\n{stdout}");
    }

    // Names qualified because of `two` are qualified in `one` as well, so
    // the encoder they both have still matches.
    let (stdout, stderr, success) = hf(&["diff", "test-org/two", "test-org/one", "--cached"]);
    assert!(success, "diff should succeed: {stderr}");
    assert!(
        stdout
            .contains("A: 3 tensors | B: 2 tensors | only-A: 1 | only-B: 0 | differ: 0 | match: 2")
            && stdout.contains("text_encoder_2/norm.weight"),
        "got:\n{stdout}"
    );
}

#[test]
fn files_of_one_folder_sharing_a_tensor_name_are_reported() {
    let dir = temp_hf_home();
    let snapshot = stage_two_encoder_repo(dir.path(), "two");
    std::fs::remove_file(snapshot.join("model_index.json")).expect("make it a plain repo");
    for file in ["a.safetensors", "b.safetensors"] {
        std::fs::write(snapshot.join(file), safetensors_named("lora.weight"))
            .expect("write adapter");
    }
    let hf = |args: &[&str]| run(hf_fm().env("HF_HOME", dir.path()).args(args));

    let (stdout, _stderr, success) = hf(&["inspect", "test-org/two", "--cached", "--tree"]);
    assert!(success);
    assert!(
        stdout.contains("a.safetensors/lora.weight")
            && stdout.contains("b.safetensors/lora.weight")
            && stdout.contains("5 tensors"),
        "got:\n{stdout}"
    );

    let (stdout, stderr, success) = hf(&["diff", "test-org/two", "test-org/two", "--cached"]);
    assert!(success);
    assert!(stdout.contains("match: 4"), "got:\n{stdout}");
    assert!(
        stderr.contains("test-org/two has 1 tensor named like one in an earlier file"),
        "got:\n{stderr}"
    );
}

#[test]
fn json_objects_report_what_was_left_out() {
    let dir = temp_hf_home();
    stage_pipeline_repo(dir.path());
    let json = |args: &[&str]| {
        let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(args));
        assert!(success, "{args:?} should succeed: {stderr}");
        parse_json(&stdout)
    };
    let size = safetensors_named("half").len();
    let expected = serde_json::json!([
        {"filename": "all_in_one.safetensors", "size": safetensors_named("single").len(),
         "reason": "not_in_pipeline"},
        {"filename": "unet/diffusion_pytorch_model.fp16.safetensors", "size": size,
         "reason": "variant"},
    ]);
    for view in [&["--dtypes"][..], &["--tree"], &["--group-by", "unet"]] {
        let mut args = vec!["inspect", "test-org/pipe", "--cached", "--json"];
        args.extend_from_slice(view);
        assert_eq!(json(&args).get("left_out"), Some(&expected), "{view:?}");
    }
    let diff = json(&[
        "diff",
        "test-org/pipe",
        "test-org/pipe",
        "--cached",
        "--json",
    ]);
    for side in ["/left_out/a", "/left_out/b"] {
        assert_eq!(diff.pointer(side), Some(&expected), "{side}");
    }
    // The per-file array keeps its shape, and one file has nothing to leave out.
    assert!(json(&["inspect", "test-org/pipe", "--cached", "--json"]).is_array());
    let file = "unet/diffusion_pytorch_model.safetensors";
    let one = json(&[
        "inspect",
        "test-org/pipe",
        file,
        "--cached",
        "--dtypes",
        "--json",
    ]);
    assert_eq!(one.get("left_out"), None);
}

#[test]
fn download_variant_needs_the_safetensors_preset() {
    for args in [
        &["org/model", "--variant", "fp16", "--dry-run"][..],
        &[
            "org/model",
            "--variant",
            "fp16",
            "--preset",
            "gguf",
            "--dry-run",
        ],
    ] {
        let (_stdout, stderr, success) = run(hf_fm().args(args));
        assert!(!success, "{args:?} should be refused");
        assert!(stderr.contains("--preset"), "got:\n{stderr}");
    }
}

#[test]
fn inspect_variant_conflicts_with_a_file_name() {
    let (_stdout, stderr, success) = run(hf_fm().args([
        "inspect",
        "test-org/pipe",
        "model.safetensors",
        "--variant",
        "fp16",
    ]));
    assert!(!success, "a file name already says which file to read");
    assert!(stderr.contains("cannot be used with"), "got:\n{stderr}");
}

#[test]
fn diff_help_shows_limit_flag() {
    let (stdout, stderr, success) = run(hf_fm().args(["diff", "--help"]));
    assert!(success, "diff --help failed: {stderr}");
    assert!(
        stdout.contains("--limit"),
        "diff help should show --limit flag, got:\n{stdout}"
    );
}

/// Length of a JSON object's array field, or 0 when absent/not an array.
fn section_len(v: &Value, key: &str) -> usize {
    v.get(key).and_then(Value::as_array).map_or(0, Vec::len)
}

#[test]
fn diff_limit_json_truncates_sections() {
    let repos = find_all_cached_safetensors_repos();
    let (Some(repo_a), Some(repo_b)) = (repos.first(), repos.get(1)) else {
        eprintln!("SKIP: need at least 2 cached safetensors repos for diff --limit test");
        return;
    };
    // Discover the largest section from the unlimited diff so the cap is
    // guaranteed to bite (deterministic regardless of which repos are cached).
    let (full_out, _e, ok) = run(hf_fm().args([
        "diff",
        repo_a.as_str(),
        repo_b.as_str(),
        "--cached",
        "--json",
    ]));
    assert!(ok, "diff --json should succeed");
    let full = parse_json(&full_out);
    let max_section = ["only_a", "only_b", "differ"]
        .iter()
        .map(|k| section_len(&full, k))
        .max()
        .unwrap_or(0);
    if max_section < 2 {
        eprintln!("SKIP: diff too small to truncate (largest section {max_section})");
        return;
    }

    // Cap to 1: every section array is capped, and `truncated` reports the
    // true totals with shown == the capped array length.
    let (out, _e, ok) = run(hf_fm().args([
        "diff",
        repo_a.as_str(),
        repo_b.as_str(),
        "--cached",
        "--json",
        "--limit",
        "1",
    ]));
    assert!(ok, "diff --json --limit 1 should succeed");
    let v = parse_json(&out);
    let trunc = v
        .get("truncated")
        .and_then(Value::as_object)
        .expect("truncated must be present when a section is cut");
    for key in ["only_a", "only_b", "differ"] {
        assert!(
            section_len(&v, key) <= 1,
            "{key} array must be capped to 1, got:\n{out}"
        );
        let sec = trunc
            .get(key)
            .and_then(Value::as_object)
            .unwrap_or_else(|| panic!("truncated.{key} must be present, got:\n{out}"));
        let shown = usize::try_from(
            sec.get("shown")
                .and_then(Value::as_u64)
                .expect("shown must be a u64"),
        )
        .expect("shown fits usize");
        let total = usize::try_from(
            sec.get("total")
                .and_then(Value::as_u64)
                .expect("total must be a u64"),
        )
        .expect("total fits usize");
        assert!(shown <= total, "shown <= total for {key}, got:\n{out}");
        assert_eq!(
            shown,
            section_len(&v, key),
            "shown must equal the capped array length for {key}, got:\n{out}"
        );
        assert_eq!(
            total,
            section_len(&full, key),
            "total must equal the full section length for {key}, got:\n{out}"
        );
    }
}

#[test]
fn diff_limit_human_shows_note() {
    let repos = find_all_cached_safetensors_repos();
    let (Some(repo_a), Some(repo_b)) = (repos.first(), repos.get(1)) else {
        eprintln!("SKIP: need at least 2 cached safetensors repos for diff --limit test");
        return;
    };
    let (full_out, _e, ok) = run(hf_fm().args([
        "diff",
        repo_a.as_str(),
        repo_b.as_str(),
        "--cached",
        "--json",
    ]));
    assert!(ok, "diff --json should succeed");
    let full = parse_json(&full_out);
    let max_section = ["only_a", "only_b", "differ"]
        .iter()
        .map(|k| section_len(&full, k))
        .max()
        .unwrap_or(0);
    if max_section < 2 {
        eprintln!("SKIP: diff too small to truncate (largest section {max_section})");
        return;
    }

    let (out, _e, ok) = run(hf_fm().args([
        "diff",
        repo_a.as_str(),
        repo_b.as_str(),
        "--cached",
        "--limit",
        "1",
    ]));
    assert!(ok, "diff --limit 1 should succeed");
    assert!(
        out.contains("(limit 1)"),
        "human output must show the per-section limit note, got:\n{out}"
    );
}

// -----------------------------------------------------------------------
// diff-config subcommand
// -----------------------------------------------------------------------

#[test]
fn help_shows_diff_config_subcommand() {
    let (stdout, _stderr, success) = run(hf_fm().arg("--help"));
    assert!(success, "help should succeed");
    assert!(
        stdout.contains("diff-config"),
        "help should mention diff-config subcommand, got:\n{stdout}"
    );
}

#[test]
fn diff_config_json_shape_and_differing_count() {
    // The gpt-oss 20b/120b scaled-sibling pair (also used by diff --dtypes'
    // own tests): both are real model repos with a config.json, and their
    // differing layer counts (24 vs 36) give a reliable, known-differing field.
    let (stdout, stderr, success) = run(hf_fm().args([
        "diff-config",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "--json",
    ]));
    assert!(success, "diff-config --json should succeed: {stderr}");
    let v = parse_json(&stdout);
    assert_eq!(
        v.get("repo_a").and_then(Value::as_str),
        Some("openai/gpt-oss-20b"),
        "repo_a must echo the input, got:\n{stdout}"
    );
    assert_eq!(
        v.get("repo_b").and_then(Value::as_str),
        Some("openai/gpt-oss-120b"),
        "repo_b must echo the input, got:\n{stdout}"
    );
    let fields = v
        .get("fields")
        .and_then(Value::as_array)
        .expect("fields must be an array");
    // Every ModelConfig field gets a row, --json is always complete regardless of --all.
    assert!(
        fields.len() >= 20,
        "fields should cover every ModelConfig field, got {} in:\n{stdout}",
        fields.len()
    );
    let differing_count = v
        .get("differing_count")
        .and_then(Value::as_u64)
        .expect("differing_count must be a u64");
    assert!(
        differing_count > 0,
        "gpt-oss-20b vs gpt-oss-120b must differ in at least num_hidden_layers, got:\n{stdout}"
    );
    // REAL validation: differing_count must match the actual number of
    // differs:true rows, not just be a plausible positive number.
    let actual_differing = fields
        .iter()
        .filter(|f| f.get("differs").and_then(Value::as_bool) == Some(true))
        .count();
    assert_eq!(
        differing_count,
        u64::try_from(actual_differing).expect("field count fits in u64"),
        "differing_count must match the number of differs:true rows, got:\n{stdout}"
    );
    // num_hidden_layers is a known-differing field for this pair (24 vs 36).
    let layers_row = fields
        .iter()
        .find(|f| f.get("field").and_then(Value::as_str) == Some("num_hidden_layers"))
        .expect("num_hidden_layers row present");
    assert_eq!(
        layers_row.get("differs").and_then(Value::as_bool),
        Some(true)
    );
}

#[test]
fn diff_config_human_output_shows_differing_count() {
    let (stdout, stderr, success) =
        run(hf_fm().args(["diff-config", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]));
    assert!(success, "diff-config should succeed: {stderr}");
    assert!(
        stdout.contains("fields differ"),
        "human output should report a differing-field count, got:\n{stdout}"
    );
}

#[test]
fn diff_config_all_shows_matching_fields_too() {
    let (default_out, _e1, ok1) =
        run(hf_fm().args(["diff-config", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]));
    assert!(ok1, "diff-config should succeed");
    let (all_out, _e2, ok2) = run(hf_fm().args([
        "diff-config",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "--all",
    ]));
    assert!(ok2, "diff-config --all should succeed");
    // --all shows every field, so its table has at least as many lines as
    // the default differences-only view — and the matching-only field
    // model_type (present on both, "gpt_oss") should appear under --all but
    // not necessarily under the default view.
    assert!(
        all_out.len() >= default_out.len(),
        "diff-config --all output should be at least as long as the default view"
    );
    assert!(
        all_out.contains("model_type"),
        "diff-config --all should list matching fields like model_type, got:\n{all_out}"
    );
}

#[test]
fn diff_config_missing_config_json_reports_hint() {
    // A real repo with no config.json (a features/sidecar repo, not a model).
    let (stdout, stderr, success) = run(hf_fm().args([
        "diff-config",
        "bluelightai/clt-qwen3-1.7b-base-20k",
        "openai/gpt-oss-20b",
    ]));
    assert!(
        success,
        "diff-config on a repo with no config.json should still exit 0: {stderr}"
    );
    assert!(
        stdout.contains("No config.json found"),
        "should report the missing config.json, got:\n{stdout}"
    );
}

#[test]
fn diff_config_json_on_missing_config_is_valid_json() {
    // REAL validation: a missing config.json under --json must still emit
    // valid, parseable JSON (not the plain-text hint), or a script piping
    // through `| jq` breaks despite the process exiting 0.
    let (stdout, stderr, success) = run(hf_fm().args([
        "diff-config",
        "bluelightai/clt-qwen3-1.7b-base-20k",
        "openai/gpt-oss-20b",
        "--json",
    ]));
    assert!(
        success,
        "diff-config --json on a repo with no config.json should still exit 0: {stderr}"
    );
    let v = parse_json(&stdout);
    let missing = v
        .get("missing")
        .and_then(Value::as_array)
        .expect("missing must be a JSON array");
    assert_eq!(
        missing,
        &vec![Value::String(
            "bluelightai/clt-qwen3-1.7b-base-20k".to_owned()
        )],
        "missing should name exactly the repo with no config.json, got:\n{stdout}"
    );
    assert_eq!(
        v.get("fields").and_then(Value::as_array).map(Vec::len),
        Some(0),
        "fields must be empty when a side is missing, got:\n{stdout}"
    );
    assert_eq!(
        v.get("differing_count").and_then(Value::as_u64),
        Some(0),
        "differing_count must be 0 when a side is missing, got:\n{stdout}"
    );
}

#[test]
fn diff_config_both_sides_missing_reports_both() {
    // REAL validation: when both repos lack config.json, both must be
    // named -- not just the first, which would leave the user fixing A
    // only to hit the identical message for B on the next run.
    let (stdout, stderr, success) = run(hf_fm().args([
        "diff-config",
        "bluelightai/clt-qwen3-1.7b-base-20k",
        "bluelightai/clt-qwen3-0.6b-base-20k",
    ]));
    assert!(success, "should still exit 0: {stderr}");
    assert!(
        stdout.contains("bluelightai/clt-qwen3-1.7b-base-20k"),
        "should name the first missing repo, got:\n{stdout}"
    );
    assert!(
        stdout.contains("bluelightai/clt-qwen3-0.6b-base-20k"),
        "should also name the second missing repo, got:\n{stdout}"
    );
}

#[test]
fn diff_config_nonexistent_repo_fails_instead_of_reporting_missing_config() {
    // REAL validation: a real fetch failure (here, a nonexistent repo) must
    // propagate as an error, not get misreported as the generic "no
    // config.json found -- not every repo ships one" hint, which would be
    // actively misleading (the repo doesn't exist at all, it isn't just
    // missing a config.json).
    let (stdout, stderr, success) = run(hf_fm().args([
        "diff-config",
        "totally-nonexistent-org/totally-nonexistent-repo-xyz",
        "openai/gpt-oss-20b",
    ]));
    assert!(
        !success,
        "diff-config on a nonexistent repo must fail, got stdout:\n{stdout}"
    );
    assert!(
        !stdout.contains("No config.json found"),
        "a fetch failure must not be reported as a missing config.json, got:\n{stdout}"
    );
    assert!(!stderr.is_empty(), "a failure must report an error message");
}

#[test]
fn diff_config_cached_miss_mentions_not_cached_in_hint() {
    // REAL validation: under --cached, the hint must acknowledge the
    // ambiguity (genuinely no config vs. simply not downloaded yet) rather
    // than flatly asserting the repo has no config.json. Uses an isolated,
    // guaranteed-empty HF_HOME rather than relying on the ambient machine's
    // cache state (which repo's config.json happens to be cached varies by
    // machine and by what earlier tests downloaded).
    let (_dir, stdout, stderr, success) = run_isolated(hf_fm().args([
        "diff-config",
        "RedHatAI/Llama-3.2-1B-Instruct-FP8",
        "casperhansen/llama-3.2-1b-instruct-awq",
        "--cached",
    ]));
    assert!(
        success,
        "diff-config --cached miss should still exit 0: {stderr}"
    );
    assert!(
        stdout.contains("No config.json found"),
        "should report the missing config.json, got:\n{stdout}"
    );
    assert!(
        stdout.contains("--cached"),
        "the --cached hint should mention retrying without --cached, got:\n{stdout}"
    );
}

#[test]
fn info_json_output() {
    let (stdout, stderr, success) = run(hf_fm().args(["info", "julien-c/dummy-unknown", "--json"]));
    assert!(success, "info --json should succeed: {stderr}");
    // REAL validation: InfoResult schema.
    let v = parse_json(&stdout);
    assert_eq!(
        v.get("repo_id").and_then(Value::as_str),
        Some("julien-c/dummy-unknown"),
        "info json must echo repo_id, got:\n{stdout}"
    );
    assert!(
        v.get("tags").and_then(Value::as_array).is_some(),
        "info json needs a tags array, got:\n{stdout}"
    );
    assert!(
        v.get("languages").and_then(Value::as_array).is_some(),
        "info json needs a languages array, got:\n{stdout}"
    );
    assert!(
        v.get("gated").and_then(Value::as_str).is_some(),
        "info json needs a gated string, got:\n{stdout}"
    );
}

// -----------------------------------------------------------------------
// quants / --fits
// -----------------------------------------------------------------------

/// Parses the request count out of `Source:   remote (N range requests, …)`.
fn remote_request_count(stdout: &str) -> Option<u32> {
    let line = stdout
        .lines()
        .find(|l| l.trim_start().starts_with("Source:"))?;
    line.split("remote (")
        .nth(1)?
        .split(' ')
        .next()?
        .parse()
        .ok()
}

#[test]
fn inspect_remote_gguf_with_a_large_tokenizer_takes_a_few_requests() {
    // Real-life check of growing read-ahead (v0.12.3). gpt-oss-20b's GGUF
    // has the largest header measured, 12.4 MiB, nearly all of it tokenizer
    // arrays; before v0.12.3 it took 201 of the 256 allowed range requests
    // (and 74 s), one per 64 KiB buffer refill. Live, like the other remote
    // inspect tests, with an isolated HF_HOME so the file cannot come from a
    // local cache.
    let (_dir, stdout, stderr, success) = run_isolated(hf_fm().args([
        "inspect",
        "ggml-org/gpt-oss-20b-GGUF",
        "gpt-oss-20b-MXFP4.gguf",
        "--limit",
        "1",
    ]));
    assert!(success, "remote GGUF inspect should succeed: {stderr}");
    let requests = remote_request_count(&stdout).unwrap_or_else(|| {
        panic!(
            "expected a remote Source line, got:
{stdout}"
        )
    });
    assert!(
        requests <= 40,
        "expected about 20 range requests, got {requests}:
{stdout}"
    );
}

#[test]
fn inspect_cache_headers_second_call_hits_the_cache() {
    // Isolated HF_HOME: a real repo directory gets created here solely by
    // the header-cache write (never downloaded), and we want a clean slate
    // to assert the first call is a genuine miss.
    let dir = temp_hf_home();
    let (stdout1, stderr1, success1) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "inspect",
        "hf-internal-testing/tiny-random-gpt2",
        "model.safetensors",
        "--cache-headers",
    ]));
    assert!(
        success1,
        "first --cache-headers call should succeed: {stderr1}"
    );
    assert!(
        stdout1.contains("Source:   remote ("),
        "first call should be a genuine remote fetch, got:\n{stdout1}"
    );

    let (stdout2, stderr2, success2) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "inspect",
        "hf-internal-testing/tiny-random-gpt2",
        "model.safetensors",
        "--cache-headers",
    ]));
    assert!(
        success2,
        "second --cache-headers call should succeed: {stderr2}"
    );
    assert!(
        stdout2.contains("Source:   cached header (age:"),
        "second call should hit the header cache, got:\n{stdout2}"
    );
    // The tensor table itself must be identical whether cached or not.
    assert!(stdout2.contains("transformer.wte.weight"));
}

#[test]
fn inspect_cache_headers_prefers_an_already_locally_cached_file() {
    // Regression test: every `inspect_*` entry point prefers a file already
    // in the local hf-hub cache over the network, and `--cache-headers`
    // must not be the one path that loses that shortcut just because its
    // cache-miss branch needs an already-open reader to probe the etag —
    // this is the FIRST-ever `--cache-headers` call for this file, so the
    // header cache itself is guaranteed to miss.
    let dir = temp_hf_home();
    let (_stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "download-file",
        "hf-internal-testing/tiny-random-gpt2",
        "model.safetensors",
    ]));
    assert!(success, "seeding the local cache should succeed: {stderr}");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "inspect",
        "hf-internal-testing/tiny-random-gpt2",
        "model.safetensors",
        "--cache-headers",
    ]));
    assert!(success, "--cache-headers inspect should succeed: {stderr}");
    assert!(
        stdout.contains("Source:   cached"),
        "an already-locally-cached file must short-circuit to the local cache, got:\n{stdout}"
    );
    assert!(
        !stdout.contains("Source:   remote"),
        "must not fall through to a remote fetch when the file is locally cached, got:\n{stdout}"
    );

    // The local-cache short-circuit must happen before the header-cache
    // sidecar is ever touched — no directory should be created for it.
    let sidecar_dir = dir
        .path()
        .join("hub")
        .join("models--hf-internal-testing--tiny-random-gpt2")
        .join(".hf-fm-header-cache");
    assert!(
        !sidecar_dir.exists(),
        "must not create a header-cache sidecar when the local cache already answers the request"
    );
}

#[test]
fn inspect_without_cache_headers_never_creates_the_sidecar_dir() {
    let dir = temp_hf_home();
    let (_stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "inspect",
        "hf-internal-testing/tiny-random-gpt2",
        "model.safetensors",
    ]));
    assert!(success, "plain remote inspect should succeed: {stderr}");

    // No repo directory at all should have been created — a plain remote
    // inspect never touches local disk without --cache-headers.
    let hub_dir = dir.path().join("hub");
    let has_repo_dir =
        std::fs::read_dir(&hub_dir).is_ok_and(|mut entries| entries.next().is_some());
    assert!(
        !has_repo_dir,
        "plain inspect must not create any cache directory, found entries under {}",
        hub_dir.display()
    );
}

#[test]
fn cache_headers_only_repo_is_listed_by_du_and_status_with_its_bytes() {
    // A repo whose directory exists solely because of a --cache-headers
    // sidecar (no snapshots, no partial download) holds real bytes, which
    // `du` counts as everything in the repo directory does. So `du` lists
    // it, at the sidecar's size, and so does `status`: until v0.12.2 `du`
    // hid it and counted nothing, leaving the sidecar invisible. A second
    // inspect hits the cache, and its `Source:` line reports the requests
    // the etag check still made.
    let dir = temp_hf_home();
    let args = [
        "inspect",
        "hf-internal-testing/tiny-random-gpt2",
        "model.safetensors",
        "--cache-headers",
    ];
    let (_stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(args));
    assert!(success, "--cache-headers call should succeed: {stderr}");

    let sidecar = dir
        .path()
        .join("hub")
        .join("models--hf-internal-testing--tiny-random-gpt2")
        .join(".hf-fm-header-cache");
    let sidecar_bytes: u64 = std::fs::read_dir(&sidecar)
        .expect("read sidecar dir")
        .map(|e| e.expect("dir entry").metadata().expect("metadata").len())
        .sum();
    assert!(sidecar_bytes > 0, "the sidecar should hold an entry");

    let (du_stdout, du_stderr, du_success) =
        run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--json"]));
    assert!(du_success, "du --json should succeed: {du_stderr}");
    let v = parse_json(&du_stdout);
    let size = v
        .get("repos")
        .and_then(Value::as_array)
        .and_then(|repos| {
            repos.iter().find(|r| {
                r.get("repo_id").and_then(Value::as_str)
                    == Some("hf-internal-testing/tiny-random-gpt2")
            })
        })
        .and_then(|r| r.get("size"))
        .and_then(Value::as_u64);
    assert_eq!(
        size,
        Some(sidecar_bytes),
        "du should list the repo at its sidecar's bytes, got:\n{du_stdout}"
    );

    let (status_stdout, status_stderr, status_success) =
        run(hf_fm().env("HF_HOME", dir.path()).arg("status"));
    assert!(status_success, "status should succeed: {status_stderr}");
    assert!(
        status_stdout.contains("tiny-random-gpt2"),
        "status should list the repo too, got:\n{status_stdout}"
    );

    // An immediate repeat is inside the trust window: the entry is used
    // with no request at all.
    let (hit_stdout, hit_stderr, hit_success) = run(hf_fm().env("HF_HOME", dir.path()).args(args));
    assert!(hit_success, "the repeat call should succeed: {hit_stderr}");
    assert!(
        hit_stdout.contains("Source:   cached header (age: ")
            && hit_stdout.contains(", not rechecked)"),
        "a hit inside the window should make no request, got:\n{hit_stdout}"
    );

    // Past the window, the etag probe confirms the entry first, and the
    // confirmed entry is trusted for another window.
    let entries: Vec<std::path::PathBuf> = std::fs::read_dir(&sidecar)
        .expect("read sidecar dir")
        .map(|e| e.expect("dir entry").path())
        .collect();
    assert_eq!(entries.len(), 1, "one entry after a miss and a hit");
    let Some(current) = entries.first() else {
        panic!("no header cache entry");
    };
    let mut entry: Value =
        serde_json::from_str(&std::fs::read_to_string(current).expect("read entry"))
            .expect("parse entry");
    age_header_cache_entry(&mut entry, 2 * 3600);
    std::fs::write(current, entry.to_string()).expect("write aged entry");
    let (probed_stdout, probed_stderr, probed_success) =
        run(hf_fm().env("HF_HOME", dir.path()).args(args));
    assert!(
        probed_success,
        "the probed call should succeed: {probed_stderr}"
    );
    assert!(
        probed_stdout.contains(" to check it is current)"),
        "a hit past the window should report the etag check, got:\n{probed_stdout}"
    );
    let (again_stdout, again_stderr, again_success) =
        run(hf_fm().env("HF_HOME", dir.path()).args(args));
    assert!(
        again_success,
        "the next call should succeed: {again_stderr}"
    );
    assert!(
        again_stdout.contains(", not rechecked)"),
        "a confirmed entry should be trusted again, got:\n{again_stdout}"
    );

    // Pruning: plant an older etag of the same file and revision, aged past
    // the window so it is not simply trusted, remove the current entry to
    // force a miss, and inspect again. Saving the fresh entry must remove
    // the superseded one.
    let mut old: Value =
        serde_json::from_str(&std::fs::read_to_string(current).expect("read entry"))
            .expect("parse entry");
    let Some(etag) = old.get_mut("etag") else {
        panic!("the entry should carry an etag");
    };
    *etag = Value::from("superseded");
    age_header_cache_entry(&mut old, 2 * 3600);
    let old_path = sidecar.join("model.safetensors.superseded.json");
    std::fs::write(&old_path, old.to_string()).expect("write superseded entry");
    std::fs::remove_file(current).expect("remove current entry");

    let (_stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(args));
    assert!(
        success,
        "the call after the forced miss should succeed: {stderr}"
    );
    assert!(
        !old_path.exists(),
        "saving the fresh entry should remove the superseded one"
    );
    assert!(current.exists(), "the fresh entry should be saved");
}

/// Moves a header-cache entry's `cached_at` back by `secs`, so it falls
/// outside the trust window.
fn age_header_cache_entry(entry: &mut Value, secs: u64) {
    let Some(stamp) = entry
        .get_mut("cached_at")
        .and_then(|c| c.get_mut("secs_since_epoch"))
    else {
        panic!("the entry should carry cached_at.secs_since_epoch, got {entry}");
    };
    let Some(now) = stamp.as_u64() else {
        panic!("secs_since_epoch should be a u64, got {stamp}");
    };
    *stamp = Value::from(now - secs);
}

#[test]
fn du_and_du_tree_show_range_for_locally_cached_quant_alternatives() {
    // Synthetic cache fixture (no network): two mutually-exclusive .gguf
    // "quant" files of different sizes, staged directly into an isolated
    // HF_HOME's cache layout. Regression pin for the whole-cache `du` and
    // `du --tree` views, which previously kept summing these instead of
    // showing a range the way `du <repo>` and `list-files` already do.
    let dir = temp_hf_home();
    let snapshot_dir = dir
        .path()
        .join("hub")
        .join("models--test-org--multi-quant-repo")
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(&snapshot_dir).expect("create synthetic snapshot dir");
    std::fs::write(snapshot_dir.join("model-Q4_K_M.gguf"), vec![0u8; 4_000])
        .expect("write small quant fixture");
    std::fs::write(snapshot_dir.join("model-Q8_0.gguf"), vec![0u8; 8_000])
        .expect("write large quant fixture");

    let (du_stdout, du_stderr, du_success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(du_success, "du should succeed: {du_stderr}");
    assert!(
        du_stdout.contains(" to ") && du_stdout.contains("mutually"),
        "du should show a size range for the quant-alternatives repo, got:\n{du_stdout}"
    );

    let (tree_stdout, tree_stderr, tree_success) =
        run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--tree"]));
    assert!(tree_success, "du --tree should succeed: {tree_stderr}");
    assert!(
        tree_stdout.contains(" to ") && tree_stdout.contains("mutually"),
        "du --tree should show a size range for the quant-alternatives repo, got:\n{tree_stdout}"
    );
}

/// Stages one file in an isolated `HF_HOME`'s cache the way a writer that
/// cannot create symlinks stores it, which is how every file `hf-hub` writes
/// on Windows ends up: the bytes under `blobs/<etag>`, plus a full *copy* of
/// them at `snapshots/<commit>/<filename>`.
fn stage_blob_and_copy(
    hf_home: &std::path::Path,
    repo_folder: &str,
    etag: &str,
    filename: &str,
    bytes: usize,
) {
    let repo = hf_home.join("hub").join(repo_folder);
    let blobs = repo.join("blobs");
    let snapshot = repo
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(&blobs).expect("create blobs dir");
    std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
    std::fs::write(blobs.join(etag), vec![0u8; bytes]).expect("write blob");
    std::fs::copy(blobs.join(etag), snapshot.join(filename)).expect("copy blob into snapshot");
}

/// Runs `du <repo> --json` and `du --json` against `hf_home`, returning
/// `(total_bytes, listed_bytes, whole_cache_size)` for `repo_id`.
fn du_repo_figures(hf_home: &std::path::Path, repo_id: &str) -> (u64, u64, u64) {
    let (out, err, ok) = run(hf_fm()
        .env("HF_HOME", hf_home)
        .args(["du", repo_id, "--json"]));
    assert!(ok, "du <repo> --json should succeed: {err}");
    let v = parse_json(&out);
    let total = v
        .get("total_bytes")
        .and_then(Value::as_u64)
        .expect("total_bytes u64");
    let listed = v
        .get("listed_bytes")
        .and_then(Value::as_u64)
        .expect("listed_bytes u64");

    let (all_out, all_err, all_ok) = run(hf_fm().env("HF_HOME", hf_home).args(["du", "--json"]));
    assert!(all_ok, "du --json should succeed: {all_err}");
    let all = parse_json(&all_out);
    let size = all
        .get("repos")
        .and_then(Value::as_array)
        .expect("repos array")
        .iter()
        .find(|r| r.get("repo_id").and_then(Value::as_str) == Some(repo_id))
        .and_then(|r| r.get("size"))
        .and_then(Value::as_u64)
        .expect("repo present in whole-cache du --json");
    (total, listed, size)
}

#[test]
fn du_repo_counts_a_blob_and_its_snapshot_copy() {
    // Issue #16's own reproduction in miniature: one file stored twice, as a
    // blob and a snapshot copy. `du <repo>` must report the bytes on disk,
    // name the listing's sum separately, and agree with the whole-cache `du`
    // for the same repo. Before v0.12.2 its total was the listing's sum, so
    // it printed half of what the directory held.
    let dir = temp_hf_home();
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--dup-repo",
        "e1",
        "model.bin",
        3072,
    );

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/dup-repo"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(
        lines.windows(2).any(|w| w
            == [
                "  3.0 KiB  listed above (1 file)",
                "  6.0 KiB  total on disk"
            ]),
        "the listing's sum and the bytes on disk, each at its own width, got:\n{stdout}"
    );
    assert!(
        stdout.contains(
            "duplicated copies 3.0 KiB \u{b7} orphan blobs 0 B \u{b7} partial downloads 0 B \u{b7} bookkeeping 0 B"
        ),
        "the gap is attributed in figures: the blob's bytes are the copies, got:\n{stdout}"
    );
    assert!(
        stdout.lines().any(|l| l == "    1  3.0 KiB  model.bin"),
        "the SIZE column should be as wide as its widest cell, got:\n{stdout}"
    );

    let (total, listed, whole_cache) = du_repo_figures(dir.path(), "test-org/dup-repo");
    assert_eq!(total, 6144, "total_bytes is bytes on disk: blob + copy");
    assert_eq!(listed, 3072, "listed_bytes is the sum of the listing");
    assert_eq!(
        total, whole_cache,
        "du <repo> and du must agree on the repo's bytes on disk"
    );
}

#[cfg(unix)]
#[test]
fn du_repo_with_a_symlinked_pointer_keeps_its_single_total_line() {
    // The usual Unix layout: the bytes exist once, so listing and disk agree,
    // and `du <repo>` keeps its single `total` line, with no second figure.
    let dir = temp_hf_home();
    let repo = dir.path().join("hub").join("models--test-org--link-repo");
    let blobs = repo.join("blobs");
    let snapshot = repo
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(&blobs).expect("create blobs dir");
    std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
    std::fs::write(blobs.join("e1"), vec![0u8; 3072]).expect("write blob");
    std::os::unix::fs::symlink("../../blobs/e1", snapshot.join("model.bin"))
        .expect("symlink pointer");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/link-repo"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    assert!(
        stdout.contains("3.0 KiB  total (1 file)"),
        "one figure, in the single-total form, got:\n{stdout}"
    );
    assert!(
        !stdout.contains("total on disk"),
        "no second line when listing and disk agree, got:\n{stdout}"
    );

    let (total, listed, whole_cache) = du_repo_figures(dir.path(), "test-org/link-repo");
    assert_eq!((total, listed, whole_cache), (3072, 3072, 3072));
}

#[cfg(unix)]
#[test]
fn du_repo_with_two_revisions_sharing_a_blob_says_so() {
    // Two cached revisions whose pointers are symlinks to one blob: the
    // listing names the file twice, but its bytes are on disk once, so the
    // listing exceeds the total, and the note must say why rather than
    // claim that `blobs/` holds more.
    let dir = temp_hf_home();
    let repo = dir.path().join("hub").join("models--test-org--rev-repo");
    let blobs = repo.join("blobs");
    std::fs::create_dir_all(&blobs).expect("create blobs dir");
    std::fs::write(blobs.join("e1"), vec![0u8; 3072]).expect("write blob");
    for commit in [
        "aaaa000000000000000000000000000000000000",
        "bbbb000000000000000000000000000000000000",
    ] {
        let snapshot = repo.join("snapshots").join(commit);
        std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
        std::os::unix::fs::symlink("../../blobs/e1", snapshot.join("model.bin"))
            .expect("symlink pointer");
    }

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/rev-repo"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(
        lines.windows(2).any(|w| w
            == [
                "  6.0 KiB  listed above (2 files)",
                "  3.0 KiB  total on disk"
            ]),
        "both figures should be shown, got:\n{stdout}"
    );
    assert!(
        stdout.contains("share their bytes on disk"),
        "the note should explain the shared blob, got:\n{stdout}"
    );
    assert!(
        !stdout.contains("holds more on disk"),
        "the repo does not hold more on disk here, got:\n{stdout}"
    );

    let (total, listed, whole_cache) = du_repo_figures(dir.path(), "test-org/rev-repo");
    assert_eq!((total, listed, whole_cache), (3072, 6144, 3072));
}

#[test]
fn du_repo_with_a_partial_download_names_it_in_the_note() {
    // An unfinished download's temp blob sits in `blobs/`, counted at its
    // full preallocated length on every platform, symlinked caches included,
    // so the note must name it rather than point only at Windows copies.
    let dir = temp_hf_home();
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--partial-repo",
        "e1",
        "config.json",
        1024,
    );
    let blobs = dir
        .path()
        .join("hub")
        .join("models--test-org--partial-repo")
        .join("blobs");
    std::fs::write(blobs.join("e2.chunked.part"), vec![0u8; 8192]).expect("write temp blob");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/partial-repo"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    assert!(
        stdout.contains("1.0 KiB  listed above (1 file)"),
        "the temp blob is not a listed file, got:\n{stdout}"
    );
    assert!(
        stdout.contains("10.0 KiB  total on disk"),
        "but it is bytes on disk, got:\n{stdout}"
    );
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(
        lines.windows(2).any(|w| w
            == [
                "   1.0 KiB  listed above (1 file)",
                "  10.0 KiB  total on disk"
            ]),
        "the two figures should right-align to the wider one, got:\n{stdout}"
    );
    assert!(
        stdout.contains(
            "duplicated copies 1.0 KiB \u{b7} orphan blobs 0 B \u{b7} partial downloads 8.0 KiB \u{b7} bookkeeping 0 B"
        ),
        "the figures should name the partial download's bytes, got:\n{stdout}"
    );
    assert!(
        stdout.contains("partial downloads — run `hf-fm status test-org/partial-repo`"),
        "the partial hint should follow, got:\n{stdout}"
    );

    let (total, listed, whole_cache) = du_repo_figures(dir.path(), "test-org/partial-repo");
    assert_eq!((total, listed, whole_cache), (10240, 1024, 10240));
}

#[test]
fn du_repo_with_only_blobs_reports_their_bytes() {
    // Blobs with no snapshot entry (an interrupted download): nothing to
    // list, but real bytes that `cache delete` would free.
    let dir = temp_hf_home();
    let blobs = dir
        .path()
        .join("hub")
        .join("models--test-org--orphan-blobs")
        .join("blobs");
    std::fs::create_dir_all(&blobs).expect("create blobs dir");
    std::fs::write(blobs.join("e1"), vec![0u8; 3072]).expect("write blob");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/orphan-blobs"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    assert!(
        stdout.contains(
            "No snapshot files found for test-org/orphan-blobs, but its directory holds 3.0 KiB on disk."
        ),
        "the blob bytes should be reported, got:\n{stdout}"
    );

    let (total, listed, whole_cache) = du_repo_figures(dir.path(), "test-org/orphan-blobs");
    assert_eq!((total, listed, whole_cache), (3072, 0, 3072));
}

#[test]
fn du_repo_with_quant_alternatives_states_its_bytes_on_disk() {
    // The range replaces the listing's sum, but the bytes on disk are real
    // and must still be stated: 2 x (4 KiB + 8 KiB), blob plus copy each.
    let dir = temp_hf_home();
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--quant-dup",
        "e1",
        "model-Q4_K_M.gguf",
        4096,
    );
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--quant-dup",
        "e2",
        "model-Q8_0.gguf",
        8192,
    );

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/quant-dup"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    assert!(
        stdout.contains("4.0 KiB to 8.0 KiB") && stdout.contains("mutually exclusive quants"),
        "the quant range should still be shown, got:\n{stdout}"
    );
    assert!(
        stdout.lines().any(|l| l == "  24.0 KiB  total on disk"),
        "the bytes on disk should be stated under the range, got:\n{stdout}"
    );
    assert!(
        stdout.contains("duplicated copies 12.0 KiB \u{b7} orphan blobs 0 B"),
        "the range hides the listing's sum, not the gap, got:\n{stdout}"
    );
}

#[test]
fn du_repo_with_one_copy_of_each_file_prints_a_single_total() {
    // A snapshot file with no blob behind it holds its bytes once, so the
    // listing and the bytes on disk agree: one total line, no note. Every
    // line of the table is pinned, so a fixed width would show.
    let dir = temp_hf_home();
    let snapshot = dir
        .path()
        .join("hub")
        .join("models--test-org--single-repo")
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
    std::fs::write(snapshot.join("model.bin"), vec![0u8; 3072]).expect("write file");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/single-repo"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    // 3 (#) + 2 + 7 ("3.0 KiB") + 2 + 9 ("model.bin")
    let rule = format!("  {}", "\u{2500}".repeat(3 + 2 + 7 + 2 + 9));
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(
        lines.windows(4).any(|w| w
            == [
                "    #     SIZE  FILE",
                "    1  3.0 KiB  model.bin",
                rule.as_str(),
                "  3.0 KiB  total (1 file)"
            ]),
        "header, row, rule and total should all be sized from the data, got:\n{stdout}"
    );
    assert!(
        !stdout.contains("Note:"),
        "no note when listing and disk agree, got:\n{stdout}"
    );

    let (total, listed, whole_cache) = du_repo_figures(dir.path(), "test-org/single-repo");
    assert_eq!((total, listed, whole_cache), (3072, 3072, 3072));
}

#[test]
fn du_counts_everything_in_the_repo_directory() {
    // A repo's bytes on disk are what `cache delete` frees: blobs/,
    // snapshots/, refs/ and hf-fm's two sidecars. Until v0.12.2 only blobs/
    // and snapshots/ counted, so the header cache could grow unseen.
    let dir = temp_hf_home();
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--sidecars",
        "e1",
        "model.bin",
        3072,
    );
    let repo = dir.path().join("hub").join("models--test-org--sidecars");
    std::fs::create_dir_all(repo.join("refs")).expect("create refs dir");
    std::fs::write(repo.join("refs").join("main"), [b'a'; 40]).expect("write ref");
    std::fs::create_dir_all(repo.join(".hf-fm-header-cache")).expect("create sidecar dir");
    std::fs::write(
        repo.join(".hf-fm-header-cache").join("model.bin.e1.json"),
        vec![b'{'; 1000],
    )
    .expect("write header cache entry");
    std::fs::write(repo.join(".hf-fm-snapshot.json"), vec![b'{'; 100])
        .expect("write snapshot sidecar");

    let (total, listed, whole_cache) = du_repo_figures(dir.path(), "test-org/sidecars");
    // blob + snapshot copy + ref + header cache entry + snapshot sidecar
    assert_eq!(total, 3072 + 3072 + 40 + 1000 + 100);
    assert_eq!((listed, whole_cache), (3072, total));

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/sidecars"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    assert!(
        stdout.contains("7.1 KiB  total on disk")
            && stdout.contains("duplicated copies 3.0 KiB \u{b7} orphan blobs 0 B \u{b7} partial downloads 0 B \u{b7} bookkeeping 1.1 KiB"),
        "the total and the figures should cover the whole directory, got:\n{stdout}"
    );
}

#[test]
fn du_lists_a_repo_that_holds_only_header_cache_entries() {
    // `inspect --cache-headers` on a repo never downloaded leaves only the
    // sidecar. It holds bytes, so `du` lists it, and `du <repo>` says so.
    let dir = temp_hf_home();
    let sidecar = dir
        .path()
        .join("hub")
        .join("models--test-org--headers-only")
        .join(".hf-fm-header-cache");
    std::fs::create_dir_all(&sidecar).expect("create sidecar dir");
    std::fs::write(sidecar.join("model.gguf.e1.json"), vec![b'{'; 2048])
        .expect("write header cache entry");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du"]));
    assert!(success, "du should succeed: {stderr}");
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("2.0 KiB") && l.contains("test-org/headers-only")),
        "du should list the repo at its sidecar's size, got:\n{stdout}"
    );

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/headers-only"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    assert!(
        stdout.contains(
            "No snapshot files found for test-org/headers-only, but its directory holds 2.0 KiB on disk."
        ),
        "du <repo> should report the sidecar's bytes, got:\n{stdout}"
    );
}

#[test]
fn cache_gc_evicts_an_old_header_cache_only_repo() {
    // A repo holding only hf-fm's header cache has no snapshot files, and
    // until v0.12.2 no age either, so `cache gc --older-than` never selected
    // it. It now takes its age from its entries.
    let dir = temp_hf_home();
    let entry = dir
        .path()
        .join("hub")
        .join("models--test-org--old-headers")
        .join(".hf-fm-header-cache")
        .join("model.gguf.e1.json");
    std::fs::create_dir_all(entry.parent().expect("entry has a parent")).expect("create dir");
    std::fs::write(&entry, vec![b'{'; 2048]).expect("write header cache entry");
    let hundred_days_ago =
        std::time::SystemTime::now() - std::time::Duration::from_secs(100 * 86_400);
    std::fs::File::options()
        .write(true)
        .open(&entry)
        .expect("open entry")
        .set_modified(hundred_days_ago)
        .expect("age the entry");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "gc",
        "--older-than",
        "30",
        "--dry-run",
    ]));
    assert!(success, "cache gc --dry-run should succeed: {stderr}");
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("test-org/old-headers") && l.contains("3 months ago")),
        "the repo should be selected at its entry's age, got:\n{stdout}"
    );
    assert!(entry.exists(), "a dry run must not delete anything");
}

#[test]
fn cache_gc_spares_a_first_download_in_progress() {
    // A first download with only a fresh `.chunked.part` temp blob has no
    // snapshot file yet. Until v0.12.2 it therefore had no age, so the guard
    // that spares a partial modified within the last hour could not see it,
    // and `--max-size`, which evicts unknown ages first, picked it first.
    let dir = temp_hf_home();
    let blobs = dir
        .path()
        .join("hub")
        .join("models--test-org--downloading")
        .join("blobs");
    std::fs::create_dir_all(&blobs).expect("create blobs dir");
    std::fs::write(blobs.join("cafe.chunked.part"), vec![0u8; 4096]).expect("write temp blob");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "gc",
        "--max-size",
        "0",
        "--dry-run",
    ]));
    assert!(success, "cache gc --dry-run should succeed: {stderr}");
    let will_remove = stdout.split("Will remove:").nth(1).unwrap_or_default();
    assert!(
        !will_remove.contains("test-org/downloading"),
        "an active first download must not be evicted, got:\n{stdout}\n{stderr}"
    );
    assert!(
        stderr.contains("skipped (active partial"),
        "it should be reported as skipped, got:\n{stdout}\n{stderr}"
    );
}

#[test]
fn du_repo_prints_one_total_when_the_gap_does_not_show() {
    // A 1 MiB file and its 40-byte ref: the bytes on disk exceed the
    // listing's sum, but both print as 1.00 MiB, so a second line and a
    // note would only be noise. `--json` keeps the exact figures.
    let dir = temp_hf_home();
    let repo = dir.path().join("hub").join("models--test-org--with-ref");
    let snapshot = repo
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
    std::fs::write(snapshot.join("model.bin"), vec![0u8; 1 << 20]).expect("write file");
    std::fs::create_dir_all(repo.join("refs")).expect("create refs dir");
    std::fs::write(repo.join("refs").join("main"), [b'a'; 40]).expect("write ref");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/with-ref"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    assert!(
        stdout.lines().any(|l| l == "  1.00 MiB  total (1 file)"),
        "one total line when both figures print the same, got:\n{stdout}"
    );
    assert!(
        !stdout.contains("total on disk") && !stdout.contains("Note:"),
        "no second line and no note, got:\n{stdout}"
    );

    let (total, listed, _) = du_repo_figures(dir.path(), "test-org/with-ref");
    assert_eq!((total, listed), ((1 << 20) + 40, 1 << 20));
}

#[test]
fn du_total_line_takes_its_own_width_beside_a_quant_range() {
    // A `min to max` range cell widens the whole-cache SIZE column. The
    // total line is a footer, not a cell of that column, so it must not be
    // padded to the column's width; before v0.12.2 the flat view did that
    // and the total drifted right, and the tree padded it to a fixed 10.
    let dir = temp_hf_home();
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--quant-dup",
        "e1",
        "model-Q4_K_M.gguf",
        4096,
    );
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--quant-dup",
        "e2",
        "model-Q8_0.gguf",
        8192,
    );

    for args in [&["du"][..], &["du", "--age"], &["du", "--tree"]] {
        let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(args));
        assert!(success, "{args:?} should succeed: {stderr}");
        assert!(
            stdout.contains("4.0 KiB to 8.0 KiB"),
            "{args:?} should show the range, got:\n{stdout}"
        );
        assert!(
            stdout
                .lines()
                .any(|l| l == "  24.0 KiB  total (1 repo, 2 files)"),
            "{args:?}: the total line should start at the margin, got:\n{stdout}"
        );
    }
}

#[test]
fn du_tree_leaders_reach_each_size_without_touching_it() {
    // A quant-range repo's size cell fills the tree's size column, and a
    // small repo's size is far narrower. Each branch's dotted leader must
    // stop two to four spaces before its own size, where it used to touch
    // the full-width one (`.4.0 KiB to 8.0 KiB`) and stop well short of the
    // narrow one, and the dots must share one grid across the branches.
    let dir = temp_hf_home();
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--quant-dup",
        "e1",
        "model-Q4_K_M.gguf",
        4096,
    );
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--quant-dup",
        "e2",
        "model-Q8_0.gguf",
        8192,
    );
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--small",
        "e3",
        "config.json",
        1536,
    );

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--tree"]));
    assert!(success, "du --tree should succeed: {stderr}");
    let branches: Vec<&str> = stdout
        .lines()
        .filter(|l| {
            l.starts_with("  \u{251c}\u{2500}\u{2500} ")
                || l.starts_with("  \u{2514}\u{2500}\u{2500} ")
        })
        .collect();
    assert_eq!(
        branches.len(),
        2,
        "two repo branches expected, got:\n{stdout}"
    );

    let mut grid: Vec<usize> = Vec::new();
    // Sorted by bytes on disk: the quant repo (24 KiB) before the small one.
    for (line, size) in branches.iter().zip(["4.0 KiB to 8.0 KiB", "3.0 KiB"]) {
        let Some(at) = line.find(size) else {
            panic!("{size:?} missing from branch line {line:?}");
        };
        let before: Vec<char> = line.get(..at).unwrap_or_default().chars().collect();
        let Some(last_dot) = before.iter().rposition(|&c| c == '.') else {
            panic!("no leader dots before {size:?} in {line:?}");
        };
        let gap = before.len() - last_dot - 1;
        assert!(
            (2..=4).contains(&gap),
            "leader should stop 2 to 4 spaces before {size:?}, got {gap} in {line:?}"
        );
        grid.extend(
            before
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c == '.')
                .map(|(i, _)| i % 3),
        );
    }
    grid.dedup();
    assert_eq!(
        grid.len(),
        1,
        "leader dots should share one grid, got:\n{stdout}"
    );
    // The rule follows the last leaf directly, as in the other `du` views.
    assert!(
        !stdout.contains("\n\n  \u{2500}"),
        "no blank line before the tree's rule, got:\n{stdout}"
    );
}

#[test]
fn du_repo_number_column_widens_past_999_files() {
    // 1,000 files: the `#` column must widen from 3 to 4 so the 1,000th row
    // lines up with the others, and the rule must span the widened rows.
    let dir = temp_hf_home();
    let snapshot = dir
        .path()
        .join("hub")
        .join("models--test-org--many-files")
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
    for i in 0..1000 {
        std::fs::write(snapshot.join(format!("f{i:04}.bin")), b"x").expect("write file");
    }

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/many-files"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    // 4 (#) + 2 + 4 ("SIZE") + 2 + 9 ("f0000.bin")
    let rule = format!("  {}", "\u{2500}".repeat(4 + 2 + 4 + 2 + 9));
    assert!(
        lines.contains(&"     #  SIZE  FILE"),
        "the header should widen with the column, got:\n{stdout}"
    );
    assert!(
        lines.iter().any(|l| l.starts_with("     1   1 B  f"))
            && lines.iter().any(|l| l.starts_with("  1000   1 B  f")),
        "rows 1 and 1,000 should line up, got:\n{stdout}"
    );
    assert!(
        lines.contains(&rule.as_str()),
        "the rule should span the widened rows, got:\n{stdout}"
    );
}

#[test]
fn du_number_column_widens_past_999_repos() {
    // 1,000 repos: the flat view's `#` column must widen from 3 to 4, and
    // its rule must still span the rows exactly.
    let dir = temp_hf_home();
    for i in 0..1000 {
        let snapshot = dir
            .path()
            .join("hub")
            .join(format!("models--test-org--r{i:04}"))
            .join("snapshots")
            .join("fake0000000000000000000000000000000000000");
        std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
        std::fs::write(snapshot.join("x.bin"), b"x").expect("write file");
    }

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du"]));
    assert!(success, "du should succeed: {stderr}");
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(
        lines.iter().any(|l| l.starts_with("     #  ")),
        "the header should widen with the column, got:\n{stdout}"
    );
    let rows: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| {
            l.trim_start().starts_with(|c: char| c.is_ascii_digit()) && l.contains("test-org/r")
        })
        .collect();
    assert_eq!(rows.len(), 1000, "one row per repo, got:\n{stdout}");
    assert!(
        rows.iter().any(|l| l.starts_with("     1  "))
            && rows.iter().any(|l| l.starts_with("  1000  ")),
        "rows 1 and 1,000 should line up, got:\n{stdout}"
    );
    let row_width = rows.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    let Some(rule) = lines.iter().find(|l| l.starts_with("  \u{2500}")) else {
        panic!("no rule line, got:\n{stdout}");
    };
    assert_eq!(
        rule.chars().count(),
        row_width,
        "the rule should span the rows exactly, got:\n{stdout}"
    );
}

#[test]
fn quants_help_shows_fits_and_reserve_flags() {
    let (stdout, stderr, success) = run(hf_fm().args(["quants", "--help"]));
    assert!(success, "quants --help failed: {stderr}");
    for flag in [
        "--fits",
        "--reserve",
        "--cache-headers",
        "--token",
        "--json",
    ] {
        assert!(
            stdout.contains(flag),
            "quants help should contain {flag}, got:\n{stdout}"
        );
    }
}

#[test]
fn quants_reserve_without_fits_is_rejected() {
    let (_stdout, stderr, success) =
        run(hf_fm().args(["quants", "julien-c/dummy-unknown", "--reserve", "1GiB"]));
    assert!(
        !success,
        "quants --reserve without --fits should be a clap parse error"
    );
    assert!(
        stderr.contains("--fits") || stderr.contains("required"),
        "error should mention the --fits requirement, got:\n{stderr}"
    );
}

#[test]
fn quants_cache_headers_without_fits_is_rejected() {
    // Only `--fits` fetches headers, so caching them means nothing without
    // it; clap rejects the combination before any network access.
    let (_stdout, stderr, success) =
        run(hf_fm().args(["quants", "julien-c/dummy-unknown", "--cache-headers"]));
    assert!(
        !success,
        "quants --cache-headers without --fits should be a clap parse error"
    );
    assert!(
        stderr.contains("--fits"),
        "error should mention the --fits requirement, got:
{stderr}"
    );
}

#[test]
fn quants_nonexistent_base_reports_no_siblings() {
    // No naming-convention match exists for a nonsense repo name, so the
    // Hub search returns (near-)zero results and the command should report
    // "no siblings" cleanly rather than erroring.
    let (stdout, stderr, success) = run(hf_fm().args([
        "quants",
        "hf-fm-test-fixture-org/totally-nonexistent-base-model-987654321",
    ]));
    assert!(
        success,
        "quants on a nonexistent base should succeed: {stderr}"
    );
    assert!(stdout.contains("No quant siblings found"), "got:\n{stdout}");
}

#[test]
fn quants_nonexistent_base_json_is_valid_with_empty_artifacts() {
    let (stdout, stderr, success) = run(hf_fm().args([
        "quants",
        "hf-fm-test-fixture-org/totally-nonexistent-base-model-987654321",
        "--json",
    ]));
    assert!(
        success,
        "quants --json on a nonexistent base should succeed: {stderr}"
    );
    let v = parse_json(&stdout);
    assert_eq!(
        v.get("repo_id").and_then(Value::as_str),
        Some("hf-fm-test-fixture-org/totally-nonexistent-base-model-987654321")
    );
    assert_eq!(
        v.get("artifacts").and_then(Value::as_array).map(Vec::len),
        Some(0),
        "got:\n{stdout}"
    );
}

// -----------------------------------------------------------------------
// du names the duplicated copies and lists dataset repos (v0.12.5)
// -----------------------------------------------------------------------

/// Stages a dataset repo with one file stored once, in `snapshots/` only, as
/// Python's `huggingface_hub` stores a download on Windows when it may not
/// create symlinks.
fn stage_snapshot_only_repo(
    hf_home: &std::path::Path,
    repo_folder: &str,
    filename: &str,
    bytes: usize,
) {
    let snapshot = hf_home
        .join("hub")
        .join(repo_folder)
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(&snapshot).expect("create dataset snapshot dir");
    std::fs::write(snapshot.join(filename), vec![0u8; bytes]).expect("write dataset file");
}

/// The `repos` entry for `repo_id` of type `repo_type` in `du --json`.
fn du_json_entry(hf_home: &std::path::Path, repo_id: &str, repo_type: &str) -> Value {
    let (out, err, ok) = run(hf_fm().env("HF_HOME", hf_home).args(["du", "--json"]));
    assert!(ok, "du --json should succeed: {err}");
    parse_json(&out)
        .get("repos")
        .and_then(Value::as_array)
        .expect("repos array")
        .iter()
        .find(|r| {
            r.get("repo_id").and_then(Value::as_str) == Some(repo_id)
                && r.get("repo_type").and_then(Value::as_str) == Some(repo_type)
        })
        .cloned()
        .unwrap_or_else(|| panic!("{repo_type} {repo_id} should be listed"))
}

#[test]
fn du_names_the_duplicated_copies_in_a_dup_column_and_a_footer() {
    let dir = temp_hf_home();
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--dup-repo",
        "e1",
        "model.bin",
        3072,
    );
    stage_snapshot_only_repo(dir.path(), "datasets--test-org--plain", "data.bin", 1024);

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    let header = stdout
        .lines()
        .find(|l| l.contains("REPO"))
        .expect("a header line");
    assert!(
        header.contains("SIZE")
            && header.contains("DUP")
            && header.find("SIZE") < header.find("DUP"),
        "the DUP column sits beside SIZE, got:\n{stdout}"
    );
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("test-org/dup-repo") && l.contains("3.0 KiB")),
        "the copies are attributed to their repo, got:\n{stdout}"
    );
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("datasets/test-org/plain") && l.contains(" - ")),
        "a repo without copies shows a dash, got:\n{stdout}"
    );
    assert!(
        stdout.contains("3.0 KiB of 7.0 KiB are duplicated copies (1 repo)"),
        "the footer states the share of the total, got:\n{stdout}"
    );
}

#[cfg(unix)]
#[test]
fn du_prints_no_dup_column_for_a_cache_of_symlinks() {
    // The usual Unix layout shares each blob with its pointer: nothing is
    // duplicated, so the table is exactly what it was before the column.
    let dir = temp_hf_home();
    let repo = dir.path().join("hub").join("models--test-org--link-repo");
    let snapshot = repo
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(repo.join("blobs")).expect("create blobs dir");
    std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
    std::fs::write(repo.join("blobs").join("e1"), vec![0u8; 3072]).expect("write blob");
    std::os::unix::fs::symlink("../../blobs/e1", snapshot.join("model.bin")).expect("symlink");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    assert!(
        !stdout.contains("DUP") && !stdout.contains("duplicated copies"),
        "a symlinked cache has no duplicates to name, got:\n{stdout}"
    );
}

#[test]
fn du_sort_dup_orders_by_duplicated_bytes_and_keeps_the_size_rank() {
    let dir = temp_hf_home();
    // Biggest by size, no copies: rank 1.
    stage_snapshot_only_repo(dir.path(), "datasets--test-org--big", "data.bin", 50_000);
    // Smaller, but with copies: rank 2 and first under --sort dup.
    stage_blob_and_copy(dir.path(), "models--test-org--twice", "e1", "m.bin", 8192);

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "--sort", "dup"]));
    assert!(success, "du --sort dup should succeed: {stderr}");
    let rows: Vec<&str> = stdout.lines().filter(|l| l.contains("test-org/")).collect();
    let [first, second] = rows.as_slice() else {
        panic!("two repos expected, got:\n{stdout}");
    };
    assert!(
        first.contains("test-org/twice") && first.trim_start().starts_with('2'),
        "the repo with copies leads and keeps its size rank, got:\n{stdout}"
    );
    assert!(
        second.contains("datasets/test-org/big") && second.trim_start().starts_with('1'),
        "the rest follows, got:\n{stdout}"
    );
}

#[test]
fn du_json_reports_duplicated_bytes_and_the_repo_type() {
    let dir = temp_hf_home();
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--dup-repo",
        "e1",
        "model.bin",
        3072,
    );
    stage_snapshot_only_repo(dir.path(), "datasets--test-org--plain", "data.bin", 1024);

    let model = du_json_entry(dir.path(), "test-org/dup-repo", "model");
    assert_eq!(
        model.get("duplicated_bytes").and_then(Value::as_u64),
        Some(3072)
    );
    assert_eq!(model.get("size").and_then(Value::as_u64), Some(6144));
    let dataset = du_json_entry(dir.path(), "test-org/plain", "dataset");
    assert_eq!(
        dataset.get("duplicated_bytes").and_then(Value::as_u64),
        Some(0)
    );

    let (out, err, ok) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--json"]));
    assert!(ok, "du --json should succeed: {err}");
    let all = parse_json(&out);
    assert_eq!(
        all.get("duplicated_bytes").and_then(Value::as_u64),
        Some(3072)
    );
    assert_eq!(
        all.get("total_bytes").and_then(Value::as_u64),
        Some(6144 + 1024),
        "the total includes the dataset repo"
    );
    assert_eq!(all.get("repo_count").and_then(Value::as_u64), Some(2));
}

#[test]
fn du_repo_json_reports_the_partition_of_the_bytes_on_disk() {
    let dir = temp_hf_home();
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--partial-repo",
        "e1",
        "config.json",
        1024,
    );
    let repo = dir
        .path()
        .join("hub")
        .join("models--test-org--partial-repo");
    std::fs::write(repo.join("blobs").join("e2.chunked.part"), vec![0u8; 8192]).expect("temp blob");
    std::fs::write(repo.join("blobs").join("e3"), vec![0u8; 500]).expect("orphan blob");
    std::fs::create_dir_all(repo.join("refs")).expect("refs dir");
    std::fs::write(repo.join("refs").join("main"), [b'a'; 40]).expect("ref");

    let (out, err, ok) =
        run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["du", "test-org/partial-repo", "--json"]));
    assert!(ok, "du <repo> --json should succeed: {err}");
    let v = parse_json(&out);
    let field = |name: &str| v.get(name).and_then(Value::as_u64).expect("u64 field");
    assert_eq!(field("duplicated_bytes"), 1024);
    assert_eq!(field("orphan_blob_bytes"), 500);
    assert_eq!(field("partial_bytes"), 8192);
    assert_eq!(field("bookkeeping_bytes"), 40);
    assert_eq!(
        field("listed_bytes")
            + field("duplicated_bytes")
            + field("orphan_blob_bytes")
            + field("partial_bytes")
            + field("bookkeeping_bytes"),
        field("total_bytes"),
        "the figures and the listing partition the bytes on disk"
    );
    assert_eq!(v.get("repo_type").and_then(Value::as_str), Some("model"));
}

#[test]
fn du_lists_dataset_repos_and_addresses_them_behind_their_prefix() {
    let dir = temp_hf_home();
    stage_snapshot_only_repo(dir.path(), "datasets--test-org--plain", "data.bin", 2048);
    stage_snapshot_only_repo(dir.path(), "datasets--wikitext", "train.parquet", 4096);

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    assert!(
        stdout.contains("datasets/test-org/plain") && stdout.contains("datasets/wikitext"),
        "datasets are listed behind their Hub prefix, got:\n{stdout}"
    );
    assert!(
        stdout.contains("6.0 KiB  total (2 repos, 2 files)"),
        "and counted in the total, got:\n{stdout}"
    );

    for arg in ["datasets/wikitext", "1"] {
        let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", arg]));
        assert!(success, "du {arg} should succeed: {stderr}");
        assert!(
            stdout.contains("datasets/wikitext:") && stdout.contains("train.parquet"),
            "du {arg} drills into the root-level dataset, got:\n{stdout}"
        );
    }
}

#[test]
fn a_bare_name_resolves_to_a_cached_root_level_model_only() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--gpt2", "e1", "config.json", 1024);
    let refs = dir.path().join("hub").join("models--gpt2").join("refs");
    std::fs::create_dir_all(&refs).expect("create refs dir");
    std::fs::write(
        refs.join("main"),
        "fake0000000000000000000000000000000000000",
    )
    .expect("write ref");
    stage_snapshot_only_repo(dir.path(), "datasets--wikitext", "train.parquet", 4096);

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "gpt2"]));
    assert!(success, "du gpt2 should succeed: {stderr}");
    assert!(stdout.contains("gpt2:"), "got:\n{stdout}");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "path", "gpt2"]));
    assert!(success, "cache path gpt2 should succeed: {stderr}");
    assert!(
        stdout.trim().contains("models--gpt2"),
        "the path is the model's, got:\n{stdout}"
    );

    let (_, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "gpt3"]));
    assert!(!success, "a typo keeps failing");
    assert!(
        stderr.contains("is not a valid repo ID"),
        "with the old message, got:\n{stderr}"
    );

    let (_, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "wikitext"]));
    assert!(!success, "a dataset is not reached by a bare name");
    assert!(
        stderr.contains("datasets/wikitext is a cached dataset"),
        "but the error says how to ask for it, got:\n{stderr}"
    );

    let (_, stderr, success) =
        run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["cache", "path", "datasets/wikitext"]));
    assert!(!success, "models-only commands refuse a dataset");
    assert!(
        stderr.contains("takes models only"),
        "and say so, got:\n{stderr}"
    );
}

#[test]
fn du_verify_duplicates_hashes_each_copy_against_its_blob() {
    // A blob named by the SHA-256 of its content, as the Hub names an LFS
    // file's: `printf 'hello\n' | sha256sum`.
    const HELLO_SHA256: &str = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03";
    let dir = temp_hf_home();
    let repo = dir.path().join("hub").join("models--test-org--lfs-repo");
    let snapshot = repo
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(repo.join("blobs")).expect("create blobs dir");
    std::fs::create_dir_all(&snapshot).expect("create snapshot dir");
    std::fs::write(repo.join("blobs").join(HELLO_SHA256), b"hello\n").expect("write blob");
    std::fs::write(snapshot.join("model.bin"), b"hello\n").expect("write copy");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "--verify-duplicates"]));
    assert!(success, "du --verify-duplicates should succeed: {stderr}");
    assert!(
        stdout.contains("Verified 1 duplicated copy (6 B): identical to their blob."),
        "the copy is confirmed, got:\n{stdout}"
    );

    // The same length with other content is paired by size and refused by the hash.
    std::fs::write(snapshot.join("model.bin"), b"world\n").expect("overwrite copy");
    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "du",
        "test-org/lfs-repo",
        "--verify-duplicates",
    ]));
    assert!(
        success,
        "du <repo> --verify-duplicates should succeed: {stderr}"
    );
    assert!(
        stdout.contains("1 copy (6 B) do not match their blob's name, so they are not duplicates"),
        "the impostor is named, got:\n{stdout}"
    );
    assert!(
        stderr.contains("verifying test-org/lfs-repo"),
        "progress on stderr, got:\n{stderr}"
    );
}

#[test]
fn du_tree_lists_dataset_repos_too() {
    let dir = temp_hf_home();
    stage_snapshot_only_repo(dir.path(), "datasets--test-org--plain", "data.bin", 2048);

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--tree"]));
    assert!(success, "du --tree should succeed: {stderr}");
    assert!(
        stdout.contains("datasets/test-org/plain") && stdout.contains("data.bin"),
        "the tree lists the dataset and its file, got:\n{stdout}"
    );
}

// -----------------------------------------------------------------------
// cache delete: --dry-run, several repos per call, resolved indexes (v0.12.5)
// -----------------------------------------------------------------------

/// Stages three repos of different sizes, so `du` ranks them
/// `test-org/large` (1), `test-org/medium` (2), `test-org/small` (3).
fn stage_three_repos(hf_home: &std::path::Path) {
    stage_snapshot_only_repo(hf_home, "models--test-org--large", "m.bin", 30_000);
    stage_snapshot_only_repo(hf_home, "models--test-org--medium", "m.bin", 20_000);
    stage_snapshot_only_repo(hf_home, "models--test-org--small", "m.bin", 10_000);
}

fn repo_exists(hf_home: &std::path::Path, folder: &str) -> bool {
    hf_home.join("hub").join(folder).exists()
}

#[test]
fn cache_delete_dry_run_reports_what_it_frees_and_deletes_nothing() {
    let dir = temp_hf_home();
    stage_three_repos(dir.path());

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "test-org/small",
        "test-org/medium",
        "--dry-run",
    ]));
    assert!(success, "--dry-run should succeed: {stderr}");
    assert!(
        stdout.contains("Dry run: would delete 2 repos, freeing 29.3 KiB. Nothing was deleted."),
        "the dry run states the figure, got:\n{stdout}"
    );
    assert!(
        repo_exists(dir.path(), "models--test-org--small")
            && repo_exists(dir.path(), "models--test-org--medium"),
        "and removes nothing"
    );
}

#[test]
fn cache_delete_takes_several_repos_and_frees_the_sum() {
    let dir = temp_hf_home();
    stage_three_repos(dir.path());

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "test-org/small",
        "test-org/medium",
        "--yes",
    ]));
    assert!(success, "a multi-repo delete should succeed: {stderr}");
    assert!(
        stdout.contains("Deleted 2 repos. Freed 29.3 KiB."),
        "the summary sums what was freed, got:\n{stdout}"
    );
    assert!(!repo_exists(dir.path(), "models--test-org--small"));
    assert!(!repo_exists(dir.path(), "models--test-org--medium"));
    assert!(
        repo_exists(dir.path(), "models--test-org--large"),
        "an unnamed repo stays"
    );
}

#[test]
fn cache_delete_with_one_bad_argument_removes_nothing() {
    let dir = temp_hf_home();
    stage_three_repos(dir.path());

    let (_, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "test-org/small",
        "test-org/missing",
        "--yes",
    ]));
    assert!(!success, "an uncached repo is an error");
    assert!(
        stderr.contains("test-org/missing is not cached"),
        "naming it, got:\n{stderr}"
    );
    assert!(
        repo_exists(dir.path(), "models--test-org--small"),
        "the valid argument before it was not deleted either"
    );
}

#[test]
fn cache_delete_prints_the_repo_each_index_resolved_to_even_under_yes() {
    let dir = temp_hf_home();
    stage_three_repos(dir.path());

    // Indexes are those of one `du`: 3 is small, 1 is large. Resolved
    // together, neither shifts under the other.
    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "delete", "3", "1", "--yes"]));
    assert!(success, "index deletes should succeed: {stderr}");
    assert!(
        stdout.contains("index 3 is test-org/small")
            && stdout.contains("index 1 is test-org/large"),
        "each index names its repo, got:\n{stdout}"
    );
    assert!(!repo_exists(dir.path(), "models--test-org--small"));
    assert!(!repo_exists(dir.path(), "models--test-org--large"));
    assert!(
        repo_exists(dir.path(), "models--test-org--medium"),
        "the repo in between was never named"
    );
}

#[test]
fn cache_delete_names_a_repo_once_however_it_is_given() {
    let dir = temp_hf_home();
    stage_three_repos(dir.path());

    // `test-org/small` is also index 3.
    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "test-org/small",
        "3",
        "--yes",
    ]));
    assert!(success, "a repeated repo should not fail: {stderr}");
    assert!(
        stdout.contains("Deleted. Freed 9.8 KiB."),
        "one repo, deleted once, got:\n{stdout}"
    );
}

#[test]
fn cache_delete_removes_a_dataset_behind_its_prefix_and_leaves_the_model() {
    let dir = temp_hf_home();
    // A model and a dataset sharing one `org/name`.
    stage_snapshot_only_repo(dir.path(), "models--test-org--same", "m.bin", 1024);
    stage_snapshot_only_repo(dir.path(), "datasets--test-org--same", "d.bin", 2048);

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "datasets/test-org/same",
        "--yes",
    ]));
    assert!(success, "deleting a dataset should succeed: {stderr}");
    assert!(stdout.contains("datasets/test-org/same"), "got:\n{stdout}");
    assert!(!repo_exists(dir.path(), "datasets--test-org--same"));
    assert!(
        repo_exists(dir.path(), "models--test-org--same"),
        "the model of the same name is untouched"
    );
}

// -----------------------------------------------------------------------
// cache gc names the duplicated bytes beside its proposal (v0.12.5)
// -----------------------------------------------------------------------

#[test]
fn cache_gc_dry_run_prints_du_s_duplicated_figure_and_what_it_leaves_out() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--twice", "e1", "m.bin", 10_240);
    stage_snapshot_only_repo(dir.path(), "datasets--test-org--plain", "d.bin", 2048);

    let (du_stdout, du_stderr, du_success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(du_success, "du should succeed: {du_stderr}");
    let figure = du_stdout
        .lines()
        .find(|l| l.contains("are duplicated copies"))
        .expect("du's footer names the duplicates")
        .to_owned();

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "gc",
        "--max-size",
        "1KiB",
        "--dry-run",
    ]));
    assert!(success, "gc --dry-run should succeed: {stderr}");
    assert!(
        stdout.lines().any(|l| l == figure),
        "gc prints the line du's footer prints ({figure:?}), got:\n{stdout}"
    );
    assert!(
        stdout.contains(
            "1 dataset or Space repo (2.0 KiB) not counted above; gc evicts models only."
        ),
        "and names what it leaves out, got:\n{stdout}"
    );
}

// -----------------------------------------------------------------------
// Relocated repos: a cache entry that links to a directory elsewhere (v0.12.5)
// -----------------------------------------------------------------------

/// Runs a command with `input` on its stdin, as a user answering a prompt.
fn run_with_stdin(cmd: &mut Command, input: &str) -> (String, String, bool) {
    use std::io::Write as _;
    use std::process::Stdio;

    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn hf-fetch-model binary");
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(input.as_bytes())
        .expect("write the answer");
    let output = child.wait_with_output().expect("wait for the binary");
    (
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
        output.status.success(),
    )
}

/// Makes `link` a link to the directory `target`, the way a repo is moved to
/// another disk and linked back: a symlink on Unix, a junction on Windows,
/// which needs no privilege. Returns `false` when the platform refuses.
fn try_dir_link(target: &std::path::Path, link: &std::path::Path) -> bool {
    #[cfg(windows)]
    {
        Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .output()
            .is_ok_and(|out| out.status.success())
    }
    #[cfg(not(windows))]
    {
        std::os::unix::fs::symlink(target, link).is_ok()
    }
}

/// Moves `models--test-org--moved` out of the cache into `<root>/elsewhere/`
/// under `target_name` and links it back. Returns the target directory, or
/// `None` when the platform refuses links.
fn stage_relocated_repo(
    hf_home: &std::path::Path,
    target_name: &str,
) -> Option<std::path::PathBuf> {
    stage_blob_and_copy(hf_home, "models--test-org--moved", "e1", "model.bin", 4096);
    let hub = hf_home.join("hub");
    let target = hf_home.join("elsewhere").join(target_name);
    std::fs::create_dir_all(target.parent().expect("a parent")).expect("create target parent");
    std::fs::rename(hub.join("models--test-org--moved"), &target).expect("move the repo out");
    if try_dir_link(&target, &hub.join("models--test-org--moved")) {
        Some(target)
    } else {
        eprintln!("skipped: this platform refuses directory links");
        None
    }
}

#[test]
fn du_marks_a_relocated_repo_and_still_counts_its_bytes() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("test-org/moved") && l.contains('\u{2192}')),
        "the row carries the arrow and the target, got:\n{stdout}"
    );
    assert!(
        stdout.contains("8.0 KiB  total (1 repo, 1 file)"),
        "its bytes are cache usage wherever they live, got:\n{stdout}"
    );

    let entry = du_json_entry(dir.path(), "test-org/moved", "model");
    let relocated = entry
        .get("relocated_to")
        .and_then(Value::as_str)
        .expect("relocated_to in du --json");
    assert!(
        std::path::Path::new(relocated).ends_with("models--test-org--moved")
            && relocated.contains("elsewhere"),
        "the JSON names the target {target:?}, got {relocated}"
    );

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/moved"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    assert!(
        stdout.contains("Relocated: test-org/moved is a link to"),
        "the drill-down says where the bytes are, got:\n{stdout}"
    );
}

#[test]
fn cache_delete_of_a_relocated_repo_removes_the_link_and_keeps_the_bytes() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "test-org/moved",
        "--dry-run",
    ]));
    assert!(success, "--dry-run should succeed: {stderr}");
    assert!(
        stdout.contains("Only the link is removed") && stdout.contains("freeing 0 B"),
        "the preview says nothing is freed here, got:\n{stdout}"
    );

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "test-org/moved",
        "--yes",
    ]));
    assert!(success, "deleting the link should succeed: {stderr}");
    assert!(stdout.contains("Freed 0 B"), "got:\n{stdout}");
    assert!(
        !repo_exists(dir.path(), "models--test-org--moved"),
        "the link is gone"
    );
    assert!(
        target.join("blobs").join("e1").exists(),
        "and every byte behind it is intact"
    );
}

#[test]
fn cache_delete_with_target_asks_even_under_yes_and_then_removes_both() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };
    let args = [
        "cache",
        "delete",
        "test-org/moved",
        "--with-target",
        "--yes",
    ];

    let (stdout, _, success) = run_with_stdin(hf_fm().env("HF_HOME", dir.path()).args(args), "n\n");
    assert!(success, "declining is not an error");
    assert!(
        stdout.contains("Aborted."),
        "--yes did not answer for the user, got:\n{stdout}"
    );
    assert!(target.exists(), "nothing was removed");

    let (stdout, stderr, success) =
        run_with_stdin(hf_fm().env("HF_HOME", dir.path()).args(args), "y\n");
    assert!(success, "--with-target should succeed: {stderr}\n{stdout}");
    assert!(!target.exists(), "the bytes are gone");
    assert!(
        !repo_exists(dir.path(), "models--test-org--moved"),
        "and so is the link"
    );
}

#[test]
fn cache_delete_with_target_refuses_a_target_not_named_like_the_repo() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "precious-data") else {
        return;
    };

    let (_, stderr, success) = run_with_stdin(
        hf_fm().env("HF_HOME", dir.path()).args([
            "cache",
            "delete",
            "test-org/moved",
            "--with-target",
        ]),
        "y\n",
    );
    assert!(!success, "a mislabelled target is an error");
    assert!(
        stderr.contains("refusing to delete it"),
        "and says why, got:\n{stderr}"
    );
    assert!(
        target.join("blobs").join("e1").exists(),
        "the target is untouched"
    );
}

#[test]
fn cache_gc_skips_a_relocated_repo_and_says_so() {
    let dir = temp_hf_home();
    if stage_relocated_repo(dir.path(), "models--test-org--moved").is_none() {
        return;
    }

    let (_, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "gc",
        "--max-size",
        "1KiB",
        "--dry-run",
    ]));
    assert!(success, "gc --dry-run should succeed: {stderr}");
    assert!(
        stderr.contains("note: 1 relocated repo skipped"),
        "the relocated repo is reported as skipped, got:\n{stderr}"
    );
}

#[test]
fn status_resolves_a_du_index_and_rejects_one_out_of_range() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--only", "e1", "m.bin", 1024);

    let (_, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["status", "5"]));
    assert!(!success, "an index past the end is an error");
    assert!(
        stderr.contains("index 5 is out of range (cache has 1 repo"),
        "like `du 5`, not a Hub lookup of a repo named 5, got:\n{stderr}"
    );
}

// -----------------------------------------------------------------------
// Audit follow-ups: --with-target is validated before anything is deleted
// -----------------------------------------------------------------------

#[test]
fn cache_delete_with_target_validates_every_target_before_deleting_any() {
    let dir = temp_hf_home();
    // A well-formed relocated repo, and a second one whose target is a
    // directory that merely carries the right name.
    let Some(good) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };
    let bad_target = dir.path().join("elsewhere").join("models--test-org--other");
    std::fs::create_dir_all(&bad_target).expect("create the lookalike target");
    std::fs::write(bad_target.join("notes.txt"), b"not a cache repo").expect("write a file");
    let bad_link = dir.path().join("hub").join("models--test-org--other");
    if !try_dir_link(&bad_target, &bad_link) {
        return;
    }

    let (_, stderr, success) = run_with_stdin(
        hf_fm().env("HF_HOME", dir.path()).args([
            "cache",
            "delete",
            "test-org/moved",
            "test-org/other",
            "--with-target",
        ]),
        "y\n",
    );
    assert!(!success, "a lookalike target is an error");
    assert!(
        stderr.contains("no blobs/ or snapshots/ directory inside"),
        "and says why, got:\n{stderr}"
    );
    assert!(
        good.join("blobs").join("e1").exists(),
        "the valid repo before it was not deleted either"
    );
    assert!(bad_target.join("notes.txt").exists(), "nor the lookalike");
}

#[test]
fn cache_delete_with_target_dry_run_refuses_what_the_real_run_would() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "precious-data") else {
        return;
    };

    let (_, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "test-org/moved",
        "--with-target",
        "--dry-run",
    ]));
    assert!(!success, "the dry run refuses a mislabelled target too");
    assert!(stderr.contains("refusing to delete it"), "got:\n{stderr}");
    assert!(target.join("blobs").join("e1").exists());
}

#[test]
fn du_sort_dup_orders_the_json_repos_too() {
    let dir = temp_hf_home();
    stage_snapshot_only_repo(dir.path(), "datasets--test-org--big", "data.bin", 50_000);
    stage_blob_and_copy(dir.path(), "models--test-org--twice", "e1", "m.bin", 8192);

    let (out, err, ok) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "--sort", "dup", "--json"]));
    assert!(ok, "du --sort dup --json should succeed: {err}");
    let ids: Vec<String> = parse_json(&out)
        .get("repos")
        .and_then(Value::as_array)
        .expect("repos array")
        .iter()
        .filter_map(|r| r.get("repo_id").and_then(Value::as_str).map(str::to_owned))
        .collect();
    assert_eq!(ids, ["test-org/twice", "test-org/big"]);
}

// -----------------------------------------------------------------------
// Second audit: repo arguments cannot climb out of the cache
// -----------------------------------------------------------------------

#[test]
fn cache_delete_refuses_a_repo_argument_that_climbs_out_of_the_cache() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--gpt2", "e1", "config.json", 1024);
    let keep = dir.path().join("keep.txt");
    std::fs::write(&keep, b"mine").expect("write a file next to the cache");

    // On Windows `\` separates path components, so `gpt2\..\..` names the
    // directory that holds the cache; it must be refused whatever the platform.
    for arg in ["gpt2\\..\\..", "gpt2\\blobs", "org/..", "a//b"] {
        let (_, stderr, success) = run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["cache", "delete", arg, "--yes"]));
        assert!(!success, "{arg:?} must be refused");
        assert!(
            stderr.contains("is not a valid repo ID"),
            "{arg:?}: got:\n{stderr}"
        );
    }
    assert!(keep.exists(), "nothing outside the cache was touched");
    assert!(repo_exists(dir.path(), "models--gpt2"), "nor the repo");
}

#[test]
fn cache_delete_with_target_on_a_dangling_link_points_at_the_flagless_form() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };
    std::fs::remove_dir_all(&target).expect("the bytes behind the link go away");

    let (_, stderr, success) = run_with_stdin(
        hf_fm().env("HF_HOME", dir.path()).args([
            "cache",
            "delete",
            "test-org/moved",
            "--with-target",
        ]),
        "y\n",
    );
    assert!(!success, "there is nothing to delete behind the link");
    assert!(
        stderr.contains("delete the link without --with-target"),
        "and the error says what to do, got:\n{stderr}"
    );

    let (_, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "test-org/moved",
        "--yes",
    ]));
    assert!(success, "the dangling link itself can be removed: {stderr}");
}

// -----------------------------------------------------------------------
// v0.13.1: links that do not resolve (the 2026-12-05 SSD-swap note)
// -----------------------------------------------------------------------

/// The footer line `du` and `du --tree` print for one repo behind a link that
/// does not resolve, asserted whole so a lost line continuation shows.
const ONE_TARGET_MISSING_FOOTER: &str = "  TARGET MISSING = 1 repo is behind a link that does \
    not resolve, so its bytes are not counted above. Reconnect the disk under the same drive \
    letter or mount point; `hf-fm cache move <N> <DIR> --relink` points the link at a copy made \
    elsewhere, and `hf-fm cache delete <N>` removes only the link.";

/// With the disk behind a relocated repo gone, `du` lists the repo last and
/// says why it reads as empty, instead of dropping it (it listed 71 repos of
/// 73, and exited 0 without a word). Once the target is back, all is as before.
#[test]
fn du_lists_a_repo_behind_a_dangling_link_last_and_says_so() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--kept",
        "e2",
        "model.bin",
        4096,
    );
    let away = dir.path().join("away");
    std::fs::rename(&target, &away).expect("the disk behind the link goes away");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du still exits 0 without --strict: {stderr}");
    let rows: Vec<&str> = stdout.lines().filter(|l| l.contains("test-org/")).collect();
    assert_eq!(rows.len(), 2, "both repos are listed, got:\n{stdout}");
    assert!(
        rows.first().is_some_and(|r| r.contains("test-org/kept")),
        "the readable repo keeps index 1, got:\n{stdout}"
    );
    assert!(
        rows.get(1).is_some_and(|r| r.trim_start().starts_with('2')
            && r.contains("test-org/moved")
            && r.contains('\u{2014}')
            && r.contains('\u{2192}')
            && r.ends_with("  TARGET MISSING")),
        "the dangling one comes last, with no size and its target, got:\n{stdout}"
    );
    assert!(
        stdout.contains("total (2 repos, 1 file)"),
        "it counts as a repo, not as files, got:\n{stdout}"
    );
    assert!(
        stdout.lines().any(|l| l == ONE_TARGET_MISSING_FOOTER),
        "the footer says why and what to do, got:\n{stdout}"
    );

    let entry = du_json_entry(dir.path(), "test-org/moved", "model");
    assert_eq!(entry.get("target_missing"), Some(&Value::Bool(true)));
    let kept = du_json_entry(dir.path(), "test-org/kept", "model");
    assert_eq!(kept.get("target_missing"), None, "absent when false");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--tree"]));
    assert!(success, "du --tree should succeed: {stderr}");
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("test-org/moved") && l.ends_with("  TARGET MISSING")),
        "the tree marks the branch, got:\n{stdout}"
    );
    assert!(
        stdout.lines().any(|l| l == ONE_TARGET_MISSING_FOOTER),
        "and prints the same footer, got:\n{stdout}"
    );

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "2"]));
    assert!(success, "du <N> should succeed: {stderr}");
    assert!(
        stdout.contains("which does not resolve (TARGET MISSING)")
            && !stdout.contains("No cached files found"),
        "the drill-down says the link does not resolve, got:\n{stdout}"
    );

    for args in [
        &["du", "--strict"][..],
        &["du", "--tree", "--strict"][..],
        &["du", "--json", "--strict"][..],
        &["du", "test-org/moved", "--strict"][..],
    ] {
        let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(args));
        assert!(!success, "{args:?} fails on a dangling link");
        assert!(
            stderr.contains("1 repo is behind a link that does not resolve (--strict)"),
            "{args:?}: the error counts them, got:\n{stderr}"
        );
        assert!(!stdout.is_empty(), "{args:?}: after the usual output");
    }
    let (_, stderr, success) =
        run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["du", "test-org/kept", "--strict"]));
    assert!(success, "--strict on a readable repo passes: {stderr}");

    std::fs::rename(&away, &target).expect("the disk comes back");
    let (stdout, stderr, success) =
        run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--strict"]));
    assert!(success, "--strict passes once the link resolves: {stderr}");
    assert!(
        !stdout.contains("TARGET MISSING") && stdout.contains("total (2 repos, 2 files)"),
        "and du reads as before, got:\n{stdout}"
    );
    let entry = du_json_entry(dir.path(), "test-org/moved", "model");
    assert_eq!(
        entry.get("target_missing"),
        None,
        "the JSON key goes with the dangling link"
    );
}

/// The commands that read a repo's files say that its link does not
/// resolve, rather than that it is not cached; `status` stops calling it
/// `ok`; `cache delete` previews only the link.
#[test]
fn commands_name_a_dangling_link_instead_of_calling_the_repo_uncached() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };
    std::fs::remove_dir_all(&target).expect("the bytes behind the link go away");
    // An ordinary repo too, so that `cache gc` has something to evict and
    // prints its full preview, skipped repos included.
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--kept",
        "e2",
        "model.bin",
        4096,
    );

    for args in [
        &["cache", "path", "test-org/moved"][..],
        &["cache", "verify", "test-org/moved"][..],
        &["status", "test-org/moved"][..],
    ] {
        let (_, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(args));
        assert!(!success, "{args:?} cannot read the repo");
        assert!(
            stderr.contains("test-org/moved is a link that does not resolve (it points to")
                && !stderr.contains("is not cached"),
            "{args:?}: the error names the link, got:\n{stderr}"
        );
    }

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("status"));
    assert!(success, "status should succeed: {stderr}");
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("test-org/moved") && l.ends_with("  TARGET MISSING")),
        "status no longer calls it ok, got:\n{stdout}"
    );
    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["status", "--json"]));
    assert!(success, "status --json should succeed: {stderr}");
    let repos = parse_json(&stdout)
        .get("repos")
        .and_then(Value::as_array)
        .cloned()
        .expect("repos array");
    let flag = |id: &str| {
        repos
            .iter()
            .find(|r| r.get("repo_id").and_then(Value::as_str) == Some(id))
            .and_then(|r| r.get("target_missing").cloned())
    };
    assert_eq!(flag("test-org/moved"), Some(Value::Bool(true)), "{stdout}");
    assert_eq!(flag("test-org/kept"), None, "absent when false: {stdout}");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "gc",
        "--max-size",
        "1B",
        "--dry-run",
    ]));
    assert!(success, "the gc preview should succeed: {stderr}");
    assert!(
        stdout
            .lines()
            .any(|l| l == "  test-org/moved  TARGET MISSING"),
        "gc skips it as relocated, without a 0 B size, got:\n{stdout}"
    );

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "test-org/moved",
        "--dry-run",
    ]));
    assert!(success, "the preview should succeed: {stderr}");
    assert!(
        stdout.contains("TARGET MISSING")
            && stdout.contains("cannot be reached now, and is not touched")
            && !stdout.contains("(0 B, 0 files)"),
        "the preview gives the unreadable target no size, got:\n{stdout}"
    );
}

/// A root-level repo such as `gpt2` is addressed by its bare name, which
/// used to be accepted only when its directory could be read: behind a
/// dangling link, `du gpt2` said it was not a valid repo ID.
#[test]
fn a_bare_name_resolves_behind_a_dangling_link() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--gpt2", "e1", "model.bin", 4096);
    let hub = dir.path().join("hub");
    let target = dir.path().join("elsewhere").join("models--gpt2");
    std::fs::create_dir_all(target.parent().expect("a parent")).expect("create target parent");
    std::fs::rename(hub.join("models--gpt2"), &target).expect("move the repo out");
    if !try_dir_link(&target, &hub.join("models--gpt2")) {
        eprintln!("skipped: this platform refuses directory links");
        return;
    }
    std::fs::remove_dir_all(&target).expect("the bytes behind the link go away");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "gpt2"]));
    assert!(success, "du gpt2 should resolve the bare name: {stderr}");
    assert!(
        stdout.contains("Relocated: gpt2 is a link to") && stdout.contains("does not resolve"),
        "and say what it is, got:\n{stdout}"
    );
}

// -----------------------------------------------------------------------
// Gaps closed before the v0.12.5 release
// -----------------------------------------------------------------------

#[test]
fn status_prints_the_repo_an_index_resolved_to_before_asking_the_hub() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--only", "e1", "m.bin", 1024);

    // The Hub is out of reach (a closed local port), so the command fails
    // after resolving: the resolved ID is on stderr either way, and the
    // repo was never looked up as a repo named `1`.
    let (_, stderr, _) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .args(["status", "1"]));
    assert!(
        stderr.contains("index 1 is test-org/only"),
        "the resolved repo is announced, got:\n{stderr}"
    );
    assert!(
        !stderr.contains("repository not found: 1"),
        "and the index was not taken for a repo ID, got:\n{stderr}"
    );
}

#[test]
fn cache_delete_resolves_an_index_to_a_dataset() {
    let dir = temp_hf_home();
    stage_snapshot_only_repo(dir.path(), "datasets--test-org--big", "d.bin", 50_000);
    stage_snapshot_only_repo(dir.path(), "models--test-org--small", "m.bin", 1024);

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "delete", "1", "--yes"]));
    assert!(success, "deleting by index should succeed: {stderr}");
    assert!(
        stdout.contains("index 1 is datasets/test-org/big"),
        "the index names the dataset, got:\n{stdout}"
    );
    assert!(!repo_exists(dir.path(), "datasets--test-org--big"));
    assert!(repo_exists(dir.path(), "models--test-org--small"));
}

#[test]
fn du_tree_shows_duplicates_and_relocated_repos_together() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--twice", "e1", "m.bin", 8192);
    if stage_relocated_repo(dir.path(), "models--test-org--moved").is_none() {
        return;
    }

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--tree"]));
    assert!(success, "du --tree should succeed: {stderr}");
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("test-org/moved") && l.contains('\u{2192}')),
        "the relocated branch carries its target, got:\n{stdout}"
    );
    assert!(
        stdout.contains("12.0 KiB of 24.0 KiB are duplicated copies (2 repos)"),
        "and the footer names the copies, got:\n{stdout}"
    );
}

#[test]
fn du_verify_duplicates_counts_a_git_named_blob_as_unverifiable() {
    let dir = temp_hf_home();
    // `e1` is no SHA-256, as a git-stored file's blob name is none.
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--git",
        "e1",
        "config.json",
        100,
    );

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "--verify-duplicates"]));
    assert!(success, "du --verify-duplicates should succeed: {stderr}");
    assert!(
        stdout.contains("1 copy (100 B) cannot be checked"),
        "got:\n{stdout}"
    );
    assert!(
        stdout.contains("No duplicated copy was confirmed."),
        "and nothing is claimed as confirmed, got:\n{stdout}"
    );
}

#[cfg(unix)]
struct Restore(std::path::PathBuf);
#[cfg(unix)]
impl Drop for Restore {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
    }
}

#[test]
fn cache_delete_of_several_repos_goes_on_after_one_fails_and_then_fails() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--stuck", "e1", "m.bin", 1024);
    stage_blob_and_copy(dir.path(), "models--test-org--free", "e1", "m.bin", 1024);
    let stuck_blob = dir
        .path()
        .join("hub")
        .join("models--test-org--stuck")
        .join("blobs")
        .join("e1");

    // Make the first repo undeletable: a file held open without sharing on
    // Windows, a read-only directory on Unix (which root ignores).
    #[cfg(windows)]
    let _held = {
        use std::os::windows::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&stuck_blob)
            .expect("hold the blob open")
    };
    #[cfg(unix)]
    let _restore = {
        use std::os::unix::fs::PermissionsExt;
        let blobs = stuck_blob.parent().expect("blobs dir").to_path_buf();
        std::fs::set_permissions(&blobs, std::fs::Permissions::from_mode(0o555))
            .expect("make blobs read-only");
        if std::fs::remove_file(blobs.join("probe")).is_ok()
            || std::fs::File::create(blobs.join("probe")).is_ok()
        {
            std::fs::set_permissions(&blobs, std::fs::Permissions::from_mode(0o755)).ok();
            eprintln!("skipped: permissions do not stop this user from deleting");
            return;
        }
        Restore(blobs)
    };

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "delete",
        "test-org/stuck",
        "test-org/free",
        "--yes",
    ]));
    assert!(!success, "a failed deletion fails the command");
    assert!(
        stderr.contains("failed to delete test-org/stuck"),
        "naming the repo, got:\n{stderr}"
    );
    assert!(
        stderr.contains("1 repo failed to delete"),
        "and counting it, got:\n{stderr}"
    );
    assert!(
        stdout.contains("Deleted 1 repo."),
        "the other was still deleted, got:\n{stdout}"
    );
    assert!(!repo_exists(dir.path(), "models--test-org--free"));
    assert!(repo_exists(dir.path(), "models--test-org--stuck"));
}

// -----------------------------------------------------------------------
// cache dedupe reclaims the duplicated copies (v0.12.6, issue #21)
// -----------------------------------------------------------------------

/// `du --json`'s `(size, duplicated_bytes)` for `repo_id`.
fn du_json_size_and_dup(hf_home: &std::path::Path, repo_id: &str) -> (u64, u64) {
    let entry = du_json_entry(hf_home, repo_id, "model");
    let field = |key: &str| {
        entry
            .get(key)
            .and_then(Value::as_u64)
            .unwrap_or_else(|| panic!("{key} u64 in {entry}"))
    };
    (field("size"), field("duplicated_bytes"))
}

#[test]
fn help_shows_cache_dedupe() {
    let (stdout, stderr, success) = run(hf_fm().args(["cache", "dedupe", "--help"]));
    assert!(success, "cache dedupe --help should succeed: {stderr}");
    for flag in ["--dry-run", "--yes", "--verify"] {
        assert!(
            stdout.contains(flag),
            "{flag} is documented, got:\n{stdout}"
        );
    }
    let (cache_help, _, _) = run(hf_fm().args(["cache", "--help"]));
    assert!(
        cache_help.contains("dedupe"),
        "listed under `cache`, got:\n{cache_help}"
    );
}

#[test]
fn cache_dedupe_dry_run_previews_and_changes_nothing() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--twice", "e1", "m.bin", 3072);

    let (stdout, stderr, success) =
        run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["cache", "dedupe", "--dry-run"]));
    assert!(success, "--dry-run should succeed: {stderr}");
    assert!(
        stdout.contains("up to 3.0 KiB  test-org/twice  (1 file)"),
        "the preview names the repo and its upper bound, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Up to 3.0 KiB in 1 file across 1 repo.")
            && stdout.contains("Dry run: nothing was compared or changed."),
        "and says nothing changed, got:\n{stdout}"
    );
    assert_eq!(
        du_json_size_and_dup(dir.path(), "test-org/twice"),
        (6144, 3072),
        "the copy is still there"
    );
}

#[test]
fn cache_dedupe_reclaims_every_copy_and_du_counts_each_file_once() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--a", "e1", "m.bin", 3072);
    stage_blob_and_copy(dir.path(), "models--test-org--b", "e2", "m.bin", 5120);
    let (total, listed, _) = du_repo_figures(dir.path(), "test-org/b");
    assert_eq!((total, listed), (10_240, 5120), "the copy before");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "dedupe", "--yes"]));
    assert!(success, "dedupe should succeed: {stderr}");
    assert!(
        stdout.contains("Reclaimed 8.0 KiB: 2 files replaced by hard links to their blobs."),
        "the result is what was reclaimed, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Compared 16.0 KiB in"),
        "both sides of each pair were read, got:\n{stdout}"
    );
    assert!(
        stderr.contains("deduplicating test-org/a"),
        "each repo is reported as it starts, got:\n{stderr}"
    );

    assert_eq!(du_json_size_and_dup(dir.path(), "test-org/a"), (3072, 0));
    assert_eq!(du_json_size_and_dup(dir.path(), "test-org/b"), (5120, 0));
    let (total, listed, _) = du_repo_figures(dir.path(), "test-org/b");
    assert_eq!(total, listed, "the repo now holds what it lists");

    let (again, again_err, again_ok) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "dedupe", "--yes"]));
    assert!(again_ok, "a second run should succeed: {again_err}");
    assert!(
        again.contains("Nothing to reclaim"),
        "a second run has nothing to do, got:\n{again}"
    );
}

#[test]
fn cache_dedupe_prints_the_repo_an_index_resolved_to_even_under_yes() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--large", "e1", "m.bin", 8192);
    stage_blob_and_copy(dir.path(), "models--test-org--small", "e2", "m.bin", 1024);

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "dedupe", "2", "--yes"]));
    assert!(success, "dedupe by index should succeed: {stderr}");
    assert!(
        stdout.contains("index 2 is test-org/small  (as listed by the last `du`)"),
        "the index is resolved aloud, got:\n{stdout}"
    );
    assert_eq!(
        du_json_size_and_dup(dir.path(), "test-org/small"),
        (1024, 0)
    );
    assert_eq!(
        du_json_size_and_dup(dir.path(), "test-org/large"),
        (16_384, 8192),
        "only the named repo is touched"
    );
}

/// What the maintainer's cache showed: two snapshot files of one length, but
/// only one blob, so the second holds bytes of its own. The plan counts both
/// ("up to"); the comparison links one and leaves the other, with its reason,
/// and a second run links nothing and says so.
#[test]
fn cache_dedupe_leaves_a_same_length_file_without_a_blob_and_says_so() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--layers", "e1", "a.bin", 4096);
    let snapshot = dir
        .path()
        .join("hub")
        .join("models--test-org--layers")
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::write(snapshot.join("b.bin"), vec![1_u8; 4096]).unwrap();

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "dedupe", "--yes"]));
    assert!(success, "dedupe should succeed: {stderr}");
    assert!(
        stdout.contains("up to 8.0 KiB  test-org/layers  (2 files)")
            && stdout.contains("Reclaimed 4.0 KiB: 1 file replaced by a hard link to its blob.")
            && stdout.contains("Left alone: 1 file (4.0 KiB):")
            && stdout.contains("b.bin: no blob of its length holds the same bytes"),
        "one linked, one left alone with its reason, got:\n{stdout}"
    );

    let (again, again_err, again_ok) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "dedupe", "--yes"]));
    assert!(again_ok, "a second run should succeed: {again_err}");
    assert!(
        again.contains("Nothing reclaimed: no candidate held the same bytes as a blob."),
        "a second run links nothing and says so, got:\n{again}"
    );
}

#[test]
fn cache_dedupe_refuses_a_dataset_and_an_uncached_repo_before_anything_changes() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--twice", "e1", "m.bin", 3072);
    stage_blob_and_copy(dir.path(), "datasets--test-org--d", "e2", "d.bin", 2048);

    for (bad, why) in [
        (
            "datasets/test-org/d",
            "is a dataset (this command takes models only)",
        ),
        ("test-org/absent", "test-org/absent is not cached"),
    ] {
        let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
            "cache",
            "dedupe",
            "test-org/twice",
            bad,
            "--yes",
        ]));
        assert!(!success, "{bad} must be refused, got:\n{stdout}");
        assert!(
            stderr.contains(why),
            "{bad}: expected {why:?}, got:\n{stderr}"
        );
    }
    assert_eq!(
        du_json_size_and_dup(dir.path(), "test-org/twice"),
        (6144, 3072),
        "a bad argument aborts before the good one is touched"
    );
}

/// A temporary link an interrupted run left beside a pointer is the only
/// thing to do: the preview names it, the run removes it and says that it
/// freed nothing, and the blob stays.
#[test]
fn cache_dedupe_removes_a_temporary_link_an_interrupted_run_left() {
    let dir = temp_hf_home();
    let repo = dir.path().join("hub").join("models--test-org--crashed");
    let blob = repo.join("blobs").join("e1");
    let snapshot = repo
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000");
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::write(&blob, vec![7_u8; 2048]).unwrap();
    std::fs::hard_link(&blob, snapshot.join("m.bin")).unwrap();
    let leftover = snapshot.join("m.bin.hf-fm-link.4242.tmp");
    std::fs::hard_link(&blob, &leftover).unwrap();

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "dedupe", "--yes"]));
    assert!(success, "dedupe should succeed: {stderr}");
    assert!(
        stdout.contains("(0 files, and 1 temporary link an interrupted run left, to remove)")
            && stdout.contains(
                "Removed 1 temporary link an interrupted run left (each a second name of its \
                 blob, so no bytes were freed)."
            ),
        "the leftover is named and removed, got:\n{stdout}"
    );
    assert!(!leftover.exists(), "the leftover is gone");
    assert!(blob.is_file() && snapshot.join("m.bin").is_file());
}

/// A repo whose download lock another process holds, with no partial file:
/// skipped with the advice to wait, not to clean partials, and the summary
/// does not claim the cache holds no copies.
#[test]
fn cache_dedupe_waits_for_a_download_whose_lock_is_held() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--busy", "e1", "m.bin", 3072);
    let lock_path = dir
        .path()
        .join("hub")
        .join(".locks")
        .join("models--test-org--busy")
        .join("e9.lock");
    std::fs::create_dir_all(lock_path.parent().unwrap()).unwrap();
    let lock = std::fs::File::create(&lock_path).unwrap();
    lock.lock().unwrap();

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "dedupe", "--yes"]));
    lock.unlock().unwrap();
    assert!(success, "dedupe should succeed: {stderr}");
    assert!(
        stdout.contains(
            "skipped test-org/busy: another process is downloading into the repo; \
             run this again when it is done"
        ) && !stdout.contains("clean-partial"),
        "the advice fits a running download, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Nothing else to reclaim.")
            && !stdout.contains("no snapshot file is a separate copy"),
        "and the summary does not contradict the skip, got:\n{stdout}"
    );
    assert_eq!(
        du_json_size_and_dup(dir.path(), "test-org/busy"),
        (6144, 3072)
    );
}

#[test]
fn cache_dedupe_leaves_a_repo_with_a_partial_download_alone() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--busy", "e1", "m.bin", 3072);
    std::fs::write(
        dir.path()
            .join("hub")
            .join("models--test-org--busy")
            .join("blobs")
            .join("e9.chunked.part"),
        [0_u8; 16],
    )
    .unwrap();

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "dedupe", "--yes"]));
    assert!(success, "dedupe should succeed: {stderr}");
    assert!(
        stdout.contains(
            "skipped test-org/busy: a download into the repo is in progress or was interrupted"
        ) && stdout.contains("hf-fm cache clean-partial test-org/busy"),
        "the repo is skipped with the way out, got:\n{stdout}"
    );
    assert!(
        stdout.contains("Nothing else to reclaim."),
        "the summary does not contradict the skip, got:\n{stdout}"
    );
}

#[test]
fn cache_dedupe_answered_no_changes_nothing() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--twice", "e1", "m.bin", 3072);

    let (stdout, stderr, success) = run_with_stdin(
        hf_fm().env("HF_HOME", dir.path()).args(["cache", "dedupe"]),
        "n\n",
    );
    assert!(success, "declining should succeed: {stderr}");
    assert!(
        stderr.contains("Reclaim up to 3.0 KiB? [y/N]") && stdout.contains("Aborted."),
        "the prompt states the bound, got:\n{stdout}\n{stderr}"
    );
    assert_eq!(
        du_json_size_and_dup(dir.path(), "test-org/twice"),
        (6144, 3072)
    );
}

#[test]
fn du_and_gc_point_to_cache_dedupe_only_for_model_copies() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "datasets--test-org--d", "e2", "d.bin", 2048);
    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    assert!(
        stdout.contains("are duplicated copies") && !stdout.contains("cache dedupe"),
        "dataset copies alone get no pointer to a models-only command, got:\n{stdout}"
    );

    stage_blob_and_copy(dir.path(), "models--test-org--twice", "e1", "m.bin", 10_240);
    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    assert!(
        stdout.contains("`hf-fm cache dedupe` replaces them with hard links to their blobs"),
        "the footer points to the command, got:\n{stdout}"
    );
    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/twice"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    assert!(
        stdout.contains("`hf-fm cache dedupe test-org/twice` replaces the duplicated copies"),
        "and so does the repo's drill-down, got:\n{stdout}"
    );
    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "gc",
        "--max-size",
        "1KiB",
        "--dry-run",
    ]));
    assert!(success, "gc --dry-run should succeed: {stderr}");
    assert!(
        stdout.contains("`hf-fm cache dedupe` reclaims them and keeps every model."),
        "and so does gc's preview, got:\n{stdout}"
    );
}

// -----------------------------------------------------------------------
// cache move: relocate a repo to another disk behind a link (v0.13.0)
// -----------------------------------------------------------------------

/// Whether the cache entry `folder` of `hf_home` is a link (a symlink, or a
/// Windows junction, which `std` reports as one).
fn entry_is_link(hf_home: &std::path::Path, folder: &str) -> bool {
    std::fs::symlink_metadata(hf_home.join("hub").join(folder))
        .is_ok_and(|meta| meta.file_type().is_symlink())
}

#[test]
fn cache_move_help_shows_flags() {
    let (stdout, stderr, success) = run(hf_fm().args(["cache", "move", "--help"]));
    assert!(success, "cache move --help failed: {stderr}");
    for flag in [
        "--back",
        "--keep-original",
        "--relink",
        "--yes",
        "--dry-run",
        "[DIR]",
    ] {
        assert!(stdout.contains(flag), "missing {flag} in:\n{stdout}");
    }
}

#[test]
fn cache_move_needs_a_dir_or_back_but_not_both() {
    let (_dir, _stdout, stderr, success) =
        run_isolated(hf_fm().args(["cache", "move", "test-org/a"]));
    assert!(!success, "a move needs a destination");
    assert!(
        stderr.contains("<DIR>"),
        "clap names the missing argument: {stderr}"
    );

    let (_dir, _stdout, stderr, success) =
        run_isolated(hf_fm().args(["cache", "move", "test-org/a", "somewhere", "--back"]));
    assert!(!success, "a destination and --back conflict");
    assert!(stderr.contains("cannot be used with"), "{stderr}");
}

#[test]
fn cache_move_dry_run_copies_and_changes_nothing() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--a", "e1", "model.bin", 4096);
    let disk = dir.path().join("disk");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "test-org/a"])
        .arg(&disk)
        .arg("--dry-run"));
    assert!(success, "cache move --dry-run should succeed: {stderr}");
    assert!(
        stdout.contains("Move test-org/a  (8.0 KiB, 2 files)"),
        "the preview names the repo and its footprint, got:\n{stdout}"
    );
    assert!(
        stdout.contains("does not exist yet and is created"),
        "{stdout}"
    );
    assert!(stdout.contains("the original is deleted"), "{stdout}");
    assert!(
        stdout.contains("Dry run: nothing was copied or changed."),
        "{stdout}"
    );
    assert!(!disk.exists(), "the destination is not created");
    assert!(!entry_is_link(dir.path(), "models--test-org--a"));
}

#[test]
fn cache_move_prompt_declined_changes_nothing() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--a", "e1", "model.bin", 4096);
    let disk = dir.path().join("disk");

    let (stdout, stderr, success) = run_with_stdin(
        hf_fm()
            .env("HF_HOME", dir.path())
            .args(["cache", "move", "test-org/a"])
            .arg(&disk),
        "n\n",
    );
    assert!(success, "a declined prompt is not an error: {stderr}");
    assert!(stdout.contains("Aborted."), "{stdout}");
    assert!(!disk.exists());
    assert!(!entry_is_link(dir.path(), "models--test-org--a"));
}

#[test]
fn cache_move_and_back_round_trip() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--a", "e1", "model.bin", 4096);
    let disk = dir.path().join("disk");
    let snapshot_file = dir
        .path()
        .join("hub")
        .join("models--test-org--a")
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000")
        .join("model.bin");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "test-org/a"])
        .arg(&disk)
        .arg("--yes"));
    assert!(success, "cache move should succeed: {stderr}");
    assert!(
        stdout.contains("Copied 2 files (8.0 KiB)") && stdout.contains("each verified by SHA-256"),
        "the result counts the files copied, got:\n{stdout}"
    );
    assert!(stdout.contains("Moved:"), "{stdout}");
    assert!(stdout.contains("Original deleted"), "{stdout}");
    assert!(
        entry_is_link(dir.path(), "models--test-org--a"),
        "the entry is a link"
    );
    assert!(
        disk.join("models--test-org--a")
            .join("blobs")
            .join("e1")
            .is_file()
    );
    assert_eq!(
        std::fs::read(&snapshot_file)
            .expect("read through the link")
            .len(),
        4096
    );

    // `du` marks it relocated and still counts its bytes.
    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--json"]));
    assert!(success, "du --json should succeed: {stderr}");
    let json = parse_json(&stdout);
    let entry = json
        .get("repos")
        .and_then(|repos| repos.get(0))
        .expect("one repo");
    assert_eq!(
        entry.get("size").and_then(Value::as_u64),
        Some(8192),
        "{json}"
    );
    assert!(
        entry.get("relocated_to").is_some_and(Value::is_string),
        "{json}"
    );
    assert!(
        json.get("move_leftover_bytes").is_none(),
        "nothing kept: {json}"
    );

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "move",
        "test-org/a",
        "--back",
        "--yes",
    ]));
    assert!(success, "cache move --back should succeed: {stderr}");
    assert!(
        stdout.contains("Move back into the cache test-org/a"),
        "{stdout}"
    );
    assert!(stdout.contains("Back in the cache at"), "{stdout}");
    assert!(
        !entry_is_link(dir.path(), "models--test-org--a"),
        "a directory again"
    );
    assert_eq!(std::fs::read(&snapshot_file).expect("read").len(), 4096);
    assert!(
        !disk.join("models--test-org--a").exists(),
        "the moved copy is deleted"
    );

    let (_stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "move",
        "test-org/a",
        "--back",
        "--yes",
    ]));
    assert!(!success, "a repo in the cache cannot move back");
    assert!(stderr.contains("not behind a link"), "{stderr}");
}

#[test]
fn cache_move_keep_original_is_reported_by_du() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--a", "e1", "model.bin", 4096);
    let disk = dir.path().join("disk");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "test-org/a"])
        .arg(&disk)
        .args(["--yes", "--keep-original"]));
    assert!(
        success,
        "cache move --keep-original should succeed: {stderr}"
    );
    assert!(stdout.contains("Original kept at"), "{stdout}");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    assert!(
        stdout.contains("Not counted above: 8.0 KiB in")
            && stdout.contains(".hf-fm-move")
            && stdout.contains(
                "(originals kept by `cache move --keep-original`, or left by an interrupted move); \
                 delete them when you no longer need them."
            ),
        "du states the kept original apart, in one sentence, got:\n{stdout}"
    );
    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--json"]));
    assert!(success, "du --json should succeed: {stderr}");
    let json = parse_json(&stdout);
    assert_eq!(
        json.get("move_leftover_bytes").and_then(Value::as_u64),
        Some(8192),
        "{json}"
    );
    assert_eq!(
        json.get("total_bytes").and_then(Value::as_u64),
        Some(8192),
        "not in the total: {json}"
    );
}

#[test]
fn cache_move_by_index_prints_the_repo_and_refuses_a_destination_in_the_cache() {
    let dir = temp_hf_home();
    stage_three_repos(dir.path());

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "1"])
        .arg(dir.path().join("hub").join("inside"))
        .arg("--yes"));
    assert!(!success, "a destination inside the cache is refused");
    assert!(
        stdout.contains("index 1 is test-org/large"),
        "the index's repo is printed first, got:\n{stdout}"
    );
    assert!(stderr.contains("inside the cache"), "{stderr}");
    assert!(repo_exists(dir.path(), "models--test-org--large"));
    assert!(!entry_is_link(dir.path(), "models--test-org--large"));
}

#[test]
fn cache_move_back_puts_back_an_entry_an_interrupted_move_set_aside() {
    let dir = temp_hf_home();
    stage_blob_and_copy(dir.path(), "models--test-org--a", "e1", "model.bin", 4096);
    let hub = dir.path().join("hub");
    let move_dir = hub.join(".hf-fm-move");
    let aside = move_dir.join("models--test-org--a.swap");
    std::fs::create_dir_all(&move_dir).expect("create move dir");
    // A move cut short after it set the entry aside: the aside is the only copy.
    std::fs::rename(hub.join("models--test-org--a"), &aside).expect("set aside");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    assert!(
        stderr.contains("warning: test-org/a is out of the cache")
            && stderr.contains(
                ", which may be its only copy; `hf-fm cache move test-org/a --back` puts it back \
                 (or rerun the move to resume it)"
            ),
        "du warns that the aside is the repo, got:\n{stderr}"
    );
    assert!(
        stdout.contains("put the repos named above back before deleting anything there")
            && !stdout.contains("delete them when you no longer need them"),
        "du never tells to delete a stranded repo, got:\n{stdout}"
    );
    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--json"]));
    assert!(success, "du --json should succeed: {stderr}");
    let json = parse_json(&stdout);
    let stranded = json
        .get("stranded_moves")
        .and_then(|s| s.get(0))
        .expect("one stranded repo");
    assert_eq!(
        stranded.get("repo_id").and_then(Value::as_str),
        Some("test-org/a"),
        "{json}"
    );

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args([
        "cache",
        "move",
        "test-org/a",
        "--back",
        "--yes",
    ]));
    assert!(success, "cache move --back should put it back: {stderr}");
    assert!(
        stdout.contains("which is the whole move") && stdout.contains("Nothing to copy."),
        "{stdout}"
    );
    assert!(stdout.contains("Back in the cache at"), "{stdout}");
    assert!(repo_exists(dir.path(), "models--test-org--a"));
    assert!(!entry_is_link(dir.path(), "models--test-org--a"));
    assert!(!move_dir.exists(), "nothing is left aside");

    let (_stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    assert!(!stderr.contains("out of the cache"), "{stderr}");
}

// -----------------------------------------------------------------------
// v0.14.0: links that name a volume (`\\?\Volume{GUID}\...`)
// -----------------------------------------------------------------------

/// A link that names a volume which is not connected (a disk unplugged)
/// prints its target as the absolute path it holds, says that its volume is
/// not connected, and tells the user that any drive letter will do. The
/// `junction` crate accepts a volume that does not exist, which stands in for
/// the unplugged disk.
#[cfg(windows)]
#[test]
fn a_link_to_a_volume_that_is_not_connected_says_so() {
    let dir = temp_hf_home();
    let hub = dir.path().join("hub");
    std::fs::create_dir_all(&hub).expect("create hub");
    let target =
        r"\\?\Volume{00000000-1111-2222-3333-444444444444}\hf-cache\models--test-org--absent";
    junction::create(target, hub.join("models--test-org--absent"))
        .expect("a junction to a volume that is not there");

    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du still exits 0 without --strict: {stderr}");
    let marker = format!("\u{2192} {target}  TARGET MISSING");
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("test-org/absent") && l.ends_with(&marker)),
        "the row names the target whole, got:\n{stdout}"
    );
    assert!(
        stdout.lines().any(|l| l
            == "  TARGET MISSING = 1 repo is behind a link that does not resolve, so its \
                bytes are not counted above. Reconnect the disk, under any drive letter, \
                since the link names the volume and not its letter; `hf-fm cache move <N> \
                <DIR> --relink` points the link at a copy made elsewhere, and `hf-fm cache \
                delete <N>` removes only the link."),
        "the footer asks for the disk, not its letter, got:\n{stdout}"
    );

    let entry = du_json_entry(dir.path(), "test-org/absent", "model");
    assert_eq!(
        entry.get("relocated_to").and_then(Value::as_str),
        Some(target),
        "--json names it whole too"
    );

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["du", "test-org/absent"]));
    assert!(success, "du <repo> should succeed: {stderr}");
    assert!(
        stdout.contains(
            "(TARGET MISSING): the volume it names is not connected, so none of its files \
             can be read"
        ),
        "the drill-down says why, got:\n{stdout}"
    );

    let (_stdout, stderr, success) =
        run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["cache", "path", "test-org/absent"]));
    assert!(!success, "cache path cannot give a path");
    assert!(
        stderr.contains(&format!(
            "test-org/absent is a link that does not resolve (it points to {target}; the \
             volume it names is not connected)"
        )),
        "and says why, got:\n{stderr}"
    );
}

// -----------------------------------------------------------------------
// v0.14.0: `status --strict`
// -----------------------------------------------------------------------

#[test]
fn status_help_shows_strict_flag() {
    let (stdout, _, success) = run(hf_fm().args(["status", "--help"]));
    assert!(success);
    assert!(stdout.contains("--strict"), "got:\n{stdout}");
}

/// `status --strict` prints the listing in full and then fails when a listed
/// repo's link does not resolve, as `du --strict` does, in text and in
/// `--json`. A live link, an empty cache and the target brought back pass.
#[test]
fn status_strict_fails_on_a_dangling_link_after_its_output() {
    let dir = temp_hf_home();
    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["status", "--strict"]));
    assert!(success, "an empty cache passes: {stderr}");
    assert!(stdout.contains("No models found"), "got:\n{stdout}");

    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };
    for args in [
        &["status", "--strict"][..],
        &["status", "--strict", "--json"][..],
    ] {
        let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(args));
        assert!(success, "a live link passes ({args:?}): {stderr}");
        assert!(stdout.contains("test-org/moved"), "got:\n{stdout}");
    }

    let away = dir.path().join("away");
    std::fs::rename(&target, &away).expect("the disk behind the link goes away");

    let (stdout, _stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("status"));
    assert!(success, "without --strict, status still exits 0");
    assert!(stdout.contains("TARGET MISSING"), "got:\n{stdout}");

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["status", "--strict"]));
    assert!(!success, "--strict fails on the dangling link");
    assert!(
        stdout
            .lines()
            .any(|l| l.contains("test-org/moved") && l.ends_with("  TARGET MISSING")),
        "after printing the listing, got:\n{stdout}"
    );
    assert!(
        stderr.contains("1 repo is behind a link that does not resolve (--strict)"),
        "and says why, got:\n{stderr}"
    );

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["status", "--strict", "--json"]));
    assert!(!success, "--strict --json fails too");
    let json = parse_json(&stdout);
    assert_eq!(
        json.pointer("/repos/0/target_missing"),
        Some(&Value::Bool(true)),
        "after printing valid JSON, got:\n{stdout}"
    );
    assert!(
        stderr.contains("(--strict)"),
        "the verdict is on stderr, got:\n{stderr}"
    );

    let (_stdout, stderr, success) =
        run(hf_fm()
            .env("HF_HOME", dir.path())
            .args(["status", "test-org/moved", "--strict"]));
    assert!(
        !success,
        "with a repo argument it fails, as without --strict"
    );
    assert!(
        stderr.contains("test-org/moved is a link that does not resolve"),
        "got:\n{stderr}"
    );

    std::fs::rename(&away, &target).expect("the disk comes back");
    let (_stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["status", "--strict"]));
    assert!(success, "and all is as before: {stderr}");
}

// -----------------------------------------------------------------------
// cache move --relink: point a link at a copy already in place (v0.14.0)
// -----------------------------------------------------------------------

/// The `SHA256` of 4096 zero bytes, the content `stage_blob_and_copy` writes:
/// a blob named by it is one the offline check can check.
const ZEROS_4096_SHA256: &str = "ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7";

/// Copies the tree at `from` to `to` as robocopy does by default: files
/// copied, links followed.
fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).expect("create the copy's directory");
    for entry in std::fs::read_dir(from).expect("read the tree") {
        let entry = entry.expect("read an entry");
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        if std::fs::metadata(&src).expect("stat an entry").is_dir() {
            copy_tree(&src, &dst);
        } else {
            std::fs::copy(&src, &dst).expect("copy a file");
        }
    }
}

/// Removes the directory link at `link`, never what it points at.
fn remove_dir_link(link: &std::path::Path) {
    if cfg!(windows) {
        std::fs::remove_dir(link).expect("remove the junction");
    } else {
        std::fs::remove_file(link).expect("remove the symlink");
    }
}

#[test]
fn cache_move_relink_conflicts_with_back_and_keep_original() {
    for flag in ["--back", "--keep-original"] {
        let (_dir, _stdout, stderr, success) = run_isolated(hf_fm().args([
            "cache",
            "move",
            "test-org/a",
            "somewhere",
            "--relink",
            flag,
        ]));
        assert!(!success, "--relink and {flag} conflict");
        assert!(stderr.contains("cannot be used with"), "{stderr}");
    }
}

/// The SSD-swap note, replayed: a repo moved to one disk, copied to another
/// by an outside tool, and the first disk gone.
#[test]
fn cache_move_relink_adopts_a_copy_after_the_disk_changed() {
    /// On Windows, `stdout` says how the new link is written: naming the
    /// volume, or holding the drive letter with the reason. Elsewhere a link
    /// holds a path and nothing is said.
    fn assert_link_form(stdout: &str) {
        let form = stdout.lines().find(|l| l.starts_with("  The link "));
        if cfg!(windows) {
            let form = form.unwrap_or_else(|| panic!("no link form line in:\n{stdout}"));
            assert!(
                (form.starts_with("  The link names the volume, \\\\?\\Volume{")
                    && form.ends_with("}\\, so it follows the disk under any drive letter."))
                    || (form.starts_with(
                        "  The link holds the drive letter, as links did before v0.14.0 ("
                    ) && form
                        .ends_with("); if the disk changes letter, give it this one back.")),
                "{form}"
            );
        } else {
            assert_eq!(form, None, "{stdout}");
        }
    }

    let dir = temp_hf_home();
    stage_blob_and_copy(
        dir.path(),
        "models--test-org--moved",
        ZEROS_4096_SHA256,
        "model.bin",
        4096,
    );
    let (old_disk, new_disk) = (dir.path().join("old-disk"), dir.path().join("new-disk"));
    let (_stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "test-org/moved"])
        .arg(&old_disk)
        .arg("--yes"));
    assert!(success, "cache move should succeed: {stderr}");
    let old = old_disk.join("models--test-org--moved");
    let copy = new_disk.join("models--test-org--moved");
    copy_tree(&old, &copy);

    // A copy that differs from the readable old target is refused.
    let extra = copy.join("snapshots").join("extra.txt");
    std::fs::write(&extra, b"x").expect("write an extra file");
    let (_stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "test-org/moved"])
        .arg(&new_disk)
        .args(["--relink", "--yes"]));
    assert!(!success, "a copy that differs is refused");
    assert!(stderr.contains("stale copy"), "{stderr}");
    assert!(stderr.contains(" (1 difference, first: "), "{stderr}");
    std::fs::remove_file(&extra).expect("remove the extra file");

    std::fs::rename(&old, dir.path().join("away")).expect("the old disk goes away");
    for command in ["du", "status"] {
        let (_stdout, _stderr, success) = run(hf_fm()
            .env("HF_HOME", dir.path())
            .args([command, "--strict"]));
        assert!(!success, "{command} --strict fails on the dangling link");
    }
    // The disk is still there, only the directory is gone: a link that names
    // the volume can tell, and either form points to `--relink`.
    let (stdout, _stderr, _success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    let footer = stdout
        .lines()
        .find(|l| l.starts_with("  TARGET MISSING = "))
        .unwrap_or_else(|| panic!("no footer in:\n{stdout}"));
    let entry = dir.path().join("hub").join("models--test-org--moved");
    let by_volume = std::fs::read_link(&entry).is_ok_and(|held| {
        // BORROW: explicit .to_string_lossy() for Path → str conversion
        held.to_string_lossy().starts_with(r"\\?\Volume{")
    });
    let advice = if by_volume {
        "Its volume is connected, so the directory was deleted, renamed or moved on it"
    } else {
        "Reconnect the disk under the same drive letter or mount point"
    };
    assert_eq!(
        footer,
        format!(
            "  TARGET MISSING = 1 repo is behind a link that does not resolve, so its bytes \
             are not counted above. {advice}; `hf-fm cache move <N> <DIR> --relink` points \
             the link at a copy made elsewhere, and `hf-fm cache delete <N>` removes only \
             the link."
        )
    );

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "test-org/moved"])
        .arg(&new_disk)
        .args(["--relink", "--dry-run"]));
    assert!(
        success,
        "cache move --relink --dry-run should succeed: {stderr}"
    );
    for line in [
        "  Relink test-org/moved  (8.0 KiB, 2 files, already in place)",
        "  Checked first, offline: 2 files (8.0 KiB) hashed against their SHA-256 names.",
        "  Dry run: nothing was hashed or changed.",
    ] {
        assert!(
            stdout.lines().any(|l| l == line),
            "missing line {line:?} in:\n{stdout}"
        );
    }
    assert!(
        stdout
            .lines()
            .any(|l| l.starts_with("    from  ") && l.ends_with("  (does not resolve)")),
        "{stdout}"
    );
    assert!(
        stdout
            .lines()
            .any(|l| l.starts_with("    to    ") && l.ends_with("models--test-org--moved")),
        "{stdout}"
    );
    assert!(
        stdout.contains(&format!(
            "  Then {} is pointed at the copy. Nothing is copied or deleted, so no free space is needed.",
            entry.display()
        )),
        "{stdout}"
    );
    assert_link_form(&stdout);
    assert!(
        std::fs::metadata(&entry).is_err(),
        "the dry run leaves the link dangling"
    );

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "test-org/moved"])
        .arg(&new_disk)
        .args(["--relink", "--yes"]));
    assert!(success, "cache move --relink should succeed: {stderr}");
    assert!(
        stdout
            .lines()
            .any(|l| l == "  Hashing 8.0 KiB in 2 files against their SHA-256 names"),
        "a line per step without a terminal, got:\n{stdout}"
    );
    assert!(
        stdout.contains("  [1/2] ") && stdout.contains("  [2/2] "),
        "{stdout}"
    );
    assert!(
        stdout.contains("  Checked 2 files (8.0 KiB) in ")
            && stdout.contains(" against their SHA-256 names."),
        "{stdout}"
    );
    assert!(
        stdout.lines().any(|l| l
            == "  Note: 1 snapshot file holds a separate copy of its blob; \
                `hf-fm cache dedupe test-org/moved` reclaims the space."),
        "an outside copy flattens hard links, got:\n{stdout}"
    );
    assert!(stdout.contains("  Relinked: "), "{stdout}");
    assert_link_form(&stdout);
    assert!(!stdout.contains("Not checked"), "{stdout}");
    let through_link = entry
        .join("snapshots")
        .join("fake0000000000000000000000000000000000000")
        .join("model.bin");
    assert_eq!(
        std::fs::read(&through_link)
            .expect("read through the new link")
            .len(),
        4096
    );
    for command in ["du", "status"] {
        let (_stdout, stderr, success) = run(hf_fm()
            .env("HF_HOME", dir.path())
            .args([command, "--strict"]));
        assert!(success, "{command} --strict passes once relinked: {stderr}");
    }
}

#[test]
fn cache_move_relink_names_what_it_cannot_check() {
    let dir = temp_hf_home();
    // `e1` is no SHA-256: a git-stored file, as far as the check can tell.
    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };
    let new_disk = dir.path().join("new-disk");
    copy_tree(&target, &new_disk.join("models--test-org--moved"));

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "test-org/moved"])
        .arg(&new_disk)
        .args(["--relink", "--yes"]));
    assert!(success, "cache move --relink should succeed: {stderr}");
    assert!(
        stdout
            .lines()
            .any(|l| l
                == "  Nothing here can be checked offline: 2 files no SHA-256 name can check."),
        "{stdout}"
    );
    // Nothing was hashed, so no "Checked" line, in the progress or the result.
    assert!(
        stdout.lines().any(|l| l == "  Swapping the link."),
        "{stdout}"
    );
    assert!(
        !stdout.lines().any(|l| l.starts_with("  Checked")),
        "{stdout}"
    );
    // Not even the one line per file that piped output prints while hashing.
    assert!(
        !stdout.lines().any(|l| l.starts_with("  Hashing")),
        "{stdout}"
    );
    assert!(
        stdout.lines().any(|l| l
            == "  Not checked: 2 files no SHA-256 name covers, such as git-stored files; \
                `hf-fm cache verify test-org/moved` checks the repo against the Hub."),
        "{stdout}"
    );
    assert!(
        stdout.contains("(resolves, and the copy matches it file for file)"),
        "{stdout}"
    );
    assert!(
        stdout.contains("  The old target is left at ")
            && stdout.contains("(a relink deletes nothing)."),
        "{stdout}"
    );
    assert!(
        target.join("blobs").join("e1").is_file(),
        "nothing is deleted"
    );
}

#[test]
fn du_warns_about_a_relink_cut_short_and_the_next_relink_finishes_it() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };
    let hub = dir.path().join("hub");
    let move_dir = hub.join(".hf-fm-move");
    let new_link = move_dir.join("models--test-org--moved.relink");
    std::fs::create_dir_all(&move_dir).expect("create the move dir");
    assert!(try_dir_link(&target, &new_link), "a link like the entry's");
    // Cut short after the old link was removed.
    remove_dir_link(&hub.join("models--test-org--moved"));

    let (_stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).arg("du"));
    assert!(success, "du should succeed: {stderr}");
    assert!(
        stderr.contains(&format!(
            "warning: test-org/moved is out of the cache: an interrupted relink left its new link \
             at {}, which holds none of its bytes; rerun the relink, or any `hf-fm cache move` \
             of the repo, to rename the link into place",
            new_link.display()
        )),
        "got:\n{stderr}"
    );
    let (stdout, stderr, success) = run(hf_fm().env("HF_HOME", dir.path()).args(["du", "--json"]));
    assert!(success, "du --json should succeed: {stderr}");
    let json = parse_json(&stdout);
    let stranded = json
        .get("stranded_moves")
        .and_then(|s| s.get(0))
        .expect("one stranded repo");
    assert_eq!(
        stranded.get("new_link").and_then(Value::as_bool),
        Some(true),
        "{json}"
    );

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "test-org/moved"])
        .arg(dir.path().join("elsewhere"))
        .args(["--relink", "--yes"]));
    assert!(success, "the relink finishes it: {stderr}");
    // `mklink /J` wrote the new link with the drive letter, so on Windows the
    // relink also makes it name the volume (unless `mountvol` names none);
    // elsewhere finishing is all.
    let whole = stdout.contains("it is renamed into place, which is the whole relink.");
    let first = stdout.contains("it is renamed into place first.");
    assert!(
        if cfg!(windows) { whole || first } else { whole },
        "{stdout}"
    );
    assert!(
        stdout.contains("  Recovered: renamed into place the new link an interrupted relink left."),
        "{stdout}"
    );
    assert!(entry_is_link(dir.path(), "models--test-org--moved"));
    assert!(!move_dir.exists(), "nothing is left in the move dir");
}

/// A plain `cache move` of a repo whose relink was cut short says, in its
/// preview, that it renames the relink's new link into place first.
#[test]
fn cache_move_preview_names_a_relink_cut_short() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };
    let hub = dir.path().join("hub");
    let move_dir = hub.join(".hf-fm-move");
    std::fs::create_dir_all(&move_dir).expect("create the move dir");
    assert!(try_dir_link(
        &target,
        &move_dir.join("models--test-org--moved.relink")
    ));
    remove_dir_link(&hub.join("models--test-org--moved"));

    let (stdout, stderr, success) = run(hf_fm()
        .env("HF_HOME", dir.path())
        .args(["cache", "move", "test-org/moved"])
        .arg(dir.path().join("elsewhere"))
        .arg("--dry-run"));
    assert!(success, "the dry run should succeed: {stderr}");
    let line = format!(
        "  An interrupted relink left its new link in {}: it is renamed into place, which is \
         the whole move.",
        move_dir.display()
    );
    assert!(
        stdout.lines().any(|l| l == line),
        "missing line {line:?} in:\n{stdout}"
    );
}

/// A junction made before v0.14.0 holds the drive letter; relinking it onto
/// the copy it already leads to rewrites it to name the volume, and says that
/// only its form changes. A second relink has nothing to do.
#[cfg(windows)]
#[test]
fn cache_move_relink_rewrites_a_lettered_link_to_name_the_volume() {
    let dir = temp_hf_home();
    let Some(target) = stage_relocated_repo(dir.path(), "models--test-org--moved") else {
        return;
    };
    let entry = dir.path().join("hub").join("models--test-org--moved");
    let relink = || {
        let mut command = hf_fm();
        command
            .env("HF_HOME", dir.path())
            .args(["cache", "move", "test-org/moved"])
            .arg(dir.path().join("elsewhere"))
            .arg("--relink");
        command
    };
    let (stdout, stderr, success) = run(relink().arg("--dry-run"));
    if !success && stderr.contains("(nothing to relink)") {
        eprintln!("skipped: mountvol names no volume here, so the link keeps its letter");
        return;
    }
    assert!(success, "the dry run should succeed: {stderr}");
    let canonical = std::fs::canonicalize(&target).expect("canonicalize the target");
    // BORROW: explicit .to_string_lossy() for Path → str conversion
    let lettered = canonical.to_string_lossy();
    let lettered = lettered.strip_prefix(r"\\?\").unwrap_or(&lettered);
    for line in [
        format!(
            "    at    {lettered}  (the link already leads there; only how it is written changes)"
        ),
        format!(
            "  Then {} is written again to name the same copy. Nothing is copied or deleted, so \
             no free space is needed.",
            entry.display()
        ),
    ] {
        assert!(
            stdout.lines().any(|l| l == line),
            "missing line {line:?} in:\n{stdout}"
        );
    }

    let (stdout, stderr, success) = run(relink().arg("--yes"));
    assert!(success, "the relink should succeed: {stderr}");
    assert!(stdout.contains("  Relinked: "), "{stdout}");
    assert!(!stdout.contains("The old target is left"), "{stdout}");
    let held = std::fs::read_link(&entry).expect("read the new link");
    assert!(
        // BORROW: explicit .to_string_lossy() for Path → str conversion
        held.to_string_lossy().starts_with(r"\\?\Volume{"),
        "{}",
        held.display()
    );

    let (_stdout, stderr, success) = run(relink().arg("--yes"));
    assert!(!success, "a second relink has nothing to do");
    assert!(stderr.contains("(nothing to relink)"), "{stderr}");
}
