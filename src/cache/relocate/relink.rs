// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pointing a cached repo's link at a copy already in place (new in
//! v0.14.0).
//!
//! [`plan_relink`] checks a relink without writing or hashing anything: the
//! cache entry must be a link, whether or not it resolves, and
//! `<DIR>/<folder>` a cached repo outside the cache. Where the link still
//! resolves, the copy must hold what it leads to, so a stale copy back on an
//! old drive letter is caught. [`apply_move`](super::apply_move) performs the
//! relink, copying nothing and deleting nothing: each file of the copy that a
//! `SHA256` name can check is hashed against it, offline; the new link is made
//! at `<cache>/.hf-fm-move/<folder>.relink` and the tree read through it must
//! be the copy's; then the old link is removed, which never touches what it
//! pointed at, and the new one is renamed onto the entry.
//!
//! A relink cut short leaves the entry and a `.relink` link, which the next
//! run deletes, or the `.relink` link alone, already checked, which the next
//! run (a relink or any move of the repo) renames into place
//! ([`MoveRecovery::FinishRelink`]).

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

use super::{
    ASIDE_SUFFIX, COPY_BLOCK, Entry, EntryKind, MoveEvent, MoveKind, MoveOriginal, MovePlan,
    MoveRecovery, MoveReport, RELINK_SUFFIX, STAGING_SUFFIX, blob_name, blob_name_mismatch,
    count_entries, create_dir_link, download_in_progress_at, fresh_download_in_progress, hash_file,
    holds_repo, is_empty_dir, is_inside, is_network_path, link_destination, link_escapes,
    move_dir_child, remove_dir_link, rename_error, same_dir, same_tree, strip_verbatim_prefix,
    walk,
};
use crate::cache_layout::RepoType;
use crate::error::FetchError;

/// Plans pointing the link of the cached repo `repo_id` of type `repo_type`
/// at `<dir>/<folder>`, a copy of the repo already there, without copying
/// anything (new in v0.14.0).
///
/// Reads only, and hashes nothing: [`apply_move`](super::apply_move) hashes
/// [`MovePlan::bytes_to_hash`] before it touches the link. The cache entry
/// must be a link, whether or not it resolves. Where it resolves, the copy
/// must hold what it leads to, path for path and length for length, a link
/// matching a file of the length it resolves to (as a copy tool that follows
/// links leaves it). The plan's [`kind`](MovePlan::kind) is
/// [`MoveKind::Relink`], its [`source`](MovePlan::source) and
/// [`destination`](MovePlan::destination) are the copy, and its
/// [`bytes_to_copy`](MovePlan::bytes_to_copy) is `0`. When an interrupted
/// relink to that copy left its new link to rename into place, that is the
/// whole relink ([`MoveKind::Finish`]).
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if `repo_id` could name a path
/// outside the cache.
/// Returns [`FetchError::InvalidArgument`] if the repo is not cached, if its
/// cache entry is a directory and not a link, or if it already links to the
/// copy in the form a new link would take (on Windows, a link that holds the
/// drive letter where it could name the volume is migrated instead).
/// Returns [`FetchError::InvalidArgument`] if an interrupted move of the repo
/// is pending, or if something other than an interrupted relink's new link
/// is at `<cache>/.hf-fm-move/<folder>.relink`.
/// Returns [`FetchError::InvalidArgument`] if `<dir>/<folder>` does not
/// exist, does not resolve to a directory named like the repo's cache folder,
/// holds neither `blobs/` nor `snapshots/`, is on a network share, or is
/// inside the cache.
/// Returns [`FetchError::InvalidArgument`] if a download into the repo is in
/// progress or was interrupted.
/// Returns [`FetchError::InvalidArgument`] if a link inside the copy points
/// outside it or does not resolve.
/// Returns [`FetchError::InvalidArgument`] if the link resolves and the copy
/// does not hold what it leads to.
/// Returns [`FetchError::Io`] if the cache directory cannot be determined or
/// a directory cannot be read.
pub fn plan_relink(repo_type: RepoType, repo_id: &str, dir: &Path) -> Result<MovePlan, FetchError> {
    relink_in(&super::super::hf_cache_dir()?, repo_type, repo_id, dir)
}

/// [`plan_relink`] for the cache at `cache_dir`.
pub(super) fn relink_in(
    cache_dir: &Path,
    repo_type: RepoType,
    repo_id: &str,
    dir: &Path,
) -> Result<MovePlan, FetchError> {
    let address = repo_type.address(repo_id);
    if !crate::cache_layout::is_safe_repo_filename(repo_id) {
        return Err(FetchError::InvalidArgument(format!(
            "{address} is not a valid repo ID (refusing to relink outside the cache)"
        )));
    }
    let folder = crate::cache_layout::repo_folder_name_for(repo_type, repo_id);
    let entry = crate::cache_layout::repo_dir_for(cache_dir, repo_type, repo_id);
    let pending = move_dir_child(cache_dir, &folder, ASIDE_SUFFIX);
    if std::fs::symlink_metadata(&pending).is_ok() {
        return Err(FetchError::InvalidArgument(format!(
            "an interrupted move of {address} left {} (finish that move, or move the repo back, before relinking it)",
            pending.display()
        )));
    }
    let relink = move_dir_child(cache_dir, &folder, RELINK_SUFFIX);
    let recovery = relink_recovery(&entry, &relink);
    if recovery.is_none() && !relink_name_free(&relink) {
        return Err(in_the_way(&relink));
    }

    // The link as it is, or as it is once the new link an interrupted relink
    // left is renamed into place.
    let current = if recovery.is_some() { &relink } else { &entry };
    let meta = std::fs::symlink_metadata(current).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            FetchError::InvalidArgument(format!("{address} is not cached"))
        } else {
            FetchError::Io {
                // BORROW: explicit .clone() for owned PathBuf
                path: current.clone(),
                source: e,
            }
        }
    })?;
    if !meta.file_type().is_symlink() {
        return Err(FetchError::InvalidArgument(format!(
            "{address} is a directory in the cache, not a link (a relink only points a link elsewhere; a move copies the repo)"
        )));
    }
    let from_resolves = current.exists();
    let from = if from_resolves {
        std::fs::canonicalize(current)
            .map(strip_verbatim_prefix)
            .map_err(|e| {
                FetchError::InvalidArgument(format!("failed to resolve the link of {address}: {e}"))
            })?
    } else {
        // BORROW: explicit .clone() for owned PathBuf
        link_destination(current).unwrap_or_else(|| current.clone())
    };

    let copy = resolve_copy(&dir.join(&folder), &folder, cache_dir, &address)?;
    let (volume, link_fallback) = super::volume::resolve(&copy);
    let link_target = volume.as_ref().map_or_else(
        // BORROW: explicit .clone() for owned PathBuf
        || copy.clone(),
        |volume| volume.apply(&copy),
    );
    // A link already to the copy is left alone, unless it holds the drive
    // letter where it could name the volume: relinking it onto its own
    // target migrates it. Without a volume name, nothing would change.
    let finish = from_resolves
        && same_dir(&from, &copy)
        && (link_fallback.is_some() || holds(current, &link_target));
    if finish && recovery.is_none() {
        return Err(FetchError::InvalidArgument(format!(
            "{address} already links to {} (nothing to relink)",
            copy.display()
        )));
    }
    let kind = if finish {
        MoveKind::Finish
    } else {
        MoveKind::Relink {
            // BORROW: explicit .clone() for owned PathBuf
            from: from.clone(),
            from_resolves,
        }
    };
    // Never used: a relink copies nothing. Named like a move's, beside the
    // copy, so that nothing could read it as the copy itself.
    // BORROW: explicit .to_path_buf() for owned PathBuf
    let staging_parent = copy
        .parent()
        .map_or_else(|| cache_dir.to_path_buf(), Path::to_path_buf);
    let mut plan = MovePlan {
        repo_type,
        // BORROW: explicit .to_owned() for &str → owned String
        repo_id: repo_id.to_owned(),
        kind,
        entry,
        // BORROW: explicit .clone() for owned PathBuf
        source: copy.clone(),
        // BORROW: explicit .clone() for owned PathBuf
        destination: copy.clone(),
        staging: move_dir_child(&staging_parent, &folder, STAGING_SUFFIX),
        aside: relink,
        creates_parent: false,
        files: 0,
        bytes: 0,
        bytes_staged: 0,
        hard_links: 0,
        symlinks: 0,
        available_space: None,
        same_volume: false,
        recovery,
        stale_staging: None,
        link_target: (!finish).then_some(link_target),
        link_fallback: if finish { None } else { link_fallback },
        files_to_hash: 0,
        bytes_to_hash: 0,
        unchecked_files: 0,
        // BORROW: explicit .to_path_buf() for owned PathBuf
        cache_dir: cache_dir.to_path_buf(),
        folder,
        // BORROW: explicit .to_path_buf() for owned PathBuf
        requested_dir: Some(dir.to_path_buf()),
        entries: Vec::new(),
        flattened_links: 0,
        volume,
    };
    if finish {
        return Ok(plan);
    }

    if download_in_progress_at(cache_dir, &plan.folder, &plan.source) {
        return Err(FetchError::InvalidArgument(format!(
            "a download into {address} is in progress or was interrupted \
             (a partial download, or a download lock another process holds)"
        )));
    }
    plan.entries = walk(&plan.source)?;
    check_copy_links(&plan, &address)?;
    if from_resolves {
        let old = walk(&from)?;
        let (differences, flattened) = compare_trees(&from, &old, &plan.source, &plan.entries);
        if let Some(first) = differences.first() {
            return Err(FetchError::InvalidArgument(format!(
                "the copy at {} differs from {}, where the link of {address} leads now \
                 ({} {}, first: {}; if {} is a stale copy, as when an old disk \
                 takes its drive letter back, disconnect or rename it and run again)",
                plan.source.display(),
                from.display(),
                differences.len(),
                if differences.len() == 1 {
                    "difference"
                } else {
                    "differences"
                },
                first.display(),
                from.display()
            )));
        }
        plan.flattened_links = flattened;
    }
    count_entries(&mut plan);
    let checks = CheckPlan::of(&plan.entries);
    plan.files_to_hash = checks.files_to_hash();
    plan.bytes_to_hash = checks.bytes_to_hash(&plan.entries);
    plan.unchecked_files = checks.unchecked_files();
    Ok(plan)
}

/// The copy at `named` (`<DIR>/<folder>`), as its canonical path, once it
/// has passed the checks a relink needs: a directory named `folder`, holding
/// `blobs/` or `snapshots/`, on a local volume, and outside the cache at
/// `cache_dir`.
fn resolve_copy(
    named: &Path,
    folder: &str,
    cache_dir: &Path,
    address: &str,
) -> Result<PathBuf, FetchError> {
    let copy = std::fs::canonicalize(named)
        .map(strip_verbatim_prefix)
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                FetchError::InvalidArgument(format!(
                    "{} does not exist (nothing to relink {address} to)",
                    named.display()
                ))
            } else {
                FetchError::Io {
                    // BORROW: explicit .to_path_buf() for owned PathBuf
                    path: named.to_path_buf(),
                    source: e,
                }
            }
        })?;
    if copy.file_name().and_then(std::ffi::OsStr::to_str) != Some(folder) {
        return Err(FetchError::InvalidArgument(format!(
            "{} leads to {} (not a directory named {folder}); refusing to relink {address} to it",
            named.display(),
            copy.display()
        )));
    }
    if is_network_path(&copy) {
        return Err(FetchError::InvalidArgument(format!(
            "{} is on a network share, which a junction cannot lead to (copy the repo to a local volume)",
            copy.display()
        )));
    }
    if !holds_repo(&copy) {
        return Err(FetchError::InvalidArgument(format!(
            "{} holds no blobs/ or snapshots/ directory (not a cached repo); refusing to relink {address} to it",
            copy.display()
        )));
    }
    if is_inside(&copy, cache_dir) {
        return Err(FetchError::InvalidArgument(format!(
            "{} is inside the cache (the copy must be outside {})",
            copy.display(),
            cache_dir.display()
        )));
    }
    Ok(copy)
}

/// Refuses a copy holding a link that points outside it, or one that does
/// not resolve: the cache would rely on what the copy does not hold.
fn check_copy_links(plan: &MovePlan, address: &str) -> Result<(), FetchError> {
    let links: Vec<(&Path, &Path)> = plan
        .entries
        .iter()
        .filter_map(|e| match &e.kind {
            // BORROW: explicit .as_path() for &PathBuf → &Path
            EntryKind::Link { target } => Some((e.rel.as_path(), target.as_path())),
            EntryKind::Dir | EntryKind::File { .. } => None,
        })
        .collect();
    let escaping: Vec<String> = links
        .iter()
        .filter(|(rel, target)| link_escapes(rel, target))
        .map(|(rel, target)| format!("{} -> {}", rel.display(), target.display()))
        .collect();
    if let Some(first) = escaping.first() {
        return Err(FetchError::InvalidArgument(format!(
            "the copy at {} holds {} link(s) pointing outside it (first: {first}; refusing to relink {address} to it)",
            plan.source.display(),
            escaping.len()
        )));
    }
    let dangling: Vec<&Path> = links
        .iter()
        .filter(|(rel, _)| !plan.source.join(rel).exists())
        .map(|(rel, _)| *rel)
        .collect();
    if let Some(first) = dangling.first() {
        return Err(FetchError::InvalidArgument(format!(
            "the copy at {} holds {} link(s) that do not resolve (first: {}; refusing to relink {address} to it)",
            plan.source.display(),
            dangling.len(),
            first.display()
        )));
    }
    Ok(())
}

/// The paths where the tree `old`, walked at `old_root`, and the tree `copy`,
/// walked at `copy_root`, differ, and the number of links of `old` that are
/// files in `copy`. Paths and lengths are compared, not modification times,
/// which a copy made by another tool may not keep. A link and a file match
/// when the file has the length of what the link resolves to.
fn compare_trees(
    old_root: &Path,
    old: &[Entry],
    copy_root: &Path,
    copy: &[Entry],
) -> (Vec<PathBuf>, usize) {
    let in_copy: HashMap<&Path, &EntryKind> = copy
        .iter()
        // BORROW: explicit .as_path() for &PathBuf → &Path map key
        .map(|e| (e.rel.as_path(), &e.kind))
        .collect();
    let mut differences: Vec<PathBuf> = Vec::new();
    let mut flattened: usize = 0;
    // EXPLICIT: collects the differences and counts the flattened links in one pass
    for e in old {
        // BORROW: explicit .as_path() for &PathBuf → &Path map key
        let same = match (in_copy.get(e.rel.as_path()), &e.kind) {
            (Some(EntryKind::Dir), EntryKind::Dir) => true,
            (Some(EntryKind::File { len: a, .. }), EntryKind::File { len: b, .. }) => a == b,
            (Some(EntryKind::Link { target: a }), EntryKind::Link { target: b }) => a == b,
            (Some(EntryKind::File { len, .. }), EntryKind::Link { .. }) => {
                let matched = resolved_file_len(&old_root.join(&e.rel)) == Some(*len);
                if matched {
                    flattened += 1;
                }
                matched
            }
            (Some(EntryKind::Link { .. }), EntryKind::File { len, .. }) => {
                resolved_file_len(&copy_root.join(&e.rel)) == Some(*len)
            }
            _ => false,
        };
        if !same {
            // BORROW: explicit .clone() for owned PathBuf
            differences.push(e.rel.clone());
        }
    }
    let in_old: HashSet<&Path> = old
        .iter()
        // BORROW: explicit .as_path() for &PathBuf → &Path set key
        .map(|e| e.rel.as_path())
        .collect();
    differences.extend(
        copy.iter()
            // BORROW: explicit .as_path() for &PathBuf → &Path set key
            .filter(|e| !in_old.contains(e.rel.as_path()))
            // BORROW: explicit .clone() for owned PathBuf
            .map(|e| e.rel.clone()),
    );
    (differences, flattened)
}

/// The length of the regular file `path` leads to, following links; `None`
/// when it leads nowhere, or to something else.
fn resolved_file_len(path: &Path) -> Option<u64> {
    std::fs::metadata(path)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|meta| meta.len())
}

/// What the offline check does with one entry of the copy.
// EXHAUSTIVE: internal to the check; this module owns and matches all variants
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    /// Neither checked nor counted: outside `blobs/` and `snapshots/`, empty,
    /// or not a regular file.
    Skip,
    /// Counted as unchecked without being read: a blob named by a git hash,
    /// or a snapshot file of no `SHA256`-named blob's length.
    Unchecked,
    /// Hashed and compared with its own name: a blob named by 64 hex digits,
    /// its `SHA256` or its `SHA256` git object ID.
    HashBlob,
    /// Hashed and compared with the names of the `SHA256`-named blobs of its
    /// length: a snapshot file.
    HashSnapshot,
    /// The same physical file as the earlier entry at this index, hashed or
    /// counted there, whose outcome it takes.
    SameAs(usize),
}

/// What the offline check found for one entry.
// EXHAUSTIVE: internal to the check; this module owns and matches all variants
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    /// Its bytes hash to the name they are checked against, as a `SHA256` or
    /// as a `SHA256` git object ID.
    Checked,
    /// No `SHA256` name can check it.
    Unchecked,
    /// Its bytes do not hash to the name they are checked against: a
    /// blob's own name, or for a snapshot file the name of any blob of its
    /// length, when no blob of that length is named by a git hash.
    Mismatch,
}

/// The offline check of a copy, planned from its walked tree alone.
struct CheckPlan {
    // One action per entry of the tree, in its order.
    actions: Vec<Action>,
    // The names of the blobs named by a `SHA256`, by length.
    hex_names: HashMap<u64, HashSet<String>>,
    // The lengths of the blobs named otherwise (by a git hash).
    other_lens: HashSet<u64>,
}

impl CheckPlan {
    /// Plans the check of the tree `entries`, from names and lengths only.
    fn of(entries: &[Entry]) -> Self {
        let mut hex_names: HashMap<u64, HashSet<String>> = HashMap::new();
        let mut other_lens: HashSet<u64> = HashSet::new();
        // EXPLICIT: sorts each non-empty blob into one of two indexes
        for e in entries {
            let (EntryKind::File { len, .. }, Some(name)) = (&e.kind, blob_name(&e.rel)) else {
                continue;
            };
            if *len == 0 {
                continue;
            }
            if super::super::is_sha256_hex(name) {
                // BORROW: explicit .to_owned() for &str → owned String
                hex_names.entry(*len).or_default().insert(name.to_owned());
            } else {
                other_lens.insert(*len);
            }
        }
        let mut actions: Vec<Action> = Vec::with_capacity(entries.len());
        // EXPLICIT: an action may refer to an earlier one, already pushed
        for e in entries {
            let action = match &e.kind {
                EntryKind::File { len, link_to, .. }
                    if *len > 0 && (blob_name(&e.rel).is_some() || is_snapshot_file(&e.rel)) =>
                {
                    let first = link_to.filter(|i| {
                        matches!(
                            actions.get(*i),
                            Some(Action::HashBlob | Action::HashSnapshot | Action::Unchecked)
                        )
                    });
                    match (first, blob_name(&e.rel)) {
                        (Some(i), _) => Action::SameAs(i),
                        (None, Some(name)) if super::super::is_sha256_hex(name) => Action::HashBlob,
                        (None, None) if hex_names.contains_key(len) => Action::HashSnapshot,
                        // A blob named by a git hash, or a snapshot file of
                        // no `SHA256`-named blob's length.
                        (None, _) => Action::Unchecked,
                    }
                }
                EntryKind::File { .. } | EntryKind::Dir | EntryKind::Link { .. } => Action::Skip,
            };
            actions.push(action);
        }
        Self {
            actions,
            hex_names,
            other_lens,
        }
    }

    /// Files the check hashes.
    fn files_to_hash(&self) -> usize {
        self.actions
            .iter()
            .filter(|a| matches!(a, Action::HashBlob | Action::HashSnapshot))
            .count()
    }

    /// Bytes those files hold, read from `entries`, the tree planned.
    fn bytes_to_hash(&self, entries: &[Entry]) -> u64 {
        entries
            .iter()
            .zip(&self.actions)
            .filter_map(|(e, action)| match (action, &e.kind) {
                (Action::HashBlob | Action::HashSnapshot, EntryKind::File { len, .. }) => {
                    Some(*len)
                }
                _ => None,
            })
            .fold(0_u64, u64::saturating_add)
    }

    /// Files counted as unchecked without being read, hard-linked names
    /// included.
    fn unchecked_files(&self) -> usize {
        self.actions
            .iter()
            .filter(|action| match action {
                Action::Unchecked => true,
                Action::SameAs(i) => matches!(self.actions.get(*i), Some(Action::Unchecked)),
                Action::Skip | Action::HashBlob | Action::HashSnapshot => false,
            })
            .count()
    }

    /// What hashing the snapshot file at `path`, of length `len`, to `digest`
    /// shows. It is read again, for its git object ID, only when no blob of
    /// its length is named by `digest`.
    ///
    /// # Errors
    ///
    /// Returns [`std::io::Error`] if the file has to be read again and cannot
    /// be.
    fn judge_snapshot(
        &self,
        len: u64,
        digest: &str,
        path: &Path,
    ) -> Result<Outcome, std::io::Error> {
        let names = self.hex_names.get(&len);
        if names.is_some_and(|names| names.contains(digest)) {
            return Ok(Outcome::Checked);
        }
        let object_id = crate::checksum::git_sha256_hex_of_file(path)?;
        let named_by_git = names
            .zip(object_id)
            .is_some_and(|(names, id)| names.contains(&id));
        Ok(if named_by_git {
            Outcome::Checked
        } else if self.other_lens.contains(&len) {
            Outcome::Unchecked
        } else {
            Outcome::Mismatch
        })
    }
}

/// Whether `rel` (relative to the repo directory) is under `snapshots/`.
fn is_snapshot_file(rel: &Path) -> bool {
    let mut components = rel.components();
    matches!(components.next(), Some(Component::Normal(dir)) if dir == "snapshots")
        && components.next().is_some()
}

/// Performs a [`MoveKind::Relink`] plan, for
/// [`apply_move_with_progress`](super::apply_move_with_progress), which
/// documents it.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if the cache changed since the
/// plan into a different relink, or in any of the ways [`plan_relink`]
/// refuses.
/// Returns [`FetchError::InvalidArgument`] if a file of the copy does not
/// hash to the blob name it is checked against, if the copy changed while it
/// was checked, or if a link to it does not read as the copy.
/// Returns [`FetchError::Io`] if the new link cannot be made, the old one
/// removed, or the new one renamed onto the entry, or on any other
/// filesystem failure.
pub(super) fn apply_relink<F>(plan: &MovePlan, on_event: &mut F) -> Result<MoveReport, FetchError>
where
    F: FnMut(MoveEvent<'_>),
{
    let address = plan.repo_type.address(&plan.repo_id);
    let changed = || {
        FetchError::InvalidArgument(format!(
            "{address} changed since the relink was planned (plan it again)"
        ))
    };
    let mut report = MoveReport {
        recovered: plan.recovery,
        ..MoveReport::default()
    };
    let relink = move_dir_child(&plan.cache_dir, &plan.folder, RELINK_SUFFIX);
    if plan.recovery == Some(MoveRecovery::FinishRelink) {
        finish_relink(&plan.entry, &relink)?;
    }
    let Some(dir) = plan.requested_dir.as_deref() else {
        return Err(changed());
    };

    // The cache may have changed since the plan; what is done is what it is now.
    let fresh = relink_in(
        &plan.cache_dir,
        plan.repo_type,
        // BORROW: explicit .as_str() instead of Deref coercion
        plan.repo_id.as_str(),
        dir,
    )?;
    let (
        MoveKind::Relink {
            from,
            from_resolves,
        },
        Some(target),
    ) = (&fresh.kind, fresh.link_target.as_deref())
    else {
        return Err(changed());
    };
    if fresh.kind != plan.kind
        || fresh.destination != plan.destination
        || fresh.link_target != plan.link_target
    {
        return Err(changed());
    }
    clear_stale_relink(&fresh.entry, &relink)?;

    check_copy(&fresh, &mut report, on_event)?;
    // The copy must not have changed while it was checked.
    let after = walk(&fresh.source)?;
    if !same_tree(&fresh.entries, &after, true) || fresh_download_in_progress(&fresh) {
        return Err(FetchError::InvalidArgument(format!(
            "the copy at {} changed while it was checked (nothing was changed; run the relink again)",
            fresh.source.display()
        )));
    }

    on_event(MoveEvent::Swapping);
    swap_link(&fresh, target, &relink)?;
    // BORROW: explicit .to_path_buf() for owned PathBuf
    report.link_target = Some(target.to_path_buf());
    // BORROW: explicit .clone_from() for owned Option<String>
    report.link_fallback.clone_from(&fresh.link_fallback);
    report.flattened_links = fresh.flattened_links;
    // The old target, unless the relink only changed the link's form.
    if *from_resolves && !same_dir(from, &fresh.destination) {
        report.original = Some(MoveOriginal::Kept {
            // BORROW: explicit .clone() for owned PathBuf
            path: from.clone(),
        });
    }
    Ok(report)
}

/// Runs the offline check of `plan`'s copy, telling `on_event` its progress,
/// and records in `report` what it read and found.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if a file does not hash to the
/// name it is checked against, naming the first.
/// Returns [`FetchError::Io`] if a file cannot be read.
fn check_copy<F>(
    plan: &MovePlan,
    report: &mut MoveReport,
    on_event: &mut F,
) -> Result<(), FetchError>
where
    F: FnMut(MoveEvent<'_>),
{
    let checks = CheckPlan::of(&plan.entries);
    let files = checks.files_to_hash();
    let total = checks.bytes_to_hash(&plan.entries);
    on_event(MoveEvent::Checking {
        files,
        bytes: total,
    });
    let mut outcomes: Vec<Option<Outcome>> = Vec::with_capacity(plan.entries.len());
    let mut buf = vec![0_u8; COPY_BLOCK];
    let mut done: u64 = 0;
    let mut index: usize = 0;

    // EXPLICIT: carries the file index, the progress counter and each entry's outcome, which a later hard-linked name takes
    for (e, action) in plan.entries.iter().zip(&checks.actions) {
        let len = match e.kind {
            EntryKind::File { len, .. } => len,
            EntryKind::Dir | EntryKind::Link { .. } => 0,
        };
        let outcome = match *action {
            Action::Skip => None,
            Action::Unchecked => Some(Outcome::Unchecked),
            Action::SameAs(first) => outcomes.get(first).copied().flatten(),
            Action::HashBlob | Action::HashSnapshot => {
                index += 1;
                on_event(MoveEvent::File {
                    index,
                    total: files,
                    path: &e.rel,
                    len,
                });
                let path = plan.source.join(&e.rel);
                let io = |err: std::io::Error| FetchError::Io {
                    // BORROW: explicit .clone() for owned PathBuf
                    path: path.clone(),
                    source: err,
                };
                let digest = hash_file(&path, &mut buf, |n| {
                    done = done.saturating_add(n);
                    on_event(MoveEvent::Progress { done, total });
                })?;
                report.hashed_files += 1;
                report.hashed_bytes = report.hashed_bytes.saturating_add(len);
                let outcome = if *action == Action::HashBlob {
                    if blob_name_mismatch(&e.rel, &digest, &path).map_err(io)? {
                        Outcome::Mismatch
                    } else {
                        Outcome::Checked
                    }
                } else {
                    checks.judge_snapshot(len, &digest, &path).map_err(io)?
                };
                if *action == Action::HashSnapshot && outcome == Outcome::Checked {
                    report.duplicated_copies += 1;
                }
                Some(outcome)
            }
        };
        outcomes.push(outcome);
    }

    report.unchecked_files = outcomes
        .iter()
        .filter(|o| **o == Some(Outcome::Unchecked))
        .count();
    let mismatched: Vec<&Path> = plan
        .entries
        .iter()
        .zip(&outcomes)
        .filter(|(_, o)| **o == Some(Outcome::Mismatch))
        // BORROW: explicit .as_path() for &PathBuf → &Path
        .map(|(e, _)| e.rel.as_path())
        .collect();
    if let Some(first) = mismatched.first() {
        return Err(FetchError::InvalidArgument(format!(
            "the copy at {} holds {} file(s) whose bytes do not hash to the blob name they are checked against, \
             as a SHA-256 or as a git object ID: they are corrupt, or the repo is a Xet V2 one, which \
             hf-fm cannot check yet (first: {}; refusing to relink {} to it)",
            plan.source.display(),
            mismatched.len(),
            first.display(),
            plan.repo_type.address(&plan.repo_id)
        )));
    }
    Ok(())
}

/// Puts the new link in place: made at `relink` to `target` and read
/// through, then the old link at the cache entry is removed and the new one
/// renamed onto it. A failure before the old link is removed leaves the entry
/// as it was; one after leaves the state the next run finishes
/// ([`MoveRecovery::FinishRelink`]).
fn swap_link(plan: &MovePlan, target: &Path, relink: &Path) -> Result<(), FetchError> {
    let io = |path: &Path, e: std::io::Error| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: path.to_path_buf(),
        source: e,
    };
    if let Some(parent) = relink.parent() {
        std::fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    }
    let undo = || {
        let _ = remove_dir_link(relink);
        remove_move_dir(relink);
    };
    if let Err(e) = create_dir_link(target, relink) {
        remove_move_dir(relink);
        return Err(FetchError::InvalidArgument(format!(
            "failed to link the cache to {}: {e}",
            target.display()
        )));
    }
    if !walk(relink).is_ok_and(|tree| same_tree(&plan.entries, &tree, true)) {
        undo();
        return Err(FetchError::InvalidArgument(format!(
            "a link to {} does not read as the copy (nothing was changed)",
            target.display()
        )));
    }
    if let Err(e) = remove_dir_link(&plan.entry) {
        undo();
        return Err(io(&plan.entry, e));
    }
    std::fs::rename(relink, &plan.entry).map_err(|e| {
        io(
            relink,
            std::io::Error::new(
                e.kind(),
                format!(
                    "failed to rename it onto {} (the next relink or move of the repo finishes this): {e}",
                    plan.entry.display()
                ),
            ),
        )
    })?;
    remove_move_dir(relink);
    Ok(())
}

/// [`MoveRecovery::FinishRelink`] when an interrupted relink left its new
/// link at `relink` and had removed the old one at the cache entry `entry`;
/// `None` otherwise.
pub(super) fn relink_recovery(entry: &Path, relink: &Path) -> Option<MoveRecovery> {
    let entry_gone = matches!(std::fs::symlink_metadata(entry), Err(e) if e.kind() == std::io::ErrorKind::NotFound);
    let new_link = std::fs::symlink_metadata(relink).is_ok_and(|m| m.file_type().is_symlink());
    (entry_gone && new_link).then_some(MoveRecovery::FinishRelink)
}

/// Renames onto the cache entry `entry` the new link an interrupted relink
/// left at `relink`, checked before the old link was removed
/// ([`MoveRecovery::FinishRelink`]).
pub(super) fn finish_relink(entry: &Path, relink: &Path) -> Result<(), FetchError> {
    std::fs::rename(relink, entry).map_err(|e| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: relink.to_path_buf(),
        source: rename_error(e),
    })?;
    remove_move_dir(relink);
    Ok(())
}

/// Removes what an interrupted relink left at `relink` while the cache entry
/// `entry` is still in place: its new link, or the empty directory
/// `junction::create` leaves when it stops short.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if anything else is at `relink`.
/// Returns [`FetchError::Io`] if it cannot be removed.
pub(super) fn clear_stale_relink(entry: &Path, relink: &Path) -> Result<(), FetchError> {
    if std::fs::symlink_metadata(entry).is_err() {
        return Ok(());
    }
    let Ok(meta) = std::fs::symlink_metadata(relink) else {
        return Ok(());
    };
    let removed = if meta.file_type().is_symlink() {
        remove_dir_link(relink)
    } else if is_empty_dir(relink) {
        std::fs::remove_dir(relink)
    } else {
        return Err(in_the_way(relink));
    };
    removed.map_err(|e| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: relink.to_path_buf(),
        source: e,
    })
}

/// Whether the link at `link` holds `target` as it is written, so relinking
/// it would change nothing. Only Windows compares: there a link to the same
/// directory can hold its drive letter or name its volume. Elsewhere only the
/// directory a link leads to matters, so any link to it counts.
fn holds(link: &Path, target: &Path) -> bool {
    !cfg!(windows)
        || std::fs::read_link(link)
            .map(strip_verbatim_prefix)
            .is_ok_and(|held| held == target)
}

/// Whether the name `relink` is free for a relink's new link: nothing is
/// there, or only what an interrupted relink leaves (a link, or an empty
/// directory).
fn relink_name_free(relink: &Path) -> bool {
    std::fs::symlink_metadata(relink).map_or(true, |meta| {
        meta.file_type().is_symlink() || is_empty_dir(relink)
    })
}

/// The error for something at `relink` that a relink did not leave.
fn in_the_way(relink: &Path) -> FetchError {
    FetchError::InvalidArgument(format!(
        "{} is in the way of the relink (move it away and run again)",
        relink.display()
    ))
}

/// Removes the cache's move directory holding `path`, once nothing else is
/// in it.
fn remove_move_dir(path: &Path) {
    if let Some(move_dir) = path.parent() {
        let _ = std::fs::remove_dir(move_dir);
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::panic,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::as_conversions,
        clippy::cast_possible_truncation
    )]

    use super::super::tests::{
        FOLDER, Fixture, contents, fixture, plan, rel, sha256_hex, try_symlink,
    };
    use super::super::{
        MOVE_DIR_NAME, StrandedMove, apply_move, apply_move_with_progress, plan_in, stranded_in,
    };
    use super::*;
    use crate::cache::relocated_target;
    use crate::cache_layout::{blobs_dir, pointer_path};

    /// Copies the tree at `from` to `to` as robocopy does by default:
    /// directories made, files copied, links followed (a snapshot symlink
    /// becomes a file of its blob's length).
    fn copy_tree(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let (src, dst) = (entry.path(), to.join(entry.file_name()));
            if std::fs::metadata(&src).unwrap().is_dir() {
                copy_tree(&src, &dst);
            } else {
                std::fs::copy(&src, &dst).unwrap();
            }
        }
    }

    /// The fixture's repo moved out of the cache behind a link, as `cache
    /// move` leaves it, then copied into `<tmp>/new`. Returns the moved repo
    /// (the old target) and `<tmp>/new`, the directory to relink to.
    fn moved_and_copied(f: &Fixture) -> (PathBuf, PathBuf) {
        let p = plan(f, &f.dest).unwrap();
        let _ = apply_move(&p, false).unwrap();
        let new_dir = f.dest.parent().unwrap().join("new");
        copy_tree(&p.destination, &new_dir.join(FOLDER));
        (p.destination, new_dir)
    }

    /// Renames the directory `old` away, as when its disk is unplugged, so
    /// the link to it no longer resolves. Returns where it is now.
    fn take_away(old: &Path) -> PathBuf {
        let away = old.with_file_name("taken-away");
        std::fs::rename(old, &away).unwrap();
        away
    }

    fn relink(f: &Fixture, dir: &Path) -> Result<MovePlan, FetchError> {
        relink_in(&f.cache, RepoType::Model, "org/model", dir)
    }

    /// Whether the fixture's cache entry links to `<dir>/<folder>`.
    fn links_to(f: &Fixture, dir: &Path) -> bool {
        relocated_target(&f.repo).is_some_and(|t| same_dir(&t, &dir.join(FOLDER)))
    }

    /// The state a relink cut short after it removed the old link leaves:
    /// no entry, and the new link to `<new_dir>/<folder>`, already checked.
    /// Returns the new link.
    fn cut_short_relink(f: &Fixture, new_dir: &Path) -> PathBuf {
        // The link as a relink writes it: through the volume, on Windows.
        let target = relink(f, new_dir).unwrap().link_target.unwrap();
        let new_link = move_dir_child(&f.cache, FOLDER, RELINK_SUFFIX);
        std::fs::create_dir_all(new_link.parent().unwrap()).unwrap();
        create_dir_link(&target, &new_link).unwrap();
        remove_dir_link(&f.repo).unwrap();
        new_link
    }

    #[test]
    fn a_relink_adopts_a_copy_when_the_old_target_is_gone() {
        let f = fixture();
        let before = contents(&f.repo);
        let (old, new_dir) = moved_and_copied(&f);
        // What the link holds: on Windows the volume, not the letter.
        let held = link_destination(&f.repo).unwrap();
        let away = take_away(&old);
        let away_contents = contents(&away);

        let p = relink(&f, &new_dir).unwrap();
        assert!(
            matches!(&p.kind, MoveKind::Relink { from, from_resolves: false } if from == &held),
            "{:?}",
            p.kind
        );
        assert_eq!(p.bytes_to_copy(), 0);
        assert_eq!(p.files_to_hash, 2, "the blob and its snapshot copy");
        // CAST: usize → u64, a buffer length always fits
        assert_eq!(p.bytes_to_hash, 2 * f.content.len() as u64);
        assert_eq!(p.unchecked_files, 1, "config.json: no blob has its length");
        assert!(
            p.link_target
                .as_deref()
                .is_some_and(|t| same_dir(t, &new_dir.join(FOLDER)))
        );

        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.hashed_files, 2);
        // CAST: usize → u64, a buffer length always fits
        assert_eq!(report.hashed_bytes, 2 * f.content.len() as u64);
        assert_eq!(report.unchecked_files, 1);
        assert_eq!(
            report.duplicated_copies, 1,
            "model.bin is a copy of the blob"
        );
        assert_eq!(report.flattened_links, 0);
        assert_eq!(report.copied_files, 0);
        assert_eq!(report.original, None, "the old link led nowhere");
        assert_eq!(report.link_target, p.link_target);
        assert!(links_to(&f, &new_dir));
        assert_eq!(contents(&f.repo), before, "the same files through the link");
        assert!(
            !f.cache.join(MOVE_DIR_NAME).exists(),
            "nothing left in the cache"
        );
        assert_eq!(
            contents(&away),
            away_contents,
            "the old target is untouched"
        );
    }

    #[test]
    fn a_relink_adopts_a_copy_equal_to_a_readable_old_target_and_keeps_it() {
        let f = fixture();
        let (old, new_dir) = moved_and_copied(&f);
        let old_contents = contents(&old);
        let p = relink(&f, &new_dir).unwrap();
        assert!(
            matches!(
                p.kind,
                MoveKind::Relink {
                    from_resolves: true,
                    ..
                }
            ),
            "{:?}",
            p.kind
        );
        let report = apply_move(&p, false).unwrap();
        assert!(
            matches!(&report.original, Some(MoveOriginal::Kept { path }) if same_dir(path, &old)),
            "{:?}",
            report.original
        );
        assert!(links_to(&f, &new_dir));
        assert_eq!(contents(&old), old_contents, "a relink deletes nothing");
    }

    #[test]
    fn a_copy_whose_snapshot_links_became_files_is_accepted() {
        let f = fixture();
        let pointer = pointer_path(&f.repo, "c0ffee", "model.bin");
        std::fs::remove_file(&pointer).unwrap();
        let name = f.blob.file_name().unwrap().to_str().unwrap();
        if !try_symlink(&rel(&["..", "..", "blobs", name]), &pointer) {
            eprintln!("skipped: this platform refuses symlinks");
            return;
        }
        let (_old, new_dir) = moved_and_copied(&f);
        let copied = pointer_path(&new_dir.join(FOLDER), "c0ffee", "model.bin");
        assert!(
            std::fs::symlink_metadata(&copied).unwrap().is_file(),
            "the copy followed the link"
        );
        let report = apply_move(&relink(&f, &new_dir).unwrap(), false).unwrap();
        assert_eq!(report.flattened_links, 1);
        assert_eq!(report.duplicated_copies, 1);
        assert!(links_to(&f, &new_dir));
    }

    /// A link a v0.13 move wrote holds the drive letter; relinking it onto
    /// the directory it already leads to makes it name the volume, copying
    /// and deleting nothing.
    #[cfg(windows)]
    #[test]
    fn relinking_a_lettered_link_onto_its_own_target_names_the_volume() {
        let f = fixture();
        let before = contents(&f.repo);
        let p = plan(&f, &f.dest).unwrap();
        let _ = apply_move(&p, false).unwrap();
        remove_dir_link(&f.repo).unwrap();
        create_dir_link(&p.destination, &f.repo).unwrap();

        let relink_plan = relink(&f, &f.dest).unwrap();
        if let Some(reason) = &relink_plan.link_fallback {
            eprintln!("skipped: no volume name here ({reason})");
            return;
        }
        assert!(
            matches!(&relink_plan.kind, MoveKind::Relink { from, from_resolves: true } if same_dir(from, &p.destination)),
            "{:?}",
            relink_plan.kind
        );
        let report = apply_move(&relink_plan, false).unwrap();
        assert_eq!(report.original, None, "no old target: the same directory");
        assert_eq!(report.copied_files, 0);
        assert!(
            // BORROW: explicit .to_string_lossy() for Path → str conversion
            std::fs::read_link(&f.repo)
                .unwrap()
                .to_string_lossy()
                .starts_with(r"\\?\Volume{"),
            "the link names the volume now"
        );
        assert!(links_to(&f, &f.dest));
        assert_eq!(contents(&f.repo), before);

        let err = relink(&f, &f.dest).unwrap_err();
        assert!(err.to_string().contains("already links"), "{err}");
    }

    #[test]
    fn a_relink_refuses_what_it_cannot_adopt() {
        let f = fixture();
        let parent = f.dest.parent().unwrap().to_path_buf();
        // A plain directory in the cache.
        let other = parent.join("other");
        copy_tree(&f.repo, &other.join(FOLDER));
        let err = relink(&f, &other).unwrap_err();
        assert!(err.to_string().contains("not a link"), "{err}");

        let (old, new_dir) = moved_and_copied(&f);
        // Not cached, and an unsafe ID.
        let err = relink_in(&f.cache, RepoType::Model, "org/other", &new_dir).unwrap_err();
        assert!(err.to_string().contains("not cached"), "{err}");
        assert!(relink_in(&f.cache, RepoType::Model, "../x", &new_dir).is_err());
        // No copy there.
        let err = relink(&f, &parent.join("nowhere")).unwrap_err();
        assert!(err.to_string().contains("does not exist"), "{err}");
        // Not a cached repo.
        let empty = parent.join("empty");
        std::fs::create_dir_all(empty.join(FOLDER)).unwrap();
        let err = relink(&f, &empty).unwrap_err();
        assert!(err.to_string().contains("no blobs/"), "{err}");
        // A copy inside the cache.
        let inside = f.cache.join("sub");
        copy_tree(&old, &inside.join(FOLDER));
        let err = relink(&f, &inside).unwrap_err();
        assert!(err.to_string().contains("inside the cache"), "{err}");
        // Where it already links.
        let err = relink(&f, &f.dest).unwrap_err();
        assert!(err.to_string().contains("already links"), "{err}");
        // A copy reached through a link, and named otherwise.
        let named_otherwise = parent.join("not-the-folder");
        std::fs::rename(new_dir.join(FOLDER), &named_otherwise).unwrap();
        create_dir_link(&named_otherwise, &new_dir.join(FOLDER)).unwrap();
        let err = relink(&f, &new_dir).unwrap_err();
        assert!(err.to_string().contains("not a directory named"), "{err}");

        assert!(links_to(&f, &f.dest), "nothing was touched");
        assert!(!f.cache.join(MOVE_DIR_NAME).exists());
    }

    #[test]
    fn a_blob_that_does_not_match_its_name_is_refused_and_nothing_changes() {
        let f = fixture();
        let (old, new_dir) = moved_and_copied(&f);
        let held = link_destination(&f.repo).unwrap();
        let _away = take_away(&old);
        let copied_blob = blobs_dir(&new_dir.join(FOLDER)).join(f.blob.file_name().unwrap());
        let mut bytes = f.content.clone();
        // INDEX: the fixture's content is longer than a copy block, never empty
        bytes[0] ^= 1;
        std::fs::write(&copied_blob, &bytes).unwrap();

        let p = relink(&f, &new_dir).unwrap();
        let err = apply_move(&p, false).unwrap_err().to_string();
        assert!(err.contains("do not hash"), "{err}");
        assert!(err.contains("holds 1 file(s)"), "the blob only: {err}");
        assert!(err.contains("blobs"), "{err}");
        assert_eq!(
            link_destination(&f.repo),
            Some(held),
            "the entry still names the old target"
        );
        assert!(!f.cache.join(MOVE_DIR_NAME).exists());
    }

    #[test]
    fn a_snapshot_file_that_matches_no_blob_of_its_length_is_refused() {
        let f = fixture();
        let (old, new_dir) = moved_and_copied(&f);
        let held = link_destination(&f.repo).unwrap();
        let _away = take_away(&old);
        let copied = pointer_path(&new_dir.join(FOLDER), "c0ffee", "model.bin");
        let mut bytes = f.content.clone();
        // INDEX: the fixture's content is longer than a copy block, never empty
        bytes[0] ^= 1;
        std::fs::write(&copied, &bytes).unwrap();

        let err = apply_move(&relink(&f, &new_dir).unwrap(), false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("holds 1 file(s)"), "{err}");
        assert!(err.contains("model.bin"), "{err}");
        assert_eq!(
            link_destination(&f.repo),
            Some(held),
            "the entry still names the old target"
        );
    }

    #[test]
    fn a_git_file_of_an_lfs_file_s_length_is_unchecked_not_refused() {
        let f = fixture();
        let blobs = blobs_dir(&f.repo);
        // A two-byte LFS file, and a git blob of the same length as it: the
        // bytes of the snapshot's two-byte config.json.
        std::fs::write(blobs.join(sha256_hex(b"ab")), b"ab").unwrap();
        std::fs::write(
            blobs.join("0123456789abcdef0123456789abcdef01234567"),
            b"{}",
        )
        .unwrap();
        let (old, new_dir) = moved_and_copied(&f);
        let _away = take_away(&old);

        let p = relink(&f, &new_dir).unwrap();
        assert_eq!(
            p.files_to_hash, 4,
            "both LFS blobs, model.bin, and config.json for its length"
        );
        assert_eq!(p.unchecked_files, 1, "the git blob");
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.hashed_files, 4);
        assert_eq!(report.unchecked_files, 2, "the git blob, and config.json");
        assert!(links_to(&f, &new_dir));
    }

    /// A repo whose git hash is `SHA256`: a git-stored file's blob is named by
    /// its object ID, of 64 digits like an LFS file's `SHA256`. Until v0.14.5
    /// an intact copy of it was refused as corrupt.
    #[test]
    fn a_blob_named_by_its_sha256_object_id_is_checked_and_an_altered_one_refused() {
        let f = fixture();
        let blobs = blobs_dir(&f.repo);
        let config = blobs.join("config");
        std::fs::write(&config, b"{}").unwrap();
        let id = crate::checksum::git_sha256_hex_of_file(&config)
            .unwrap()
            .unwrap();
        std::fs::rename(&config, blobs.join(&id)).unwrap();
        let (old, new_dir) = moved_and_copied(&f);
        let _away = take_away(&old);
        let copy = new_dir.join(FOLDER);

        // The snapshot's config.json altered, then its blob, then neither.
        for path in [
            pointer_path(&copy, "c0ffee", "config.json"),
            blobs_dir(&copy).join(&id),
        ] {
            std::fs::write(&path, b"[]").unwrap();
            let err = apply_move(&relink(&f, &new_dir).unwrap(), false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("holds 1 file(s)"), "{err}");
            std::fs::write(&path, b"{}").unwrap();
        }
        let report = apply_move(&relink(&f, &new_dir).unwrap(), false).unwrap();
        assert_eq!((report.hashed_files, report.unchecked_files), (4, 0));
        assert!(links_to(&f, &new_dir));
    }

    #[test]
    fn a_copy_that_differs_from_a_readable_old_target_is_refused() {
        let f = fixture();
        let (old, new_dir) = moved_and_copied(&f);
        // The old target holds a file the copy lacks.
        std::fs::write(
            old.join("snapshots").join("c0ffee").join("added.txt"),
            b"new",
        )
        .unwrap();
        let err = relink(&f, &new_dir).unwrap_err().to_string();
        assert!(err.contains("stale copy"), "{err}");
        assert!(err.contains("added.txt"), "{err}");
        assert!(links_to(&f, &f.dest));
    }

    #[test]
    fn a_relink_refuses_a_pending_move_and_a_download_in_progress() {
        let f = fixture();
        let (_old, new_dir) = moved_and_copied(&f);
        let pending = move_dir_child(&f.cache, FOLDER, ASIDE_SUFFIX);
        std::fs::create_dir_all(&pending).unwrap();
        let err = relink(&f, &new_dir).unwrap_err();
        assert!(err.to_string().contains("interrupted move"), "{err}");
        std::fs::remove_dir(&pending).unwrap();

        let partial = blobs_dir(&new_dir.join(FOLDER)).join("abc.incomplete");
        std::fs::write(&partial, b"x").unwrap();
        let err = relink(&f, &new_dir).unwrap_err();
        assert!(err.to_string().contains("in progress"), "{err}");
    }

    #[test]
    fn a_copy_holding_a_link_out_of_it_or_a_dangling_one_is_refused() {
        let f = fixture();
        let (old, new_dir) = moved_and_copied(&f);
        let _away = take_away(&old);
        let snap = new_dir.join(FOLDER).join("snapshots").join("c0ffee");
        let escaping = snap.join("escaping");
        if !try_symlink(&rel(&["..", "..", "..", "outside"]), &escaping) {
            eprintln!("skipped: this platform refuses symlinks");
            return;
        }
        let err = relink(&f, &new_dir).unwrap_err();
        assert!(err.to_string().contains("pointing outside"), "{err}");
        std::fs::remove_file(&escaping).unwrap();

        assert!(try_symlink(
            &rel(&["..", "..", "blobs", "gone"]),
            &snap.join("dangling")
        ));
        let err = relink(&f, &new_dir).unwrap_err();
        assert!(err.to_string().contains("do not resolve"), "{err}");
    }

    #[test]
    fn a_hard_linked_name_is_hashed_once() {
        let f = fixture();
        let (old, new_dir) = moved_and_copied(&f);
        let _away = take_away(&old);
        let copy = new_dir.join(FOLDER);
        let pointer = pointer_path(&copy, "c0ffee", "model.bin");
        std::fs::remove_file(&pointer).unwrap();
        std::fs::hard_link(blobs_dir(&copy).join(f.blob.file_name().unwrap()), &pointer).unwrap();

        let p = relink(&f, &new_dir).unwrap();
        assert_eq!(p.files_to_hash, 1);
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.hashed_files, 1);
        assert_eq!(
            report.duplicated_copies, 0,
            "a hard link is no separate copy"
        );
        assert!(links_to(&f, &new_dir));
    }

    #[test]
    fn a_relink_cut_short_before_removing_the_old_link_starts_over() {
        for empty_dir in [false, true] {
            let f = fixture();
            let (_old, new_dir) = moved_and_copied(&f);
            let new_link = move_dir_child(&f.cache, FOLDER, RELINK_SUFFIX);
            std::fs::create_dir_all(new_link.parent().unwrap()).unwrap();
            if empty_dir {
                // `junction::create` made the directory and stopped there.
                std::fs::create_dir(&new_link).unwrap();
            } else {
                create_dir_link(&new_dir.join(FOLDER), &new_link).unwrap();
            }
            assert!(
                stranded_in(&f.cache).unwrap().is_empty(),
                "the entry is in place"
            );
            let p = relink(&f, &new_dir).unwrap();
            assert_eq!(p.recovery, None);
            let _ = apply_move(&p, false).unwrap();
            assert!(links_to(&f, &new_dir));
            assert!(!f.cache.join(MOVE_DIR_NAME).exists());
        }
    }

    #[test]
    fn something_else_at_the_new_link_s_name_is_refused() {
        let f = fixture();
        let (_old, new_dir) = moved_and_copied(&f);
        let new_link = move_dir_child(&f.cache, FOLDER, RELINK_SUFFIX);
        std::fs::create_dir_all(&new_link).unwrap();
        std::fs::write(new_link.join("note.txt"), b"mine").unwrap();
        let err = relink(&f, &new_dir).unwrap_err();
        assert!(err.to_string().contains("in the way"), "{err}");
        assert!(new_link.join("note.txt").is_file());
        assert!(links_to(&f, &f.dest));
    }

    #[test]
    fn a_relink_cut_short_after_removing_the_old_link_is_finished() {
        let f = fixture();
        let before = contents(&f.repo);
        let (old, new_dir) = moved_and_copied(&f);
        let new_link = cut_short_relink(&f, &new_dir);
        assert_eq!(
            stranded_in(&f.cache).unwrap(),
            vec![StrandedMove {
                repo_type: RepoType::Model,
                // BORROW: explicit .to_owned() for &str → owned String
                repo_id: "org/model".to_owned(),
                // BORROW: explicit .clone() for owned PathBuf
                aside: new_link.clone(),
                new_link: true,
            }],
            "what `du` warns about"
        );

        let p = relink(&f, &new_dir).unwrap();
        assert_eq!(p.kind, MoveKind::Finish);
        assert_eq!(p.recovery, Some(MoveRecovery::FinishRelink));
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.recovered, Some(MoveRecovery::FinishRelink));
        assert!(links_to(&f, &new_dir));
        assert_eq!(contents(&f.repo), before);
        assert_eq!(stranded_in(&f.cache).unwrap(), Vec::<StrandedMove>::new());
        assert!(!f.cache.join(MOVE_DIR_NAME).exists());
        assert!(old.is_dir(), "the old target is untouched");
    }

    #[test]
    fn a_relink_elsewhere_after_a_cut_short_one_finishes_it_first() {
        let f = fixture();
        let (_old, new_dir) = moved_and_copied(&f);
        let _ = cut_short_relink(&f, &new_dir);
        let newer_dir = f.dest.parent().unwrap().join("newer");
        copy_tree(&new_dir.join(FOLDER), &newer_dir.join(FOLDER));

        let p = relink(&f, &newer_dir).unwrap();
        assert_eq!(p.recovery, Some(MoveRecovery::FinishRelink));
        assert!(
            matches!(&p.kind, MoveKind::Relink { from, from_resolves: true } if same_dir(from, &new_dir.join(FOLDER))),
            "{:?}",
            p.kind
        );
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.recovered, Some(MoveRecovery::FinishRelink));
        assert!(links_to(&f, &newer_dir));
        assert!(new_dir.join(FOLDER).is_dir(), "the first copy is kept");
    }

    #[test]
    fn a_move_back_after_a_cut_short_relink_finishes_it_first() {
        let f = fixture();
        let before = contents(&f.repo);
        let (_old, new_dir) = moved_and_copied(&f);
        let _ = cut_short_relink(&f, &new_dir);

        let p = plan_in(&f.cache, RepoType::Model, "org/model", None).unwrap();
        assert_eq!(p.recovery, Some(MoveRecovery::FinishRelink));
        assert!(
            matches!(&p.kind, MoveKind::Back { from } if same_dir(from, &new_dir.join(FOLDER))),
            "{:?}",
            p.kind
        );
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.recovered, Some(MoveRecovery::FinishRelink));
        assert!(relocated_target(&f.repo).is_none() && f.repo.is_dir());
        assert_eq!(contents(&f.repo), before);
        assert!(!f.cache.join(MOVE_DIR_NAME).exists());
    }

    #[test]
    fn a_copy_that_changes_while_it_is_checked_is_refused() {
        let f = fixture();
        let (_old, new_dir) = moved_and_copied(&f);
        let late = pointer_path(&new_dir.join(FOLDER), "c0ffee", "late.txt");
        let p = relink(&f, &new_dir).unwrap();
        let err = apply_move_with_progress(&p, false, |event| {
            if matches!(event, MoveEvent::Checking { .. }) {
                std::fs::write(&late, b"late").unwrap();
            }
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("changed while it was checked"),
            "{err}"
        );
        assert!(links_to(&f, &f.dest), "the entry is as it was");
        assert!(!f.cache.join(MOVE_DIR_NAME).exists());
    }

    #[test]
    fn the_check_events_add_up() {
        let f = fixture();
        let (_old, new_dir) = moved_and_copied(&f);
        let p = relink(&f, &new_dir).unwrap();
        let mut checking = None;
        let mut last = (0, 0);
        let mut seen = 0;
        let mut swapped = false;
        let _ = apply_move_with_progress(&p, false, |event| match event {
            MoveEvent::Checking { files, bytes } => checking = Some((files, bytes)),
            MoveEvent::File { .. } => seen += 1,
            MoveEvent::Progress { done, total } => last = (done, total),
            MoveEvent::Swapping => swapped = true,
            MoveEvent::Started { .. } | MoveEvent::Dropping { .. } => {
                panic!("a relink copies and deletes nothing")
            }
        })
        .unwrap();
        assert_eq!(checking, Some((p.files_to_hash, p.bytes_to_hash)));
        assert_eq!(
            last,
            (p.bytes_to_hash, p.bytes_to_hash),
            "each byte hashed once"
        );
        assert_eq!(seen, p.files_to_hash);
        assert!(swapped);
    }
}
