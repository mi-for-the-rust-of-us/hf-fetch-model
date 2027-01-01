// SPDX-License-Identifier: MIT OR Apache-2.0

//! Moving one cached repo to another disk behind a link, and back (new in
//! v0.13.0).
//!
//! [`plan_move`] checks a move and counts what it will copy without writing
//! anything; [`apply_move`] performs it. The repo is copied into a staging
//! directory beside its destination, each file hashed with `SHA256` while it
//! is copied and again when read back, then the cache entry is swapped for a
//! link to the copy (a junction on Windows, which needs no privilege; a
//! symlink on Unix), the link is checked, and the original is dropped or
//! kept. [`plan_move_back`] does the reverse for a repo already behind a link:
//! its bytes come back into the cache and replace the link. [`plan_relink`]
//! points a link at a copy of the repo already in place, copying nothing (new
//! in v0.14.0; see the `relink` module). On Windows, a link that a move away
//! or a relink makes names the volume, `\\?\Volume{GUID}\…`, rather than its drive
//! letter, so it follows the disk under any letter (new in v0.14.0; see the
//! `volume` module).
//!
//! Every intermediate state has a name a later run recognises, so an
//! interrupted move needs no journal:
//! - `<parent of the destination>/.hf-fm-move/<folder>.partial` is the
//!   staging directory. A file reaches its final name there only once its
//!   digests agree, so a later run trusts a staged file whose length and
//!   modification time equal the source's, and copies only the rest.
//! - `<cache>/.hf-fm-move/<folder>.swap` is the cache entry set aside during
//!   the swap, always whole: a directory is renamed away from that name
//!   before it is deleted. Found with the entry missing, or a link whose
//!   destination is missing from a volume that is there, it is put back
//!   before anything else; found with the entry reading as a repo again, the
//!   drop of the original is finished. Until then it may be the only copy the
//!   cache has, which [`stranded_moves`] reports.
//! - `<cache>/.hf-fm-move/<folder>.drop` is an original being deleted, which
//!   nothing needs any more.
//! - `<cache>/.hf-fm-move/<folder>.relink` is the new link a relink makes and
//!   reads through before it replaces the entry's old one. Found beside the
//!   entry, it is deleted; found with the entry missing, it was checked
//!   already, and is renamed onto the entry before anything else.
//! - `<cache>/.hf-fm-move/<folder>` is an original kept by `keep_original`.
//!
//! Hard links inside the repo are kept as hard links (so a repo reclaimed by
//! [`apply_dedupe`](super::apply_dedupe) stays reclaimed), and links between
//! its own files are recreated with the same relative target. A link that
//! points outside the repo, as `huggingface_hub`'s cache-wide blob store
//! makes them, would dangle once the repo is elsewhere, so such a repo is
//! refused.

mod relink;
mod volume;

use std::collections::HashMap;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;

use sha2::{Digest, Sha256};

use super::dedupe::{download_lock_held_for, read_full, rename_error};
use super::{FileId, physical_id, strip_verbatim_prefix};
use crate::cache_layout::RepoType;
use crate::error::FetchError;

pub use relink::plan_relink;

/// Name of the directory a move keeps its intermediate and kept directories
/// in, beside the destination and in the cache root (new in v0.13.0).
///
/// Its leading dot keeps every listing of the cache from reading it as a
/// repo. `du` reports the bytes in the cache's own one
/// ([`move_leftover_bytes`]).
pub const MOVE_DIR_NAME: &str = ".hf-fm-move";

/// Suffix of the staging directory, inside [`MOVE_DIR_NAME`].
const STAGING_SUFFIX: &str = ".partial";

/// Suffix of the cache entry set aside during the swap, inside
/// [`MOVE_DIR_NAME`].
const ASIDE_SUFFIX: &str = ".swap";

/// Suffix an original directory is renamed to before it is deleted, inside
/// [`MOVE_DIR_NAME`], so that an aside is never a half-deleted directory.
const DROP_SUFFIX: &str = ".drop";

/// Suffix of the link created and removed to check that the destination's
/// volume can hold one, inside [`MOVE_DIR_NAME`].
const PROBE_SUFFIX: &str = ".probe";

/// Suffix of the new link a relink makes and reads through before it
/// replaces the cache entry's old one, inside [`MOVE_DIR_NAME`].
const RELINK_SUFFIX: &str = ".relink";

/// Name of the empty file written into the staging directory to probe it:
/// read through a link to check the link can be followed, then hard-linked to
/// check the volume can hard-link.
const PROBE_FILE: &str = ".hf-fm-probe";

/// Suffix of a file being copied, beside its final name in the staging
/// directory.
const COPY_TEMP_SUFFIX: &str = ".hf-fm-copy.tmp";

/// How far a staged file's modification time may be from the source's and
/// still match: FAT32's two-second resolution.
const MTIME_TOLERANCE: std::time::Duration = std::time::Duration::from_secs(2);

/// Size of each read while copying and hashing, in bytes: 1 MiB.
const COPY_BLOCK: usize = 1 << 20;

/// What a [`MovePlan`] does.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MoveKind {
    /// The repo is a directory in the cache; it moves to the destination and
    /// leaves a link behind.
    Relocate,
    /// The repo is already behind a link; its bytes move from `from` to the
    /// destination, and the link is pointed there.
    MoveAgain {
        /// The directory the link points to now, where the bytes are.
        from: PathBuf,
    },
    /// The repo is behind a link; its bytes come back from `from` into the
    /// cache, replacing the link.
    Back {
        /// The directory the link points to now, where the bytes are.
        from: PathBuf,
    },
    /// An earlier move was interrupted, and finishing what it left is all
    /// there is to do; nothing is copied. Either its swap was complete and
    /// its original is left to drop or keep, or (for a move back, or a move to
    /// where the set-aside link already points) putting the set-aside entry
    /// back is the whole move. For a relink, renaming the new link an
    /// interrupted relink left into place is the whole relink.
    Finish,
    /// The repo is behind a link, and a copy of it is already at the
    /// destination: the link is pointed there, and nothing is copied or
    /// deleted (new in v0.14.0, from [`plan_relink`]).
    Relink {
        /// The directory the link points to now: its canonical path when the
        /// link resolves, the path the link names when it does not.
        from: PathBuf,
        /// Whether the link resolves now. When it does, the copy was compared
        /// with `from`, which the relink leaves where it is.
        from_resolves: bool,
    },
}

/// What an interrupted earlier move left, which [`apply_move`] deals with
/// before anything else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MoveRecovery {
    /// The cache entry was set aside and not replaced (the entry is missing,
    /// an empty directory a link was being made from, or a link whose
    /// destination is missing from a volume that is there): it is put back,
    /// and the move starts again from the files already staged.
    RestoreAside,
    /// The swap was complete and the original was being dropped: the drop
    /// (or the keep) is finished.
    FinishDrop,
    /// An interrupted relink had checked its new link, made at
    /// `<cache>/.hf-fm-move/<folder>.relink`, and removed the cache entry's
    /// old one: the new link is renamed onto the entry (new in v0.14.0).
    FinishRelink,
}

/// A checked move of one cached repo, from [`plan_move`], [`plan_move_back`]
/// or [`plan_relink`], for [`apply_move`] to perform.
#[derive(Debug, Clone)]
#[must_use]
#[non_exhaustive]
pub struct MovePlan {
    /// The kind of repo.
    pub repo_type: RepoType,
    /// The repository identifier (e.g., `"org/model"`).
    pub repo_id: String,
    /// What the move does.
    pub kind: MoveKind,
    /// The repo's entry in the cache (`<cache>/models--org--model`), a
    /// directory or a link.
    pub entry: PathBuf,
    /// The directory the bytes are copied from: the entry itself, or the
    /// directory its link points to. For a relink, the copy already in place.
    pub source: PathBuf,
    /// The directory the bytes end in: `<DIR>/<folder>`, or the entry for
    /// [`MoveKind::Back`]. For a relink, the copy, as its canonical path.
    pub destination: PathBuf,
    /// The staging directory the copy is made in, on the destination's
    /// volume. A relink copies nothing and never uses it.
    pub staging: PathBuf,
    /// Where the cache entry is set aside during the swap; what an
    /// interrupted move leaves behind. For a relink, where the new link is
    /// made and read through before it replaces the entry's old one
    /// (`<cache>/.hf-fm-move/<folder>.relink`).
    pub aside: PathBuf,
    /// Whether the destination's parent directory does not exist yet and is
    /// created by [`apply_move`].
    pub creates_parent: bool,
    /// Files in the repo, counting each hard-linked name.
    pub files: usize,
    /// Bytes the repo's files hold, each physical file once: what the copy
    /// adds to the destination's volume.
    pub bytes: u64,
    /// Of `bytes`, those an interrupted earlier run already copied and
    /// verified, which are not copied again.
    pub bytes_staged: u64,
    /// Names that are hard links to another file of the repo, recreated as
    /// hard links at the destination.
    pub hard_links: usize,
    /// Links between the repo's own files, recreated with the same target.
    pub symlinks: usize,
    /// Free space on the destination's volume, in bytes, when it can be read.
    /// `None` for a relink, which needs none.
    pub available_space: Option<u64>,
    /// Whether the destination is on the source's own volume, where the move
    /// frees nothing.
    pub same_volume: bool,
    /// What an interrupted earlier move left, when it did.
    pub recovery: Option<MoveRecovery>,
    /// Files an interrupted earlier move staged for another destination than
    /// this plan's, which it does not use: left in place, for a later move to
    /// that destination to resume from, or to delete.
    pub stale_staging: Option<PathBuf>,
    /// The path the cache entry's link holds once the plan is applied: the
    /// destination, for a move away and a relink (new in v0.14.0). On
    /// Windows it names the destination's volume rather than its drive
    /// letter (`\\?\Volume{GUID}\hf-cache\models--org--name`), so the link
    /// follows the disk to any letter; [`link_fallback`](Self::link_fallback)
    /// says why when it cannot. `None` for a move back, which leaves no link,
    /// and for [`MoveKind::Finish`].
    pub link_target: Option<PathBuf>,
    /// Why [`link_target`](Self::link_target) holds a drive letter, on
    /// Windows, when the volume's name could not be had from `mountvol`
    /// (new in v0.14.0). `None` when it names the volume, when no link is
    /// made, and on every other platform, whose links hold the path.
    pub link_fallback: Option<String>,
    /// For a relink, the files of the copy its offline check hashes, each
    /// physical file once: the blobs named by a `SHA256`, and the snapshot
    /// files of the length of one (new in v0.14.0). `0` for a move.
    pub files_to_hash: usize,
    /// Bytes those files hold, which [`apply_move`] reads (new in v0.14.0).
    pub bytes_to_hash: u64,
    /// For a relink, the files of the copy its offline check cannot reach
    /// without reading them: blobs named by a 40-digit git hash, and snapshot files of
    /// no `SHA256`-named blob's length (new in v0.14.0). A hashed snapshot
    /// file can still end unchecked; [`MoveReport::unchecked_files`] has the
    /// final count. `0` for a move.
    pub unchecked_files: usize,
    // The cache root.
    cache_dir: PathBuf,
    // The repo's cache folder name (`models--org--model`).
    folder: String,
    // The directory asked for (`None` for a move back).
    requested_dir: Option<PathBuf>,
    // The repo's tree, as walked when planned.
    entries: Vec<Entry>,
    // For a relink, the links of the old target that are files of the
    // length they resolve to in the copy.
    flattened_links: usize,
    // The destination's volume, through which every link to it is written;
    // `None` where links hold a path as it is.
    volume: Option<volume::VolumeMap>,
}

impl MovePlan {
    /// `path`, on the destination's volume, as a link to it is written:
    /// through the volume's own root when the plan has one.
    fn link_path(&self, path: &Path) -> PathBuf {
        self.volume
            .as_ref()
            // BORROW: explicit .to_path_buf() for owned PathBuf
            .map_or_else(|| path.to_path_buf(), |volume| volume.apply(path))
    }

    /// Bytes [`apply_move`] still has to copy: [`bytes`](Self::bytes) less
    /// [`bytes_staged`](Self::bytes_staged), and `0` for a relink, which
    /// copies nothing.
    #[must_use]
    pub const fn bytes_to_copy(&self) -> u64 {
        if matches!(self.kind, MoveKind::Relink { .. }) {
            return 0;
        }
        self.bytes.saturating_sub(self.bytes_staged)
    }
}

/// What became of the original after a move.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MoveOriginal {
    /// It was deleted.
    Dropped {
        /// The directory that was deleted.
        path: PathBuf,
    },
    /// It was kept: by `keep_original`, or as a relink's old target, which a
    /// relink never deletes.
    Kept {
        /// Where it is.
        path: PathBuf,
    },
    /// It could not be deleted or kept as asked, and is still there: the
    /// move itself is complete, and the next move of this repo finishes the
    /// job.
    Left {
        /// What is left.
        path: PathBuf,
        /// Why, with the system's message.
        reason: String,
    },
}

/// What [`apply_move`] did.
#[derive(Debug, Clone, Default)]
#[must_use]
#[non_exhaustive]
pub struct MoveReport {
    /// Files copied and verified by this run.
    pub copied_files: usize,
    /// Bytes those files hold.
    pub copied_bytes: u64,
    /// Files an interrupted earlier run had already copied and verified,
    /// kept as they were. Their bytes are not hashed again, so a blob among
    /// them whose content does not match its name is not reported in
    /// [`name_mismatches`](Self::name_mismatches) (`hf-fm cache verify`
    /// checks the LFS files).
    pub resumed_files: usize,
    /// Bytes those files hold.
    pub resumed_bytes: u64,
    /// Names recreated as hard links to another copied file.
    pub hard_links: usize,
    /// Names that were hard links in the source but are separate copies at
    /// the destination, whose volume cannot hard-link.
    pub hard_links_copied: usize,
    /// Links between the repo's own files, recreated.
    pub symlinks: usize,
    /// Blobs whose 64-hex-digit name is neither the `SHA256` of their content
    /// nor its `SHA256` git object ID: the cache's own copy was already
    /// corrupt, or the repo is a Xet V2 one, whose files hf-fm cannot check.
    /// Moved as they are. Paths relative to the repo directory.
    pub name_mismatches: Vec<PathBuf>,
    /// What an interrupted earlier move left, and was dealt with.
    pub recovered: Option<MoveRecovery>,
    /// What became of the original; `None` when nothing was moved, as when
    /// putting back an entry an interrupted move set aside was the whole move.
    /// For a relink, [`MoveOriginal::Kept`] names the old target when the old
    /// link resolved to another directory; `None` when it did not resolve, or
    /// when it led to the copy itself and only its form changed.
    pub original: Option<MoveOriginal>,
    /// The path the cache entry's link now holds, when one was made: by a
    /// move away or a relink (new in v0.14.0). See
    /// [`MovePlan::link_target`].
    pub link_target: Option<PathBuf>,
    /// Why the new link holds a drive letter rather than naming its volume,
    /// on Windows (new in v0.14.0). From the plan made as the move ran,
    /// which may differ from the one previewed. See
    /// [`MovePlan::link_fallback`].
    pub link_fallback: Option<String>,
    /// For a relink, the files its offline check hashed, each physical file
    /// once (new in v0.14.0).
    pub hashed_files: usize,
    /// Bytes those files hold (new in v0.14.0).
    pub hashed_bytes: u64,
    /// For a relink, the files no `SHA256` name could check (new in
    /// v0.14.0): blobs named by a 40-digit git hash, snapshot files of no hex-named
    /// blob's length, and those of such a length whose digest matches none
    /// of the `SHA256` names of that length while a blob named by a git hash
    /// has that length too (it may be that git file; its bytes are not
    /// compared). `hf-fm cache verify` checks the LFS files among
    /// them against the Hub.
    pub unchecked_files: usize,
    /// For a relink, the links of the old target that are files of the
    /// length they resolve to in the copy, as a copy tool that follows links
    /// leaves them (new in v0.14.0). Counted only when the old link resolved.
    pub flattened_links: usize,
    /// For a relink, the snapshot files of the copy that hold a blob's bytes
    /// as a separate file instead of a link or a hard link to it, which
    /// [`apply_dedupe`](super::apply_dedupe) reclaims (new in v0.14.0).
    pub duplicated_copies: usize,
}

/// A step of [`apply_move_with_progress`], for a progress display.
#[derive(Debug)]
#[non_exhaustive]
pub enum MoveEvent<'a> {
    /// The copy starts.
    Started {
        /// Files in the repo, counting each hard-linked name.
        files: usize,
        /// Bytes still to copy; each is read twice (copied, then read back),
        /// so [`MoveEvent::Progress`] counts to twice this.
        bytes: u64,
    },
    /// The offline check of a relink starts (new in v0.14.0); nothing is
    /// copied, and [`MoveEvent::Progress`] counts to `bytes`.
    Checking {
        /// Files to hash, each physical file once.
        files: usize,
        /// Bytes they hold.
        bytes: u64,
    },
    /// A file is about to be copied, linked, or kept from an earlier run; for
    /// a relink, hashed.
    File {
        /// 1-based position of the file.
        index: usize,
        /// Number of files.
        total: usize,
        /// Its path, relative to the repo directory.
        path: &'a Path,
        /// Its length in bytes.
        len: u64,
    },
    /// Bytes processed so far: copied, plus read back to verify; for a
    /// relink, hashed.
    Progress {
        /// Bytes processed so far.
        done: u64,
        /// Bytes to process in all: twice [`MoveEvent::Started`]'s `bytes`,
        /// or for a relink [`MoveEvent::Checking`]'s.
        total: u64,
    },
    /// The copy is complete and verified, or for a relink checked; the cache
    /// entry is being swapped.
    Swapping,
    /// The original is being deleted.
    Dropping {
        /// The directory being deleted.
        path: &'a Path,
    },
}

/// A repo an interrupted move left out of the cache, from [`stranded_moves`]
/// (new in v0.13.0).
///
/// Its cache entry was set aside in the cache's [`MOVE_DIR_NAME`] directory
/// and not replaced, so no listing of the cache shows the repo, and what was
/// set aside may be the only copy the cache has. The next `cache move` of the
/// repo puts it back ([`MoveRecovery::RestoreAside`]).
///
/// Or an interrupted relink removed the entry's old link and left the new
/// one, already checked, in that directory (new in v0.14.0): no listing shows
/// the repo either, but the link holds none of its bytes. The next `cache
/// move` of the repo renames it into place ([`MoveRecovery::FinishRelink`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct StrandedMove {
    /// The kind of repo.
    pub repo_type: RepoType,
    /// The repository identifier (e.g., `"org/model"`).
    pub repo_id: String,
    /// What was set aside: `<cache>/.hf-fm-move/<folder>.swap`, a directory,
    /// or a link to where the repo's bytes are; or the new link of an
    /// interrupted relink, `<cache>/.hf-fm-move/<folder>.relink`.
    pub aside: PathBuf,
    /// Whether [`aside`](Self::aside) is the new link of an interrupted
    /// relink, which is never a copy of the repo's bytes (new in v0.14.0).
    pub new_link: bool,
}

/// One entry of a repo's tree, relative to its directory.
#[derive(Debug, Clone)]
struct Entry {
    // Path relative to the repo directory.
    rel: PathBuf,
    // What it is.
    kind: EntryKind,
}

/// What an [`Entry`] is.
// EXHAUSTIVE: internal tree model; this module owns and matches all variants
#[derive(Debug, Clone, PartialEq, Eq)]
enum EntryKind {
    /// A directory.
    Dir,
    /// A regular file.
    File {
        /// Its length in bytes.
        len: u64,
        /// Its modification time, when it can be read.
        modified: Option<SystemTime>,
        /// The index of an earlier entry that is the same physical file
        /// (a hard link), which the copy links to instead of copying.
        link_to: Option<usize>,
    },
    /// A symbolic link (or a Windows junction), never followed.
    Link {
        /// What it points to, as written.
        target: PathBuf,
    },
}

/// Plans moving the cached repo `repo_id` of type `repo_type` into the
/// directory `dir`, as `<dir>/<folder>`, behind a link (new in v0.13.0).
///
/// Reads only. A repo already behind a link moves again
/// ([`MoveKind::MoveAgain`]). `dir` is created by [`apply_move`] when it
/// does not exist. A destination on the source's own volume is allowed and
/// flagged in [`MovePlan::same_volume`], since the move frees nothing there.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if `repo_id` could name a path
/// outside the cache.
/// Returns [`FetchError::InvalidArgument`] if the repo is not cached, or is
/// already at that destination.
/// Returns [`FetchError::InvalidArgument`] if the repo's link points to a
/// directory not named like its cache folder, or holding neither `blobs/` nor
/// `snapshots/` (the directory a move would delete).
/// Returns [`FetchError::InvalidArgument`] if a download into the repo is in
/// progress or was interrupted.
/// Returns [`FetchError::InvalidArgument`] if a link inside the repo points
/// outside it.
/// Returns [`FetchError::InvalidArgument`] if `dir` is inside the cache or the
/// repo, if `<dir>/<folder>` already exists, or if its volume lacks the free
/// space the copy needs.
/// Returns [`FetchError::InvalidArgument`] if an interrupted move left the
/// repo's entry set aside and something else is in its place, or its link
/// leads to a volume that is not there.
/// Returns [`FetchError::Io`] if the cache directory cannot be determined or
/// a directory cannot be read.
pub fn plan_move(repo_type: RepoType, repo_id: &str, dir: &Path) -> Result<MovePlan, FetchError> {
    plan_in(&super::hf_cache_dir()?, repo_type, repo_id, Some(dir))
}

/// Plans moving the cached repo `repo_id` of type `repo_type`, now behind a
/// link, back into the cache (new in v0.13.0).
///
/// Its bytes are copied from the directory the link points to into the
/// cache, and replace the link. When an interrupted move left the repo's
/// entry set aside as a directory, putting it back is the whole move
/// ([`MoveKind::Finish`]).
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if `repo_id` could name a path
/// outside the cache.
/// Returns [`FetchError::InvalidArgument`] if the repo is not cached, or is
/// not behind a link and no interrupted move left anything to finish.
/// Returns [`FetchError::InvalidArgument`] if the repo's link points to a
/// directory not named like its cache folder, or holding neither `blobs/` nor
/// `snapshots/`.
/// Returns [`FetchError::InvalidArgument`] if a download into the repo is in
/// progress or was interrupted.
/// Returns [`FetchError::InvalidArgument`] if a link inside the repo points
/// outside it.
/// Returns [`FetchError::InvalidArgument`] if the cache's volume lacks the
/// free space the copy needs.
/// Returns [`FetchError::InvalidArgument`] if an interrupted move left the
/// repo's entry set aside and something else is in its place, or its link
/// leads to a volume that is not there.
/// Returns [`FetchError::Io`] if the cache directory cannot be determined or
/// a directory cannot be read.
pub fn plan_move_back(repo_type: RepoType, repo_id: &str) -> Result<MovePlan, FetchError> {
    plan_in(&super::hf_cache_dir()?, repo_type, repo_id, None)
}

/// Performs `plan`: copies and verifies the repo, swaps the cache entry, checks
/// it, and drops the original, or keeps it with `keep_original` (new in
/// v0.13.0).
///
/// See [`apply_move_with_progress`].
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`], [`FetchError::Checksum`] or
/// [`FetchError::Io`] in the cases [`apply_move_with_progress`] lists.
pub fn apply_move(plan: &MovePlan, keep_original: bool) -> Result<MoveReport, FetchError> {
    apply_move_with_progress(plan, keep_original, |_| {})
}

/// [`apply_move`], reporting each step through `on_event` (new in v0.13.0).
///
/// What an interrupted earlier move left ([`MovePlan::recovery`]) is dealt
/// with first: an entry set aside is put back, and an original whose drop was
/// cut short is dropped (or kept), but only once the cache entry is seen to
/// hold every file the original holds. An original that is still in the way
/// stops the move there. For [`MoveKind::Finish`] that is all; otherwise the
/// move is planned again, and must still be the move `plan` describes.
///
/// Before any byte is copied, a link from the cache to the staging directory
/// is created, a file is read through it, and the link is removed, so a
/// destination the cache cannot link to, or whose link does not lead there,
/// fails at once; a volume that cannot hard-link gets separate copies
/// instead. After the copy the source is walked again and must not have
/// changed, and the staged tree must hold what the source holds. Any failure
/// before the swap leaves the cache entry untouched and the staged files in
/// place for the next run; a failure during the swap, or a tree read through
/// the new link that is not the staged one, puts the entry back.
///
/// With `keep_original`, an original that was a directory in the cache is
/// kept at `<cache>/.hf-fm-move/<folder>`, and one behind a link stays where
/// it is. An original that cannot be deleted is reported as
/// [`MoveOriginal::Left`], and the move still succeeds.
///
/// A [`MoveKind::Relink`] copies nothing and deletes nothing, so
/// `keep_original` does not apply to it (new in v0.14.0). The relink is
/// planned again, and each file of the copy that a `SHA256` name can check
/// is hashed against it; the copy is then walked again and must not have
/// changed. The new link is made at `<cache>/.hf-fm-move/<folder>.relink`,
/// and the tree read through it must be the copy's; only then is the old link
/// removed (never what it pointed at) and the new one renamed onto the entry.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if the cache changed since the
/// plan into a different move, or in any of the ways [`plan_move`] (or, for
/// a relink, [`plan_relink`]) refuses.
/// Returns [`FetchError::InvalidArgument`] if a file of a relink's copy does
/// not hash to the blob name it is checked against, if the copy changed while
/// it was checked, or if a link to it does not read as the copy (the cache
/// entry is then left as it was).
/// Returns [`FetchError::InvalidArgument`] if a kept original is in the way
/// of `keep_original`.
/// Returns [`FetchError::InvalidArgument`] if an original an interrupted
/// move left cannot be dropped or kept, and is in the way of the swap.
/// Returns [`FetchError::InvalidArgument`] if the cache cannot link to the
/// destination, or a link to it does not lead there.
/// Returns [`FetchError::InvalidArgument`] if the destination's volume cannot
/// hard-link and lacks the room for separate copies of the hard-linked files.
/// Returns [`FetchError::InvalidArgument`] if the source changed during the
/// copy, or the staged tree does not hold what the source holds.
/// Returns [`FetchError::InvalidArgument`] if the tree read through the new
/// link is not the one copied (the swap is then undone).
/// Returns [`FetchError::Checksum`] if a copy does not read back as the bytes
/// copied.
/// Returns [`FetchError::Io`] if the cache entry cannot be set aside or
/// replaced (the swap is then undone); a file inside it in use is reported
/// with [`std::io::ErrorKind::ResourceBusy`].
/// Returns [`FetchError::Io`] on any other filesystem failure.
pub fn apply_move_with_progress<F>(
    plan: &MovePlan,
    keep_original: bool,
    mut on_event: F,
) -> Result<MoveReport, FetchError>
where
    F: FnMut(MoveEvent<'_>),
{
    if matches!(plan.kind, MoveKind::Relink { .. }) {
        return relink::apply_relink(plan, &mut on_event);
    }
    let mut report = MoveReport {
        recovered: plan.recovery,
        ..MoveReport::default()
    };
    let kept = kept_path(&plan.cache_dir, &plan.folder);
    if keep_original
        && matches!(plan.kind, MoveKind::Relocate)
        && std::fs::symlink_metadata(&kept).is_ok()
    {
        return Err(FetchError::InvalidArgument(format!(
            "a kept original is already at {} (delete it or move without keeping the original)",
            kept.display()
        )));
    }

    // An original an interrupted drop was deleting: nothing needs it.
    let _ = remove_any(&move_dir_child(&plan.cache_dir, &plan.folder, DROP_SUFFIX));
    match plan.recovery {
        Some(MoveRecovery::RestoreAside) => restore_aside(plan)?,
        Some(MoveRecovery::FinishDrop) => {
            report.original = Some(if entry_holds_aside(plan) {
                settle_aside(plan, keep_original, &mut on_event)
            } else {
                MoveOriginal::Left {
                    // BORROW: explicit .clone() for owned PathBuf
                    path: plan.aside.clone(),
                    // BORROW: explicit .to_owned() for &str → owned String
                    reason: "the cache entry does not hold every file the original holds, so it was not deleted"
                        .to_owned(),
                }
            });
        }
        Some(MoveRecovery::FinishRelink) => relink::finish_relink(
            &plan.entry,
            &move_dir_child(&plan.cache_dir, &plan.folder, RELINK_SUFFIX),
        )?,
        None => {}
    }
    // A new link an interrupted relink made beside the entry: nothing needs
    // it, and a move leaves the name alone when it is anything else.
    let _ = relink::clear_stale_relink(
        &plan.entry,
        &move_dir_child(&plan.cache_dir, &plan.folder, RELINK_SUFFIX),
    );
    // A swap needs the aside's name free.
    if plan.kind != MoveKind::Finish && std::fs::symlink_metadata(&plan.aside).is_ok() {
        let reason = match &report.original {
            // BORROW: explicit .as_str() instead of Deref coercion
            Some(MoveOriginal::Left { reason, .. }) => reason.as_str(),
            Some(MoveOriginal::Dropped { .. } | MoveOriginal::Kept { .. }) | None => {
                "it is still there"
            }
        };
        return Err(FetchError::InvalidArgument(format!(
            "the original an interrupted move left at {} is in the way ({reason}; delete it and run again)",
            plan.aside.display()
        )));
    }
    if plan.kind == MoveKind::Finish {
        if let Some(move_dir) = plan.aside.parent() {
            let _ = std::fs::remove_dir(move_dir);
        }
        return Ok(report);
    }

    // The cache may have changed since the plan; what is done is what it is now.
    let fresh = plan_in(
        &plan.cache_dir,
        plan.repo_type,
        // BORROW: explicit .as_str() instead of Deref coercion
        plan.repo_id.as_str(),
        plan.requested_dir.as_deref(),
    )?;
    if fresh.kind != plan.kind || fresh.destination != plan.destination {
        return Err(FetchError::InvalidArgument(format!(
            "{} changed since the move was planned (plan it again)",
            plan.repo_type.address(&plan.repo_id)
        )));
    }

    let hard_links_work = prepare(&fresh)?;
    prune_staging(&fresh)?;
    copy_all(&fresh, hard_links_work, &mut report, &mut on_event)?;

    // The source must not have changed while it was copied.
    let after = walk(&fresh.source)?;
    if !same_tree(&fresh.entries, &after, true) || fresh_download_in_progress(&fresh) {
        return Err(FetchError::InvalidArgument(format!(
            "{} changed while it was copied (the copied files are kept at {}, and the next run copies only the difference)",
            fresh.repo_type.address(&fresh.repo_id),
            fresh.staging.display()
        )));
    }
    // The staged tree, as the destination's volume records it: the swap is
    // checked against it, since a volume with coarse timestamps (FAT32,
    // exFAT) rounds the source's modification times.
    let staged = walk(&fresh.staging)?;
    if !same_tree(&fresh.entries, &staged, false) {
        return Err(FetchError::InvalidArgument(format!(
            "the copy at {} does not hold what {} holds (it is kept, and the next run copies only the difference)",
            fresh.staging.display(),
            fresh.repo_type.address(&fresh.repo_id)
        )));
    }

    on_event(MoveEvent::Swapping);
    swap(&fresh)?;
    check_swapped(&fresh, &staged)?;
    // BORROW: explicit .clone_from() for owned Option<PathBuf>
    report.link_target.clone_from(&fresh.link_target);
    // BORROW: explicit .clone_from() for owned Option<String>
    report.link_fallback.clone_from(&fresh.link_fallback);
    report.original = Some(settle_aside(&fresh, keep_original, &mut on_event));
    // The move directories, once empty; one holding a kept original stays.
    for move_dir in [fresh.staging.parent(), fresh.aside.parent()]
        .into_iter()
        .flatten()
    {
        let _ = std::fs::remove_dir(move_dir);
    }
    Ok(report)
}

/// Bytes in the cache's [`MOVE_DIR_NAME`] directory: originals kept by
/// `keep_original`, and what an interrupted move left (new in v0.13.0).
///
/// No listing of the cache counts them, so `du` states them apart. Links are
/// not followed, so an original kept behind a link elsewhere is not counted.
/// `0` when there is none.
///
/// # Errors
///
/// Returns [`FetchError::Io`] if the cache directory cannot be determined.
pub fn move_leftover_bytes() -> Result<u64, FetchError> {
    Ok(super::dir_bytes(
        &super::hf_cache_dir()?.join(MOVE_DIR_NAME),
    ))
}

/// Repos an interrupted move left out of the cache: set aside in the cache's
/// [`MOVE_DIR_NAME`] directory and not put back (new in v0.13.0).
///
/// What a [`StrandedMove`] names must not be deleted with the rest of that
/// directory; the next `cache move` of the repo, `--back` included, puts it
/// back. Empty when there is none, which is the usual case.
///
/// # Errors
///
/// Returns [`FetchError::Io`] if the cache directory cannot be determined.
/// Returns [`FetchError::Io`] if its move directory exists but cannot be read.
pub fn stranded_moves() -> Result<Vec<StrandedMove>, FetchError> {
    stranded_in(&super::hf_cache_dir()?)
}

/// [`stranded_moves`] for the cache at `cache_dir`.
fn stranded_in(cache_dir: &Path) -> Result<Vec<StrandedMove>, FetchError> {
    let move_dir = cache_dir.join(MOVE_DIR_NAME);
    let read = match std::fs::read_dir(&move_dir) {
        Ok(read) => read,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(FetchError::Io {
                path: move_dir,
                source: e,
            });
        }
    };
    let mut names: Vec<String> = Vec::new();
    for entry in read {
        let entry = entry.map_err(|e| FetchError::Io {
            // BORROW: explicit .clone() for owned PathBuf
            path: move_dir.clone(),
            source: e,
        })?;
        if let Some(name) = entry.file_name().to_str() {
            // BORROW: explicit .to_owned() for &str → owned String
            names.push(name.to_owned());
        }
    }
    names.sort();
    let stranded = names
        .iter()
        .filter_map(|name| {
            if let Some(folder) = name.strip_suffix(RELINK_SUFFIX) {
                return stranded_relink(cache_dir, &move_dir, folder, name);
            }
            let folder = name.strip_suffix(ASIDE_SUFFIX)?;
            let (repo_type, repo_id) = crate::cache_layout::parse_repo_folder_name(folder)?;
            let entry = cache_dir.join(folder);
            let aside = move_dir.join(name);
            // Only a finished swap makes the aside an original nothing needs.
            let finished = matches!(
                recovery_state(&entry, &aside, &repo_type.address(&repo_id)),
                Ok(Some(MoveRecovery::FinishDrop))
            );
            (!finished).then_some(StrandedMove {
                repo_type,
                repo_id,
                aside,
                new_link: false,
            })
        })
        .collect();
    Ok(stranded)
}

/// The repo an interrupted relink left out of the cache, for
/// [`stranded_in`]: its new link, `name` in `move_dir`, is there and its
/// cache entry, `folder` in `cache_dir`, is not. `None` otherwise, as when the
/// entry is still in place beside a new link that nothing needs.
fn stranded_relink(
    cache_dir: &Path,
    move_dir: &Path,
    folder: &str,
    name: &str,
) -> Option<StrandedMove> {
    let (repo_type, repo_id) = crate::cache_layout::parse_repo_folder_name(folder)?;
    let aside = move_dir.join(name);
    relink::relink_recovery(&cache_dir.join(folder), &aside).map(|_| StrandedMove {
        repo_type,
        repo_id,
        aside,
        new_link: true,
    })
}

/// What an interrupted move left for the repo whose cache entry is `entry`
/// and whose aside is `aside`: nothing (no aside), a finished swap (the entry
/// reads as a repo again), or an entry to put back.
///
/// An entry that is a link whose destination is missing is put back only
/// when the volume of that destination is there (its parent directory
/// exists), which is the state a swap cut short leaves. A link to a drive
/// that is not connected is refused instead: the repo may be whole there, and
/// newer than what was set aside.
///
/// # Errors
///
/// Returns [`FetchError::InvalidArgument`] if the entry's link leads to a
/// volume that is not there, or if something else is in the entry's place.
fn recovery_state(
    entry: &Path,
    aside: &Path,
    address: &str,
) -> Result<Option<MoveRecovery>, FetchError> {
    if std::fs::symlink_metadata(aside).is_err() {
        return Ok(None);
    }
    if holds_repo(entry) {
        return Ok(Some(MoveRecovery::FinishDrop));
    }
    let Ok(meta) = std::fs::symlink_metadata(entry) else {
        // Set aside, and nothing put in its place.
        return Ok(Some(MoveRecovery::RestoreAside));
    };
    if meta.file_type().is_symlink() {
        let target = link_destination(entry);
        if target
            .as_deref()
            .and_then(Path::parent)
            .is_some_and(Path::is_dir)
        {
            return Ok(Some(MoveRecovery::RestoreAside));
        }
        return Err(FetchError::InvalidArgument(format!(
            "{} links to {}, which cannot be reached, and an interrupted move of {address} left {} \
             (connect the drive and run again; if it is gone for good, delete the link and rename {} to {})",
            entry.display(),
            target.as_deref().unwrap_or(entry).display(),
            aside.display(),
            aside.display(),
            entry.display()
        )));
    }
    // `junction::create` makes the directory, then turns it into a link.
    if meta.is_dir() && is_empty_dir(entry) {
        return Ok(Some(MoveRecovery::RestoreAside));
    }
    Err(FetchError::InvalidArgument(format!(
        "{} is in the way of restoring {} (move it away and run again)",
        entry.display(),
        aside.display()
    )))
}

/// Where the link at `link` points, as written, read against the link's own
/// directory when relative; `None` when it is not a link.
fn link_destination(link: &Path) -> Option<PathBuf> {
    let target = strip_verbatim_prefix(std::fs::read_link(link).ok()?);
    Some(match link.parent() {
        Some(parent) => parent.join(target),
        None => target,
    })
}

/// Whether `dir` reads as a cached repo: a directory (or a link to one)
/// holding `blobs/` or `snapshots/`.
fn holds_repo(dir: &Path) -> bool {
    std::fs::metadata(dir).is_ok_and(|m| m.is_dir())
        && (crate::cache_layout::blobs_dir(dir).is_dir()
            || crate::cache_layout::snapshots_dir(dir).is_dir())
}

/// Whether `dir` is a directory with nothing in it, as `junction::create`
/// leaves one when it stops short.
fn is_empty_dir(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|mut d| d.next().is_none())
}

/// Where `keep_original` keeps an original that was a directory in the cache.
fn kept_path(cache_dir: &Path, folder: &str) -> PathBuf {
    cache_dir.join(MOVE_DIR_NAME).join(folder)
}

/// A name inside a [`MOVE_DIR_NAME`] directory: the folder name and a suffix.
fn move_dir_child(parent: &Path, folder: &str, suffix: &str) -> PathBuf {
    parent.join(MOVE_DIR_NAME).join(format!("{folder}{suffix}"))
}

/// [`plan_move`] (`dir` is `Some`) or [`plan_move_back`] (`None`) for the
/// cache at `cache_dir`.
fn plan_in(
    cache_dir: &Path,
    repo_type: RepoType,
    repo_id: &str,
    dir: Option<&Path>,
) -> Result<MovePlan, FetchError> {
    let address = repo_type.address(repo_id);
    if !crate::cache_layout::is_safe_repo_filename(repo_id) {
        return Err(FetchError::InvalidArgument(format!(
            "{address} is not a valid repo ID (refusing to move outside the cache)"
        )));
    }
    let folder = crate::cache_layout::repo_folder_name_for(repo_type, repo_id);
    let entry = crate::cache_layout::repo_dir_for(cache_dir, repo_type, repo_id);
    let aside = move_dir_child(cache_dir, &folder, ASIDE_SUFFIX);

    // What an interrupted move left: the entry set aside, and either not
    // replaced (put it back) or replaced (finish the drop). Or what an
    // interrupted relink left: its new link, checked, and no entry.
    let relink = move_dir_child(cache_dir, &folder, RELINK_SUFFIX);
    let recovery = recovery_state(&entry, &aside, &address)?
        .or_else(|| relink::relink_recovery(&entry, &relink));
    // The files a swap cut short had staged, when its link names them.
    let interrupted_staging = if recovery == Some(MoveRecovery::RestoreAside) {
        link_destination(&entry)
            .and_then(|d| {
                d.parent()
                    .map(|p| move_dir_child(p, &folder, STAGING_SUFFIX))
            })
            .filter(|staging| staging.is_dir())
    } else {
        None
    };
    // The entry as it is, or as it is once the aside is put back, or the
    // relink's new link renamed into place.
    let current = match recovery {
        Some(MoveRecovery::RestoreAside) => &aside,
        Some(MoveRecovery::FinishRelink) => &relink,
        Some(MoveRecovery::FinishDrop) | None => &entry,
    };
    let current_meta = std::fs::symlink_metadata(current).map_err(|e| {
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
    let current_target = if current_meta.file_type().is_symlink() {
        Some(guarded_target(current, &folder, &address)?)
    } else {
        None
    };

    let (kind, destination) = match (dir, &current_target) {
        (Some(dir), None) => (MoveKind::Relocate, resolve_dir(dir)?.join(&folder)),
        (Some(dir), Some(target)) => {
            let destination = resolve_dir(dir)?.join(&folder);
            if same_dir(&destination, target) {
                // Unless an interrupted move left something to finish here.
                if recovery.is_none() {
                    return Err(FetchError::InvalidArgument(format!(
                        "{address} is already at {} (nothing to move)",
                        destination.display()
                    )));
                }
                (MoveKind::Finish, destination)
            } else {
                (
                    MoveKind::MoveAgain {
                        // BORROW: explicit .clone() for owned PathBuf
                        from: target.clone(),
                    },
                    destination,
                )
            }
        }
        (None, Some(target)) => (
            MoveKind::Back {
                // BORROW: explicit .clone() for owned PathBuf
                from: target.clone(),
            },
            // BORROW: explicit .clone() for owned PathBuf
            entry.clone(),
        ),
        (None, None) => {
            // Putting back an entry set aside, or finishing a drop, is all
            // a move back has left to do.
            if recovery.is_none() {
                return Err(FetchError::InvalidArgument(format!(
                    "{address} is not behind a link (nothing to move back)"
                )));
            }
            // BORROW: explicit .clone() for owned PathBuf
            (MoveKind::Finish, entry.clone())
        }
    };

    // The directory the bytes are read from now, and the one they are read
    // from once the aside is back.
    // BORROW: explicit .clone() for owned PathBuf, keeping `current_target` for `source`
    let walk_from = current_target.clone().unwrap_or_else(|| current.clone());
    // BORROW: explicit .clone() for owned PathBuf
    let source = current_target.unwrap_or_else(|| entry.clone());
    // BORROW: explicit .to_path_buf() for owned PathBuf
    let staging_parent = if matches!(kind, MoveKind::Back { .. }) {
        cache_dir.to_path_buf()
    } else {
        destination
            .parent()
            .map_or_else(|| cache_dir.to_path_buf(), Path::to_path_buf)
    };
    let staging = move_dir_child(&staging_parent, &folder, STAGING_SUFFIX);
    // A move away leaves a link, which names the destination's volume where
    // it can.
    let links = matches!(kind, MoveKind::Relocate | MoveKind::MoveAgain { .. });
    let (volume, link_fallback) = if links {
        volume::resolve(&destination)
    } else {
        (None, None)
    };
    let link_target = links.then(|| {
        volume.as_ref().map_or_else(
            // BORROW: explicit .clone() for owned PathBuf
            || destination.clone(),
            |volume| volume.apply(&destination),
        )
    });

    let mut plan = MovePlan {
        repo_type,
        // BORROW: explicit .to_owned() for &str → owned String
        repo_id: repo_id.to_owned(),
        kind,
        entry,
        source,
        destination,
        staging,
        aside,
        creates_parent: !staging_parent.exists(),
        files: 0,
        bytes: 0,
        bytes_staged: 0,
        hard_links: 0,
        symlinks: 0,
        available_space: None,
        same_volume: false,
        recovery,
        stale_staging: None,
        link_target,
        link_fallback,
        files_to_hash: 0,
        bytes_to_hash: 0,
        unchecked_files: 0,
        // BORROW: explicit .to_path_buf() for owned PathBuf
        cache_dir: cache_dir.to_path_buf(),
        folder,
        requested_dir: dir.map(Path::to_path_buf),
        entries: Vec::new(),
        flattened_links: 0,
        volume,
    };
    plan.stale_staging = interrupted_staging.filter(|staging| !same_dir(staging, &plan.staging));
    if plan.kind == MoveKind::Finish {
        return Ok(plan);
    }

    check_destination(&plan, &walk_from, &staging_parent)?;
    if download_in_progress_at(cache_dir, &plan.folder, &walk_from) {
        return Err(FetchError::InvalidArgument(format!(
            "a download into {address} is in progress or was interrupted \
             (a partial download, or a download lock another process holds)"
        )));
    }

    plan.entries = walk(&walk_from)?;
    let escaping: Vec<String> = plan
        .entries
        .iter()
        .filter_map(|e| match &e.kind {
            EntryKind::Link { target } if link_escapes(&e.rel, target) => {
                Some(format!("{} -> {}", e.rel.display(), target.display()))
            }
            EntryKind::Link { .. } | EntryKind::Dir | EntryKind::File { .. } => None,
        })
        .collect();
    if let Some(first) = escaping.first() {
        return Err(FetchError::InvalidArgument(format!(
            "{address} holds {} link(s) pointing outside it, which would dangle once it is moved \
             (first: {first}; huggingface_hub's shared blob store links blobs this way)",
            escaping.len()
        )));
    }

    count_entries(&mut plan);
    let existing = existing_ancestor(&staging_parent);
    plan.available_space = existing.and_then(|p| fs2::available_space(p).ok());
    plan.same_volume = match (existing.and_then(volume_id), volume_id(&walk_from)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    };
    if let Some(available) = plan.available_space
        && available < plan.bytes_to_copy()
    {
        return Err(FetchError::InvalidArgument(format!(
            "not enough free space for {address} at {} (needs {} bytes, {available} available)",
            staging_parent.display(),
            plan.bytes_to_copy()
        )));
    }
    Ok(plan)
}

/// Fills in `plan`'s counts from its walked tree, reading the staging
/// directory for what an earlier run already copied.
fn count_entries(plan: &mut MovePlan) {
    // EXPLICIT: accumulates several counts over one pass
    for e in &plan.entries {
        match &e.kind {
            EntryKind::Dir => {}
            EntryKind::Link { .. } => plan.symlinks += 1,
            EntryKind::File {
                link_to: Some(_), ..
            } => {
                plan.files += 1;
                plan.hard_links += 1;
            }
            EntryKind::File {
                len,
                modified,
                link_to: None,
            } => {
                plan.files += 1;
                plan.bytes = plan.bytes.saturating_add(*len);
                if staged_matches(&plan.staging.join(&e.rel), *len, *modified) {
                    plan.bytes_staged = plan.bytes_staged.saturating_add(*len);
                }
            }
        }
    }
}

/// Refuses a destination inside the cache or the source, one that already
/// exists, and one on a network share.
fn check_destination(
    plan: &MovePlan,
    walk_from: &Path,
    staging_parent: &Path,
) -> Result<(), FetchError> {
    let address = plan.repo_type.address(&plan.repo_id);
    if matches!(plan.kind, MoveKind::Back { .. }) {
        return Ok(());
    }
    if std::fs::symlink_metadata(&plan.destination).is_ok() {
        return Err(FetchError::InvalidArgument(format!(
            "{} already exists (refusing to merge {address} into it; remove it or choose another directory)",
            plan.destination.display()
        )));
    }
    if is_network_path(staging_parent) {
        return Err(FetchError::InvalidArgument(format!(
            "{} is on a network share, which a junction cannot lead to (choose a local volume)",
            staging_parent.display()
        )));
    }
    if is_inside(staging_parent, &plan.cache_dir) {
        return Err(FetchError::InvalidArgument(format!(
            "{} is inside the cache (choose a directory outside {})",
            staging_parent.display(),
            plan.cache_dir.display()
        )));
    }
    if is_inside(staging_parent, walk_from) {
        return Err(FetchError::InvalidArgument(format!(
            "{} is inside {address} itself (choose a directory outside it)",
            staging_parent.display()
        )));
    }
    Ok(())
}

/// Whether `path`, a canonical path, is `outer` or inside it, once `outer`
/// is made canonical too; `false` when `outer` cannot be resolved.
fn is_inside(path: &Path, outer: &Path) -> bool {
    std::fs::canonicalize(outer)
        .map(strip_verbatim_prefix)
        .is_ok_and(|outer| path.starts_with(outer))
}

/// Whether `path` names a network share: a UNC path (`\\server\share`), as
/// `canonicalize` also returns for a drive letter mapped to one. A Windows
/// junction cannot lead there (the system refuses to follow it); a symlink on
/// Unix can, and its paths never take this form.
fn is_network_path(path: &Path) -> bool {
    matches!(
        path.components().next(),
        Some(Component::Prefix(prefix))
            if matches!(prefix.kind(), std::path::Prefix::UNC(..) | std::path::Prefix::VerbatimUNC(..))
    )
}

/// Whether a download into the repo whose cache folder is `folder` is in
/// progress or was interrupted: a partial download in `source`'s `blobs/`,
/// or a download lock another process holds.
fn download_in_progress_at(cache_dir: &Path, folder: &str, source: &Path) -> bool {
    super::scan_partials(&crate::cache_layout::blobs_dir(source)).0
        || download_lock_held_for(cache_dir, folder)
}

/// [`download_in_progress_at`] for a plan's source.
fn fresh_download_in_progress(plan: &MovePlan) -> bool {
    download_in_progress_at(&plan.cache_dir, &plan.folder, &plan.source)
}

/// The real directory the link at `link` resolves to, once it has passed the
/// checks a move needs before anything there is deleted: named `folder`, and
/// holding a `blobs/` or a `snapshots/` directory (the checks `cache delete
/// --with-target` makes).
fn guarded_target(link: &Path, folder: &str, address: &str) -> Result<PathBuf, FetchError> {
    let target = std::fs::canonicalize(link)
        .map(strip_verbatim_prefix)
        .map_err(|e| {
            FetchError::InvalidArgument(format!("failed to resolve the link of {address}: {e}"))
        })?;
    if target.file_name().and_then(std::ffi::OsStr::to_str) != Some(folder) {
        return Err(FetchError::InvalidArgument(format!(
            "{address} links to {} (not a directory named {folder}); refusing to move it",
            target.display()
        )));
    }
    if !crate::cache_layout::blobs_dir(&target).is_dir()
        && !crate::cache_layout::snapshots_dir(&target).is_dir()
    {
        return Err(FetchError::InvalidArgument(format!(
            "{address} links to {} (no blobs/ or snapshots/ directory inside); refusing to move it",
            target.display()
        )));
    }
    Ok(target)
}

/// `dir` as an absolute path whose existing part is canonical (links
/// resolved, no `\\?\` prefix), so it compares with the cache's own path.
fn resolve_dir(dir: &Path) -> Result<PathBuf, FetchError> {
    let io = |e: std::io::Error| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: dir.to_path_buf(),
        source: e,
    };
    let absolute = std::path::absolute(dir).map_err(io)?;
    let existing = existing_ancestor(&absolute).ok_or_else(|| {
        FetchError::InvalidArgument(format!("{} has no existing parent", dir.display()))
    })?;
    if !existing.is_dir() {
        return Err(FetchError::InvalidArgument(format!(
            "{} is not a directory",
            existing.display()
        )));
    }
    let mut resolved = strip_verbatim_prefix(std::fs::canonicalize(existing).map_err(io)?);
    if let Ok(rest) = absolute.strip_prefix(existing) {
        resolved.push(rest);
    }
    Ok(resolved)
}

/// The deepest of `path` and its ancestors that exists.
fn existing_ancestor(path: &Path) -> Option<&Path> {
    path.ancestors().find(|p| p.exists())
}

/// Whether `a` and `b` name the same directory, comparing canonical paths.
fn same_dir(a: &Path, b: &Path) -> bool {
    let canonical = |p: &Path| std::fs::canonicalize(p).map(strip_verbatim_prefix).ok();
    match (canonical(a), canonical(b)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// Whether the link at `rel` (relative to the repo directory), pointing to
/// `target`, leads outside the repo: an absolute target, or one whose `..`
/// climbs above the repo directory.
fn link_escapes(rel: &Path, target: &Path) -> bool {
    if target.has_root() || target.is_absolute() {
        return true;
    }
    let mut depth = rel.parent().map_or(0, |p| {
        p.components()
            .filter(|c| matches!(c, Component::Normal(_)))
            .count()
    });
    for component in target.components() {
        match component {
            Component::Normal(_) => depth += 1,
            Component::ParentDir => match depth.checked_sub(1) {
                Some(d) => depth = d,
                None => return true,
            },
            Component::CurDir => {}
            Component::Prefix(_) | Component::RootDir => return true,
        }
    }
    false
}

/// Walks the tree under `root` (following `root` itself when it is a link,
/// and nothing below it), depth first and in name order, so a directory
/// comes before its contents and `blobs/` before `snapshots/`. A file that is
/// the same physical file as an earlier one records its index.
fn walk(root: &Path) -> Result<Vec<Entry>, FetchError> {
    let mut entries: Vec<Entry> = Vec::new();
    let mut first_by_id: HashMap<FileId, usize> = HashMap::new();
    walk_into(root, Path::new(""), &mut entries, &mut first_by_id)?;
    Ok(entries)
}

/// One directory level of [`walk`].
fn walk_into(
    root: &Path,
    rel_dir: &Path,
    entries: &mut Vec<Entry>,
    first_by_id: &mut HashMap<FileId, usize>,
) -> Result<(), FetchError> {
    let dir = root.join(rel_dir);
    let io = |path: &Path, e: std::io::Error| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: path.to_path_buf(),
        source: e,
    };
    let mut names: Vec<std::ffi::OsString> = std::fs::read_dir(&dir)
        .map_err(|e| io(&dir, e))?
        .map(|entry| entry.map(|entry| entry.file_name()))
        .collect::<Result<_, _>>()
        .map_err(|e| io(&dir, e))?;
    names.sort();
    for name in names {
        let rel = rel_dir.join(&name);
        let path = root.join(&rel);
        let meta = std::fs::symlink_metadata(&path).map_err(|e| io(&path, e))?;
        if meta.file_type().is_symlink() {
            let target = std::fs::read_link(&path).map_err(|e| io(&path, e))?;
            entries.push(Entry {
                rel,
                kind: EntryKind::Link { target },
            });
        } else if meta.is_dir() {
            entries.push(Entry {
                // BORROW: explicit .clone() for owned PathBuf
                rel: rel.clone(),
                kind: EntryKind::Dir,
            });
            walk_into(root, &rel, entries, first_by_id)?;
        } else {
            let index = entries.len();
            let link_to = physical_id(&path, &meta).and_then(|id| {
                let first = *first_by_id.entry(id).or_insert(index);
                (first != index).then_some(first)
            });
            entries.push(Entry {
                rel,
                kind: EntryKind::File {
                    len: meta.len(),
                    modified: meta.modified().ok(),
                    link_to,
                },
            });
        }
    }
    Ok(())
}

/// Whether two walked trees hold the same entries: same paths and kinds, same
/// lengths and link targets, and with `with_times` the same modification
/// times. Which names are hard links is not compared: the copy may hold
/// separate files where its volume cannot hard-link.
fn same_tree(a: &[Entry], b: &[Entry], with_times: bool) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.rel == y.rel
                && match (&x.kind, &y.kind) {
                    (EntryKind::Dir, EntryKind::Dir) => true,
                    (EntryKind::Link { target: t1 }, EntryKind::Link { target: t2 }) => t1 == t2,
                    (
                        EntryKind::File {
                            len: l1,
                            modified: m1,
                            ..
                        },
                        EntryKind::File {
                            len: l2,
                            modified: m2,
                            ..
                        },
                    ) => l1 == l2 && (!with_times || m1 == m2),
                    (EntryKind::Dir | EntryKind::Link { .. } | EntryKind::File { .. }, _) => false,
                }
        })
}

/// Whether the staged file at `staged` can be trusted as a verified copy: a
/// regular file with the source's length and modification time, which only a
/// verified copy is given before it takes its final name.
///
/// The times are compared to within [`MTIME_TOLERANCE`], since a volume with
/// coarse timestamps stores the time it was given rounded (FAT32 to two
/// seconds, exFAT to ten milliseconds); a file rewritten since it was staged
/// has a time far from the one the copy was given.
fn staged_matches(staged: &Path, len: u64, modified: Option<SystemTime>) -> bool {
    let Some(modified) = modified else {
        return false;
    };
    std::fs::symlink_metadata(staged).is_ok_and(|meta| {
        meta.is_file()
            && meta.len() == len
            && meta.modified().is_ok_and(|staged_time| {
                let gap = staged_time
                    .duration_since(modified)
                    .or_else(|_| modified.duration_since(staged_time));
                gap.is_ok_and(|gap| gap <= MTIME_TOLERANCE)
            })
    })
}

/// Puts back the cache entry an interrupted move set aside, removing what is
/// in its place: a link that does not resolve, or an empty directory.
fn restore_aside(plan: &MovePlan) -> Result<(), FetchError> {
    let removed = match std::fs::symlink_metadata(&plan.entry) {
        Ok(meta) if meta.file_type().is_symlink() => remove_dir_link(&plan.entry),
        // The empty directory a link was being made from; never a full one.
        Ok(meta) if meta.is_dir() => std::fs::remove_dir(&plan.entry),
        Ok(_) | Err(_) => Ok(()),
    };
    removed.map_err(|e| FetchError::Io {
        // BORROW: explicit .clone() for owned PathBuf
        path: plan.entry.clone(),
        source: e,
    })?;
    std::fs::rename(&plan.aside, &plan.entry).map_err(|e| FetchError::Io {
        // BORROW: explicit .clone() for owned PathBuf
        path: plan.aside.clone(),
        source: rename_error(e),
    })
}

/// Whether the cache entry holds every entry of the original set aside, the
/// check before an interrupted move's drop is finished: each directory, each
/// file with its length, and each link with its target. The entry may hold
/// more (files downloaded into the moved repo since).
fn entry_holds_aside(plan: &MovePlan) -> bool {
    let (Ok(entry), Ok(aside)) = (walk(&plan.entry), walk(&plan.aside)) else {
        return false;
    };
    let held: HashMap<&Path, &EntryKind> = entry
        .iter()
        // BORROW: explicit .as_path() for &PathBuf → &Path map key
        .map(|e| (e.rel.as_path(), &e.kind))
        .collect();
    aside.iter().all(|e| {
        // BORROW: explicit .as_path() for &PathBuf → &Path map key
        match (held.get(e.rel.as_path()), &e.kind) {
            (Some(EntryKind::Dir), EntryKind::Dir) => true,
            (Some(EntryKind::File { len: held, .. }), EntryKind::File { len, .. }) => held == len,
            (Some(EntryKind::Link { target: held }), EntryKind::Link { target }) => held == target,
            _ => false,
        }
    })
}

/// Creates the destination's parent and the staging directory, and checks,
/// before any byte is copied, that the destination can hold a link and (when
/// the repo has hard links) a hard link. Returns whether hard links work.
fn prepare(plan: &MovePlan) -> Result<bool, FetchError> {
    let io = |path: &Path, e: std::io::Error| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: path.to_path_buf(),
        source: e,
    };
    std::fs::create_dir_all(&plan.staging).map_err(|e| io(&plan.staging, e))?;

    if !matches!(plan.kind, MoveKind::Back { .. }) {
        let probed = probe_link(plan);
        // The cache's move directory, made for the probe, once empty: until
        // the swap, nothing of the move is left in the cache.
        let _ = std::fs::remove_dir(plan.cache_dir.join(MOVE_DIR_NAME));
        probed?;
    }

    if plan.hard_links == 0 {
        return Ok(true);
    }
    let probe_file = plan.staging.join(PROBE_FILE);
    let probe_link = plan.staging.join(format!("{PROBE_FILE}.link"));
    let _ = std::fs::remove_file(&probe_link);
    std::fs::write(&probe_file, b"").map_err(|e| io(&probe_file, e))?;
    let works = std::fs::hard_link(&probe_file, &probe_link).is_ok();
    let _ = std::fs::remove_file(&probe_link);
    let _ = std::fs::remove_file(&probe_file);
    if !works {
        // The hard-linked names become copies: they need room too.
        let extra = plan
            .entries
            .iter()
            .filter_map(|e| match e.kind {
                EntryKind::File {
                    len,
                    link_to: Some(_),
                    ..
                } => Some(len),
                EntryKind::File { .. } | EntryKind::Dir | EntryKind::Link { .. } => None,
            })
            .fold(0_u64, u64::saturating_add);
        let needed = plan.bytes_to_copy().saturating_add(extra);
        if let Some(available) = fs2::available_space(&plan.staging).ok()
            && available < needed
        {
            return Err(FetchError::InvalidArgument(format!(
                "not enough free space at {} for separate copies of the hard-linked files \
                 (its volume cannot hard-link; needs {needed} bytes, {available} available)",
                plan.staging.display()
            )));
        }
    }
    Ok(works)
}

/// Creates a link from the cache to the staging directory, as the swap will
/// to the destination beside it, reads a file through it, and removes it. A
/// destination the cache cannot link to, or whose link the system does not
/// follow (a junction to a network share), fails here, before any byte is
/// copied.
fn probe_link(plan: &MovePlan) -> Result<(), FetchError> {
    let io = |path: &Path, e: std::io::Error| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: path.to_path_buf(),
        source: e,
    };
    let kind = if cfg!(windows) {
        "junctions"
    } else {
        "symlinks"
    };
    let probe = move_dir_child(&plan.cache_dir, &plan.folder, PROBE_SUFFIX);
    if let Some(parent) = probe.parent() {
        std::fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    }
    // A probe an interrupted run left is a link of ours; anything else at
    // that name is not, and makes the creation below fail.
    if std::fs::symlink_metadata(&probe).is_ok_and(|m| m.file_type().is_symlink()) {
        remove_dir_link(&probe).map_err(|e| io(&probe, e))?;
    }
    let marker = plan.staging.join(PROBE_FILE);
    std::fs::write(&marker, b"").map_err(|e| io(&marker, e))?;
    // Written as the swap will write the real link, through the volume.
    let linked = create_dir_link(&plan.link_path(&plan.staging), &probe);
    let followed = linked.is_ok() && probe.join(PROBE_FILE).is_file();
    let removed = if linked.is_ok() {
        remove_dir_link(&probe)
    } else {
        Ok(())
    };
    let _ = std::fs::remove_file(&marker);
    if let Err(e) = linked {
        return Err(FetchError::InvalidArgument(format!(
            "failed to link the cache to {} (choose a local volume that supports {kind}): {e}",
            plan.staging.display()
        )));
    }
    removed.map_err(|e| io(&probe, e))?;
    if !followed {
        return Err(FetchError::InvalidArgument(format!(
            "a link from the cache to {} does not lead there (choose a local volume; {kind} \
             cannot reach every kind of volume, network shares included)",
            plan.staging.display()
        )));
    }
    Ok(())
}

/// Removes from the staging directory whatever the repo does not hold (files
/// it no longer has, an interrupted copy's temp files), so the staged tree
/// becomes the repo's exactly.
fn prune_staging(plan: &MovePlan) -> Result<(), FetchError> {
    let staged = walk(&plan.staging)?;
    let wanted: HashMap<&Path, &EntryKind> = plan
        .entries
        .iter()
        // BORROW: explicit .as_path() for &PathBuf → &Path map key
        .map(|e| (e.rel.as_path(), &e.kind))
        .collect();
    for e in &staged {
        // BORROW: explicit .as_path() for &PathBuf → &Path map key
        let keep = match (wanted.get(e.rel.as_path()), &e.kind) {
            (Some(EntryKind::Dir), EntryKind::Dir)
            | (Some(EntryKind::File { .. }), EntryKind::File { .. }) => true,
            (Some(EntryKind::Link { target: want }), EntryKind::Link { target }) => want == target,
            _ => false,
        };
        if !keep {
            let path = plan.staging.join(&e.rel);
            remove_any(&path).map_err(|err| FetchError::Io { path, source: err })?;
        }
    }
    Ok(())
}

/// Copies every entry of `plan` into its staging directory.
fn copy_all<F>(
    plan: &MovePlan,
    hard_links_work: bool,
    report: &mut MoveReport,
    on_event: &mut F,
) -> Result<(), FetchError>
where
    F: FnMut(MoveEvent<'_>),
{
    let total_files = plan.files;
    let to_copy = plan
        .entries
        .iter()
        .filter_map(|e| match e.kind {
            // A hard-linked name is linked, not copied, where links work.
            EntryKind::File {
                link_to: Some(_), ..
            } if hard_links_work => None,
            EntryKind::File { len, modified, .. }
                if !staged_matches(&plan.staging.join(&e.rel), len, modified) =>
            {
                Some(len)
            }
            EntryKind::File { .. } | EntryKind::Dir | EntryKind::Link { .. } => None,
        })
        .fold(0_u64, u64::saturating_add);
    on_event(MoveEvent::Started {
        files: total_files,
        bytes: to_copy,
    });
    let progress_total = to_copy.saturating_mul(2);
    let mut done: u64 = 0;
    let mut buf = vec![0_u8; COPY_BLOCK];
    let mut index: usize = 0;

    // EXPLICIT: carries the file index, the progress counter and the report across entries
    for e in &plan.entries {
        let src = plan.source.join(&e.rel);
        let dst = plan.staging.join(&e.rel);
        let io = |path: &Path, err: std::io::Error| FetchError::Io {
            // BORROW: explicit .to_path_buf() for owned PathBuf
            path: path.to_path_buf(),
            source: err,
        };
        match &e.kind {
            EntryKind::Dir => std::fs::create_dir_all(&dst).map_err(|err| io(&dst, err))?,
            EntryKind::Link { target } => {
                if std::fs::read_link(&dst).ok().as_ref() != Some(target) {
                    if std::fs::symlink_metadata(&dst).is_ok() {
                        remove_any(&dst).map_err(|err| io(&dst, err))?;
                    }
                    create_file_or_dir_symlink(&src, target, &dst).map_err(|err| io(&dst, err))?;
                }
                report.symlinks += 1;
            }
            EntryKind::File {
                len,
                modified,
                link_to,
            } => {
                index += 1;
                on_event(MoveEvent::File {
                    index,
                    total: total_files,
                    path: &e.rel,
                    len: *len,
                });
                let first = link_to
                    .and_then(|i| plan.entries.get(i))
                    .map(|first| plan.staging.join(&first.rel));
                if let (Some(first), true) = (first, hard_links_work) {
                    if !one_physical_file(&first, &dst) {
                        if std::fs::symlink_metadata(&dst).is_ok() {
                            remove_any(&dst).map_err(|err| io(&dst, err))?;
                        }
                        std::fs::hard_link(&first, &dst).map_err(|err| io(&dst, err))?;
                    }
                    report.hard_links += 1;
                    continue;
                }
                if link_to.is_some() {
                    report.hard_links_copied += 1;
                }
                if staged_matches(&dst, *len, *modified) {
                    report.resumed_files += 1;
                    report.resumed_bytes = report.resumed_bytes.saturating_add(*len);
                    continue;
                }
                let digest = copy_verified(&src, &dst, *modified, &mut buf, |n| {
                    done = done.saturating_add(n);
                    on_event(MoveEvent::Progress {
                        done,
                        total: progress_total,
                    });
                })?;
                report.copied_files += 1;
                report.copied_bytes = report.copied_bytes.saturating_add(*len);
                if blob_name_mismatch(&e.rel, &digest, &dst).map_err(|err| io(&dst, err))? {
                    // BORROW: explicit .clone() for owned PathBuf
                    report.name_mismatches.push(e.rel.clone());
                }
            }
        }
    }
    Ok(())
}

/// Whether the files at `a` and `b` are one physical file (two hard links),
/// neither being a link; `false` when either cannot be read or the platform
/// has no file identity.
fn one_physical_file(a: &Path, b: &Path) -> bool {
    let id = |p: &Path| {
        std::fs::symlink_metadata(p)
            .ok()
            .filter(std::fs::Metadata::is_file)
            .and_then(|meta| physical_id(p, &meta))
    };
    id(a).is_some_and(|a| Some(a) == id(b))
}

/// Whether `rel` is a blob (`blobs/<name>`) whose 64-hex-digit name is not
/// that of the content of `file`, its copy, whose `SHA256` is `digest`: see
/// [`names_content`](crate::checksum::names_content).
///
/// # Errors
///
/// Returns [`std::io::Error`] if `file` has to be read again and cannot be.
fn blob_name_mismatch(rel: &Path, digest: &str, file: &Path) -> Result<bool, std::io::Error> {
    match blob_name(rel) {
        Some(name) if super::is_sha256_hex(name) => {
            crate::checksum::names_content(name, digest, file).map(|named| !named)
        }
        Some(_) | None => Ok(false),
    }
}

/// The name of the blob at `rel` (relative to the repo directory) when it is
/// one, `blobs/<name>`; `None` for any other path.
fn blob_name(rel: &Path) -> Option<&str> {
    let mut components = rel.components();
    let (Some(Component::Normal(dir)), Some(Component::Normal(name)), None) =
        (components.next(), components.next(), components.next())
    else {
        return None;
    };
    if dir == "blobs" { name.to_str() } else { None }
}

/// Hashes the file at `path` with `SHA256`, in blocks of `buf`'s length,
/// telling `on_bytes` every block read. Returns the digest, in lowercase hex.
fn hash_file<P>(path: &Path, buf: &mut [u8], mut on_bytes: P) -> Result<String, FetchError>
where
    P: FnMut(u64),
{
    let io = |e: std::io::Error| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: path.to_path_buf(),
        source: e,
    };
    let mut file = std::fs::File::open(path).map_err(io)?;
    let mut hasher = Sha256::new();
    // EXPLICIT: streams blocks until the end of the file, feeding the hasher
    loop {
        let n = read_full(&mut file, buf).map_err(io)?;
        let Some(block) = buf.get(..n) else { break };
        if block.is_empty() {
            break;
        }
        hasher.update(block);
        // CAST: usize → u64, a buffer length always fits
        #[allow(clippy::as_conversions)]
        on_bytes(n as u64);
    }
    Ok(crate::checksum::lower_hex(&hasher.finalize()))
}

/// Copies `src` to `dst` through a temporary name beside it, hashing the bytes
/// as they are copied; flushes the copy, reads it back and hashes it, and
/// gives it its final name, the source's modification time and permissions
/// only when the two digests agree. Returns the digest, in lowercase hex.
/// `on_bytes` is told every block copied and every block read back.
fn copy_verified<P>(
    src: &Path,
    dst: &Path,
    modified: Option<SystemTime>,
    buf: &mut [u8],
    mut on_bytes: P,
) -> Result<String, FetchError>
where
    P: FnMut(u64),
{
    let io = |path: &Path, e: std::io::Error| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: path.to_path_buf(),
        source: e,
    };
    let Some(name) = dst.file_name() else {
        return Err(FetchError::InvalidArgument(format!(
            "{} has no file name",
            dst.display()
        )));
    };
    // BORROW: explicit .to_os_string() for &OsStr → owned OsString to append to
    let mut temp_name = name.to_os_string();
    temp_name.push(COPY_TEMP_SUFFIX);
    let temp = dst.with_file_name(temp_name);

    let mut input = std::fs::File::open(src).map_err(|e| io(src, e))?;
    let mut output = std::fs::File::create(&temp).map_err(|e| io(&temp, e))?;
    let mut hasher = Sha256::new();
    // EXPLICIT: streams blocks until the end of the file, feeding the hasher and the copy
    loop {
        let n = read_full(&mut input, buf).map_err(|e| io(src, e))?;
        let Some(block) = buf.get(..n) else { break };
        if block.is_empty() {
            break;
        }
        hasher.update(block);
        output.write_all(block).map_err(|e| io(&temp, e))?;
        // CAST: usize → u64, a buffer length always fits
        #[allow(clippy::as_conversions)]
        on_bytes(n as u64);
    }
    output.sync_all().map_err(|e| io(&temp, e))?;
    drop(output);
    let source_digest = crate::checksum::lower_hex(&hasher.finalize());

    let copy_digest = hash_file(&temp, buf, &mut on_bytes)?;
    if copy_digest != source_digest {
        let _ = std::fs::remove_file(&temp);
        return Err(FetchError::Checksum {
            // BORROW: explicit .to_string() for Path → String
            filename: dst.display().to_string(),
            expected: source_digest,
            actual: copy_digest,
        });
    }

    if let Some(modified) = modified {
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&temp)
            .map_err(|e| io(&temp, e))?;
        file.set_modified(modified).map_err(|e| io(&temp, e))?;
    }
    std::fs::rename(&temp, dst).map_err(|e| io(dst, e))?;
    let permissions = std::fs::metadata(src)
        .map_err(|e| io(src, e))?
        .permissions();
    std::fs::set_permissions(dst, permissions).map_err(|e| io(dst, e))?;
    Ok(source_digest)
}

/// Swaps the cache entry: sets it aside, then puts the link (or, for a move
/// back, the staged directory) in its place, and gives the staging directory
/// its final name. A failure puts the entry back.
fn swap(plan: &MovePlan) -> Result<(), FetchError> {
    let io = |path: &Path, e: std::io::Error| FetchError::Io {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: path.to_path_buf(),
        source: e,
    };
    if let Some(parent) = plan.aside.parent() {
        std::fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    }
    std::fs::rename(&plan.entry, &plan.aside).map_err(|e| in_use_error(plan, e))?;

    let swapped = if matches!(plan.kind, MoveKind::Back { .. }) {
        std::fs::rename(&plan.staging, &plan.entry).map_err(|e| io(&plan.entry, e))
    } else {
        create_dir_link(&plan.link_path(&plan.destination), &plan.entry)
            .map_err(|e| io(&plan.entry, e))
            .and_then(|()| {
                std::fs::rename(&plan.staging, &plan.destination).map_err(|e| {
                    let _ = remove_dir_link(&plan.entry);
                    io(&plan.destination, e)
                })
            })
    };
    if let Err(e) = swapped {
        let _ = std::fs::rename(&plan.aside, &plan.entry);
        remove_move_dir_if_empty(plan);
        return Err(e);
    }
    Ok(())
}

/// Removes the cache's move directory once an undone swap has emptied it, so
/// a failed move leaves nothing in the cache. One holding anything stays.
fn remove_move_dir_if_empty(plan: &MovePlan) {
    if let Some(move_dir) = plan.aside.parent() {
        let _ = std::fs::remove_dir(move_dir);
    }
}

/// The error for a cache entry that cannot be set aside, saying what to do.
///
/// On Windows a file open inside the directory (a model a program has
/// loaded) makes the rename fail with a sharing violation, a lock violation,
/// or a mapped-file error, reported with [`std::io::ErrorKind::ResourceBusy`];
/// or with "access denied", which can also mean the directory is read-only or
/// not the user's, so its kind is kept. Elsewhere only a busy error is
/// recognised.
fn in_use_error(plan: &MovePlan, e: std::io::Error) -> FetchError {
    let Some((kind, what)) = in_use_cause(&e) else {
        return FetchError::Io {
            // BORROW: explicit .clone() for owned PathBuf
            path: plan.entry.clone(),
            source: e,
        };
    };
    FetchError::Io {
        // BORROW: explicit .clone() for owned PathBuf
        path: plan.entry.clone(),
        source: std::io::Error::new(
            kind,
            format!(
                "{what} (close any program using it and run again; the copy at {} is kept and resumes): {e}",
                plan.staging.display()
            ),
        ),
    }
}

/// The kind and the reading of an error that means a file inside the cache
/// entry is in use, or `None` for any other error.
fn in_use_cause(e: &std::io::Error) -> Option<(std::io::ErrorKind, &'static str)> {
    #[cfg(windows)]
    {
        use super::dedupe::win_error::{
            ACCESS_DENIED, LOCK_VIOLATION, SHARING_VIOLATION, USER_MAPPED_FILE,
        };
        match e.raw_os_error() {
            Some(SHARING_VIOLATION | LOCK_VIOLATION | USER_MAPPED_FILE) => {
                return Some((
                    std::io::ErrorKind::ResourceBusy,
                    "a file inside it is in use by another program",
                ));
            }
            Some(ACCESS_DENIED) => {
                return Some((
                    e.kind(),
                    "access denied, most often because a program has a file inside it open \
                     (or it is read-only, or not yours)",
                ));
            }
            _ => {}
        }
    }
    matches!(
        e.kind(),
        std::io::ErrorKind::ResourceBusy | std::io::ErrorKind::ExecutableFileBusy
    )
    .then_some((
        std::io::ErrorKind::ResourceBusy,
        "a file inside it is in use by another program",
    ))
}

/// Checks the swapped entry: the link resolves to the destination, and the
/// tree read through the entry is `staged`, the one copied, down to each
/// file's modification time. A mismatch undoes the swap, keeping the staged
/// copy.
fn check_swapped(plan: &MovePlan, staged: &[Entry]) -> Result<(), FetchError> {
    let links_right = matches!(plan.kind, MoveKind::Back { .. })
        || super::relocated_target(&plan.entry).is_some_and(|t| same_dir(&t, &plan.destination));
    let reads_right = walk(&plan.entry).is_ok_and(|tree| same_tree(staged, &tree, true));
    if links_right && reads_right {
        return Ok(());
    }
    if matches!(plan.kind, MoveKind::Back { .. }) {
        let _ = std::fs::rename(&plan.entry, &plan.staging);
    } else {
        let _ = remove_dir_link(&plan.entry);
        let _ = std::fs::rename(&plan.destination, &plan.staging);
    }
    let _ = std::fs::rename(&plan.aside, &plan.entry);
    remove_move_dir_if_empty(plan);
    Err(FetchError::InvalidArgument(format!(
        "{} did not read back as copied through {} (the move was undone; the copy is kept at {})",
        plan.repo_type.address(&plan.repo_id),
        plan.entry.display(),
        plan.staging.display()
    )))
}

/// Drops or keeps the original the swap set aside, and says what became of
/// it. Never fails: what cannot be done is reported as
/// [`MoveOriginal::Left`].
fn settle_aside<F>(plan: &MovePlan, keep_original: bool, on_event: &mut F) -> MoveOriginal
where
    F: FnMut(MoveEvent<'_>),
{
    let address = plan.repo_type.address(&plan.repo_id);
    let left = |path: &Path, reason: String| MoveOriginal::Left {
        // BORROW: explicit .to_path_buf() for owned PathBuf
        path: path.to_path_buf(),
        reason,
    };
    let Ok(meta) = std::fs::symlink_metadata(&plan.aside) else {
        // BORROW: explicit .to_owned() for &str → owned String
        return left(&plan.aside, "it cannot be read".to_owned());
    };

    if !meta.file_type().is_symlink() {
        // The original was a directory in the cache.
        if keep_original {
            let kept = kept_path(&plan.cache_dir, &plan.folder);
            if std::fs::symlink_metadata(&kept).is_ok() {
                return left(
                    &plan.aside,
                    format!("a kept original is already at {}", kept.display()),
                );
            }
            return match std::fs::rename(&plan.aside, &kept) {
                Ok(()) => MoveOriginal::Kept { path: kept },
                Err(e) => left(
                    &plan.aside,
                    format!("failed to rename it to {}: {e}", kept.display()),
                ),
            };
        }
        on_event(MoveEvent::Dropping { path: &plan.aside });
        // Renamed first, so an aside is never a half-deleted directory.
        let dropping = move_dir_child(&plan.cache_dir, &plan.folder, DROP_SUFFIX);
        if let Err(e) = remove_any(&dropping) {
            return left(&dropping, format!("failed to delete it: {e}"));
        }
        if let Err(e) = std::fs::rename(&plan.aside, &dropping) {
            return left(
                &plan.aside,
                format!("failed to rename it to {}: {e}", dropping.display()),
            );
        }
        return match std::fs::remove_dir_all(&dropping) {
            Ok(()) => MoveOriginal::Dropped {
                // BORROW: explicit .clone() for owned PathBuf
                path: plan.aside.clone(),
            },
            Err(e) => left(&dropping, format!("failed to delete it: {e}")),
        };
    }

    // The original was the directory a link pointed to.
    let target = match guarded_target(&plan.aside, &plan.folder, &address) {
        Ok(target) => target,
        Err(e) => return left(&plan.aside, format!("failed to check its target: {e}")),
    };
    // Never the directory the entry now resolves to.
    if std::fs::canonicalize(&plan.entry)
        .map(strip_verbatim_prefix)
        .is_ok_and(|now| now == target)
    {
        let _ = remove_dir_link(&plan.aside);
        return MoveOriginal::Kept { path: target };
    }
    if keep_original {
        return match remove_dir_link(&plan.aside) {
            Ok(()) => MoveOriginal::Kept { path: target },
            Err(e) => left(&plan.aside, format!("failed to remove the link: {e}")),
        };
    }
    on_event(MoveEvent::Dropping { path: &target });
    if let Err(e) = std::fs::remove_dir_all(&target) {
        return left(&target, format!("failed to delete it: {e}"));
    }
    match remove_dir_link(&plan.aside) {
        Ok(()) => MoveOriginal::Dropped { path: target },
        Err(e) => left(&plan.aside, format!("failed to remove the link: {e}")),
    }
}

/// Creates a link at `link` to the directory `target`: a junction on Windows
/// (no privilege needed, local volumes only), a symlink on Unix.
///
/// `junction::create` makes the directory before it writes the reparse point
/// and leaves it empty when that fails, so it is removed here, unless the
/// failure was that `link` existed already.
fn create_dir_link(target: &Path, link: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        junction::create(target, link).inspect_err(|e| {
            if e.kind() != std::io::ErrorKind::AlreadyExists {
                let _ = std::fs::remove_dir(link);
            }
        })
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (target, link);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "directory links are not supported on this platform",
        ))
    }
}

/// Removes the directory link at `link` without touching what it points at:
/// as a directory on Windows (a junction or a directory symlink), as a file on
/// Unix.
fn remove_dir_link(link: &Path) -> std::io::Result<()> {
    if cfg!(windows) {
        std::fs::remove_dir(link)
    } else {
        std::fs::remove_file(link)
    }
}

/// Recreates at `dst` the link the repo holds at `src`, pointing to `target`.
/// On Windows a link to a directory must be made as one; a target that does
/// not resolve is made as a file link.
fn create_file_or_dir_symlink(src: &Path, target: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        if std::fs::metadata(src).is_ok_and(|m| m.is_dir()) {
            std::os::windows::fs::symlink_dir(target, dst)
        } else {
            std::os::windows::fs::symlink_file(target, dst)
        }
    }
    #[cfg(unix)]
    {
        let _ = src;
        std::os::unix::fs::symlink(target, dst)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (src, target, dst);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "symbolic links are not supported on this platform",
        ))
    }
}

/// Removes whatever is at `path`: a directory with its contents, a link (never
/// followed), or a file.
fn remove_any(path: &Path) -> std::io::Result<()> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if meta.file_type().is_symlink() {
        // A file link is removed as a file everywhere; a directory link on
        // Windows only as a directory.
        return std::fs::remove_file(path).or_else(|_| std::fs::remove_dir(path));
    }
    if meta.is_dir() {
        std::fs::remove_dir_all(path)
    } else {
        std::fs::remove_file(path)
    }
}

/// An identity for the volume holding `path`: the device number on Unix; on
/// Windows the volume serial number together with the drive (or share) the
/// canonical path names. `None` where it cannot be read.
///
/// The serial number alone does not tell two volumes apart: a volume cloned
/// from another keeps its serial number, and the maintainer's `C:` and `D:`
/// share one (2026-11-07). The drive tells those apart, and the serial number
/// a volume mounted in a folder of the same drive.
fn volume_id(path: &Path) -> Option<(u64, String)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(path)
            .ok()
            .map(|meta| (meta.dev(), String::new()))
    }
    #[cfg(windows)]
    {
        let handle = winapi_util::Handle::from_path_any(path).ok()?;
        let serial = winapi_util::file::information(&handle)
            .ok()?
            .volume_serial_number();
        let drive = super::volume_label(&std::fs::canonicalize(path).ok()?)?;
        Some((serial, drive))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        None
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

    use super::*;

    /// Name of the fixture repo's cache folder.
    pub(super) const FOLDER: &str = "models--org--model";

    /// A temp root holding `cache/` with one repo, `models--org--model`, and
    /// the path of a destination directory that does not exist yet.
    pub(super) struct Fixture {
        _tmp: tempfile::TempDir,
        pub(super) cache: PathBuf,
        pub(super) dest: PathBuf,
        pub(super) repo: PathBuf,
        pub(super) blob: PathBuf,
        pub(super) content: Vec<u8>,
    }

    /// Bytes longer than one copy block, so the copy loop runs more than once.
    fn content() -> Vec<u8> {
        // CAST: usize → u8, deliberately wrapping into a byte pattern
        (0..COPY_BLOCK + 4097).map(|i| (i % 251) as u8).collect()
    }

    pub(super) fn sha256_hex(bytes: &[u8]) -> String {
        crate::checksum::lower_hex(&Sha256::digest(bytes))
    }

    /// The fixture: a blob named by its `SHA256`, a snapshot copy of it, a
    /// small git-stored file, and `refs/main`.
    pub(super) fn fixture() -> Fixture {
        let tmp = tempfile::tempdir().unwrap();
        let cache = tmp.path().join("cache");
        let dest = tmp.path().join("dest");
        let repo = cache.join(FOLDER);
        let content = content();
        let blobs = crate::cache_layout::blobs_dir(&repo);
        let snap = crate::cache_layout::snapshot_dir(&repo, "c0ffee");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snap).unwrap();
        let blob = blobs.join(sha256_hex(&content));
        std::fs::write(&blob, &content).unwrap();
        std::fs::copy(&blob, snap.join("model.bin")).unwrap();
        std::fs::write(snap.join("config.json"), b"{}").unwrap();
        std::fs::create_dir_all(crate::cache_layout::refs_dir(&repo)).unwrap();
        std::fs::write(crate::cache_layout::ref_path(&repo, "main"), "c0ffee").unwrap();
        Fixture {
            _tmp: tmp,
            cache,
            dest,
            repo,
            blob,
            content,
        }
    }

    pub(super) fn plan(f: &Fixture, dir: &Path) -> Result<MovePlan, FetchError> {
        plan_in(&f.cache, RepoType::Model, "org/model", Some(dir))
    }

    fn plan_back(f: &Fixture) -> Result<MovePlan, FetchError> {
        plan_in(&f.cache, RepoType::Model, "org/model", None)
    }

    /// Every file under `root` (following `root` itself), relative path to
    /// bytes, links read as their target.
    pub(super) fn contents(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        walk(root)
            .unwrap()
            .into_iter()
            .filter_map(|e| match e.kind {
                EntryKind::File { .. } => {
                    let bytes = std::fs::read(root.join(&e.rel)).unwrap();
                    Some((e.rel, bytes))
                }
                EntryKind::Link { target } => {
                    // BORROW: explicit .to_string_lossy().into_owned() for Path → owned bytes
                    Some((e.rel, target.to_string_lossy().into_owned().into_bytes()))
                }
                EntryKind::Dir => None,
            })
            .collect()
    }

    fn modified(path: &Path) -> SystemTime {
        std::fs::metadata(path).unwrap().modified().unwrap()
    }

    /// Sets the modification time of `path` to an hour ago.
    fn age(path: &Path) {
        let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        file.set_modified(SystemTime::now() - std::time::Duration::from_secs(3600))
            .unwrap();
    }

    /// Creates a file symlink, or returns `false` where the platform refuses
    /// one (Windows without Developer Mode); CI runs these for real.
    pub(super) fn try_symlink(target: &Path, link: &Path) -> bool {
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

    /// A relative path built from components, so it carries the native
    /// separator (Windows cannot follow a symlink target written with `/`).
    pub(super) fn rel(parts: &[&str]) -> PathBuf {
        parts.iter().collect()
    }

    #[test]
    fn relocate_copies_links_and_drops_the_original() {
        let f = fixture();
        age(&f.blob);
        let before = contents(&f.repo);
        let blob_time = modified(&f.blob);

        let p = plan(&f, &f.dest).unwrap();
        assert_eq!(p.kind, MoveKind::Relocate);
        assert!(p.creates_parent);
        assert_eq!(p.files, 4);
        assert_eq!(p.bytes, 2 * f.content.len() as u64 + 2 + 6);
        assert_eq!(p.bytes_staged, 0);
        assert!(p.same_volume, "a temp dir is on one volume");
        assert_eq!(p.destination.file_name().unwrap(), FOLDER);

        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.copied_files, 4);
        assert_eq!(report.resumed_files, 0);
        assert!(
            report.name_mismatches.is_empty(),
            "{:?}",
            report.name_mismatches
        );
        assert!(matches!(
            report.original,
            Some(MoveOriginal::Dropped { .. })
        ));

        let target = super::super::relocated_target(&f.repo).expect("the entry is a link");
        assert!(same_dir(&target, &p.destination));
        assert_eq!(contents(&f.repo), before, "the same files through the link");
        assert_eq!(
            contents(&p.destination),
            before,
            "the same files at the destination"
        );
        let moved_blob = p
            .destination
            .join("blobs")
            .join(f.blob.file_name().unwrap());
        assert_eq!(
            modified(&moved_blob),
            blob_time,
            "the modification time is kept"
        );
        assert!(
            !f.cache.join(MOVE_DIR_NAME).exists(),
            "nothing left in the cache"
        );
        assert!(!f.dest.join(MOVE_DIR_NAME).exists(), "no staging left");
    }

    #[test]
    fn keep_original_keeps_it_in_the_move_dir() {
        let f = fixture();
        let before = contents(&f.repo);
        let p = plan(&f, &f.dest).unwrap();
        let report = apply_move(&p, true).unwrap();
        let kept = kept_path(&f.cache, FOLDER);
        assert_eq!(
            report.original,
            // BORROW: explicit .clone() for owned PathBuf
            Some(MoveOriginal::Kept { path: kept.clone() })
        );
        assert_eq!(contents(&kept), before);
        assert!(super::super::relocated_target(&f.repo).is_some());
        assert_eq!(
            super::super::dir_bytes(&f.cache.join(MOVE_DIR_NAME)),
            p.bytes,
            "what `du` reports apart"
        );
    }

    #[test]
    fn keep_original_refuses_when_one_is_already_kept() {
        let f = fixture();
        std::fs::create_dir_all(kept_path(&f.cache, FOLDER)).unwrap();
        let p = plan(&f, &f.dest).unwrap();
        let err = apply_move(&p, true).unwrap_err();
        assert!(err.to_string().contains("already at"), "{err}");
        assert!(!p.staging.exists(), "refused before copying");
        assert!(super::super::relocated_target(&f.repo).is_none());
    }

    #[test]
    fn a_hard_linked_pointer_stays_one_file() {
        let f = fixture();
        let pointer = crate::cache_layout::pointer_path(&f.repo, "c0ffee", "model.bin");
        std::fs::remove_file(&pointer).unwrap();
        std::fs::hard_link(&f.blob, &pointer).unwrap();

        let p = plan(&f, &f.dest).unwrap();
        assert_eq!(p.hard_links, 1);
        assert_eq!(
            p.bytes,
            f.content.len() as u64 + 2 + 6,
            "the linked bytes count once"
        );
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.hard_links, 1);
        assert_eq!(report.copied_files, 3);

        let moved_blob = p
            .destination
            .join("blobs")
            .join(f.blob.file_name().unwrap());
        let moved_pointer =
            crate::cache_layout::pointer_path(&p.destination, "c0ffee", "model.bin");
        assert!(
            one_physical_file(&moved_blob, &moved_pointer),
            "still one physical file"
        );
        assert_eq!(std::fs::read(&moved_pointer).unwrap(), f.content);
    }

    #[test]
    fn a_symlinked_pointer_is_recreated() {
        let f = fixture();
        let pointer = crate::cache_layout::pointer_path(&f.repo, "c0ffee", "model.bin");
        std::fs::remove_file(&pointer).unwrap();
        let name = f.blob.file_name().unwrap().to_str().unwrap();
        let target = rel(&["..", "..", "blobs", name]);
        if !try_symlink(&target, &pointer) {
            eprintln!("skipped: this platform refuses symlinks");
            return;
        }
        let p = plan(&f, &f.dest).unwrap();
        assert_eq!(p.symlinks, 1);
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.symlinks, 1);
        let moved = crate::cache_layout::pointer_path(&p.destination, "c0ffee", "model.bin");
        assert_eq!(std::fs::read_link(&moved).unwrap(), target);
        assert_eq!(
            std::fs::read(&moved).unwrap(),
            f.content,
            "it resolves at the destination"
        );
    }

    #[test]
    fn a_link_into_the_shared_store_is_refused() {
        let f = fixture();
        let store = crate::cache_layout::shared_blobs_dir(&f.cache).join("9a");
        std::fs::create_dir_all(&store).unwrap();
        std::fs::write(store.join("payload"), b"x").unwrap();
        let link = crate::cache_layout::blobs_dir(&f.repo).join("etag");
        if !try_symlink(&rel(&["..", "..", "blobs", "9a", "payload"]), &link) {
            eprintln!("skipped: this platform refuses symlinks");
            return;
        }
        let err = plan(&f, &f.dest).unwrap_err();
        assert!(err.to_string().contains("pointing outside"), "{err}");
    }

    /// Two drives are two volumes even when they share a serial number, as a
    /// cloned disk does (the maintainer's `C:` and `D:` both report
    /// `84AB-E302`, which made the first build call a move from `C:` to `D:`
    /// a same-volume move).
    #[cfg(windows)]
    #[test]
    fn volume_id_tells_drives_apart() {
        let (c, d) = (Path::new("C:\\"), Path::new("D:\\"));
        if !d.exists() {
            eprintln!("skipped: no D: drive");
            return;
        }
        let (Some(c_id), Some(d_id)) = (volume_id(c), volume_id(d)) else {
            panic!("both drives have an identity");
        };
        assert_ne!(c_id, d_id);
        assert_eq!(
            volume_id(Path::new("C:\\Windows")),
            Some(c_id),
            "a directory on a drive has the drive's identity"
        );
    }

    /// A UNC path, typed or as `canonicalize` returns it for a mapped
    /// drive, is a network share; a drive path is not.
    #[cfg(windows)]
    #[test]
    fn is_network_path_tells_shares_from_drives() {
        assert!(is_network_path(Path::new(r"\\server\share\hf-cache")));
        assert!(is_network_path(Path::new(r"\\?\UNC\server\share\hf-cache")));
        assert!(!is_network_path(Path::new(r"D:\hf-cache")));
        assert!(!is_network_path(Path::new(r"\\?\D:\hf-cache")));
    }

    #[test]
    fn link_escapes_reads_the_target_against_the_link_s_place() {
        let snap = rel(&["snapshots", "c0ffee", "model.bin"]);
        assert!(!link_escapes(&snap, &rel(&["..", "..", "blobs", "abc"])));
        assert!(link_escapes(
            &snap,
            &rel(&["..", "..", "..", "blobs", "abc"])
        ));
        let blob = rel(&["blobs", "etag"]);
        assert!(
            link_escapes(&blob, &rel(&["..", "..", "blobs", "9a", "x"])),
            "the shared store"
        );
        assert!(!link_escapes(&blob, Path::new("other")));
        assert!(
            link_escapes(&blob, &std::env::temp_dir()),
            "an absolute target"
        );
    }

    #[test]
    fn refusals_leave_everything_as_it_was() {
        let f = fixture();
        // Not cached.
        let err = plan_in(&f.cache, RepoType::Model, "org/other", Some(&f.dest)).unwrap_err();
        assert!(err.to_string().contains("not cached"), "{err}");
        // Not behind a link, so nothing to bring back.
        let err = plan_back(&f).unwrap_err();
        assert!(err.to_string().contains("not behind a link"), "{err}");
        // A destination inside the cache.
        let err = plan(&f, &f.cache.join("elsewhere")).unwrap_err();
        assert!(err.to_string().contains("inside the cache"), "{err}");
        // A destination that exists already.
        std::fs::create_dir_all(f.dest.join(FOLDER)).unwrap();
        let err = plan(&f, &f.dest).unwrap_err();
        assert!(err.to_string().contains("already exists"), "{err}");
        std::fs::remove_dir(f.dest.join(FOLDER)).unwrap();
        // A partial download.
        let partial = crate::cache_layout::blobs_dir(&f.repo).join("abc.incomplete");
        std::fs::write(&partial, b"x").unwrap();
        let err = plan(&f, &f.dest).unwrap_err();
        assert!(err.to_string().contains("in progress"), "{err}");
        std::fs::remove_file(&partial).unwrap();
        // An unsafe ID.
        assert!(plan_in(&f.cache, RepoType::Model, "../x", Some(&f.dest)).is_err());

        assert!(super::super::relocated_target(&f.repo).is_none());
        assert!(f.repo.is_dir());
    }

    #[test]
    fn a_destination_that_appears_after_the_plan_is_refused_before_copying() {
        let f = fixture();
        let p = plan(&f, &f.dest).unwrap();
        std::fs::create_dir_all(f.dest.join(FOLDER)).unwrap();
        let err = apply_move(&p, false).unwrap_err();
        assert!(err.to_string().contains("already exists"), "{err}");
        assert!(f.repo.is_dir() && super::super::relocated_target(&f.repo).is_none());
        assert!(!p.staging.exists());
    }

    #[test]
    fn a_resumed_move_copies_only_what_is_missing() {
        let f = fixture();
        let p = plan(&f, &f.dest).unwrap();
        // An interrupted run: the blob staged and verified (its time set), a
        // `refs/main` of the same length but other content and an older time,
        // a file the repo no longer holds, and a temp file.
        let staged_blob = p.staging.join("blobs").join(f.blob.file_name().unwrap());
        std::fs::create_dir_all(staged_blob.parent().unwrap()).unwrap();
        std::fs::copy(&f.blob, &staged_blob).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&staged_blob)
            .unwrap()
            .set_modified(modified(&f.blob))
            .unwrap();
        let staged_ref = p.staging.join("refs").join("main");
        std::fs::create_dir_all(staged_ref.parent().unwrap()).unwrap();
        std::fs::write(&staged_ref, "deadbe").unwrap();
        age(&staged_ref);
        std::fs::write(p.staging.join("gone.bin"), b"old").unwrap();
        std::fs::write(p.staging.join(format!("x{COPY_TEMP_SUFFIX}")), b"half").unwrap();

        let p = plan(&f, &f.dest).unwrap();
        assert_eq!(p.bytes_staged, f.content.len() as u64, "the blob only");
        let before = contents(&f.repo);
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.resumed_files, 1);
        assert_eq!(report.resumed_bytes, f.content.len() as u64);
        assert_eq!(
            report.copied_files, 3,
            "the copy, the config and the stale ref"
        );
        assert_eq!(
            contents(&p.destination),
            before,
            "the stale ref is replaced, the extras gone"
        );
    }

    #[test]
    fn a_blob_not_matching_its_name_moves_and_is_reported() {
        let f = fixture();
        let wrong = crate::cache_layout::blobs_dir(&f.repo).join(sha256_hex(b"other bytes"));
        std::fs::write(&wrong, b"these bytes").unwrap();
        let p = plan(&f, &f.dest).unwrap();
        let report = apply_move(&p, false).unwrap();
        assert_eq!(
            report.name_mismatches,
            vec![rel(&[
                "blobs",
                wrong.file_name().unwrap().to_str().unwrap()
            ])]
        );
        assert_eq!(
            std::fs::read(p.destination.join("blobs").join(wrong.file_name().unwrap())).unwrap(),
            b"these bytes"
        );
    }

    /// A repo whose git hash is `SHA256`: a git-stored file's blob is named by
    /// its object ID. Until v0.14.5 the move reported it as corrupt.
    #[test]
    fn a_blob_named_by_its_sha256_object_id_moves_without_a_report() {
        let f = fixture();
        let blobs = crate::cache_layout::blobs_dir(&f.repo);
        let config = blobs.join("config");
        std::fs::write(&config, b"{}").unwrap();
        let id = crate::checksum::git_sha256_hex_of_file(&config)
            .unwrap()
            .unwrap();
        std::fs::rename(&config, blobs.join(id)).unwrap();
        let report = apply_move(&plan(&f, &f.dest).unwrap(), false).unwrap();
        assert!(
            report.name_mismatches.is_empty(),
            "{:?}",
            report.name_mismatches
        );
    }

    #[test]
    fn a_relocated_repo_moves_again_and_its_old_place_is_dropped() {
        let f = fixture();
        let before = contents(&f.repo);
        let first = plan(&f, &f.dest).unwrap();
        let _ = apply_move(&first, false).unwrap();

        let second_dir = f.dest.parent().unwrap().join("dest2");
        let p = plan(&f, &second_dir).unwrap();
        assert!(
            matches!(&p.kind, MoveKind::MoveAgain { from } if same_dir(from, &first.destination)),
            "{:?}",
            p.kind
        );
        let report = apply_move(&p, false).unwrap();
        assert!(matches!(
            report.original,
            Some(MoveOriginal::Dropped { .. })
        ));
        let target = super::super::relocated_target(&f.repo).unwrap();
        assert!(same_dir(&target, &p.destination));
        assert!(!first.destination.exists(), "the old place is deleted");
        assert_eq!(contents(&f.repo), before);
    }

    #[test]
    fn moving_to_where_it_already_is_is_refused() {
        let f = fixture();
        let p = plan(&f, &f.dest).unwrap();
        let _ = apply_move(&p, false).unwrap();
        let err = plan(&f, &f.dest).unwrap_err();
        assert!(err.to_string().contains("already at"), "{err}");
    }

    #[test]
    fn back_restores_a_directory_with_the_same_files_and_times() {
        let f = fixture();
        age(&f.blob);
        let blob_time = modified(&f.blob);
        let before = contents(&f.repo);
        let away = plan(&f, &f.dest).unwrap();
        let _ = apply_move(&away, false).unwrap();

        let p = plan_back(&f).unwrap();
        assert!(matches!(p.kind, MoveKind::Back { .. }));
        let report = apply_move(&p, false).unwrap();
        assert!(matches!(
            report.original,
            Some(MoveOriginal::Dropped { .. })
        ));
        assert!(
            super::super::relocated_target(&f.repo).is_none(),
            "a directory again"
        );
        assert!(f.repo.is_dir());
        assert_eq!(contents(&f.repo), before);
        assert_eq!(
            modified(&f.blob),
            blob_time,
            "the modification time is kept"
        );
        assert!(!away.destination.exists(), "the moved copy is deleted");
        assert!(!f.cache.join(MOVE_DIR_NAME).exists());
    }

    #[test]
    fn back_with_keep_original_leaves_the_other_copy() {
        let f = fixture();
        let away = plan(&f, &f.dest).unwrap();
        let _ = apply_move(&away, false).unwrap();
        let p = plan_back(&f).unwrap();
        let report = apply_move(&p, true).unwrap();
        let Some(MoveOriginal::Kept { path }) = report.original else {
            panic!("{:?}", report.original);
        };
        assert!(same_dir(&path, &away.destination));
        assert!(f.repo.is_dir() && super::super::relocated_target(&f.repo).is_none());
        assert!(
            !f.cache.join(MOVE_DIR_NAME).exists(),
            "the aside link is removed"
        );
    }

    #[test]
    fn a_link_to_a_directory_named_otherwise_is_refused() {
        let f = fixture();
        let elsewhere = f.dest.parent().unwrap().join("not-the-folder");
        std::fs::rename(&f.repo, &elsewhere).unwrap();
        create_dir_link(&elsewhere, &f.repo).unwrap();
        for result in [plan(&f, &f.dest), plan_back(&f)] {
            let err = result.unwrap_err();
            assert!(err.to_string().contains("not a directory named"), "{err}");
        }
        assert!(elsewhere.join("blobs").is_dir(), "nothing was touched");
    }

    /// The state a swap cut short between its link and its last rename
    /// leaves: the entry set aside, a link to a destination that does not
    /// exist yet, and the staged copy beside it. Returns the aside.
    fn cut_short_swap(f: &Fixture, dest: &Path) -> PathBuf {
        let staging = move_dir_child(dest, FOLDER, STAGING_SUFFIX);
        std::fs::create_dir_all(&staging).unwrap();
        let aside = move_dir_child(&f.cache, FOLDER, ASIDE_SUFFIX);
        std::fs::create_dir_all(aside.parent().unwrap()).unwrap();
        std::fs::rename(&f.repo, &aside).unwrap();
        create_dir_link(&dest.join(FOLDER), &f.repo).unwrap();
        aside
    }

    #[test]
    fn an_entry_set_aside_and_not_replaced_is_put_back_and_moved() {
        let f = fixture();
        let before = contents(&f.repo);
        let aside = cut_short_swap(&f, &f.dest);
        assert_eq!(
            stranded_in(&f.cache).unwrap(),
            vec![StrandedMove {
                repo_type: RepoType::Model,
                // BORROW: explicit .to_owned() for &str → owned String
                repo_id: "org/model".to_owned(),
                // BORROW: explicit .clone() for owned PathBuf
                aside: aside.clone(),
                new_link: false,
            }],
            "what `du` warns about"
        );

        let p = plan(&f, &f.dest).unwrap();
        assert_eq!(p.recovery, Some(MoveRecovery::RestoreAside));
        assert_eq!(p.kind, MoveKind::Relocate);
        assert_eq!(p.stale_staging, None, "the staging is this move's own");
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.recovered, Some(MoveRecovery::RestoreAside));
        assert!(super::super::relocated_target(&f.repo).is_some());
        assert_eq!(contents(&f.repo), before);
        assert!(!aside.exists());
        assert!(
            stranded_in(&f.cache).unwrap().is_empty(),
            "nothing stranded once the move is done"
        );
    }

    #[test]
    fn back_after_a_cut_short_swap_only_puts_the_entry_back() {
        let f = fixture();
        let before = contents(&f.repo);
        let aside = cut_short_swap(&f, &f.dest);
        let staging = move_dir_child(&f.dest, FOLDER, STAGING_SUFFIX);

        let p = plan_back(&f).unwrap();
        assert_eq!(p.kind, MoveKind::Finish);
        assert_eq!(p.recovery, Some(MoveRecovery::RestoreAside));
        assert!(
            p.stale_staging
                .as_deref()
                .is_some_and(|s| same_dir(s, &staging)),
            "{:?}",
            p.stale_staging
        );
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.recovered, Some(MoveRecovery::RestoreAside));
        assert!(
            super::super::relocated_target(&f.repo).is_none(),
            "a directory again"
        );
        assert_eq!(contents(&f.repo), before);
        assert!(!aside.exists());
        assert!(!f.cache.join(MOVE_DIR_NAME).exists());
        assert!(staging.is_dir(), "the staged copy is left for the user");
    }

    #[test]
    fn a_move_elsewhere_after_a_cut_short_swap_names_the_stale_staging() {
        let f = fixture();
        let before = contents(&f.repo);
        let _ = cut_short_swap(&f, &f.dest);
        let other = f.dest.parent().unwrap().join("dest2");
        let p = plan(&f, &other).unwrap();
        let staging = move_dir_child(&f.dest, FOLDER, STAGING_SUFFIX);
        assert!(
            p.stale_staging
                .as_deref()
                .is_some_and(|s| same_dir(s, &staging)),
            "{:?}",
            p.stale_staging
        );
        let _ = apply_move(&p, false).unwrap();
        assert!(same_dir(
            &super::super::relocated_target(&f.repo).unwrap(),
            &other.join(FOLDER)
        ));
        assert_eq!(contents(&f.repo), before);
    }

    #[test]
    fn a_link_to_a_volume_that_is_not_there_is_never_restored_over() {
        let f = fixture();
        let aside = move_dir_child(&f.cache, FOLDER, ASIDE_SUFFIX);
        std::fs::create_dir_all(aside.parent().unwrap()).unwrap();
        std::fs::rename(&f.repo, &aside).unwrap();
        // A drive unplugged: not even the destination's parent is there.
        let unplugged = f.dest.join("unplugged").join(FOLDER);
        create_dir_link(&unplugged, &f.repo).unwrap();

        for result in [plan(&f, &f.dest), plan_back(&f)] {
            let err = result.unwrap_err();
            assert!(err.to_string().contains("cannot be reached"), "{err}");
        }
        assert!(aside.is_dir(), "the aside is untouched");
        assert!(
            std::fs::symlink_metadata(&f.repo)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(stranded_in(&f.cache).unwrap().len(), 1);
    }

    /// A link that names a volume (`\\?\Volume{…}\…`) is read as written,
    /// absolute, not joined onto the link's directory: before v0.14.0 the
    /// verbatim prefix was stripped and the rest read as a relative path.
    #[cfg(windows)]
    #[test]
    fn a_link_naming_a_volume_is_read_as_written() {
        let f = fixture();
        let target = PathBuf::from(
            r"\\?\Volume{00000000-1111-2222-3333-444444444444}\hf-cache\models--org--model",
        );
        let link = f.cache.join("models--org--other");
        create_dir_link(&target, &link).unwrap();

        assert_eq!(link_destination(&link), Some(target));
    }

    /// A move writes a junction that names the destination's volume, not
    /// its drive letter, and the link reads as the destination (new in
    /// v0.14.0).
    #[cfg(windows)]
    #[test]
    fn a_move_writes_a_link_that_names_the_volume() {
        let f = fixture();
        let before = contents(&f.repo);
        let p = plan(&f, &f.dest).unwrap();
        if let Some(reason) = &p.link_fallback {
            eprintln!("skipped: no volume name here ({reason})");
            return;
        }
        // BORROW: explicit .clone() for owned PathBuf, the plan is applied below
        let target = p.link_target.clone().expect("a move away links");
        assert!(
            // BORROW: explicit .to_string_lossy() for Path → str conversion
            target.to_string_lossy().starts_with(r"\\?\Volume{"),
            "{}",
            target.display()
        );
        let report = apply_move(&p, false).unwrap();
        assert_eq!(report.link_target.as_ref(), Some(&target));
        assert_eq!(report.link_fallback, None);
        assert_eq!(
            std::fs::read_link(&f.repo).unwrap(),
            target,
            "the junction holds the volume path"
        );
        assert!(
            same_dir(
                &super::super::relocated_target(&f.repo).unwrap(),
                &p.destination
            ),
            "and is read by its drive letter"
        );
        assert_eq!(contents(&f.repo), before);
    }

    #[test]
    fn an_empty_directory_left_by_a_cut_short_link_is_replaced() {
        let f = fixture();
        let before = contents(&f.repo);
        let aside = move_dir_child(&f.cache, FOLDER, ASIDE_SUFFIX);
        std::fs::create_dir_all(aside.parent().unwrap()).unwrap();
        std::fs::rename(&f.repo, &aside).unwrap();
        // `junction::create` made the directory and stopped there.
        std::fs::create_dir(&f.repo).unwrap();

        let p = plan(&f, &f.dest).unwrap();
        assert_eq!(p.recovery, Some(MoveRecovery::RestoreAside));
        let _ = apply_move(&p, false).unwrap();
        assert!(super::super::relocated_target(&f.repo).is_some());
        assert_eq!(contents(&f.repo), before);
    }

    #[test]
    fn a_full_directory_in_the_entry_place_is_refused() {
        let f = fixture();
        let aside = move_dir_child(&f.cache, FOLDER, ASIDE_SUFFIX);
        std::fs::create_dir_all(aside.parent().unwrap()).unwrap();
        std::fs::rename(&f.repo, &aside).unwrap();
        std::fs::create_dir(&f.repo).unwrap();
        std::fs::write(f.repo.join("note.txt"), b"mine").unwrap();
        let err = plan(&f, &f.dest).unwrap_err();
        assert!(err.to_string().contains("in the way"), "{err}");
        assert!(aside.is_dir() && f.repo.join("note.txt").is_file());
    }

    #[test]
    fn an_interrupted_drop_is_finished() {
        let f = fixture();
        let p = plan(&f, &f.dest).unwrap();
        let _ = apply_move(&p, true).unwrap();
        // The crash came during the drop: the original is still set aside.
        let aside = move_dir_child(&f.cache, FOLDER, ASIDE_SUFFIX);
        std::fs::rename(kept_path(&f.cache, FOLDER), &aside).unwrap();

        assert!(
            stranded_in(&f.cache).unwrap().is_empty(),
            "an original after a finished swap is not stranded"
        );
        let again = plan(&f, &f.dest).unwrap();
        assert_eq!(again.recovery, Some(MoveRecovery::FinishDrop));
        assert_eq!(again.kind, MoveKind::Finish);
        let report = apply_move(&again, false).unwrap();
        assert!(matches!(
            report.original,
            Some(MoveOriginal::Dropped { .. })
        ));
        assert!(!aside.exists());
        assert!(!f.cache.join(MOVE_DIR_NAME).exists());
        assert!(
            super::super::relocated_target(&f.repo).is_some(),
            "the move stands"
        );
    }

    #[test]
    fn an_interrupted_drop_is_not_finished_when_the_entry_lacks_a_file() {
        let f = fixture();
        let p = plan(&f, &f.dest).unwrap();
        let _ = apply_move(&p, true).unwrap();
        let aside = move_dir_child(&f.cache, FOLDER, ASIDE_SUFFIX);
        std::fs::rename(kept_path(&f.cache, FOLDER), &aside).unwrap();
        let config = rel(&["snapshots", "c0ffee", "config.json"]);
        std::fs::remove_file(p.destination.join(&config)).unwrap();

        let again = plan(&f, &f.dest).unwrap();
        assert_eq!(again.recovery, Some(MoveRecovery::FinishDrop));
        let report = apply_move(&again, false).unwrap();
        let Some(MoveOriginal::Left { path, reason }) = report.original else {
            panic!("{:?}", report.original);
        };
        assert_eq!(path, aside);
        assert!(reason.contains("does not hold"), "{reason}");
        assert!(aside.join(&config).is_file(), "the original is whole");
    }

    #[test]
    fn an_original_left_in_the_way_stops_the_next_move_before_copying() {
        let f = fixture();
        let p = plan(&f, &f.dest).unwrap();
        let _ = apply_move(&p, true).unwrap();
        let aside = move_dir_child(&f.cache, FOLDER, ASIDE_SUFFIX);
        std::fs::rename(kept_path(&f.cache, FOLDER), &aside).unwrap();
        // A second kept original makes keeping this one impossible.
        std::fs::create_dir_all(kept_path(&f.cache, FOLDER)).unwrap();

        let other = f.dest.parent().unwrap().join("dest2");
        let again = plan(&f, &other).unwrap();
        assert!(matches!(again.kind, MoveKind::MoveAgain { .. }));
        let err = apply_move(&again, true).unwrap_err();
        assert!(err.to_string().contains("in the way"), "{err}");
        assert!(aside.is_dir());
        assert!(!again.staging.exists(), "nothing was copied");
        assert!(same_dir(
            &super::super::relocated_target(&f.repo).unwrap(),
            &p.destination
        ));
    }

    #[test]
    fn an_original_being_deleted_is_cleared_by_the_next_move() {
        let f = fixture();
        let dropping = move_dir_child(&f.cache, FOLDER, DROP_SUFFIX);
        std::fs::create_dir_all(dropping.join("blobs")).unwrap();
        std::fs::write(dropping.join("blobs").join("half"), b"x").unwrap();
        assert!(
            stranded_in(&f.cache).unwrap().is_empty(),
            "a `.drop` is never stranded"
        );
        let p = plan(&f, &f.dest).unwrap();
        let _ = apply_move(&p, false).unwrap();
        assert!(!f.cache.join(MOVE_DIR_NAME).exists());
    }

    #[test]
    fn a_swap_that_fails_is_undone_and_the_copy_kept() {
        let f = fixture();
        let before = contents(&f.repo);
        let p = plan(&f, &f.dest).unwrap();
        // BORROW: explicit .clone() for owned PathBuf moved into the callback
        let destination = p.destination.clone();
        // Something takes the destination's name after the copy: the swap's
        // last rename fails.
        let err = apply_move_with_progress(&p, false, |event| {
            if matches!(event, MoveEvent::Swapping) {
                std::fs::create_dir_all(&destination).unwrap();
                std::fs::write(destination.join("someone-else.txt"), b"x").unwrap();
            }
        })
        .unwrap_err();
        assert!(matches!(err, FetchError::Io { .. }), "{err}");
        assert!(
            super::super::relocated_target(&f.repo).is_none(),
            "the entry is a directory again"
        );
        assert_eq!(contents(&f.repo), before, "and whole");
        assert!(!p.aside.exists(), "nothing is left aside");
        assert_eq!(
            contents(&p.staging),
            before,
            "the verified copy is kept for the next run"
        );
        assert!(destination.join("someone-else.txt").is_file());
    }

    #[test]
    fn the_progress_events_add_up() {
        let f = fixture();
        let p = plan(&f, &f.dest).unwrap();
        let mut started = None;
        let mut last = (0, 0);
        let mut files = 0;
        let mut swapped = false;
        let _ = apply_move_with_progress(&p, false, |event| match event {
            MoveEvent::Started { bytes, .. } => started = Some(bytes),
            MoveEvent::File { .. } => files += 1,
            MoveEvent::Progress { done, total } => last = (done, total),
            MoveEvent::Swapping => swapped = true,
            MoveEvent::Checking { .. } | MoveEvent::Dropping { .. } => {}
        })
        .unwrap();
        assert_eq!(started, Some(p.bytes));
        assert_eq!(
            last,
            (2 * p.bytes, 2 * p.bytes),
            "each byte copied and read back"
        );
        assert_eq!(files, 4);
        assert!(swapped);
    }
}
