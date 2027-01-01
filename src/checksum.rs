// SPDX-License-Identifier: MIT OR Apache-2.0

//! SHA256 checksum verification for downloaded files.
//!
//! Computes a file's SHA256 digest and compares it against
//! the expected hash from `HuggingFace` repository metadata.

use std::path::Path;

use sha2::{Digest, Sha256};

use crate::error::FetchError;

/// Verifies a downloaded file's SHA256 against the expected hex digest.
///
/// # Errors
///
/// Returns [`FetchError::Checksum`] if the hashes do not match.
/// Returns [`FetchError::Io`] if the file cannot be read.
pub async fn verify_sha256(
    path: &Path,
    filename: &str,
    expected_hex: &str,
) -> Result<(), FetchError> {
    // BORROW: explicit .to_path_buf() for owned PathBuf in error context
    let path_owned = path.to_path_buf();
    let actual_hex = compute_sha256(path).await.map_err(|e| FetchError::Io {
        path: path_owned,
        source: e,
    })?;

    if actual_hex != expected_hex {
        // BORROW: explicit .to_owned() for &str → owned String fields
        return Err(FetchError::Checksum {
            filename: filename.to_owned(),
            expected: expected_hex.to_owned(),
            actual: actual_hex,
        });
    }

    Ok(())
}

/// Computes the SHA256 hex digest of a file.
///
/// Reads the file in chunks to avoid loading the entire file into memory,
/// which is important for large model weight files (multi-GB).
///
/// # Errors
///
/// Returns [`std::io::Error`] if the file cannot be read.
async fn compute_sha256(path: &Path) -> Result<String, std::io::Error> {
    // Hash on a blocking thread to avoid blocking the async runtime with
    // synchronous I/O.
    // BORROW: explicit .to_path_buf() — owned PathBuf needed to move into closure
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || sha256_hex_of_file(&path))
        .await
        .map_err(std::io::Error::other)?
}

/// Computes the SHA256 hex digest of a file, synchronously, in 8 KiB chunks.
///
/// The blocking core of [`compute_sha256`], shared with callers that have no
/// async runtime (`du --verify-duplicates`).
///
/// # Errors
///
/// Returns [`std::io::Error`] if the file cannot be read.
pub(crate) fn sha256_hex_of_file(path: &Path) -> Result<String, std::io::Error> {
    let file = std::fs::File::open(path)?;
    hash_to_end(file, Sha256::new())
}

/// The largest file the Hub stores in git itself, in bytes (10 MiB): above
/// it, a file goes through LFS or Xet, as smaller ones may too. Of 3,345
/// files listed without an LFS entry in 193 public repos on 2027-01-01, the
/// largest held 9.52 MiB.
pub(crate) const MAX_GIT_STORED_BYTES: u64 = 10 * 1024 * 1024;

/// Computes the object ID a file has in a git repository whose hash is
/// `SHA256`: the digest of the header `blob <length>` and a NUL byte, then
/// the content.
///
/// The Hub names a git-stored file's blob by it in such a repo (new in
/// v0.14.5), and it has the 64 hex digits of an LFS file's `SHA256`.
///
/// Returns `None`, without reading the file, when it is larger than
/// [`MAX_GIT_STORED_BYTES`]: no blob can then be named by it. This is the
/// rule `huggingface_hub` applies too.
///
/// # Errors
///
/// Returns [`std::io::Error`] if the file cannot be read.
pub(crate) fn git_sha256_hex_of_file(path: &Path) -> Result<Option<String>, std::io::Error> {
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len > MAX_GIT_STORED_BYTES {
        return Ok(None);
    }
    let mut hasher = Sha256::new();
    hasher.update(format!("blob {len}\0"));
    hash_to_end(file, hasher).map(Some)
}

/// Whether `name`, a blob name of 64 hex digits, names the content of the
/// file at `path`, whose `SHA256` is `digest`: as that `SHA256` (an LFS
/// file), or as its `SHA256` git object ID (a git-stored file).
///
/// The file is read only when `name` is not `digest` and git can hold it.
///
/// # Errors
///
/// Returns [`std::io::Error`] if the file has to be read and cannot be.
pub(crate) fn names_content(name: &str, digest: &str, path: &Path) -> Result<bool, std::io::Error> {
    Ok(name == digest || git_sha256_hex_of_file(path)?.is_some_and(|id| id == name))
}

/// Feeds the rest of `file` to `hasher` in 8 KiB chunks and returns the
/// digest, in lowercase hex.
///
/// # Errors
///
/// Returns [`std::io::Error`] if the file cannot be read.
fn hash_to_end(mut file: std::fs::File, mut hasher: Sha256) -> Result<String, std::io::Error> {
    use std::io::Read;

    let mut buffer = [0u8; 8192];

    // EXPLICIT: streams chunks until the end of the file, feeding the hasher
    loop {
        let bytes_read = file.read(&mut buffer)?;
        if bytes_read == 0 {
            break;
        }
        if let Some(chunk) = buffer.get(..bytes_read) {
            hasher.update(chunk);
        }
    }

    Ok(lower_hex(&hasher.finalize()))
}

/// Encodes `bytes` (a digest) as lowercase hex, two digits per byte.
///
/// Manual encoding: `sha2` 0.11 returns `hybrid_array::Array<u8, _>`, which
/// (unlike `generic_array::GenericArray`) does not implement `fmt::LowerHex`,
/// so `format!("{digest:x}")` no longer compiles. Shared with `cache dedupe
/// --verify`, which hashes a copy while it compares it.
pub(crate) fn lower_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut hex = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        // `write!` into a `String` is infallible; the `Result` is discarded.
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    #![allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use std::io::Write;

    #[tokio::test]
    async fn test_compute_sha256_known_value() {
        // SHA256("hello\n") = 5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("hello.txt");
        {
            let mut f = std::fs::File::create(&file_path).unwrap();
            f.write_all(b"hello\n").unwrap();
        }

        let hex = compute_sha256(&file_path).await.unwrap();
        assert_eq!(
            hex,
            "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
        );
    }

    /// The expected IDs are `git hash-object`'s, in a repository made with
    /// `git init --object-format=sha256`.
    #[test]
    fn git_sha256_is_the_object_id_git_gives() {
        let dir = tempfile::tempdir().unwrap();
        for (content, id) in [
            (
                "hello\n",
                "2cf8d83d9ee29543b34a87727421fdecb7e3f3a183d337639025de576db9ebb4",
            ),
            (
                "",
                "473a0f4c3be8a93681a267e3b1e9a7dcda1185436fe141f7749120a303721813",
            ),
        ] {
            let path = dir.path().join("file");
            std::fs::write(&path, content).unwrap();
            assert_eq!(
                git_sha256_hex_of_file(&path).unwrap().as_deref(),
                Some(id),
                "{content:?}"
            );
        }
    }

    /// A file too large for git is not read for an object ID it cannot have.
    #[test]
    fn a_file_too_large_for_git_has_no_object_id() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("file");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(MAX_GIT_STORED_BYTES).unwrap();
        assert!(git_sha256_hex_of_file(&path).unwrap().is_some());
        file.set_len(MAX_GIT_STORED_BYTES + 1).unwrap();
        assert_eq!(git_sha256_hex_of_file(&path).unwrap(), None);
    }

    #[test]
    fn a_name_is_matched_as_either_hash_and_nothing_else() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("file");
        std::fs::write(&path, "hello\n").unwrap();
        let digest = sha256_hex_of_file(&path).unwrap();
        let object_id = git_sha256_hex_of_file(&path).unwrap().unwrap();
        assert_ne!(digest, object_id);
        assert!(names_content(&digest, &digest, &path).unwrap());
        assert!(names_content(&object_id, &digest, &path).unwrap());
        assert!(!names_content(&"0".repeat(64), &digest, &path).unwrap());
    }

    #[tokio::test]
    async fn test_verify_sha256_match() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("verify.txt");
        {
            let mut f = std::fs::File::create(&file_path).unwrap();
            f.write_all(b"hello\n").unwrap();
        }

        let result = verify_sha256(
            &file_path,
            "verify.txt",
            "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03",
        )
        .await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_verify_sha256_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("mismatch.txt");
        {
            let mut f = std::fs::File::create(&file_path).unwrap();
            f.write_all(b"hello\n").unwrap();
        }

        let result = verify_sha256(&file_path, "mismatch.txt", "0000000000000000").await;
        assert!(result.is_err());
    }
}
