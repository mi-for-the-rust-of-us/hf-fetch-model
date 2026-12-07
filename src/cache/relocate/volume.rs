// SPDX-License-Identifier: MIT OR Apache-2.0

//! The volume a new link names, instead of its drive letter (new in v0.14.0;
//! Windows only).
//!
//! A junction that holds `D:\hf-cache\models--org--name` follows the letter:
//! once the disk gets another one the link dangles, and a disk that takes the
//! old letter later captures it silently, every check then passing on the
//! wrong bytes. A junction that holds `\\?\Volume{GUID}\hf-cache\…` names the
//! volume itself and follows it to any letter. Windows, `hf-hub` and
//! `huggingface_hub` follow either form.
//!
//! Learning a volume's GUID takes `GetVolumeNameForVolumeMountPointW`, which
//! this crate cannot call without `unsafe`, and which nothing in its
//! dependency graph wraps. `mountvol <root> /L`, shipped with Windows, prints
//! it without elevation, so it is run by its full path under
//! `%SystemRoot%\System32` (a bare name would also find a `mountvol.exe` in
//! the current directory or beside `hf-fm.exe`), never through `cmd /c`.
//! Only a line of the form `\\?\Volume{…}\` is read from its output; on
//! failure only the exit code is, since the message is localized. When no
//! GUID can be had, the link holds the drive letter, as before v0.14.0, and
//! the reason is reported.

use std::path::{Component, Path, PathBuf};

/// Where the volume holding a link's destination is reached now, and its
/// own root, so a path on it can be written through that root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VolumeMap {
    /// The path the volume is reached by now: a drive root (`D:\`), or the
    /// folder it is mounted in.
    mount: PathBuf,
    /// The volume's own root, `\\?\Volume{GUID}\`.
    volume: PathBuf,
}

impl VolumeMap {
    /// `path` written through the volume's own root when it lies under
    /// `mount`, rebuilt from its components; `path` unchanged
    /// otherwise.
    pub(super) fn apply(&self, path: &Path) -> PathBuf {
        path.strip_prefix(&self.mount)
            .ok()
            .and_then(|rest| rebuild(&self.volume, rest))
            // BORROW: explicit .to_path_buf() for owned PathBuf
            .unwrap_or_else(|| path.to_path_buf())
    }
}

/// The volume map for a link to `path` (absolute, its existing part
/// canonical), or the reason a link to it holds a drive letter instead.
/// `(None, None)` on a platform whose links never name a volume, which is
/// every platform but Windows.
pub(super) fn resolve(path: &Path) -> (Option<VolumeMap>, Option<String>) {
    #[cfg(windows)]
    {
        match map_with(path, mountvol) {
            Ok(map) => (Some(map), None),
            Err(reason) => (None, Some(reason)),
        }
    }
    #[cfg(not(windows))]
    {
        // EXPLICIT: a symlink holds the path itself, so `path` is not needed
        let _ = path;
        (None, None)
    }
}

/// [`resolve`]'s Windows half, asking `ask` for the volume root of a mount
/// root (`mountvol` in use; a stand-in in the tests).
///
/// A volume mounted in a folder is named by that folder, not by the letter
/// of the volume the folder is on, so each ancestor of `path` that is a
/// reparse point is asked first, deepest first, and then the drive root.
// EXPLICIT: only the Windows half of `resolve` calls it; dead code elsewhere
#[cfg_attr(not(windows), allow(dead_code))]
fn map_with<A>(path: &Path, ask: A) -> Result<VolumeMap, String>
where
    A: Fn(&Path) -> Result<String, String>,
{
    let root = drive_root(path)
        .ok_or_else(|| format!("{} is not on a drive with a letter", path.display()))?;
    for ancestor in path.ancestors().take_while(|a| *a != root) {
        if std::fs::symlink_metadata(ancestor).is_ok_and(|m| m.file_type().is_symlink())
            && let Ok(volume) = ask(ancestor)
        {
            return Ok(VolumeMap {
                // BORROW: explicit .to_path_buf() for owned PathBuf
                mount: ancestor.to_path_buf(),
                volume: PathBuf::from(volume),
            });
        }
    }
    let volume = ask(&root)?;
    Ok(VolumeMap {
        mount: root,
        volume: PathBuf::from(volume),
    })
}

/// The drive root (`D:\`) of `path`, when it starts with a drive letter;
/// `None` for any other path (a UNC path, a volume path, a relative one).
// EXPLICIT: only the Windows half of `resolve` calls it; dead code elsewhere
#[cfg_attr(not(windows), allow(dead_code))]
fn drive_root(path: &Path) -> Option<PathBuf> {
    let mut components = path.components();
    match (components.next(), components.next()) {
        (Some(Component::Prefix(prefix)), Some(Component::RootDir))
            if matches!(prefix.kind(), std::path::Prefix::Disk(_)) =>
        {
            Some(Path::new(prefix.as_os_str()).join(Component::RootDir))
        }
        _ => None,
    }
}

/// `rest`, a relative path, under `root`, rebuilt from its components so it
/// carries the native separator and no `.` or `..`; `None` when `rest` holds
/// anything but plain names.
fn rebuild(root: &Path, rest: &Path) -> Option<PathBuf> {
    // BORROW: explicit .to_path_buf() for owned PathBuf
    let mut rebuilt = root.to_path_buf();
    // EXPLICIT: appends each name, stopping at the first that is not one
    for component in rest.components() {
        match component {
            Component::Normal(name) => rebuilt.push(name),
            Component::CurDir
            | Component::ParentDir
            | Component::RootDir
            | Component::Prefix(_) => {
                return None;
            }
        }
    }
    Some(rebuilt)
}

/// Runs `%SystemRoot%\System32\mountvol.exe <mount> /L` and returns the
/// volume root it prints, or why it gave none.
#[cfg(windows)]
fn mountvol(mount: &Path) -> Result<String, String> {
    let system_root = std::env::var_os("SystemRoot")
        // BORROW: explicit .to_owned() for &str → owned String
        .ok_or_else(|| "SystemRoot is not set, so mountvol cannot be found".to_owned())?;
    let program = PathBuf::from(system_root)
        .join("System32")
        .join("mountvol.exe");
    // `mountvol` wants a trailing separator on a folder; joining "" adds one.
    let output = std::process::Command::new(&program)
        .arg(mount.join(""))
        .arg("/L")
        .output()
        .map_err(|e| format!("failed to run {}: {e}", program.display()))?;
    if !output.status.success() {
        return Err(format!(
            "mountvol names no volume for {} ({})",
            mount.display(),
            output.status
        ));
    }
    parse_mountvol(&String::from_utf8_lossy(&output.stdout))
        .ok_or_else(|| format!("mountvol printed no volume name for {}", mount.display()))
}

/// The volume root `mountvol <mount> /L` printed in `stdout`: the first
/// line that, trimmed, is `\\?\Volume{xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx}\`
/// with hex digits; `None` when no line is.
// EXPLICIT: only the Windows runner calls it; it is pure, so its tests run on every OS
#[cfg_attr(not(windows), allow(dead_code))]
fn parse_mountvol(stdout: &str) -> Option<String> {
    stdout
        .lines()
        .map(str::trim)
        .find(|line| is_volume_root(line))
        // BORROW: explicit .to_owned() for &str → owned String
        .map(str::to_owned)
}

/// Whether `text` is a volume root, `\\?\Volume{8-4-4-4-12 hex digits}\`.
// EXPLICIT: only the Windows runner calls it; it is pure, so its tests run on every OS
#[cfg_attr(not(windows), allow(dead_code))]
fn is_volume_root(text: &str) -> bool {
    let Some(guid) = text
        .strip_prefix(r"\\?\Volume{")
        .and_then(|rest| rest.strip_suffix(r"}\"))
    else {
        return false;
    };
    let groups: Vec<&str> = guid.split('-').collect();
    groups.len() == 5
        && groups
            .iter()
            .zip([8_usize, 4, 4, 4, 12])
            .all(|(group, len)| group.len() == len && group.bytes().all(|b| b.is_ascii_hexdigit()))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    /// A volume root as `mountvol` prints it on this kind of machine.
    const ROOT: &str = r"\\?\Volume{0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0}\";

    #[test]
    fn parse_mountvol_reads_the_volume_line_and_nothing_else() {
        // As printed: indented, with CRLF line ends.
        assert_eq!(
            parse_mountvol(&format!("    {ROOT}\r\n\r\n")),
            // BORROW: explicit .to_owned() for &str → owned String
            Some(ROOT.to_owned())
        );
        // The localized failure text, as a French Windows prints it (the
        // exit code, non-zero, is what the runner trusts).
        assert_eq!(
            parse_mountvol(
                "Le chemin d\u{2019}accès est introuvable.\r\n\r\nCrée, supprime ou répertorie un point de montage.\r\n"
            ),
            None
        );
        assert_eq!(parse_mountvol("garbage\n\\\\?\\Volume\n"), None);
        for malformed in [
            r"\\?\Volume{0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f}\",
            r"\\?\Volume{0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1fg}\",
            r"\\?\Volume{0f1e2d3c4b5a-6978-8796-a5b4c3d2e1f0}\",
            r"\\?\Volume{0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0}",
            r"\\?\Disk{0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0}\",
        ] {
            assert_eq!(parse_mountvol(malformed), None, "{malformed}");
        }
    }

    #[test]
    fn rebuild_takes_plain_names_only() {
        let root = PathBuf::from(ROOT);
        assert_eq!(
            rebuild(
                &root,
                &["hf-cache", "models--org--name"]
                    .iter()
                    .collect::<PathBuf>()
            ),
            Some(root.join("hf-cache").join("models--org--name"))
        );
        assert_eq!(rebuild(&root, Path::new("..")), None);
        assert_eq!(rebuild(&root, Path::new(".")), None);
    }

    #[cfg(windows)]
    #[test]
    fn a_path_on_a_drive_is_written_through_its_volume() {
        let asked = std::cell::RefCell::new(Vec::new());
        let map = map_with(
            Path::new(r"C:\no-such-dir-hf-fm\hf-cache\models--org--name"),
            |mount| {
                // BORROW: explicit .to_path_buf() for owned PathBuf
                asked.borrow_mut().push(mount.to_path_buf());
                // BORROW: explicit .to_owned() for &str → owned String
                Ok(ROOT.to_owned())
            },
        )
        .unwrap();
        assert_eq!(
            asked.into_inner(),
            vec![PathBuf::from(r"C:\")],
            "no ancestor is a mount point, so only the drive root is asked"
        );
        assert_eq!(
            map.apply(Path::new(r"C:\hf-cache\models--org--name")),
            PathBuf::from(format!(r"{ROOT}hf-cache\models--org--name"))
        );
        assert_eq!(
            map.apply(Path::new(r"D:\elsewhere")),
            PathBuf::from(r"D:\elsewhere"),
            "a path on another drive is left as it is"
        );
    }

    #[cfg(windows)]
    #[test]
    fn no_volume_name_leaves_the_reason() {
        let err = map_with(Path::new(r"C:\hf-cache"), |_| {
            // BORROW: explicit .to_owned() for &str → owned String
            Err("mountvol names no volume for C:\\ (exit code: 1)".to_owned())
        })
        .unwrap_err();
        assert!(err.contains("exit code: 1"), "{err}");
        let err = map_with(Path::new(r"\\server\share\hf-cache"), |_| {
            panic!("a share is never asked about")
        })
        .unwrap_err();
        assert!(err.contains("not on a drive with a letter"), "{err}");
    }

    /// The real `mountvol`, on the drive the temp directory is on: it names
    /// the volume unprivileged (shown on this machine by the v0.14.0 spike).
    #[cfg(windows)]
    #[test]
    fn mountvol_names_the_temp_directory_s_volume() {
        let temp = std::fs::canonicalize(std::env::temp_dir()).unwrap();
        let temp = crate::cache::strip_verbatim_prefix(temp);
        match resolve(&temp) {
            (Some(map), None) => {
                let written = map.apply(&temp);
                assert!(
                    // BORROW: explicit .to_string_lossy() for Path → str conversion
                    written.to_string_lossy().starts_with(r"\\?\Volume{"),
                    "{}",
                    written.display()
                );
                assert!(
                    written.is_dir(),
                    "Windows reads a path through the volume root"
                );
            }
            (map, reason) => eprintln!("skipped: no volume name here ({map:?}, {reason:?})"),
        }
    }
}
