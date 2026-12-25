//! Folder navigation: the images in the folder of the shown image, their
//! order, and the ones before and after it.

use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};

use super::files::{io_failure_reason, is_supported_image};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FolderDirection {
    Previous,
    Next,
}

impl FolderDirection {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Previous => "previous",
            Self::Next => "next",
        }
    }
}

/// The place of an image in its folder, such as 3 of 12.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct FolderPosition {
    pub(super) path: PathBuf,
    /// Starts at 1.
    pub(super) index: usize,
    pub(super) count: usize,
}

impl FolderPosition {
    /// `index` is the place in `paths` and starts at 0.
    fn new(paths: &[PathBuf], index: usize) -> Self {
        Self {
            path: paths[index].clone(),
            index: index + 1,
            count: paths.len(),
        }
    }
}

#[derive(Debug)]
pub(super) struct NeighborPaths {
    pub(super) previous: Option<PathBuf>,
    pub(super) next: Option<PathBuf>,
}

/// The folder holding the current image could not be listed.
#[derive(Debug, thiserror::Error)]
#[error("failed to read {}: {source}", .folder.display())]
pub(super) struct FolderReadError {
    folder: PathBuf,
    source: io::Error,
}

impl FolderReadError {
    pub(super) fn new(folder: &Path, source: io::Error) -> Self {
        Self {
            folder: folder.to_path_buf(),
            source,
        }
    }

    /// A short reason for a toast. The log keeps the full error.
    pub(super) fn reason(&self) -> &'static str {
        io_failure_reason(&self.source)
    }
}

/// The image before or after `current`, with its place in the folder.
pub(super) fn adjacent_image(
    current: &Path,
    direction: FolderDirection,
) -> Result<Option<FolderPosition>, FolderReadError> {
    let paths = visible_images(current)?;
    let index = adjacent_index(&paths, current, direction);
    Ok(index.map(|index| FolderPosition::new(&paths, index)))
}

/// The images before and after `current`.
pub(super) fn neighbors(current: &Path) -> Result<NeighborPaths, FolderReadError> {
    let paths = visible_images(current)?;
    let neighbor =
        |direction| adjacent_index(&paths, current, direction).map(|index| paths[index].clone());
    Ok(NeighborPaths {
        previous: neighbor(FolderDirection::Previous),
        next: neighbor(FolderDirection::Next),
    })
}

/// The place of `current` in its folder.
pub(super) fn position(current: &Path) -> Result<Option<FolderPosition>, FolderReadError> {
    let is_current = |path: &Path| path.file_name() == current.file_name();
    // Hidden images are left out, except the one that is shown.
    let paths = sorted_images(current, |path| is_current(path) || !is_hidden(path))?;
    let index = paths.iter().position(|path| is_current(path));
    Ok(index.map(|index| FolderPosition::new(&paths, index)))
}

/// The images that navigation visits in the folder of `current`, in order.
fn visible_images(current: &Path) -> Result<Vec<PathBuf>, FolderReadError> {
    sorted_images(current, |path| !is_hidden(path))
}

/// The images in the folder of `current` that `is_listed` accepts, in order.
fn sorted_images(
    current: &Path,
    is_listed: impl Fn(&Path) -> bool,
) -> Result<Vec<PathBuf>, FolderReadError> {
    let folder = current.parent().unwrap_or_else(|| Path::new("."));
    let entries =
        std::fs::read_dir(folder).map_err(|source| FolderReadError::new(folder, source))?;
    // Skip entries that cannot be read, such as a file deleted during the
    // scan. The other images are still listed.
    let mut paths = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| is_supported_image(path) && path.is_file() && is_listed(path))
        .collect::<Vec<_>>();
    paths.sort_by_cached_key(|path| sort_key(path));
    Ok(paths)
}

/// Images are sorted by name, ignoring case. If two names differ only in
/// case, the exact names decide, so the order is always the same.
fn sort_key(path: &Path) -> (String, OsString) {
    let name = path.file_name().unwrap_or_default();
    (name.to_string_lossy().to_lowercase(), name.to_owned())
}

/// Finds the image whose name comes just before or after `current`. `current`
/// may be missing from `paths`, for example if it is hidden or was deleted.
fn adjacent_index(paths: &[PathBuf], current: &Path, direction: FolderDirection) -> Option<usize> {
    let current = sort_key(current);
    match direction {
        FolderDirection::Previous => paths.iter().rposition(|path| sort_key(path) < current),
        FolderDirection::Next => paths.iter().position(|path| sort_key(path) > current),
    }
}

fn is_hidden(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.as_encoded_bytes().starts_with(b"."))
        || has_hidden_file_attribute(path)
}

#[cfg(target_os = "windows")]
fn has_hidden_file_attribute(path: &Path) -> bool {
    use std::os::windows::fs::MetadataExt;

    const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
    path.metadata()
        .is_ok_and(|metadata| metadata.file_attributes() & FILE_ATTRIBUTE_HIDDEN != 0)
}

#[cfg(not(target_os = "windows"))]
const fn has_hidden_file_attribute(_path: &Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use xl_view::decode::SUPPORTED_EXTENSIONS;

    use super::FolderDirection::{Next, Previous};
    use super::*;
    use crate::test_utils::TestTempDir;

    /// A folder of empty files.
    struct TestFolder(TestTempDir);

    impl TestFolder {
        fn new(names: &[impl AsRef<Path>]) -> Self {
            let directory = TestTempDir::new("xl-view-folder");
            for name in names {
                std::fs::write(directory.path().join(name), []).unwrap();
            }
            Self(directory)
        }

        fn path(&self, name: &str) -> PathBuf {
            self.0.path().join(name)
        }

        /// The expected result for `name`.
        fn place(&self, name: &str, index: usize, count: usize) -> FolderPosition {
            FolderPosition {
                path: self.path(name),
                index,
                count,
            }
        }

        fn adjacent(&self, name: &str, direction: FolderDirection) -> Option<FolderPosition> {
            adjacent_image(&self.path(name), direction).unwrap()
        }

        fn position(&self, name: &str) -> Option<FolderPosition> {
            position(&self.path(name)).unwrap()
        }
    }

    #[test]
    fn navigation_finds_both_neighbors_and_stops_at_the_folder_ends() {
        let folder = TestFolder::new(&["a.jxl", "b.jxl", "c.jxl"]);
        assert_eq!(
            folder.adjacent("b.jxl", Previous),
            Some(folder.place("a.jxl", 1, 3))
        );
        assert_eq!(
            folder.adjacent("b.jxl", Next),
            Some(folder.place("c.jxl", 3, 3))
        );
        assert_eq!(folder.adjacent("a.jxl", Previous), None);
        assert_eq!(folder.adjacent("c.jxl", Next), None);

        let prefetched = neighbors(&folder.path("b.jxl")).unwrap();
        assert_eq!(prefetched.previous, Some(folder.path("a.jxl")));
        assert_eq!(prefetched.next, Some(folder.path("c.jxl")));
    }

    #[test]
    fn navigation_continues_from_a_deleted_image() {
        // The capital B checks that case is ignored.
        let folder = TestFolder::new(&["a.jxl", "b.jxl", "B2.jxl", "c.jxl"]);
        std::fs::remove_file(folder.path("B2.jxl")).unwrap();
        assert_eq!(
            folder.adjacent("B2.jxl", Previous),
            Some(folder.place("b.jxl", 2, 3))
        );
        assert_eq!(
            folder.adjacent("B2.jxl", Next),
            Some(folder.place("c.jxl", 3, 3))
        );
    }

    #[test]
    fn navigation_skips_hidden_images() {
        let folder = TestFolder::new(&["._sidecar.jxl", "a.jxl", "b.jxl"]);
        assert_eq!(folder.adjacent("a.jxl", Previous), None);
        assert_eq!(
            folder.adjacent("a.jxl", Next),
            Some(folder.place("b.jxl", 2, 2))
        );
        assert_eq!(neighbors(&folder.path("a.jxl")).unwrap().previous, None);
    }

    #[test]
    fn navigation_continues_from_a_hidden_image() {
        let folder = TestFolder::new(&["._sidecar.jxl", "a.jxl", "b.jxl"]);
        assert_eq!(folder.adjacent("._sidecar.jxl", Previous), None);
        assert_eq!(
            folder.adjacent("._sidecar.jxl", Next),
            Some(folder.place("a.jxl", 1, 2))
        );
    }

    #[test]
    fn navigation_visits_every_supported_format_and_no_other_files() {
        // Numbered, so each step goes from one format to the next.
        let mut names: Vec<_> = SUPPORTED_EXTENSIONS
            .iter()
            .enumerate()
            .map(|(index, extension)| format!("{index:02}.{extension}"))
            .collect();
        let count = names.len();
        names.push("notes.txt".to_owned());
        let folder = TestFolder::new(&names);
        for index in 1..count {
            assert_eq!(
                folder.adjacent(&names[index - 1], Next),
                Some(folder.place(&names[index], index + 1, count))
            );
        }
        assert_eq!(folder.adjacent(&names[count - 1], Next), None);
    }

    #[test]
    fn position_counts_visible_images() {
        let folder = TestFolder::new(&["._sidecar.jxl", "a.jxl", "b.jxl"]);
        assert_eq!(folder.position("a.jxl"), Some(folder.place("a.jxl", 1, 2)));
        assert_eq!(folder.position("b.jxl"), Some(folder.place("b.jxl", 2, 2)));
        assert_eq!(folder.position("missing.jxl"), None);
    }

    #[test]
    fn position_includes_a_hidden_image_while_it_is_shown() {
        let folder = TestFolder::new(&["._sidecar.jxl", "a.jxl", "b.jxl"]);
        assert_eq!(
            folder.position("._sidecar.jxl"),
            Some(folder.place("._sidecar.jxl", 1, 3))
        );
    }

    #[test]
    fn dot_prefixed_names_are_hidden_on_every_platform() {
        assert!(is_hidden(Path::new(".image.jxl")));
        assert!(is_hidden(Path::new("folder/._image.jxl")));
        assert!(!is_hidden(Path::new("folder/image.jxl")));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_hidden_attribute_is_recognized() {
        use std::os::windows::fs::OpenOptionsExt;

        const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
        let directory = TestTempDir::new("xl-view-hidden-attribute");
        let path = directory.path().join("image.jxl");
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .attributes(FILE_ATTRIBUTE_HIDDEN)
            .open(&path)
            .unwrap();
        assert!(is_hidden(&path));
    }
}
