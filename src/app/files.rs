//! File names, dropped files and the file picker.

use std::ffi::OsStr;
use std::io;
use std::path::{Path, PathBuf};

use rfd::FileDialog;
use winit::data_transfer::TypedData;
use winit::window::Window;
use xl_view::decode::SUPPORTED_EXTENSIONS;

pub(super) fn dropped_file_paths(value: &dyn TypedData) -> io::Result<Vec<PathBuf>> {
    // Return transfer errors, so the caller can wait for a drop that is not
    // finished yet.
    let uris = value.try_as_uris()?;
    Ok(uris
        .into_iter()
        .filter_map(|uri| dropped_file_path(&uri))
        .collect())
}

/// Converts a `file:` URI to a path without checking that the file exists.
fn dropped_file_path(uri: &str) -> Option<PathBuf> {
    let url = url::Url::parse(uri).ok()?;
    if url.scheme() != "file" {
        return None;
    }
    let path = url.to_file_path().ok()?;
    if path.as_os_str().as_encoded_bytes().contains(&0) {
        return None;
    }
    Some(path)
}

/// A short reason why a file or folder could not be read, for a toast. It
/// leaves out the path and the system's error code.
pub(super) fn io_failure_reason(error: &io::Error) -> &'static str {
    match error.kind() {
        io::ErrorKind::NotFound => "not found",
        io::ErrorKind::PermissionDenied => "permission denied",
        _ => "could not be read",
    }
}

/// The toast for a file that failed to open, such as
/// "Failed to open image.jxl: not found".
pub(super) fn open_failure(path: &Path, reason: &str) -> String {
    format!("Failed to open {}: {reason}", file_name(path))
}

pub(super) fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

pub(super) fn is_supported_image(path: &Path) -> bool {
    let Some(extension) = path.extension().and_then(OsStr::to_str) else {
        return false;
    };
    SUPPORTED_EXTENSIONS
        .iter()
        .any(|supported| extension.eq_ignore_ascii_case(supported))
}

/// Makes a path from the command line absolute. Symbolic links are kept, so
/// the image stays in the folder it was opened from.
///
/// A name without a folder, such as `image.jxl`, would leave navigation and
/// the file picker without a folder to use.
pub(super) fn absolute_path(path: &Path) -> PathBuf {
    // If this fails, the path stays as it is, and opening it reports the error.
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

pub(super) fn first_image_path(paths: &[PathBuf]) -> Option<PathBuf> {
    paths.iter().find(|path| is_supported_image(path)).cloned()
}

#[derive(Debug)]
pub(super) enum FilePickerResult {
    Selected(PathBuf),
    Canceled,
    Unsupported(PathBuf),
}

pub(super) fn select_image_file(
    window: &dyn Window,
    current_folder: Option<PathBuf>,
) -> FilePickerResult {
    let mut dialog = FileDialog::new()
        .set_parent(window)
        .set_title("Open image")
        .add_filter("Images", SUPPORTED_EXTENSIONS);
    if let Some(folder) = current_folder {
        dialog = dialog.set_directory(folder);
    }

    match dialog.pick_file() {
        Some(path) if is_supported_image(&path) => FilePickerResult::Selected(path),
        Some(path) => FilePickerResult::Unsupported(path),
        None => FilePickerResult::Canceled,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropped_file_urls_decode_names_and_reject_unusable_entries() {
        #[cfg(target_os = "windows")]
        let (uri, path) = (
            "file:///C:/Pictures/space%20%E9%9B%AA%23%25+.jxl",
            r"C:\Pictures\space 雪#%+.jxl",
        );
        #[cfg(not(target_os = "windows"))]
        let (uri, path) = (
            "file:///tmp/space%20%E9%9B%AA%23%25+.jxl",
            "/tmp/space 雪#%+.jxl",
        );
        assert_eq!(dropped_file_path(uri), Some(PathBuf::from(path)));
        for invalid in ["https://localhost/tmp/image.jxl", "not a URI"] {
            assert_eq!(dropped_file_path(invalid), None);
        }
        assert_eq!(dropped_file_path(&format!("{uri}%00")), None);
    }

    #[test]
    fn displayed_file_name_does_not_expose_parent_directories() {
        assert_eq!(
            file_name(Path::new("/home/user/private/photo.jxl")),
            "photo.jxl"
        );
    }

    #[test]
    fn bare_file_name_gets_a_folder_that_can_be_listed() {
        let path = absolute_path(Path::new("image.jxl"));
        assert!(path.is_absolute());
        assert_eq!(path.file_name(), Some(OsStr::new("image.jxl")));
        // Without `absolute_path`, the parent would be empty and could not be
        // read.
        assert!(std::fs::read_dir(path.parent().unwrap()).is_ok());
    }

    #[test]
    fn dropped_paths_choose_the_first_image() {
        let paths = [
            PathBuf::from("notes.txt"),
            PathBuf::from("first.PNG"),
            PathBuf::from("second.jxl"),
        ];
        assert_eq!(first_image_path(&paths), Some(PathBuf::from("first.PNG")));
        assert_eq!(first_image_path(&[PathBuf::from("notes.txt")]), None);
    }
}
