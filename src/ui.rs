//! The egui UI: the info sidebar, the toolbar, the toast and the welcome
//! screen.

mod input;
mod runtime;
mod theme;
pub mod view;

use std::time::Duration;

use xl_view::color::SourceIntensityTarget;
use xl_view::decode::Histogram;

pub use runtime::UiRuntime;

/// A message for the user. It shows once, in a toast that fades out.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Notice {
    pub level: NoticeLevel,
    pub text: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NoticeLevel {
    /// Nothing failed, such as at the end of the folder.
    Info,
    /// Something failed, such as opening a file. It stays longer.
    Error,
}

impl Notice {
    pub fn info(text: impl Into<String>) -> Self {
        Self {
            level: NoticeLevel::Info,
            text: text.into(),
        }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self {
            level: NoticeLevel::Error,
            text: text.into(),
        }
    }
}

/// An ongoing operation. Its toast appears after a delay and stays until
/// completion.
#[derive(Debug)]
pub struct Progress {
    pub text: String,
    pub age: Duration,
}

/// A titled group of rows in the info sidebar.
#[derive(Debug, PartialEq)]
pub struct InfoSection {
    pub kind: InfoSectionKind,
    pub rows: Vec<InfoRow>,
}

/// Which group of rows an `InfoSection` holds. The view gives each kind its
/// title and icon.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InfoSectionKind {
    Image,
    Source,
    Capture,
    Location,
    Attribution,
}

#[derive(Debug, PartialEq)]
#[expect(clippy::large_enum_variant)] // A sidebar has a handful of rows.
pub enum InfoRow {
    /// A label and its value.
    Text(String, String),
    /// A histogram as wide as the sidebar.
    Histogram {
        bins: Histogram,
        /// Marked with a solid line.
        intensity_target: Option<SourceIntensityTarget>,
    },
}
