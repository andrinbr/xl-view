//! Display-target normalization shared by the platform-specific providers.

use std::fmt;

use xl_view::color::HDR_REFERENCE_WHITE_NITS;

/// The PQ luminance macOS shows at SDR white. EDR headroom counts from there.
///
/// This is independent of the application's BT.2100/BT.2408 working-space
/// reference white.
#[cfg(any(test, target_os = "macos"))]
const MACOS_PQ_REFERENCE_WHITE_NITS: f32 = 100.0;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "linux")]
mod wayland;

#[cfg(target_os = "macos")]
pub(super) use macos::DisplayTargetProvider;
#[cfg(target_os = "linux")]
pub(super) use wayland::DisplayTargetProvider;

#[cfg(target_os = "windows")]
pub(super) const DISPLAY_INFORMATION_SOURCE: &str = "Windows DXGI";
#[cfg(target_os = "macos")]
pub(super) const DISPLAY_INFORMATION_SOURCE: &str = "macOS EDR";
#[cfg(target_os = "linux")]
pub(super) const DISPLAY_INFORMATION_SOURCE: &str = "Wayland color-management-v1";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HdrUnavailableReason {
    DisplayReportsSdr,
    #[cfg(target_os = "linux")]
    MissingColorManagement,
    MissingDisplayInformation,
    InvalidLuminance,
    #[cfg(target_os = "linux")]
    OutputUnmatched,
}

impl fmt::Display for HdrUnavailableReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::DisplayReportsSdr => "display is in SDR mode",
            #[cfg(target_os = "linux")]
            Self::MissingColorManagement => "compositor lacks color management",
            Self::MissingDisplayInformation => "display brightness unknown",
            Self::InvalidLuminance => "display brightness invalid",
            #[cfg(target_os = "linux")]
            Self::OutputUnmatched => "display not identified",
        })
    }
}

/// The luminance range an output presents the working space in.
#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(clippy::struct_field_names)] // The unit stays in each name, as everywhere else.
pub(super) struct OutputLuminance {
    /// The peak the output is mapped to. The tone mapper and HDR metadata use it.
    /// It is never below `white_nits`, because the UI is not tone mapped.
    pub(super) peak_nits: f32,
    /// The luminance of working-space white, which UI white also uses.
    pub(super) white_nits: f32,
    /// The peak the display reports, shown in the sidebar and diagnostics.
    /// It differs from `peak_nits` only where the compositor rescales the
    /// output, as on Wayland.
    pub(super) display_peak_nits: f32,
}

impl OutputLuminance {
    /// Presents working-space white at its own 203-nit reference white.
    pub(super) const fn fixed_white(peak_nits: f32) -> Self {
        Self {
            peak_nits,
            white_nits: HDR_REFERENCE_WHITE_NITS,
            display_peak_nits: peak_nits,
        }
    }
}

pub(super) type HdrTarget = Result<OutputLuminance, HdrUnavailableReason>;

#[cfg(target_os = "windows")]
pub(super) struct DisplayTargetProvider;

#[cfg(target_os = "windows")]
impl DisplayTargetProvider {
    // DXGI display state is queried when a frame is rendered.
    pub(super) const QUERY_BEFORE_RENDER: bool = true;

    pub(super) fn new(_: super::DisplayChangeNotifier) -> Self {
        Self
    }

    #[expect(clippy::unused_self)] // Keeps target queries uniform across platform providers.
    pub(super) fn target(&self, info: &wgpu::DisplayHdrInfo) -> HdrTarget {
        let luminance = info.luminance.unwrap_or_default();
        windows_target(
            info.coarse.and_then(|coarse| coarse.high_dynamic_range),
            luminance.sdr_white_nits,
            luminance.max_nits,
        )
    }
}

#[cfg(any(test, target_os = "windows"))]
pub(super) fn windows_target(
    hdr_active: Option<bool>,
    sdr_white_nits: Option<f32>,
    max_nits: Option<f32>,
) -> HdrTarget {
    if hdr_active != Some(true) {
        return Err(HdrUnavailableReason::DisplayReportsSdr);
    }
    let (Some(sdr_white_nits), Some(max_nits)) = (sdr_white_nits, max_nits) else {
        return Err(HdrUnavailableReason::MissingDisplayInformation);
    };
    if !sdr_white_nits.is_finite()
        || sdr_white_nits <= 0.0
        || !max_nits.is_finite()
        || max_nits <= 0.0
    {
        return Err(HdrUnavailableReason::InvalidLuminance);
    }
    if max_nits <= sdr_white_nits {
        return Err(HdrUnavailableReason::DisplayReportsSdr);
    }
    // Windows shows SDR content at the white level of its brightness slider.
    // Working-space white goes there too, so images and UI match the desktop.
    // Headroom is measured from that white, which makes a fixed 203-nit floor
    // unnecessary.
    Ok(OutputLuminance {
        peak_nits: max_nits,
        white_nits: sdr_white_nits,
        display_peak_nits: max_nits,
    })
}

#[cfg(any(test, target_os = "macos"))]
pub(super) fn macos_target(
    potential_headroom: Option<f32>,
    current_headroom: Option<f32>,
) -> HdrTarget {
    let (Some(potential_headroom), Some(current_headroom)) = (potential_headroom, current_headroom)
    else {
        return Err(HdrUnavailableReason::MissingDisplayInformation);
    };
    if !potential_headroom.is_finite() || potential_headroom <= 0.0 || !current_headroom.is_finite()
    {
        return Err(HdrUnavailableReason::InvalidLuminance);
    }
    if potential_headroom <= 1.0 {
        return Err(HdrUnavailableReason::DisplayReportsSdr);
    }
    let peak_nits = MACOS_PQ_REFERENCE_WHITE_NITS * current_headroom.max(1.0);
    if !peak_nits.is_finite() {
        return Err(HdrUnavailableReason::InvalidLuminance);
    }
    // Working-space white goes to SDR white, so images and UI match the desktop.
    Ok(OutputLuminance {
        peak_nits,
        white_nits: MACOS_PQ_REFERENCE_WHITE_NITS,
        display_peak_nits: peak_nits,
    })
}

#[cfg(any(test, target_os = "linux"))]
#[expect(clippy::cast_precision_loss)] // Protocol luminances are far below f32's exact-integer limit.
pub(super) fn wayland_target(reference_lum: u32, max_lum: u32) -> HdrTarget {
    if reference_lum == 0 || max_lum == 0 {
        return Err(HdrUnavailableReason::InvalidLuminance);
    }
    if max_lum <= reference_lum {
        return Err(HdrUnavailableReason::DisplayReportsSdr);
    }
    // The compositor shows the surface's 203-nit PQ reference white at the
    // output's reference white and scales everything else by the same factor.
    // So white stays at 203 nits here, and the peak is the display's headroom
    // above its white, counted from 203 nits. A low reference white could ask
    // for more than the 10,000 nits PQ can encode.
    let headroom = max_lum as f32 / reference_lum as f32;
    Ok(OutputLuminance {
        peak_nits: (HDR_REFERENCE_WHITE_NITS * headroom).min(xl_view::color::PQ_PEAK_NITS),
        white_nits: HDR_REFERENCE_WHITE_NITS,
        display_peak_nits: max_lum as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reason(target: HdrTarget) -> HdrUnavailableReason {
        target.unwrap_err()
    }

    #[test]
    fn windows_requires_active_hdr_and_complete_finite_headroom() {
        assert_eq!(
            reason(windows_target(None, Some(203.0), Some(600.0))),
            HdrUnavailableReason::DisplayReportsSdr
        );
        assert_eq!(
            reason(windows_target(Some(false), Some(203.0), Some(600.0))),
            HdrUnavailableReason::DisplayReportsSdr
        );
        assert_eq!(
            reason(windows_target(Some(true), None, Some(600.0))),
            HdrUnavailableReason::MissingDisplayInformation
        );
        assert_eq!(
            reason(windows_target(Some(true), Some(203.0), None)),
            HdrUnavailableReason::MissingDisplayInformation
        );
        for invalid in [f32::NAN, f32::INFINITY, 0.0] {
            assert_eq!(
                reason(windows_target(Some(true), Some(invalid), Some(600.0))),
                HdrUnavailableReason::InvalidLuminance
            );
            assert_eq!(
                reason(windows_target(Some(true), Some(203.0), Some(invalid))),
                HdrUnavailableReason::InvalidLuminance
            );
        }
        assert_eq!(
            reason(windows_target(Some(true), Some(600.0), Some(600.0))),
            HdrUnavailableReason::DisplayReportsSdr
        );
        assert_eq!(
            reason(windows_target(Some(true), Some(300.0), Some(250.0))),
            HdrUnavailableReason::DisplayReportsSdr
        );
    }

    #[test]
    fn windows_presents_working_white_at_the_sdr_white_level() {
        for (sdr_white_nits, max_nits) in [(100.0, 600.0), (300.0, 600.0), (80.0, 200.0)] {
            assert_eq!(
                windows_target(Some(true), Some(sdr_white_nits), Some(max_nits)),
                Ok(OutputLuminance {
                    peak_nits: max_nits,
                    white_nits: sdr_white_nits,
                    display_peak_nits: max_nits,
                })
            );
        }
    }

    #[test]
    fn macos_bootstraps_with_potential_and_presents_white_at_100_nits() {
        assert_eq!(
            reason(macos_target(Some(1.0), Some(2.0))),
            HdrUnavailableReason::DisplayReportsSdr
        );
        assert_eq!(
            reason(macos_target(Some(2.0), None)),
            HdrUnavailableReason::MissingDisplayInformation
        );
        assert_eq!(
            reason(macos_target(None, Some(1.0))),
            HdrUnavailableReason::MissingDisplayInformation
        );
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                reason(macos_target(Some(invalid), Some(1.0))),
                HdrUnavailableReason::InvalidLuminance
            );
            assert_eq!(
                reason(macos_target(Some(2.0), Some(invalid))),
                HdrUnavailableReason::InvalidLuminance
            );
        }
        assert_eq!(
            reason(macos_target(Some(2.0), Some(f32::MAX))),
            HdrUnavailableReason::InvalidLuminance
        );
        for (potential, current, peak_nits) in [
            (2.0, 1.0, 100.0),
            (2.0, 0.0, 100.0),
            (4.0, 2.0, 200.0),
            (4.0, 1.5, 150.0),
        ] {
            assert_eq!(
                macos_target(Some(potential), Some(current)),
                Ok(OutputLuminance {
                    peak_nits,
                    white_nits: 100.0,
                    display_peak_nits: peak_nits,
                })
            );
        }
    }

    #[test]
    fn wayland_maps_to_the_headroom_above_the_compositor_white() {
        assert_eq!(
            reason(wayland_target(0, 600)),
            HdrUnavailableReason::InvalidLuminance
        );
        assert_eq!(
            reason(wayland_target(600, 600)),
            HdrUnavailableReason::DisplayReportsSdr
        );
        // The peak is 203 nits times peak / white. The last case would be
        // 22,736 nits, which PQ cannot encode.
        for (reference_lum, max_lum, peak_nits) in [
            (100, 600_u16, 1_218.0),
            (300, 600, 406.0),
            (80, 200, 507.5),
            (5, 560, 10_000.0),
        ] {
            assert_eq!(
                wayland_target(reference_lum, u32::from(max_lum)),
                Ok(OutputLuminance {
                    peak_nits,
                    white_nits: HDR_REFERENCE_WHITE_NITS,
                    display_peak_nits: f32::from(max_lum),
                })
            );
        }
    }
}
