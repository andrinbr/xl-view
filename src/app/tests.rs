use super::*;

#[cfg(target_os = "macos")]
mod finder {
    use clap::Parser;
    use winit::event_loop::EventLoopProxyProvider;

    use super::*;
    use crate::test_utils::fixture_path;

    #[derive(Debug)]
    struct NoEventLoop;

    impl EventLoopProxyProvider for NoEventLoop {
        fn wake_up(&self) {}
    }

    /// An application with one empty viewer. Without an event loop, it creates
    /// no windows and images stay in the opening state.
    fn application(cli: &Cli) -> Application<'_> {
        let mut application = Application {
            cli,
            decode_limits: DecodeLimits::from_total_memory_bytes(8 << 30),
            decoded_cache_bytes: 1 << 30,
            fatal_error: None,
            finder_files: mpsc::channel().1,
            proxy: EventLoopProxy::new(Arc::new(NoEventLoop)),
            viewers: Vec::new(),
        };
        application.add_viewer(None).unwrap();
        application
    }

    fn status_messages(application: &Application<'_>) -> Vec<Option<String>> {
        let viewers = application.viewers.iter();
        viewers
            .map(|viewer| viewer.session.status_message())
            .collect()
    }

    #[test]
    fn files_use_the_empty_window_first_and_never_replace_an_image() {
        let cli = Cli::parse_from(["xl-view"]);
        let mut application = application(&cli);
        let jxl = fixture_path("jxl/ramp-pq-1000.jxl");
        let opening_jxl = Some("Opening ramp-pq-1000.jxl…".to_owned());

        application.open_finder_files(vec![PathBuf::from("notes.txt")]);
        assert_eq!(status_messages(&application), [None]);

        application.open_finder_files(vec![PathBuf::from("notes.txt"), jxl.clone(), jxl.clone()]);
        assert_eq!(status_messages(&application), vec![opening_jxl.clone(); 2]);

        application.open_finder_files(vec![jxl]);
        assert_eq!(status_messages(&application), vec![opening_jxl; 3]);
    }

    #[test]
    fn an_open_file_picker_keeps_its_window() {
        let cli = Cli::parse_from(["xl-view"]);
        let mut application = application(&cli);
        application.viewers[0].file_picker_state = FilePickerState::Open;

        application.open_finder_files(vec![fixture_path("jxl/ramp-pq-1000.jxl")]);
        assert_eq!(application.viewers.len(), 2);
        assert!(application.viewers[0].session.is_empty());
    }

    #[test]
    fn a_failed_window_takes_no_file_and_keeps_its_error() {
        let cli = Cli::parse_from(["xl-view"]);
        let mut application = application(&cli);
        let failed = &mut application.viewers[0];
        failed.fail(RuntimeError::GpuBackgroundWork(std::io::Error::other("")));
        failed.set_window_request(WindowRequest::New);
        failed.set_window_request(WindowRequest::Close);

        application.open_finder_files(vec![fixture_path("jxl/ramp-pq-1000.jxl")]);
        assert_eq!(application.viewers.len(), 2);
        assert!(matches!(
            application.viewers[0].window_request,
            Some(WindowRequest::Fail(_))
        ));
    }

    #[test]
    fn a_large_selection_opens_only_the_first_files() {
        let cli = Cli::parse_from(["xl-view"]);
        let mut application = application(&cli);
        let paths = vec![fixture_path("jxl/ramp-pq-1000.jxl"); MAX_FILES_PER_OPEN + 2];

        application.open_finder_files(paths);
        assert_eq!(application.viewers.len(), MAX_FILES_PER_OPEN);
        let newest = application.viewers.last_mut().unwrap();
        assert!(newest.session.take_notice().is_some());
    }
}

#[test]
#[cfg(target_os = "linux")]
fn wayland_display_is_accepted() {
    assert!(has_wayland_endpoint(Some(OsStr::new("wayland-0")), None));
}

#[test]
#[cfg(target_os = "linux")]
fn inherited_wayland_socket_is_accepted() {
    assert!(has_wayland_endpoint(None, Some(OsStr::new("3"))));
}

#[test]
#[cfg(target_os = "linux")]
fn missing_or_empty_wayland_endpoints_are_rejected() {
    assert!(!has_wayland_endpoint(None, None));
    assert!(!has_wayland_endpoint(Some(OsStr::new("")), None));
}

#[test]
fn fullscreen_cursor_hides_after_inactivity() {
    let now = Instant::now();
    assert_eq!(
        fullscreen_cursor_hide_deadline(FullscreenState::Fullscreen, false, now),
        Some(now + FULLSCREEN_CURSOR_HIDE_DELAY)
    );
}

#[test]
fn cursor_timeout_is_disabled_while_windowed_or_dragging() {
    let now = Instant::now();
    assert_eq!(
        fullscreen_cursor_hide_deadline(FullscreenState::Windowed, false, now),
        None
    );
    assert_eq!(
        fullscreen_cursor_hide_deadline(FullscreenState::Fullscreen, true, now),
        None
    );
}

#[test]
fn event_loop_uses_earliest_pending_deadline() {
    let now = Instant::now();
    let prefetch = now + Duration::from_millis(250);
    let cursor = now + FULLSCREEN_CURSOR_HIDE_DELAY;
    let ui = now + Duration::from_millis(8);
    assert_eq!(
        next_wake_deadline(Some(prefetch), Some(cursor), Some(ui)),
        Some(ui)
    );
    assert_eq!(
        next_wake_deadline(Some(prefetch), Some(cursor), None),
        Some(prefetch)
    );
    assert_eq!(next_wake_deadline(None, Some(cursor), None), Some(cursor));
    assert_eq!(next_wake_deadline(None, None, None), None);
}

#[test]
fn dropped_file_waits_for_both_drop_confirmation_and_transfer_data() {
    let mut pending = PendingDrop {
        id: DataTransferId::from_raw(1),
        fetch_serial: AsyncRequestSerial::get(),
        dropped: false,
        data: Some(PendingDropData::Path(PathBuf::from("image.jxl"))),
    };
    assert!(pending.take_ready_data().is_none());
    pending.dropped = true;
    assert!(matches!(
        pending.take_ready_data(),
        Some(PendingDropData::Path(path)) if path == Path::new("image.jxl")
    ));

    let mut pending = PendingDrop {
        id: DataTransferId::from_raw(2),
        fetch_serial: AsyncRequestSerial::get(),
        dropped: true,
        data: None,
    };
    assert!(pending.take_ready_data().is_none());
    pending.data = Some(PendingDropData::Unsupported);
    assert!(matches!(
        pending.take_ready_data(),
        Some(PendingDropData::Unsupported)
    ));
}
