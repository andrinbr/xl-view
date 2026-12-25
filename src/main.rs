// Prevent Windows release builds from automatically opening a console
#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

mod app;
mod app_icon;
mod cli;
mod diagnostics;
mod error;
mod gpu;
#[cfg(test)]
mod test_utils;
mod ui;

use std::process::ExitCode;

use clap::Parser;

#[cfg(target_os = "linux")]
const APPLICATION_ID: &str = "io.github.andrinbr.xl-view";
// See COPYRIGHT for the terms on using the XL-View name and logo.
const APPLICATION_NAME: &str = "XL-View";

fn main() -> ExitCode {
    // Attach to the parent console on Windows so output reaches it, but only when
    // the parent passed no output handles. Redirection (`2> log.txt`) passes them,
    // and attaching would replace them with the console. Debug builds have their
    // own console and therefore always have handles.
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::io::AsRawHandle;
        if std::io::stdout().as_raw_handle().is_null()
            && std::io::stderr().as_raw_handle().is_null()
        {
            let _ = winsafe::AttachConsole(winsafe::PidParent::Parent);
        }
    }

    // Configure diagnostics before starting the application
    diagnostics::initialize_logging();
    diagnostics::install_panic_hook();

    // Parse command-line options
    let cli = match cli::Cli::try_parse() {
        Ok(cli) => cli,
        Err(error) => {
            let exit_code = u8::try_from(error.exit_code()).unwrap_or(1);
            let _ = error.print();
            return ExitCode::from(exit_code);
        }
    };

    // Report fatal startup and runtime failures
    if let Err(error) = app::run(&cli) {
        diagnostics::report_fatal(&error);
        diagnostics::show_startup_error_dialog(&error);
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
