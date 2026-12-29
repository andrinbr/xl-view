<div align="center">
  <img src="assets/icons/io.github.andrinbr.xl-view.svg" alt="XL-View logo" width="128" />

  # XL-View

  **A minimalist HDR image viewer optimized for large images.**

  [![CI](https://github.com/andrinbr/xl-view/actions/workflows/ci.yml/badge.svg)](https://github.com/andrinbr/xl-view/actions/workflows/ci.yml)
  ![License](https://img.shields.io/github/license/andrinbr/xl-view)
  [![Coverage](https://sonarcloud.io/api/project_badges/measure?project=andrinbr_xl-view&metric=coverage)](https://sonarcloud.io/summary/new_code?id=andrinbr_xl-view)
  [![Maintainability Rating](https://sonarcloud.io/api/project_badges/measure?project=andrinbr_xl-view&metric=sqale_rating)](https://sonarcloud.io/summary/new_code?id=andrinbr_xl-view)

  ![XL-View showing an example image](docs/screenshots/xl-view-example-image.png)

  XL-View is a native HDR still-image viewer for Linux, macOS, and Windows,
  built for large images.

  <a href="https://github.com/andrinbr/xl-view/releases/latest"><img src="docs/download-button.svg" alt="Download XL-View for Linux, macOS and Windows" height="64" /></a>
</div>

## Features

- **HDR output:** present images through BT.2100 PQ on HDR displays or sRGB on SDR displays.
  HDR images are tone-mapped when they exceed the display's available brightness range.
- **Accurate color:** preserve HDR and color profile information through the image-processing pipeline
- **Responsive large-image viewing:** open panoramas and other large images without blocking the UI, with smooth panning
- **Sharp scaling:** high-quality resampling for a detailed view
- **Image cache and preloading:** keep recent images in memory and preload adjacent files for faster browsing
- **Info sidebar:** inspect image, output, and EXIF details beside the image, and adjust exposure and background
- **Histogram:** see how an image's brightness spreads from shadows to HDR highlights.
  Dashed lines mark SDR white (203 nits) and each stop above it, a solid line the peak declared in its metadata.
- **Exposure adjustment:** brighten or darken an image to inspect highlights and shadows
- **Selectable backgrounds:** assess contrast, edges, and transparency on different backgrounds
- **Display diagnostics:** show a test pattern and runtime/display information

## Installation

Download the [latest version](https://github.com/andrinbr/xl-view/releases/latest)
and pick the file for your computer from the table at the top of that page.

### Linux

Make the AppImage executable and run it. Replace `FILENAME.AppImage` with the
name of the file you downloaded:

```console
chmod +x FILENAME.AppImage
./FILENAME.AppImage path/to/image.jxl
```

As an alternative to running it directly, you can integrate the AppImage into
your desktop with an AppImage manager such as
[Gear Lever](https://github.com/mijorus/gearlever). Point Gear Lever at the
downloaded file and it handles installation and the menu entry.

### macOS

Open the DMG and drag XL-View into Applications. XL-View is not notarized by
Apple, so macOS blocks it the first time. To allow it:

1. Open XL-View and click **Done** in the warning.
2. Open **System Settings > Privacy & Security** and scroll down to **Security**.
3. Click **Open Anyway** next to the message about XL-View and confirm.

### Windows

Download either the installer or the portable ZIP. The installer sets up
XL-View for the current user. The portable ZIP can be extracted anywhere and
run without installation.
The Windows binaries are currently unsigned, so Windows may show a SmartScreen
warning when they are first run.

### Building from source

The required Rust compiler is configured in
[rust-toolchain.toml](rust-toolchain.toml).

```console
git clone https://github.com/andrinbr/xl-view.git
cd xl-view
cargo build --release --locked
./target/release/xl-view path/to/image.jxl
```

Or install it into your Cargo bin directory:

```console
cargo install --locked --path .
```

To build release packages yourself, follow the instructions for the
[AppImage](packaging/linux/appimage/README.md), the
[macOS package](packaging/macos/README.md), or the
[Windows packages](packaging/windows/README.md).

## Requirements

- **A compatible graphics backend:** XL-View uses Vulkan on Linux, DirectX 12
  on Windows, and Metal on macOS.
- **A native Wayland session on Linux:** there is no X11 fallback. HDR output
  additionally requires compositor HDR and Wayland color-management support.
- **HDR support:** an HDR-capable display and compatible display environment
  are required for the full experience. SDR displays still work, but HDR images
  are tone-mapped down to SDR.

## Usage

```text
Usage: xl-view [OPTIONS] [IMAGE]

Arguments:
  [IMAGE]  Image to open

Options:
      --diagnostics              Show a test pattern and print runtime/display diagnostics
      --output <OUTPUT>          Select the display output encoding [default: auto] [possible values: auto, pq, sdr]
      --background <BACKGROUND>  Select the background used outside and behind transparent image pixels [default: black] [possible values: black, middle-gray, white, checkerboard]
      --toolbar <TOOLBAR>        Select whether the toolbar hides when idle, stays pinned or stays hidden [default: auto] [possible values: auto, pinned, hidden]
      --cache <MIB>              Decoded-image cache budget in MiB, shared by all windows [default: 25% of system RAM, at least 2048, a value of 0 disables the cache]
      --gpu-memory <MIB>         Maximum GPU image memory per window in MiB [default: 1024]
  -h, --help                     Print help
  -V, --version                  Print version
```

Open an image by passing it on the command line, dropping a supported image onto the window, or pressing `O` / `Ctrl+O` to use the file picker. With no image
argument, the viewer shows a welcome screen. Use `--diagnostics` to display
the color-bar test pattern instead.

By default, the viewer uses HDR output when the display supports it and sRGB
otherwise. Use `--output pq` or `--output sdr` to require a mode,
`--background` to change what shows behind transparent pixels, `--toolbar` to
pin or hide the toolbar, and `--cache` / `--gpu-memory` to tune memory use.

## Controls

### Keyboard

| Key | Action |
| --- | --- |
| `O` / `Ctrl+O` | Open an image |
| `F` | Fit image to window |
| `1` / Numpad `1` | 1:1 (one image pixel per logical pixel) |
| `+` / `=` / Numpad `+` | Zoom in |
| `-` / Numpad `-` | Zoom out |
| `W` `A` `S` `D` | Pan up / left / down / right |
| `←` / `→` | Previous / next image in folder |
| `[` / `]` | Decrease / increase exposure |
| `R` | Reset view and exposure |
| `B` | Cycle background (black, middle gray, white, checkerboard) |
| `I` | Toggle the info sidebar |
| `T` | Cycle toolbar (auto-hide, pinned, hidden) |
| `F11` / `Enter` | Toggle fullscreen |
| `Esc` | Leave fullscreen |
| `N` / `Ctrl+N` | New window |
| `Q` / `Ctrl+W` | Close window |

On macOS, `Cmd` works like `Ctrl`.

### Mouse and touchpad

| Input | Action |
| --- | --- |
| Left-drag | Pan |
| Scroll wheel | Zoom in / out |
| Two-finger scroll | Pan |
| Pinch | Zoom in / out |
| Primary double-click | Toggle fullscreen |

## Supported image formats

| Format | Encodings |
| --- | --- |
| JPEG XL (`.jxl`) | SDR, PQ, HLG, CMYK, gain maps, linear RGB (including scRGB) |
| PNG (`.png`) | SDR, PQ, HLG |
| JPEG (`.jpg`, `.jpeg`) | SDR, CMYK, gain maps (Ultra HDR, ISO 21496-1) |
| TIFF (`.tif`, `.tiff`) | SDR, CMYK, linear RGB (floating point) |
| OpenEXR (`.exr`) | Linear RGB (floating point) |

## Troubleshooting

- **No HDR or washed-out colors:** make sure HDR is enabled in your display
  environment and that your display actually supports it.
- **Check the display details:** press `I` to inspect the selected output and
  image information, or run `xl-view --diagnostics` for a detailed report.
- **Wrong output selected:** use `--output pq` or `--output sdr` to override
  automatic selection. If PQ output is unavailable, XL-View reports why.
- **It won't start:** update the graphics driver. On Linux, also make sure you
  are in a native Wayland session and that a Vulkan driver is installed.
- **More detail:** set `RUST_LOG=xl_view=debug` for debug logging to stderr.

## Architecture

XL-View works like this (simplified):

1. **Decode:** An image file is read on a background worker so the window stays
   responsive, even for very large images.
2. **Store:** Each image is converted once into a single high-precision
   (16-bit-per-channel) buffer that the rest of the app draws from.
3. **Cache:** Recently viewed images are cached, and adjacent images are
   preloaded when the cache budget allows, reducing delays when browsing.
4. **Draw:** The GPU displays the image while a higher-quality CPU resize
   produces a sharp result once you stop panning.
5. **Display:** The image is prepared for the active display and shown in HDR
   or SDR as appropriate.

## Contributing

Feedback and questions are welcome in
[GitHub Discussions](https://github.com/andrinbr/xl-view/discussions), and bug
reports belong in [Issues](https://github.com/andrinbr/xl-view/issues). This is
a small open-source project, so please keep reports focused and include your
operating system, display environment, GPU/driver, and `--diagnostics` output
where relevant.

## Privacy Policy

XL-View works offline and doesn't send telemetry or personal data to its
developers or third parties.

XL-View reads images and their metadata locally. It doesn't modify, move, or
delete your images. You can view image metadata in the info sidebar.
XL-View relies on your operating system's security and access controls to
protect local data.

To speed up browsing, XL-View caches images in memory and may preload other
supported images in the same folder. [Disabling the cache](#usage) also
turns off automatic preloading.

XL-View doesn't create its own log files. Its log and diagnostic output may
contain file paths and system information. Depending on how XL-View is started,
your system may record that output. Review the output before sharing it and
remove any private information.

Your operating system and the app store you use may collect data, such as
installation statistics and crash reports, under their own privacy policies and
settings.

## Disclaimer

XL-View is free of charge and, to the extent permitted by applicable law,
provided "as is", without any warranty. There's no guarantee that it works
correctly, suits your purpose, or doesn't infringe anyone's rights. Use it at
your own risk. To the extent permitted by applicable law, the authors and
contributors are not liable for any damage or loss caused by using it or being
unable to use it, including lost data, damage to hardware or software, and
financial loss. Nothing in this notice limits any liability that cannot be
limited by law, such as liability for intent or gross negligence.

- **Accuracy:** what you see depends on your display, operating system,
  graphics drivers, and settings. Don't rely on XL-View alone for
  color-critical or professional work.
- **Brightness:** HDR images and the test pattern can be very bright on HDR
  displays. Lower the exposure or display brightness if this is uncomfortable.
- **Resources:** very large images can use a lot of memory and graphics
  resources and may slow down your computer.
- **Untrusted files:** opening files from unknown sources carries some risk.
  Only open images you trust. XL-View may automatically preload other
  supported images in the same folder.

**Trademarks:** Linux is a registered trademark of Linus Torvalds. Windows and
DirectX are trademarks of the Microsoft group of companies. macOS and Metal are
trademarks of Apple Inc. Vulkan is a registered trademark of The Khronos Group
Inc. XL-View is an independent project and is not affiliated with or endorsed
by these trademark owners.

## License

Copyright information is available in [COPYRIGHT](COPYRIGHT). XL-View is
licensed under GPL-3.0-only, see [LICENSE](LICENSE). License information for
Rust dependencies and the bundled third-party assets is available in
[THIRD-PARTY-LICENSES.html](docs/legal/THIRD-PARTY-LICENSES.html).
