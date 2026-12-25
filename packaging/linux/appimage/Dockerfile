# Source: rust:1.100-bookworm
FROM rust@sha256:e8e9a26557403bec5a37ba8b0c3f57ec0992f984ade7dee820071ab418a86b85

# Pin two unreleased changes: AppRun permissions that let non-owners execute it,
# and desktop entry and icon names taken from the identifier.
# https://github.com/crabnebula-dev/cargo-packager/issues/492
# https://github.com/crabnebula-dev/cargo-packager/pull/555
# Switch back to a release once it includes both.
ARG CARGO_PACKAGER_REV=41b3d5d1d5528a7dffa7e2b772a999ff7dbb1292

# Install AppImage build dependencies and prepare the unprivileged build user.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        appstream \
        binutils \
        ca-certificates \
        curl \
        desktop-file-utils \
        file \
        zsync \
    && rm -rf /var/lib/apt/lists/* \
    && cargo install cargo-packager \
        --git https://github.com/crabnebula-dev/cargo-packager \
        --rev "${CARGO_PACKAGER_REV}" --locked \
    && rm -rf /usr/local/cargo/registry \
    && useradd --create-home --uid 1000 --user-group appimage \
    && mkdir -p /work \
    && chown appimage:appimage /work

COPY --chmod=0755 build-appimage.sh /usr/local/bin/build-appimage

WORKDIR /work

# Configure user and Cargo paths.
ENV HOME=/home/appimage
ENV CARGO_HOME=/home/appimage/.cargo
ENV CARGO_TARGET_DIR=/work/target/appimage-container

# Run builds without root privileges.
USER appimage

ENTRYPOINT ["/usr/local/bin/build-appimage"]
