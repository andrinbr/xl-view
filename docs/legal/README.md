# Checking licenses and generating notices

Run these commands from the repository root.

## Install the tools

```console
cargo install --locked cargo-deny
cargo install --locked cargo-about@0.9.3 --features="cli"
```

Use the cargo-about version pinned in `.github/workflows/ci.yml`. Other
versions can produce different notices, which fails the CI check.

## Check dependency licenses

```console
cargo deny --locked check licenses sources
```

This checks the locked dependency graph against `deny.toml`. A successful run
ends with:

```text
licenses ok, sources ok
```

If the check rejects a dependency, inspect that exact package version and its
license before changing the policy. Keep `deny.toml` and `about.toml` aligned,
and prefer a package-specific exception over allowing an unusual license for
every dependency.

## Generate the notices

```console
cargo about generate --workspace --locked --fail \
  --output-file docs/legal/THIRD-PARTY-LICENSES.html docs/legal/about.hbs
```

Review and commit the updated `docs/legal/THIRD-PARTY-LICENSES.html`. Run this
command after changing `Cargo.toml` or `Cargo.lock`. The CI checks that the
committed file is current.

Cargo tools only inspect Rust packages. The notices for bundled fonts, icons,
and other assets are written directly into `about.hbs`. Update them there when
an asset changes, then regenerate the notices.
