# Third-party notices

`coyote-vla` includes source snapshots from other repositories owned by the same copyright holder. The original trees were not modified. Copies inside this repo were adjusted only for the in-repo build layout.

## coyote

- Source: `https://github.com/savageAZfck/coyote`
- Commit: `4e889b8fb6fcf657e27dcdd864d79446d631b894`
- Location: `vendor/coyote`
- License: MIT. Full text: `vendor/coyote/LICENSE`.
- Local changes: removed the binary target, set `crate-type = ["rlib"]`, and pointed `mil_infer` to the vendored copy under `vendor/mil_spec`.

## mil_spec

- Source: `https://github.com/savageAZfck/mil_spec`
- Commit: `6afdc02c5e5d789a0b9e0a1458ef60749ba5caf4`
- Location: `vendor/mil_spec` (`mil_spec`, `mil_compile`, `mil_infer`)
- License: MIT OR Apache-2.0. Full texts: `vendor/mil_spec/LICENSE-MIT` and `vendor/mil_spec/LICENSE-APACHE`.
- Local changes: trimmed the workspace member list to the vendored crates, removed dev-dependencies and examples/tests, and kept only source and runtime assets.

## coyote-apple

- Source: `https://github.com/savageAZfck/coyote-apple`
- Commit: `6662af6f8c40d016ffc29d535b4896a7d8dc06e7`
- Location: `third_party/coyote-apple` (`alloc_count.rs`, `gpu_emit.rs`, `gpu_rt.rs`)
- License: source-available proprietary. Full text: `third_party/coyote-apple/LICENSE`.
- Local changes: none to the copied source files.

## csp

- Source: `https://github.com/savageAZfck/csp`
- Commit: `44de315c373975e498c1dc8f83edea9a536858e5`
- Location: `third_party/csp/film/gfx.rs` and `film/fonts/*.bin.gz`
- License: source-available proprietary. Full text: `third_party/csp/PROP_LICENSE.txt`.
- Local changes: the font atlas files are stored gzip-compressed as `.bin.gz`; the renderer decompresses them at runtime. The `gfx.rs` source is copied unchanged.

## Rust dependencies

All other crates are downloaded from crates.io and pinned by `Cargo.lock`. Their licenses apply. Run `cargo tree` or inspect the package metadata for details.
