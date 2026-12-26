#!/usr/bin/env bash
# Build a self-contained release tarball with checksums.
set -euo pipefail

VERSION="${1:-0.1.0}"
TARGET="${2:-$(rustc -vV | sed -n 's/^host: //p')}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

NAME="coyote-vla-${VERSION}-${TARGET}"
STAGE="dist/${NAME}"

rm -rf "$STAGE" "dist/${NAME}.tar.gz" "dist/${NAME}.tar.gz.sha256"
mkdir -p "$STAGE/cy" "$STAGE/film/fonts" "$STAGE/bin" "$STAGE/docs"

install -m 0755 target/release/coyote-vla target/release/render-vla "$STAGE/bin/"
install -m 0644 cy/vla_policy.cy cy/vla_policy_weights.safetensors "$STAGE/cy/"
install -m 0644 film/fonts/*.bin.gz "$STAGE/film/fonts/"
install -m 0644 README.md PROP_LICENSE.txt THIRD_PARTY_NOTICES.md LIMITS.md SECURITY.md "$STAGE/"
install -m 0644 docs/PRODUCTION.md docs/RESEARCH.md "$STAGE/docs/"

(
  cd "$STAGE"
  shasum -a 256 bin/coyote-vla bin/render-vla cy/vla_policy.cy \
    cy/vla_policy_weights.safetensors film/fonts/*.bin.gz \
    README.md PROP_LICENSE.txt THIRD_PARTY_NOTICES.md LIMITS.md SECURITY.md \
    docs/PRODUCTION.md docs/RESEARCH.md \
    > SHA256SUMS
)

COPYFILE_DISABLE=1 tar -czf "dist/${NAME}.tar.gz" -C dist "$NAME"
( cd dist && shasum -a 256 "${NAME}.tar.gz" > "${NAME}.tar.gz.sha256" )
rm -rf "$STAGE"

echo "PACKAGED dist/${NAME}.tar.gz"
