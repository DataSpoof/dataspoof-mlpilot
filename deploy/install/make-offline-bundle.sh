#!/usr/bin/env sh
# Build an offline install bundle (for servers with no internet), on a machine that has it:
#   sh deploy/install/make-offline-bundle.sh 2.5.0
# Output: mlpilot-offline-<version>/ with the container images, the compose stack, the installer, a Python
# wheelhouse (for `pip install --no-index --find-links wheels dataspoof-mlpilot[server]`) and SHA256SUMS.
# Copy the folder (or its .tar.gz) to the server and run:  sudo sh install.sh --offline .
set -eu
VERSION="${1:-2.5.0}"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT="mlpilot-offline-$VERSION"
HUB_IMAGE="${HUB_IMAGE:-ghcr.io/dataspoof/mlpilot-hub:$VERSION}"
IMAGES="$HUB_IMAGE postgres:16-alpine caddy:2-alpine"

rm -rf "$OUT"; mkdir -p "$OUT/images" "$OUT/wheels"
if ! docker image inspect "$HUB_IMAGE" >/dev/null 2>&1; then
  docker pull "$HUB_IMAGE" 2>/dev/null || docker build -f "$ROOT/deploy/hub/Dockerfile" -t "$HUB_IMAGE" "$ROOT"
fi
for img in $IMAGES; do
  docker image inspect "$img" >/dev/null 2>&1 || docker pull "$img"
  name=$(echo "$img" | tr '/:' '__')
  docker save "$img" | gzip -9 > "$OUT/images/$name.tar.gz"
done
cp "$ROOT/deploy/production/docker-compose.yml" "$ROOT/deploy/production/Caddyfile" "$ROOT/deploy/production/.env.example" "$OUT/"
cp "$ROOT/deploy/install/install.sh" "$OUT/"
sed -i.bak "s#^HUB_IMAGE=.*#HUB_IMAGE=$HUB_IMAGE#" "$OUT/.env.example" && rm -f "$OUT/.env.example.bak"
python -m pip download --dest "$OUT/wheels" "dataspoof-mlpilot[server]==$VERSION" || echo "(wheelhouse skipped: dataspoof-mlpilot $VERSION isn't on PyPI yet)"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -czf "$OUT.tar.gz" "$OUT"
echo "Bundle: $OUT.tar.gz ($(du -h "$OUT.tar.gz" | cut -f1))"
