#!/usr/bin/env sh
# One-command install of the MLPilot Hub on a Linux server with Docker.
#
#   curl -fsSLO https://raw.githubusercontent.com/DataSpoof/dataspoof-mlpilot/main/deploy/install/install.sh  (or copy it)
#   sudo sh install.sh --domain mlpilot.company.local                  # LAN: Caddy's own certificate authority
#   sudo sh install.sh --domain mlpilot.company.in --email it@company.in   # public name: Let's Encrypt
#   sudo sh install.sh --offline ./mlpilot-offline-2.5.0               # no internet: images from the offline bundle
#
# It writes /opt/mlpilot/.env with fresh secrets (database password, encryption key), starts Postgres, the Hub
# (production profile), Caddy and the nightly backup, waits until the Hub is ready, and creates the first admin.
# The admin token is saved to /opt/mlpilot/admin-token.txt (root only), never printed. Re-running it keeps the
# existing secrets and upgrades in place (schema migrations run on start, with a backup first).
set -eu

DIR=/opt/mlpilot
DOMAIN=""
EMAIL=""
OFFLINE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --domain) DOMAIN="$2"; shift 2 ;;
    --email) EMAIL="$2"; shift 2 ;;
    --offline) OFFLINE="$2"; shift 2 ;;
    --dir) DIR="$2"; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "run as root (sudo), it writes $DIR and starts containers"
command -v docker >/dev/null 2>&1 || die "Docker isn't installed: https://docs.docker.com/engine/install/"
docker compose version >/dev/null 2>&1 || die "Docker Compose v2 is needed (docker compose ...)"
command -v openssl >/dev/null 2>&1 || die "openssl is needed to generate secrets"

HERE=$(cd "$(dirname "$0")" && pwd)
SRC=""
for c in "$OFFLINE" "$HERE/../production" "$HERE"; do
  [ -n "$c" ] && [ -f "$c/docker-compose.yml" ] && SRC="$c" && break
done
[ -n "$SRC" ] || die "can't find docker-compose.yml next to the installer (or in --offline DIR)"

mkdir -p "$DIR/backups"
chmod 700 "$DIR"
cp "$SRC/docker-compose.yml" "$SRC/Caddyfile" "$DIR/"
[ -f "$SRC/.env.example" ] && cp "$SRC/.env.example" "$DIR/.env.example"

if [ -n "$OFFLINE" ]; then
  say "Checking and loading images from $OFFLINE"
  (cd "$OFFLINE" && sha256sum -c SHA256SUMS) || die "the offline bundle failed its checksum check"
  for f in "$OFFLINE"/images/*.tar.gz; do gunzip -c "$f" | docker load; done
fi

ENV="$DIR/.env"
if [ ! -f "$ENV" ]; then
  [ -n "$DOMAIN" ] || die "first install: pass --domain (the name users will open, e.g. mlpilot.company.local)"
  say "Writing $ENV with new secrets"
  umask 077
  KEY=$(openssl rand -base64 32 | tr '+/' '-_' | tr -d '=\n')
  PW=$(openssl rand -hex 24)
  {
    echo "MLPILOT_DOMAIN=$DOMAIN"
    echo "TLS_MODE=${EMAIL:-internal}"
    echo "HUB_DB_PASSWORD=$PW"
    echo "HUB_ENCRYPTION_KEY=$KEY"
    [ -f "$SRC/.env.example" ] && grep -E '^(HUB_IMAGE|BACKUP_HOUR|BACKUP_KEEP)=' "$SRC/.env.example" || true
  } > "$ENV"
  umask 022
  say "Back up $ENV somewhere safe: without HUB_ENCRYPTION_KEY the stored data can't be read"
else
  say "Keeping the existing $ENV (upgrade)"
fi

cd "$DIR"
[ -n "$OFFLINE" ] || { say "Pulling images"; docker compose pull; }
say "Starting MLPilot"
docker compose up -d

say "Waiting for the Hub to be ready"
i=0
until docker compose exec -T hub python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/readyz').status==200 else 1)" >/dev/null 2>&1; do
  i=$((i+1)); [ $i -gt 90 ] && { docker compose logs --tail 50 hub; die "the Hub didn't become ready (logs above)"; }
  sleep 2
done

if [ ! -f "$DIR/admin-token.txt" ]; then
  say "Creating the first admin"
  umask 077
  docker compose exec -T hub mlpilot hub create-admin --name admin > "$DIR/admin-token.txt"
  umask 022
fi

. "$ENV"
say "Done. Open https://$MLPILOT_DOMAIN and sign in with the token in $DIR/admin-token.txt"
say "Then: Settings -> set up the second factor, install your licence, add people (or connect your directory)."
[ "${TLS_MODE:-internal}" = "internal" ] && say "LAN certificate: install Caddy's root (docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt .) on users' machines"
