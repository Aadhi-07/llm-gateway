#!/usr/bin/env bash
set -euo pipefail

# Back up the Postgres database into ./backups (git-ignored).
#
# IMPORTANT: Free InstaBox machines can lose local disk/volume state at any time.
# Copy backups off-machine regularly if you need to retain tenants, keys, or usage logs.

BACKUP_DIR="${BACKUP_DIR:-./backups}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.yml}"
PG_USER="${POSTGRES_USER:-gateway}"
PG_DB="${POSTGRES_DB:-gateway}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_FILE="${BACKUP_DIR}/gateway_${TIMESTAMP}.sql.gz"

mkdir -p "$BACKUP_DIR"

if [[ -n "${PG_DUMP_URL:-}" ]]; then
  # Direct pg_dump mode when running outside Compose (pass PG_DUMP_URL=postgresql://...).
  pg_dump "$PG_DUMP_URL" | gzip -c > "$OUT_FILE"
else
  docker compose -f "$COMPOSE_FILE" exec -T postgres \
    pg_dump -U "$PG_USER" -d "$PG_DB" --no-owner --no-acl | gzip -c > "$OUT_FILE"
fi

echo "Backup written to ${OUT_FILE}"
