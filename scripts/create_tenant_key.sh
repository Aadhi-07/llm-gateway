#!/usr/bin/env bash
set -euo pipefail

# Create (or reuse) a tenant and issue a new per-tenant API key via the Admin API.
# Usage: ADMIN_API_KEY=... ./scripts/create_tenant_key.sh <tenant_name> [label]

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: ADMIN_API_KEY=<secret> $0 <tenant_name> [label]" >&2
  exit 1
fi

if [[ -z "${ADMIN_API_KEY:-}" ]]; then
  echo "Error: ADMIN_API_KEY must be set in the environment." >&2
  exit 1
fi

TENANT_NAME="$1"
KEY_LABEL="${2:-default}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"

create_payload="$(python3 -c 'import json,sys; print(json.dumps({"name": sys.argv[1]}))' "$TENANT_NAME")"
tmp_body="$(mktemp)"
trap 'rm -f "$tmp_body"' EXIT

status_code="$(curl -sS -o "$tmp_body" -w "%{http_code}" \
  -X POST "${BASE_URL}/admin/tenants" \
  -H "Authorization: Bearer ${ADMIN_API_KEY}" \
  -H "Content-Type: application/json" \
  -d "$create_payload")"

if [[ "$status_code" == "201" ]]; then
  tenant_id="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$tmp_body")"
elif [[ "$status_code" == "409" ]]; then
  tenants_json="$(curl -fsS "${BASE_URL}/admin/tenants" -H "Authorization: Bearer ${ADMIN_API_KEY}")"
  tenant_id="$(python3 -c '
import json, sys
items = json.loads(sys.argv[1])
name = sys.argv[2]
match = next((t["id"] for t in items if t["name"] == name), None)
if not match:
    sys.exit(1)
print(match)
' "$tenants_json" "$TENANT_NAME")"
else
  echo "Error creating tenant (HTTP $status_code): $(cat "$tmp_body")" >&2
  exit 1
fi

key_payload="$(python3 -c 'import json,sys; print(json.dumps({"label": sys.argv[1]}))' "$KEY_LABEL")"
curl -fsS -X POST "${BASE_URL}/admin/tenants/${tenant_id}/keys" \
  -H "Authorization: Bearer ${ADMIN_API_KEY}" \
  -H "Content-Type: application/json" \
  -d "$key_payload"
echo ""
