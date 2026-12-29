#!/bin/sh
# Creates .env with random local secrets. Never overwrites an existing file.
set -eu
cd "$(dirname "$0")/.."
[ -e .env ] && { echo ".env already exists"; exit 0; }
umask 077
r() { python3 -c 'import secrets; print(secrets.token_urlsafe(24))'; }
printf 'OPENROUTER_API_KEY=%s\nPOSTGRES_PASSWORD=%s\nMCP_TOKEN=%s\nSUPERVISOR_TOKEN=%s\n' "${OPENROUTER_API_KEY:-}" "$(r)" "$(r)" "$(r)" > .env
echo "Created .env. Add your OpenRouter key if OPENROUTER_API_KEY is empty."
