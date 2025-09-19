#!/usr/bin/env bash
set -euo pipefail

# Load API keys if present (no echo of secrets)
[ -f ./api_keys.env ] && source ./api_keys.env

# Move to repo root if invoked elsewhere
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"

# Strict: always use dedicated env (not base)
exec conda run -n synmax-data-agent-cpu python -m src.news_search.canonical_news_search \
  --since 2022-01-01 \
  --max-workers 16 \
  --max-per-query 6 \
  --max-per-entity 20 "$@"


