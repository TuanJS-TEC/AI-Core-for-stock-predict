#!/usr/bin/env bash
# Run under data/news/live.lock. Database first (the API reloads as soon as its files change), then web, then AI_Core.
set -euo pipefail
LIVE="/home/administrator/TLS/tuanhm@linux/AI_Core"; M="$LIVE/../StockSenseVN"; OUT="$LIVE/data/deploy/2026-11-26-news-status"
export PATH="$HOME/.nvm/versions/node/v22.23.5/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
URL="$(sed -n 's/^STOCKSENSE_DATABASE_URL=//p' "$LIVE/.env")"
date '+%T lock held'
git -C "$M" apply --check "$OUT/web.patch"; git -C "$LIVE" apply --check "$OUT/ai_core.patch"
git -C "$M" apply --include=db/migrations/027_news_status.sql "$OUT/web.patch"
(cd "$M" && DATABASE_URL="$URL" node db/migrate.js | grep -v '^Already')
git -C "$M" apply --exclude=db/migrations/027_news_status.sql "$OUT/web.patch"; echo "web code applied"
git -C "$LIVE" apply "$OUT/ai_core.patch"; echo "ai_core code applied"
cd "$LIVE"; export STOCKSENSE_DATABASE_URL="$URL"
.venv/bin/python -m ai_core.fusion.stocksense_news     # same steps as the cron: marks news_tracked, pushes news
.venv/bin/python -m ai_core.fusion.stocksense          # idempotent: stored rows are never changed
date '+%T done'
