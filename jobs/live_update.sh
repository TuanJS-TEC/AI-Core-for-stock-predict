#!/usr/bin/env bash

set -u
cd "$(dirname "$0")/.."
export TZ=Asia/Ho_Chi_Minh

now() {
    if [ -n "${LIVE_CLOCK:-}" ]; then
        date -d "$LIVE_CLOCK" "$@"
    else
        date "$@"
    fi
}

if [ -z "${LIVE_DRY:-}" ]; then
    exec 9>data/news/live.lock

    flock -n 9 || {
        echo "$(now -Is) previous run still going, skip"
        exit 0
    }
fi

[ -f .env ] && export STOCKSENSE_DATABASE_URL="$(sed -n 's/^STOCKSENSE_DATABASE_URL=//p' .env)"
[ -f .env ] && export RANGECAST_STATE="$(sed -n 's/^RANGECAST_STATE=//p' .env)"

CLI=".venv/bin/python -m ai_core.news.cli -v"

dry() {
    [ -n "${LIVE_DRY:-}" ] && echo "$1"
}

say() {
    echo "$(now -Is) live_update: $2"
    logger -t live_update -p "user.$1" -- "$2"
}

fails=0

step() {
    local name=$1 out rc
    shift
    out=$(mktemp)
    "$@" 2>&1 | tee "$out"
    rc=${PIPESTATUS[0]}
    last=$(tr '\r' '\n' <"$out" | grep -v '^$' | tail -n 2 | tr '\n' '|')
    rm -f "$out"
    if [ "$rc" = 0 ]; then
        say info "OK   $name | $last"
    else
        fails=$((fails + 1))
        say err "FAIL $name rc=$rc | $last"
    fi
    return "$rc"
}

hm=$((10#$(now +%H%M)))

full=0
[ $((10#$(now +%M) % 15)) -lt 2 ] && full=1

day=0
[ "$hm" -ge 700 ] && [ "$hm" -lt 2200 ] && day=1

[ "$full" = 0 ] && [ "$day" = 0 ] && exit 0

weekday=0
[ "$(now +%u)" -le 5 ] && weekday=1

[ -n "${LIVE_DRY:-}" ] || {
    say info "=== start"
    trap 'say info "=== done, $fails step(s) failed"' EXIT
}

dry collect || for s in cafef vietstock hose; do
    step "collect $s" $CLI collect "$s" \
        "$(now -d "${LIVE_CLOCK:-now} yesterday" +%F)" \
        "$(now +%F)"
done

dry process || {
    step "process baseline" $CLI process \
        --model baseline:data/news/models/baseline.joblib \
        --abstain-entropy 0.888 

    step "process phobert" $CLI process \
        --model phobert:data/news/models/phobert-v1 \
        --abstain-entropy 0.571
}

dry news-push || \
    step "push news -> db" .venv/bin/python -m ai_core.fusion.stocksense_news

[ "$full" = 1 ] || exit 0

if [ "$weekday" = 1 ] && [ "$hm" -ge 1500 ] && [ "$hm" -le 1600 ]; then

    dry rangecast || \
        step "rangecast predict" .venv/bin/python -m ai_core.models.rangecast.rangecast predict

    dry news-snapshot || \
        step "news snapshot" .venv/bin/python -m ai_core.fusion.news_snapshot

    dry forecast-push || \
        step "push forecast -> db" .venv/bin/python -m ai_core.fusion.stocksense

fi