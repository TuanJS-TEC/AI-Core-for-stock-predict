#!/bin/bash
# The CI test suites: bash ci/test.sh pg|base|mmf|partition
# CI_VENV and CI_VENV_MMF: directories of the environments built from requirements/ci*.txt.
#   pg    PostgreSQL tests on a throwaway server; a single skip is red
#   base  prices, news, volcast, rangecast and the repo-wide checks
#   mmf   everything else
# base and mmf skip the tests whose data/ files are absent (needs_data). None of this validates a model.
set -euo pipefail
cd "$(dirname "$0")/.."

PG=(tests/fusion/test_stocksense.py tests/fusion/test_stocksense_news.py)
BASE=(tests/prices tests/news tests/models/volcast tests/models/rangecast tests/fusion/test_board.py
      tests/test_architecture.py tests/test_live_schedule.py tests/test_paths.py)
MMF=(tests)
for path in "${PG[@]}" "${BASE[@]}"; do MMF+=("--ignore=$path"); done

# The PostgreSQL fixtures run DROP SCHEMA ... CASCADE: never inherit a database address from the caller.
unset STOCKSENSE_TEST_DATABASE_URL STOCKSENSE_DATABASE_URL DATABASE_URL

pytest_in() { local venv=$1; shift; "$venv/bin/python" -m pytest -p no:cacheprovider --strict-markers "$@"; }

run_suite() {   # <name> <venv> <check_junit flags or ""> <pytest paths...>
  local name=$1 venv=$2 flags=$3
  shift 3
  mkdir -p reports
  rm -f "reports/$name.xml"   # never let an old report stand in for this run
  pytest_in "$venv" -q -rs "--junitxml=reports/$name.xml" "$@"
  python3 ci/check_junit.py "reports/$name.xml" $flags
}

case "${1:-}" in
  pg)
    : "${CI_VENV:?đặt CI_VENV}"
    source ci/pg.sh
    ci_lock
    ci_cleanup_stale
    trap 'rc=$?; ci_pg_stop || rc=1; exit "$rc"' EXIT
    ci_pg_start
    # psql reaching the right server says nothing about psycopg, which the tests use.
    "$CI_VENV/bin/python" -c '
import sys, psycopg, os
with psycopg.connect(os.environ["STOCKSENSE_TEST_DATABASE_URL"]) as c:
    db = c.execute("select current_database()").fetchone()[0]
    got = db + "|" + c.execute("show data_directory").fetchone()[0]
sys.exit(0 if got == sys.argv[1] else f"Lỗi: psycopg nối nhầm database: {got}")
' "ci_test|$CI_PG_DIR/data"
    run_suite pg "$CI_VENV" --no-skips "${PG[@]}"
    ;;
  base)
    : "${CI_VENV:?đặt CI_VENV}"
    run_suite base "$CI_VENV" "" "${BASE[@]}"
    ;;
  mmf)
    : "${CI_VENV_MMF:?đặt CI_VENV_MMF}"
    run_suite mmf "$CI_VENV_MMF" "" "${MMF[@]}"
    ;;
  partition)
    : "${CI_VENV:?đặt CI_VENV}" "${CI_VENV_MMF:?đặt CI_VENV_MMF}"
    out=reports/collect   # inside the workspace, so nothing piles up in /tmp
    mkdir -p "$out"
    pytest_in "$CI_VENV_MMF" --collect-only -q tests > "$out/all.txt"
    pytest_in "$CI_VENV" --collect-only -q "${PG[@]}" > "$out/pg.txt"
    pytest_in "$CI_VENV" --collect-only -q "${BASE[@]}" > "$out/base.txt"
    pytest_in "$CI_VENV_MMF" --collect-only -q "${MMF[@]}" > "$out/mmf.txt"
    python3 ci/check_partition.py "$out/all.txt" "$out/pg.txt" "$out/base.txt" "$out/mmf.txt"
    ;;
  *)
    echo "cách dùng: bash ci/test.sh pg|base|mmf|partition" >&2
    exit 2
    ;;
esac
