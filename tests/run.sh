#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
LIGHT=(tests/prices tests/news tests/models/volcast tests/models/rangecast
       tests/fusion/test_stocksense.py tests/fusion/test_stocksense_news.py tests/fusion/test_news_contract.py
       tests/fusion/test_news_snapshot.py tests/test_architecture.py tests/test_live_schedule.py tests/test_paths.py
       tests/test_guardrails.py)
.venv/bin/python -m pytest -q "$@" "${LIGHT[@]}"; a=$?
.venv_mmf/bin/python -m pytest -q "$@" tests "${LIGHT[@]/#/--ignore=}"; b=$?
exit $(( a || b ))
