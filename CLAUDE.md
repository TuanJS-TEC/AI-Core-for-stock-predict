# AI_Core

Vietnamese stock research (HOSE): prices + news + financials → T+2/T+5 forecasts. One package, `ai_core`, installed editable in two venvs (`pip install -e .`).

```
ai_core/prices   price data layer (sync, validation, snapshots, features, labels, splits)   
ai_core/news     news → sentiment → point-in-time text features (SQLite nlp.db)             
ai_core/models   mmf (multimodal trend forecast) and volcast (volatility forecast)
ai_core/fusion   StockSenseVN push, news snapshot, Finhay sync; retired: decision board, shadow report, direction GO/NO-GO, Streamlit app
ai_core/paths.py the only module that knows where things live
jobs/            cron entry points (thin); tests/ mirrors the packages
```

**Read `docs/runtime.md` first**: what runs live (cron -> model -> SQLite -> PostgreSQL -> StockSenseVN), the three outputs
the web depends on, the news data contract, and the 2026-11-29 decision to retire volcast, the direction model and the
Streamlit board (removed from the cron by PR 3: source and data kept; the web's news snapshot comes from `fusion.news_snapshot`).

Dependencies are one-way and enforced by `tests/test_architecture.py`: `prices` and `news` never import each other; `models` import them; `fusion` sits on top. `ai_core/__init__.py`, `prices/__init__.py` and `fusion/__init__.py` stay empty (the Finhay and cross-check crons must not drag in torch).

Layout of what is not code:
```
config/     small tracked reference files: hose_holidays.csv, ext_universe.csv, companies.csv
data/       prices/ (+ snapshots/, the frozen dev data), prices_ext/, news/ (nlp.db, models, raw, tessdata…), finhay/, mmf/, global/, reference/
logs/       cron logs (sync, crosscheck, live)
requirements/  prices.txt, vnstock6.txt, news.txt
.venv       main venv (news, prices, fusion, cron);  .venv_mmf  mmf training venv (reuses .venv's packages via nlp_base.pth)
```
All code asks `ai_core/paths.py` for these locations; run everything from the repo root.

Price sync (`jobs/sync_prices.py`, cron 15:20) runs on `.venv` (vnstock 4.x, source kbs, no key or OTP needed). `sync.py` also works on `~/.venv_6x` (vnstock 6.0.0, source tcbs, needs `vnstock auth tcbs` and an unlocked keyring); the cross-check cron uses that one. vnstock 6 and 4 cannot share a venv. The vendor disabled all pre-6.0.0 builds on 2026-11-11 (rc4 stopped working then); 4.0.9 still worked that day but may be cut off, in which case move the sync back to `.venv_6x` or put the tcbs key in env/.env.

Tests (two venvs, run from the repo root; expected on `.venv` 333 passed + 37 skipped (370 passed with Postgres), on
`.venv_mmf` 280 passed + 1 skipped; the Postgres tests (the StockSenseVN bridge and the data contract of
`docs/runtime.md`) run when `STOCKSENSE_TEST_DATABASE_URL` points at a database they may create a schema in):
```
.venv/bin/python -m pytest -q tests/prices tests/news tests/models/volcast tests/models/rangecast tests/fusion/test_board.py tests/fusion/test_stocksense.py tests/fusion/test_stocksense_news.py tests/fusion/test_news_contract.py tests/fusion/test_news_snapshot.py tests/test_architecture.py tests/test_live_schedule.py tests/test_paths.py
.venv_mmf/bin/python -m pytest -q tests --ignore=tests/prices --ignore=tests/news --ignore=tests/models/volcast --ignore=tests/models/rangecast --ignore=tests/fusion/test_board.py --ignore=tests/fusion/test_stocksense.py --ignore=tests/fusion/test_stocksense_news.py --ignore=tests/fusion/test_news_contract.py --ignore=tests/fusion/test_news_snapshot.py --ignore=tests/test_architecture.py --ignore=tests/test_live_schedule.py --ignore=tests/test_paths.py
```
The mmf holdout (`ai_core.models.mmf.holdout`) is single-use: see `docs/mmf_thu_nghiem.md`. Never edit `docs/reports/mmf_lock.json`.
Corporate-event calendar (VCI, via vnstock 4 in `.venv`): `python -m ai_core.prices.events` writes `data/prices/events/<day>.parquet`; weekday 15:50 cron (installed 2026-12-03, `logs/events.log`) so forward checks have point-in-time events. R9 (HAR + events for the mag label): `docs/reports/mmf_har_ev_report.md`, run once on 2026-11-12, do not rerun variants.

rangecast (`ai_core/models/rangecast`, `.venv`, no torch): 80% price band + volatility level for T+2/T+5 from a pooled HAR
regression; `eval` (R11, run once 2026-11-13: `docs/reports/rangecast_report.md`, do not rerun variants), `train` (bundle
`data/rangecast/rangecast.joblib`, fit on `data/prices`), `predict` (SQLite `range_forecast`, rows never rewritten; cron step
in `jobs/live_update.sh`).
Price levels (`levels.py`, R16, run once 2026-12-03: `docs/reports/rangelevels_report.md`, do not rerun variants): the
closes at probability 20/50/80% ("at or below"). PASS is pooled over 6 folds only; single quarters miss by up to 14 points,
so the web must present them as long-run shares. `levels make --result <run dir>` writes `data/rangecast/levels.json` (the
switch: without it, or after a retrain, nothing changes); `stocksense.push_ranges` then fills `forecast_ranges.level_pcts`
(a StockSenseVN column, nullable; skipped while it does not exist). Deleting `levels.json` stops new levels only; pushed ones stay. Symbols outside UNIVERSE31 (guests, off while
`RANGE_GUESTS` is empty) never get levels: R16 did not check them.
**Live is `rangecast-v2` since 2026-11-28** (31 symbols in `data/prices`, the web shows 23; owner approved a 4-session shadow
instead of 10-15). R13 passed on the development region only, not an independent confirmation
(`docs/reports/rangecast31_report.md`, do not rerun). v2 needs 28/31 symbols or nobody gets a row. Switch record, log,
v1 bundle and patch: `data/deploy/2026-11-27-v2/`; the way back is in `docs/reports/rangecast31_release_readiness.md`.
The web API is pinned with `FORECAST_MODEL_VERSION=rangecast-v2`, set on its start command, not in a file.

TCBS active buy/sell share (`ai_core/fusion/tcbs_flow.py`, `~/.venv_6x`, needs a live TCBS session): the source keeps about one
month, so `data/tcbs/supply_demand.parquet` grows only by running it every session; weekday 15:45 cron (installed 2026-12-03, `logs/tcbs_flow.log`; needs a live TCBS session).
Quarterly statements with real publication dates (VCI raw endpoint, 35 quarters from 2018) sit in `data/reference/bctc_quarter_vci_*.parquet`;
loader `ai_core/models/mmf/fund_quarter.py`. R12 (quarterly instead of annual fund branch, `ai_core/models/mmf/r12.py`, tables
`data/mmf/exp/r12/r12.md`) was run once on 2026-11-14: no proven gain, do not rerun variants.

StockSenseVN (web app, sibling repo `../StockSenseVN`, Node 22 + PostgreSQL) shows our forecasts: `jobs/live_update.sh` runs
`python -m ai_core.fusion.stocksense` after `ai_core.fusion.news_snapshot`, pushing `range_forecast` (rangecast-v2 since 2026-11-28, with the rows of
`news_snapshot`) into its `market_batches`/`forecast_ranges`/`market_summary` (its migration 025). Since 2026-11-13 the web
shows the volatility level and price range instead of up/hold/down; `fusion_decision` (decision-v1-trend) is no longer pushed
(`stocksense.push` is kept, unused). The connection string is `STOCKSENSE_DATABASE_URL` in the git-ignored `.env`
at the repo root; unset means skip.
Net flows and interbank rates (`ai_core/fusion/stocksense_flows.py`, chained after the 15:40 Finhay cron, whose line exports
`STOCKSENSE_DATABASE_URL` from `.env` the way `live_update.sh` does; without it the push prints "not set, skip"): upsert the last 45
days of `data/finhay/netflows.parquet` (symbols StockSenseVN has) into its `investor_netflows` and the last 400 days of
`interbank_vn.parquet` into `interbank_rates` (its migrations 036, 037); upserts because Finhay revises recent days.
`range_forecast.sigma_pct` (the percentile `risk_level` cuts, `rangecast.sigma_percentile`) goes to `forecast_ranges.sigma_pct`
(migration 035) when that column exists; rows stored before it stay NULL.
2026-12-03: `sigma_percentile` was split out of `rangecast.risk_level` (same expression, same bands and levels), which changes
the bytes of `rangecast.py` that R13/R14/R15 lock by hash: keep the shadow worktree `../AI_Core-r13` where it is, and any rerun
of those locked runners from this checkout is refused by design.
Since 2026-11-26 (StockSenseVN migration 027, needed by this code): `push_ranges` stores `news_status` (`ok` | `unsupported`
= symbol outside `fusion.config.UNIVERSE` | `unavailable` = snapshot missing or no scored article in the 24 h before the
cutoff) and only `ok` carries news; `stocksense_news` sets `symbols.news_tracked` from `config/companies.csv`. The web API
also accepts `FORECAST_MODEL_VERSION` (unset = newest batch of any version); it is the same-day way back after a model
switch, and the model side must go back too or the web shows old dates untagged. Deploy record and patches:
`data/deploy/2026-11-26-news-status/`. Changes made on the StockSenseVN side (uncommitted there): migration 022b (023 failed
on a fresh database), per-symbol newest forecast with a stale tag in `apps/api/src/market/repository.js`, and a
"mô hình thử nghiệm" note for state 'experimental'. Its API runs on port 3100 here (3000 is taken).
