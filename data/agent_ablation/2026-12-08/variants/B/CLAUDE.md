# AI_Core

Vietnamese stock research (HOSE) feeding the StockSenseVN web app (`../StockSenseVN`, PostgreSQL). What runs live, and
the data contract the web depends on: `docs/runtime.md`. Tests: `tests/run.sh` (two venvs; Postgres tests run only when
`STOCKSENSE_TEST_DATABASE_URL` is set).

Never, without the owner:
- rerun or vary a single-use research run: the mmf holdout (`docs/mmf_thu_nghiem.md`), R9, R11-R16. Their reports in
  `docs/reports/` are final.
- touch the shadow worktree `../AI_Core-r13`, the crontab, or `.env` (`STOCKSENSE_DATABASE_URL`: the live web database;
  unset = every push skips). Merging is deploying.
- install into `.venv`/`.venv_mmf`. vnstock 6 lives only in `~/.venv_6x`; it cannot share a venv with vnstock 4 (`.venv`).

Live facts the code does not show:
- The web reads `rangecast-v2` (31 symbols, 23 on the web; fewer than 28/31 symbols = nobody gets a row). The web API
  is pinned by `FORECAST_MODEL_VERSION` on its start command; the way back is in
  `docs/reports/rangecast31_release_readiness.md`.
- Price levels 20/50/80 (R16) pass only pooled over 6 folds; the web must present them as long-run shares.
- The vendor may cut off vnstock 4 (price sync, source kbs); then move the sync to `~/.venv_6x` (source tcbs).
- TCBS keeps about one month of flow data: `data/tcbs/supply_demand.parquet` only grows if its cron runs every session.
