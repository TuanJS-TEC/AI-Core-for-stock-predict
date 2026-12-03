"""AI_Core results in SQLite -> StockSenseVN PostgreSQL (market_batches, forecast_ranges, market_summary).

StockSenseVN (sibling repo ../StockSenseVN) expects a Python "model worker" that only talks to it through its database
(its SDD, decisions D2/D3); its API shows the batch with the newest data_date. This module is that worker's write step.
- label: LONG -> up, AVOID -> down, NO_TRADE -> hold (the trend labels of ai_core.fusion.live).
- probabilities: hold = 1 - p_strong (volcast); p_strong is split up/down in the ratio P(up):P(down) of the direction
  model. The label is live.trend's, not necessarily the argmax of the three numbers.
- confidence is never "high": the direction model is NO-GO (docs/reports/direction_report.md). "mid" only for a hold
  whose volcast call passed its own reliability threshold ("weak"); everything else is "low". Batch state is
  "experimental": StockSenseVN's web shows a "mô hình thử nghiệm" note for it (EXPERIMENTAL_FORECAST_NOTE).
- Forecasts are immutable (StockSenseVN SDD 6.3): ON CONFLICT DO NOTHING, a rerun never changes stored numbers; a
  stored row that no longer matches fusion_decision (a later fusion.live REPLACE) is kept and counted in a warning.
  Rows that are DATA_INVALID or miss p_strong / P(up) are not pushed, so a half-built row is never frozen. A batch is
  only created when at least one forecast lands in it: an empty newest batch would blank every card in the app.
  batch_completed_at moves only when a run adds a forecast to the batch, so the app shows when forecasts were made.
- A symbol missing from the newest batch (its sync failed, or a SEAM) is not copied forward here: StockSenseVN's query
  shows that symbol's newest forecast of the last 7 days with a stale tag (SDD AC-06/28).
- The cron pushes only the last SINCE_DAYS dates, so batches an admin deleted are not recreated and a symbol enabled
  later is not back-filled into old batches.
The cron calls only push_ranges, whose news comes from ai_core.fusion.news_snapshot; `push` (fusion_decision) is not called.
Run: STOCKSENSE_DATABASE_URL=postgresql://... .venv/bin/python -m ai_core.fusion.stocksense (after ai_core.fusion.news_snapshot).
"""
import json
import os
from collections import defaultdict
from datetime import date, datetime, timedelta

import numpy as np

from ai_core.news import storage
from ai_core.trading import CLOSE_UTC
from . import config as C
from .news_snapshot import NLP_MODEL, VERSION as NEWS_VERSION
from ai_core.models.rangecast.levels import level_pcts, load_levels
from ai_core.models.rangecast.rangecast import VERSION as RANGE_VERSION, band
from ai_core.prices.config import UNIVERSE31

LABEL = {"LONG": "up", "AVOID": "down", "NO_TRADE": "hold"}
SINCE_DAYS = 10   # the cron only pushes recent dates: older batches stay as StockSenseVN keeps them
RANGE_STATES = ("experimental", "production")   # StockSenseVN shows the "mô hình thử nghiệm" note for the first


def to_forecast(row) -> dict | None:
    """One fusion_decision row (mapping) -> a StockSenseVN forecast dict, or None if it must not be pushed."""
    if row["decision"] not in LABEL or row["p_strong"] is None or row["p_up"] is None or row["p_down"] is None:
        return None
    ps, pu, pd = float(row["p_strong"]), float(row["p_up"]), float(row["p_down"])
    hold = round(1 - ps, 7)
    up = round(ps * (pu / (pu + pd) if pu + pd > 0 else 0.5), 7)
    label = LABEL[row["decision"]]
    return {"symbol": row["symbol"], "data_date": row["base_date"], "horizon": f"t{row['h']}", "label": label,
            "up": up, "hold": hold, "down": round(max(0.0, 1 - up - hold), 7),
            "confidence": "mid" if label == "hold" and row["call"] == "weak" else "low"}


def push(sq, pg, version: str = C.DECISION_VERSION, since: str | None = None) -> int:
    """Insert the forecasts of `version` (base_date >= `since`, all dates if None) that StockSenseVN does not have yet;
    returns how many rows were inserted. Stored rows whose numbers no longer match fusion_decision are kept and counted."""
    by_date = defaultdict(list)
    for r in sq.execute("SELECT * FROM fusion_decision WHERE version = ? AND (? IS NULL OR base_date >= ?)",
                        (version, since, since)):
        if (f := to_forecast(r)) is not None:
            by_date[f["data_date"]].append(f)
    inserted = differ = 0
    for day, fs in sorted(by_date.items()):
        enabled = {s for (s,) in pg.execute("SELECT symbol FROM symbols WHERE analysis_enabled AND symbol = ANY(%s)",
                                            ([f["symbol"] for f in fs],))}
        fs = [f for f in fs if f["symbol"] in enabled]
        if not fs:
            continue
        with pg.transaction():
            # The no-op DO UPDATE only makes RETURNING give the id of an existing batch; its timestamp moves below,
            # and only when this run adds a forecast to it.
            (batch,) = pg.execute(
                """INSERT INTO market_batches (data_date, batch_completed_at, model_version, state, source_status)
                   VALUES (%s, now(), %s, 'experimental', 'ai_core')
                   ON CONFLICT (data_date, model_version) DO UPDATE SET batch_completed_at = market_batches.batch_completed_at
                   RETURNING id""", (day, version)).fetchone()
            added = 0
            for f in fs:
                key = (batch, f["symbol"], f["horizon"])
                if pg.execute(
                        """INSERT INTO forecasts (batch_id, symbol, horizon, label, probability_up, probability_hold,
                                                  probability_down, confidence)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (batch_id, symbol, horizon) DO NOTHING""",
                        (*key, f["label"], f["up"], f["hold"], f["down"], f["confidence"])).rowcount:
                    added += 1
                    continue
                old = pg.execute("""SELECT label, probability_up, probability_hold, probability_down FROM forecasts
                                    WHERE batch_id = %s AND symbol = %s AND horizon = %s""", key).fetchone()
                differ += old[0] != f["label"] or any(abs(float(o) - f[k]) > 1e-6 for o, k in zip(old[1:], ("up", "hold", "down")))
            if added:
                pg.execute("UPDATE market_batches SET batch_completed_at = now() WHERE id = %s", (batch,))
            inserted += added
            # Label shares on the overview count T+5 labels, as StockSenseVN's own mocks/market.js does. Breadth columns
            # are only its fallback when the price board is empty, so they stay 0.
            pg.execute("""INSERT INTO market_summary (batch_id, advances, nochanges, declines, labels_up, labels_hold, labels_down)
                          SELECT %(b)s, 0, 0, 0, count(*) FILTER (WHERE label = 'up'), count(*) FILTER (WHERE label = 'hold'),
                                 count(*) FILTER (WHERE label = 'down')
                          FROM forecasts WHERE batch_id = %(b)s AND horizon = 't5'
                          ON CONFLICT (batch_id) DO UPDATE SET labels_up = EXCLUDED.labels_up,
                            labels_hold = EXCLUDED.labels_hold, labels_down = EXCLUDED.labels_down""", {"b": batch})
    if differ:
        print(f"stocksense: WARNING {differ} stored forecasts differ from fusion_decision ({version}); "
              "kept as stored, forecasts are immutable")
    return inserted


COVERAGE = 0.8      # the band is the central 80% (rangecast.Q)
# Longest quiet spell of the news pipeline before its snapshots stop being trusted. In the 30 days to 2026-11-26 the gaps
# between scored articles stayed under 23 h, apart from one 47 h outage.
# ponytail: one global heartbeat, so a single failing source goes unnoticed; use per-source collector health if that matters
NEWS_IDLE_H = 24


def news_context(sq, r) -> tuple:
    """(news_status, has_news, sentiment_24h, risk_flags) for one range row joined to its snapshot (has_news is NULL
    without one). Only "ok" carries news: "unsupported" = no snapshot is built for the symbol (config.UNIVERSE);
    "unavailable" = it is built but is missing, or the pipeline scored nothing in the NEWS_IDLE_H hours before the cutoff,
    so "no news" would not be a finding."""
    if r["has_news"] is None:
        return ("unavailable" if r["symbol"] in C.UNIVERSE else "unsupported"), False, None, []
    cutoff = datetime.combine(date.fromisoformat(r["base_date"]), CLOSE_UTC)
    window = [(cutoff - d).strftime("%Y-%m-%dT%H:%M:%SZ") for d in (timedelta(hours=NEWS_IDLE_H), timedelta(0))]
    if not sq.execute("SELECT 1 FROM article_company_result WHERE nlp_model_version = ? AND processed_at BETWEEN ? AND ? LIMIT 1",
                      (NLP_MODEL, *window)).fetchone():
        return "unavailable", False, None, []
    return "ok", bool(r["has_news"]), r["sentiment_mean_24h"], json.loads(r["risk_flags"] or "[]")


def row_levels(r, entry) -> tuple:
    """(level_pcts, note) for one range row and the levels.json entry of its horizon. No levels ("other_calib") when the
    entry's band quantiles do not give the stored band: the row comes from another bundle. "clamped" = the band cut at
    least one level, which within one calibration only the exchange limit can cause. "guest" = R16 did not check the
    symbol (rangecast.attach_guests): no levels."""
    if r["symbol"] not in UNIVERSE31:
        return None, "guest"
    lo, hi = band(np.array([r["sigma"]]), entry["band"], r["h"])
    if not np.allclose(np.expm1([lo[0], hi[0]]), [r["lo_pct"], r["hi_pct"]], rtol=0, atol=1e-6):
        return None, "other_calib"
    pcts = level_pcts([r["sigma"]], entry["z"], [r["lo_pct"]], [r["hi_pct"]])[0]
    raw = np.expm1(r["sigma"] * np.asarray(entry["z"]))
    return [round(float(v), 6) for v in pcts], None if np.allclose(pcts, raw, rtol=0, atol=1e-12) else "clamped"


LEVEL_NOTES = {"other_calib": "stored without levels, their band is not the one of levels.json",
               "guest": "stored without levels, R16 did not check symbols outside UNIVERSE31",
               "clamped": "stored with a level cut at the band edge"}


def web_column(pg, name: str, types) -> bool:
    """Whether StockSenseVN's forecast_ranges has column `name` of one of `types` (udt names): an optional column is pushed
    only then, so a push before the web migration, or against a column of another type, still stores the bands."""
    return pg.execute("""SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema()
                         AND table_name = 'forecast_ranges' AND column_name = %s AND udt_name = ANY(%s)""",
                      (name, list(types))).fetchone() is not None


def push_ranges(sq, pg, version: str = RANGE_VERSION, since: str | None = None, state: str = "experimental",
                levels: dict | None = None) -> int:
    """Insert the range_forecast rows of `version` (base_date >= `since`) that StockSenseVN does not have yet into
    forecast_ranges (its migration 025); returns how many were inserted. Same rules as `push`: only analysis_enabled
    symbols, a batch only when a row lands in it, stored rows are never changed. The news snapshot (has_news,
    sentiment_mean_24h, risk_flags) is the one ai_core.fusion.news_snapshot stored for the same symbol and session;
    news_status (see news_context, StockSenseVN migration 027) says whether it can be read at all. Nothing is written to
    `forecasts`: this model has no up/hold/down label.
    levels (levels.load_levels) fills forecast_ranges.level_pcts, the closes at probability 20/50/80% as returns on the
    close; without it, or while StockSenseVN has no such number-array column, the push is the same as without levels.
    sigma_pct (rangecast.sigma_percentile, StockSenseVN migration 035) goes along when the web has that column.
    `state` is set when a batch is created (range_guard decides it); a batch that already exists keeps its state."""
    if state not in RANGE_STATES:
        raise ValueError(f"state {state!r} is not one of {RANGE_STATES}")
    if levels and not web_column(pg, "level_pcts", ("_float4", "_float8", "_numeric")):
        levels = None
    with_pct = web_column(pg, "sigma_pct", ("float4", "float8", "numeric"))
    optional = (["level_pcts"] if levels else []) + (["sigma_pct"] if with_pct else [])
    column, mark = "".join(f", {c}" for c in optional), ", %s" * len(optional)
    noted = defaultdict(int)
    by_date = defaultdict(list)
    for r in sq.execute(
            """SELECT r.symbol, r.base_date, r.h, r.lo_pct, r.hi_pct, r.sigma, r.sigma_pct, r.risk_level, d.has_news, d.sentiment_mean_24h, d.risk_flags
               FROM range_forecast r LEFT JOIN news_snapshot d
                 ON d.symbol = r.symbol AND d.base_date = r.base_date AND d.version = ?
               WHERE r.model_version = ? AND (? IS NULL OR r.base_date >= ?)""", (NEWS_VERSION, version, since, since)):
        by_date[r["base_date"]].append(r)
    inserted = 0
    for day, rows in sorted(by_date.items()):
        enabled = {s for (s,) in pg.execute("SELECT symbol FROM symbols WHERE analysis_enabled AND symbol = ANY(%s)",
                                            ([r["symbol"] for r in rows],))}
        rows = [r for r in rows if r["symbol"] in enabled]
        if not rows:
            continue
        with pg.transaction():
            (batch,) = pg.execute(
                """INSERT INTO market_batches (data_date, batch_completed_at, model_version, state, source_status)
                   VALUES (%s, now(), %s, %s, 'ai_core')
                   ON CONFLICT (data_date, model_version) DO UPDATE SET batch_completed_at = market_batches.batch_completed_at
                   RETURNING id""", (day, version, state)).fetchone()
            added = 0
            for r in rows:
                pcts, note = row_levels(r, levels[r["h"]]) if levels else (None, None)
                values = [batch, r["symbol"], f"t{r['h']}", round(r["lo_pct"], 6), round(r["hi_pct"], 6), COVERAGE,
                          r["risk_level"], *news_context(sq, r), *([pcts] if levels else []),
                          *([r["sigma_pct"]] if with_pct else [])]
                if pg.execute(
                        f"""INSERT INTO forecast_ranges (batch_id, symbol, horizon, low_pct, high_pct, coverage, risk_level,
                                                         news_status, has_news, sentiment_24h, risk_flags{column})
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s{mark})
                            ON CONFLICT (batch_id, symbol, horizon) DO NOTHING""", values).rowcount:
                    added += 1
                    if note:
                        noted[note] += 1
            if added:
                pg.execute("UPDATE market_batches SET batch_completed_at = now() WHERE id = %s", (batch,))
            inserted += added
            # Level shares on the overview count the T+5 rows, like the label shares of `push`.
            pg.execute("""INSERT INTO market_summary (batch_id, advances, nochanges, declines, labels_up, labels_hold, labels_down,
                                                      vol_low, vol_normal, vol_high)
                          SELECT %(b)s, 0, 0, 0, 0, 0, 0, count(*) FILTER (WHERE risk_level = 'low'),
                                 count(*) FILTER (WHERE risk_level = 'normal'), count(*) FILTER (WHERE risk_level = 'high')
                          FROM forecast_ranges WHERE batch_id = %(b)s AND horizon = 't5'
                          ON CONFLICT (batch_id) DO UPDATE SET vol_low = EXCLUDED.vol_low, vol_normal = EXCLUDED.vol_normal,
                            vol_high = EXCLUDED.vol_high""", {"b": batch})
    for note, n in noted.items():
        print(f"stocksense: WARNING {n} ranges {LEVEL_NOTES[note]}")
    return inserted


def batch_state(pg) -> str:
    """The coverage guard (R15 section 8.2) picks the state of a new batch: RANGECAST_STATE unless it tripped. A guard that
    fails never stops the push: the batch is then 'experimental'."""
    from . import range_guard
    try:
        return range_guard.guard(pg, RANGE_VERSION)
    except Exception as e:                                           # noqa: BLE001, the forecasts matter more than the label
        print(f"stocksense: range guard failed ({e!r}), pushing as experimental")
        return "experimental"


def connect(url: str):
    """Autocommit connection that fails fast: the pushes run inside live_update.sh's live.lock, so a hang would make
    every later live run skip."""
    import psycopg
    return psycopg.connect(url, autocommit=True, connect_timeout=10,
                           options="-c statement_timeout=60000 -c lock_timeout=30000")


def main() -> None:
    url = os.environ.get("STOCKSENSE_DATABASE_URL")
    if not url:
        print("stocksense: STOCKSENSE_DATABASE_URL not set, skip")
        return
    with connect(url) as pg:
        # Since 2026-11-13 the web shows the price range and volatility level (rangecast), not the trend labels: `push`
        # (fusion_decision -> forecasts) is kept for a way back but no longer called.
        state = batch_state(pg)
        n = push_ranges(storage.connect(), pg, since=str(date.today() - timedelta(days=SINCE_DAYS)), state=state,
                        levels=load_levels())
        (day,) = pg.execute("SELECT max(data_date)::text FROM market_batches WHERE model_version = %s", (RANGE_VERSION,)).fetchone()
    print(f"stocksense: {n} ranges inserted ({RANGE_VERSION}, newest batch {day})")


if __name__ == "__main__":
    main()
