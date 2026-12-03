"""Rehearsal of the coverage guard (R15 section 8.2) on a copy: schema guard_rehearsal in stocksense_staging, copied from its
public tables and dropped at the end. Live price store and live SQLite are only read. Writes result.json next to this file.
Use (worktree AI_Core-guard): REHEARSAL_DATABASE_URL=<staging url> PYTHONPATH=$PWD ../AI_Core/.venv/bin/python <this file>
"""
import json
import os
import sqlite3
from pathlib import Path

import psycopg

from ai_core.fusion import range_guard as G
from ai_core.fusion import stocksense as S

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[3]                                   # AI_Core
TABLES = ["symbols", "market_batches", "forecast_ranges", "market_summary", "users", "user_alerts", "notification_channels",
          "notification_outbox"]
url = os.environ["REHEARSAL_DATABASE_URL"]
assert url.rstrip("/").endswith("stocksense_staging"), "rehearsal only on stocksense_staging"
latch = HERE / "latch.json"
PRICES = LIVE / "data/prices"                          # the live price store, read only
for p in HERE.glob("latch*.json"):
    p.unlink()
sq = sqlite3.connect(f"file:{LIVE / 'data/news/nlp.db'}?mode=ro", uri=True)
sq.row_factory = sqlite3.Row
log = {"steps": []}


def step(name, **kw):
    log["steps"].append({"step": name, **kw})
    print(name, json.dumps(kw, ensure_ascii=False, default=str))


def counts(pg, schema):
    return {t: pg.execute(f"SELECT count(*) FROM {schema}.{t}").fetchone()[0] for t in TABLES}


def batch(pg, version, day):
    r = pg.execute("SELECT state, (SELECT count(*) FROM forecast_ranges f WHERE f.batch_id = b.id) FROM market_batches b "
                   "WHERE model_version = %s AND data_date = %s", (version, day)).fetchone()
    return {"state": r[0], "rows": r[1]} if r else None


def drop_batch(pg, version, day):
    (bid,) = pg.execute("SELECT id FROM market_batches WHERE model_version = %s AND data_date = %s", (version, day)).fetchone()
    pg.execute("DELETE FROM forecast_ranges WHERE batch_id = %s", (bid,))
    pg.execute("DELETE FROM market_summary WHERE batch_id = %s", (bid,))
    pg.execute("DELETE FROM market_batches WHERE id = %s", (bid,))


with psycopg.connect(url, autocommit=True) as pg:
    public_before = counts(pg, "public")
    pg.execute("DROP SCHEMA IF EXISTS guard_rehearsal CASCADE")
    pg.execute("CREATE SCHEMA guard_rehearsal")
    for t in TABLES:
        pg.execute(f"CREATE TABLE guard_rehearsal.{t} (LIKE public.{t} INCLUDING ALL)")
        pg.execute(f"INSERT INTO guard_rehearsal.{t} OVERRIDING SYSTEM VALUE SELECT * FROM public.{t}")
        for (col,) in pg.execute("SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attidentity <> ''",
                                 (f"guard_rehearsal.{t}",)).fetchall():
            pg.execute(f"SELECT setval(pg_get_serial_sequence('guard_rehearsal.{t}', '{col}'), "
                       f"GREATEST((SELECT max({col}) FROM guard_rehearsal.{t}), 1))")
    pg.execute("SET search_path TO guard_rehearsal")
    step("copy", tables=counts(pg, "guard_rehearsal"))
    try:
        # 1. Real history of v1 (the bands the web showed 12-27/11) with production requested: does the guard trip?
        os.environ["RANGECAST_STATE"] = "production"
        drop_batch(pg, "rangecast-v1", "2026-11-27")
        state = G.guard(pg, "rangecast-v1", stock_dir=PRICES, latch=latch)
        cov = G.coverage(G.served_rows(pg, "rangecast-v1"), G.load_closes({r["symbol"] for r in G.served_rows(pg, "rangecast-v1")}, PRICES))
        added = S.push_ranges(sq, pg, version="rangecast-v1", since="2026-11-27", state=state)
        alerts = pg.execute("SELECT count(*), min(title), min(payload->>'job_key') FROM user_alerts WHERE payload->>'job_key' = 'rangecast.guard'").fetchone()
        step("1_v1_history_production_requested", state=state, coverage=cov, latch=latch.exists(), alerts=alerts[0],
             title=alerts[1], outbox=pg.execute("SELECT count(*) FROM notification_outbox o JOIN user_alerts a ON a.id = o.alert_id "
                                                "WHERE a.payload->>'job_key' = 'rangecast.guard'").fetchone()[0],
             pushed=added, batch=batch(pg, "rangecast-v1", "2026-11-27"))
        # 2. Latched: a healthy version (v2, no labelled session yet) still gets experimental, and no second alert.
        drop_batch(pg, "rangecast-v2", "2026-11-27")
        state = G.guard(pg, "rangecast-v2", stock_dir=PRICES, latch=latch)
        added = S.push_ranges(sq, pg, version="rangecast-v2", since="2026-11-27", state=state)
        step("2_latched", state=state, pushed=added, batch=batch(pg, "rangecast-v2", "2026-11-27"),
             alerts=pg.execute("SELECT count(*) FROM user_alerts WHERE payload->>'job_key' = 'rangecast.guard'").fetchone()[0])
        # 3. Owner clears the latch: the next new batch is production.
        record = G.clear(latch, by="rehearsal", reason="rehearsal of R15 section 8.2")
        drop_batch(pg, "rangecast-v2", "2026-11-27")
        state = G.guard(pg, "rangecast-v2", stock_dir=PRICES, latch=latch)
        added = S.push_ranges(sq, pg, version="rangecast-v2", since="2026-11-27", state=state)
        step("3_cleared", record=record.name, state=state, pushed=added, batch=batch(pg, "rangecast-v2", "2026-11-27"))
        # 4. A mistyped RANGECAST_STATE: the push goes on as experimental.
        os.environ["RANGECAST_STATE"] = "prod"
        drop_batch(pg, "rangecast-v2", "2026-11-27")
        state = S.batch_state(pg)
        added = S.push_ranges(sq, pg, version="rangecast-v2", since="2026-11-27", state=state)
        step("4_mistyped_state", state=state, pushed=added, batch=batch(pg, "rangecast-v2", "2026-11-27"))
    finally:
        pg.execute("SET search_path TO public")
        pg.execute("DROP SCHEMA guard_rehearsal CASCADE")
        public_after = counts(pg, "public")
        step("cleanup", schema_dropped=True, public_unchanged=public_before == public_after, public=public_after)
        for p in HERE.glob("latch*.json"):
            p.rename(p.with_suffix(".rehearsal.json"))
(HERE / "result.json").write_text(json.dumps(log, indent=1, ensure_ascii=False, default=str))
