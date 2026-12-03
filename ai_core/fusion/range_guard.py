"""Coverage guard of the price bands StockSenseVN shows (R15 preregistration, docs/reports/rangecast_fresh_preregistration.md
section 8.2, worktree AI_Core-r15).

Each push: for T+2 and T+5, the share of served bands (forecast_ranges of the model version) that held the realized close,
over the last WINDOW base sessions whose label exists, from the live price store. With at least MIN_SESSIONS of them and a
share outside BOUNDS while production is requested, the batch is pushed 'experimental', a latch file keeps it so, and every
active admin gets an in-app alert (plus email/Telegram where verified). Only the owner clears the latch (`clear`).
The requested state is RANGECAST_STATE ('experimental' when unset): production is the owner's decision, never this code's.

Use: python -m ai_core.fusion.range_guard status
     python -m ai_core.fusion.range_guard clear --by NAME --reason TEXT
"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from ai_core import paths
from ai_core.prices.data import load_ohlcv

WINDOW = 20
MIN_SESSIONS = 5
BOUNDS = (0.70, 0.90)
STATES = ("experimental", "production")
HORIZONS = (2, 5)
LATCH = paths.RANGECAST / "guard_latch.json"
JOB_KEY = "rangecast.guard"


def requested_state() -> str:
    value = os.environ.get("RANGECAST_STATE") or "experimental"
    if value not in STATES:
        raise ValueError(f"range_guard: RANGECAST_STATE={value!r}, expected one of {STATES}")
    return value


def served_rows(pg, version: str) -> list[dict]:
    """The bands the web shows for `version`, as stored (6 decimals)."""
    cur = pg.execute("""SELECT b.data_date, f.symbol, f.horizon, f.low_pct::float8, f.high_pct::float8
                        FROM forecast_ranges f JOIN market_batches b ON b.id = f.batch_id WHERE b.model_version = %s""", (version,))
    return [dict(zip(("data_date", "symbol", "horizon", "low_pct", "high_pct"), r)) for r in cur.fetchall()]


def load_closes(symbols, stock_dir=None) -> dict:
    out = {}
    for s in sorted(set(symbols)):
        try:
            out[s] = load_ohlcv(s, stock_dir)["close"]
        except FileNotFoundError:
            print(f"range_guard: no prices for {s}, its rows get no label")
    return out


def coverage(rows, closes) -> dict:
    """{h: {sessions, rows, coverage, first, last}} over the last WINDOW labelled base sessions. A row's label is the close
    h sessions after its base on the calendar of all symbols; a missing close on either day gives no label. Bounds count
    as inside, like the evaluation (rangecast._score)."""
    calendar = pd.DatetimeIndex(sorted(set().union(*(c.index for c in closes.values())))) if closes else pd.DatetimeIndex([])
    hits = {h: [] for h in HORIZONS}
    for r in rows:
        h, close = int(str(r["horizon"]).lstrip("t")), closes.get(r["symbol"])
        base = pd.Timestamp(r["data_date"])
        if close is None or h not in hits or base not in calendar:
            continue
        pos = calendar.get_loc(base) + h
        if pos >= len(calendar) or base not in close.index or calendar[pos] not in close.index:
            continue
        ret = float(close[calendar[pos]]) / float(close[base]) - 1
        hits[h].append((base, r["low_pct"] <= ret <= r["high_pct"]))
    out = {}
    for h, got in hits.items():
        days = sorted({b for b, _ in got})[-WINDOW:]
        kept = [ok for b, ok in got if b in set(days)]
        out[h] = {"sessions": len(days), "rows": len(kept), "coverage": (sum(kept) / len(kept)) if kept else None,
                  "first": str(days[0].date()) if days else None, "last": str(days[-1].date()) if days else None}
    return out


def breaches(cov) -> list[int]:
    return [h for h in HORIZONS if cov[h]["sessions"] >= MIN_SESSIONS and cov[h]["coverage"] is not None
            and not BOUNDS[0] <= cov[h]["coverage"] <= BOUNDS[1]]


def decide(requested: str, cov, latch: Path = LATCH, now: str | None = None) -> tuple[str, list[int]]:
    """(state for the next batch, horizons that tripped the guard now). A trip is reported once: the latch keeps later
    batches 'experimental' without a new alert."""
    latch = Path(latch)
    if latch.exists():
        return "experimental", []
    bad = breaches(cov)
    if not bad or requested == "experimental":
        return requested, []
    latch.parent.mkdir(parents=True, exist_ok=True)
    latch.write_text(json.dumps({"tripped_at": now or datetime.now().astimezone().isoformat(timespec="seconds"),
                                 "breach": bad, "bounds": list(BOUNDS), "window": WINDOW,
                                 "coverage": {str(h): v for h, v in cov.items()}}, indent=1))
    return "experimental", bad


def clear(latch: Path = LATCH, by: str = "", reason: str = "", now: str | None = None) -> Path:
    """Owner only: lift the latch, keeping it as latch.cleared-<time>.json with who and why."""
    latch = Path(latch)
    if not by.strip() or not reason.strip():
        raise SystemExit("range_guard clear: --by and --reason are required")
    if not latch.exists():
        raise SystemExit(f"range_guard clear: {latch} does not exist")
    at = now or datetime.now().astimezone().isoformat(timespec="seconds")
    data = {**json.loads(latch.read_text()), "cleared": {"by": by, "reason": reason, "at": at}}
    record = latch.with_name(f"{latch.stem}.cleared-{at.replace(':', '')}.json")
    record.write_text(json.dumps(data, indent=1))
    latch.unlink()
    return record


def alert_admins(pg, bad, cov) -> int:
    """One in-app alert per active admin (type job_failed: StockSenseVN routes it to the operations page) and an outbox row
    per verified channel. Returns the number of alerts."""
    names = ", ".join(f"T+{h}" for h in bad)
    detail = "; ".join(f"T+{h}: {cov[h]['coverage']:.1%} trên {cov[h]['sessions']} phiên" for h in bad)
    cur = pg.execute("""WITH created AS (
          INSERT INTO user_alerts(user_id, symbol, trade_date, alert_type, title, message, payload)
          SELECT id, NULL, (now() AT TIME ZONE 'Asia/Ho_Chi_Minh')::date, 'job_failed', %(title)s, %(message)s,
                 jsonb_build_object('job_key', %(key)s::text, 'breach', %(breach)s::jsonb)
          FROM users WHERE role = 'admin' AND is_active RETURNING id, user_id),
        outbox AS (
          INSERT INTO notification_outbox(user_id, alert_id, channel)
          SELECT created.user_id, created.id, ch.channel FROM created
          JOIN notification_channels ch ON ch.user_id = created.user_id AND ch.verified_at IS NOT NULL
          ON CONFLICT (alert_id, channel) DO NOTHING)
        SELECT count(*) FROM created""",
                     {"title": f"Dải dự báo trở lại trạng thái thử nghiệm: độ phủ {names} ngoài 70–90%",
                      "message": f"{detail}. Batch kế tiếp được đẩy 'experimental'. Chủ dự án gỡ khóa bằng range_guard clear.",
                      "key": JOB_KEY, "breach": json.dumps(bad)})
    return cur.fetchone()[0]


def guard(pg, version: str, stock_dir=None, latch: Path = LATCH) -> str:
    """The state for the next batch of `version`, alerting the admins on a new trip. Prints one line for the cron log."""
    requested = requested_state()
    rows = served_rows(pg, version)
    cov = coverage(rows, load_closes({r["symbol"] for r in rows}, stock_dir))
    state, bad = decide(requested, cov, latch)
    if bad:
        n = alert_admins(pg, bad, cov)
        print(f"range_guard: TRIPPED on T+{bad}, {n} admin alerts; batches stay experimental until `range_guard clear`")
    print(f"range_guard: requested {requested}, state {state}, latch {'set' if Path(latch).exists() else 'none'}, "
          + ", ".join(f"T+{h} {c['coverage'] if c['coverage'] is None else round(c['coverage'], 4)} on {c['sessions']} sessions"
                      for h, c in cov.items()))
    return state


def main(argv=None):
    ap = argparse.ArgumentParser(prog="range_guard", description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["status", "clear"])
    ap.add_argument("--by", default="")
    ap.add_argument("--reason", default="")
    a = ap.parse_args(argv)
    if a.cmd == "clear":
        print(f"range_guard: latch cleared, record {clear(LATCH, a.by, a.reason)}")
        return
    from ai_core.fusion.stocksense import connect
    from ai_core.models.rangecast.rangecast import VERSION
    url = os.environ.get("STOCKSENSE_DATABASE_URL")
    if not url:
        raise SystemExit("range_guard: STOCKSENSE_DATABASE_URL not set")
    with connect(url) as pg:
        rows = served_rows(pg, VERSION)
    cov = coverage(rows, load_closes({r["symbol"] for r in rows}))
    print(json.dumps({"version": VERSION, "requested": requested_state(), "latch": json.loads(LATCH.read_text()) if LATCH.exists() else None,
                      "coverage": cov, "would_trip": breaches(cov)}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
