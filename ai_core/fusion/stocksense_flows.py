"""Finhay net flows and SBV interbank rates (ai_core.fusion.finhay) -> StockSenseVN investor_netflows / interbank_rates
(its migrations 036, 037). Unlike forecasts these are source data the vendor revises, so every push upserts.

Cron: chained after the 15:40 Finhay sync. Unset STOCKSENSE_DATABASE_URL = skip.
Use: .venv/bin/python -m ai_core.fusion.stocksense_flows
"""
import math
import os
from datetime import date, timedelta

import pandas as pd

from .finhay import OUT
from .stocksense import connect

FLOW_DAYS = 45      # enough for 20-session sums plus revisions; the web keeps what it has
RATE_DAYS = 400     # the web's liquidity light compares against ~250 sessions
RATE_COLUMNS = {"lai_suat_lien_nh_on": "on_rate", "lai_suat_lien_nh_1w": "w1_rate", "lai_suat_lien_nh_1m": "m1_rate",
                "doanh_so_lien_nh_on": "on_volume"}


def _value(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def push_netflows(pg, frame: pd.DataFrame, since: str) -> int:
    """Upsert the netflows.parquet rows dated `since` or later, for symbols StockSenseVN has; returns how many were sent."""
    d = frame[frame["date"] >= pd.Timestamp(since)]
    known = {s for (s,) in pg.execute("SELECT symbol FROM symbols WHERE symbol = ANY(%s)", (sorted(d["symbol"].unique()),))}
    d = d[d["symbol"].isin(known)]
    with pg.transaction(), pg.cursor() as cur:
        cur.executemany(
            """INSERT INTO investor_netflows (symbol, trade_date, investor, buy_value, sell_value, net_value)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (symbol, trade_date, investor) DO UPDATE SET buy_value = EXCLUDED.buy_value,
                 sell_value = EXCLUDED.sell_value, net_value = EXCLUDED.net_value, updated_at = now()""",
            [(r.symbol, r.date.date(), r.investor, int(r.buyValue), int(r.sellValue), int(r.netValue)) for r in d.itertuples()])
    return len(d)


def push_interbank(pg, frame: pd.DataFrame, since: str) -> int:
    """Upsert the interbank_vn.parquet days from `since`; a tenor the source has not published yet is NULL."""
    d = frame[frame["date"] >= pd.Timestamp(since)]
    cols = [c for c in RATE_COLUMNS if c in d.columns]
    with pg.transaction(), pg.cursor() as cur:
        cur.executemany(
            f"""INSERT INTO interbank_rates (trade_date, {", ".join(RATE_COLUMNS[c] for c in cols)})
                VALUES (%s{", %s" * len(cols)})
                ON CONFLICT (trade_date) DO UPDATE SET {", ".join(f"{RATE_COLUMNS[c]} = EXCLUDED.{RATE_COLUMNS[c]}" for c in cols)},
                  updated_at = now()""",
            [(r["date"].date(), *(_value(r[c]) for c in cols)) for _, r in d.iterrows()])
    return len(d)


def main() -> None:
    url = os.environ.get("STOCKSENSE_DATABASE_URL")
    if not url:
        print("stocksense_flows: STOCKSENSE_DATABASE_URL not set, skip")
        return
    today = date.today()
    with connect(url) as pg:
        flows = push_netflows(pg, pd.read_parquet(OUT / "netflows.parquet"), str(today - timedelta(days=FLOW_DAYS)))
        rates = push_interbank(pg, pd.read_parquet(OUT / "interbank_vn.parquet"), str(today - timedelta(days=RATE_DAYS)))
    print(f"stocksense_flows: {flows} net-flow rows, {rates} interbank days upserted")


if __name__ == "__main__":
    main()
