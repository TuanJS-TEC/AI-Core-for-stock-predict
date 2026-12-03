"""News shipped with a forecast: one news_snapshot row per symbol for its newest price session.

TF-IDF article scores (24 h sentiment, has_news over 72 h) plus the regex risk flags, cut off at 15:00 Vietnam time of
the session; no forecast model is involved. ai_core.fusion.stocksense joins these rows to range_forecast
(docs/runtime.md). A stored row is never rewritten (the web keeps the first pushed news too), and nothing is stored before
the session's cutoff has passed, so a half-finished window cannot be frozen.
Run: `.venv/bin/python -m ai_core.fusion.news_snapshot` (after the 15:20 price sync).
"""
import json
from datetime import datetime, timezone

import pandas as pd

from ai_core.news import storage
from ai_core.news.contract import build_snapshot
from ai_core.news.pipeline import load_results
from ai_core.trading import CLOSE_UTC
from . import config as C
from .prices import load_prices

VERSION = "news-snapshot-v1"
NLP_MODEL = "baseline-tfidf-lr-v1"


def snapshot(results, symbol: str, base) -> tuple[dict, list]:
    """(features, risk flags) of `symbol` at the cutoff of session `base`; the flags come from the 72 h window.
    Also used by ai_core.fusion.live, so the two cannot drift apart."""
    cutoff = datetime.combine(base, CLOSE_UTC, tzinfo=timezone.utc)
    mine = [r for r in results if r.symbol == symbol]
    snap = build_snapshot(mine, symbol, cutoff, "live", NLP_MODEL)
    window = set(snap.lineage)
    return snap.features, sorted({k for r in mine if r.result_id in window for k in r.risk_flags})


def main(now: pd.Timestamp | None = None, c=None, hist: pd.DataFrame | None = None) -> int:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    c = storage.connect() if c is None else c
    hist = load_prices() if hist is None else hist
    results, t, out = load_results(c, NLP_MODEL), storage.now(), []
    for symbol in C.UNIVERSE:
        base = hist.loc[hist["symbol"] == symbol, "date"].max().date()
        if now < datetime.combine(base, CLOSE_UTC, tzinfo=timezone.utc):
            continue
        f, flags = snapshot(results, symbol, base)
        out.append((symbol, str(base), int(f["has_news"]), f["sentiment_mean_24h"], json.dumps(flags), VERSION, t))
    n = c.executemany("INSERT OR IGNORE INTO news_snapshot VALUES (?,?,?,?,?,?,?)", out).rowcount
    c.commit()
    return n


if __name__ == "__main__":
    print(f"news_snapshot: {main()} rows added ({VERSION})")
