"""Data contract: article-company results -> company-cutoff feature snapshot.

Stdlib only. Swapping baseline -> PhoBERT changes `nlp_model_version`, nothing else.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from statistics import mean, pstdev

FEATURE_VERSION = "v4"
WINDOW_H = 72
BACKTEST_DELAY = timedelta(minutes=30)


@dataclass(frozen=True)
class ArticleCompanyResult:
    """One row per (article version, company). Passages are already collapsed."""
    result_id: str
    symbol: str
    source: str
    published_at: datetime
    processed_at: datetime
    relation: str
    p_pos: float
    p_neu: float
    p_neg: float
    uncertain: bool = False
    difficult: bool = False
    is_representative: bool = True
    nlp_model_version: str = "baseline-v0"
    risk_flags: tuple = ()


@dataclass
class Snapshot:
    symbol: str
    forecast_cutoff: datetime
    feature_version: str
    nlp_model_version: str
    availability_mode: str
    features: dict = field(default_factory=dict)
    lineage: list = field(default_factory=list)


def available_at(r: ArticleCompanyResult, mode: str) -> datetime:
    if mode == "live":
        return r.processed_at
    if mode == "backtest":
        return r.published_at + BACKTEST_DELAY
    raise ValueError(mode)


def build_snapshot(results, symbol, cutoff, mode="live", nlp_model_version="baseline-v0") -> Snapshot:
    assert cutoff.tzinfo is not None, "cutoff must be tz-aware UTC"
    avail = [r for r in results
             if r.symbol == symbol and r.nlp_model_version == nlp_model_version
             and r.is_representative and r.relation != "market"
             and available_at(r, mode) <= cutoff]
    age = lambda r: cutoff - available_at(r, mode)
    win = [r for r in avail if age(r) <= timedelta(hours=WINDOW_H)]
    def sent(rs):
        s = [r.p_pos - r.p_neg for r in rs if not r.uncertain]
        return (mean(s) if s else None), (pstdev(s) if len(s) > 1 else None)

    f = {"has_news": bool(win),
         "news_count_24h": sum(age(r) <= timedelta(hours=24) for r in avail),
         "news_count_72h": len(win),
         "unique_source_count": len({r.source for r in win}),
         "hours_since_last_news": min(age(r) for r in avail).total_seconds() / 3600 if avail else None,
         "uncertain_ratio": sum(r.uncertain for r in win) / len(win) if win else None,
         "difficult_ratio": sum(r.difficult for r in win) / len(win) if win else None,
         "direct_news_ratio": sum(r.relation == "direct" for r in win) / len(win) if win else None}
    f["risk_flag_72h"] = sum(bool(r.risk_flags) for r in win)
    f["sentiment_mean"], f["sentiment_std"] = sent(win)
    f["sentiment_mean_24h"], _ = sent([r for r in win if age(r) <= timedelta(hours=24)])
    ok = [r for r in win if not r.uncertain]
    d = lambda r: r.p_pos - r.p_neg
    w = lambda r: 0.5 ** (age(r).total_seconds() / 3600 / 24)
    f["sentiment_abs_max"] = max(abs(d(r)) for r in ok) if ok else None
    f["sentiment_shock_24h"] = abs(f["sentiment_mean_24h"]) if f["sentiment_mean_24h"] is not None else None
    f["sentiment_decay"] = sum(w(r) * d(r) for r in ok) / sum(w(r) for r in ok) if ok else None
    return Snapshot(symbol, cutoff, FEATURE_VERSION, nlp_model_version, mode, f, [r.result_id for r in win])


def utc(*a) -> datetime:
    return datetime(*a, tzinfo=timezone.utc)
