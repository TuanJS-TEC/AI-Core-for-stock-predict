"""rangecast: an 80% price band and a volatility level for T+2 and T+5, from a pooled HAR regression.

sigma_hat = sqrt(exp(linear(HAR terms of the ticker and their mean over the tickers of the session))) forecasts the size
of the h-session move; the band is close * exp(z10 * sigma_hat) .. close * exp(z90 * sigma_hat), z10/z90 being empirical
quantiles of r / sigma_hat on rows the regression was not fit on, clipped to the exchange limit compounded over h.
Everything of session t uses OHLC up to the close of t. Prereg: addendum R11 of docs/reports/mmf_preregistration.md.
Use: python -m ai_core.models.rangecast.rangecast eval --stock-dir data/prices_2018/snapshots/<id>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ai_core import paths
from ai_core.models.mmf import config as MC
from ai_core.models.mmf.evaluate import paired_diff
from ai_core.prices import config as PC
from ai_core.prices.data import build_panel, build_panel_ragged, load_ohlcv
from ai_core.prices.labels import make_mag_labels
from ai_core.prices.splits import Fold, folds_from_config, split_samples
from ai_core.prices.validation import load_holidays

VERSION = "rangecast-v2"
HAR = ["har_rv_d", "har_rv_w", "har_rv_m", "har_pk_d", "har_pk_w", "har_pk_m", "har_gap_w"]
FEATS = HAR + [c + "_mkt" for c in HAR]
Q = (0.10, 0.90)
LIMIT = 0.07                         # HOSE daily price limit
HNX_LIMIT = 0.10
EPS = 1e-8
RISK_WINDOW = 250; RISK_MIN = 60; RISK_HIGH = 70; RISK_LOW = 30
KEY = ["symbol", "as_of_session"]
MIN_MKT_TENTHS = 9                   # a session needs 90% of the symbols with all HAR terms, else *_mkt is not trusted
HORIZONS = PC.HORIZONS


def _har_raw(f):
    """The HAR terms of one symbol; the formulas of ai_core.models.mmf.har._raw_har, kept here so this module needs no torch."""
    r2 = np.log(f["close"] / f["close"].shift(1)) ** 2
    pk = np.log(f["high"] / f["low"]) ** 2 / (4 * np.log(2))
    gap2 = np.log(f["open"] / f["close"].shift(1)) ** 2
    lg = lambda s, w: np.log(s.rolling(w, min_periods=w).mean() + EPS)
    out = pd.DataFrame({"har_rv_d": lg(r2, 1), "har_rv_w": lg(r2, 5), "har_rv_m": lg(r2, 22),
                        "har_pk_d": lg(pk, 1), "har_pk_w": lg(pk, 5), "har_pk_m": lg(pk, 22), "har_gap_w": lg(gap2, 5)})
    return out.replace([np.inf, -np.inf], np.nan)


def limit_of(symbol):
    return HNX_LIMIT if symbol in PC.HNX else LIMIT


def ret_band_of(symbol):
    """A one-session move above this flags a re-based price (seam). Labels and emission both read it from here."""
    return PC.HNX_RET_BAND if symbol in PC.HNX else PC.SYNC_RET_BAND


def features(frames, market=None):
    """{symbol: OHLC frame on the calendar} -> FEATS indexed (symbol, as_of_session): raw HAR terms and, per session,
    their mean over the symbols with a value (the common level of the market). market = the symbols in that mean
    (None: all of them); the others are guests, which read it without being part of it."""
    raw = pd.concat({s: _har_raw(f) for s, f in frames.items()}, names=KEY)
    src = raw
    if market is not None:
        src = raw.copy()
        src.loc[~raw.index.get_level_values("symbol").isin(market)] = np.nan
    mkt = src.groupby(level="as_of_session").transform("mean")
    return raw.join(mkt.add_suffix("_mkt"))[FEATS]


def min_contributors(n):
    """ceil(0.9 * n) in integers."""
    return -(-MIN_MKT_TENTHS * n // 10)


def contributors(frames, market=None):
    """Per session, the number of symbols with all HAR terms finite: those that make the *_mkt features (see features)."""
    raw = pd.concat({s: _har_raw(f) for s, f in frames.items() if market is None or s in market}, names=KEY)
    return raw[HAR].notna().all(axis=1).groupby(level="as_of_session").sum()


def targets(frames, h):
    """r (h-session log return), status and label_end_date of the mag label rows, logrv = ln(sum of the h daily r^2 after t)."""
    # one symbol per call: the cross-sectional rules of make_mag_labels (one missing close voids the session for every
    # symbol, the median) belong to mmf; only r, status and label_end_date are used here, and they are per symbol.
    lab = pd.concat({s: make_mag_labels({s: f}, h, band=ret_band_of(s))[s] for s, f in frames.items()}, names=KEY)
    rv = pd.concat({s: (np.log(f["close"] / f["close"].shift(1)) ** 2).rolling(h, min_periods=h).sum().shift(-h) for s, f in frames.items()}, names=KEY)
    return pd.DataFrame({"r": lab["realized_return"].astype(float), "status": lab["status"].astype(str),
                         "label_end_date": lab["label_end_date"], "logrv": np.log(rv + EPS)})


def naive_sigma(frames, h, window=20):
    return pd.concat({s: np.log(f["close"] / f["close"].shift(1)).rolling(window, min_periods=window).std() * np.sqrt(h)
                      for s, f in frames.items()}, names=KEY)


def fit(x, logrv):
    return LinearRegression().fit(np.asarray(x, dtype=float), np.asarray(logrv, dtype=float))


def sigma(model, x):
    return np.sqrt(np.exp(model.predict(np.asarray(x, dtype=float))))


def z_quantiles(r, sig):
    z = np.asarray(r, dtype=float) / np.asarray(sig, dtype=float)
    return float(np.quantile(z, Q[0])), float(np.quantile(z, Q[1]))


def band(sig, z, h, limit=LIMIT):
    """(lo, hi) log-return bounds, kept on their own side of 0 and inside the limit compounded over h sessions."""
    sig = np.asarray(sig, dtype=float)
    lo = np.clip(min(z[0], -EPS) * sig, h * np.log(1 - limit), -EPS)
    hi = np.clip(max(z[1], EPS) * sig, EPS, h * np.log(1 + limit))
    return lo, hi


def pinball(y, q, tau):
    d = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return np.maximum(tau * d, (tau - 1) * d)


def sigma_percentile(sig_hist):
    """Percentile (0-100) of the last value among the (up to RISK_WINDOW - 1) finite values before it; None with fewer
    than RISK_MIN - 1 of them. Stored as range_forecast.sigma_pct and cut by risk_level."""
    past = np.asarray(sig_hist, dtype=float)[-RISK_WINDOW:-1]
    past = past[np.isfinite(past)]
    if len(past) < RISK_MIN - 1:
        return None
    return float(100 * (past < sig_hist[-1]).mean())


def risk_level(sig_hist):
    """Level of the last value against the (up to RISK_WINDOW - 1) values before it; too little history reads as normal."""
    pct = sigma_percentile(sig_hist)
    if pct is None:
        return "normal"
    return "high" if pct >= RISK_HIGH else "low" if pct <= RISK_LOW else "normal"


def verdict(cov2, cov5, d2_hi, d5_hi):
    """Pre-registered reading: coverage of both h and the upper CI bound of pinball(har) - pinball(naive20)."""
    cov = (cov2, cov5)
    if not all(0.75 <= c <= 0.85 for c in cov):
        return "Không đạt"
    return "Dùng được" if all(0.77 <= c <= 0.83 for c in cov) and d2_hi < 0 and d5_hi < 0 else "Dùng được, có lưu ý"


# --- evaluation on the frozen folds (R11) ---------------------------------------------------------------------------
ARMS = ("har", "naive20", "hist")


def frames_of(panel):
    return {s: panel.on_calendar(s) for s in sorted(panel.ohlcv)}


def frame(fr, h):
    """{symbol: OHLC frame} -> one row per (symbol, session) with FEATS, the targets and the naive sigma;
    usable = ok label and finite inputs."""
    d = features(fr).join(targets(fr, h)).join(naive_sigma(fr, h).rename("naive")).reset_index()
    enough = d["as_of_session"].map(contributors(fr)) >= min_contributors(len(fr))
    d["usable"] = enough & (d["status"] == "ok") & np.isfinite(d[[*FEATS, "naive", "logrv", "r"]].to_numpy(dtype=float)).all(axis=1)
    return d


def _levels(d, sig):
    """Risk level per row from the symbol's own running sigma_hat (rows in session order)."""
    s = pd.Series(sig, index=d.index)
    return s.groupby(d["symbol"].to_numpy()).transform(
        lambda x: x.rolling(RISK_WINDOW, min_periods=1).apply(lambda w: {"low": 0, "normal": 1, "high": 2}[risk_level(w)], raw=True))


def eval_fold(d, h, fold):
    """Eval rows of one fold with each arm's band: columns arm, lo, hi (log-return bounds) beside r and the keys."""
    b = split_samples(d[d["usable"]], fold)
    tr = pd.concat([b["train"], b["tune"]])
    model = fit(tr[FEATS], tr["logrv"])
    out = []
    z = z_quantiles(b["calib"]["r"], sigma(model, b["calib"][FEATS]))
    lo, hi = band(sigma(model, b["eval"][FEATS]), z, h)
    ok = d[np.isfinite(d[FEATS].to_numpy(dtype=float)).all(axis=1)].sort_values(KEY)
    lev = _levels(ok, sigma(model, ok[FEATS])).reindex(b["eval"].index)
    out.append(b["eval"][[*KEY, "r"]].assign(arm="har", lo=lo, hi=hi, level=lev.map({0: "low", 1: "normal", 2: "high"})))
    z = z_quantiles(b["calib"]["r"], b["calib"]["naive"])
    lo, hi = band(b["eval"]["naive"], z, h)
    out.append(b["eval"][[*KEY, "r"]].assign(arm="naive20", lo=lo, hi=hi, level="all"))
    q = tr.groupby("symbol")["r"].quantile(list(Q)).unstack()
    e = b["eval"]
    out.append(e[[*KEY, "r"]].assign(arm="hist", lo=np.clip(e["symbol"].map(q[Q[0]]).to_numpy(), h * np.log(1 - LIMIT), -EPS),
                                     hi=np.clip(e["symbol"].map(q[Q[1]]).to_numpy(), EPS, h * np.log(1 + LIMIT)), level="all"))
    return pd.concat(out, ignore_index=True).assign(h=h, fold=fold.name)


def _score(g):
    r = g["r"].to_numpy()
    return {"n": len(g), "n_days": g["as_of_session"].nunique(), "coverage": ((r >= g["lo"]) & (r <= g["hi"])).mean(), "below": (r < g["lo"]).mean(),
            "above": (r > g["hi"]).mean(), "width_pct": 100 * (np.exp(g["hi"]) - np.exp(g["lo"])).mean(), "pinball": g["pb"].mean()}


def evaluate(panel):
    folds = [*folds_from_config(), *(Fold(n, *map(pd.Timestamp, e)) for n, *e in MC.BACK_FOLDS)]
    fr = frames_of(panel)
    p = pd.concat([eval_fold(frame(fr, h), h, f) for h in HORIZONS for f in folds], ignore_index=True)
    p["pb"] = pinball(p["r"], p["lo"], Q[0]) + pinball(p["r"], p["hi"], Q[1])
    pooled = [{"h": h, "arm": a, **_score(g)} for (h, a), g in p.groupby(["h", "arm"])]
    by_fold = [{"h": h, "fold": f, "arm": a, **_score(g)} for (h, f, a), g in p.groupby(["h", "fold", "arm"])]
    har = p[p["arm"] == "har"]
    by_symbol = [{"h": h, "symbol": s, **_score(g)} for (h, s), g in har.groupby(["h", "symbol"])]
    by_level = [{"h": h, "level": lv, **_score(g)} for (h, lv), g in har.groupby(["h", "level"])]
    diffs = []
    for h in HORIZONS:
        a = har[har["h"] == h].sort_values([*KEY]).reset_index(drop=True)
        for other in ("naive20", "hist"):
            o = p[(p["arm"] == other) & (p["h"] == h)].sort_values([*KEY]).reset_index(drop=True)
            if not a[KEY].equals(o[KEY]):
                raise ValueError(f"h={h}: har and {other} eval rows differ")
            mean, lo, hi = paired_diff(a["pb"], o["pb"], a["as_of_session"], n=2000)
            wins = sum(a["pb"][a["fold"] == f].mean() < o["pb"][o["fold"] == f].mean() for f in a["fold"].unique())
            diffs.append({"h": h, "so_sanh": f"har - {other}", "mean": mean, "lo": lo, "hi": hi, "fold_wins": f"{wins}/{a['fold'].nunique()}"})
    cov = {r["h"]: r["coverage"] for r in pooled if r["arm"] == "har"}
    hi = {r["h"]: r["hi"] for r in diffs if r["so_sanh"] == "har - naive20"}
    return {"pooled": pooled, "by_fold": by_fold, "by_symbol": by_symbol, "by_level": by_level, "diffs": diffs,
            "verdict": verdict(cov[2], cov[5], hi[2], hi[5]), "dataset_id": panel.dataset_id}


def report(res):
    md = lambda rows: pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f")
    return (f"# R11: dải giá 80% của rangecast, 6 fold (vùng phát triển)\n\nDataset: {res['dataset_id']}\n\n**Kết luận theo luật: {res['verdict']}**\n\n"
            f"## Gộp 6 fold\n\n{md(res['pooled'])}\n\n## Pinball ghép cặp (âm là har tốt hơn)\n\n{md(res['diffs'])}\n\n"
            f"## har theo mức rủi ro\n\n{md(res['by_level'])}\n\n## har theo mã\n\n{md(res['by_symbol'])}\n\n## Theo fold\n\n{md(res['by_fold'])}\n")


# --- live: bundle and daily rows --------------------------------------------------------------------------------------
BUNDLE = paths.RANGECAST / "rangecast.joblib"
HOLD = 126                           # newest sessions kept out of the fit; the two quantiles come from them
SEAM_SESSIONS = 23                   # the monthly HAR window plus the return into it
TRAIN_HINT = "run `.venv/bin/python -m ai_core.models.rangecast.rangecast train` first"


def train_bundle(fr):
    """{"version", h: {"model", "z"}}: regression on every labelled row before the last HOLD sessions, z from those."""
    out = {"version": VERSION, "symbols": sorted(fr), "cutoff": str(max(f.index[-1] for f in fr.values()).date()),
           "min_contributors": min_contributors(len(fr))}
    for h in HORIZONS:
        d = frame(fr, h)
        d = d[d["usable"]]
        cut = np.sort(d["as_of_session"].unique())[-HOLD]
        old, new = d[d["as_of_session"] < cut], d[d["as_of_session"] >= cut]
        model = fit(old[FEATS], old["logrv"])
        out[h] = {"model": model, "z": z_quantiles(new["r"], sigma(model, new[FEATS]))}
    return out


def load_bundle(path=BUNDLE):
    import joblib
    try:
        b = joblib.load(path)
    except FileNotFoundError:
        raise SystemExit(f"{path} missing: {TRAIN_HINT} (rangecast train)") from None
    if b.get("version") != VERSION:
        raise SystemExit(f"{path} is {b.get('version')}, this code is {VERSION}: {TRAIN_HINT} (rangecast train)")
    return b


def symbols_of(bundle):
    """The symbols a bundle was fit on (*_mkt depends on the set); bundles before R13 carry none and mean the 15."""
    return bundle.get("symbols", PC.TICKERS)


def emission_mask(frames, market=None):
    """(symbol, as_of_session) -> emit, reason: whether live predict gives a row for that session, from data up to it.
    The single emission policy of predict_rows and of the R13 scoring. reason is "" or, first match: low_contributors,
    har_window_incomplete, seam (a daily move above the sync band in the last SEAM_SESSIONS sessions)."""
    x = features(frames, market)
    low = contributors(frames, market) < min_contributors(len(frames if market is None else market))
    out = {}
    for s, f in frames.items():
        finite = np.isfinite(x.loc[s].to_numpy(dtype=float)).all(axis=1)
        jump = (f["close"].pct_change(fill_method=None).abs() > ret_band_of(s)).astype(float)
        seam = jump.rolling(SEAM_SESSIONS, min_periods=1).max().to_numpy() > 0
        reason = np.select([low.reindex(f.index).to_numpy(dtype=bool), ~finite, seam],
                           ["low_contributors", "har_window_incomplete", "seam"], default="")
        out[s] = pd.DataFrame({"emit": reason == "", "reason": reason}, index=f.index)
    return pd.concat(out, names=KEY)


def attach_guests(frames, guests, stock_dir=None):
    """frames plus the guests, each put on the host calendar, so a guest can neither add a session nor shift one.
    A guest whose prices cannot be read is reported and left out: it never costs the hosts their forecast."""
    index = next(iter(frames.values())).index
    out = dict(frames)
    for s in guests:
        try:
            f = load_ohlcv(s, stock_dir)[[*PC.PRICE_COLS, PC.VOLUME_COL]].astype(np.float64)
            out[s] = f.reindex(index).rename_axis("session_date")
        except Exception as e:
            print(f"rangecast: no row for guest {s}: {e!r}")
    return out


def predict_rows(fr, bundle, created_at=None):
    """range_forecast tuples for the newest session of the frames, for the symbols emission_mask lets through: a symbol
    whose HAR window is incomplete or holds a re-based move gets no row, and below the market share nobody does."""
    from datetime import datetime, timezone
    created_at = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    market = bundle.get("symbols")                       # frames outside the bundle's symbols are guests
    x = features(fr, market)
    mask = emission_mask(fr, market)
    out = []
    for s, f in fr.items():
        base = f.index[-1]
        if not mask.at[(s, base), "emit"]:
            continue
        mine = x.loc[s]
        hist = mine[np.isfinite(mine.to_numpy(dtype=float)).all(axis=1)].tail(RISK_WINDOW)
        for h in HORIZONS:
            sig = sigma(bundle[h]["model"], hist[FEATS])
            lo, hi = band(sig[-1:], bundle[h]["z"], h, limit_of(s))
            out.append((s, str(pd.Timestamp(base).date()), h, float(f["close"].iloc[-1]), float(np.expm1(lo[0])), float(np.expm1(hi[0])),
                        float(sig[-1]), risk_level(sig), VERSION, created_at, sigma_percentile(sig)))
    return out


def write_rows(c, rows):
    """Insert the rows not stored yet (a stored forecast is never rewritten); returns how many were added."""
    n = c.total_changes
    c.executemany("INSERT OR IGNORE INTO range_forecast VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    c.commit()
    return c.total_changes - n


def expected_session(now, holidays):
    """The latest session that should be stored at `now` (machine time): today from SESSION_DATA_READY on a trading day."""
    day = now.date() if now.strftime("%H:%M") >= PC.SESSION_DATA_READY else (now - pd.Timedelta(days=1)).date()
    return np.busday_offset(np.datetime64(day, "D"), 0, roll="backward", holidays=holidays)


def _predict(a):
    from ai_core.news import storage
    bundle = load_bundle(a.bundle) if a.bundle else load_bundle()
    # a bundle without "symbols" keeps the old strict path: build_panel raises when the symbols are not aligned
    panel = (build_panel_ragged(symbols_of(bundle), stock_dir=a.stock_dir) if "symbols" in bundle
             else build_panel(stock_dir=a.stock_dir))
    fr = frames_of(panel)                                    # default stock_dir: the live price store
    base = next(iter(fr.values())).index[-1]
    market = bundle.get("symbols")
    hosts = len(fr if market is None else market)
    n, need = int(contributors(fr, market).loc[base]), min_contributors(hosts)
    print(f"rangecast: base {base.date()}, {n}/{hosts} symbols contribute to *_mkt (need {need})")
    if market is not None:
        fr = attach_guests(fr, PC.RANGE_GUESTS, a.stock_dir)
    expected = expected_session(pd.Timestamp.now(), load_holidays())
    if np.datetime64(base.date(), "D") < expected:
        print(f"rangecast: WARNING newest stored session {base.date()} is older than the last closed session {expected}")
    if n < need:
        raise SystemExit(f"rangecast: only {n}/{hosts} symbols have the newest session's HAR window, no forecast")
    rows = predict_rows(fr, bundle)
    today = emission_mask(fr, market).xs(base, level="as_of_session")
    for s, reason in today.loc[~today["emit"], "reason"].items():
        print(f"rangecast: no row for {s}: {reason}")
    added = write_rows(storage.connect(a.db) if a.db else storage.connect(), rows)
    print(f"range_forecast: {added} rows added of {len(rows)} ({VERSION}, base {base.date()})")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rangecast", description=__doc__)
    ap.add_argument("cmd", choices=["eval", "train", "predict"])
    ap.add_argument("--stock-dir")
    ap.add_argument("--universe", choices=["15", "31"], default="15", help="train: which symbols")
    ap.add_argument("--out", help="train: a new bundle path (never overwritten); required for --universe 31")
    ap.add_argument("--bundle", help="predict: a candidate bundle, only together with --db")
    ap.add_argument("--db", help="predict: a scratch database for the candidate's rows")
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        if not a.stock_dir:
            ap.error("eval needs --stock-dir (a frozen snapshot)")
        out = report(evaluate(build_panel(stock_dir=a.stock_dir)))
        paths.RANGECAST.mkdir(parents=True, exist_ok=True)
        (paths.RANGECAST / "eval.md").write_text(out)
        print(out)
        return
    if a.cmd == "predict":
        if bool(a.bundle) != bool(a.db):
            ap.error("--bundle and --db go together")
        _predict(a)
        return
    import joblib
    if a.universe == "31" and not a.out:
        ap.error("--universe 31 needs --out")
    if a.out and Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: train --out never overwrites a file")
    panel = (build_panel_ragged(PC.UNIVERSE31, stock_dir=a.stock_dir) if a.universe == "31"
             else build_panel(stock_dir=a.stock_dir))
    out = Path(a.out) if a.out else BUNDLE
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(train_bundle(frames_of(panel)), out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
