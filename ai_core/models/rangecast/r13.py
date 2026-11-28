"""R13: is rangecast on 31 symbols worth deploying without making the 15 live ones worse than allowed?

Two arms on one snapshot and one calendar: har31 (fit on all 31) and har15 (the same protocol on the 15 frames of the
same panel). The gates are read on the rows live predict would give (rangecast.emission_mask); the R11 mask is reported
beside them and decides nothing. Rules: docs/reports/rangecast31_preregistration.md. Scored once: a run directory with
SCORED blocks every later run.

Use: python -m ai_core.models.rangecast.r13 --snapshot D --out-root D --dataset-id ID --code-sha256 H
     python -m ai_core.models.rangecast.r13 --code-hash
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ai_core import paths
from ai_core.models.mmf import config as MC
from ai_core.models.rangecast import rangecast as R
from ai_core.prices import config as PC
from ai_core.prices.data import build_panel_ragged
from ai_core.prices.snapshot import MANIFEST, _check_files
from ai_core.prices.splits import Fold, folds_from_config
from ai_core.prices.validation import load_holidays

BLOCK, N_BOOT, SEED = 20, 2000, 0
COVERAGE = (0.75, 0.85)
G1_VERDICT = "Dùng được"
G3_MARGIN = 0.0002
G4_KEEP = 0.98
G5_EMIT = 0.98
EXPANSION16 = [s for s in PC.UNIVERSE31 if s not in PC.TICKERS]
GROUPS31 = {"production15": PC.TICKERS, "expansion16": EXPANSION16}
KEYS = ["symbol", "as_of_session", "fold"]
CODE_FILES = ("models/rangecast/rangecast.py", "models/rangecast/r13.py", "models/mmf/evaluate.py", "models/mmf/config.py",
              "prices/config.py", "prices/data.py", "prices/labels.py", "prices/splits.py", "prices/stats.py",
              "prices/snapshot.py", "prices/validation.py")


def folds():
    return [*folds_from_config(), *(Fold(n, *map(pd.Timestamp, e)) for n, *e in MC.BACK_FOLDS)]


def code_hashes():
    root = paths.ROOT / "ai_core"
    out = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in CODE_FILES}
    out["combined"] = hashlib.sha256("".join(f"{f}:{out[f]}\n" for f in CODE_FILES).encode()).hexdigest()
    return out


# --- bootstrap and pairing --------------------------------------------------------------------------------------------
def fold_block_indices(lengths, block, rng):
    """Indices into the concatenation of the folds: inside each fold a moving block bootstrap that does not wrap."""
    out, offset = [], 0
    for n in lengths:
        if n < block:
            raise ValueError(f"a fold has {n} days, fewer than the block of {block}")
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        out.append(offset + (starts[:, None] + np.arange(block)[None, :]).ravel()[:n])
        offset += n
    return np.concatenate(out)


def fold_block_diff(a, b, dates, folds, n=N_BOOT, seed=SEED, block=BLOCK):
    """(mean, lo, hi) of a - b: averaged per date, then blocks resampled inside each fold, so no block crosses a fold
    boundary or the gap between folds; a fold weighs as many days as it has. lo/hi are the 2.5 and 97.5 percentiles.
    Limit of a non-circular block: the days at both ends of a fold are drawn less often than the middle ones."""
    d = pd.DataFrame({"d": np.asarray(a, dtype=float) - np.asarray(b, dtype=float), "date": np.asarray(dates),
                      "fold": np.asarray(folds)})
    daily = d.groupby(["fold", "date"], sort=True)["d"].mean()
    if daily.index.get_level_values("date").duplicated().any():
        raise ValueError("a date belongs to two folds")
    values = daily.to_numpy()
    lengths = daily.groupby(level="fold").size().to_numpy()
    rng = np.random.default_rng(seed)
    boot = np.array([values[fold_block_indices(lengths, block, rng)].mean() for _ in range(n)])
    return float(values.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def compare_subset(pairs31, pairs15, symbols, h):
    """pinball(31) - pinball(15) over a set of common pairs built beforehand; refuses anything that is not one to one."""
    sides = []
    for p in (pairs31, pairs15):
        p = p[(p["h"] == h) & p["symbol"].isin(symbols)]
        if p.duplicated(KEYS).any():
            raise ValueError(f"h={h}: duplicate keys")
        if not np.isfinite(p[["pb", "r"]].to_numpy(dtype=float)).all():
            raise ValueError(f"h={h}: non-finite loss or return")
        sides.append(p.set_index(KEYS).sort_index())
    a, b = sides
    if not len(a) or not a.index.equals(b.index):
        raise ValueError(f"h={h}: the two arms do not hold the same pairs ({len(a)} and {len(b)} rows)")
    if not np.allclose(a["r"], b["r"], rtol=0, atol=1e-12):
        raise ValueError(f"h={h}: realised returns differ between the arms")
    mean, lo, hi = fold_block_diff(a["pb"], b["pb"], a.index.get_level_values("as_of_session"),
                                   a.index.get_level_values("fold"))
    return {"mean": mean, "lo": lo, "hi": hi, "n": len(a), "n_days": a.index.get_level_values("as_of_session").nunique()}


def pair_sets(emitted31, emitted15):
    """Boolean series over the same eligible keys -> the keys (both, only15, only31, neither)."""
    if not emitted31.index.equals(emitted15.index):
        raise ValueError("the two arms have different eligible keys")
    i = emitted31.index
    a, b = emitted31.to_numpy(dtype=bool), emitted15.to_numpy(dtype=bool)
    return i[a & b], i[~a & b], i[a & ~b], i[~a & ~b]


# --- eligible, emitted, scored ----------------------------------------------------------------------------------------
def eligible_rows(frames, h, fold_list):
    """Per symbol and eval session of a fold: reason "" when its label is valid and ends inside the block, else why not.
    Fixed by calendar and prices before any emission filter."""
    lab = R.targets(frames, h).reset_index()
    first = {s: f["close"].first_valid_index() for s, f in frames.items()}
    out = []
    for f in fold_list:
        w = lab[(lab["as_of_session"] > f.calib_end) & (lab["as_of_session"] <= f.eval_end)]
        listed = w["as_of_session"] >= w["symbol"].map(first)
        reason = np.select([~listed, w["status"] != "ok", ~(w["label_end_date"] <= f.eval_end)],
                           ["not_listed", w["status"], "crosses_block_end"], default="")
        out.append(w[["symbol", "as_of_session"]].assign(fold=f.name, h=h, reason=reason))
    return pd.concat(out, ignore_index=True)


def _arm(frames, fold_list, eligible):
    """One arm: its eval rows (every arm of eval_fold, the R11 usable mask) and the eligible table with emit and scored."""
    rows = pd.concat([R.eval_fold(R.frame(frames, h), h, f) for h in R.HORIZONS for f in fold_list], ignore_index=True)
    rows["pb"] = R.pinball(rows["r"], rows["lo"], R.Q[0]) + R.pinball(rows["r"], rows["hi"], R.Q[1])
    elig = eligible[(eligible["reason"] == "") & eligible["symbol"].isin(list(frames))].drop(columns="reason")
    mask = R.emission_mask(frames)
    at = pd.MultiIndex.from_frame(elig[["symbol", "as_of_session"]])
    elig = elig.assign(emit=mask["emit"].reindex(at).fillna(False).to_numpy(dtype=bool))
    key = [*KEYS, "h"]
    finite = np.isfinite(rows[["lo", "hi", "r", "pb"]].to_numpy(dtype=float)).all(axis=1)
    har = rows[(rows["arm"] == "har")]
    naive = rows[(rows["arm"] == "naive20")]
    for part, name in ((har, "har"), (naive, "naive20")):
        if part.duplicated(key).any():
            raise ValueError(f"{name}: more than one scored record for a key")
    har = har.assign(ok=finite[har.index])[[*key, "r", "lo", "hi", "pb", "ok"]]
    naive = naive.assign(naive_ok=finite[naive.index], naive_pb=naive["pb"])[[*key, "naive_pb", "naive_ok"]]
    elig = elig.merge(har, on=key, how="left").merge(naive, on=key, how="left")
    elig["scored"] = elig["emit"] & elig["ok"].eq(True) & elig["naive_ok"].eq(True)
    return rows, elig


def _score(g):
    if not len(g):
        return {"n": 0, "n_days": 0, "coverage": float("nan"), "below": float("nan"), "above": float("nan"),
                "width_pct": float("nan"), "pinball": float("nan")}
    return {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in R._score(g).items()}


def compute(frames, fold_list=None):
    """Both arms in memory: metrics for grade() plus the tables of the report. frames = the 31 of one panel."""
    fold_list = folds() if fold_list is None else fold_list
    frames15 = {s: frames[s] for s in PC.TICKERS}
    eligible = pd.concat([eligible_rows(frames, h, fold_list) for h in R.HORIZONS], ignore_index=True)
    rows31, elig31 = _arm(frames, fold_list, eligible)
    rows15, elig15 = _arm(frames15, fold_list, eligible)
    counts, primary, by_symbol = {}, [], []
    for arm, elig, groups in (("har31", elig31, GROUPS31), ("har15", elig15, {"production15": PC.TICKERS})):
        counts[arm] = {}
        for g, symbols in groups.items():
            counts[arm][g] = {}
            for h in R.HORIZONS:
                e = elig[(elig["h"] == h) & elig["symbol"].isin(symbols)]
                s = e[e["emit"] & e["scored"]]
                counts[arm][g][h] = {"eligible": len(e), "emitted": int(e["emit"].sum()), "scored": len(s)}
                primary.append({"arm": arm, "group": g, "h": h, **counts[arm][g][h], **_score(s)})
                by_symbol += [{"arm": arm, "h": h, "symbol": sym, **_score(m)} for sym, m in s.groupby("symbol")]
    g1, g1_detail = {}, []
    for h in R.HORIZONS:
        s = elig31[(elig31["h"] == h) & elig31["scored"]]
        mean, lo, hi = fold_block_diff(s["pb"], s["naive_pb"], s["as_of_session"], s["fold"])
        g1[f"cov{h}"], g1[f"d{h}_hi"] = _score(s)["coverage"], hi
        g1_detail.append({"h": h, "so_sanh": "har - naive20", "n": len(s), "coverage": _score(s)["coverage"], "mean": mean,
                          "lo": lo, "hi": hi})
    g2 = {g: {r["h"]: r["coverage"] for r in primary if r["arm"] == "har31" and r["group"] == g} for g in GROUPS31}
    g3, g3_detail, g4, pair_counts, unpaired = {}, [], {}, {}, []
    for h in R.HORIZONS:
        a, b = (e[(e["h"] == h) & e["symbol"].isin(PC.TICKERS)].set_index(KEYS).sort_index() for e in (elig31, elig15))
        both, only15, only31, neither = pair_sets(a["emit"] & a["scored"], b["emit"] & b["scored"])
        pair_counts[h] = {"both": len(both), "only15": len(only15), "only31": len(only31), "neither": len(neither)}
        g4[h] = {"both": len(both), "only15": len(only15)}
        for name, keys in (("only15", only15), ("only31", only31), ("neither", neither)):
            unpaired.append(keys.to_frame(index=False).assign(set=name, h=h))
        cmp = compare_subset(a.loc[both].reset_index(), b.loc[both].reset_index(), PC.TICKERS, h)
        g3[h] = cmp["hi"]
        g3_detail.append({"h": h, "so_sanh": "har31 - har15", **cmp})
    r11 = [{"arm": arm, "group": g, "h": h, **_score(m[(m["arm"] == "har") & (m["h"] == h) & m["symbol"].isin(syms)])}
           for arm, m, groups in (("har31", rows31, GROUPS31), ("har15", rows15, {"production15": PC.TICKERS}))
           for g, syms in groups.items() for h in R.HORIZONS]
    excluded = (eligible[eligible["reason"] != ""].groupby(["h", "symbol", "reason"]).size().rename("rows").reset_index()
                .to_dict("records"))
    metrics = {"counts": counts, "g1": g1, "g2": g2, "g3": g3, "g4": g4}
    return {"metrics": metrics, "primary": primary, "by_symbol": by_symbol, "g1_detail": g1_detail, "g3_detail": g3_detail,
            "pair_counts": pair_counts, "r11_mask": r11, "excluded": excluded, "rows31": rows31, "rows15": rows15,
            "elig31": elig31, "elig15": elig15, "unpaired": pd.concat(unpaired, ignore_index=True)}


# --- grade ------------------------------------------------------------------------------------------------------------
def _numbers(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _numbers(v)
    else:
        yield x


def grade(metrics):
    """PASS / FAIL / INVALID from the raw numbers. INVALID (read first): a number is missing or not finite, or the
    scored rows do not reconcile with the emitted ones. FAIL: they reconcile and a gate is not met."""
    try:
        if not all(np.isfinite(float(v)) for v in _numbers(metrics)):
            return {"outcome": "INVALID", "gates": {}, "reasons": ["a metric is not finite"]}
        counts = metrics["counts"]
        need = [("har31", g) for g in GROUPS31] + [("har15", "production15")]
        bad = [f"{a} {g} h={h}: eligible={c['eligible']} emitted={c['emitted']} scored={c['scored']}"
               for a, g in need for h in R.HORIZONS for c in [counts[a][g][h]]
               if c["scored"] != c["emitted"] or not 0 < c["emitted"] <= c["eligible"]]
        if bad:
            return {"outcome": "INVALID", "gates": {}, "reasons": bad}
        g1 = metrics["g1"]
        verdict = R.verdict(g1["cov2"], g1["cov5"], g1["d2_hi"], g1["d5_hi"])
        rate = {f"{g} h={h}": counts["har31"][g][h]["emitted"] / counts["har31"][g][h]["eligible"]
                for g in GROUPS31 for h in R.HORIZONS}
        cover = {f"{g} h={h}": metrics["g2"][g][h] for g in GROUPS31 for h in R.HORIZONS}
        margin = {f"h={h}": metrics["g3"][h] for h in R.HORIZONS}
        keep = {f"h={h}": metrics["g4"][h]["both"] / (metrics["g4"][h]["both"] + metrics["g4"][h]["only15"])
                for h in R.HORIZONS}
        gates = {"G1": {"ok": verdict == G1_VERDICT, "verdict": verdict},
                 "G2": {"ok": all(COVERAGE[0] <= v <= COVERAGE[1] for v in cover.values()), "values": cover},
                 "G3": {"ok": all(v <= G3_MARGIN for v in margin.values()), "values": margin},
                 "G4": {"ok": all(v >= G4_KEEP for v in keep.values()), "values": keep},
                 "G5": {"ok": all(v >= G5_EMIT for v in rate.values()), "values": rate}}
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        return {"outcome": "INVALID", "gates": {}, "reasons": [f"missing or malformed metric: {e!r}"]}
    failed = [k for k, v in gates.items() if not v["ok"]]
    return {"outcome": "FAIL" if failed else "PASS", "gates": gates, "reasons": [f"{k} not met" for k in failed]}


# --- the single run ---------------------------------------------------------------------------------------------------
def load_inputs(snapshot_dir):
    """(frames of the 31 on one calendar, dataset_id); ValueError when the snapshot is not what the rules require."""
    d = Path(snapshot_dir)
    manifest = json.loads((d / MANIFEST).read_text())
    if sorted(manifest["tickers"]) != PC.UNIVERSE31:
        raise ValueError(f"snapshot symbols differ from UNIVERSE31: {sorted(set(manifest['tickers']) ^ set(PC.UNIVERSE31))}")
    _check_files(d, manifest, "r13")
    holidays = load_holidays()
    panel = build_panel_ragged(PC.UNIVERSE31, stock_dir=d, holidays=holidays)
    off = [str(x.date()) for x in panel.dates if x.weekday() >= 5 or np.datetime64(x.date(), "D") in holidays]
    count = sum(panel.ohlcv[s]["close"].notna().astype(int) for s in PC.UNIVERSE31)
    thin = [str(x.date()) for x in count.index[count < R.min_contributors(len(PC.UNIVERSE31))]]
    if off or thin:
        raise ValueError(f"calendar check failed: weekend/holiday dates {off[:10]}, dates with too few symbols {thin[:10]}")
    return R.frames_of(panel), manifest["dataset_id"]


def _markdown(title, out, arm):
    md = lambda rows: pd.DataFrame(rows).to_markdown(index=False, floatfmt=".6f")     # noqa: E731
    mine = lambda rows: [r for r in rows if r["arm"] == arm]                         # noqa: E731
    return (f"# {title}\n\n## Chấm chính (hàng live sẽ phát)\n\n{md(mine(out['primary']))}\n\n"
            f"## Theo mã (chấm chính)\n\n{md(mine(out['by_symbol']))}\n\n"
            f"## Đối chiếu mask R11 (không dùng để quyết định)\n\n{md(mine(out['r11_mask']))}\n")


def run(snapshot_dir, out_root, dataset_id, code_sha256):
    """Score R13 once. dataset_id and code_sha256 are the values locked in the preregistration: anything else is refused
    before scoring. Nothing is written or printed until both arms are done; SCORED is the first file of the run."""
    out_root = Path(out_root)
    done = sorted(out_root.glob("*/SCORED"))
    if done:
        raise SystemExit(f"R13 was already scored: {done[0]} (SCORED); it is not run again")
    frames, found = load_inputs(snapshot_dir)
    hashes = code_hashes()
    for name, locked, got in (("dataset_id", dataset_id, found), ("code_sha256", code_sha256, hashes["combined"])):
        if got != locked:
            raise SystemExit(f"R13 not run: {name} is {got}, the preregistration locked {locked}")
    out = compute(frames, folds())
    result = grade(out["metrics"])
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{dataset_id[:8]}"
    config = {"folds": [[f.name, *(str(x.date()) for x in f[1:])] for f in folds()], "hold": R.HOLD,
              "min_mkt_share": R.MIN_MKT_TENTHS / 10, "bootstrap": "non-circular moving block inside each fold, per-date means",
              "block": BLOCK, "n": N_BOOT, "seed": SEED, "coverage": list(COVERAGE), "g1_verdict": G1_VERDICT,
              "g3_margin": G3_MARGIN, "g4_keep": G4_KEEP, "g5_emit": G5_EMIT}
    keys = ("metrics", "primary", "by_symbol", "g1_detail", "g3_detail", "pair_counts", "r11_mask", "excluded")
    text = json.dumps({"run_id": run_id, "dataset_id": dataset_id, "scored_at": now.isoformat(timespec="seconds"),
                       "outcome": result["outcome"], "gates": result["gates"], "reasons": result["reasons"],
                       "code_sha256": hashes, "config": config, **{k: out[k] for k in keys}},
                      indent=2, ensure_ascii=False)
    pages = {arm: _markdown(f"R13 {arm}", out, arm) for arm in ("har31", "har15")}
    d = out_root / run_id
    d.mkdir(parents=True, exist_ok=False)
    (d / "SCORED").write_text(f"{now.isoformat(timespec='seconds')} {dataset_id} {hashes['combined']}\n")
    (d / "result.json").write_text(text)
    (d / "eval31.md").write_text(pages["har31"])
    (d / "eval15.md").write_text(pages["har15"])
    out["rows31"].to_parquet(d / "rows31.parquet", index=False)
    out["rows15"].to_parquet(d / "rows15.parquet", index=False)
    out["unpaired"].to_parquet(d / "pair_sets.parquet", index=False)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(prog="r13", description=__doc__.split("\n\n")[0])
    ap.add_argument("--snapshot")
    ap.add_argument("--out-root")
    ap.add_argument("--dataset-id", help="the full dataset_id locked in the preregistration")
    ap.add_argument("--code-sha256", help="the combined code hash locked in the preregistration")
    ap.add_argument("--code-hash", action="store_true", help="print the code hashes to write into the preregistration")
    a = ap.parse_args(argv)
    if a.code_hash:
        print(json.dumps(code_hashes(), indent=2))
        return
    if not all((a.snapshot, a.out_root, a.dataset_id, a.code_sha256)):
        ap.error("--snapshot, --out-root, --dataset-id and --code-sha256 are required")
    d = run(a.snapshot, a.out_root, a.dataset_id, a.code_sha256)
    print(f"R13: {json.loads((d / 'result.json').read_text())['outcome']} -> {d}")


if __name__ == "__main__":
    main()
