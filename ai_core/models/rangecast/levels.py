"""R16: the closes a forecast puts at probability 20%, 50% and 80% ("at or below"), inside rangecast's 80% band.

A level is close * exp(z_p * sigma_hat), z_p the empirical quantile of r / sigma_hat on the calibration block, the same
source as the band's two edges. The model, the bundle and the stored forecasts are untouched.
Design: docs/superpowers/specs/2026-12-03-rangecast-levels-design.md; rules: docs/reports/rangelevels_preregistration.md.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ai_core.models.rangecast import rangecast as R
from ai_core.models.rangecast.r13 import eligible_rows, folds, load_inputs
from ai_core.prices.splits import split_samples

P = (0.20, 0.50, 0.80)
TOL = 0.03


def z_levels(r, sig):
    return [float(q) for q in np.quantile(np.asarray(r, dtype=float) / np.asarray(sig, dtype=float), P)]


def level_pcts(sigma, z, lo_pct, hi_pct):
    """(n, 3) simple returns on the close, kept inside each row's own band."""
    raw = np.expm1(np.outer(np.asarray(sigma, dtype=float), z))
    return np.clip(raw, np.asarray(lo_pct, dtype=float).reshape(-1, 1), np.asarray(hi_pct, dtype=float).reshape(-1, 1))


def compute(frames, fold_list=None):
    """Per h and fold: fit on train + tune, the levels from calib, measured on the eval rows live predict would emit
    (the same split as rangecast.eval_fold). pooled counts over every row of every fold."""
    fold_list = folds() if fold_list is None else fold_list
    mask = R.emission_mask(frames)
    pooled, by_fold = [], []
    for h in R.HORIZONS:
        d = R.frame(frames, h)
        eligible = eligible_rows(frames, h, fold_list)
        eligible = eligible[eligible["reason"] == ""]
        hits_all = []
        for f in fold_list:
            b = split_samples(d[d["usable"]], f)
            fitted = pd.concat([b["train"], b["tune"]])
            model = R.fit(fitted[R.FEATS], fitted["logrv"])
            calib_sig = R.sigma(model, b["calib"][R.FEATS])
            z, band_z = z_levels(b["calib"]["r"], calib_sig), R.z_quantiles(b["calib"]["r"], calib_sig)
            at = pd.MultiIndex.from_frame(b["eval"][R.KEY])
            live = pd.MultiIndex.from_frame(eligible.loc[eligible["fold"] == f.name, R.KEY])
            rows = b["eval"][at.isin(live) & mask["emit"].reindex(at).fillna(False).to_numpy(dtype=bool)]
            sig = R.sigma(model, rows[R.FEATS])
            lo, hi = R.band(sig, band_z, h)
            r = rows["r"].to_numpy(dtype=float)
            hits = r[:, None] <= np.log1p(level_pcts(sig, z, np.expm1(lo), np.expm1(hi)))
            hits_all.append(hits)
            by_fold += [{"h": h, "fold": f.name, "p": p, "n": len(r), "realized": float(hits[:, k].mean()), "z": z[k],
                         "mean_r": float(r.mean())} for k, p in enumerate(P)]
        hits = np.vstack(hits_all)
        pooled += [{"h": h, "p": p, "n": len(hits), "realized": float(hits[:, k].mean())} for k, p in enumerate(P)]
    return {"pooled": pooled, "by_fold": by_fold}


def grade(pooled):
    """PASS when every (h, level) is within TOL of its nominal share; INVALID (read first) when a row is missing, empty
    or not finite."""
    got = [(x.get("h"), x.get("p")) for x in pooled]
    if sorted(got) != sorted((h, p) for h in R.HORIZONS for p in P) or not all(
            x["n"] > 0 and np.isfinite(x["realized"]) for x in pooled):
        return {"outcome": "INVALID", "reasons": ["a level is missing, empty or not finite"]}
    reasons = [f"h={x['h']} p={x['p']}: realized {x['realized']:.4f}" for x in pooled
               if abs(x["realized"] - x["p"]) > TOL + 1e-12]
    return {"outcome": "FAIL" if reasons else "PASS", "reasons": reasons}


# --- the single run ---------------------------------------------------------------------------------------------------
def code_sha256():
    here = Path(__file__).parent
    return hashlib.sha256(b"".join((here / f).read_bytes() for f in ("rangecast.py", "levels.py"))).hexdigest()


def run(snapshot_dir, out_root, dataset_id, code_sha):
    """Score R16 once. dataset_id and code_sha are the values locked in the preregistration: anything else is refused
    before scoring. Nothing is written until the numbers exist; SCORED is the first file of the run."""
    out_root = Path(out_root)
    done = sorted(out_root.glob("*/SCORED"))
    if done:
        raise SystemExit(f"R16 was already scored: {done[0]} (SCORED); it is not run again")
    frames, found = load_inputs(snapshot_dir)
    for name, locked, got in (("dataset_id", dataset_id, found), ("code_sha256", code_sha, code_sha256())):
        if got != locked:
            raise SystemExit(f"R16 not run: {name} is {got}, the preregistration locked {locked}")
    out = compute(frames)
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{dataset_id[:8]}"
    text = json.dumps({"run_id": run_id, "dataset_id": dataset_id, "scored_at": now.isoformat(timespec="seconds"),
                       "code_sha256": code_sha, **grade(out["pooled"]), **out}, indent=2, ensure_ascii=False)
    d = out_root / run_id
    d.mkdir(parents=True, exist_ok=False)
    (d / "SCORED").write_text(f"{now.isoformat(timespec='seconds')} {dataset_id} {code_sha}\n")
    (d / "result.json").write_text(text)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(prog="levels", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="score R16 once, with the values locked in the preregistration")
    for name in ("--snapshot", "--out-root", "--dataset-id", "--code-sha256"):
        e.add_argument(name, required=True)
    sub.add_parser("code-hash", help="print the code hash to write into the preregistration")
    a = ap.parse_args(argv)
    if a.cmd == "code-hash":
        print(code_sha256())
        return
    d = run(a.snapshot, a.out_root, a.dataset_id, a.code_sha256)
    print(f"R16: {json.loads((d / 'result.json').read_text())['outcome']} -> {d}")


if __name__ == "__main__":
    main()
