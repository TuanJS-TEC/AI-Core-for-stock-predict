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

from ai_core import paths
from ai_core.models.rangecast import rangecast as R
from ai_core.prices.data import build_panel_ragged
from ai_core.prices.splits import split_samples

P = (0.20, 0.50, 0.80)
TOL = 0.03
LEVELS = paths.RANGECAST / "levels.json"     # the live numbers; no file = nothing pushed (R16 must have passed to make it)
Z_TOL = 1e-3                                 # recomputed band quantiles may differ from the bundle's by this much
R16_CODE_SHA256 = "c749e87b29b1772f93a8b46bab10e9df99a3a1baa62ca8adab9e52d798bea000"     # the code R16 scored


def z_levels(r, sig):
    return [float(q) for q in np.quantile(np.asarray(r, dtype=float) / np.asarray(sig, dtype=float), P)]


def level_pcts(sigma, z, lo_pct, hi_pct):
    """(n, 3) simple returns on the close, kept inside each row's own band."""
    raw = np.expm1(np.outer(np.asarray(sigma, dtype=float), z))
    return np.clip(raw, np.asarray(lo_pct, dtype=float).reshape(-1, 1), np.asarray(hi_pct, dtype=float).reshape(-1, 1))


def compute(frames, fold_list=None):
    """Per h and fold: fit on train + tune, the levels from calib, measured on the eval rows live predict would emit
    (the same split as rangecast.eval_fold). pooled counts over every row of every fold."""
    from ai_core.models.rangecast.r13 import eligible_rows, folds     # not at module level: the live push imports us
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
    from ai_core.models.rangecast.r13 import load_inputs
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


# --- the live numbers -------------------------------------------------------------------------------------------------
def live_levels(frames, bundle):
    """{h: [z20, z50, z80]} on the calibration block the bundle's own two quantiles came from (train_bundle's last HOLD
    sessions). ValueError when those two can no longer be reproduced: the stored history moved under the bundle."""
    fr = {s: f.loc[:bundle["cutoff"]] for s, f in frames.items()}
    out = {}
    for h in R.HORIZONS:
        d = R.frame(fr, h)
        d = d[d["usable"]]
        new = d[d["as_of_session"] >= np.sort(d["as_of_session"].unique())[-R.HOLD]]
        sig = R.sigma(bundle[h]["model"], new[R.FEATS])
        got = R.z_quantiles(new["r"], sig)
        if not np.allclose(got, bundle[h]["z"], rtol=0, atol=Z_TOL):
            raise ValueError(f"h={h}: the calibration block now gives {got}, the bundle holds {bundle[h]['z']}")
        out[h] = z_levels(new["r"], sig)
    return out


def _increasing(x, n):
    a = np.asarray(x, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all() or not (np.diff(a) > 0).all():
        raise ValueError(f"expected {n} increasing numbers, got {x}")
    return [float(v) for v in a]


def load_levels(path=LEVELS, bundle_path=R.BUNDLE, version=R.VERSION):
    """{h: {"z", "band"}} when the file belongs to this very bundle, else None. Never raises: the push of the bands must
    not depend on this file."""
    try:
        text = Path(path).read_text()
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        print(f"levels: WARNING {path} not used: {e}")
        return None
    try:
        data = json.loads(text)
        if data["model_version"] != version:
            raise ValueError(f"it is for {data['model_version']}, not {version}")
        if data["bundle_sha256"] != hashlib.sha256(Path(bundle_path).read_bytes()).hexdigest():
            raise ValueError("it was made from another bundle")
        out = {h: {"z": _increasing(data["z"][str(h)], 3), "band": _increasing(data["band"][str(h)], 2)} for h in R.HORIZONS}
        for h, v in out.items():
            if not (v["band"][0] < v["z"][0] and v["z"][-1] < v["band"][1]):
                raise ValueError(f"h={h}: the levels are not inside the band quantiles")
        return out
    except Exception as e:      # any broken content: the push must go on
        print(f"levels: WARNING {path} not used: {e!r}")
        return None


def _make(result_dir):
    result = json.loads((Path(result_dir) / "result.json").read_text())
    if result["outcome"] != "PASS":
        raise SystemExit(f"levels.json is only made after a PASS, {result_dir} says {result['outcome']}")
    if result.get("code_sha256") != R16_CODE_SHA256:
        raise SystemExit(f"{result_dir} is not the R16 run: its code_sha256 is not the one R16 locked")
    bundle = R.load_bundle()
    z = live_levels(R.frames_of(build_panel_ragged(R.symbols_of(bundle))), bundle)
    LEVELS.write_text(json.dumps({
        "model_version": bundle["version"], "r16_run_id": result["run_id"], "bundle_sha256": hashlib.sha256(R.BUNDLE.read_bytes()).hexdigest(),
        "cutoff": bundle["cutoff"], "z": {str(h): z[h] for h in R.HORIZONS},
        "band": {str(h): list(bundle[h]["z"]) for h in R.HORIZONS}}, indent=2) + "\n")
    print(f"wrote {LEVELS}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="levels", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="score R16 once, with the values locked in the preregistration")
    for name in ("--snapshot", "--out-root", "--dataset-id", "--code-sha256"):
        e.add_argument(name, required=True)
    sub.add_parser("code-hash", help="print the code hash to write into the preregistration")
    m = sub.add_parser("make", help="write levels.json from the live bundle, after a PASS")
    m.add_argument("--result", required=True, help="the R16 run directory")
    a = ap.parse_args(argv)
    if a.cmd == "code-hash":
        print(code_sha256())
        return
    if a.cmd == "make":
        _make(a.result)
        return
    d = run(a.snapshot, a.out_root, a.dataset_id, a.code_sha256)
    print(f"R16: {json.loads((d / 'result.json').read_text())['outcome']} -> {d}")


if __name__ == "__main__":
    main()
