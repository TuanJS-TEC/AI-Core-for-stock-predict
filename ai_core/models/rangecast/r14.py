"""R14: may the 31-symbol rangecast protocol also serve guest symbols it is not fit on?

Each R13 fold: regression and quantiles from the hosts (UNIVERSE31) alone, as R13's har31 arm; the guests are then scored
on that fold's eval block, on the rows live predict would give. The two groups (HOSE, HNX) are graded separately.
Rules: docs/reports/rangecast_guests_preregistration.md. Scored once: a run directory with SCORED blocks every later run.

Use: python -m ai_core.models.rangecast.r14 --hosts D --guests D --out-root D --hosts-id ID --guests-id ID --code-sha256 H
     python -m ai_core.models.rangecast.r14 --code-hash
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ai_core import paths
from ai_core.models.rangecast import r13
from ai_core.models.rangecast import rangecast as R
from ai_core.prices import config as PC
from ai_core.prices.snapshot import MANIFEST, _check_files
from ai_core.prices.splits import split_samples

GROUPS = {"hose4": [s for s in PC.GUEST_CANDIDATES if s not in PC.HNX], "hnx3": list(PC.HNX)}
COVERAGE = (0.75, 0.85)
K3_EMIT = 0.98                      # per group x h and per symbol x h
KEYS = ["symbol", "as_of_session", "fold", "h"]
MIN_BLOCK_STARTS = 2                # per fold; with one start a fold adds the same block to every resample
CODE_FILES = (*r13.CODE_FILES, "models/rangecast/r14.py")


def code_hashes():
    root = paths.ROOT / "ai_core"
    out = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in CODE_FILES}
    out["combined"] = hashlib.sha256("".join(f"{f}:{out[f]}\n" for f in CODE_FILES).encode()).hexdigest()
    return out


# --- K2 bootstrap -----------------------------------------------------------------------------------------------------
def block_starts(positions, block=r13.BLOCK):
    """positions = sorted calendar positions of a fold's paired days. Indices into them at which `block` consecutive
    sessions begin: a block never joins the two sides of a missing session."""
    p = np.asarray(positions, dtype=int)
    if len(p) < block:
        return np.array([], dtype=int)
    return np.flatnonzero(p[block - 1:] - p[:len(p) - block + 1] == block - 1)


def session_block_diff(a, b, dates, folds, sessions, fold_names, n=r13.N_BOOT, seed=r13.SEED, block=r13.BLOCK):
    """(mean, lo, hi, counts) of a - b, averaged per date; blocks of consecutive sessions resampled inside each fold, a
    fold weighing as many days as it has pairs. counts: per fold the paired days and the valid block starts. All three
    numbers are NaN when a fold has fewer than MIN_BLOCK_STARTS. Without holes the draws are those of r13.fold_block_diff.
    Limit: a paired day in no run of `block` sessions is in the mean but never in a resample."""
    d = pd.DataFrame({"d": np.asarray(a, dtype=float) - np.asarray(b, dtype=float), "date": np.asarray(dates),
                      "fold": np.asarray(folds)})
    daily = d.groupby(["fold", "date"], sort=True)["d"].mean()
    if daily.index.get_level_values("date").duplicated().any():
        raise ValueError("a date belongs to two folds")
    values, starts, lengths, counts = [], [], [], {}
    for name in sorted(fold_names):
        mine = daily[daily.index.get_level_values("fold") == name]
        positions = sessions.get_indexer(mine.index.get_level_values("date"))
        if (positions < 0).any():
            raise ValueError(f"fold {name}: a paired day is not a session of the calendar")
        ok = block_starts(positions, block)
        counts[name] = {"paired_days": len(mine), "block_starts": len(ok)}
        values.append(mine.to_numpy()), starts.append(ok), lengths.append(len(mine))
    if any(len(ok) < MIN_BLOCK_STARTS for ok in starts):
        return float("nan"), float("nan"), float("nan"), counts
    rng, boot = np.random.default_rng(seed), []
    for _ in range(n):
        parts = []
        for v, ok, length in zip(values, starts, lengths):
            first = ok[rng.integers(0, len(ok), size=int(np.ceil(length / block)))]
            parts.append(v[(first[:, None] + np.arange(block)[None, :]).ravel()[:length]])
        boot.append(np.concatenate(parts).mean())
    return float(daily.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), counts


def unmatched(a, b):
    """Number of scoring keys held by one of two tables and not by the other."""
    return len(pd.MultiIndex.from_frame(a[KEYS]).symmetric_difference(pd.MultiIndex.from_frame(b[KEYS])))


def check_k0(hosts, guests):
    """K0, before any score: with the guests beside them, every session of every host keeps its features and emission."""
    market, both = list(hosts), {**hosts, **guests}
    for name, alone, mixed in (("features", R.features(hosts), R.features(both, market)),
                               ("emission", R.emission_mask(hosts), R.emission_mask(both, market))):
        if not mixed.reindex(alone.index).equals(alone):
            raise ValueError(f"K0: the guests change the {name} of a host; nothing is scored")


def _guest_rows(hosts, guests, h, fold_list):
    """One row per eligible (guest, eval session, fold) with the emission flag, the two bands and their pinball."""
    market, both = list(hosts), {**hosts, **guests}
    x, mask = R.features(both, market), R.emission_mask(both, market)
    returns, naive = R.targets(guests, h)["r"], R.naive_sigma(guests, h)
    every = r13.eligible_rows(guests, h, fold_list)
    eligible = every[every["reason"] == ""].drop(columns="reason")
    host_rows = R.frame(hosts, h)
    out = []
    for fold in fold_list:
        b = split_samples(host_rows[host_rows["usable"]], fold)
        fit_on = pd.concat([b["train"], b["tune"]])
        model = R.fit(fit_on[R.FEATS], fit_on["logrv"])
        z = R.z_quantiles(b["calib"]["r"], R.sigma(model, b["calib"][R.FEATS]))
        z_naive = R.z_quantiles(b["calib"]["r"], b["calib"]["naive"])
        e = eligible[eligible["fold"] == fold.name]
        at = pd.MultiIndex.from_frame(e[["symbol", "as_of_session"]])
        e = e.assign(emit=mask["emit"].reindex(at).fillna(False).to_numpy(dtype=bool),
                     why=mask["reason"].reindex(at).to_numpy(), r=returns.reindex(at).to_numpy(),
                     naive=naive.reindex(at).to_numpy())
        sig = np.full(len(e), np.nan)
        if e["emit"].any():
            sig[e["emit"].to_numpy()] = R.sigma(model, x.reindex(at[e["emit"].to_numpy()])[R.FEATS])
        limit = e["symbol"].map(R.limit_of).to_numpy(dtype=float)
        lo, hi = R.band(sig, z, h, limit)
        naive_lo, naive_hi = R.band(e["naive"], z_naive, h, limit)
        out.append(e.assign(lo=lo, hi=hi, pb=R.pinball(e["r"], lo, R.Q[0]) + R.pinball(e["r"], hi, R.Q[1]),
                            naive_pb=R.pinball(e["r"], naive_lo, R.Q[0]) + R.pinball(e["r"], naive_hi, R.Q[1])))
    rows = pd.concat(out, ignore_index=True)
    rows["scored"] = rows["emit"] & np.isfinite(rows[["lo", "hi", "r", "pb", "naive_pb"]].to_numpy(dtype=float)).all(axis=1)
    return rows, every[every["reason"] != ""]


def compute(hosts, guests, fold_list=None, groups=None):
    """Everything in memory: metrics for grade() plus the tables of the report."""
    fold_list, groups = r13.folds() if fold_list is None else fold_list, GROUPS if groups is None else groups
    check_k0(hosts, guests)
    per_h = [_guest_rows(hosts, guests, h, fold_list) for h in R.HORIZONS]
    rows = pd.concat([r for r, _ in per_h], ignore_index=True)
    sessions, names = next(iter(hosts.values())).index, [f.name for f in fold_list]
    # the keys that must be scored, rebuilt from calendar and prices alone, apart from the scoring loop
    expected = pd.concat([r13.eligible_rows(guests, h, fold_list) for h in R.HORIZONS], ignore_index=True)
    expected = expected[expected["reason"] == ""]
    metrics, primary, by_symbol, blocks = {}, [], [], []
    for group, symbols in groups.items():
        metrics[group] = {}
        for h in R.HORIZONS:
            e = rows[(rows["h"] == h) & rows["symbol"].isin(symbols)]
            s = e[e["scored"]]
            score = r13._score(s)
            keys = {"duplicate_keys": int(e.duplicated(KEYS).sum()),
                    "unmatched_keys": unmatched(expected[(expected["h"] == h) & expected["symbol"].isin(symbols)], e)
                    + unmatched(e[e["emit"]], s),
                    "non_finite": int((e["emit"] & ~e["scored"]).sum())}
            mean = lo = hi = float("nan")                    # rows that cannot be reconciled are not resampled
            per_fold = {}
            if not any(keys.values()):
                mean, lo, hi, per_fold = session_block_diff(s["pb"], s["naive_pb"], s["as_of_session"], s["fold"], sessions, names)
            blocks += [{"group": group, "h": h, "fold": fold, **c} for fold, c in per_fold.items()]
            counts = {"eligible": len(e), "emitted": int(e["emit"].sum()), "scored": len(s)}
            mine = {sym: e[e["symbol"] == sym] for sym in symbols}
            metrics[group][h] = {**counts, "coverage": score["coverage"], "diff_hi": hi,
                                 **keys, "min_block_starts": min((c["block_starts"] for c in per_fold.values()), default=0),
                                 "symbols": {sym: {"eligible": len(m), "emitted": int(m["emit"].sum())} for sym, m in mine.items()}}
            primary.append({"group": group, "h": h, **counts, **score, "diff_mean": mean, "diff_lo": lo, "diff_hi": hi})
            by_symbol += [{"group": group, "h": h, "symbol": sym, **metrics[group][h]["symbols"][sym],
                           **r13._score(m[m["scored"]])} for sym, m in mine.items()]
    dropped = pd.concat([x for _, x in per_h]).assign(stage="not_eligible")
    silent = rows[~rows["emit"]].drop(columns="reason", errors="ignore").rename(columns={"why": "reason"}).assign(stage="not_emitted")
    excluded = (pd.concat([dropped, silent]).groupby(["stage", "h", "symbol", "reason"]).size().rename("rows")
                .reset_index().to_dict("records"))
    return {"metrics": metrics, "primary": primary, "by_symbol": by_symbol, "excluded": excluded, "blocks": blocks,
            "rows": rows}


def _grade_group(by_h):
    """In this order. 1 INVALID: the rows or keys cannot be reconciled. 2 FAIL: K3 is not met, whatever else could be
    computed. 3 INVALID: K3 is met but K1 or K2 cannot be computed as locked. 4 PASS or FAIL on the three gates.
    A gate that cannot be computed at some h is None."""
    per_h = list(by_h.values())
    units = [u for m in per_h for u in [m, *m["symbols"].values()]]
    broken = [name for name, bad in (
        ("no_eligible_rows", any(not u["eligible"] for u in units)),
        ("duplicate_keys", any(m["duplicate_keys"] for m in per_h)),
        ("unmatched_keys", any(m["unmatched_keys"] for m in per_h)),
        ("non_finite_emitted", any(m["non_finite"] for m in per_h))) if bad]
    if broken:
        return {"outcome": "INVALID", "gates": {}, "reasons": broken}
    cover, upper = [m["coverage"] for m in per_h], [m["diff_hi"] for m in per_h]
    gates = {"K1": all(COVERAGE[0] <= v <= COVERAGE[1] for v in cover) if np.isfinite(cover).all() else None,
             "K2": all(v < 0 for v in upper) if np.isfinite(upper).all() else None,
             "K3": all(u["emitted"] / u["eligible"] >= K3_EMIT for u in units)}
    failed = [k for k, v in gates.items() if v is False]
    if not gates["K3"]:
        return {"outcome": "FAIL", "gates": gates, "reasons": failed}
    missing = []
    if gates["K1"] is None:
        missing.append("coverage_not_computable")
    if gates["K2"] is None:
        short = any(m["min_block_starts"] < MIN_BLOCK_STARTS for m in per_h)
        missing.append("insufficient_bootstrap_blocks" if short else "k2_not_computable")
    if missing:
        return {"outcome": "INVALID", "gates": gates, "reasons": missing}
    return {"outcome": "FAIL" if failed else "PASS", "gates": gates, "reasons": failed}


def grade(metrics):
    """{group: PASS / FAIL / INVALID with its gates}; a group never decides another."""
    return {group: _grade_group(by_h) for group, by_h in metrics.items()}


def _json_safe(x):
    """NaN (a number that could not be computed) is written as null."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_json_safe(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def load_inputs(hosts_dir, guests_dir):
    """(host frames, guest frames on the host calendar, hosts dataset_id, guests dataset_id)."""
    hosts, hosts_id = r13.load_inputs(hosts_dir)
    d = Path(guests_dir)
    manifest = json.loads((d / MANIFEST).read_text())
    if sorted(manifest["tickers"]) != sorted(PC.GUEST_CANDIDATES):
        raise ValueError(f"guest snapshot symbols differ: {sorted(set(manifest['tickers']) ^ set(PC.GUEST_CANDIDATES))}")
    _check_files(d, manifest, "r14")
    both = R.attach_guests(hosts, PC.GUEST_CANDIDATES, stock_dir=d)
    if len(both) != len(hosts) + len(PC.GUEST_CANDIDATES):
        raise ValueError("a guest could not be read")
    return hosts, {s: both[s] for s in PC.GUEST_CANDIDATES}, hosts_id, manifest["dataset_id"]


def run(hosts_dir, guests_dir, out_root, hosts_id, guests_id, code_sha256):
    """Score R14 once, only on the inputs the preregistration locked. SCORED is the first file of the run."""
    out_root = Path(out_root)
    done = sorted(out_root.glob("*/SCORED"))
    if done:
        raise SystemExit(f"R14 was already scored: {done[0]}; it is not run again")
    hosts, guests, found_hosts, found_guests = load_inputs(hosts_dir, guests_dir)
    hashes = code_hashes()
    for name, locked, got in (("hosts_id", hosts_id, found_hosts), ("guests_id", guests_id, found_guests),
                              ("code_sha256", code_sha256, hashes["combined"])):
        if got != locked:
            raise SystemExit(f"R14 not run: {name} is {got}, the preregistration locked {locked}")
    out = compute(hosts, guests)
    result = grade(out["metrics"])
    now = datetime.now(timezone.utc)
    text = json.dumps(_json_safe({"scored_at": now.isoformat(timespec="seconds"), "hosts_id": hosts_id,
                                  "guests_id": guests_id, "code_sha256": hashes, "groups": result,
                                  **{k: out[k] for k in ("primary", "by_symbol", "excluded", "blocks")}}),
                      indent=2, ensure_ascii=False, allow_nan=False)
    d = out_root / f"{now:%Y%m%dT%H%M%SZ}-{guests_id[:8]}"
    d.mkdir(parents=True, exist_ok=False)
    (d / "SCORED").write_text(f"{now.isoformat(timespec='seconds')} {hosts_id} {guests_id} {hashes['combined']}\n")
    (d / "result.json").write_text(text)
    out["rows"].to_parquet(d / "rows.parquet", index=False)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(prog="r14", description=__doc__.split("\n\n")[0])
    names = ("hosts", "guests", "out-root", "hosts-id", "guests-id", "code-sha256")
    for n in names:
        ap.add_argument(f"--{n}")
    ap.add_argument("--code-hash", action="store_true", help="print the code hashes to write into the preregistration")
    a = ap.parse_args(argv)
    if a.code_hash:
        print(json.dumps(code_hashes(), indent=2))
        return
    values = [getattr(a, n.replace("-", "_")) for n in names]
    if not all(values):
        ap.error(", ".join(f"--{n}" for n in names) + " are required")
    d = run(*values)
    print(f"R14: {json.loads((d / 'result.json').read_text())['groups']} -> {d}")


if __name__ == "__main__":
    main()
