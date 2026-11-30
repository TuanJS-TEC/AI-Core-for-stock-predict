"""R15: does the 31-symbol rangecast protocol hold on HOSE symbols nobody used to build it?

R14's scoring (each R13 fold fit on the 31 hosts alone, the guests scored on that fold's eval block) on one group of
HOSE symbols from data/prices_ext that were never fit, tuned or looked at for rangecast. Only K1 is stricter: pooled
coverage in [0.77, 0.83] (the "dùng được" range of the price-range spec) instead of R14's [0.75, 0.85].
Rules: docs/reports/rangecast_fresh_preregistration.md. Run once: a run directory with STARTED blocks every later run.

Use: python -m ai_core.models.rangecast.r15 --hosts D --guests D --out-root D --hosts-id ID --guests-id ID --code-sha256 H
     python -m ai_core.models.rangecast.r15 --code-hash
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ai_core import paths
from ai_core.models.rangecast import r13, r14
from ai_core.models.rangecast import rangecast as R
from ai_core.prices.snapshot import MANIFEST, _check_files

GROUP = "hose_fresh"
# Locked by the preregistration's selection rule (HOSE on 2026-11-30, prices before 2024, no step above 7.2% and no
# missing session from 2024-09-01); never edited after signing.
FRESH = tuple("""
ANV BAF BMP BSI BWE CII CMG CTD CTR CTS DBC DCM DGW DIG DPM DXG EIB EVF
FRT FTS GEX GMD HAG HCM HDG HHV HSG HT1 KBC KDC LPB MSB NAB NKG NLG NT2
OCB PAN PDR PHR PVD PVT SBT SJS TCH VCG VCI VGC VHC VIX VND VPI VSC VTP
""".split())
COVERAGE = (0.77, 0.83)
CODE_FILES = (*r14.CODE_FILES, "models/rangecast/r15.py")


def code_hashes():
    root = paths.ROOT / "ai_core"
    out = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in CODE_FILES}
    out["combined"] = hashlib.sha256("".join(f"{f}:{out[f]}\n" for f in CODE_FILES).encode()).hexdigest()
    return out


def _grade_group(by_h):
    """R14's grading and order, with K1 read on COVERAGE."""
    g = r14._grade_group(by_h)
    if not g["gates"]:                                  # rows or keys cannot be reconciled
        return g
    cover = [m["coverage"] for m in by_h.values()]
    gates = {**g["gates"], "K1": all(COVERAGE[0] <= v <= COVERAGE[1] for v in cover) if np.isfinite(cover).all() else None}
    if g["outcome"] == "INVALID":
        return {**g, "gates": gates}
    failed = [k for k, v in gates.items() if v is False]
    return {"outcome": "FAIL" if failed else "PASS", "gates": gates, "reasons": failed}


def grade(metrics):
    return {group: _grade_group(by_h) for group, by_h in metrics.items()}


def load_inputs(hosts_dir, guests_dir):
    """(host frames, guest frames on the host calendar, hosts dataset_id, guests dataset_id)."""
    hosts, hosts_id = r13.load_inputs(hosts_dir)
    d = Path(guests_dir)
    manifest = json.loads((d / MANIFEST).read_text())
    if sorted(manifest["tickers"]) != sorted(FRESH):
        raise ValueError(f"guest snapshot symbols differ: {sorted(set(manifest['tickers']) ^ set(FRESH))}")
    _check_files(d, manifest, "r15")
    both = R.attach_guests(hosts, FRESH, stock_dir=d)
    if len(both) != len(hosts) + len(FRESH):
        raise ValueError("a guest could not be read")
    return hosts, {s: both[s] for s in FRESH}, hosts_id, manifest["dataset_id"]


def run(hosts_dir, guests_dir, out_root, hosts_id, guests_id, code_sha256):
    """Score R15 once, only on the inputs the preregistration locked. STARTED is written before any metric exists, and
    any earlier run directory (started, whether or not it scored) blocks this one: a rerun after a technical failure is
    the owner's decision under the preregistration, made by moving that directory out, never by this code."""
    out_root = Path(out_root)
    earlier = sorted(p.parent for p in out_root.glob("*/STARTED"))
    if earlier:
        raise SystemExit(f"R15 already started: {earlier[0]}; it is not run again")
    hosts, guests, found_hosts, found_guests = load_inputs(hosts_dir, guests_dir)
    hashes = code_hashes()
    for name, locked, got in (("hosts_id", hosts_id, found_hosts), ("guests_id", guests_id, found_guests),
                              ("code_sha256", code_sha256, hashes["combined"])):
        if got != locked:
            raise SystemExit(f"R15 not run: {name} is {got}, the preregistration locked {locked}")
    start = datetime.now(timezone.utc)
    d = out_root / f"{start:%Y%m%dT%H%M%SZ}-{guests_id[:8]}"
    d.mkdir(parents=True, exist_ok=False)
    (d / "STARTED").write_text(f"{start.isoformat(timespec='seconds')} {hosts_id} {guests_id} {hashes['combined']}\n")
    out = r14.compute(hosts, guests, groups={GROUP: list(FRESH)})
    result = grade(out["metrics"])
    now = datetime.now(timezone.utc)
    text = json.dumps(r14._json_safe({"scored_at": now.isoformat(timespec="seconds"), "hosts_id": hosts_id,
                                      "guests_id": guests_id, "code_sha256": hashes, "coverage_gate": list(COVERAGE),
                                      "groups": result, **{k: out[k] for k in ("primary", "by_symbol", "excluded", "blocks")}}),
                      indent=2, ensure_ascii=False, allow_nan=False)
    (d / "SCORED").write_text(f"{now.isoformat(timespec='seconds')} {hosts_id} {guests_id} {hashes['combined']}\n")
    (d / "result.json").write_text(text)
    out["rows"].to_parquet(d / "rows.parquet", index=False)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(prog="r15", description=__doc__.split("\n\n")[0])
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
    print(f"R15: {json.loads((d / 'result.json').read_text())['groups']} -> {d}")


if __name__ == "__main__":
    main()
