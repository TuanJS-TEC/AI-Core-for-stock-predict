import json, os, shutil, sqlite3, subprocess, sys
from pathlib import Path
import pandas as pd

LIVE, WT, SNAP, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
PY = str(LIVE / ".venv/bin/python")
BUNDLE = LIVE / "data/rangecast/r13/candidate/rangecast-v2.joblib"
V1 = """
import joblib, sys, json
from ai_core.models.rangecast import rangecast as R
from ai_core.prices.data import build_panel
try:
    rows = R.predict_rows(R.frames_of(build_panel(stock_dir=sys.argv[1])), joblib.load(sys.argv[2]), created_at="t")
    print(json.dumps({"rows": len(rows), "base": sorted({r[1] for r in rows}), "symbols": sorted({r[0] for r in rows})}))
except BaseException as e:
    print(json.dumps({"rows": 0, "error": f"{type(e).__name__}: {e}"[:150]}))
"""

def edit(d, sym, drop_last=False, jump_at=None):
    p = d / f"{sym}_stock.parquet"
    df = pd.read_parquet(p).sort_values("time").reset_index(drop=True)
    if drop_last:
        df = df.iloc[:-1]
    if jump_at:                                   # level shift: one +25% close-to-close move, jump_at sessions from the end
        df.loc[len(df) - jump_at:, ["open", "high", "low", "close"]] *= 1.25
    df.to_parquet(p, index=False)

def run(name, changes):
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True); shutil.copytree(SNAP, d)
    changes(d)
    env = {**os.environ, "PYTHONPATH": str(WT)}
    r = subprocess.run([PY, "-m", "ai_core.models.rangecast.rangecast", "predict", "--bundle", str(BUNDLE), "--db", str(d / "v2.db"),
                        "--stock-dir", str(d)], cwd=WT, env=env, capture_output=True, text=True)
    rows = []
    if (d / "v2.db").exists():
        rows = sqlite3.connect(d / "v2.db").execute("select symbol, base_date, h, lo_pct, hi_pct from range_forecast").fetchall()
    old = json.loads(subprocess.run([PY, "-c", V1, str(d), str(LIVE / "data/rangecast/rangecast.joblib")], cwd=LIVE,
                                    env={**os.environ, "PYTHONPATH": str(LIVE)}, capture_output=True, text=True).stdout.strip().splitlines()[-1])
    text = (r.stdout + r.stderr).strip().splitlines()
    notes = [l for l in text if l.startswith("rangecast:") and ("WARNING" in l or "no row" in l or "only" in l)] or ([text[-1]] if r.returncode else [])
    return {"name": name, "v2_exit": r.returncode, "v2_rows": len(rows), "v2_base": sorted({x[1] for x in rows}), "v2": rows,
            "v1": old, "notes": [n[:150] for n in notes[:5]]}

sixteen = ["BCM", "BID", "BVH", "CTG"]
every = sorted(p.name.split("_")[0] for p in SNAP.glob("*_stock.parquet"))
cases = {
    "S0 du du lieu": lambda d: None,
    "S1a thieu phien cuoi 1 ma moi (SSB)": lambda d: edit(d, "SSB", drop_last=True),
    "S1b thieu 3 ma moi": lambda d: [edit(d, s, drop_last=True) for s in sixteen[:3]],
    "S1c thieu 4 ma moi": lambda d: [edit(d, s, drop_last=True) for s in sixteen],
    "S1d thieu 1 ma cu (FPT)": lambda d: edit(d, "FPT", drop_last=True),
    "S1e mat han file 1 ma moi (SSB)": lambda d: (d / "SSB_stock.parquet").unlink(),
    "S2 ca 31 ma cu mot phien": lambda d: [edit(d, s, drop_last=True) for s in every],
    "S3a nhay gia cach cuoi 5 phien (SSB)": lambda d: edit(d, "SSB", jump_at=5),
    "S3b nhay gia cach cuoi 23 phien (SSB)": lambda d: edit(d, "SSB", jump_at=23),
    "S3c nhay gia cach cuoi 24 phien (SSB)": lambda d: edit(d, "SSB", jump_at=24),
}
results = [run(k, v) for k, v in cases.items()]
full = {(r[0], r[2]): r[3:] for r in results[0]["v2"]}
for x in results:
    shared = [max(abs(a - b) for a, b in zip(r[3:], full[(r[0], r[2])])) for r in x["v2"] if r[1] in results[0]["v2_base"]]
    x["max_shift_pp_vs_full"] = round(100 * max(shared), 3) if shared else None
    x.pop("v2")
    v1 = x.pop("v1")
    x["v1_rows"], x["v1_base"], x["v1_error"] = v1["rows"], v1.get("base"), v1.get("error")
    print(json.dumps(x, ensure_ascii=False))
(OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
