import hashlib, json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from ai_core.prices import config as PC
from ai_core.prices.snapshot import content_hash
from ai_core.models.rangecast import rangecast as R
from ai_core.prices.data import build_panel_ragged

staging, snap, cand, again = map(Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest = json.loads((snap / "manifest.json").read_text())
content, byte_diff, value_diff = {}, [], []
for s in sorted(PC.UNIVERSE31):
    name = PC.STOCK_FILE.format(ticker=s)
    a, b = staging / name, snap / name
    content[s] = content_hash(pd.read_parquet(a))
    if sha(a) != sha(b) or sha(b) != manifest["tickers"][s]["file_sha256"]:
        byte_diff.append(s)
    if not (content[s] == content_hash(pd.read_parquet(b)) == manifest["tickers"][s]["content_sha256"]):
        value_diff.append(s)
recomputed = hashlib.sha256("\n".join(f"{s}:{content[s]}" for s in sorted(content)).encode()).hexdigest()
print("files compared:", len(content), "| parquet bytes differ:", byte_diff, "| content hash differs:", value_diff)
print("dataset_id recomputed from staging CONTENT:", recomputed)
print("equals the R13 locked id:", recomputed == "b5bbfdba2138566cde279cf69c2abce0bda6cc05f3b2de64911d56bda4008036")
newer = [p.name for p in staging.glob("*_stock.parquet") if p.stat().st_mtime > cand.stat().st_mtime]
print("staging parquet modified after the candidate was written:", newer)

# refit from the frozen snapshot: same code, same data must give the same forecasts
joblib.dump(R.train_bundle(R.frames_of(build_panel_ragged(PC.UNIVERSE31, stock_dir=snap))), again)
fr = R.frames_of(build_panel_ragged(PC.UNIVERSE31, stock_dir=snap))
x, y = (R.predict_rows(fr, joblib.load(p), created_at="t") for p in (cand, again))
print("refit from snapshot: same keys:", [r[:3] for r in x] == [r[:3] for r in y], "| rows:", len(x),
      "| max |diff| of close/lo/hi/sigma:", float(np.abs(np.array([r[3:7] for r in x]) - np.array([r[3:7] for r in y])).max()),
      "| same levels:", [r[7] for r in x] == [r[7] for r in y])
import sqlite3
db = sqlite3.connect(f"file:{cand.parent / 'predict.db'}?mode=ro", uri=True)
stored = {tuple(r[:3]): r[3:] for r in db.execute("select symbol, base_date, h, close, lo_pct, hi_pct, sigma from range_forecast")}
print("stored predict.db equals the refit:", len(stored) == len(y) and float(max(np.abs(np.array(stored[tuple(r[:3])]) - np.array(r[3:7])).max() for r in y)))
