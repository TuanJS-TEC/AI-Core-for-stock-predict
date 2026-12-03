"""Read-only: predict_rows of the code on PYTHONPATH, for the 31 hosts, the live bundle, prices cut at a base date.
Writes nothing but the JSON file given. Use: PYTHONPATH=<code root> python rows.py STOCK_DIR BASE_DATE BUNDLE OUT.json"""
import json, sys
import pandas as pd
from ai_core.models.rangecast import rangecast as R
from ai_core.prices.data import build_panel_ragged

stock_dir, base, bundle_path, out = sys.argv[1:5]
bundle = R.load_bundle(bundle_path)
fr = R.frames_of(build_panel_ragged(R.symbols_of(bundle), stock_dir=stock_dir))
fr = {s: f[f.index <= pd.Timestamp(base)] for s, f in fr.items()}
assert {str(f.index[-1].date()) for f in fr.values()} == {base}, "base date not the newest session of every frame"
rows = R.predict_rows(fr, bundle, created_at="fixed")
json.dump([{"symbol": r[0], "base_date": r[1], "h": r[2], "close": r[3], "lo_pct": r[4], "hi_pct": r[5], "sigma": r[6],
            "risk_level": r[7], "model_version": r[8]} for r in rows], open(out, "w"), indent=0)
print(R.__file__, len(rows), "rows")
