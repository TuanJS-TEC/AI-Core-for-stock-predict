"""R15 selection rules E2-E4 on the staging prices (prices only, no model). E1 (HSX) was applied when the list was made.
Use (from worktree AI_Core-r15): PYTHONPATH=$PWD ../AI_Core/.venv/bin/python <this file> STAGING HOSTS_SNAPSHOT OUT.json
"""
import json
import sys

import numpy as np
import pandas as pd

from ai_core.models.rangecast import r13
from ai_core.prices import config as PC
from ai_core.prices.data import load_ohlcv

E2_BEFORE = pd.Timestamp("2024-01-01")
FROM = pd.Timestamp("2024-09-01")

staging, hosts_dir, out = sys.argv[1:4]
hosts, _ = r13.load_inputs(hosts_dir)
cal = next(iter(hosts.values())).index
window = cal[cal >= FROM]
symbols = sorted(json.loads(open(f"{staging}/manifest.json").read())["tickers"])
rows = []
for s in symbols:
    raw = load_ohlcv(s, staging)["close"]
    first = pd.Timestamp(raw.index.min())
    first = first.tz_localize(None) if first.tzinfo is not None else first
    placed = raw.reindex(cal)                       # as the scorer sees it (rangecast.attach_guests)
    inside = placed[window].dropna()
    missing = int(placed[window].isna().sum())
    ret = inside.to_numpy()[1:] / inside.to_numpy()[:-1] - 1
    steps = int((np.abs(ret) > PC.SYNC_RET_BAND).sum())
    rows.append({"symbol": s, "first": str(first.date()), "E2": bool(first < E2_BEFORE), "missing_from_2024_09": missing,
                 "E4": missing == 0, "steps_over_band_from_2024_09": steps, "E3": steps == 0,
                 "max_abs_ret_from_2024_09": float(np.abs(ret).max()) if len(ret) else None})
for r in rows:                                     # E1 was applied when the candidate list was made
    r["first_failed"] = next((k for k in ("E2", "E3", "E4") if not r[k]), "")
keep = [r["symbol"] for r in rows if not r["first_failed"]]
json.dump({"window": [str(window[0].date()), str(window[-1].date())], "rows": rows, "keep": keep}, open(out, "w"), indent=1)
t = pd.DataFrame(rows)
print(t.to_string(index=False))
print(f"\nkeep {len(keep)}: {' '.join(keep)}")
