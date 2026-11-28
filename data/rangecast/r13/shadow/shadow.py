"""One shadow record: candidate v2 on the shadow price copy, compared with the rows live v1 really stored.

Writes only inside this folder. The live database is opened read only. Exit 1 = look at the record."""
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ai_core.models.rangecast import r13, rangecast as R
from ai_core.news import storage
from ai_core.prices import config as PC
from ai_core.prices.data import build_panel_ragged
from ai_core.prices.snapshot import content_hash, freeze
from ai_core.prices.validation import load_holidays

HERE = Path(__file__).resolve().parent
R13 = HERE.parent
LIVE = R13.parents[2]
BUNDLE = R13 / "candidate/rangecast-v2.joblib"
V1 = "rangecast-v1"


def main():
    sync_exit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    locked = json.loads((R13 / "candidate/acceptance.json").read_text())
    bundle_sha = hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
    code = r13.code_hashes()["combined"]
    if bundle_sha != locked["files_sha256"][str(BUNDLE.relative_to(LIVE))] or code != locked["candidate_code_sha256"]["combined"]:
        sys.exit("shadow: the bundle or the code differs from candidate/acceptance.json; nothing recorded")

    prices = HERE / "prices"
    ids = "\n".join(f"{s}:{content_hash(pd.read_parquet(prices / PC.STOCK_FILE.format(ticker=s)))}"
                    for s in sorted(PC.UNIVERSE31))
    dataset_id = hashlib.sha256(ids.encode()).hexdigest()
    if json.loads((prices / "manifest.json").read_text())["dataset_id"] == dataset_id:
        freeze(prices)                                       # keep the exact inputs of this record

    holidays = load_holidays()
    fr = R.frames_of(build_panel_ragged(PC.UNIVERSE31, stock_dir=prices, holidays=holidays))
    base = next(iter(fr.values())).index[-1]
    day = str(base.date())
    expected = str(R.expected_session(pd.Timestamp.now(), holidays))
    contributing, need = int(R.contributors(fr).loc[base]), R.min_contributors(len(fr))
    now = datetime.now(timezone.utc)
    rows = [] if contributing < need else R.predict_rows(fr, R.load_bundle(BUNDLE), created_at=now.isoformat(timespec="seconds"))
    db = storage.connect(HERE / "predict.db")
    added = R.write_rows(db, rows)

    # a row is prospective when it was stored before the first session after its base closed (14:45 +07)
    following = np.busday_offset(np.datetime64(day, "D"), 1, roll="backward", holidays=holidays)
    deadline = pd.Timestamp(f"{following} 14:45", tz="Asia/Ho_Chi_Minh")
    stored = db.execute("SELECT created_at FROM range_forecast WHERE base_date = ? AND model_version = ?",
                        (day, R.VERSION)).fetchall()
    prospective = bool(stored) and all(pd.Timestamp(r[0]) < deadline for r in stored)

    live = sqlite3.connect(f"file:{LIVE / 'data/news/nlp.db'}?mode=ro", uri=True)
    v1 = {(s, h) for s, h in live.execute("SELECT symbol, h FROM range_forecast WHERE base_date = ? AND model_version = ?",
                                          (expected, V1))}
    live.close()
    v2 = {(r[0], r[2]) for r in rows} if day == expected else set()
    reasons = R.emission_mask(fr).xs(base, level="as_of_session")
    missing = [{"symbol": s, "h": h, "reason": reasons.loc[s, "reason"] or "unknown"}
               for s in PC.UNIVERSE31 for h in R.HORIZONS if (s, h) not in {(r[0], r[2]) for r in rows}]
    problems = ([f"stale: base {day}, expected {expected}"] if day != expected else []) + \
               ([f"below share: {contributing}/{len(fr)}, need {need}"] if contributing < need else []) + \
               ([f"v1 has {len(v1 - v2)} keys that v2 lacks"] if v1 - v2 else []) + \
               ([] if prospective or not rows else ["not prospective: stored after the following session closed"]) + \
               ([f"sync exit {sync_exit}"] if sync_exit else [])
    record = {"run_at": now.isoformat(timespec="seconds"), "base_date": day, "expected_session": expected,
              "contributors": contributing, "need": need, "rows": len(rows), "rows_added": added,
              "prospective": prospective, "v1_rows_for_expected": len(v1), "v1_only": sorted(map(list, v1 - v2)),
              "v2_missing": missing, "dataset_id": dataset_id, "bundle_sha256": bundle_sha, "code_sha256": code,
              "sync_exit": sync_exit, "problems": problems}
    with (HERE / "log.jsonl").open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({k: record[k] for k in ("base_date", "expected_session", "contributors", "need", "rows", "rows_added",
                                             "prospective", "v1_rows_for_expected", "v1_only", "problems")}, ensure_ascii=False))
    if missing:
        print("missing:", sorted({(m["symbol"], m["reason"]) for m in missing}))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
