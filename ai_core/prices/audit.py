"""Audit of a price directory: missing sessions, price steps above the sync band, zero volume, basis against a
reference directory.

Use: python -m ai_core.prices.audit --stock-dir D --symbols A B ... [--ref-dir R] --out report.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import build_panel_ragged, load_ohlcv, stock_path

TABLE_COLS = ["symbol", "rows", "first", "last", "gaps", "jumps", "gap_jumps", "max_abs_ret", "zero_volume", "basis_diff_max"]
EVENT_COLS = ["symbol", "date", "prev_date", "prev_close", "close", "sessions_between", "ret", "reason"]


def audit(stock_dir, symbols, ref_dir=None, holidays=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per symbol, one row per price step above C.SYNC_RET_BAND). Sessions are those of the shared calendar of
    `symbols`; a step between two rows more than one session apart is a gap_jump, counted apart from jumps."""
    cal = build_panel_ragged(list(symbols), stock_dir=stock_dir, holidays=holidays).calendar
    table, events = [], []
    for s in symbols:
        close = load_ohlcv(s, stock_dir)["close"]
        pos = cal.get_indexer(close.index)
        between, ret = np.diff(pos), close.to_numpy()[1:] / close.to_numpy()[:-1] - 1
        for i in np.flatnonzero(np.abs(ret) > C.SYNC_RET_BAND):
            events.append((s, close.index[i + 1].date(), close.index[i].date(), float(close.iloc[i]), float(close.iloc[i + 1]),
                           int(between[i]), float(ret[i]), "jump" if between[i] == 1 else "gap_jump"))
        mine = [e for e in events if e[0] == s]
        basis = np.nan
        if ref_dir is not None and stock_path(s, ref_dir).exists():
            ref = load_ohlcv(s, ref_dir)["close"]
            common = close.index.intersection(ref.index)
            if len(common):
                basis = float((close[common] - ref[common]).abs().max())
        table.append((s, len(close), close.index[0].date(), close.index[-1].date(), int(pos[-1] - pos[0] + 1 - len(close)),
                      sum(e[-1] == "jump" for e in mine), sum(e[-1] == "gap_jump" for e in mine),
                      float(np.abs(ret).max()) if len(ret) else 0.0,
                      int((load_ohlcv(s, stock_dir)["volume"] == 0).sum()), basis))
    return pd.DataFrame(table, columns=TABLE_COLS), pd.DataFrame(events, columns=EVENT_COLS)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stock-dir", required=True)
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--ref-dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    table, events = audit(a.stock_dir, a.symbols, ref_dir=a.ref_dir)
    text = (f"# Kiểm toán giá\n\nThư mục: `{a.stock_dir}`. Đối chiếu: `{a.ref_dir}`. Ngưỡng bước giá: {C.SYNC_RET_BAND}.\n\n"
            f"## Theo mã\n\n{table.to_markdown(index=False)}\n\n## Bước giá vượt ngưỡng\n\n{events.to_markdown(index=False)}\n")
    Path(a.out).write_text(text)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
