import io
import json
from urllib.error import URLError

import pandas as pd

from ai_core.fusion import finhay
from ai_core.fusion.finhay import netflow_rows, upsert


def test_netflow_rows_and_upsert(tmp_path):
    data = {"resolution": "day", "points": [
        {"period": "2026-10-28", "buyValue": 5, "sellValue": 3, "netValue": 2, "sessions": 1},
        {"period": "2026-10-29", "buyValue": 1, "sellValue": 4, "netValue": -3, "sessions": 1}]}
    d = netflow_rows("FPT", "foreign", data)
    assert list(d.columns) == ["date", "buyValue", "sellValue", "netValue", "symbol", "investor"]
    assert d["date"].iloc[0] == pd.Timestamp("2026-10-28")

    p, keys = tmp_path / "n.parquet", ["symbol", "investor", "date"]
    upsert(p, d, keys)
    restated = d.iloc[[1]].assign(netValue=-9)
    out = upsert(p, restated, keys)
    assert len(out) == 2 and out["netValue"].tolist() == [2, -9]


def test_get_retries_network_errors(monkeypatch):
    calls = []

    def urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("The read operation timed out")
        if len(calls) == 2:
            raise URLError("connection reset")
        return io.BytesIO(json.dumps({"data": {"ok": 1}}).encode())

    monkeypatch.setenv("FINHAY_API_KEY", "k")
    monkeypatch.setattr(finhay.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(finhay.time, "sleep", lambda s: None)
    assert finhay.get("x") == {"ok": 1} and len(calls) == 3
