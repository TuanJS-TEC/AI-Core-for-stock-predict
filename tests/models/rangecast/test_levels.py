import hashlib
import json

import numpy as np
import pytest

from ai_core.models.rangecast import levels as L
from ai_core.models.rangecast import rangecast as R
from ai_core.prices.splits import Fold
from tests.models.rangecast.test_rangecast import _many


def test_level_pcts_scale_with_sigma_and_stay_inside_the_band():
    got = L.level_pcts([0.01, 0.02], (-1.0, 0.0, 1.0), [-0.015, -0.015], [0.015, 0.015])
    assert got[0] == pytest.approx(np.expm1([-0.01, 0.0, 0.01]))
    assert got[1] == pytest.approx([-0.015, 0.0, 0.015])


def test_levels_split_synthetic_returns_at_20_50_80():
    rng = np.random.default_rng(0)
    sig = rng.uniform(0.005, 0.03, 20000)
    r = sig * rng.standard_normal(20000)
    lo, hi = R.band(sig[10000:], R.z_quantiles(r[:10000], sig[:10000]), 5)
    lv = L.level_pcts(sig[10000:], L.z_levels(r[:10000], sig[:10000]), np.expm1(lo), np.expm1(hi))
    assert (r[10000:, None] <= np.log1p(lv)).mean(axis=0) == pytest.approx(L.P, abs=0.015)


def _rows(realized):
    return [{"h": h, "p": p, "n": 1000, "realized": v} for h in R.HORIZONS for p, v in zip(L.P, realized)]


def test_grade():
    assert L.grade(_rows([0.23, 0.50, 0.77]))["outcome"] == "PASS"       # exactly 3 points is inside
    assert L.grade(_rows([0.20, 0.54, 0.80]))["outcome"] == "FAIL"
    assert L.grade(_rows([np.nan, 0.50, 0.80]))["outcome"] == "INVALID"
    assert L.grade(_rows([0.20, 0.50, 0.80])[:5])["outcome"] == "INVALID"


def test_compute_takes_levels_from_calib_and_measures_on_eval():
    fr = _many(10, 600)
    idx = fr["S00"].index
    fold = Fold("T", idx[300], idx[360], idx[470], idx[590])
    base = L.compute(fr, [fold])
    assert [(r["h"], r["p"]) for r in base["pooled"]] == [(h, p) for h in R.HORIZONS for p in L.P]
    assert len(base["by_fold"]) == 6 and all(np.isfinite(r["mean_r"]) for r in base["by_fold"])
    for f in fr.values():                              # move only the eval block: the levels' z must not move
        f.iloc[480:, :4] = f.iloc[480:, :4].mul(np.exp(np.linspace(0, 0.5, len(f) - 480)), axis=0)
    after = L.compute(fr, [fold])
    assert [r["z"] for r in after["by_fold"]] == pytest.approx([r["z"] for r in base["by_fold"]])
    assert [r["realized"] for r in after["pooled"]] != [r["realized"] for r in base["pooled"]]


def test_run_is_locked_and_single_use(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "load_inputs", lambda d: ({}, "ds"))
    monkeypatch.setattr(L, "compute", lambda fr: {"pooled": _rows([0.2, 0.5, 0.8]), "by_fold": []})
    for ds, code in (("other", L.code_sha256()), ("ds", "other")):
        with pytest.raises(SystemExit):
            L.run("snap", tmp_path, ds, code)
    assert not list(tmp_path.iterdir())
    d = L.run("snap", tmp_path, "ds", L.code_sha256())
    assert (d / "SCORED").exists() and json.loads((d / "result.json").read_text())["outcome"] == "PASS"
    with pytest.raises(SystemExit, match="already scored"):
        L.run("snap", tmp_path, "ds", L.code_sha256())
