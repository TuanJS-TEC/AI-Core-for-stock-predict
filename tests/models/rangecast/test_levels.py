import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from ai_core import paths
from ai_core.models.rangecast import levels as L
from ai_core.models.rangecast import r13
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
    monkeypatch.setattr(r13, "load_inputs", lambda d: ({}, "ds"))
    monkeypatch.setattr(L, "compute", lambda fr: {"pooled": _rows([0.2, 0.5, 0.8]), "by_fold": []})
    for ds, code in (("other", L.code_sha256()), ("ds", "other")):
        with pytest.raises(SystemExit):
            L.run("snap", tmp_path, ds, code)
    assert not list(tmp_path.iterdir())
    d = L.run("snap", tmp_path, "ds", L.code_sha256())
    assert (d / "SCORED").exists() and json.loads((d / "result.json").read_text())["outcome"] == "PASS"
    with pytest.raises(SystemExit, match="already scored"):
        L.run("snap", tmp_path, "ds", L.code_sha256())


def test_live_levels_use_the_bundle_calibration_and_refuse_moved_history():
    fr = _many(10, 500)
    cut = {s: f.iloc[:480] for s, f in fr.items()}
    b = R.train_bundle(cut)
    got = L.live_levels(fr, b)                          # sessions after the cutoff are ignored
    assert got == L.live_levels(cut, b) and set(got) == set(R.HORIZONS)
    for h, z in got.items():
        assert b[h]["z"][0] < z[0] < z[1] < z[2] < b[h]["z"][1]
    moved = {s: f.copy() for s, f in cut.items()}
    for f in moved.values():
        f.iloc[400:, :4] = f.iloc[400:, :4].mul(np.exp(np.linspace(0, 0.8, 80)), axis=0)
    with pytest.raises(ValueError, match="bundle"):
        L.live_levels(moved, b)


@pytest.mark.parametrize("change", [{"bundle_sha256": "x"}, {"model_version": "v0"}, {"z": {"2": [1, 0, -1], "5": [-1, 0, 1]}}, {"band": {"2": [-1.3, 1.2]}},
                                    {"z": {"2": [-1, 0, 1]}}, "not json", None,
                                    {"z": {"2": [-5, 0, 5], "5": [-5, 0, 5]}},                      # outside the band quantiles
                                    {"z": {"2": [-1, 0, 10 ** 400], "5": [-1, 0, 1]}}, "[" * 100000])
def test_load_levels_gives_nothing_unless_the_file_matches_the_bundle(tmp_path, change):
    bundle = tmp_path / "b.joblib"
    bundle.write_bytes(b"bundle")
    good = {"model_version": R.VERSION, "bundle_sha256": hashlib.sha256(b"bundle").hexdigest(), "cutoff": "2026-11-23",
            "z": {"2": [-1.0, -0.2, 0.9], "5": [-0.9, -0.3, 0.8]}, "band": {"2": [-1.3, 1.2], "5": [-1.3, 1.2]}}
    path = tmp_path / "levels.json"
    path.write_text(json.dumps(good))
    assert L.load_levels(path, bundle) == {h: {"z": good["z"][str(h)], "band": good["band"][str(h)]} for h in (2, 5)}
    if change is None:
        path.unlink()
    else:
        path.write_text(change if isinstance(change, str) else json.dumps({**good, **change}))
    assert L.load_levels(path, bundle) is None


def test_make_refuses_a_result_that_did_not_pass(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"outcome": "FAIL"}))
    with pytest.raises(SystemExit, match="PASS"):
        L.main(["make", "--result", str(tmp_path)])


def test_make_refuses_a_pass_of_another_experiment(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"outcome": "PASS", "run_id": "r13", "code_sha256": {"combined": "x"}}))
    with pytest.raises(SystemExit, match="R16"):
        L.main(["make", "--result", str(tmp_path)])


def test_make_writes_levels_that_name_their_r16_run(tmp_path, monkeypatch):
    fr = _many(10, 500)
    b = R.train_bundle(fr)
    bundle = tmp_path / "b.joblib"
    bundle.write_bytes(b"bundle")
    monkeypatch.setattr(R, "load_bundle", lambda path=None: b)
    monkeypatch.setattr(R, "BUNDLE", bundle)
    monkeypatch.setattr(R, "frames_of", lambda panel, real=R.frames_of: fr if panel is None else real(panel))
    monkeypatch.setattr(L, "build_panel_ragged", lambda symbols: None)
    monkeypatch.setattr(L, "LEVELS", tmp_path / "levels.json")
    (tmp_path / "result.json").write_text(json.dumps({"outcome": "PASS", "run_id": "run-1", "code_sha256": L.R16_CODE_SHA256}))
    L.main(["make", "--result", str(tmp_path)])
    assert json.loads((tmp_path / "levels.json").read_text())["r16_run_id"] == "run-1"
    assert L.load_levels(tmp_path / "levels.json", bundle) is not None


def test_importing_levels_does_not_pull_the_research_runner():
    """The live push imports levels: a break in r13 must not stop it."""
    code = "import sys, ai_core.models.rangecast.levels; sys.exit('ai_core.models.rangecast.r13' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=paths.ROOT).returncode == 0
