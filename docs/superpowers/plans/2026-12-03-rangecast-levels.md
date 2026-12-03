# rangecast levels: giá ứng với 20% / 50% / 80% — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm cho mỗi dự báo T+2, T+5 ba mức giá mà xác suất đóng cửa bằng hoặc thấp hơn là 20%, 50%, 80%; kiểm trên 6 fold rồi mới đẩy sang web.

**Architecture:** Lấy phân vị 20/50/80 của `z = r / σ̂` trên khối calib (đúng nguồn đang sinh hai biên dải), nhân với σ̂ của từng dòng. Không đổi mô hình, bundle, version hay bảng `range_forecast`. File `data/rangecast/levels.json` (6 số) vừa chứa kết quả vừa là công tắc: không có file thì live chạy như hôm nay.

**Tech Stack:** numpy, pandas, pytest, psycopg. Chỉ `.venv`, không torch, không thêm thư viện.

**Spec:** `docs/superpowers/specs/2026-12-03-rangecast-levels-design.md`

## Global Constraints

- "20%: X" = 20% khả năng giá đóng cửa phiên đích **bằng hoặc thấp hơn** X.
- Mức giá = `close · exp(z_p · σ̂)`, giữ trong dải 80% của chính dòng đó. Không ép mức 50% bằng giá hiện tại, không làm trơn.
- Không đổi `rangecast.VERSION`, bundle live, schema `range_forecast`; dòng đã lưu không bao giờ viết lại.
- Không chạy lại R11/R13; không đụng holdout mmf, `docs/reports/mmf_lock.json`, worktree `AI_Core-r13`.
- Làm trong worktree riêng (cron chạy thẳng từ checkout chính, merge vào đó là deploy; không merge 15:00–16:00 ngày giao dịch). Chạy bằng `PYTHONPATH=$WT $LIVE/.venv/bin/python`, `LIVE` = checkout chính, `WT` = worktree.
- `ai_core.fusion` không import torch (`tests/test_architecture.py`).
- R16 chấm đúng một lần; file `SCORED` chặn lần sau. FAIL/INVALID thì dừng sau Task 2, không thử biến thể.
- Kết quả R16 là vùng phát triển, không phải xác nhận độc lập; báo cáo phải ghi vậy.
- `git commit` kết thúc bằng `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- Nhánh `range-guard`, `news-snapshot`, `retire-volcast` cùng sửa `ai_core/fusion/stocksense.py` và chưa merge. Trước Task 4 xem nhánh nào đã vào checkout chính, tách worktree từ đó.

## Review Focus

1. `levels.json` hỏng, dở dang, hoặc của bundle khác → vẫn đẩy dải như cũ, không có mức. (Task 3, 4)
2. Có `levels.json` nhưng web chưa chạy migration → vẫn đẩy dải, không lỗi cả lượt push. (Task 4)
3. Dòng sinh bởi bundle cũ, chưa đẩy, gặp `levels.json` của bundle mới → không có mức, có cảnh báo. Hàm chặn trong dải thực sự đổi một số → cũng cảnh báo. (Task 4)
4. Giá lịch sử bị nhà cung cấp điều chỉnh lại sau khi train → `make` từ chối thay vì ghi số lệch với bundle. (Task 3)
5. Sai số dấu phẩy động ở đúng biên 3 điểm (0,23 − 0,20) → vẫn tính là đạt. (Task 1)

---

### Task 1: Tính mức, đo và chấm (hàm thuần)

**Files:**
- Create: `ai_core/models/rangecast/levels.py`
- Test: `tests/models/rangecast/test_levels.py`

**Interfaces:**
- Consumes: `R.frame`, `R.fit`, `R.sigma`, `R.z_quantiles`, `R.band`, `R.emission_mask` (`rangecast.py`); `eligible_rows`, `folds` (`r13.py`); `split_samples`, `Fold` (`ai_core.prices.splits`).
- Produces: `P = (0.20, 0.50, 0.80)`; `TOL = 0.03`; `z_levels(r, sig) -> list[float]` (3 số); `level_pcts(sigma, z, lo_pct, hi_pct) -> np.ndarray` cỡ `(n, 3)`, tỉ lệ so với giá đóng cửa; `compute(frames, fold_list=None) -> {"pooled": [{"h","p","n","realized"}], "by_fold": [{"h","fold","p","n","realized","z","mean_r"}]}` (`mean_r` = log-return trung bình của các hàng được đo trong fold đó, để đọc pha tăng/giảm); `grade(pooled) -> {"outcome": "PASS"|"FAIL"|"INVALID", "reasons": [str]}`.

- [ ] **Step 1: Viết test**

```python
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
```

- [ ] **Step 2: Chạy để thấy fail**

Run: `PYTHONPATH=$WT $LIVE/.venv/bin/python -m pytest -q tests/models/rangecast/test_levels.py`
Expected: FAIL, `cannot import name 'levels'`

- [ ] **Step 3: Cài đặt trong `levels.py`**

- `level_pcts`: `expm1(outer(sigma, z))` rồi `clip` theo `lo_pct`, `hi_pct` từng dòng.
- `compute`: mỗi h, mỗi fold: fit trên train + tune, `z_levels` và dải trên calib, đo trên eval, như `R.eval_fold`. Chỉ đo hàng eval mà live sẽ phát: `eligible_rows(...).reason == ""` và `emission_mask(...).emit`. `realized` = tỉ lệ `r <= log1p(mức)`; gộp trên mọi hàng của mọi fold.
- `grade`: INVALID nếu không đủ 6 dòng, `n == 0` hoặc số không hữu hạn; PASS khi mọi dòng `|realized − p| <= TOL + 1e-12`, còn lại FAIL.

- [ ] **Step 4: Chạy lại**, expected: 4 passed.

- [ ] **Step 5: Commit** `rangecast: 20/50/80 price levels and their scoring functions (R16)`

---

### Task 2: Ghi luật, chủ dự án ký, chấm R16 một lần

**Files:**
- Modify: `ai_core/models/rangecast/levels.py`
- Create: `docs/reports/rangelevels_preregistration.md`, `docs/reports/rangelevels_report.md`
- Test: `tests/models/rangecast/test_levels.py`

**Interfaces:**
- Consumes: Task 1; `r13.load_inputs(snapshot_dir) -> (frames, dataset_id)`.
- Produces: `code_sha256() -> str` (nối nội dung `rangecast.py` + `levels.py`); `run(snapshot_dir, out_root, dataset_id, code_sha) -> Path` ghi `SCORED`, rồi `result.json` có `outcome`, `reasons`, `pooled`, `by_fold`, `dataset_id`, `code_sha256`; CLI `python -m ai_core.models.rangecast.levels eval --snapshot D --out-root D --dataset-id ID --code-sha256 H`.

- [ ] **Step 1: Viết test**

```python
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
```

- [ ] **Step 2: Chạy để thấy fail**, rồi cài `code_sha256`, `run`, CLI theo đúng trình tự của `r13.run` (kiểm khóa → tính trong bộ nhớ → tạo thư mục → `SCORED` ghi đầu tiên). Chạy lại: 5 passed. Commit `rangecast: R16 single-use runner`.

- [ ] **Step 3: Viết `rangelevels_preregistration.md`** theo mẫu `rangecast31_preregistration.md`, gồm: snapshot `$LIVE/data/rangecast/r13/staging/snapshots/b5bbfdba2138566c` và `dataset_id` đầy đủ trong manifest của nó; `code_sha256` vừa in ra; 6 fold D, E, Fb, A, B, C; thư mục kết quả `$LIVE/data/rangecast/levels_r16/runs`; lệnh chạy; định nghĩa mức; cổng ±3 điểm cho cả 6 ô (gộp 6 fold); bảng từng fold chỉ để mô tả, không phải cổng, và PASS chỉ nói đúng **trung bình**, vì fold tăng và fold giảm có thể bù nhau; cách đọc: PASS mới làm Task 3–4, FAIL/INVALID thì ghi báo cáo và dừng. Ghi rõ đã nhìn trước: ngày 2026-12-03 đã tính trên calib của bundle live mức 20/50/80 của FPT, HPG, VCB (mức 50% thấp hơn giá đóng cửa 0,3–0,9%) và tỉ lệ ba phần bằng nhau của dải (T+2 25/35/20, T+5 24/36/20); 6 fold đã được xem nhiều lần.

- [ ] **Step 4: DỪNG. Đưa file cho chủ dự án ký.** Không chạy gì trên snapshot trước khi có chữ ký; ghi giờ ký vào đầu file và commit.

- [ ] **Step 5: Chạy một lần** lệnh đã ghi. Expected: in `R16: <outcome> -> <thư mục>`.

- [ ] **Step 6: Viết `rangelevels_report.md`**: outcome, bảng `pooled`; **bảng đầy đủ từng fold** (h, fold, `mean_r`, và `realized − p` của cả ba mức); số lớn nhất của `|realized − p|` theo fold, nhất là mức 50%; mức 50% có thấp hơn giá đóng cửa ổn định giữa các fold không (dấu của `z` ở `by_fold`); câu "PASS không có nghĩa đúng ở từng giai đoạn thị trường"; giới hạn "vùng phát triển, không phải xác nhận độc lập". Commit `docs: R16 price levels report`. **Nếu không PASS: dừng kế hoạch ở đây.**

---

### Task 3: Sinh `levels.json` từ bundle live

**Files:**
- Modify: `ai_core/models/rangecast/levels.py`
- Test: `tests/models/rangecast/test_levels.py`

**Interfaces:**
- Consumes: `result.json` của Task 2; `R.load_bundle`, `R.BUNDLE`, `R.symbols_of`, `R.HOLD`; `build_panel_ragged`.
- Produces: `LEVELS = paths.RANGECAST / "levels.json"`, nội dung `{"model_version", "bundle_sha256", "cutoff", "z": {"2": [3 số], "5": [3 số]}, "band": {"2": [z10, z90], "5": [z10, z90]}}` (`band` chép từ bundle); `live_levels(frames, bundle) -> dict[int, list[float]]` (chỉ 3 số mỗi h); `load_levels(path=LEVELS, bundle_path=R.BUNDLE, version=R.VERSION) -> {h: {"z": [3 số], "band": [z10, z90]}} | None`; CLI `levels make --result <thư mục R16>`.

- [ ] **Step 1: Viết test**

```python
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
                                    {"z": {"2": [-1, 0, 1]}}, "not json", None])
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
```

- [ ] **Step 2: Chạy để thấy fail**
- [ ] **Step 3: Cài đặt.** `live_levels`: cắt frames tại `bundle["cutoff"]`, lấy `R.HOLD` phiên usable cuối đúng như `train_bundle`; hai biên z tính lại lệch `bundle[h]["z"]` quá `1e-3` thì `ValueError` (ngày 2026-12-03 lệch 3e-5). `load_levels` không bao giờ raise: thiếu file thì im lặng trả `None`; hỏng, sai hash, sai version, không đủ cả hai h, hoặc mỗi h không có `z` là 3 số và `band` là 2 số, hữu hạn, tăng dần, thì in một cảnh báo và trả `None`.
- [ ] **Step 4: Chạy lại**, expected: pass. Commit `rangecast: levels.json from the live bundle`.

Không chạy `make` trên live ở task này; đó là bước deploy.

---

### Task 4: Đẩy `level_pcts` sang web

**Files:**
- Modify: `ai_core/fusion/stocksense.py` (`push_ranges`, `main`)
- Modify: `tests/fusion/test_stocksense.py` (DDL `forecast_ranges` thêm `level_pcts real[]`)
- Modify: `CLAUDE.md` (đoạn rangecast: R16, `levels.json`, cột mới)

**Interfaces:**
- Consumes: `levels.level_pcts`, `levels.load_levels`.
- Produces: `push_ranges(sq, pg, version=RANGE_VERSION, since=None, levels: dict | None = None) -> int` (`levels` đúng dạng `load_levels` trả về) (giữ mọi tham số khác mà nhánh đã merge thêm vào); cột Postgres `forecast_ranges.level_pcts real[]`, NULL được.

Hợp đồng cho web (chép vào kế hoạch web):
- Cột `forecast_ranges.level_pcts real[]`, NULL được, 3 phần tử. **Không** đặt CHECK về thứ tự (mức bị chặn có thể bằng nhau); một CHECK trượt sẽ làm hỏng cả lượt đẩy. Kiểu khác mảng số thì AI_Core bỏ qua mức.
- `level_pcts`: 3 tỉ lệ so với giá đóng cửa của `data_date`, theo thứ tự 20%, 50%, 80%; giá = `baseClose · (1 + pct)`.
- Nghĩa: xác suất giá đóng cửa phiên đích bằng hoặc thấp hơn mức đó.
- NULL: không hiện mức. Chưa có giá đóng cửa thì hiện theo %.
- Câu chữ bắt buộc: tỉ lệ lịch sử, không phải giá mục tiêu hay dự báo tăng giảm.
- Hiển thị dạng thanh phân vị (box/bar), không để con số 50% đứng trơ cạnh giá hiện tại; nếu mức 50% vẫn thấp hơn giá đóng cửa thì ghi nhãn trung tính "Trung vị lịch sử gần đây".

- [ ] **Step 1: Viết test** (ở đầu file: `import numpy as np` nếu chưa có, và `from ai_core.models.rangecast.rangecast import band`)

```python
BAND_Z = (-1.3, 1.2)
LEVELS = {2: {"z": [-1.0, -0.2, 0.9], "band": list(BAND_Z)}, 5: {"z": [-0.9, -0.3, 0.8], "band": list(BAND_Z)}}
PCTS = "SELECT horizon, level_pcts FROM forecast_ranges ORDER BY horizon"


def matched(h=5, sigma=0.03, **kw):
    """A range row exactly as predict_rows writes it for a bundle with BAND_Z."""
    lo, hi = band(np.array([sigma]), BAND_Z, h)
    return rng(h=h, sigma=sigma, lo_pct=float(np.expm1(lo[0])), hi_pct=float(np.expm1(hi[0])), **kw)


def test_push_ranges_stores_the_levels_of_the_row(pg, capsys):
    assert push_ranges(sq_ranges([matched(h=2), matched(h=5)]), pg, levels=LEVELS) == 2
    got = dict(all_rows(pg, PCTS))
    for h in (2, 5):
        assert got[f"t{h}"] == pytest.approx(np.expm1(0.03 * np.array(LEVELS[h]["z"])), abs=1e-6)
    assert "WARNING" not in capsys.readouterr().out


def test_push_ranges_gives_no_levels_to_a_row_of_another_calibration(pg, capsys):
    assert push_ranges(sq_ranges([rng()]), pg, levels=LEVELS) == 1      # its band is not BAND_Z * sigma
    assert all_rows(pg, PCTS) == [("t5", None)]
    assert "WARNING" in capsys.readouterr().out


def test_push_ranges_warns_when_the_clamp_changes_a_level(pg, capsys):
    sq = sq_ranges([matched(sigma=0.5)])                                # band cut at the exchange limit on both sides
    assert push_ranges(sq, pg, levels=LEVELS) == 1
    want = [np.expm1(5 * np.log(0.93)), np.expm1(-0.15), np.expm1(5 * np.log(1.07))]
    assert all_rows(pg, PCTS)[0][1] == pytest.approx(want, abs=1e-6)
    assert "WARNING" in capsys.readouterr().out
    push_ranges(sq, pg, levels=LEVELS)                                  # already stored: no repeated warning
    assert "WARNING" not in capsys.readouterr().out


def test_push_ranges_without_levels_leaves_them_null(pg):
    assert push_ranges(sq_ranges([rng()]), pg) == 1
    assert all_rows(pg, PCTS) == [("t5", None)]


def test_push_ranges_still_pushes_before_the_web_migration(pg):
    pg.execute("ALTER TABLE forecast_ranges DROP COLUMN level_pcts")
    assert push_ranges(sq_ranges([matched()]), pg, levels=LEVELS) == 1
```

- [ ] **Step 2: Chạy để thấy fail**

Run: `STOCKSENSE_TEST_DATABASE_URL=... PYTHONPATH=$WT $LIVE/.venv/bin/python -m pytest -q tests/fusion/test_stocksense.py` (lấy URL database test; không có URL thì test bị skip, **không** tính là pass)
Expected: FAIL, `unexpected keyword argument 'levels'`

- [ ] **Step 3: Cài đặt.** Thêm `r.sigma` vào SELECT. Mỗi dòng: tính lại `R.band(sigma, entry["band"], h)`; nếu `expm1` của nó lệch `lo_pct`/`hi_pct` quá `1e-6` thì dòng đó thuộc calib khác → NULL (ngày 2026-12-03, 248/248 dòng live khớp tuyệt đối). Nếu khớp: `level_pcts(...)`, và ghi nhận nếu kết quả khác bản chưa chặn. Chỉ đếm dòng **thực sự được chèn**, rồi in tối đa một dòng `stocksense: WARNING ...` cho mỗi loại, kèm số dòng. Chỉ đưa `level_pcts` vào INSERT khi có `levels` **và** `information_schema.columns` (schema hiện tại) có cột đó. `main` truyền `levels=load_levels()`. `ON CONFLICT DO NOTHING` giữ nguyên: dòng đã đẩy trước đó vẫn NULL, không backfill.

- [ ] **Step 4: Chạy lại** file test trên, rồi hai lệnh pytest của `CLAUDE.md`. Expected: mọi test cũ vẫn pass, cộng test mới.

- [ ] **Step 5: Commit** `fusion: push rangecast price levels when levels.json and the column exist`

---

## Sau kế hoạch (cần chủ dự án đồng ý từng bước)

1. Viết kế hoạch web trong `../StockSenseVN/docs`: migration thêm `forecast_ranges.level_pcts`, API, giao diện.
2. Deploy: migration web → merge AI_Core (ngoài 15:00–16:00) → `levels make --result ...`. Quay lại: xóa `data/rangecast/levels.json`. Việc này chỉ dừng đẩy mức **mới**: mức đã đẩy vẫn nằm trong `forecast_ranges` (còn hiện khoảng 7 ngày), muốn gỡ phải ẩn ở web.
3. Train lại bundle thì `levels.json` tự mất hiệu lực (sai hash); chạy lại `make`. Dòng của bundle cũ chưa kịp đẩy sẽ không có mức.
