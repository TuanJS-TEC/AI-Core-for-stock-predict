# rangecast 31 mã (R13) Implementation Plan, bản 3 (sửa theo hai vòng review 2026-11-25)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Trả lời một câu hỏi: mở rộng `rangecast` lên 31 mã có đáng triển khai mà không làm 15 mã đang phục vụ kém đi quá mức cho phép so với **mô hình 15 mã huấn luyện lại cùng giao thức** hay không; chỉ khi đạt và chủ dự án đồng ý mới chạy live thành `rangecast-v2`.

**Architecture:** Chỉ giá, không tin, không BCTC. Code viết trong git worktree (cron live chạy code của cây chính, nên sửa ở cây chính là sửa live). Dữ liệu thí nghiệm nằm trong thư mục staging 31 mã, `data/prices` không đổi cho tới Task 10. R13 là một runner chạy cả hai nhánh 31 và 15 trên cùng snapshot, cùng lịch, rồi mới ghi kết quả. Bundle ứng viên được predict vào DB thử trước khi chuyển live.

**Tech Stack:** Python 3.14 `.venv` (pandas, scikit-learn, joblib, sqlite3, pytest); không torch.

**Spec:** `docs/superpowers/specs/2026-11-13-price-range-forecast-design.md` (mô hình §4, luật đọc §5, đường chạy live §6). Việc mở rộng chưa có spec riêng; tập mã lấy từ `pooled31` trong `docs/superpowers/specs/2026-11-16-volcast-expansion-contract.md` (không tuyên bố là VN30 chính thức); đối chiếu R11 ở `docs/reports/rangecast_report.md`.

## Global Constraints

- **Đường dẫn:** `LIVE=/home/administrator/TLS/tuanhm@linux/AI_Core`; `WT=/home/administrator/TLS/tuanhm@linux/AI_Core-r13`; `R13=$LIVE/data/rangecast/r13` (không cron nào đọc). Trước Task 10, lệnh chạy từ `$WT` với `PYTHONPATH=$WT $LIVE/.venv/bin/python` (không `-I`/`-E`), đường dẫn dữ liệu luôn tường minh và tuyệt đối (`data/` trong worktree gần như trống). Không sửa file code trong `$LIVE` trước Task 10.
- Trước Task 10 không ghi vào `$LIVE/data/prices`, `$LIVE/data/news/nlp.db`, `$LIVE/data/rangecast/rangecast.joblib`; không đổi crontab.
- Không `git commit`/`push` nếu chủ dự án chưa yêu cầu.
- 31 mã = ACB BCM BID BVH CTG FPT GAS GVR HDB HPG MBB MSN MWG NVL PLX POW SAB SHB SSB SSI STB TCB TPB VCB VHM VIB VIC VJC VNM VPB VRE. `production15` = `ai_core.prices.config.TICKERS`; `expansion16` = 16 mã còn lại (nhóm đánh giá). Khác với "11 mã cần nạp" (file chưa có trong `data/prices`).
- Không đổi: `volcast.SYMBOLS`, `PC.TICKERS`, `docs/reports/mmf_lock.json`, `ai_core/fusion/*`, lệnh `eval` và hai file R11 (`docs/reports/rangecast_report.md`, `data/rangecast/eval.md`). `VERSION` giữ `rangecast-v1` cho tới Task 9.
- Mô hình giữ như R11: `HAR`/`FEATS`, `Q=(0.10,0.90)`, `band`, `HOLD=126`.
- **Hai chỗ lệch spec, chủ dự án quyết ở Task 7:** (a) §7 quyết định 5 không mở rộng số mã; (b) §4 train từ 2019 để học đuôi 3/2020 và 2022, còn R13 cắt **dữ liệu đầu vào** từ 2021-01-04 (11 mã trong `prices_ext` không có sớm hơn): còn 2022, mất 3/2020; hàng dùng được đầu tiên đến sau cửa sổ làm nóng HAR 22 phiên.
- **Hai chỗ lệch nữa, thuộc luật chấm:** (c) G1 chỉ nhận "Dùng được" (spec §5 vẫn cho hiển thị dải khi "có lưu ý"); đây là chính sách phát hành của R13, không đổi `verdict()`. Theo code hiện tại, "Dùng được" đòi coverage gộp trong [0,77; 0,83] ở cả hai h **và** cận trên của pinball(har − naive20) < 0 ở cả hai h. (d) Cổng được chấm trên tập hàng mà chính sách live sẽ phát, không phải tập `usable` của R11.
- **Một nguồn duy nhất cho chính sách phát:** hàm `emission_mask` (Task 5) được cả `predict_rows` và runner R13 dùng. Fit, tune, calib giữ quy tắc hàng của R11.
- Spec §2, §5: dải giá không phải giá mục tiêu hay khuyến nghị; R13 dùng lại vùng phát triển của R11, **kể cả khi đạt cũng không phải xác nhận độc lập**.
- Spec §6, giữ nguyên: nếu phiên hôm nay chưa có thì dự báo cho phiên mới nhất đã lưu, `base_date` ghi đúng phiên đó; hàng đã ghi không sửa.
- **Chính sách `*_mkt` (ngưỡng vận hành, không được R11 chứng minh; khóa ở Task 7):** số mã đóng góp của một phiên = số mã có đủ 7 đặc trưng HAR hữu hạn; tối thiểu `ceil(0.9 × số mã của tập)` (31 → 28; 15 → 14). Phiên dưới mức đó: hàng không dùng được khi train/eval, và predict không xuất hàng nào. Một quy tắc cho train, eval, predict. Thiếu giá ở một mã không đổi **dữ liệu giá gốc** của mã khác, nhưng có thể đổi `*_mkt` và dự báo của chúng.
- Baseline test: lệnh `.venv` trong CLAUDE.md. Trên `$LIVE` ngày 2026-11-16 là 258 passed + 22 skipped; Task 0 đo lại trong `$WT`.
- `ai_core/prices/__init__.py`, `ai_core/__init__.py` giữ rỗng; `prices` không import `news`/`models`.

## Sự thật đã xác minh (2026-11-25)

- **`make_mag_labels` loại hàng chéo mã:** một NaN ở một mã đặt `missing_session` cho **mọi** mã (`close.isna().any(axis=1)`). Chạy thử: một NaN của CCC làm AAA mất 6 hàng ở h=5. Với 31 mã, đoạn SSB chưa niêm yết và 3 phiên thiếu của SHB sẽ xóa nhãn của cả 31 mã, còn nhánh 15 mã thì không. Sửa ở Task 1.
- **Panel đệm NaN bỏ mất một chốt an toàn:** `build_panel` raise khi các mã lệch ngày. Chạy thử trên khung đệm: chỉ 1/3 mã có phiên mới nhất thì `predict_rows` vẫn xuất hàng, `*_mkt` chỉ từ 1 mã. Sửa ở Task 5.
- **Seam chỉ loại cửa sổ nhãn:** bước nhảy tại phiên 100, h=2: chỉ phiên 98, 99 bị `seam`; 22 phiên 100..121 có bước nhảy trong cửa sổ HAR vẫn `usable`. `predict` thì bỏ mã có bước nhảy trong 23 phiên cuối (`SEAM_SESSIONS`). R11 cũng chạy như vậy.
- Phiên thiếu ở giữa lịch với **mọi** mã vẫn hiện thành hàng NaN (lịch = ngày thường trừ nghỉ, hợp ngày quan sát). Phiên **mới nhất** thiếu ở mọi mã thì lịch lặng lẽ kết thúc sớm.
- `split_samples` đã purge theo `label_end_date <= mốc cuối khối` cho từng khối, nên nhãn fit không nhìn sang calib/eval.
- `paired_diff`: lấy trung bình chênh lệch theo ngày (các mã cùng ngày đi cùng nhau), rồi moving block bootstrap **vòng tròn** trên ngày, khối 20 phiên (`PC.BOOTSTRAP_BLOCK`), `n=2000`, `seed=0`, trả phân vị 2,5 và 97,5. Hàm không kiểm khóa trùng/thiếu. Trục ngày ghép 6 fold có một khoảng trống (2025-07-25 → 2026-01-23), nên một khối có thể bắc qua.
- Web: batch mới nhất = `ORDER BY data_date DESC, id DESC`; dự báo (kể cả bản stale 7 ngày) chỉ lấy cùng `model_version` với batch đó (`StockSenseVN/apps/api/src/market/repository.js`).

## Review Focus

1. SSB niêm yết muộn, SHB thiếu 2021-10-06..08: chỉ chính mã đó mất hàng nhãn; mã khác giữ nguyên số hàng `ok`. (Task 1)
2. Đồng bộ lỗi một phần (ít mã có phiên mới nhất): predict không xuất dự báo từ `*_mkt` của vài mã. (Task 5)
3. Bundle v1 (không có `symbols`) trên cùng bộ giá phải cho đúng các hàng như trước khi sửa. (Task 5)
4. `train`/`r13`/predict thử không ghi đè file nào đã tồn tại và không chạm DB live. (Task 5, 6, 9)
5. Quay về v1 sau khi v2 đã đẩy: web vẫn có thể chọn batch v2; rollback chỉ xong khi truy vấn đọc xác nhận. (Task 10)

Ba điểm của luật chấm có test riêng ở Task 5–6: mask khi eval trùng với hàng live phát ra ở mọi phiên; khối bootstrap không bắc qua fold; nhánh 31 bỏ hàng mà nhánh 15 phục vụ thì bị đếm và có thể FAIL.

---

### Task 0: Worktree và baseline

- [ ] **Step 1:** `git -C $LIVE worktree add $WT -b r13-universe31 HEAD` (skill `superpowers:using-git-worktrees`). `git -C $LIVE status --short` không có file code chưa commit (2026-11-25: chỉ hai parquet Finhay và các file docs).
- [ ] **Step 2:** `cd $WT && PYTHONPATH=$WT $LIVE/.venv/bin/python -c "import ai_core;print(ai_core.__file__)"` → đường dẫn bắt đầu bằng `$WT`.
- [ ] **Step 3:** chạy lệnh test `.venv` trong `$WT`; ghi số passed/skipped làm baseline. Test nào fail vì thiếu `data/` thì ghi tên, không sửa.

*Task 1, 2, 5, 6 chỉ dùng dữ liệu tổng hợp, làm được ngay sau Task 0.*

### Task 1: Panel đệm NaN và nhãn theo từng mã

**Files:** Modify `ai_core/prices/data.py` (thêm hàm, không sửa hàm cũ), `ai_core/models/rangecast/rangecast.py` (`targets`); Create `tests/prices/test_data_ragged.py`; Modify `tests/models/rangecast/test_rangecast.py`

**Interfaces:** Produces `build_panel_ragged(tickers, raw=None, stock_dir=None, holidays=None) -> Panel` (`raw` dạng `load_ohlcv`). `targets(frames, h)` giữ chữ ký và cột, trạng thái tính theo từng mã.

- [ ] **Step 1: Test panel** (dữ liệu tổng hợp, `holidays` rỗng): `test_late_listing_is_padded_with_nan` (B muộn 10 phiên → 10 hàng đầu NaN, cùng `dates`; `build_panel` cùng `raw` thì `ValueError`); `test_matches_build_panel_when_aligned` (`ohlcv`, `dates`, `calendar` bằng nhau); `test_missing_inner_session_is_nan_and_stamp_is_filled` (`stamps` không NaT); `test_dataset_id_read_from_manifest` (`{"dataset_id":"abc"}` → `"abc"`; không manifest → `None`).
- [ ] **Step 2: Test nhãn và đặc trưng:**
  - `test_one_symbols_gap_does_not_drop_other_symbols_labels`: `_frames(200)`, đặt NaN OHLC của CCC tại phiên 100; với h=2 và h=5, cột `status` của AAA bằng đúng khi không có NaN; CCC có `missing_session` tại các phiên `100-h..100`.
  - `test_gap_blanks_the_har_windows_that_cross_it`: đặc trưng `har_rv_m` của CCC là NaN ở phiên 100..122 và hữu hạn lại ở 123.
  - `test_jump_is_seam_only_inside_the_label_window`: nhân giá AAA từ phiên 100 với 1,10; h=2 → `seam` đúng phiên 98, 99; h=5 → đúng 95..99. (Ghim hành vi hiện tại; `make_labels` không dùng trong rangecast và không có trạng thái seam nên không test.)
- [ ] **Step 3: Chạy, thấy fail** ở test panel và test nhãn chéo mã.
- [ ] **Step 4: Cài.** `build_panel_ragged`: chỉ số chung = hợp các chỉ số; `reindex` từng mã; `stamp` điền từ hợp `stamp` theo ngày; gọi `build_panel(tickers, raw=padded, holidays=holidays)`; `dataset_id` đọc từ `manifest.json` khi `raw is None` (docstring: không kiểm khớp manifest). `targets`: gọi `make_mag_labels({s: f}, h)` cho từng mã rồi concat (`r`, `status`, `label_end_date` không phụ thuộc trung vị chéo mã). Không sửa `labels.py` vì mmf dùng quy tắc chéo mã.
- [ ] **Step 5:** `tests/prices tests/models/rangecast tests/test_architecture.py` → failed 0.

### Task 2: Kiểm toán giá

**Files:** Create `ai_core/prices/audit.py`, `tests/prices/test_audit.py`

**Interfaces:** Produces `audit(stock_dir, symbols, ref_dir=None, holidays=None) -> tuple[pd.DataFrame, pd.DataFrame]`:
- bảng mã, cột `symbol, rows, first, last, gaps, jumps, gap_jumps, max_abs_ret, zero_volume, basis_diff_max`; lịch tham chiếu = lịch của `build_panel_ragged(symbols)`; `gaps` = phiên lịch trong [first, last] của mã không có dòng; `jumps` = |close/close phiên lịch liền trước − 1| > `PC.SYNC_RET_BAND`; `gap_jumps` = cùng ngưỡng nhưng hai quan sát cách nhau hơn 1 phiên lịch (đếm riêng); `basis_diff_max` = NaN khi không có `ref_dir` hoặc không có ngày chung.
- bảng sự kiện, cột `symbol, date, prev_date, prev_close, close, sessions_between, ret, reason` (`reason` = `jump` | `gap_jump`).
- `main(argv)`: `--stock-dir --symbols --ref-dir --out` (markdown cả hai bảng).

- [ ] **Step 1: Test:** mã X có một phiên thiếu mà giá hai bên chênh +12%, một bước nhảy một phiên +10% chỗ khác, một dòng volume 0, `ref_dir` lệch 0,05 ở một ngày → `gaps==1, jumps==1, gap_jumps==1, zero_volume==1, basis_diff_max==approx(0.05)`; bảng sự kiện có 2 dòng, `sessions_between` là 1 và 2. Mã Y sạch → các số đếm 0.
- [ ] **Step 2: Fail → Step 3: Cài → Step 4: Pass**, kèm `tests/test_architecture.py`.

### Task 3: Staging 31 mã, đồng bộ, đóng băng (không ghi `data/prices`)

**Interfaces:** Produces `$R13/staging/` và snapshot `$R13/staging/snapshots/<id16>/`.

- [ ] **Step 1:** ngoài khung 15:00–16:00 ngày thường (sync chia sẻ hạn mức vendor với cron). `S=$R13/staging`; dừng nếu `$S` đã tồn tại.
- [ ] **Step 2:** `mkdir -p $S`; chép cặp csv+parquet: 20 mã đang có từ `$LIVE/data/prices`, 11 mã (BCM BVH GVR PLX POW SAB SHB SSB TPB VIB VJC) từ `$LIVE/data/prices_ext`. 5 mã BID CTG HDB NVL VHM có ở cả hai thư mục và close chênh tối đa 0.0 trên 1457 phiên.
- [ ] **Step 3:** `cd $WT && VNSTOCK_TELEMETRY=0 VNSTOCK_DISABLE_AGENT_SETUP=1 VNSTOCK_AGENT_TARGETS=none PYTHONPATH=$WT $LIVE/.venv/bin/python jobs/sync_prices.py --stock-dir $S 2>&1 | tee $R13/staging_sync.log` (`--stock-dir` có sẵn; sync ghi `raw/` và `manifest.json` trong `$S`). Có dòng đổi chuẩn điều chỉnh, "cụt" hoặc lỗi ghi → dừng, báo chủ dự án.
- [ ] **Step 4: Kiểm manifest từng mã:** khai báo trước `EXPECTED` = phiên đã đóng gần nhất; một lệnh `python -c` assert tập mã của manifest bằng đúng 31 mã và `last[:10]==EXPECTED` cho **mỗi** mã, in mã vi phạm.
- [ ] **Step 5: Kiểm lịch:** dựng `build_panel_ragged` trên `$S`; mọi ngày trong hợp quan sát phải là ngày thường không nghỉ và có dòng ở ≥ 28 mã; in vi phạm. Có vi phạm → dừng.
- [ ] **Step 6: Đóng băng:** `python -c "from pathlib import Path;from ai_core.prices.snapshot import freeze;print(freeze(Path('$S')))"` (CLI chỉ đóng băng `data/prices`, hàm `freeze` nhận đường dẫn). Ghi `dataset_id`.

### Task 4: Báo cáo kiểm toán

**Files:** Create `$LIVE/docs/reports/universe31_price_audit.md`

- [ ] **Step 1:** chạy `python -m ai_core.prices.audit --stock-dir <snapshot> --symbols <31 mã> --ref-dir $LIVE/data/prices_ext --out ...`.
- [ ] **Step 2: Đối chiếu** (đo thô 2026-11-24 trên `prices_ext`, theo dòng liền nhau nên có thể gộp hai loại bước nhảy): SSB `first==2021-03-24`; SHB `gaps==3`, `jumps+gap_jumps` ≈ 19, `max_abs_ret` ≈ 0,10; BCM BVH GVR PLX POW SAB TPB VIB VJC: ba số đếm bằng 0. `basis_diff_max==0` với các mã trong `prices_ext` (nếu vendor đã điều chỉnh lại giá sau 2026-11-09 thì giải thích bằng sự kiện cụ thể). Lệch khác → dừng, hỏi chủ dự án.
- [ ] **Step 3:** ghi thêm vào báo cáo: số hàng train `usable` của mỗi mã có bước nhảy trong 23 phiên trước đó (hàng mà predict sẽ không xuất), bảng sự kiện của SHB, và "nguyên nhân HNX ±10%: chưa xác minh".

### Task 5: Bundle theo tập mã, chính sách thiếu giá, đường predict thử

**Files:** Modify `ai_core/prices/config.py` (`UNIVERSE31`), `ai_core/models/rangecast/rangecast.py`, `tests/models/rangecast/test_rangecast.py`

**Interfaces:** Produces:
- `PC.UNIVERSE31: list[str]` (sorted); `symbols_of(bundle) -> list[str]` (`bundle["symbols"]`, hoặc `PC.TICKERS`).
- `MIN_MKT_SHARE = 0.9`; `min_contributors(n: int) -> int` = `ceil(0.9*n)`; `contributors(frames) -> pd.Series` theo `as_of_session`. `frame(fr, h)` đặt `usable=False` khi dưới mức.
- `emission_mask(frames) -> pd.DataFrame`, chỉ số `(symbol, as_of_session)`, cột `emit: bool`, `reason: str` (`""` | `"low_contributors"` | `"har_window_incomplete"` | `"seam"`, ưu tiên theo thứ tự đó). Giá trị tại phiên t chỉ dùng dữ liệu đến t. `seam` = có |`pct_change(fill_method=None)`| > `PC.SYNC_RET_BAND` trong `SEAM_SESSIONS` phiên kết thúc tại t (đúng quy tắc `predict_rows` hiện tại). `predict_rows` lấy quyết định phát từ hàng của phiên cuối, nên trả `[]` khi phiên đó dưới mức đóng góp.
- `train_bundle(fr)` thêm `"symbols"`, `"cutoff"` (phiên cuối đã dùng), `"min_contributors"`.
- CLI `train [--universe {15,31}] [--stock-dir D] [--out PATH]`: universe 31 **bắt buộc** `--out`; `--out` trỏ tới file đã tồn tại thì lỗi. Không `--out`, universe 15: hành vi cũ.
- CLI `predict [--bundle PATH --db PATH] [--stock-dir D]`: `--bundle` bắt buộc đi cùng `--db` và ngược lại. Bundle **không** có `symbols` đi đúng đường cũ (`build_panel` mặc định, chặt về thẳng hàng); có `symbols` dùng `build_panel_ragged`. In `base`, số mã đóng góp, mã bị bỏ kèm lý do, và cảnh báo khi `base` cũ hơn phiên đã đóng gần nhất; dưới mức đóng góp → `SystemExit` khác 0 (`live_update.sh` ghi "failed, continuing").

- [ ] **Step 1: Test:**
  - `test_universe31_is_the_contract_set`; `test_symbols_of_old_bundle_falls_back_to_the_15`; `test_train_bundle_records_symbols_cutoff_and_minimum`.
  - `test_v1_rows_are_unchanged`: **trước khi sửa code**, chạy `predict_rows(_frames(...), train_bundle(_frames(500)), created_at="t")` và dán các tuple kết quả vào test làm golden (so số bằng `approx`); thêm một test rằng `main(["predict", ...])` với bundle không `symbols` gọi `build_panel`, không gọi `build_panel_ragged` (monkeypatch cả hai).
  - `test_min_contributors`: 31 → 28, 15 → 14, 3 → 3.
  - `test_partial_sync_emits_nothing`: chỉ 1/3 mã có phiên cuối → `predict_rows == []`.
  - `test_one_missing_symbol_of_31_gets_no_row_others_do`: 31 mã tổng hợp, 1 mã NaN phiên cuối → 60 hàng, `emission_mask` ghi mã đó `har_window_incomplete`.
  - `test_mask_equals_what_predict_emits_at_every_session`: khung tổng hợp có một bước nhảy +10%, một phiên NaN ở một mã và một phiên chỉ 1/3 mã có giá; với **mỗi** phiên t trong đoạn bao các sự kiện đó cộng 30 phiên, tập mã của `predict_rows(khung cắt tại t)` bằng đúng tập mã `emit` của `emission_mask(khung đầy đủ)` tại t.
  - `test_seam_blocks_emission_for_23_sessions`: bước nhảy tại phiên k → `reason=="seam"` ở k..k+22 (khi cửa sổ HAR đủ), `emit` lại ở k+23.
  - `test_all_symbols_missing_newest_session_keeps_old_base_and_warns(capsys)` theo spec §6.
  - `test_train_31_requires_a_new_out_path(tmp_path)`: thiếu `--out` → `SystemExit`; `--out` đã tồn tại → `SystemExit` và nội dung file không đổi.
  - `test_candidate_predict_needs_bundle_and_db_together`.
- [ ] **Step 2: Fail → Step 3: Cài → Step 4:** `tests/models/rangecast` pass; toàn bộ suite `.venv` trong `$WT` không kém baseline; `tests/test_live_schedule.py` pass.

### Task 6: Runner và bộ chấm R13

**Files:** Create `ai_core/models/rangecast/r13.py`, `tests/models/rangecast/test_r13.py` (`rangecast.py`: `evaluate(panel)` trả thêm `"rows"`, bảng R11 không đổi)

**Interfaces:** Consumes `emission_mask`. Produces:
- `fold_block_indices(lengths: list[int], block: int, rng) -> np.ndarray`: chỉ số trên trục ghép các fold; trong **từng** fold, moving block bootstrap **không vòng tròn** (điểm bắt đầu đều trong `[0, n_f − block]`, lấy `ceil(n_f/block)` khối, cắt còn `n_f`). `ValueError` khi `n_f < block`.
- `fold_block_diff(a, b, dates, folds, n=2000, seed=0, block=20) -> (mean, lo, hi)`: trung bình a − b theo ngày; xếp theo (fold, ngày); mỗi vòng lặp lấy chỉ số bằng hàm trên rồi lấy trung bình mọi ngày (nên trọng số fold = số phiên ghép cặp); `mean` là trung bình quan sát, `lo`/`hi` là phân vị 2,5/97,5. Một ngày thuộc hai fold → `ValueError`. Không sửa `paired_diff` (mmf dùng). Hạn chế ghi trong docstring: không vòng tròn nên ngày ở hai đầu fold được lấy ít hơn.
- `compare_subset(pairs31, pairs15, symbols, h) -> {"mean","lo","hi","n","n_days"}`: nhận **tập cặp chung đã dựng sẵn**; ghép một-một theo `(symbol, as_of_session, fold)`; `ValueError` khi khóa trùng, hàng chỉ có một bên, `pb` hoặc `r` không hữu hạn, hoặc `r` hai bên khác nhau; gọi `fold_block_diff`.
- `pair_sets(emitted31, emitted15) -> (both, only15, only31, neither)` trên các khóa `eligible` của `production15`; không hàng nào bị bỏ mà không đếm.
- Với mỗi nhánh, nhóm, h: `eligible` = khóa mã × phiên trong khối eval có nhãn `status=="ok"` và `label_end_date <= eval_end`, tính từ `targets` **trước** mọi bộ lọc phát (số bị loại báo theo lý do: chưa niêm yết, `missing_session`, `seam` của nhãn, nhãn vượt cuối khối); `emitted` = `eligible` mà `emission_mask` cho phát; `scored` = hàng `emitted` có đúng một bản ghi chấm với `lo`, `hi`, `r`, `pb` hữu hạn.
- **Chấm chính** trên `scored`: coverage (gộp theo hàng, và từng mã), `width_pct`, `pinball`; chênh `har − naive20` bằng `fold_block_diff` trên cùng các hàng đó. **Đối chiếu, không dùng để quyết định:** cùng bảng trên mask R11 (`usable`).
- `grade(metrics: dict) -> {"outcome": "PASS"|"FAIL"|"INVALID", "gates": {...}, "reasons": [...]}` theo luật Task 7, đọc số gốc (float), không đọc markdown. `INVALID` (xét trước) = thiếu hoặc sai đầu vào, số đo không hữu hạn, hoặc `scored != emitted` ở bất kỳ nhánh × nhóm × h; `FAIL` = đối soát được nhưng không qua cổng.
- `run(snapshot_dir, out_root) -> Path`: dựng **một** panel 31 mã; nhánh 15 là tập con khung của chính panel đó (cùng lịch); kiểm đầu vào (31 mã, manifest khớp file, quy tắc lịch Task 3 Step 5); tính cả hai nhánh trong bộ nhớ; tạo `out_root/<run_id>/`, ghi `SCORED` **trước**, rồi mới ghi `result.json`, `rows31.parquet`, `rows15.parquet`, `eval31.md`, `eval15.md`. Từ chối chạy nếu bất kỳ thư mục nào dưới `out_root` đã có `SCORED`. Không in số đo nào trước khi cả hai nhánh xong. `result.json` có `run_id, dataset_id, code_sha256` (rangecast.py, r13.py, data.py, labels.py, splits.py, stats.py, mmf/evaluate.py), config (fold, `HOLD`, `MIN_MKT_SHARE`, phương pháp bootstrap, block, n, seed, ngưỡng), ba số `eligible/emitted/scored`, số hàng của bốn tập cặp theo h, bảng chấm chính và bảng đối chiếu mask R11; khóa của `only15`, `only31`, `neither` ghi vào `pair_sets.parquet`.
- Pinball tổng hai phân vị × 10 = Winkler/interval score của dải 80% trên log return, nên không thêm cột.
- CLI: `python -m ai_core.models.rangecast.r13 --snapshot D --out-root D --dataset-id ID --code-sha256 H` (sửa sau review cuối: `run` từ chối trước khi chấm nếu `dataset_id` hoặc hash code khác giá trị đã khóa; `--code-hash` in hash).

- [ ] **Step 1: Test bootstrap:** `test_blocks_never_cross_a_fold`: `lengths=[25, 40, 30]`, 500 lần lấy; mỗi đoạn 20 chỉ số (đoạn cuối của fold bị cắt ngắn hơn) liên tiếp tăng 1 và nằm trọn trong một fold; mỗi fold đóng góp đúng `n_f` chỉ số. `test_fold_offsets_cancel`: hai fold dài bằng nhau, chênh +1 ở fold đầu và −1 ở fold sau → `mean==lo==hi==0` (lấy mẫu trên trục ghép sẽ cho khoảng khác 0). `test_short_fold_raises`.
- [ ] **Step 2: Test ghép cặp và đếm:** `compare_subset`: a thấp hơn b 0,001 mọi hàng → `mean==approx(-0.001)`, `hi<0`; a==b → 0; mỗi lỗi (trùng khóa, thiếu hàng, NaN, `r` lệch) → `ValueError`; hai mã cùng ngày chênh +1 và −1 mọi ngày → `lo==hi==0`. `pair_sets`: dữ liệu nhỏ có đủ bốn loại → số đếm đúng, tổng bằng số khóa `eligible`. `eligible` không đổi khi đổi đặc trưng thành NaN (không phụ thuộc bộ lọc phát). Trên khung tổng hợp, mọi khóa `eligible ∩ emit` có hàng chấm.
- [ ] **Step 3: Test `grade`:** một ca PASS; verdict "Dùng được, có lưu ý" → FAIL, verdict vẫn nằm nguyên văn trong `gates`; coverage nhóm 0,7499 → FAIL; `hi==0.0002` → đạt, `0.00020001` → FAIL; `eligible=1000, emitted=975, scored=975` → FAIL; `emitted=980, scored=979` → INVALID; giữ dịch vụ `both/(both+only15)` = 0,979 → FAIL, 0,98 → đạt; vừa INVALID vừa vượt ngưỡng → INVALID; thiếu số đo hoặc NaN → INVALID. `run` (monkeypatch phần tính nặng): thư mục có `SCORED` → từ chối; lỗi trong nhánh thứ hai → không có file nào, chạy lại được.
- [ ] **Step 4: Fail → Step 5: Cài → Step 6: Pass.**

### Task 7: Ghi trước luật R13 (CỔNG DỪNG)

**Files:** Create `$LIVE/docs/reports/rangecast31_preregistration.md`

- [ ] **Step 1:** ghi giờ soạn, `dataset_id` (Task 3), `code_sha256` (Task 6) và:

| Fold | train đến | tune đến | calib đến | eval đến |
|---|---|---|---|---|
| D | 2024-04-19 | 2024-07-22 | 2024-10-21 | 2025-01-17 |
| E | 2024-07-22 | 2024-10-21 | 2025-01-17 | 2025-04-24 |
| Fb | 2024-10-21 | 2025-01-17 | 2025-04-24 | 2025-07-25 |
| A | 2025-07-25 | 2025-10-24 | 2026-01-23 | 2026-05-04 |
| B | 2025-10-24 | 2026-01-23 | 2026-05-04 | 2026-07-30 |
| C | 2026-01-23 | 2026-05-04 | 2026-07-30 | 2026-10-30 |

  Mỗi khối bắt đầu sau mốc của khối trước; fit trên train+tune, phân vị trên calib, chấm trên eval; mỗi khối purge theo `label_end_date <= mốc cuối khối` cho cả h=2, 5. Dữ liệu đầu vào cắt từ 2021-01-04. Không đọc nhãn sau 2026-10-30.
  - **Tập chấm chính:** `scored` (hàng đủ điều kiện mà chính sách live sẽ phát), cho G1, G2, G3. Bảng mask R11 chỉ để đối chiếu.
  - **G1:** `verdict(cov2, cov5, d2_hi, d5_hi)` trên nhánh 31, gộp 31 mã, đúng bằng "Dùng được"; `d*_hi` lấy từ `fold_block_diff(har, naive20)`. "Dùng được, có lưu ý" báo nguyên văn nhưng là FAIL. Cùng phương pháp bootstrap với G3 vì cận này cũng không được bắc qua fold; do đó `d_hi` của R13 không so trực tiếp được với R11 (R11 dùng `paired_diff` vòng tròn).
  - **G2:** coverage gộp theo hàng của `production15` và của `expansion16` (nhánh 31) đều trong [0,75; 0,85] ở h=2 và 5. Kèm độ rộng, pinball, coverage từng mã, số hàng chấm; các số này không phải cổng.
  - **G3:** trên cặp chung (`both`), `compare_subset(...)["hi"] <= 0.0002` ở **cả hai** h; `hi` là phân vị 97,5 (trong từng fold, không vòng tròn, khối 20, n=2000, seed 0). **0,0002 là mức suy giảm tối đa chủ dự án chọn, R11 không xác thực.** Không nới sau khi xem điểm. So với nhánh 15 huấn luyện lại, không phải bundle v1 live (v1 đã fit trên cả vùng eval nên không chấm lại được).
  - **G4 (giữ dịch vụ):** với `production15`, mỗi h: `both / (both + only15) >= 0.98`. Báo cả `only15`, `only31`, `neither`.
  - **G5 (tỷ lệ phát):** nhánh 31, mỗi nhóm × h: `emitted / eligible >= 0.98`. Tỷ lệ của nhánh 15 chỉ báo cáo.
  - **INVALID** (xét trước): đầu vào không qua kiểm của runner, số đo không đối soát được, hoặc `scored != emitted`.
  - **FAIL:** đối soát được nhưng trượt bất kỳ cổng nào → giữ `rangecast-v1`. **PASS** = G1–G5; **chỉ mở Task 9** (xây và kiểm bundle ứng viên), không cho phép chuyển live.
  - Cả hai ngưỡng 0,98 và `MIN_MKT_SHARE` là chính sách vận hành. G5 có thể FAIL chỉ vì dữ liệu và quy tắc phát; không tính thử tỷ lệ phát trên snapshot trước khi khóa luật.
  - **Chạy một lần:** lỗi kỹ thuật trước khi có `SCORED`: sửa lỗi, ghi vào file này lỗi gì và `code_sha256` mới, được chạy lại; không đổi dữ liệu, tham số, luật. Sau `SCORED`: không chạy lại dưới tên R13.
  - Hạn chế ghi kèm: fit/tune/calib giữ quy tắc của R11 (giữ hàng có bước nhảy trong cửa sổ HAR, dù live không phát hàng như vậy); cả hai nhánh mất tháng 3/2020 nên kết quả không nói gì về khả năng chịu một cú sốc tương tự; sáu fold thuộc vùng phát triển đã xem nhiều lần, nên R13 chỉ là căn cứ **cho thử ứng viên**, không chứng minh v2 đã được kiểm chứng độc lập hay tốt hơn v1 đang chạy.
- [ ] **Step 2: Dừng, trình file đã có `dataset_id`, cấu hình chấm và `code_sha256`, xin chủ dự án ký.** Ý định duyệt nhận ở vòng review 2026-11-25 (**chưa phải chữ ký**, vì lúc đó runner chưa sửa và chưa có hash):

  > Đồng ý chạy R13 một lần cho `pooled31`, đối chiếu với nhánh 15 mã huấn luyện lại trên cùng snapshot, lịch và sáu fold; cắt đầu vào từ 2021-01-04. Giữ ngưỡng đóng góp 28/31 và 14/15. G1 chỉ đạt khi verdict là "Dùng được". G2 giữ [0,75; 0,85] cho từng nhóm ở cả hai horizon trên tập dự báo phù hợp với live. G3 yêu cầu hi ≤ 0,0002 ở cả hai horizon, trên các cặp chung, dùng bootstrap không bắc qua fold; nhánh 31 phải giữ ít nhất 98% số hàng hợp lệ mà nhánh 15 phát trên `production15`. Mỗi nhóm × horizon phải phát ít nhất 98% hàng đủ điều kiện. Giữ seam khi fit như R11, nhưng dùng mask phát dự báo của live khi chấm chính. Lỗi đầu vào hoặc artifact không đối soát được là INVALID; vượt ngưỡng đã chốt là FAIL. PASS chỉ cho phép xây và kiểm bundle ứng viên ở Task 9, không cho phép chuyển live.

  Xác nhận thêm một điểm đoạn trên chưa nói: G1 dùng cùng bootstrap theo fold với G3. Sửa bất kỳ số nào → cập nhật code/test của Task 5–6 và hash **trước** Task 8. Ghi câu ký, giờ ký vào file; sau đó giữ nguyên bất kể kết quả.

### Task 8: Chạy R13 (một lần)

**Files:** `$R13/runs/<run_id>/`, Create `$LIVE/docs/reports/rangecast31_report.md`

- [ ] **Step 1:** xác nhận `code_sha256` hiện tại bằng giá trị trong file luật.
- [ ] **Step 2:** `PYTHONPATH=$WT $LIVE/.venv/bin/python -m ai_core.models.rangecast.r13 --snapshot $R13/staging/snapshots/<id16> --out-root $R13/runs --dataset-id <dataset_id trong file luật> --code-sha256 <hash trong file luật>`.
- [ ] **Step 3:** báo cáo chép từ `result.json`: outcome, G1–G5 với số gốc (verdict nguyên văn), theo nhóm (eligible, emitted, scored, coverage, độ rộng, pinball), bốn tập cặp, theo mã (SHB, SSB nêu riêng), bảng đối chiếu mask R11 (ghi rõ không dùng để quyết định), `run_id`, `dataset_id`, câu "kết quả trên vùng phát triển, không phải xác nhận độc lập". FAIL/INVALID ghi nguyên.

### Task 9: Bundle ứng viên (không ghi live; chỉ khi PASS)

**Files:** Modify `$WT/.../rangecast.py` (`VERSION="rangecast-v2"`) và test liên quan; ghi `$R13/candidate/`

- [ ] **Step 1:** đổi `VERSION` trong `$WT`; suite `.venv` không kém baseline.
- [ ] **Step 2:** `... rangecast train --universe 31 --stock-dir $S --out $R13/candidate/rangecast-v2.joblib`. Kiểm bundle: `version`, `symbols == UNIVERSE31`, `cutoff`, `min_contributors == 28`, `model.n_features_in_ == len(FEATS)`. Nếu dữ liệu mới hơn snapshot R13, ghi rõ: refit theo giao thức đã duyệt, **không phải** artifact đã được chấm.
- [ ] **Step 3:** `... rangecast predict --bundle $R13/candidate/rangecast-v2.joblib --db $R13/candidate/predict.db --stock-dir $S | tee $R13/candidate/predict.log`. Đạt khi: ≥ 28 mã có hàng, mã có hàng có đủ h=2 và 5, số hàng = 2 × số mã có hàng, và mỗi `(mã, horizon)` thiếu được liệt kê với lý do thuộc {`seam`, `har_window_incomplete`}. Đủ cả 31 mã thì 62 hàng. Lý do khác hoặc dưới 28 mã → không đạt.
- [ ] **Step 4:** nếu có `STOCKSENSE_DATABASE_URL`, chỉ đọc: mã nào trong 31 có `analysis_enabled`. Báo riêng "backend dự báo được N mã" và "web hiện được M mã". Không sửa repo StockSenseVN.
- [ ] **Step 5: Dừng:** trình báo cáo ứng viên, xin đồng ý chuyển live.

### Task 10: Chuyển live (CỔNG DỪNG: có đồng ý sau Task 9)

- [ ] **Step 1: Nạp giá live** (ngoài 15:00–16:00; sync không có khóa): chép cặp file 11 mã từ `$S` vào `$LIVE/data/prices` bằng `cp -n` sau khi assert chưa file nào tồn tại; chạy lệnh sync của crontab với `--symbols` 11 mã. Kiểm manifest đủ 31 mã cùng `last`. Chờ **một lần cron sync 15:20** thành công với 31 mã (`logs/sync.log`, dưới 5 phút). Lúc này code live vẫn là v1 và chỉ đọc 15 mã. Rollback bước này: bỏ 22 file mới rồi `jobs/sync_prices.py --no-fetch` để ghi lại manifest (xóa file cần chủ dự án đồng ý).
- [ ] **Step 2: Chuẩn bị:** sao lưu `rangecast.joblib` → `rangecast-v1.joblib`; tạo patch từ worktree (`git -C $WT add -A -- ai_core tests` rồi `git -C $WT diff --cached --binary > $R13/r13.patch`); `git -C $LIVE apply --check $R13/r13.patch` sạch. Ghi `MAX(id)` và các batch `rangecast-%` gần nhất trong Postgres (chỉ đọc).
- [ ] **Step 3: Chuyển** ngoài 15:00–16:00, trong khi giữ khóa để cron live bỏ lượt: `flock $LIVE/data/news/live.lock sh -c '<git apply patch> && <cp candidate sang data/rangecast/rangecast.joblib qua file tạm + mv>'`. Rồi chạy lại predict với `--bundle` live và `--db` thử → như Task 9 Step 3.
> **Sửa đề xuất 2026-11-25 sau diễn tập, CHƯA được chủ dự án duyệt** (`docs/reports/rangecast31_release_readiness.md`): thời điểm ở Step 3 là sai cho rollback. Cron chỉ chạy predict + đẩy web trong 15:00–16:00 ngày thường, trong `live.lock`. Chuyển ngoài khung này thì nhịp 15:00 hôm sau (trước sync 15:20) cho v2 dự báo lại phiên D đã có batch v1, và rollback trên D không còn tác dụng cho web. Thay bằng: giữ `live.lock` từ trước 15:00; đợi sync 15:20 xong và kiểm đủ 31 mã đã có phiên mới D+1 (thiếu thì hủy, thả khóa, vẫn là v1); áp patch + bundle khi còn giữ khóa; thả khóa trước nhịp 15:45. Khi đó v2 không bao giờ đẩy một ngày v1 đã đẩy. Nửa database đã diễn tập (trường hợp B); nửa thời điểm cron chưa diễn tập.
- [ ] **Step 4: Sau cửa sổ live đầu tiên:** kiểm `logs/live.log`, số hàng `rangecast-v2` trong `range_forecast`, và truy vấn batch mới nhất của web là v2. Lưu ý: khi batch mới nhất là v2, web không còn lấy bản stale của v1, nên mã không có hàng v2 hiện trống.
- [ ] **Step 5: Cập nhật** `$LIVE/CLAUDE.md` (31 mã, v2, ngày, kết quả R13).
- [ ] **Rollback** (cả đường ghi lẫn đường đọc): giữ khóa như Step 3; `git -C $LIVE apply -R $R13/r13.patch`; khôi phục `rangecast-v1.joblib`; chạy predict + `ai_core.fusion.stocksense`. Web chọn theo `data_date DESC, id DESC`: với phiên D đã có batch v2, v1 chỉ thắng ngay nếu batch (D, v1) **chưa** từng có (id mới lớn hơn); nếu đã có, web còn hiện v2 cho tới khi có batch v1 ngày mới hơn D. Chỉ tuyên bố rollback xong khi truy vấn `SELECT id, data_date, model_version FROM market_batches ORDER BY data_date DESC, id DESC LIMIT 1` trả `rangecast-v1`. Không xóa hay sửa hàng Postgres (dự báo bất biến) nếu chủ dự án và nhóm web chưa quyết.

---

## Self-Review

- **Ba đầu ra để qua review:** snapshot staging kiểm đủ 31 mã (Task 3–4); bộ chấm G1–G5 khóa trước (Task 6–7); predict ứng viên không ghi DB live (Task 9).
- **Spec 2026-11-13:** §4 mô hình giữ nguyên; §5 dùng `verdict()` và hai mốc; §6 giữ hành vi base_date; §9 "30 dòng" thành tối đa 62. Lệch: hai mục ở Global Constraints.
- **Tên dùng chung:** `build_panel_ragged`, `audit`, `UNIVERSE31`, `symbols_of`, `min_contributors`, `contributors`, `emission_mask`, `fold_block_indices`, `fold_block_diff`, `pair_sets`, `compare_subset`, `grade`, `run`.
- **Chờ chủ dự án (Task 7):** ký sau khi có `dataset_id` và hash; xác nhận G1 dùng bootstrap theo fold. Ý định cho các mục khác đã ghi ở Task 7.
- **Ngoài phạm vi:** tin tức, BCTC, `volcast`, sửa StockSenseVN, sửa `labels.py`.
