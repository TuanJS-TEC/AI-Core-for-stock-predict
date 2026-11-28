# Staging Foundation + Mở rộng giá/tin (Tuyến A) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dựng nền an toàn (path injection fail-closed, backup nhất quán, smoke/isolation tests) và chạy Tuyến A trên STAGING: giá `batch2_11` + eligibility, linker append-only có version cho `batch2_11`, gói audit tin; chuẩn bị (không triển khai) gói deploy Task 3.

**Architecture:** Mọi code mới nằm trong git worktree riêng (cron live dùng cây chính qua editable install, nên sửa code trong cây chính là sửa live ngay ở lần cron 2 phút kế tiếp). Staging là một thư mục sandbox chứa `data/`, `config/`, `logs/` riêng; `ai_core/paths.py` đọc một biến môi trường `AI_CORE_STAGING`, bình thường không đặt thì giữ nguyên hành vi. Linker mới ghi append-only vào bảng kết quả hiện có, với bảng phụ `result_linker` giữ `linker_version`.

**Tech Stack:** Python 3.14 (`.venv`: pandas, pyarrow, sqlite3, joblib, torch cho phobert), vnstock 4.x/kbs (`.venv`), pytest, bash, `flock`.

**Spec:** `docs/superpowers/specs/2026-11-16-volcast-expansion-contract.md` (contract "Implementation Plan v3" do chủ dự án dán 2026-11-16, khối YAML nguyên văn) + chỉ thị thực thi 2026-11-16 + Phụ lục A/B/C bên dưới. Không có file plan v3 nào khác trong repo (đã tìm `docs/`, `.superpowers/`, `~/`).

## Global Constraints

- Không `git commit`, `push`, `reset --hard`, `clean`, không xóa file. Mỗi task kết thúc ở "test đạt + lưu bằng chứng", không commit.
- Không sửa: `ai_core/fusion/*`, `ai_core/models/mmf/*`, `ai_core/fusion/app.py`, `stocksense*.py`, `baseline.joblib`, `phobert-v1`, `volcast.joblib`, `docs/reports/mmf_lock.json`; giữ `volcast-v2.2` (`volcast.py:28`), `production15` (`volcast.py:36`).
- Không ghi vào dữ liệu live: không promote giá, không reprocess `data/news/nlp.db` live, không thay DB live, không đổi crontab. Đọc live chỉ qua cơ chế backup nhất quán.
- Staging chạy với `STOCKSENSE_DATABASE_URL` bị xóa khỏi môi trường (nếu không, bước push có thể ghi vào Postgres của web).
- Không chạy Tuyến B đầy đủ; không train/thay model; không đổi recipe nghiên cứu.
- Registry khóa (`universe_id: research_expanded_v1`, `effective_as_of: 2026-11-16`): production15 (15 mã, = `volcast.SYMBOLS`); legacy_nonprod5 = BID CTG HDB NVL VHM; batch2_11 = BCM BVH GVR PLX POW SAB SHB SSB TPB VIB VJC; expansion16 = legacy_nonprod5 ∪ batch2_11; pooled31 = production15 ∪ expansion16. Ghi chú nguyên văn của contract: "KHÔNG tuyên bố là danh mục VN30 chính thức".
- Giá trị khóa lấy nguyên văn từ file spec: `fundamentals_time_policy` (`assumed_reporting_lag`, `Y+1-04-01`, 400 ngày, `gate1_max_status: LIMITED_VALIDITY`); `news_audit_contract` (`linker_version: linker-v2.1-31syms`, `reprocessing_mode: append_only_batch2_11`, pilot 60, quota 110/50/60/20, ngưỡng precision ≥ 0.90, missed ≤ 0.10, sentiment acc ≥ 0.80); `volcast_decision_policy` chỉ được lưu (Tuyến B không chạy). Bản lưu trong `data/universe_registry.json` lệch sha256 so với YAML gốc ⇒ dừng.
- Smoke/golden chỉ so đầu ra artifact với golden; **không** tính accuracy/Brier theo nhãn fold A, B, C bằng `volcast.joblib` đang chạy.
- Không bao giờ ghi đè `data/news/nlp.db` live bằng DB staging (`cp`/`mv`/`replace`); deploy chạy lại `process --symbols` trên DB live dưới khóa.
- Biến môi trường vnstock bắt buộc khi gọi nguồn giá: `VNSTOCK_TELEMETRY=0 VNSTOCK_DISABLE_AGENT_SETUP=1 VNSTOCK_AGENT_TARGETS=none` (crontab hiện hành).
- Baseline trước khi sửa: `.venv` 258 passed + 22 skipped (đã chạy 2026-11-16, 26.8s). Chạy từ gốc repo/worktree.
- Chạy mọi lệnh với `PYTHONPATH=<worktree>` và `.venv/bin/python` của cây chính. **Không dùng `python -I`/`-E`** (bỏ `PYTHONPATH`, sẽ import bản editable của cây chính = code live). Mọi lệnh staging mở đầu bằng guard `import sys; sys.path.insert(0, WT); import ai_core; assert ai_core.__file__.startswith(WT)`; helper `staging_env()` đặt sẵn guard này.
- **Hai gốc, không nhầm:** `paths.ROOT` = cây đang import (worktree khi chạy staging; `data/` của worktree gần như trống vì `data/` không nằm trong git). `LIVE_ROOT` = cây chính tuyệt đối `/home/administrator/TLS/tuanhm@linux/AI_Core` (biến `AI_CORE_LIVE_ROOT`, bắt buộc khi đặt `AI_CORE_STAGING`). Mọi thứ "đọc live" (backup, `staging_init`, vân tay) nhận `live_root` **tường minh, không mặc định từ `paths.DATA`**, và raise nếu `live_root/data/news/nlp.db` không có. Write-guard canh **cả hai** cây (`ROOT` và `LIVE_ROOT`: `data/`, `config/`, `logs/`).
- `EVIDENCE` = `<worktree>/evidence/<RUN_ID>/` (chưa theo dõi bởi git, không commit). Mọi `evidence/…` trong plan nằm dưới đó.
- Chuẩn hóa văn bản khi băm sha256 (Task 2): UTF-8, NFC, LF, bỏ khoảng trắng cuối dòng, **không** unescape HTML (test fail nếu khối có `<`/`>`/`&`).
- Báo cáo trung thực: không ghi "hoàn thành"/"PASS" cho bước chưa chạy hoặc audit chưa có nhãn người xác nhận.

## Review Focus

1. `AI_CORE_STAGING` đặt nhưng trỏ tương đối / symlink vào cây live / thiếu marker / chỉ đặt một phần → import phải raise, không âm thầm rơi về live. (Task 1)
2. 4 mã của `batch2_11` (GVR, PLX, POW, SAB) đã có alias và 179-268 dòng kết quả NLP live (linker cũ); 7 mã (BCM, BVH, SHB, SSB, TPB, VIB, VJC) hoàn toàn mới. "Legacy hash" tính trên toàn bộ 27 thực thể đã có kết quả; khi chấm precision phải ghi `linker_version` từng dòng. (Task 2, 8, 9, 11)
3. Bài ≥ 4 công ty bị gán `relation="market"` (`LIST_ARTICLE_MIN`); linker giới hạn theo `--symbols` mà chỉ nạp alias của nhóm đó sẽ đếm sai và đổi quan hệ → phải link bằng linker đầy đủ rồi mới lọc. (Task 9)
4. Mã bị đình chỉ / niêm yết giữa chừng / nhảy giá không giải trình → mask theo từng dòng, không dùng first/last date. (Task 7)
5. Chạy lại bước thất bại giữa chừng (fetch giá, `process` scoped, deploy) → không trùng dòng, không ghi đè bản trước, resume được. (Task 6, 9, 12)
6. Mã không có tin hoặc mọi kết quả `uncertain` → snapshot giữ `None`, không thành "trung lập" (`contract.py` comment "no news != neutral"). (Task 13)
7. Volcast chủ động không phát tín hiệu (`call=NULL`) không được coi là thiếu dữ liệu và không kích hoạt retry. (Task 13)
8. Ngay khi `companies.csv` live đổi, `live_update.sh` (process không scope) và `cli quotes` (mặc định lấy mọi mã trong `companies.csv`, `cli.py:219`) áp dụng 34 thực thể; nếu cron chưa được sửa thì dòng cron ghi ra không có `linker_version`. (Task 12, 13)
9. `missed_entity_rate` trên 50 bài: ~7.6% bài đại diện nhắc ít nhất một mã mới (đo thô) ⇒ kỳ vọng chỉ ~3.8 bài có nhắc, vài gold mention trực tiếp; mẫu số rất nhỏ nên một lần sót đã vượt ngưỡng 0.10. Cần luật mẫu số tối thiểu (O-2); mẫu số 0 ⇒ `INSUFFICIENT_AUDIT_DATA`. (Task 11)
10. Linker 34 thực thể đổi kết quả của thực thể cũ: một bài nhắc 2 mã cũ + 2 mã mới thành `market` cho cả bốn (luật ≥ 4). Dòng cũ giữ quan hệ cũ (UNIQUE không có `linker_version`) nên cùng một bài có thể mang quan hệ không nhất quán giữa các mã; sau swap cron không giới hạn mã áp luật mới cho mọi mã. Phải đo số bài/dòng cũ bị đổi quan hệ và công bố. (Task 8, 9, 12)
11. `result_id = "{vid}:{entity_id}:{model.version}"` là hash cố định (`pipeline.py:74`): nhãn `result_linker` chỉ được chèn khi `INSERT OR IGNORE` thật sự thêm dòng (`rowcount > 0`), nếu không dòng cũ bị gắn nhầm `v2.1`. (Task 9, 12)
12. Thứ được kiểm định phải là thứ được triển khai: lịch sử `batch2_11` chỉ thu thập ở staging thì live thiếu bài so với bộ đã audit (cấm chép DB staging sang live). (Task 10, 12)
13. Worktree tạo từ `HEAD` không có thay đổi chưa commit của cây chính (`paths.py` DNSE, `dnse_stream.py`…) và không có plan/spec chưa theo dõi; `git status` của cây chính hiện **không rỗng** (7 mục không liên quan). (Task 0)

---

## Phụ lục A: Hiệu chỉnh V3 (bắt buộc, ngắn)

1. **Tuyến B phụ thuộc Task 0 (isolation, golden), snapshot giá và eligibility của Task 1**; không mô tả hai tuyến là độc lập (contract v3 viết "2 Tuyến Độc lập"; hiệu chỉnh này thắng: Tuyến B dùng registry, snapshot giá, eligibility mask và hạ tầng cô lập của Tuyến A). Các file dùng chung (`paths.py`, `storage.py`, `pipeline.py`, `universe_registry.json`) chỉ do một worker sửa tại một thời điểm.
2. **BCTC vẫn là `assumed_reporting_lag`**: `available_at` = 1/4 năm Y+1 (`fundamentals.py:101`), hết hạn 400 ngày (`fundamentals.py:136`). Không gọi là point-in-time đã xác minh; permutation/sensitivity không khắc phục thiếu ngày công bố thật hay báo cáo điều chỉnh lại. Ghi chú: `data/reference/bctc_quarter_vci_*.parquet` (có `publicDate` thật, `fund_quarter.py`) cho phép một kiểm tra mô tả độ lệch giữa ngày giả định và ngày công bố thật; chỉ báo cáo mô tả, không chạy biến thể R12.
3. **Kiểm tra code BCTC permutation (đã đọc, `volcast.py:257,267-271,280`):** `0.01` là chênh lệch tuyệt đối của accuracy giữa trung bình 6 ô thực và trung bình các permutation (`perm.mean() >= real - 0.01`), **không phải p-value**; mặc định `n_perm=20`, nên p thực nghiệm nhỏ nhất đạt được chỉ ~1/21 ≈ 0.048, không thể kết luận p ≤ 0.01. Phép hoán vị dời cả chuỗi BCTC (kèm `available_at`) sang mã khác (`_perm_feats`, `volcast.py:177-179`) nên chỉ kiểm tra "BCTC có chỉ là mã định danh ticker không", không xác định dứt khoát memorization. Chưa chạy thí nghiệm.
4. **Lựa chọn nghiên cứu chưa khóa** (không tự chọn sau khi xem test; không chặn Task 0–2). Contract v3 đã khóa một phần: `minimum_calls_per_horizon_foldC` (50 ở Gate 3, 100 ở Gate 4) và `no_call_policy` (chỉ cho Fold C). **Vẫn mở:** weighted mean vs equal-cell mean (contract viết "có trọng số theo số gọi *hoặc* trung bình đều"); `mean_delta_selected_6cells_min: ge_M15_baseline` không nói M15 trên nhóm nào; Gate 2 không nêu fold nào; NO_CALL ngoài Fold C; mẫu số coverage bằng 0; `min_n` trong `pick_threshold` của volcast (`volcast.py:112`) là tham số khác với `minimum_calls_per_horizon`. Ghi vào sổ `docs/reports/staging_open_choices.md` (Task 14) kèm "ai quyết, khi nào". Điểm mở riêng của Tuyến A: Phụ lục C (O-1…O-5).
5. **Trạng thái nghiên cứu bổ sung:** `DOES_NOT_MEET_ACCEPTANCE_CRITERIA`, `EVIDENCE_OF_DEGRADATION` (chỉ khi có căn cứ), cạnh `INSUFFICIENT_EVIDENCE`, và `LIMITED_VALIDITY` (trần của Gate 1 theo `fundamentals_time_policy.gate1_max_status`); CI cắt qua 0 không tự động là `INSUFFICIENT_EVIDENCE`. Hiện các trạng thái này **không có trong code** (đã grep), chỉ áp dụng cho tài liệu/báo cáo.
6. **`flock` là điều phối khuyến nghị (advisory), không phải transaction của cả pipeline.** Deploy phải có postcondition từng bước, trạng thái thất bại một phần và resume được (Task 12). Hiện chỉ `jobs/live_update.sh:10-11` dùng `flock -n` (bỏ lượt nếu bận); `sync_prices` 15:20, `finhay` 15:40, `crosscheck` 15:35 không dùng khóa.

## Phụ lục B: Đối chiếu hướng dẫn với code thực tế

| Hướng dẫn giả định | Thực tế (bằng chứng) | Tác động |
|---|---|---|
| Có file "plan v3", universe_registry.json, news_audit_contract | Không có file; contract được dán trong hội thoại 2026-11-16 | Lưu thành docs/superpowers/specs/2026-11-16-volcast-expansion-contract.md; Task 2 sao vào data/universe_registry.json + prereg kèm sha256 |
| production15 | = volcast.SYMBOLS (volcast.py:36) = prices/config.py TICKERS (15 mã) | Dùng làm nguồn kiểm chéo registry |
| legacy_nonprod5 | Suy ra = fusion/config.py:8 UNIVERSE (20) − 15 = {BID, CTG, HDB, NVL, VHM} | Registry phải khớp, test kiểm chéo |
| Thực thể "legacy20" | companies.csv có 27 mã: 20 trong UNIVERSE + GVR, HCM, HSG, PLX, POW, SAB, VND (69-268 dòng kết quả mỗi mã). Trong batch2_11: GVR/PLX/POW/SAB đã có; BCM, BVH, SHB, SSB, TPB, VIB, VJC chưa có alias, chưa có kết quả | "Giữ nguyên legacy" tính cho cả 27 thực thể; chỉ 7 thực thể thật sự mới |
| Cần tải giá 11 mã từ đầu | Cả 11 mã đã có data/prices_ext/{SYM}_stock.parquet: 1457 phiên 2021-01-04..2026-11-09 (SHB 1454; SSB 1405 từ 2021-03-24) | Dùng làm vintage tham chiếu độc lập trong audit; vẫn tải mới vào prices_x16 |
| Path injection | paths.py không có override; ~25 hằng số path gắn lúc import (storage.py:12-13, volcast.py:31-35, prices/config.py:13,65,85, rangecast.py:194, finhay.py:26, tcbs_flow.py:20, mmf/config.py:27-33, ...) | Một biến môi trường trong paths.py chuyển hướng cả cây; không cần sửa từng module. Nhưng ROOT = Path(__file__).resolve().parents[1] (paths.py:12) nên với PYTHONPATH=<worktree> thì ROOT/DATA là worktree, không phải live ⇒ cần LIVE_ROOT tường minh (Global Constraints). Phép quét hằng số cấp module không bắt được đường dẫn dựng trong hàm, __file__, .sh hay default của argparse ⇒ thêm grep tĩnh (Task 5) |
| displayed_sentiment | Giá trị hiển thị/đẩy đi là snapshot của NLP_MODEL = "baseline-tfidf-lr-v1" (fusion/live.py:36,110); ngưỡng abstain 0.888 (baseline) / 0.571 (phobert) tách nhau (live_update.sh:29-30) | Audit sentiment chấm baseline (abstain 0.888); phobert chỉ báo cáo mô tả |
| result_id | Hash cố định vid:entity:model.version (pipeline.py:74) | Nhãn result_linker chỉ chèn khi rowcount > 0 |
| Ngưỡng nhảy giá 7.2% | SYNC_RET_BAND = 0.072 (prices/config.py:75) = biên HOSE ±7% + dung sai; SHB chuyển HNX → HOSE (HNX phiên cuối 2021-10-05, HOSE phiên đầu 2021-10-11; 3 phiên nghỉ 06-08/10 khớp 1454 vs 1457) nên biên HNX ±10% áp cho giai đoạn trước. VIB (2020-11-10) và BCM (2020-08-31) lên HOSE trước cửa sổ dữ liệu. Ngày niêm yết đầu tiên và ngày đặc biệt có biên rộng hơn | Biên theo từng sàn và từng ngày (bảng exchange_history trong attrs), ngày/biên cần xác nhận từ nguồn chính thức trước khi khóa; 3 phiên SHB ghi là EXPLAINED_EXCHANGE_TRANSFER |
| Snapshot repo | ai_core.prices.snapshot freeze chỉ chụp giá (ghi vào data/prices/snapshots, tức ghi live); không có cơ chế cho nlp.db/model (backup cũ ở ~/backups-ai-core-20261030 làm tay) | Viết ai_core/backup.py mới; sao giá vào thư mục backup, không gọi freeze trên live |
| Backup SQLite | DB ở journal_mode=delete (không WAL), 0.65 GB, cron ghi mỗi 2 phút. Connection.backup() mặc định (pages=-1) chép một bước và giữ khóa đọc suốt lúc chép; cơ chế "tự khởi động lại khi bị ghi" chỉ có khi chép từng phần (pages>0). Cron ghi giữa chừng ⇒ database is locked | Giữ chính data/news/live.lock (flock, cùng khóa live_update.sh dùng, cron bỏ lượt khi bận) trong lúc backup; chép vào tên tạm rồi đổi tên nguyên tử; đo thời gian giữ khóa và số lượt cron mất |
| Linker có linker_version; --symbols giới hạn ghi | Không có linker_version ở đâu cả; process không có --symbols (cli.py:47); chỉ collect/snapshot có | Thêm tối thiểu (Task 9) |
| Query process quét bài cũ | Không: NOT EXISTS kết quả của model, bất kể thực thể (pipeline.py:26-29); bài đã có ≥1 kết quả sẽ không bao giờ được link lại cho thực thể mới; bài không link được thì bị link lại mỗi lượt (pipeline.py:62 comment) | Cần đường scoped riêng |
| Lịch sử batch2_11 có sẵn trong DB | Collector lọc theo tiêu đề bằng alias của 27 mã (cli.py:95-98, collect.py:12-30) → DB thiếu có hệ thống các bài chỉ nhắc batch2_11 | Phải collect --symbols lại; khung lấy mẫu audit phải nói rõ thiên lệch này |
| Khóa unique | UNIQUE (document_version_id, target_entity_id, nlp_model_version) + INSERT OR IGNORE (schema.sql, pipeline.py:74) | Thêm thực thể mới không đụng dòng cũ; idempotent sẵn |
| sector/is_bank tường minh | companies.csv không có cột này; is_bank chỉ nằm ở mmf (C.BANKS, cấm sửa); relation="sector" "not implemented" (entities.py) | Đặt thuộc tính vào universe_registry.json; không chạm mmf |
| latest_closed_session | Hàm thật là sessions.latest_ready_session(now, holidays) (prices/sessions.py:27) | Dùng tên thật |
| Volcast NO_CALL | call=None vẫn ghi dòng (volcast.py:223,307); symbol thiếu feature thì vắng mặt khỏi kết quả (dropna(FEATS)) | Phân biệt: dòng có call NULL = NO_CALL (đủ); vắng = invalid/partial |
| Giá quote | Live quote là VND, chia 1000 (volcast.py:61-62); dữ liệu giá là nghìn đồng | Kiểm tra tỷ lệ so với close lịch sử, không chia máy móc |
| Rate limit giá | SYNC_API_DELAY=3.0 nghỉ mỗi mã, không mỗi request (sync.py:195,277); retry 3 lần backoff 2.0*lần (config.py:71-73; sync.py:129); --init + overlap + tải lại toàn bộ khi đổi chuẩn điều chỉnh (sync.py:299) là nhiều request mỗi mã | Bọc limiter theo request ở script staging, không sửa sync.py production |
| Adjustment basis | Manifest ghi "adjustment_policy": "unknown" (snapshot.py build_manifest) | Audit không thể chứng nhận "cùng cơ sở điều chỉnh", chỉ báo cáo bằng chứng gián tiếp |
| Thay đổi code ở cây chính an toàn | .venv cài editable từ cây chính; cron */2 chạy code ở đó | Làm trong worktree + PYTHONPATH |

## Phụ lục C: Đối chiếu contract v3 với code và điểm cần chủ dự án quyết

**Đã kiểm bằng code/dữ liệu (2026-11-16):**

- Nhóm mã: kích thước 15/5/11/16/31; ba nhóm cơ sở đôi một rời nhau; `expansion16 = legacy_nonprod5 ∪ batch2_11`; `pooled31 = production15 ∪ expansion16`; các danh sách đã sắp. `production15` = `volcast.SYMBOLS` = `prices/config.py` `TICKERS`; `legacy_nonprod5` = `fusion/config.py` `UNIVERSE` − `production15`. Khớp.
- `fundamentals_time_policy` khớp code: `fundamentals.py:101` (1/4 năm Y+1) và `:136` (400 ngày). `data/news/bctc.parquet` có đủ 16 mã `expansion16` với FY2019-2025 (7 năm), nên `has_bctc` khả thi; vẫn chỉ là ngày giả định.
- `frozen_test_end: 2026-10-30` khớp `prices/config.py` `DATE_FOLDS` (fold C kết thúc 2026-10-30) nhưng **không khớp `volcast.walk_forward.FOLDS`** (fold C kết thúc 2026-12-31; mốc A/B cũng khác). Tuyến B phải truyền `--test-end 2026-10-30` (`volcast.py:283`) và kiểm không đọc phiên sau mốc.
- Bootstrap: contract `n_resamples: 2000`, block 20; `prices/config.py` `BOOTSTRAP_N = 500`; volcast hiện dùng Wilson, chưa có block-bootstrap theo ngày. Tuyến B phải truyền tham số tường minh.
- `is_bank`: `mmf` `C.BANKS` chỉ có 6 mã (ACB MBB STB TCB VCB VPB), thiếu BID, CTG, HDB, SHB, SSB, TPB, VIB. Registry đặt `is_bank` tường minh cho Tuyến A; không đồng bộ vào `mmf` (cấm sửa).
- Registry ở `data/universe_registry.json` (theo contract) khác vị trí `config/` mà bản plan trước dùng: `.gitignore` không bắt file này (`git check-ignore` rc=1) nên nó là file mới chưa theo dõi; nó nằm dưới `paths.DATA` nên chuyển hướng theo staging và `staging_init` phải sao vào sandbox.
- Tên `nlp_staging.db`: plan giữ tên `nlp.db` trong sandbox (đã cô lập bằng đường dẫn) vì mọi consumer mặc định gắn cứng `paths.NEWS / "nlp.db"` (kể cả `mmf/config.py:28`, cấm sửa); dùng tên khác sẽ khiến consumer mặc định tạo DB rỗng. Quy tắc "không ghi đè live" được thực thi bằng test (`test_never_copies_staging_db_over_live`) và marker sandbox `db_role: staging`. Chủ dự án có thể bác bỏ lựa chọn này.
- Mật độ nhắc mã mới (regex ticker thô, chỉ đọc DB live): 1313/17327 bài đại diện (7.6%) nhắc ≥ 1 trong 7 mã mới (SHB 668, VIB 594, TPB 273, VJC 172, SSB 139, BCM 126, BVH 80); 489 bài (2.8%) nhắc ≥ 1 trong 4 mã trùng.

**Điểm mơ hồ cần chủ dự án trả lời (không tự chọn; chặn Task 11):**

- **O-1** Quota 110/60/20: `non_abstain_sentiment_check` (60) và `abstain_spot_check` (20) là tập con của 110 đoạn hay mẫu rời nhau? Mặc định tạm: rời nhau (tối đa 240 nhãn + pilot 60).
- **O-2** `unlinked_negative_check_articles: 50` là "bài chưa được link" hay "bài rút ngẫu nhiên từ kho"? Nếu chỉ bài chưa link thì mọi gold mention đều là sót, `missed_entity_rate` không còn là sót/tổng gold mentions. Nếu rút ngẫu nhiên thì mẫu số ~vài mention (xem Review Focus 9). Cần định nghĩa mẫu, mẫu số tối thiểu hoặc lấy mẫu làm giàu. Mặc định tạm đề xuất (chủ dự án quyết): rút làm giàu, 25 bài có regex khớp ticker mới + 25 bài không khớp, báo cáo kèm trọng số (nghịch đảo xác suất chọn), yêu cầu tối thiểu ~30 gold direct mentions; không đủ ⇒ `INSUFFICIENT_AUDIT_DATA`. Chưa có quyết định: kết quả hợp lệ là `INSUFFICIENT_AUDIT_DATA`.
- **O-3** Ngưỡng 0.90/0.10/0.80 áp trên ước lượng điểm hay trên cận của khoảng 95%? Với ~110 dòng, ước lượng điểm 0.90 có Wilson 95% khoảng [0.83, 0.94]. Mặc định tạm: quyết định đậu/trượt theo ước lượng điểm; luôn báo thêm cận dưới Wilson.
- **O-4** Với GVR/PLX/POW/SAB: chấm precision trên mọi dòng hay chỉ dòng `linker-v2.1-31syms`? Mặc định tạm: lấy mẫu phân tầng theo `linker_version`, báo từng tầng và gộp.
- **O-5** Contract cho phép "10 đoạn/mã hoặc toàn bộ nếu <10" (tổng có thể < 110), còn chỉ thị thực thi nói thiếu quota ⇒ `INSUFFICIENT_AUDIT_DATA`, không giảm quota. Mặc định tạm: nghiêm (thiếu ⇒ `INSUFFICIENT_AUDIT_DATA`, liệt kê mã thiếu).
- **Seed:** `news_audit_contract` không có trường seed (seed 0 chỉ có trong `bootstrap`); chỉ thị yêu cầu khóa seed. Chủ dự án cho một số nguyên **khác 0** (để mẫu audit không dùng chung seed với bootstrap).
- **O-6** Precision chỉ tính trên dòng `direct`, nhưng contract nói "110 linked passages" phân tầng theo `relation`: mẫu số thực tế sẽ < 110. Mặc định tạm: rút **110 dòng `direct`** (mẫu số precision = 110); dòng `alias`/`market`/`ambiguous` chỉ lấy thêm làm mô tả, không tính vào quota.
- **O-7** Nhãn `linker-v2.1-31syms` đặt theo contract nhưng linker thật có 34 thực thể (31 mã + HCM, HSG, VND). Giữ nguyên chuỗi contract (không đổi), ghi `entity_set` thực tế trong evidence; chủ dự án quyết có muốn nhãn khác trong bản contract mới.
- **Kiểm tra độ đồng thuận nhãn:** gán nhãn đôi (2 người độc lập) cho một tập con (≥ 20% mẫu, tối thiểu 30 dòng) và báo Cohen's κ; chưa có người thứ hai thì ghi rõ "một người gán, chưa đo đồng thuận".

**Ánh xạ Task:** contract Task 0 = plan T0-T5; Task 1 = T6-T7; Task 2 = T8-T11; Task 3 = T12-T13; Task 4-5 (Tuyến B) = ngoài phạm vi, xem mục "Tuyến B" cuối plan.

---

## File Structure

| File | Trách nhiệm | Thao tác |
|---|---|---|
| ai_core/paths.py | Thêm override AI_CORE_STAGING, fail-closed | Sửa |
| ai_core/backup.py | Backup SQLite nhất quán + băm artifact + sao giá vào thư mục run | Tạo |
| ai_core/universe.py | load_registry() + kiểm invariants | Tạo |
| data/universe_registry.json | Bốn khối contract (dạng JSON) + sector/is_bank từng mã + sha256 của YAML gốc | Tạo |
| docs/reports/volcast_expansion_preregistration.md | YAML khóa trước nguyên văn + sha256 | Tạo |
| jobs/staging_init.py | Tạo sandbox + marker + sao dữ liệu tham chiếu | Tạo |
| jobs/staging_fetch_prices.py | Tải expansion16 (11 mã mới + 5 mã legacy_nonprod5) qua ai_core.prices.sync với limiter theo request | Tạo |
| ai_core/prices/audit.py | Audit giá, mask eligibility theo dòng, manifest riêng | Tạo |
| ai_core/news/entities.py, pipeline.py, cli.py, storage.py, schema.sql | Alias/ambiguous mới; process --symbols; bảng result_linker | Sửa tối thiểu |
| ai_core/news/audit.py | Xuất pilot, gói final audit, chấm điểm | Tạo |
| ai_core/models/volcast/completeness.py | Kiểm tra đủ (symbol, h) | Tạo |
| jobs/deploy_b2.py | preflight / apply / resume, khóa, postcondition (chỉ staging) | Tạo |
| tests/… | xem từng task | Tạo |

---

# Giai đoạn 0: Nền an toàn

### Task 0: Worktree, baseline, vân tay live, Cổng G0

**Files:** không sửa file nguồn.

**Interfaces:** Produces: thư mục worktree `../AI_Core-staging` (nhánh `staging-expansion`), `RUN_ID` (`YYYYMMDDTHHMMSSZ`), `<evidence>/live_fingerprint_start.json`.

- **Step 1:** `git status --short` của cây chính **hiện không rỗng** (ngày 2026-11-17: `M .gitignore`, `M ai_core/paths.py`, `M requirements/vnstock6.txt`, `?? ai_core/fusion/dnse_stream.py`, `?? tests/fusion/test_dnse_stream.py`, `?? docs/superpowers/plans/…`, `?? docs/superpowers/specs/…`: công việc DNSE không liên quan + plan/spec). Điều kiện đúng: ghi danh sách này vào `evidence/main_tree_status_start.txt` và đòi **không có mục nào ngoài danh sách**; Task 14 so lại. Tạo worktree bằng skill `superpowers:using-git-worktrees` từ `multimodal-decision` (`HEAD` không chứa các thay đổi chưa commit trên; không dùng chúng trong staging). Copy hai file plan/spec chưa theo dõi vào worktree cùng đường dẫn bằng `cp` (không `git add`/commit), rồi chạy mọi lệnh với `cd ../AI_Core-staging`, `PYTHONPATH=$PWD`, interpreter `/home/administrator/TLS/tuanhm@linux/AI_Core/.venv/bin/python`, và guard import ở Global Constraints. PyYAML 6.0.3 đã có trong `.venv` (đã kiểm).
- **Step 2:** Chạy lệnh test `.venv` của CLAUDE.md trong worktree. Kỳ vọng 258 passed + 22 skipped; test nào khác biệt vì thiếu `data/` ở worktree thì ghi lại tên và nguyên nhân (không sửa test).
- **Step 3:** Ghi vân tay live (chỉ đọc, đường dẫn dựng từ `LIVE_ROOT`, không từ `paths.DATA` của worktree) vào `evidence/live_fingerprint_start.json`: sha256 của `volcast.joblib`, `baseline.joblib`, cây `phobert-v1`, `rangecast.joblib`, `config/companies.csv`, `config/ext_universe.csv`, `crontab -l | sha256sum` (hiện `d7ce53bc…47af`), `git rev-parse HEAD`. **Không** băm `nlp.db`/`data/prices` làm tiêu chí "live không đổi" vì cron hợp lệ ghi vào đó.
- **Step 4 (Cổng G0, đã đáp ứng phần lớn):** danh sách `batch2_11` và `news_audit_contract` đã có trong spec `2026-11-16-volcast-expansion-contract.md`. Còn thiếu: (c) spec chi tiết Task 3 (dùng "quotes + cron idempotent" + Task 12-13 của plan này); seed cho final audit; câu trả lời O-1…O-7 (Phụ lục C). Task 0-10 và 12-13 không bị chặn; **Task 11 bị chặn** tới khi O-1, O-2, O-3, O-5, O-6 và seed có.

### Task 1: Path injection fail-closed

**Files:**

- Modify: `ai_core/paths.py`, `ai_core/news/storage.py` (`connect`)
- Test: `tests/test_paths.py` (thêm), `tests/test_staging_paths.py` (tạo)

**Interfaces:**

- Produces: `paths.STAGING: Path | None`; `paths.LIVE_ROOT: Path`; `class StagingConfigError(RuntimeError)`. Khi `AI_CORE_STAGING` không đặt: mọi hằng số giữ nguyên giá trị hiện tại, `LIVE_ROOT = ROOT`. Khi đặt: bắt buộc có `AI_CORE_LIVE_ROOT` (tuyệt đối, resolve strict, chứa `pyproject.toml`, `data/`, `config/`, khác với sandbox); `DATA = <s>/data`, `CONFIG = <s>/config`, `LOGS = <s>/logs`; `ROOT` giữ nguyên (code của worktree).

- **Step 1: Test thất bại** (`tests/test_staging_paths.py`, mỗi ca chạy bằng `subprocess` với `env` riêng, lệnh `python -c "import sys; sys.path.insert(0, WT); import ai_core.paths"` (không `-I`, vì `-I` bỏ `PYTHONPATH` và import bản editable của cây chính); `test_imports_worktree_code_not_main_tree` (`ai_core.__file__` nằm dưới `WT`, fail nếu dưới `LIVE_ROOT`); `test_staging_requires_live_root` (đặt `AI_CORE_STAGING` thiếu `AI_CORE_LIVE_ROOT` ⇒ raise); `test_live_root_must_be_absolute_and_contain_data`; `test_unset_keeps_live_layout`; `test_staging_resolves_under_sandbox`; `test_relative_path_raises`; `test_missing_marker_raises` (cần file `STAGING_MARKER.json` chứa `{"run_id":…,"created_by":"jobs/staging_init.py"}`); `test_symlink_into_live_raises` (sandbox là symlink tới `ROOT/data`, và sandbox/data là symlink tới live đều raise); `test_sandbox_equal_or_inside_live_raises`; `test_missing_subdir_raises` (thiếu `data/`, `config/` hoặc `logs/`). Assert thông báo lỗi nêu tên biến và đường dẫn đã resolve. Thêm `test_connect_refuses_missing_db_in_staging` (`AI_CORE_STAGING` đặt mà file DB chưa tồn tại ⇒ `storage.connect` raise `StagingConfigError`, không tạo DB rỗng; không đặt biến ⇒ hành vi cũ).

- **Step 2:** Chạy `pytest tests/test_staging_paths.py -q`: kỳ vọng FAIL.

- **Step 3:** Cài đặt trong `paths.py`: đọc `os.environ.get("AI_CORE_STAGING")`; nếu có thì `Path(v)` phải tuyệt đối, `resolve(strict=True)`, không nằm trong/bằng `ROOT/data|config|logs` **và `LIVE_ROOT/data|config|logs`** đã resolve, không là cha của chúng, có marker, có đủ 3 thư mục con mà resolve của từng thư mục con cũng phải nằm trong sandbox (chặn symlink con). Mọi vi phạm → `StagingConfigError`. Không có nhánh `except` nào rơi về live. `storage.connect` (`storage.py:21`): nếu `paths.STAGING` đặt và file DB chưa có ⇒ raise (hiện hàm tạo thư mục và DB rỗng âm thầm).

- **Step 4:** Chạy test mới + `tests/test_paths.py` + `tests/test_architecture.py`: PASS. Chạy lại toàn bộ lệnh test `.venv` (kỳ vọng vẫn 258 + 22).


### Task 2: Registry + đặc tả khóa trước

**Files:**

- Create: `data/universe_registry.json`, `docs/reports/volcast_expansion_preregistration.md`, `ai_core/universe.py`
- Test: `tests/test_universe_registry.py`

**Interfaces:**

- Consumes: khối YAML của `docs/superpowers/specs/2026-11-16-volcast-expansion-contract.md` (đã kiểm: file lưu không chứa HTML entity) và khối `annotations` (YAML thứ hai trong spec: định nghĩa máy đọc được của các điều nằm trong comment; không thay thế contract, sha riêng).

- Quy tắc băm (khóa): trích khối ```yaml đầu tiên, giải mã UTF-8, chuẩn hóa NFC, đổi CRLF→LF, bỏ khoảng trắng cuối dòng, **không** unescape HTML; sha256 của chuỗi đó. Comment được băm (`yaml.safe_load` mất comment nên đây là lý do băm chuỗi thô, không băm kết quả parse). `verify_preregistration` tính lại cùng quy tắc ở cả hai file.

- Produces: `load_registry(path=paths.DATA / "universe_registry.json") -> dict` với `groups` (`production15, legacy_nonprod5, batch2_11, expansion16, pooled31`: `frozenset[str]`), `attrs` (`{symbol: {"sector": str, "is_bank": bool}}`), `contracts` (bốn khối: `universe_contract`, `fundamentals_time_policy`, `news_audit_contract`, `volcast_decision_policy`), `yaml_sha256: str`; `verify_preregistration(registry_path, prereg_md_path) -> None` raise `ValueError` nếu sha256 của khối YAML trong `.md` khác `yaml_sha256` trong JSON. `load_registry` raise `ValueError` khi vi phạm invariant.

- **Step 1: Test thất bại:** `test_group_sizes_and_disjointness` (15/5/11/16/31; ba nhóm cơ sở đôi một rời nhau); `test_expansion16_and_pooled31_derivations`; `test_production15_matches_code` (== `set(volcast.SYMBOLS)` == `set(prices.config.TICKERS)`); `test_legacy5_matches_fusion_universe` (== `set(fusion.config.UNIVERSE) - production15`); `test_all_symbols_have_sector_and_is_bank`; `test_is_bank_flags` (true đúng cho ACB BID CTG HDB MBB SHB SSB STB TCB TPB VCB VIB VPB, còn lại false); `test_contract_values_verbatim` (so với YAML nguồn: `linker_version == "linker-v2.1-31syms"`, `final_audit_quota == {110, 50, 60, 20}`, `frozen_test_end == "2026-10-30"`, `staleness_expiry_days == 400`, `gate1_max_status == "LIMITED_VALIDITY"`, `pilot_sample_size == 60`); `test_prereg_sha256_matches`; `test_sha256_stable_under_nfc_nfd_crlf_trailing_space` (cùng nội dung khác NFD/CRLF/khoảng trắng cuối dòng ⇒ cùng sha; đổi một ký tự thật ⇒ khác sha); `test_block_has_no_html_entities`; `test_annotations_present_and_machine_readable` (`delta_selected`, `frozen_test_end`, `final_audit_quota` có field trong `annotations`); `test_schema_rejects_unknown_key`; `test_overlap_with_companies_csv` (chính xác `{GVR, PLX, POW, SAB}` đã có trong `companies.csv`, 7 mã còn lại chưa có).

- **Step 2:** Chạy: FAIL.

- **Step 3:** Làm **trước mọi lệnh tải dữ liệu hay đánh giá**: chép khối YAML nguyên văn vào prereg `.md` (code fence `yaml`, kèm dòng nguồn "chủ dự án, hội thoại 2026-11-16"), tính sha256 đúng chuỗi YAML, sinh `data/universe_registry.json` (YAML → JSON bằng `yaml.safe_load`, thêm `attrs` và `yaml_sha256`). `sector`/`is_bank` đặt tường minh, nguồn ghi trong `attrs`; thêm `exchange_history` từng mã (`[{exchange, from, to}]`; SHB: HNX đến 2021-10-05, HOSE từ 2021-10-11; VIB, BCM: HOSE từ trước cửa sổ dữ liệu; mã còn lại HOSE) kèm nguồn, và ghi "cần xác nhận từ nguồn chính thức" cho mọi ngày chưa xác minh. `ai_core/universe.py` chỉ import `json`, `pathlib`, `hashlib`, `paths` (kiểm bằng `tests/test_architecture.py`).

- **Step 4:** Chạy test: PASS. Ghi `evidence/registry_overlap.json`: giao với `companies.csv` ({GVR, PLX, POW, SAB}), với `ext_universe.csv` và `data/prices_ext` (cả 11 mã), kèm sha256 của YAML.


### Task 3: Backup nhất quán + băm artifact

**Files:**

- Create: `ai_core/backup.py`
- Test: `tests/test_backup.py`

**Interfaces:**

- Produces: `backup_sqlite(src: Path, dst: Path, lock_path: Path, lock_timeout: float = 600) -> dict` (giữ `flock(LOCK_EX)` trên `lock_path` = `<live_root>/data/news/live.lock` tới `lock_timeout` giây, hết hạn ⇒ raise không tác dụng phụ; mở nguồn `mode=ro` URI, `Connection.backup` một bước vào `dst.tmp`, `PRAGMA integrity_check == "ok"`, `os.replace` sang `dst`; trả `{"rows": {bảng: n}, "sha256": …, "lock_held_s": x}`; ghi nguồn không nằm dưới khóa ⇒ có thể gặp `database is locked`, khi đó raise, không trả file hỏng); `run_backup(run_id: str, out_root: Path, live_root: Path) -> Path` (`live_root` bắt buộc, tường minh; raise nếu `live_root/data/news/nlp.db` không tồn tại) ghi `out_root/<run_id>/{nlp.db, artifacts.json, prices/}` và **raise nếu thư mục run đã tồn tại**; `artifacts.json` gồm `created_at` (UTC), `dataset_id` (từ `data/prices/manifest.json`), sha256 của volcast/baseline/rangecast bundle và cây `phobert-v1`, phiên bản thư viện.

- **Step 1: Test thất bại:** `test_backup_matches_source_rows_and_passes_integrity` (DB nhỏ tạo bằng `schema.sql`); `test_backup_during_concurrent_write` (hai ca: writer giữ cùng `lock_path` như cron ⇒ backup chờ rồi đạt integrity, hoặc raise khi hết `lock_timeout`; writer không giữ khóa ⇒ backup đạt integrity **hoặc** raise `OperationalError`, kỳ vọng ghi rõ trong test, không bao giờ trả file hỏng và không để lại `dst` dở); `test_backup_raises_when_source_missing_and_creates_no_db` (`live_root` trỏ nhầm worktree ⇒ raise, không tạo DB rỗng); `test_lock_timeout_has_no_side_effects`; `test_run_dir_never_overwritten`; `test_artifacts_json_has_required_fields`; `test_does_not_call_snapshot_freeze_on_live` (monkeypatch `snapshot.freeze` raise).

- **Step 2:** FAIL. **Step 3:** Cài đặt; sao `data/prices/*_stock.parquet` + `manifest.json` bằng `shutil.copy2`, không chạm `data/prices/snapshots`. **Step 4:** PASS.

- **Step 5 (chạy thật, đọc live):** `python -m ai_core.backup --run-id $RUN_ID --live-root /home/administrator/TLS/tuanhm@linux/AI_Core --out ~/backups-ai-core-staging` → chép `artifacts.json`, `integrity_check`, số dòng, `lock_held_s` vào `evidence/`; ước số lượt cron `*/2` bị bỏ (`lock_held_s / 120`, làm tròn lên). Chạy ngoài giờ phiên nếu `lock_held_s` lớn. Dung lượng ước 0.65 GB DB + 4 MB giá, đĩa còn 3.3 TB.


### Task 4: Golden + smoke tests

**Files:**

- Create: `tests/golden/make_golden.py` (script, không phải test), `tests/golden/golden_v1.json`, `tests/models/volcast/test_smoke_artifact.py`, `tests/models/volcast/test_smoke_features.py`, `tests/news/test_smoke_news_artifacts.py`

**Interfaces:**

- Produces: `golden_v1.json` = `{meta: {created_at, python, numpy, pandas, sklearn, torch, device, sha256: {volcast.joblib, baseline.joblib, phobert-v1}}, volcast: {...}, baseline: {...}}`.

- **Step 1:** Viết `make_golden.py`: từ môi trường tham chiếu hiện tại, chạy **một lần**; từ chối ghi nếu file đã có; dữ liệu đầu vào là snapshot giá đóng băng trong `data/prices/snapshots/<id>` (không phải dữ liệu đang đổi). Ghi hash artifact, phiên bản thư viện, device.

- **Step 2:** Test mức artifact (không phụ thuộc pipeline): `test_volcast_bundle_loads_with_version_v2_2`; `test_volcast_predict_proba_matches_golden` (ma trận đặc trưng cố định → `predict_proba` trong dung sai ghi ở meta); `test_baseline_predict_matches_golden` (vài câu cố định); `test_phobert_predict_matches_golden` (skip có điều kiện nếu device/torch khác `meta`, ghi lý do skip); `test_artifact_hashes_unchanged`. Không test nào sửa golden.

- **Step 3:** Test end-to-end tính đặc trưng: fixture giá tổng hợp ≥ 120 phiên (đủ lookback `ret20`, `vol20`, `ma20`, SIGMA_WINDOW=60); `test_add_features_no_nan_after_warmup` chỉ khẳng định không NaN cho cột giá/khối lượng; cột BCTC được kiểm có điều kiện (`has_bctc == 0` ⇒ `bc_* == 0`; `has_bctc == 1` ⇒ không NaN), không đòi không-NaN vô điều kiện cho trường chủ ý thiếu.

- **Step 4:** `test_production_artifact_never_written`: monkeypatch `joblib.dump`, `volcast.BUNDLE` sang `tmp_path`, chạy `train` trên fixture; assert hash `volcast.joblib` thật không đổi.

- **Step 5:** Chạy `.venv` toàn bộ. PASS hết mới sang Task 5.


### Task 5: Sandbox staging + kiểm thử cô lập (CỔNG DỪNG)

**Files:**

- Create: `jobs/staging_init.py`, `tests/staging/conftest.py`, `tests/staging/test_isolation.py`

**Interfaces:**

- Produces: `python jobs/staging_init.py --dest <abs> --run-id <id> --live-root <abs> --backup <run dir>` (thoát mã 3 nếu `--live-root` thiếu/không có `data/news/nlp.db`) tạo `<dest>/{data,config,logs}` + marker; sao **artifact model** vào đúng đường dẫn con dưới `<dest>/data` mà code dựng từ `paths.DATA` (`volcast.joblib`, `baseline.joblib`, `phobert-v1/`, `rangecast.joblib`; sao từ bản backup, kiểm sha256 bằng vân tay Task 0; không train/ghi artifact mới); sao `config/*.csv`, `data/universe_registry.json`, `data/prices/` (qua bản đã backup), `data/prices_ext/` (11 mã `batch2_11`, chỉ đọc làm vintage tham chiếu), `data/news/bctc.parquet`, `nlp.db` (**từ bản backup Task 3, không từ live**; giữ tên `nlp.db` trong sandbox, xem Phụ lục C; marker ghi `db_role: staging`); in lệnh bọc `staging_env()` đã xóa `STOCKSENSE_DATABASE_URL`. Fixture `write_guard` (`conftest.py`) chặn ghi (mở file mode ghi, `os.replace/rename`, `shutil.copy*`, `sqlite3.connect` không `mode=ro`, `DataFrame.to_parquet/to_csv`, `joblib.dump`) vào bất kỳ đường dẫn resolve nằm trong `data/`, `config/`, `logs/` của **cả `ROOT` lẫn `LIVE_ROOT`** (guard dựng từ `LIVE_ROOT` tường minh, không từ `paths.DATA` của staging).

- **Step 1: Test thất bại:** `test_all_module_path_constants_under_sandbox` (subprocess với `AI_CORE_STAGING`; chạy **hai lần**: `.venv` cho module không cần torch và `.venv_mmf` cho mmf/phobert/torch; import mọi module `ai_core.*`, duyệt thuộc tính module kiểu `str`/`Path` có tiền tố đường dẫn live ⇒ fail; liệt kê rõ danh sách đã quét và module không import được kèm lý do); `test_static_scan_no_hardcoded_live_paths` (grep tĩnh `ai_core/`, `jobs/`: chuỗi `"data/`, `"config/`, `"logs/`, `__file__`, `Path(".")`, default của `argparse` và đường dẫn tương đối trong `*.sh`; mọi chỗ nằm ngoài `paths.py` phải có trong allowlist kèm lý do, nếu không fail; bắt các đường dẫn dựng trong hàm mà phép quét hằng số bỏ sót); `test_phobert_and_models_resolve_inside_sandbox` (đường dẫn bundle volcast/baseline/phobert/rangecast resolve dưới sandbox và tồn tại, không tạo artifact mới); `test_no_default_param_points_to_live` (duyệt `inspect.signature` các hàm trong `storage`, `volcast`, `text_return`, `fundamentals`: giá trị default là đường dẫn không được nằm ở live); `test_explicit_live_path_rejected_by_write_guard`; `test_sync_prices_no_fetch_writes_only_in_sandbox` (chạy `jobs/sync_prices.py --no-fetch --stock-dir <sandbox>/data/prices`, so sánh danh sách file+size+mtime_ns+sha256 của vùng live nhỏ/tĩnh trước–sau); `test_network_blocked_in_regression` (patch `socket.socket.connect` raise).

- **Step 2:** FAIL. **Step 3:** Viết `staging_init.py` và fixture. **Step 4:** PASS.

- **Step 5 (khoanh vùng bằng chứng):** Ngoài test, chạy một lệnh staging thật (`cli.py --db <sandbox>/data/news/nlp.db evidence ACB --limit 1`) dưới `strace -f -e trace=openat,rename,unlink` (nếu có `strace`) và liệt kê mọi đường dẫn mở ở chế độ ghi; chúng phải nằm trong sandbox, `/tmp`, hoặc scratchpad. Không dùng "prod_dir giả không đổi" làm bằng chứng duy nhất.

- **Step 6 (Cổng):** Task 1–5 phải xanh. Nếu isolation hoặc smoke lỗi: dừng mọi tác vụ ghi staging tiếp theo, sửa nguyên nhân.


---

# Giai đoạn 1: Giá `batch2_11` trên staging

### Task 6: Tải giá có limiter theo request

**Files:**

- Create: `jobs/staging_fetch_prices.py`
- Test: `tests/prices/test_staging_fetch.py`

**Interfaces:**

- Consumes: `ai_core.prices.sync.fetch_latest_ohlcv`, `init_stock_file`, `main` (`sync.py:107,315,352`), `universe.load_registry()`.

- Produces: `python jobs/staging_fetch_prices.py --symbols <csv|expansion16> --stock-dir <sandbox>/data/prices_x16 --min-interval 3.0` ghi `<stock-dir>/{SYM}_stock.{parquet,csv}`, `manifest.json`, và `fetch_log.jsonl` (mỗi request một dòng: symbol, start, end, ts, thời gian, kết quả/lỗi, số lần thử).

- **Step 1: Test thất bại** (mock nguồn, `time` giả): `test_limiter_spaces_every_request_not_every_symbol` (một mã gây 3 request ⇒ khoảng cách mỗi cặp ≥ `min_interval`); `test_retry_is_finite_with_backoff` (lỗi liên tục ⇒ đúng `SYNC_MAX_RETRIES` lần rồi báo lỗi, không vòng vô hạn); `test_refuses_live_stock_dir`; `test_failed_symbol_leaves_no_partial_file_and_rerun_resumes`; `test_request_count_logged`; `test_refuses_without_preregistration` (thiếu prereg `.md` hoặc `verify_preregistration` lỗi ⇒ thoát trước khi gọi mạng).

- **Step 2:** FAIL. **Step 3:** Bọc `sync.fetch_latest_ohlcv` bằng limiter + bộ đếm ở chính script (monkeypatch trong process script, không sửa `sync.py`). Thư mục đích là `prices_x16` riêng, **không** `data/prices` (vì `sync_prices`, `volcast --symbols all`, `fusion/app.py` glob `*_stock.parquet`, và `dataset_id` hash mọi file trong thư mục).

- **Step 4:** PASS.

- **Step 5 (xác minh rate limit):** chạy 1 mã thật (môi trường vnstock như crontab), đếm số request thực tế (`fetch_log.jsonl`) cho `--init` và cho một lượt sync; kiểm tra comment "20 lượt/phút" của `config.py:73` bằng số đo, không suy từ số lệnh CLI. Ghi kết luận vào `evidence/rate_limit.md`. Rồi chạy 16 mã (`expansion16`: gồm legacy_nonprod5, Tuyến B cần eligibility đủ 16); nếu một mã lỗi sau retry hữu hạn, ghi `FETCH_FAILED` và tiếp tục, không bỏ qua im lặng.


### Task 7: Audit giá, eligibility theo dòng, manifest

**Files:**

- Create: `ai_core/prices/audit.py`
- Test: `tests/prices/test_audit.py`

**Interfaces:**

- Consumes: `prices.validation` (`check_ohlcv`, `unexplained_gaps`, `load_holidays`), `prices.config` (`SYNC_RET_BAND=0.072`, `SYNC_BASIS_TOL`, `SIGMA_WINDOW=60`), `prices.snapshot.build_manifest`, `data/prices/events/*.parquet`.

- Ngưỡng nhảy giá là **biên theo từng sàn và từng ngày** (`exchange_history` của registry; biên HOSE ±7%, HNX ±10%, cộng cùng dung sai như `SYNC_RET_BAND = 0.072` cho HOSE), không một hằng 7.2% cho mọi mã/ngày; ngày đầu niêm yết/đặc biệt có biên rộng hơn được khai báo tường minh trong registry kèm nguồn, không suy đoán. Phiên vắng nằm trong khoảng chuyển sàn khai báo (SHB: 2021-10-06, 07, 08) được gán `EXPLAINED_EXCHANGE_TRANSFER` (khớp 1454 vs 1457 phiên), không là `missing_sessions` chưa giải trình.

- Produces: `audit_symbol(df, holidays, events=None, exchange_history=None) -> dict` (`schema_ok, dates_unique_increasing, positive_prices, volume_nonneg, ohlc_consistent, missing_sessions: list[date], jumps: list[{date, ret, explained_by}], first_available_date`); `eligibility_mask(df, holidays, audit) -> DataFrame[symbol, date, eligible: bool, reason: str]`; `excluded_intervals(mask) -> list[{symbol, start, end, reason}]`; `vintage_drift(stored, refetched, tol) -> dict` (mẫu theo mốc; thêm so toàn lịch sử phần chồng lấn với `data/prices_ext/{SYM}_stock.parquet`, bản tải đến 2026-11-09 theo `data/prices_ext/manifest.json`); `write_audit(stock_dir, out_dir) -> {manifest, eligibility.parquet, audit.json}`; CLI `python -m ai_core.prices.audit --stock-dir … --out …`.

- **Step 1: Test thất bại** (fixture tổng hợp): `test_flags_duplicate_or_unsorted_dates`; `test_flags_non_positive_price_and_negative_volume`; `test_ohlc_consistency_high_ge_low_and_contains_open_close`; `test_gap_in_middle_makes_noncontiguous_mask` (mask phải có khoảng loại trừ ở giữa, không chỉ first/last); `test_halted_period_excluded_with_reason`; `test_first_available_date_is_not_listing_date` (không backfill trước `first_available_date`, trường `listing_date` luôn `None` trừ khi nguồn tin cậy được cung cấp); `test_jump_over_band_requires_explanation` (nhảy vượt biên của sàn tại ngày đó và không khớp sự kiện ⇒ `unexplained`, mã chuyển trạng thái `BLOCKED_UNEXPLAINED`); `test_band_depends_on_exchange_and_date` (cùng mức +9% ở giai đoạn HNX không bị cờ, ở giai đoạn HOSE bị cờ); `test_exchange_transfer_gap_is_explained_not_missing` (khoảng nghỉ khi chuyển sàn ⇒ `EXPLAINED_EXCHANGE_TRANSFER`, vẫn nằm trong `excluded_intervals` với lý do đó); `test_vintage_drift_samples_multiple_anchors_and_states_sampled`; `test_excluded_intervals_roundtrip_matches_mask`.

- **Step 2:** FAIL. **Step 3:** Cài đặt; ghi trong `audit.json` `"adjustment_policy": "unknown"` và câu "drift lấy mẫu, không chứng minh toàn lịch sử bất biến". **Step 4:** PASS.

- **Step 5 (chạy thật trên staging):** audit 16 mã (`expansion16`); vintage drift tại ≥ 5 mốc phân bố trong lịch sử (tải lại cửa sổ 20 phiên, dung sai `SYNC_BASIS_TOL`) và so toàn lịch sử với `prices_ext` (kỳ vọng ban đầu: 1457 phiên 2021-01-04..2026-11-09, SHB 1454, SSB 1405 từ 2021-03-24; mọi khác biệt về phiên/giá phải được giải trình, và ngày đầu của SSB không được coi là `listing_date`); với 5 mã `legacy_nonprod5` báo rõ nguồn tham chiếu độc lập nào có (nếu `prices_ext` không có thì ghi "không có vintage tham chiếu", không bỏ qua); mô tả độ phủ `bctc.parquet` (cả 16 mã có FY2019-2025) như dữ kiện, không như bằng chứng point-in-time; căn lịch phiên với production15 (phiên mà ≥ k mã production giao dịch nhưng mã b2 vắng ⇒ liệt kê). Nếu có bước nhảy không giải trình hoặc mã `BLOCKED_UNEXPLAINED`: **dừng**, báo `BLOCKED_WITH_REASONS`, không sửa test hay ngưỡng.

- **Step 6:** Chạy `pytest tests/prices -q` (kỳ vọng xanh, không sửa test). Chạy `tests/fusion/test_alignment.py` bằng `.venv_mmf` nếu import cần torch; ghi rõ test nào dùng dữ liệu thật hay fixture. Ghi `dataset_id`, manifest, hash `eligibility.parquet` vào `evidence/`.


---

# Giai đoạn 2: Tin `batch2_11` trên staging

### Task 8: Thực thể + contrastive tests

**Files:**

- Modify: `<sandbox>/config/companies.csv` (bản staging), `ai_core/news/entities.py` (`AMBIGUOUS_SYMBOLS` nếu mã mới trùng từ thường)
- Test: `tests/news/test_linker_batch2.py`

**Interfaces:**

- Consumes: `Linker(load_aliases(path))`, `Linker.link(title, body, published_at) -> list[Link]`.

- Produces: alias cho 7 mã chưa có (BCM, BVH, SHB, SSB, TPB, VIB, VJC); GVR/PLX/POW/SAB đã có alias trong `companies.csv`, giữ nguyên trừ khi test ngược chỉ ra thiếu (khi đó thêm dòng mới và ghi trong linker diff). Cột ( `entity_id,symbol,legal_name,alias,alias_type,valid_from,valid_to`); `sector`/`is_bank` đọc từ registry, không thêm cột vào CSV.

- **Step 1:** Đọc `connectors/cafef.py`, `vietstock.py`, `hose.py` để xác định "sapo" nằm ở `title`, đầu `normalized_text` hay `original_text` (một lệnh `grep`/đọc, ghi file:line vào evidence). Test phải theo hành vi đó.

- **Step 2: Test thất bại:** với mỗi mã mới: `test_symbol_with_stock_context_links_direct`; `test_ordinary_word_without_context_does_not_link` (mã trùng từ thường, đối chiếu cặp tối thiểu: có/không "cổ phiếu"/"mã"); `test_alias_of_neighbor_company_does_not_link` (cặp tên gần nhau); `test_title_mention_scores_higher_than_body_only`; `test_list_article_of_four_or_more_is_market` (`LIST_ARTICLE_MIN`); `test_existing_27_entities_link_exactly_as_before_when_no_new_symbol_mentioned` (golden nhỏ các bài mẫu cũ **không nhắc mã mới** → cùng `entity_id/relation/matching_score`; ràng buộc đúng chỉ cho tập bài này); `test_article_mentioning_old_and_new_symbols_may_become_market` (2 mã cũ + 2 mã mới ⇒ `market` cho cả bốn: ghi nhận là hành vi chủ ý của luật `LIST_ARTICLE_MIN`, không phải lỗi); `test_relabel_rate_measured` (script đo trên mẫu bài thật của DB staging: số bài và số dòng của 27 thực thể cũ đổi `relation`/`matching_score` dưới linker 34 thực thể so với 27; kết quả vào `evidence/legacy_relabel.json`, không mục tiêu "= 0"); `test_overlap_symbols_keep_existing_alias_rows` (so từng dòng `companies.csv` cũ của GVR/PLX/POW/SAB với bản staging).

- **Step 3:** Thêm alias vào CSV staging và entities tối thiểu để test xanh. Không đổi hành vi với 27 thực thể cũ **đối với bài không nhắc mã mới**; với bài có nhắc, kết quả có thể đổi (Review Focus 10) và phải được đo, không che. **Step 4:** `pytest tests/news -q` PASS.


### Task 9: Linker scoped, append-only, có `linker_version`

**Files:**

- Modify: `ai_core/news/pipeline.py` (`process`), `ai_core/news/cli.py` (`process --symbols`, `--linker-version`), `ai_core/news/storage.py` + `schema.sql` (bảng `result_linker`)
- Test: `tests/news/test_linker_scoped.py`

**Interfaces:**

- Produces: `process(c, model, linker, abstain_entropy=None, batch=64, only_symbols: frozenset[str] | None = None, linker_version: str | None = None) -> int`; CLI thêm `process --symbols`, `process --linker-version` (giá trị theo contract: `linker-v2.1-31syms`) và tùy chọn toàn cục `--companies PATH` (mặc định `entities.COMPANIES_CSV`, để chạy scoped với bản alias đề xuất trước khi hoán đổi file live). `only_symbols` = nhóm `batch2_11` (`reprocessing_mode: append_only_batch2_11`). Khi `only_symbols is None`: **hành vi và SQL hiện tại giữ nguyên** (cron live không đổi). Bảng `result_linker(result_id TEXT PRIMARY KEY REFERENCES article_company_result(result_id), linker_version TEXT NOT NULL)` tạo idempotent trong `connect()` theo mẫu `market_quote` (`storage.py:27-30`) và nhân đôi DDL trong `schema.sql`; dòng cũ không có bản ghi ⇒ ngầm hiểu `legacy-v0`.

- **Step 1: Test thất bại** (DB `:memory:` từ `schema.sql` + dữ liệu tổng hợp): `test_scoped_scans_versions_already_scored_by_model` (bài đã có kết quả cho mã cũ vẫn được link cho mã mới); `test_scoped_writes_only_requested_symbols` (đếm dòng mới theo symbol, mã ngoài scope = 0); `test_scoped_uses_full_linker_then_filters` (bài 4 công ty: relation của mã mới là `market`, giống lúc chạy đầy đủ); `test_rerun_is_idempotent` (chạy 2 lần, số dòng không đổi, `INSERT OR IGNORE`); `test_legacy_rows_byte_identical_after_scoped_run` (hash chuẩn tắc trên mọi cột trừ `processed_at`, tập thực thể = toàn bộ thực thể có kết quả trước đó); `test_every_new_row_has_linker_version`; `test_label_only_when_row_actually_inserted` (dòng đã tồn tại với cùng `result_id` ⇒ `INSERT OR IGNORE` rowcount 0 ⇒ không chèn `result_linker`, dòng cũ không bị gắn `v2.1`); `test_unscoped_process_after_swap_labels_all_new_rows` (khi truyền `--linker-version`, mọi dòng mới của **mọi** mã, không riêng `batch2_11`, mang nhãn); `test_unscoped_process_unchanged` (cùng kết quả trước/sau sửa); `test_migration_on_existing_db_adds_table_without_touching_rows`; `test_overlap_symbol_existing_rows_not_retagged` (GVR/PLX/POW/SAB: dòng cũ không có `result_linker`, dòng mới có nhãn `linker-v2.1-31syms`); `test_companies_option_overrides_default`.

- **Step 2:** FAIL. **Step 3:** Cài đặt: nhánh scoped chọn mọi `document_version` (không dùng `NOT EXISTS` theo model); `INSERT OR IGNORE` và chèn `result_linker` trong cùng transaction **chỉ khi `cursor.rowcount > 0`** (vì `result_id` là hash cố định `vid:entity:model`, chèn theo id sẽ gắn nhãn cho dòng cũ); khi `linker_version` được truyền thì áp cho mọi dòng mới của mọi mã (cả nhánh không `only_symbols`); `assign_clusters` không được đổi dòng cũ (đã có `duplicate_cluster_id`).

- **Step 4:** PASS + `pytest tests/news tests/test_architecture.py -q`.

- **Step 5 (staging thật, DB = bản backup trong sandbox):** tính hash chuẩn tắc legacy trước; chạy scoped cho `baseline:` rồi `phobert:` (đúng `--abstain-entropy` 0.888 / 0.571 của `live_update.sh`); tính lại hash legacy ⇒ phải bằng; chạy lại lần 2 ⇒ 0 dòng mới; xuất bảng diff linker (số dòng mới theo mã/relation/model). **Đo thời gian chạy** từng model trên staging (wall-clock, số passage/giây) và ngoại suy thời gian trên live để lập lịch deploy (Task 12). Nếu cần migration phá tương thích: dừng.


### Task 10: Thu thập lịch sử `batch2_11` + pilot 60 mẫu

**Files:**

- Create: `ai_core/news/audit.py` (hàm `export_pilot`), `tests/news/test_audit_export.py`

**Interfaces:**

- Produces: `export_pilot(c, symbols, n=60, seed, exclude_ids=()) -> (annotator_df, key_df)`; không ghi DB (khác `annotate.sample` vốn ghi `annotation_sample`). **Hai bảng:** `annotator_df` (đưa cho người gán nhãn, **mù**): `sample_id, source, url_normalized, published_at, symbol, evidence_text, human_label, human_annotator, human_notes`, **không** có `relation`, `matching_score`, `p_pos/p_neu/p_neg`, `uncertain`, `agent_proposed_label`; `key_df` (khóa, giữ riêng): `sample_id, document_version_id, relation, matching_score, p_pos/p_neu/p_neg, uncertain, agent_proposed_label`. Một tập con ≥ 20% (tối thiểu 30 dòng) được nhân đôi sang bảng người gán thứ hai (`annotator_b`) để đo κ.

- **Step 1:** Thu thập lịch sử vì DB hiện thiếu bài chỉ nhắc `batch2_11` (collector lọc tiêu đề theo alias của 27 mã; đo thô bằng regex ticker: 1313/17327 bài đại diện đã nhắc ≥ 1 trong 7 mã mới nên DB không trống, nhưng khung bị lọc theo tiêu đề): `cli.py --db <sandbox>/data/news/nlp.db collect cafef|vietstock <start> <end> --symbols <batch2_11>` (đọc `docs/news/source_terms.md` trước; `--interval` ≥ 1.0 giây theo `Fetcher.min_interval`); `hose` nếu cần filing. Chạy sau Task 9 hoặc trước đều được nhưng phải chạy lại `process --symbols` scoped sau khi thu thập. Ghi `start/end`, số bài mới, số lỗi (`fetch_error`). Cửa sổ ngày này là đầu vào của bước `collect_history` trên live (Task 12), để thứ được audit trùng thứ được deploy.

- **Step 2: Test thất bại:** `test_pilot_has_requested_size_and_columns`; `test_pilot_seeded_deterministic`; `test_pilot_does_not_write_db`; `test_agent_label_is_not_gold` (cột `human_label` luôn rỗng khi xuất); `test_annotator_sheet_is_blind` (bảng người gán không có cột `relation`, `matching_score`, `p_*`, `uncertain`, `agent_proposed_label`); `test_double_label_subset_size_and_overlap`.

- **Step 3:** Cài đặt; xuất `<sandbox>/audit/pilot_b2_<seed>_annotator.csv`, `…_annotator_b.csv`, `…_key.csv` + sha256. Nhãn do agent đề xuất chỉ nằm trong `key_df`, ghi "không phải gold nghiệm thu".

- **Step 4 (khóa linker sau pilot):** ngay sau khi xuất pilot, ghi `evidence/linker_lock.json`: sha256 của `<sandbox>/config/companies.csv` (bản đề xuất) và `ai_core/news/entities.py`, kèm `entity_set` (34 thực thể). `build_final_package` (Task 11) raise nếu hash hiện tại khác `linker_lock.json`; chỉnh alias sau pilot ⇒ phải xuất pilot mới và khóa lại, vì mẫu final nếu không sẽ kiểm một linker khác.


### Task 11: Gói final audit + chấm điểm (theo `news_audit_contract`)

**Files:**

- Modify: `ai_core/news/audit.py` (`build_final_package`, `score_final`)
- Test: `tests/news/test_audit_score.py`

**Interfaces:**

- Consumes: `load_registry()["contracts"]["news_audit_contract"]` (quota 110/50/60/20; ngưỡng 0.90/0.10/0.80; `linker_version`).

- Produces: `build_final_package(c, contract, pilot_ids, seed: int) -> dict` ghi `frame.parquet`, `sample_linked.csv` (theo O-6 mặc định: **110 dòng `direct`**, ≥ 10 đoạn/mã `batch2_11` hoặc toàn bộ nếu < 10; phân tầng theo `linker_version`, nguồn; mẫu số precision = số dòng `direct` thực có trong mẫu, báo cáo con số này), `sample_negative_check.csv` (50 bài, cách rút theo O-2), `sample_sentiment_nonabstain.csv` (60), `sample_abstain.csv` (20), mọi mẫu rời pilot (và rời nhau theo mặc định O-1), `contract.json`, `PACKAGE_SHA256`. `score_final(labels_dir, contract) -> dict` với `status ∈ {NEEDS_HUMAN_AUDIT, INSUFFICIENT_AUDIT_DATA, MEETS_CRITERIA, DOES_NOT_MEET_ACCEPTANCE_CRITERIA}`, ba chỉ số kèm `n` và Wilson 95%, `shortfalls: list`.

- Định nghĩa: `direct_link_precision` = dòng `direct` được người xác nhận đúng / dòng `direct` trong mẫu 110; `missed_entity_rate` = gold direct mentions bị bỏ sót / tổng gold direct mentions trong mẫu 50 bài (mẫu số 0 ⇒ `INSUFFICIENT_AUDIT_DATA` cho chỉ số này, không chia); `displayed_sentiment_acc` = accuracy trên 60 đoạn không abstain **của model đang hiển thị** (`baseline-tfidf-lr-v1`, `fusion/live.py:36`, abstain 0.888); phobert (0.571) chỉ báo cáo mô tả, không dùng quyết định ngưỡng; mẫu abstain (20) chỉ báo cáo mô tả vì contract không đặt ngưỡng. Khung lấy mẫu độc lập với đầu ra linker (nếu không, bỏ sót không thấy được) và phải nêu thiên lệch do collector lọc tiêu đề.

- Điều kiện chạy: O-1, O-2, O-3, O-5, O-6 và seed (khác 0) đã được chủ dự án trả lời (Phụ lục C). Chưa có thì dừng ở đây, báo `NEEDS_OWNER_DECISION`.

- **Step 1: Test thất bại** (nhãn tổng hợp): `test_no_labels_gives_needs_human_audit`; `test_zero_gold_mentions_gives_insufficient_for_missed_rate`; `test_quota_shortfall_lists_symbols_and_is_insufficient` (mặc định nghiêm của O-5); `test_per_symbol_floor_is_min_10_or_all`; `test_missed_rate_formula`; `test_precision_counts_only_direct_rows`; `test_samples_disjoint_from_pilot_and_each_other`; `test_same_seed_same_hashes`; `test_thresholds_read_from_contract_not_code`; `test_never_meets_without_human_labels`; `test_agent_proposed_labels_ignored_by_scorer`; `test_linker_version_strata_reported_for_overlap_symbols`; `test_final_package_refuses_changed_linker` (hash `companies.csv`/`entities.py` khác `linker_lock.json` ⇒ raise); `test_sentiment_sample_uses_displayed_model_only`; `test_status_decided_on_point_estimate_and_wilson_lower_reported` (O-3 mặc định); `test_kappa_reported_when_double_labeled`.

- **Step 2:** FAIL. **Step 3:** Cài đặt; không có đường nào hạ quota, đổi ngưỡng hay thay mẫu khó (ngưỡng chỉ đọc từ contract). **Step 4:** PASS.

- **Step 5:** Có trả lời O-* nhưng chưa có nhãn người ⇒ xuất gói, trạng thái **`NEEDS_HUMAN_AUDIT`**; không tuyên bố vượt news acceptance gate. Chỉ có `MEETS_CRITERIA` khi toàn bộ nhãn do người xác nhận.


---

# Giai đoạn 3: Chuẩn bị Task 3 (không deploy live)

### Task 12: Gói deploy: preflight, apply, resume, khóa

**Files:**

- Create: `jobs/deploy_b2.py`, `tests/test_deploy_b2.py`

**Interfaces:**

- Produces: `python jobs/deploy_b2.py {preflight|apply|resume} --run-id ID [--lock-timeout 600] [--allow-live]`. Mỗi bước (`backup` → `collect_history` (`cli.py collect cafef|vietstock <start> <end> --symbols batch2_11`, đúng cửa sổ ngày đã thu thập ở staging Task 10, dưới khóa, tiếp tục được khi lỗi; **hoặc** cờ `--skip-collect` kèm ghi vào `deploy_state.json` và báo cáo "phạm vi audit chỉ áp dụng cho bài đến sau deploy") → `process_scoped_baseline` → `process_scoped_phobert` (cả hai với `--companies <file đề xuất>` và `--linker-version linker-v2.1-31syms`, **chạy theo lát**: mỗi lát ≤ `--max-hold` giây giữ khóa rồi nhả để cron xen kẽ; an toàn vì `companies.csv` live chưa đổi và ghi append-only) → `swap_companies_csv` (đổi tên nguyên tử, dưới khóa) → `catchup_scoped` (chạy lại cả hai để bù bài đến trong lúc chạy, dưới khóa) → `postconditions`) ghi `deploy_state.json` (`pending|done|failed`, thời điểm, postcondition đo được). `resume` bỏ qua bước `done` mà postcondition còn đúng. Khóa: `fcntl.flock(LOCK_EX|LOCK_NB)` lặp tới `--lock-timeout` trên `data/news/live.lock` (cùng file với `live_update.sh`); `--lock-timeout` chỉ giới hạn thời gian **chờ lấy** khóa, không giới hạn thời gian giữ, nên thời gian giữ do `--max-hold` (theo lát) và do số đo Task 9 Step 5 quyết định; deploy chạy ngoài giờ giao dịch và báo ước số lượt cron `*/2` bị bỏ cho mỗi lát. Mọi đường dẫn tuyệt đối; interpreter `.venv/bin/python`; cwd = gốc repo. Không có `AI_CORE_STAGING` và không có `--allow-live` ⇒ thoát mã 3 trước khi mở bất kỳ file nào.

- **Step 1: Test thất bại:** `test_refuses_live_without_flag`; `test_lock_timeout_reports_busy_without_side_effects`; `test_step_failure_marks_failed_and_resume_continues_from_it`; `test_postcondition_detects_missing_rows`; `test_two_runs_cannot_overlap`; `test_never_copies_staging_db_over_live` (write_guard: `shutil.copy*`/`os.replace`/`rename` có đích `data/news/nlp.db` live từ nguồn khác ⇒ raise); `test_postcondition_rows_after_swap_have_linker_version`; `test_does_not_invoke_live_update_sh` (tránh khóa lồng: một tiến trình mở lại `live.lock` bằng fd mới khi cha đang giữ sẽ bị `flock -n` từ chối và bỏ lượt âm thầm); `test_cron_skips_when_lock_held` (sao `live_update.sh` vào cây tmp có `data/news/`, giữ khóa ở đó, chạy với `LIVE_CLOCK` ⇒ in "previous run still going", exit 0; **không** dùng `LIVE_DRY` vì nó bỏ qua flock; không chạm khóa live thật).

- **Step 2:** FAIL. **Step 3:** Cài đặt, tái dùng `ai_core.backup.run_backup` và `pipeline.process(only_symbols=…)`. Giữa `swap_companies_csv` và lúc cron nhận `--linker-version` (cron diff), `live_update.sh` chưa sửa sẽ ghi dòng batch2 không có `linker_version`; postcondition phát hiện **mọi** dòng (mọi mã, không riêng `batch2_11`) có `processed_at` ≥ thời điểm swap mà thiếu nhãn và bù bằng cách ghi `result_linker` (chỉ bảng phụ, dưới khóa, ghi rõ số dòng bù trong `deploy_state.json`; bù chỉ cho dòng sinh sau swap, không bao giờ cho dòng cũ). Báo cáo số dòng cũ của 27 thực thể mang quan hệ khác với linker mới (`evidence/legacy_relabel.json`) để chủ dự án biết cùng một bài có thể không nhất quán giữa các mã. Ghi trong tài liệu: flock không làm cả pipeline thành transaction; trong lúc giữ khóa tối đa `--lock-timeout` giây, các lượt cron 2 phút bị bỏ (ước lượng số lượt mất).

- **Step 4:** PASS (thêm `test_collect_step_present_or_scope_note_recorded`, `test_process_in_slices_releases_lock_between_slices`, `test_postcondition_labels_every_symbol_after_swap`). **Step 5:** `preflight` trên sandbox: in đường dẫn tuyệt đối, interpreter, cwd, tồn tại backup, dung lượng đĩa, khóa có rảnh không. Chạy `apply` **chỉ trên sandbox** để kiểm resume (cố ý làm hỏng bước giữa rồi `resume`).


### Task 13: Completeness volcast, dry-run quotes, diff cron

**Files:**

- Create: `ai_core/models/volcast/completeness.py`, `tests/models/volcast/test_completeness.py`, `<sandbox>/deploy/cron.proposed`, `<sandbox>/deploy/cron.diff`

**Interfaces:**

- Consumes: `prices.sessions.latest_ready_session(now, holidays)`, bảng `vol_forecast`, `volcast.SYMBOLS`, `volcast.HORIZONS`, `volcast.VERSION`.

- Produces: `check_vol_forecast(c, now, holidays, version=volcast.VERSION, stock_dir=…) -> dict` với `status ∈ {"COMPLETE","PARTIAL","NOT_DUE"}`, `target_session`, `rows_ok`, `no_call: list[(symbol,h)]` (dòng có `call` NULL, **tính là đủ**), `missing: list`, `invalid_input: list` (bar cuối của giá cũ hơn `target_session` hoặc đặc trưng thiếu), `stale: list` (`base_date < target_session`); `retry_allowed: bool` (false nếu chỉ còn NO_CALL, true tối đa `max_retries=2` khi `missing` do chạy chưa xong).

- **Step 1: Test thất bại:** `test_all_rows_present_complete`; `test_call_null_row_counts_as_complete_not_missing`; `test_absent_symbol_is_invalid_input_or_missing_not_no_call`; `test_stale_base_date_reported`; `test_before_data_ready_time_is_not_due` (`C.SESSION_DATA_READY`); `test_holiday_uses_previous_session`; `test_no_retry_when_only_no_call`; `test_retry_bounded`; `test_expected_set_is_production15_times_horizons` (đọc `volcast.SYMBOLS` lúc gọi).

- **Step 2:** FAIL. **Step 3:** Cài đặt (`models` được import `prices`, đúng chiều phụ thuộc; chạy `tests/test_architecture.py`). **Step 4:** PASS.

- **Step 5 (dry-run quotes trên staging):** `cli.py --db <sandbox DB> quotes --symbols <pooled31> --no-store` (đọc mạng SSI iboard, không ghi); lưu ý `quotes` không có `--symbols` lấy mọi mã của `companies.csv` (`cli.py:219`), tức 34 mã sau deploy (31 + HCM, HSG, VND): báo cáo rõ để chủ dự án quyết có giữ 3 mã ngoài `pooled31`; **deploy gián tiếp đổi dữ liệu web và Streamlit**: sau swap `companies.csv` và `market_quote` có 34 mã, nên `fusion`/`stocksense` (code không sửa) đọc và đẩy lên web dữ liệu khác trước; liệt kê tác động đo được trên staging (số mã, bảng chạm tới) trong báo cáo để chủ dự án duyệt trước khi áp dụng; báo đủ 31 mã hoặc liệt kê mã thiếu (`matched=0`, không có trong bảng, ngoài giờ). Kiểm đơn vị bằng tỷ lệ `matched_price/1000` so với close gần nhất trong parquet (kỳ vọng ~1.0; ngoài [0.5, 2] ⇒ cờ). Với mã thiếu tin hoặc mọi kết quả `uncertain`, `build_snapshot` phải cho `has_news=False` và sentiment `None` (test pin hành vi `contract.py`), không thành 0/trung lập.

- **Step 6 (diff cron, không áp dụng):** lưu `crontab -l > cron.current`, tạo `cron.proposed` (thêm bước completeness sau `volcast predict` trong `live_update.sh`; thêm `--linker-version linker-v2.1-31syms` vào hai lệnh `process`), `diff -u`. Kiểm idempotent trên sandbox: chạy hai lần liên tiếp các bước đề xuất (`LIVE_CLOCK` giả, mạng mock) ⇒ số dòng `vol_forecast`, `article_company_result`, `result_linker` không đổi ở lần 2 (`vol_forecast` dùng `INSERT OR REPLACE`, `volcast.py:307`, nên chỉ `created_at` đổi; `market_quote` khóa theo `fetched_at` nên mỗi lần quote thêm dòng: ngoại lệ có chủ đích). **Không** chạy `crontab <file>`. Kiểm `crontab -l | sha256sum` còn `d7ce53bc…47af`.


### Task 14: Báo cáo cuối + xác nhận live không đổi

**Files:**

- Create: `docs/reports/staging_run_<RUN_ID>.md`, `docs/reports/staging_open_choices.md`

- **Step 1:** Chạy lại vân tay Task 0 và so sánh: artifact (volcast/baseline/phobert/rangecast), `companies.csv`, `ext_universe.csv`, crontab hash, `git status` của cây chính so với `evidence/main_tree_status_start.txt` (không mục nào mới, không mục nào đổi nội dung ngoài công việc DNSE đã có). `nlp.db` live và `data/prices` live **được phép đổi bởi cron**; chứng cứ "staging không ghi live" là write-guard + strace + đường dẫn resolve, không phải hash.

- **Step 2:** Chạy cả hai lệnh test (`.venv` và `.venv_mmf`) trong worktree; ghi pass/fail/skip và warning còn lại (hiện có 22 warnings pandas downcasting).

- **Step 3:** Viết báo cáo theo 10 mục của chỉ thị: task xong/chưa kèm lý do; file sửa + file:line; lệnh test và kết quả; dataset IDs/manifest/backup IDs/hash artifact; kết quả audit giá + eligibility; linker diff + idempotency + legacy hash; pilot/final audit và trạng thái nhãn; bằng chứng isolation; dry-run deploy + resume + cron diff; quyết định cuối **một trong** `STAGING_READY_FOR_HUMAN_AUDIT`, `STAGING_READY_FOR_DEPLOY_APPROVAL`, `BLOCKED_WITH_REASONS`.

- **Step 4:** Điền sổ lựa chọn nghiên cứu chưa khóa (Phụ lục A mục 4) và trạng thái nghiên cứu (mục 5); không chọn thay chủ dự án.


---

# Tuyến B (Task 4, 5 của contract): ngoài phạm vi đợt này

Không chạy trong đợt này. Chỉ lưu `volcast_decision_policy` (Task 2) và ghi các điểm cần xử lý trước khi lập plan riêng:

- Phụ thuộc Tuyến A: registry, snapshot giá `prices_x16`, eligibility mask theo dòng, hạ tầng cô lập (Phụ lục A mục 1).
- `volcast.walk_forward.FOLDS` (fold C kết thúc 2026-12-31) khác `frozen_test_end 2026-10-30`; phải `--test-end 2026-10-30` và kiểm không đọc phiên sau mốc, **theo từng horizon h** (`label_end ≤ 2026-10-30` nghĩa là với h=5 ngày test cuối khoảng 2026-10-23).
- Lỗ hổng contract Tuyến B đã ghi trong spec (mục "Đề xuất bổ sung Tuyến B", chưa khóa): Gate 1 chưa có tiêu chí; thiếu bảng quyết định cổng → hành động; Fold C ~ 60-80 phiên chỉ cho 3-4 block 20 phiên; Gate 3 ngưỡng 0.020 trên ~50 lệnh nằm trong nhiễu (SE ≈ 0.07); bootstrap phải ghép cặp theo ngày; `pick_threshold` phải chọn trong train/val của từng fold; Fold C đã bị nhìn thấy nên phép thử xác nhận thật là shadow ≥ 40 phiên trưởng thành (khoảng giữa tháng 1/2027 với h=5).
- Bootstrap 2000 lần theo ngày, block 20: chưa có trong volcast; hằng số dự án là 500.
- Gate 4 `ge_M15_baseline`, weighted vs equal mean, Gate 2 fold nào, NO_CALL ngoài Fold C: chưa khóa (Phụ lục A mục 4).
- Không dùng `volcast.joblib` đang chạy để chấm điểm fold A-C; `shadow_policy.default_action_this_run = KEEP_VOLCAST_V2_2_PRODUCTION`.
- Mọi kết luận Gate 1 tối đa `LIMITED_VALIDITY` do BCTC dùng ngày công bố giả định.

---

## Self-Review

- **Phủ contract v3:** `universe_contract` (T2), `fundamentals_time_policy` (Phụ lục A mục 2, T7), `news_audit_contract` (T8-T11), `volcast_decision_policy` (chỉ lưu T2; Tuyến B).
- **Phủ spec:** Task 0 (T0–T5), Task 1 (T6–T7), Task 2 (T8–T11), chuẩn bị Task 3 (T12–T13), báo cáo (T14), phụ lục V3 mục 1–6 (Phụ lục A + T3/T11/T12/T14). Mục F.5–F.7 phủ ở T12–T13; F.8 ở T13 Step 6.
- **Điểm quét bước:** không còn "TBD"; chỗ chưa biết đều nêu đích danh là đầu vào G0 (danh sách `batch2_11`, contract, spec Task 3).
- **Nhất quán kiểu:** `load_registry`, `backup_sqlite/run_backup`, `process(only_symbols, linker_version)`, `check_vol_forecast`, `audit_symbol/eligibility_mask` dùng thống nhất ở các task sau.
- **Tỷ lệ:** plan dài hơn plan cũ vì có hai phụ lục đối chiếu; các task giữ ở mức chữ ký + tên test + giá trị khóa, không chép thân hàm.
- **Giới hạn đã biết:** write-guard không bắt được ghi từ phần mở rộng C; `strace` bù một phần. Phép quét hằng số + grep tĩnh vẫn không bắt được đường dẫn dựng động hoàn toàn trong runtime; `strace` Task 5 Step 5 là lớp cuối. Nhãn `linker-v2.1-31syms` chỉ là nhãn contract (34 thực thể thật, O-7). Tên thư mục `prices_x16` thay cho `prices_b2` (chứa đủ `expansion16`). Plan v3 chỉ tồn tại dạng khối dán (nay là file spec); các điểm mơ hồ O-1…O-5 và seed chưa được trả lời nên Task 11 bị chặn tới lúc đó. Tuyến B chưa có plan.