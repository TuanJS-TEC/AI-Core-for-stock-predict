# Kế hoạch Mở rộng Sản phẩm & Thực nghiệm Kiểm chứng (`AI_Core`): Implementation Plan v3 (contract khóa trước)

Nguồn: bản chủ dự án dán trong hội thoại ngày 2026-11-16 (chưa có file trong repo trước đó). Khối YAML bên dưới là **nguyên văn**; Task 2 của plan `docs/superpowers/plans/2026-11-16-staging-foundation-price-news-expansion.md` sao nó vào `data/universe_registry.json` và `docs/reports/volcast_expansion_preregistration.md` kèm sha256. Không sửa khối YAML; muốn đổi thì tạo bản mới có ngày và ghi lý do.

**Cấu trúc 2 Tuyến (theo bản gốc):**
* **Tuyến A (Product Expansion Track — Task 0, 1, 2, 3):** Chốt registry 31 mã, bổ sung cơ chế truyền đường dẫn (path injection) có kiểm chứng `read-only` trên dữ liệu live, kiểm toán giá 11 mã mới, mở rộng `Linker` theo chế độ `append-only` có phiên bản, kiểm định mẫu tin tức 2 bước (Pilot + Quota Audit), và cập nhật `quotes` + cron idempotent. **Giữ nguyên 100% mô hình sản xuất `volcast-v2.2` (15 mã).**
* **Tuyến B (Controlled Research Track — Task 4, 5):** Thực nghiệm đánh giá `volcast` có đối chứng chặt chẽ giữa `M15` (train trên `production15`) và `M31` (train trên rổ mở rộng đủ điều kiện) bằng quy trình refit theo từng fold, tách biệt **Lớp Chính sách Vận hành** và **Lớp Đối chứng Dự báo trên cùng tập mẫu**, báo cáo riêng 5 nhóm (`production15`, `legacy_nonprod5`, `batch2_11`, `expansion16`, `pooled31`) dưới bộ ngưỡng định lượng khóa trước.

(Hiệu chỉnh của chủ dự án trong cùng ngày: hai tuyến **không** độc lập hoàn toàn; Tuyến B phụ thuộc Task 0 và snapshot/eligibility của Task 1.)

**Non-Goals (Cấm thực hiện):**
* Không chạm vào `fusion`, `direction`, `mmf`, Streamlit (`app.py`), hay cầu nối Web (`stocksense*.py`).
* Không huấn luyện lại trọng số NLP (`baseline.joblib`, `phobert-v1`).
* Không dùng `volcast.joblib` đang chạy live để chấm điểm quá khứ trên các fold A, B, C.
* Không bao giờ chép đè (`cp` / `mv`) file `nlp_staging.db` ngược vào `data/news/nlp.db` đang chạy live.

## Khối Đặc tả Khóa Trước (Pre-registered Contracts & Quantitative Thresholds)

Agent bắt buộc lưu nguyên văn cấu hình dưới đây vào `data/universe_registry.json` và `docs/reports/volcast_expansion_preregistration.md` ở **Task 0** trước khi chạy bất kỳ lệnh tải dữ liệu hay đánh giá nào:

```yaml
universe_contract:
  universe_id: "research_expanded_v1"
  effective_as_of: "2026-11-16"
  note: "Tập 31 mã phục vụ nghiên cứu mở rộng và vận hành tin tức; KHÔNG tuyên bố là danh mục VN30 chính thức tại một kỳ cơ cấu."
  groups:
    production15: ["ACB", "FPT", "GAS", "HPG", "MBB", "MSN", "MWG", "SSI", "STB", "TCB", "VCB", "VIC", "VNM", "VPB", "VRE"]
    legacy_nonprod5: ["BID", "CTG", "HDB", "NVL", "VHM"]
    batch2_11: ["BCM", "BVH", "GVR", "PLX", "POW", "SAB", "SHB", "SSB", "TPB", "VIB", "VJC"]
    expansion16: ["BCM", "BID", "BVH", "CTG", "GVR", "HDB", "NVL", "PLX", "POW", "SAB", "SHB", "SSB", "TPB", "VHM", "VIB", "VJC"]
    pooled31: ["ACB", "BCM", "BID", "BVH", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG", "MBB", "MSN", "MWG", "NVL", "PLX", "POW", "SAB", "SHB", "SSB", "SSI", "STB", "TCB", "TPB", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VRE"]

fundamentals_time_policy:
  mode: "assumed_reporting_lag"
  availability_rule: "Y+1-04-01"
  staleness_expiry_days: 400
  staleness_anchor: "Y+1-04-01"
  actual_publication_verified: false
  historical_revisions_preserved: false
  gate1_max_status: "LIMITED_VALIDITY"

news_audit_contract:
  reprocessing_mode: "append_only_batch2_11"
  linker_version: "linker-v2.1-31syms"
  pilot_sample_size: 60
  final_audit_quota:
    total_linked_passages: 110          # Tối thiểu 10 đoạn/mã cho 11 mã batch2_11 (hoặc toàn bộ nếu mã có <10 đoạn)
    unlinked_negative_check_articles: 50 # 50 bài lấy độc lập từ kho để kiểm tra sót thực thể (missed entities / recall check)
    non_abstain_sentiment_check: 60     # 60 đoạn không abstain để chấm độ đúng nhãn cảm xúc
    abstain_spot_check: 20              # 20 đoạn bị abstain để kiểm tra tính hợp lý của vùng từ chối
  acceptance_thresholds:
    direct_link_precision_min: 0.90     # Precision của liên kết direct trên batch2_11 >= 90%
    missed_entity_rate_max: 0.10        # Tỷ lệ sót thực thể trực tiếp trong 50 bài kiểm tra độc lập <= 10%
    displayed_sentiment_acc_min: 0.80   # Accuracy cảm xúc trên các đoạn không abstain >= 80%

volcast_decision_policy:
  primary_experiment: "exp_4_1_fixed15_reference"
  secondary_experiment: "exp_4_2_expanded_reference" # Chỉ báo cáo nghiên cứu, không dùng để nâng cấp production
  primary_horizons: [2, 5]
  folds: ["A", "B", "C"]
  frozen_test_end: "2026-10-30"         # Ý nghĩa: max(te.date) < 2026-10-30 và label_end_date <= 2026-10-30
  fold_c_disclosure: "FROZEN_RETROSPECTIVE_BENCHMARK_ALREADY_OBSERVED"

  gate2_noninferiority_on_production15:
    max_brier_degradation_all_rows: 0.003   # Brier(M31) - Brier(M15) trên toàn bộ dòng hợp lệ của production15 <= +0.003
    noninferiority_margin_delta_sel: -0.015 # Cận dưới 95% block-bootstrap CI của (Delta_sel(M31) - Delta_sel(M15)) >= -0.015
    min_coverage_retention_ratio: 0.80      # Coverage(M31) / Coverage(M15) trên production15 >= 80%

  gate3_quality_on_expansion16:
    min_delta_vs_rule_selected: 0.020       # Delta_selected = Acc(model, S) - Acc(rule, S) >= +0.020 ở cả h=2 và h=5
    minimum_calls_per_horizon_foldC: 50     # Tối thiểu 50 lệnh được phát trên expansion16 tại Fold C cho mỗi h
    minimum_called_days_foldC: 15           # Tín hiệu phải rải trên ít nhất 15 ngày giao dịch duy nhất tại Fold C
    minimum_called_symbols_foldC: 8         # Tín hiệu phải xuất hiện ở ít nhất 8/16 mã trong expansion16 tại Fold C

  gate4_pooled_performance:
    minimum_calls_per_horizon_foldC: 100    # Tổng số lệnh phát trên pooled31 tại Fold C >= 100 cho mỗi h
    mean_delta_selected_6cells_min: "ge_M15_baseline" # Trung bình có trọng số theo số gọi (hoặc trung bình đều trên các ô có gọi) >= M15
    no_call_policy: "REPORT_AS_NO_CALL_AND_FAIL_GATE_IF_IN_FOLD_C"

  bootstrap:
    method: "moving_block_by_session_date"  # Giữ toàn bộ các mã trong cùng một ngày đi cùng nhau
    block_length_sessions: 20               # Khớp chuẩn R6/R9 của dự án
    n_resamples: 2000
    seed: 0
    interval_method: "percentile_95"

  shadow_policy:
    min_matured_sessions: 40                # Khớp chuẩn 40 phiên đã trưởng thành của dự án
    default_action_this_run: "KEEP_VOLCAST_V2_2_PRODUCTION"
```

---

## Hiệu chỉnh sau review 2026-11-17 (NGOÀI khối YAML khóa; không thay đổi contract)

Khối YAML ở trên **giữ nguyên, không sửa**. Mọi thứ dưới đây là đề xuất hoặc quy tắc kỹ thuật; muốn đưa vào contract thì tạo bản spec mới có ngày và lý do.

### Quy tắc băm sha256 của khối YAML (quy tắc kỹ thuật, khóa)

Trích khối ```yaml đầu tiên; giải mã UTF-8; chuẩn hóa NFC; CRLF → LF; bỏ khoảng trắng cuối dòng; **không** unescape HTML. File spec hiện lưu đã kiểm: không có `&lt;`/`&gt;`/`&amp;`. Băm chuỗi thô vì `yaml.safe_load` làm mất comment, mà định nghĩa của `Delta_selected`, `frozen_test_end` và quota nằm trong comment.

### Định nghĩa máy đọc được của các điều nằm trong comment (diễn giải, không thay thế contract)

```yaml
annotations:
  delta_selected: "Acc(model, S) - Acc(rule, S), S = tập dòng model phát lệnh (call != NULL)"
  delta_sel_alias: "Delta_sel trong gate2 = delta_selected"
  frozen_test_end_meaning: "max(te.date) < 2026-10-30 và label_end_date <= 2026-10-30, kiểm theo từng horizon h"
  final_audit_quota_meaning:
    total_linked_passages: "tối thiểu 10 đoạn/mã cho 11 mã batch2_11 (toàn bộ nếu mã có < 10)"
    unlinked_negative_check_articles: "50 bài lấy độc lập từ kho để kiểm sót thực thể; cách rút chờ O-2"
    non_abstain_sentiment_check: "60 đoạn không abstain của model đang hiển thị (baseline-tfidf-lr-v1)"
    abstain_spot_check: "20 đoạn abstain, chỉ mô tả"
```

### Đề xuất bổ sung Tuyến B (CHƯA KHÓA, chờ chủ dự án)

| Vấn đề | Vì sao quan trọng | Đề xuất |
|---|---|---|
| Gate 1 không được định nghĩa | Chỉ xuất hiện ở `gate1_max_status` | Định nghĩa tiêu chí Gate 1 hoặc bỏ |
| Không có bảng quyết định | `default_action_this_run` luôn là `KEEP_VOLCAST_V2_2_PRODUCTION`; không rõ cổng nào đậu dẫn tới hành động gì | Bảng: tập cổng đậu → kết luận (`INSUFFICIENT_EVIDENCE`, `DOES_NOT_MEET_ACCEPTANCE_CRITERIA`, `LIMITED_VALIDITY`, đề cử shadow) |
| Độ dài Fold C so với block 20 | Fold C test 2026-07-30 → 2026-10-30 ≈ 63 phiên ⇒ ≈ 3 block; CI bootstrap gần vô nghĩa | Báo số block; điều kiện tối thiểu (ví dụ ≥ 10 block) hoặc coi bootstrap chỉ mô tả |
| Gate 3: 0.020 trên ~50 lệnh | SE của accuracy ≈ 0.07, ngưỡng nằm trong nhiễu | Áp lên cận CI hoặc coi chỉ là mô tả |
| Bootstrap ghép cặp | `Delta(M31) - Delta(M15)` phải lấy lại mẫu cùng ngày cho cả hai model | Ghi `paired: true` |
| `frozen_test_end` theo horizon | `label_end ≤ 2026-10-30` ⇒ với h=5 ngày test cuối ≈ 2026-10-23 | Kiểm từng h |
| Ngưỡng phát lệnh | `pick_threshold` phải chọn trong train/val của từng fold | Ghi rõ validation lồng bên trong fold |
| Xác nhận thật | Fold C đã bị nhìn thấy (`fold_c_disclosure`) | Coi shadow ≥ 40 phiên trưởng thành (≈ giữa tháng 1/2027 với h=5) là phép thử thật |
| Gate 4: weighted vs equal mean; `ge_M15_baseline` trên nhóm nào; Gate 2 fold nào | Còn mở (plan Phụ lục A mục 4) | Chủ dự án quyết, ghi vào `staging_open_choices.md` |
