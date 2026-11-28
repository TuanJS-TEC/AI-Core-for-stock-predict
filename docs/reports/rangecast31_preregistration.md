# R13: luật ghi trước cho rangecast 31 mã

Soạn: 2026-11-25 09:35 (giờ máy, +07), trước mọi lượt chấm. **Trạng thái: ĐÃ KÝ lúc 2026-11-25 11:03:34 (+07), trước lượt chấm.**
Chưa tính độ phủ, tỷ lệ phát hay số đo mô hình nào trên dữ liệu thật của R13; chỉ đã kiểm đầu vào của snapshot (`load_inputs`) và kiểm toán giá (`universe31_price_audit.md`).

## Giá trị khóa

| Mục | Giá trị |
|---|---|
| Snapshot | `data/rangecast/r13/staging/snapshots/b5bbfdba2138566c` (31 mã, 2021-01-04..2026-11-23) |
| `dataset_id` | `b5bbfdba2138566cde279cf69c2abce0bda6cc05f3b2de64911d56bda4008036` |
| `code_sha256` (combined) | `9cff425cb2cae7995d42fa67561d578c2105fa888f12c6a7c9c17d374f77c3dc` |
| Code | worktree `AI_Core-r13`, nhánh `r13-universe31`, base `f3363d5`, chưa commit |
| Thư mục kết quả | `data/rangecast/r13/runs` (chỉ thư mục này; `SCORED` ở đây chặn lần chạy sau) |

Lệnh chạy (một lần), từ `$WT`:

```
PYTHONPATH=$WT $LIVE/.venv/bin/python -m ai_core.models.rangecast.r13 \
  --snapshot $R13/staging/snapshots/b5bbfdba2138566c --out-root $R13/runs \
  --dataset-id b5bbfdba2138566cde279cf69c2abce0bda6cc05f3b2de64911d56bda4008036 \
  --code-sha256 9cff425cb2cae7995d42fa67561d578c2105fa888f12c6a7c9c17d374f77c3dc
```

Runner từ chối chạy, trước khi chấm, nếu `dataset_id` hoặc hash code khác bảng trên.

## Thiết kế

Hai nhánh trên cùng một panel 31 mã (cùng lịch): `har31` fit trên 31 mã, `har15` fit cùng giao thức trên 15 khung của chính panel đó. Mô hình như R11 (`HAR`/`FEATS`, `Q=(0.10, 0.90)`, `band`). Đầu vào cắt từ 2021-01-04 (ngày cắt **đầu vào**, không phải ngày bắt đầu có mẫu train hợp lệ). Ngưỡng đóng góp `*_mkt`: 28/31 và 14/15 mã có đủ bảy đặc trưng HAR hữu hạn, áp cho train, eval, predict.

| Fold | train đến | tune đến | calib đến | eval đến |
|---|---|---|---|---|
| D | 2024-04-19 | 2024-07-22 | 2024-10-21 | 2025-01-17 |
| E | 2024-07-22 | 2024-10-21 | 2025-01-17 | 2025-04-24 |
| Fb | 2024-10-21 | 2025-01-17 | 2025-04-24 | 2025-07-25 |
| A | 2025-07-25 | 2025-10-24 | 2026-01-23 | 2026-05-04 |
| B | 2025-10-24 | 2026-01-23 | 2026-05-04 | 2026-07-30 |
| C | 2026-01-23 | 2026-05-04 | 2026-07-30 | 2026-10-30 |

Mỗi khối bắt đầu sau mốc của khối trước; fit trên train + tune, phân vị trên calib, chấm trên eval; mỗi khối purge theo `label_end_date <= mốc cuối khối` cho h = 2 và 5. Không đọc nhãn sau 2026-10-30.

## Cổng

- **Tập chấm chính:** `scored` = hàng đủ điều kiện (nhãn `ok`, kết thúc trong khối, xác định trước mọi bộ lọc phát) mà `emission_mask` (chính sách live) cho phát và có bản ghi chấm hữu hạn. Bảng theo mask R11 chỉ để đối chiếu.
- **G1:** `verdict(cov2, cov5, d2_hi, d5_hi)` trên `har31`, gộp 31 mã, đúng bằng "Dùng được" (tức độ phủ gộp trong [0,77; 0,83] ở cả hai h **và** cận trên của pinball(har − naive20) < 0 ở cả hai h). "Dùng được, có lưu ý" báo nguyên văn nhưng là FAIL. `d_hi` dùng cùng bootstrap theo fold với G3, nên không so trực tiếp được với R11.
- **G2:** độ phủ gộp theo hàng của `production15` và của `expansion16` (nhánh 31) đều trong [0,75; 0,85] ở h = 2 và 5.
- **G3:** trên cặp cả hai nhánh cùng chấm của `production15`, cận trên (phân vị 97,5) của pinball(har31 − har15) ≤ 0,0002 ở **cả hai** h. Bootstrap: trung bình theo phiên; moving block không vòng tròn **trong từng fold**, khối 20, n = 2000, seed 0; trọng số fold theo số phiên ghép cặp. 0,0002 là mức suy giảm tối đa chủ dự án chọn, **không** được R11 xác thực. Không nới sau khi xem điểm. So với `har15` huấn luyện lại, không phải bundle v1 đang chạy.
- **G4:** `production15`, mỗi h: `both / (both + only15) >= 0.98`.
- **G5:** nhánh 31, mỗi nhóm × h: `emitted / eligible >= 0.98`. Tỷ lệ của nhánh 15 chỉ báo cáo.
- **INVALID** (xét trước): đầu vào không qua kiểm của runner, số đo thiếu hoặc không hữu hạn, hoặc `scored != emitted`.
- **FAIL:** đối soát được nhưng trượt bất kỳ cổng nào → giữ `rangecast-v1`. **PASS** = G1–G5, **chỉ mở Task 9** (xây và kiểm bundle ứng viên), không cho phép chuyển live.
- **Chạy một lần:** lỗi kỹ thuật trước khi có `SCORED`: sửa, ghi vào file này lỗi gì và hash code mới, được chạy lại; không đổi dữ liệu, tham số, luật. Sau `SCORED`: không chạy lại dưới tên R13.

## Hai chỗ lệch spec 2026-11-13 và hai chính sách của R13

| Mục | Nội dung |
|---|---|
| (a) | Spec §7 quyết định 5 không mở rộng số mã; R13 mở rộng lên `pooled31` (không tuyên bố là VN30 chính thức). |
| (b) | Spec §4 train từ 2019 để học đuôi 3/2020 và 2022; R13 cắt đầu vào từ 2021: còn 2022, **cả hai nhánh mất 3/2020**, nên kết quả không nói gì về khả năng chịu một cú sốc tương tự. |
| (c) | G1 chỉ nhận "Dùng được" (spec §5 vẫn cho hiển thị dải khi "có lưu ý"); không đổi định nghĩa `verdict()`. |
| (d) | Cổng chấm trên hàng live sẽ phát, không phải tập `usable` của R11. |

## Hạn chế

- Fit, tune, calib giữ quy tắc hàng của R11: vẫn giữ hàng có bước nhảy trong cửa sổ HAR, dù live không phát hàng như vậy (trên snapshot này chỉ SHB, các bước nhảy đều trong 2021).
- Bootstrap không vòng tròn lấy ngày ở hai đầu mỗi fold ít hơn ngày ở giữa.
- G5 có thể FAIL chỉ vì dữ liệu và quy tắc phát.
- Sáu fold thuộc vùng phát triển đã xem nhiều lần: R13 chỉ là căn cứ **cho thử ứng viên**, không chứng minh v2 đã được kiểm chứng độc lập hay tốt hơn v1 đang chạy.
- Quy tắc mới (nhãn theo từng mã, ngưỡng 90%) làm đổi **hàng train năm 2019** nếu chạy lại R11 trên snapshot `a0674e0c` (ròng −229 ở h=2, −122 ở h=5 mỗi fold; tune/calib/eval không đổi). Báo cáo R11 không bị sửa; tái lập đúng số R11 cần code `f3363d5`. R13 (từ 2021) không có các phiên đó.
- `result.json` không ghi phiên bản pandas/numpy/scikit-learn.

## Chữ ký của chủ dự án

Ý định duyệt nhận ở vòng review 2026-11-25 (**chưa phải chữ ký**, khi đó runner chưa sửa và chưa có hash):

> Đồng ý chạy R13 một lần cho `pooled31`, đối chiếu với nhánh 15 mã huấn luyện lại trên cùng snapshot, lịch và sáu fold; cắt đầu vào từ 2021-01-04. Giữ ngưỡng đóng góp 28/31 và 14/15. G1 chỉ đạt khi verdict là "Dùng được". G2 giữ [0,75; 0,85] cho từng nhóm ở cả hai horizon trên tập dự báo phù hợp với live. G3 yêu cầu hi ≤ 0,0002 ở cả hai horizon, trên các cặp chung, dùng bootstrap không bắc qua fold; nhánh 31 phải giữ ít nhất 98% số hàng hợp lệ mà nhánh 15 phát trên `production15`. Mỗi nhóm × horizon phải phát ít nhất 98% hàng đủ điều kiện. Giữ seam khi fit như R11, nhưng dùng mask phát dự báo của live khi chấm chính. Lỗi đầu vào hoặc artifact không đối soát được là INVALID; vượt ngưỡng đã chốt là FAIL. PASS chỉ cho phép xây và kiểm bundle ứng viên ở Task 9, không cho phép chuyển live.

Cần xác nhận thêm một điểm đoạn trên chưa nói: **G1 dùng cùng bootstrap theo fold với G3.**

- Câu ký của chủ dự án (nguyên văn, "folde" là gõ nhầm "fold"): "Tôi ký luật R13, gồm cả việc G1 dùng bootstrap theo folde"
- Giờ ký: 2026-11-25 11:03:34 (+07), theo mốc giờ của tin nhắn trong phiên làm việc.
