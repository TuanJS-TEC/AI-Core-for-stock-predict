# R14: rangecast 31 mã cho 7 mã khách

Chạy một lần, 2026-11-26 08:10:04 UTC (15:10 +07), sau khi chủ dự án ký bản 3 lúc 15:09. Kết quả gốc: `data/rangecast/web30/runs/20261126T081004Z-28e6ad87/result.json` (file `SCORED` chặn lượt sau). Luật: `rangecast_guests_preregistration.md`. Đây là kết quả trên vùng phát triển, không phải xác nhận độc lập.

**Không nhóm nào PASS. Không mở shadow cho mã khách; `RANGE_GUESTS` giữ rỗng.**

## Đính chính R14 (2026-11-26, theo yêu cầu của chủ dự án)

| Nhóm | Kết luận chính thức | Bộ chấm đã trả (giữ nguyên trong `result.json`) |
|---|---|---|
| `hose4` | **FAIL** ở K2, h = 2 | FAIL |
| `hnx3` | **KHÔNG CÓ KẾT LUẬN**: phép chấm đã khóa không được thực hiện (nhãn dùng sai ngưỡng) | FAIL ở K1 |

- Mọi số đo của `hnx3` (gộp và theo mã) **bị rút lại**: không dùng làm kết quả, kể cả làm tham chiếu trước chuyển sàn. Các bảng bên dưới giữ để truy vết.
- Đính chính không đổi `result.json`, `SCORED`, luật đã ký hay quyết định phục vụ: 7 mã khách vẫn không có dự báo. R14 không được chạy lại.
- **Đối soát theo khóa `(symbol, as_of_session, fold, h)`** (không tính số đo mô hình): quy tắc cũ dựng lại đúng 4839 khóa của lượt chạy thật. Trong 169 khóa bị gắn `seam` (đều ở IDC, PVS, SHS): **159 bị loại sai** (h=2: 53; h=5: 106; cả 159 được `emission_mask` cho phát), **10 vẫn bị loại** vì nhãn vượt cuối fold (h=2: 2; h=5: 8). Không khóa nào đang đủ điều kiện bị mất sau khi vá. Đây là hàng bị loại khỏi **phép chấm**, không phải dự báo live bị mất. Mọi chỗ ghi "169 hàng bị loại" cần hiểu theo đối soát này.
- Test theo khóa: bước ±8%, 10,19% và ±10,21%, ở h=2 và 5, và nhãn vượt cuối fold; đưa ngưỡng nhãn về mặc định thì 9 test fail. So code phát hành R13 với bản vá trên snapshot R13: đặc trưng, nhãn, `emission_mask` và mô hình train của 31 mã host giống hệt. Bản vá này tách khỏi patch phát hành R13 (lấy từ `AI_Core-r13`, không bị sửa).
- **Đã vá** (worktree `AI_Core-web30`, chưa commit): `ret_band_of(symbol)` là nguồn duy nhất của ngưỡng cho cả nhãn (`targets`) và `emission_mask`. Test hồi quy: `test_labels_and_emission_flag_the_same_steps`, `test_a_legal_hnx_step_costs_no_eligible_row` (đã thấy fail trước khi vá). Nhãn của 31 mã host giống hệt quy tắc cũ; dự báo trùng 62/62 dòng shadow. Trên snapshot R14, số hàng bị loại vì `seam` ở mã khách còn 0 (chỉ đếm, không tính số đo).
- Code đã dùng để chấm vẫn ở `data/rangecast/web30/lock/r14_code.patch`; code sau vá có hash khác.
- `sync.py` vẫn dùng 7,2% cho mọi mã; vẫn là điều kiện trước khi phát mã HNX live.

## Phép thử khách tiếp theo: chọn mục tiêu trước

Chưa mở phép thử nào. Ba mục tiêu dưới đây cần giao thức riêng; **PASS của mục tiêu này không dùng cho mục tiêu khác**.

| Mục tiêu | Dữ liệu | Kết quả được phép nói |
|---|---|---|
| A. Chẩn đoán lỗi lịch sử: `hnx3` ra sao nếu chấm đúng ngưỡng | Chính dữ liệu đã xem | Chỉ là chẩn đoán; không có PASS, không mở shadow |
| B. Mở rộng web sau chuyển sàn | Chế độ HOSE, dự báo lưu trước khi có nhãn; cần quy tắc sàn theo ngày | Mở shadow cho mã được thử, nếu đạt luật riêng |
| C. Lấp mã còn thiếu của VN30 | Mã thiếu theo danh mục HOSE chính thức có ngày hiệu lực | Độ phủ VN30 của đúng danh mục đó |

| Nhóm | Bộ chấm trả | Cổng trượt | Ghi chú |
|---|---|---|---|
| `hose4` | FAIL | K2 (ở h = 2) | hợp lệ |
| `hnx3` | FAIL | K1 (ở h = 2) | **phép chấm không đúng luật đã khóa, xem "Lỗi của bộ chấm"** |

## Số gộp

| Nhóm | h | Hàng (đủ điều kiện = phát = chấm) | Độ phủ | Dưới / trên dải | Rộng (%) | Pinball − naive20: trung bình [cận dưới; cận trên] |
|---|---|---|---|---|---|---|
| hose4 | 2 | 1464 | 0,7739 | 0,1332 / 0,0929 | 6,79 | −0,000310 [−0,000404; **+0,000044**] |
| hose4 | 5 | 1392 | 0,7608 | 0,1501 / 0,0891 | 10,56 | −0,000693 [−0,000773; −0,000061] |
| hnx3 (chịu lỗi) | 2 | 1045 | **0,8536** | 0,0794 / 0,0670 | 8,26 | −0,000573 [−0,000648; −0,000114] |
| hnx3 (chịu lỗi) | 5 | 938 | 0,8433 | 0,0757 / 0,0810 | 12,89 | −0,001108 [−0,001484; −0,000619] |

- `hose4`: K1 đạt, K3 đạt (phát 100%). K2 trượt vì cận trên ở h = 2 lớn hơn 0: **chưa chứng minh hơn `naive20`** ở T+2, dù trung bình thấp hơn.
- Số điểm bắt đầu khối ít nhất trong một fold: hose4 42 (h=2), 39 (h=5); hnx3 21, 15. Đủ mức tối thiểu 2.

## Theo mã (không phải cổng)

| Mã | Độ phủ h=2 | Độ phủ h=5 |
|---|---|---|
| DGC | 0,740 | 0,741 |
| KDH | 0,814 | 0,790 |
| PNJ | 0,730 | 0,684 |
| REE | 0,811 | 0,828 |
| IDC (chịu lỗi) | 0,834 | 0,822 |
| PVS (chịu lỗi) | 0,861 | 0,853 |
| SHS (chịu lỗi) | 0,866 | 0,857 |

PNJ và DGC dưới 0,75 ở cả hai horizon; phần lớn lệch của PNJ là giá thực rơi **dưới** dải (18,9% ở h=2, 22,7% ở h=5, so với mức nhắm 10%). Không chọn KDH, REE ra phục vụ: luật cấm chọn mã đẹp từ nhóm FAIL.

## Lỗi của bộ chấm (phát hiện sau khi chấm)

- Luật ghi HNX dùng ngưỡng bước giá 10,2%. Code chỉ áp ở `emission_mask`. `rangecast.targets` gọi `make_mag_labels` với ngưỡng mặc định 7,2% cho mọi mã, nên hàng HNX có một phiên biến động hợp lệ 7,2–10,2% trong cửa sổ nhãn bị gắn `seam` và **không đủ điều kiện**.
- Số hàng bị loại: h=2: IDC 10, PVS 21, SHS 24 (55); h=5: IDC 17, PVS 41, SHS 56 (114). Trong khoảng chấm không có bước nào của ba mã vượt 10,2%.
- Hàng bị loại là những hàng chứa biến động lớn, nên số của `hnx3` lệch có hệ thống. Có thể dự đoán độ phủ bị đẩy lên, nhưng **chưa tính** số đúng và không biết kết quả theo luật sẽ ra sao.
- `hose4` không bị: không hàng nào bị loại vì `seam`, biến động lớn nhất của bốn mã là 7,0%. Mô hình, phân vị và `naive20` đều fit trên 31 mã host, không đổi.
- Test không bắt được vì không có test nào kiểm số hàng đủ điều kiện của mã HNX có bước 7,2–10,2%.
- Đề xuất ghi nhận: **`hnx3` không có kết luận** và không dùng số trên làm tham chiếu trước chuyển sàn. Giữ nguyên `result.json`; không chạy lại dưới tên R14. Muốn kiểm lại HNX phải sửa ngưỡng nhãn theo sàn và đăng ký phép thử mới, ghi rõ dữ liệu này đã bị xem. Chủ dự án quyết cách ghi nhận.

## Hệ quả cho web

- 7 mã khách (DGC IDC KDH PNJ PVS REE SHS) **không có dự báo**.
- 23 mã còn lại của web: 15 đang chạy (v1), 8 chờ v2 (R13; shadow đang chạy, chuyển live cần duyệt riêng).
- Live, crontab, `data/prices`, worktree `AI_Core-r13` không bị sửa.
