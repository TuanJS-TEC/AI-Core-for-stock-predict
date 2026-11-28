# Đối soát độ phủ VN30 (BẢN TẠM, chưa khóa)

Soạn 2026-11-26. **Danh sách thành phần khớp giữa hai nguồn nhà cung cấp và một nguồn không chính thức, nhưng chưa được xác minh bằng văn bản chính thức của HOSE**, nên không dùng bảng này để tuyên bố độ phủ.

## Nguồn danh sách

| Nguồn | Loại | Kết quả (lấy 2026-11-26) |
|---|---|---|
| `vnstock` `Listing(source="kbs").symbols_by_group("VN30")` | Nhà cung cấp dữ liệu, không kèm ngày hiệu lực | 30 mã, danh sách dưới |
| Như trên, `source="vci"` | Nhà cung cấp dữ liệu, không kèm ngày hiệu lực | Trùng KBS cả 30 mã (chưa biết hai nguồn có chung gốc không) |
| [PR trên GitHub của bên thứ ba](https://github.com/tranngocthang12-gif/TRUNG-T-M-T-I-CH-NH-Financial-Intelligence-Media-Factory/pull/53) | Không chính thức | Trùng cả 30 mã |
| Ba bài báo kỳ 7/2026, ví dụ [Tạp chí Kinh tế Tài chính](https://tapchikinhtetaichinh.vn/hose-cong-bo-danh-muc-vn30-ky-thang-7-2026-bo-sung-mch-va-tcx-161885.html) | Báo chí | Chỉ nêu thay đổi: thêm MCH, TCX; bỏ TPB, PLX; hiệu lực 2026-08-03 |
| [Trang AAS](https://aas.com.vn/ma-co-phieu-vn30/) | Không chính thức | Mâu thuẫn với các nguồn trên; không dùng |

30 mã (KBS = VCI = PR): ACB BID BSR CTG FPT GAS GVR HDB HPG LPB MBB MCH MSN MWG SAB SHB SSB SSI STB TCB TCX VCB VHM VIB VIC VJC VNM VPB VPL VRE.

**Chính thức: chưa có.** API tin của HOSE mở được nhưng trang đầu không có thông báo thành phần VN30; trang chủ hsx.vn chỉ tải khung trống. Bản sao trên GitHub của bản ghi tin HOSE cho thấy:
- Thông báo id 2479382 (khoảng 15/07/2026, hiệu lực 03/08/2026), file đính kèm "15072026 CBTT - Danh muc thanh phan HOSE-Index thang 7.2026.pdf": **đây là file cần lấy**; chưa mở được từ miền chính thức.
- Thông báo id 2460387 (hiệu lực 13/05/2026): bỏ DGC, thêm BSR.
- Chưa tìm thấy thông báo riêng về thành phần VN30 kỳ 10/2026.

## Trạng thái theo danh sách tạm

| Trạng thái | Số mã | Mã |
|---|---|---|
| Có dự báo live (v1) | 15 | ACB FPT GAS HPG MBB MSN MWG SSI STB TCB VCB VIC VNM VPB VRE |
| Trong R13, chờ v2 lên live | 10 | BID CTG GVR HDB SAB SHB SSB VHM VIB VJC |
| Chưa kiểm định | 5 | BSR LPB MCH TCX VPL |

Trong 31 mã train nhưng không thuộc danh sách tạm: BCM BVH NVL PLX POW TPB. Trong danh sách tạm nhưng không hiện trên web: BSR LPB MCH SHB SSB TCX VIB VPL.

## 5 mã chưa kiểm định
File giá trong `data/prices_ext` (đến 2026-11-09, không đồng bộ hằng ngày). Chưa tính số đo mô hình nào.

| Mã | Số phiên | Từ | Bước giá trên 7,2% | Ghi chú |
|---|---|---|---|---|
| LPB | 1457 | 2021-01-04 | 0 (lớn nhất 7,1%) | Đủ lịch sử để đặt phép thử |
| BSR | 1449 | 2021-01-04 | 37, lớn nhất 13,1%, gần nhất 2024-05-22 | Có thể từng ở sàn biên rộng hơn; cần lịch sử sàn theo ngày |
| MCH | 1451 | 2021-01-04 | 13, lớn nhất 14,1%, gần nhất 2025-11-07 | Như trên |
| TCX | 262 | 2025-10-21 | 0 | Lịch sử ngắn: chỉ phủ khoảng 3/6 fold |
| VPL | 375 | 2025-05-13 | 0 | Lịch sử ngắn: không phủ đủ 6 fold |

Hướng làm: giữ bundle 31 mã, mở một phép thử riêng (không phải R14) cho 5 mã này, khóa trước yêu cầu đủ cửa sổ HAR, đủ phiên eval ở hai horizon và đủ khối. Với sáu fold của R13, TCX và VPL sẽ không đủ khối, nên phải ghi **chưa đủ bằng chứng** hoặc đặt giao thức khác trước khi chấm.

**Lưu ý phạm vi:** chấm ngược sáu fold trên danh sách hiện hành chỉ là kiểm tra trên *các mã thuộc rổ hiện hành*, không phải kiểm định *rổ VN30 lịch sử*.
