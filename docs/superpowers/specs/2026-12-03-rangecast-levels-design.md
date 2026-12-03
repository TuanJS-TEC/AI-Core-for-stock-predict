# Thiết kế: mức giá 20% / 50% / 80% cho T+2, T+5 (rangecast)

Ngày: 2026-12-03. Trạng thái: chủ dự án đã duyệt ngày 2026-12-03 ("duyệt thiết kế").

## Ý định

Chủ dự án muốn dự báo dạng: "T+2: dải giá, kèm giá ứng với 20%, 50%, 80%", để thấy xác suất bên trong dải thay vì chỉ hai biên.

Nghĩa của một mức: "20%: X" là có 20% khả năng giá đóng cửa của phiên đích **bằng hoặc thấp hơn** X.

## Mục tiêu, ngoài phạm vi, điều phải tránh

- Mục tiêu: mỗi mã, mỗi phiên, h = 2 và 5, ba mức giá cạnh dải 80% đang có; kiểm trên 6 fold trước khi hiện lên web.
- Ngoài phạm vi: train lại, đổi dải, giá trong phiên (cập nhật dải khi phiên đích đến gần), giao diện web (kế hoạch riêng trong `../StockSenseVN/docs`, sau khi phép kiểm đạt).
- Phải tránh: trình bày mức 50% như giá dự báo hay tín hiệu tăng/giảm; thử nhiều biến thể rồi chọn cái đẹp nhất; viết lại dự báo đã lưu.

## Cách làm

- `z = r / σ̂` trên khối calib (126 phiên mới nhất không dùng để fit, gộp mọi mã). Lấy phân vị 20/50/80 của z.
- Mức giá = `close · exp(z_p · σ̂)`, giữ trong dải 80% của chính dòng đó. Trong cùng một calib, phân vị 20/50/80 luôn nằm giữa 10 và 90, nên việc chặn chỉ có thể xảy ra ở biên độ sàn/trần; nếu xảy ra thì ghi cảnh báo.
- Mức chỉ được gắn cho dòng mà dải tính lại từ `z10`/`z90` của `levels.json` khớp dải đã lưu; dòng của calib khác không có mức, có cảnh báo.
- Giữ nguyên số thực nghiệm, không ép mức 50% bằng giá hiện tại. Ngày 2026-12-03 mức 50% thấp hơn giá đóng cửa 0,3–0,9% (FPT, HPG, VCB): đó là đặc điểm của khối calib, phép kiểm sẽ cho biết nó có lặp lại ngoài calib không.
- Giá mỗi mã khác nhau theo σ̂, nhưng hình dạng phân phối là chung cho mọi mã.

Phép kiểm (R16, chạy một lần, chủ dự án ký luật trước): trên 6 fold, tỉ lệ phiên đóng cửa bằng hoặc dưới mỗi mức phải lệch không quá 3 điểm phần trăm so với 20/50/80%, cả h = 2 và 5. Đây là vùng phát triển đã xem nhiều lần, không phải xác nhận độc lập. Không đạt thì không đẩy sang web.

## Rủi ro đã nhận (rà soát 2026-12-03)

- **Drift của calib.** 126 phiên (~6 tháng) mang theo xu hướng ngắn hạn; giữ `z50 < 0` là ngầm giả định nó còn tiếp diễn. Người dùng thấy 50% thấp hơn giá hiện tại dễ đọc thành "mô hình đoán giảm". Giữ số thực nghiệm; giao diện dùng thanh phân vị và nhãn trung tính "Trung vị lịch sử gần đây".
- **Bù trừ giữa các fold.** Fold tăng và fold giảm có thể triệt tiêu nhau, gộp lại vẫn đạt. Cổng giữ nguyên (gộp); báo cáo in bảng từng fold kèm lợi suất trung bình của fold để thấy độ ổn định. PASS không có nghĩa đúng ở từng giai đoạn thị trường.

## Các cách đã cân nhắc

1. **Phân vị từ z gộp trên calib (đã chọn).** Dùng đúng nguồn đang sinh ra hai biên dải, không đổi mô hình. Mất: hình dạng không riêng theo mã.
2. Mô hình phân phối riêng theo mã/phiên. Cần mô hình và thử nghiệm mới; các thử nghiệm điều kiện theo hướng đến nay không có bằng chứng.
3. Chia dải thành 3 vùng bằng nhau kèm tỉ lệ. Bị bỏ: chủ dự án muốn giá ứng với xác suất, không phải xác suất của vùng cho trước.

## Người dựng tự quyết

Tên module, tên file, dạng file kết quả, tên cột Postgres, cách chia test.
