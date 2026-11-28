-- ĐỀ XUẤT cho nhóm web, CHƯA áp vào database thật. Mới chạy trên Postgres tạm (2026-11-25).
-- Nên đi vào StockSenseVN dưới dạng migration của họ (kế tiếp 025). File này không sửa index_memberships.
BEGIN;
-- 8 mã đã có trong bảng, đang là mã chỉ hiển thị
UPDATE symbols SET analysis_enabled = true, updated_at = now()
WHERE symbol IN ('BID', 'CTG', 'GVR', 'HDB', 'PLX', 'SAB', 'VHM', 'VJC');
-- 8 mã chưa có. Tên NVL, POW lấy từ AI_Core config/companies.csv. 6 tên còn lại đang để bằng mã:
-- NHÓM WEB PHẢI ĐIỀN name (và industry của cả 8) trước khi dùng thật.
INSERT INTO symbols (symbol, name, exchange, currency, is_enabled, analysis_enabled) VALUES
  ('BCM', 'BCM', 'HOSE', 'VND', true, true),
  ('BVH', 'BVH', 'HOSE', 'VND', true, true),
  ('NVL', 'Công ty Cổ phần Tập đoàn Đầu tư Địa ốc No Va', 'HOSE', 'VND', true, true),
  ('POW', 'Tổng Công ty Điện lực Dầu khí Việt Nam - CTCP', 'HOSE', 'VND', true, true),
  ('SHB', 'SHB', 'HOSE', 'VND', true, true),
  ('SSB', 'SSB', 'HOSE', 'VND', true, true),
  ('TPB', 'TPB', 'HOSE', 'VND', true, true),
  ('VIB', 'VIB', 'HOSE', 'VND', true, true)
ON CONFLICT (symbol) DO NOTHING;
COMMIT;
