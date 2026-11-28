# Thiết kế: CI bằng Jenkins cho AI_Core và StockSenseVN

Ngày: 2026-11-28, sửa lần 3 cùng ngày sau hai đợt review chủ dự án gửi.
**Trạng thái: duyệt có điều kiện.**

**Quyết định:** Duyệt hai Jenkinsfile và pilot trên agent cô lập. Chỉ bật polling thường trực sau khi cold build,
kiểm tra fail/cleanup và các test DB bắt buộc đạt nghiệm thu. Chưa cấp secret deploy, chưa đụng production,
chưa xóa `docs/ci/`.

**Điều kiện trước build đầu tiên:** (1) nghiệm thu cô lập mạng của máy ảo; (2) chủ máy xử lý nghi vấn mật khẩu
PostgreSQL thật.

| Thao tác | Quyền |
|---|---|
| Commit local trong phạm vi CI/test/docs, không kèm secret, dữ liệu thật hay cấu hình máy cá nhân | **Đã duyệt** |
| Push `multimodal-decision`, `feature/tuanhm-work` | Duyệt về kỹ thuật sau khi qua điều kiện trên; **còn cần chủ repo xác nhận**. Bản pilot không polling lên trước, commit bật polling chỉ lên sau nghiệm thu pilot |
| Cài KVM, sửa tường lửa bằng `sudo` | **Cần chủ máy duyệt riêng** |
| Push nhánh tạm `ci/fail-check` | Không duyệt, không cần |

**Cỡ việc:** phạm vi sản phẩm nhỏ, nhưng có ba điểm chưa xác minh: agent, dependency của AI_Core, tích hợp DB.

## Ý định

Dùng Jenkins làm CI/CD, sau đó chạy cả hệ thống dưới một tên miền cho **người được mời**. Tài liệu này chỉ gồm CI.

## Mục tiêu, ngoài phạm vi, điều coi là thất bại

- **Mục tiêu:** Jenkins tự build revision mới **mà nó phát hiện** và ghi SHA thật vào log. Nhiều commit giữa hai lần
  poll không bảo đảm mỗi SHA có một build. Build đỏ khi một bước bắt buộc hỏng.
- **Ngoài phạm vi:** triển khai, tên miền, LLM, build pull request, thông báo email/Telegram, kiểm định model.
- **Thất bại:** CI đụng cron, thư mục đang làm việc hay database thật; có mật khẩu trong repo; code người ngoài chạy
  được trên máy; test bắt buộc bị bỏ qua mà build vẫn xanh.
- **"AI_Core xanh" nghĩa là:** code qua các kiểm tra bắt buộc trên môi trường tái lập được. Nó **không** xác nhận chất
  lượng dự báo.

## Hiện trạng đã kiểm (2026-11-28)

| # | Hiện trạng | Hệ quả |
|---|---|---|
| H1 | Jenkins 2.580.3; built-in node 2 executor; chưa có agent; bật đăng nhập, tắt đăng ký, người đã đăng nhập có toàn quyền | Phải thêm agent; mọi tài khoản đều sửa được job |
| H2 | Plugin `git`, `junit`, `workflow-aggregator`, `ssh-slaves` đã cài | Nối agent qua SSH được |
| H3 | CPU có ảo hóa, có `/dev/kvm`; không thấy `virsh`, QEMU, LXD, Incus, Podman, Docker | Agent cô lập cần cài mới bằng sudo |
| H4 | PostgreSQL thật chỉ nghe `127.0.0.1:5432`. Mật khẩu mặc định có trong `.env.example` của repo công khai; **chưa kiểm** database thật có dùng nó không | Tiến trình nào chạy trên chính máy này cũng tới được cổng đó; chỉ tách Unix user là chưa đủ |
| H5 | `apps/api/src/db/pool.js`: thiếu `DATABASE_URL` thì API không dùng database, không dừng | Smoke test phải chứng minh API đang đọc database |
| H6 | `db/seed-demo.js` nạp từ `mocks/market.js` | Đọc đúng giá trị seed chưa phân biệt được database với mock |
| H7 | Trong các route đã quét không có endpoint sức khỏe | Chờ sẵn sàng bằng `GET /api/v1/me` (mong 401), không thêm endpoint |
| H8 | `db/migrate.js` dừng khi thiếu `DATABASE_URL`; ghi `schema_migrations(version, checksum, applied_at)` | So được bảng này giữa hai lần chạy |
| H9 | Fixture PostgreSQL của AI_Core chỉ skip khi thiếu biến; URL sai thì `psycopg.connect` ném lỗi. Fixture chạy `DROP SCHEMA ... CASCADE` | Rủi ro skip im lặng chỉ do quên đặt biến. URL chỉ được trỏ tới database tạm |
| H10 | `requirements/prices.txt` ghim `pandas==3.0.6`, `.venv` đang chạy 2.3.3; `.venv_mmf` dùng chung gói của `.venv` và thêm gói riêng | CI cần file ghim riêng |

Test trên clone sạch, **bằng venv sẵn có**. Đây là mốc đối chiếu, chưa chứng minh pipeline tái lập được.

| Phần | Kết quả |
|---|---|
| StockSenseVN, clone từ GitHub | 229 test đạt, web build được |
| AI_Core nhóm 1 (`.venv`) | 322 đạt, 33 bỏ qua (đều do thiếu biến PostgreSQL), 1 lỗi thiếu dữ liệu |
| AI_Core nhóm 2 (`.venv_mmf`) | 241 đạt, 1 bỏ qua, 20 hỏng và 19 lỗi |

Trong 40 ca hỏng hoặc lỗi, 39 ca báo thiếu tệp trong `data/`. Ca còn lại (`ValueError: No objects to concatenate`)
**phải điều tra trước khi đánh dấu**.

Chưa kiểm: cài venv mới với PyTorch CPU; 33 ca PostgreSQL; migrate và smoke test; mọi thứ dưới user của agent.

## Các hướng

| Hướng | Được | Mất |
|---|---|---|
| **A. Jenkinsfile trong từng repo** (đã chọn) | Có lịch sử, đổi cùng code, sau này thêm CD cùng chỗ | Phải commit, push; file công khai |
| B. Dán script vào giao diện Jenkins | Nhanh, không đưa Jenkinsfile vào repo | Dễ lệch, mỗi lần sửa phải dán lại |
| Tự build mọi nhánh và pull request (loại) | Kiểm được trước khi gộp | Repo công khai: code người ngoài chạy được trên máy |

## Agent CI

- Built-in node về **0 executor**. Một agent nhãn `ci-linux`, **1 executor** (nên hai job không chạy đồng thời).
- Agent không có secret triển khai, không mount thư mục làm việc hay dữ liệu thật, không tới được database thật.
- Quyền push vào hai nhánh được build cũng là quyền đổi lệnh CI chạy: chỉ người được tin, thay đổi `Jenkinsfile`
  phải được xem lại.

**Đã chọn: máy ảo KVM.** Đã cân nhắc container Incus/LXD (nhẹ hơn nhưng chung kernel) và chỉ tách Unix user
(loại: không cô lập mạng, H4). Khởi điểm 4 vCPU, 8 GB RAM, 60 GB đĩa. **Đo RAM và đĩa khi cold build AI_Core rồi mới
chốt**, vì máy ảo dùng chung tài nguyên với LM Studio.

**Đường kết nối (chốt trước khi viết luật tường lửa):** controller mở SSH tới máy ảo.
- Chỉ controller (user `jenkins`) được vào cổng SSH của máy ảo.
- Máy ảo không được chủ động kết nối tới máy thật (gồm PostgreSQL thật, SSH quản trị, Jenkins), mạng nội bộ hay
  Tailscale. Ngoại lệ trên máy thật: DNS và DHCP của mạng ảo.
- Ra ngoài: chỉ DNS và tải source, dependency. (Cách hiểu của người triển khai: TCP 80/443 tới địa chỉ công cộng,
  chặn mọi dải địa chỉ riêng; không lập danh sách IP cho từng CDN.)
- Mạng và cầu mạng **riêng** cho CI (luật áp theo cầu mạng). Kiểm kê LAN, VPN, route nội bộ trước khi chốt luật.
- Trong pilot, máy ảo **khởi động thủ công**, chỉ sau khi xác nhận bảng luật đã nạp; chưa bật autostart.
- Khóa host SSH lấy từ console hoặc đĩa của máy khách (không phải `ssh-keyscan`); credential nối agent ở scope `System`.
- Máy ảo NAT mặc định **vẫn tới được** dịch vụ nghe trên mọi địa chỉ của máy thật, nên các luật trên là bắt buộc.
- User chạy agent không có `sudo`; không mount thư mục máy thật; không nhận credential production.
- Controller giữ 0 executor.
- Kiểm từ chính máy ảo: Jenkins chạy được một job tối giản, và máy ảo **không** kết nối được tới database thật.

## Mật khẩu PostgreSQL thật

Giá trị công khai trong `.env.example` chưa chứng minh database thật đang dùng nó. Chủ máy xác minh qua cấu hình vận
hành, **tách khỏi Jenkins**: không thử đăng nhập từ agent, không đưa giá trị vào log. Nếu trùng thì coi là đã lộ: đổi
mật khẩu, cập nhật các dịch vụ phụ thuộc, kiểm chúng chạy lại. Luật tường lửa không thay cho việc này.

## Dùng chung cho hai pipeline

- Job "Pipeline script from SCM", `Script Path = Jenkinsfile`, cố định một repo và một nhánh:
  `*/multimodal-decision` (AI_Core), `*/feature/tuanhm-work` (StockSenseVN). Không wildcard, không PR discovery,
  không tham số chọn nhánh hay SHA.
- Job `stocksense-backend` cũ: vô hiệu hóa, chưa xóa.
- **Bản pilot không có `triggers`** (xem "Thứ tự và nghiệm thu").
- Log ghi repo, nhánh, SHA, phiên bản runtime, kết quả từng suite. Giữ 20 build; artifact chỉ giữ 5 build.
- Timeout chốt sau khi đo cold build. `TZ=Asia/Ho_Chi_Minh` chỉ dành cho tiến trình test, không quyết định giờ poll.
- Không `|| true` cho lệnh test. JUnit đọc ở phần `post`. Bước test đã chạy mà thiếu XML thì build phải đỏ; hỏng khi
  cài dependency thì báo đúng bước đó. `UNSTABLE` và `ABORTED` không tính là đạt.

### PostgreSQL tạm
- Mỗi build có `PGDATA` và thư mục socket riêng, quyền 700; `listen_addresses=''`;
  `initdb --auth-local=peer --auth-host=reject`, tên role trùng user chạy agent. Driver không dùng được `peer` thì
  dừng và báo, không tự lùi về `trust`.
- `DATABASE_URL` và `STOCKSENSE_TEST_DATABASE_URL` do pipeline đặt tường minh. Thiếu thì dừng. Không đọc `.env`.
- Trước lệnh ghi đầu tiên: hỏi server `current_database()` và `data_directory`, phải đúng database thử và thư mục
  của build.
- Dọn: dừng PostgreSQL và API rồi mới xóa thư mục, bằng `trap`. `post` và `trap` không bảo đảm khi agent mất kết
  nối, nên đầu mỗi build dọn tiến trình và thư mục CI còn sót.

## StockSenseVN (làm trước, để kiểm chứng agent và DB)

`npm ci` → test + JUnit → build web → migrate → smoke test → archive `apps/web/dist` khi mọi bước trước đều qua.

1. **Migrate hai lần trên database trống:** nội dung `schema_migrations` (gồm `applied_at`) sau lần hai phải y hệt sau
   lần một. Việc này chưa kiểm nâng cấp từ schema đang chạy thật.
2. **Smoke test đi qua database:** thiếu `DATABASE_URL` thì dừng **trước khi** khởi động API. Đặt `PRICE_CATCHUP=off`,
   `DNSE_CHART_ENABLED=false`, `LIVE_BOARD_INTERVAL_MS=0`. Nạp `db/seed-demo.js` vào database tạm, rồi ghi **một giá
   trị nhận diện riêng của build** (không có trong mock hay seed). Đăng nhập bằng tài khoản seed, gọi một route sẵn có,
   response phải trả đúng giá trị đó (H5, H6). Giữ kiểm tra log `auth source: postgres`. Không thêm health endpoint.
3. **Cổng 3999:** giữ `127.0.0.1:3999`, kiểm cổng trống trước và dọn tiến trình sau. Thêm executor thì phải cấp cổng
   riêng.
4. **229 test** là mốc rà soát: số test giảm thì phải xem có chủ đích không. `dist` chỉ phục vụ nghiệm thu CI, chưa
   phải gói triển khai.

## AI_Core

1. **Cài sạch trước, ghim sau:** trên agent, venv mới từ `/usr/bin/python3.14`, PyTorch CPU, chạy `pip check` và kiểm
   import rồi mới chạy test. Ghi lại tổ hợp phiên bản cài thành công. **Hai venv** như hai nhóm test hiện nay:
   `requirements/ci.txt` và `requirements/ci-mmf.txt` (`-r ci.txt` cộng gói riêng). Gộp chỉ khi cả hai suite đã qua
   trong một môi trường. Pilot dựng venv mới mỗi build; muốn cache thì đo trước, khóa theo phiên bản Python, nền tảng
   và nội dung file ghim.
2. **Test cần dữ liệu:** marker đã đăng ký `needs_data("<đường dẫn trong data/>")`, chạy với `--strict-markers`. Chỉ
   skip khi thiếu đúng đường dẫn đã khai, ghi đường dẫn trong lý do. Có tệp mà đọc lỗi, sai schema hay rỗng ngoài dự
   kiến thì fail.
3. **PostgreSQL là cổng bắt buộc:** hai tệp `test_stocksense.py` và `test_stocksense_news.py` chạy thành bước riêng
   có báo cáo JUnit riêng. Kiểm cả hai: suite thu thập và chạy được test, và `skipped == 0`; **một ca skip là build
   đỏ**. 33 ca là mốc đối chiếu ở pilot, không phải hằng số trong pipeline.
4. **Không xanh rỗng:** pytest vẫn trả mã 0 khi mọi ca đều skip, nên mỗi suite bắt buộc phải kiểm số ca thật sự chạy
   lớn hơn 0.
5. **Điểm mù do skip:** liệt kê những gì các ca bị skip đang kiểm. Nếu một đường đọc dữ liệu không còn test nào chạy,
   thêm fixture tổng hợp nhỏ cho nó; chưa thấy thì không thêm.
6. **`CLAUDE.md`** ghi ba loại: test bắt buộc đã chạy; test cần dữ liệu được phép skip; kiểm định model không thuộc
   CI v1.

Không đổi mã trong `ai_core/`. Không chạy `ai_core.models.mmf.holdout`, không sửa `docs/reports/mmf_lock.json`.

## Thứ tự và nghiệm thu

StockSenseVN trước: nghiệm thu mạng máy ảo → pilot DB/API → thử build đỏ và dọn dẹp → bật và kiểm polling.
AI_Core theo cùng quy trình, thêm hai điều kiện: cài được dependency từ venv sạch, và suite PostgreSQL không skip.

### Mốc 0: cô lập máy ảo (trước build đầu tiên)
Jenkins chạy được một job tối giản trên agent. Từ máy ảo, không kết nối được `5432`, `8080`, `3000`, SSH của máy thật,
một địa chỉ mạng nội bộ và địa chỉ Tailscale của máy thật; ra được GitHub, npm, PyPI. User agent không có `sudo`,
không có mount từ máy thật. Controller 0 executor. "Không kết nối được" chưa đủ: phải có listener đối chứng đã xác nhận đang mở và bộ đếm của rule drop tăng. Không mở PostgreSQL hay Jenkins thật để làm đối chứng.

### Mốc 1: pilot đạt (chưa có polling)
Bản pilot **không có** khối `triggers`.

| Tình huống | Bằng chứng cần thấy |
|---|---|
| Cold build | Chạy trên agent từ checkout sạch; log có repo, nhánh, SHA, phiên bản runtime, kết quả từng suite; không dùng venv, `.env`, `data/` của người vận hành. AI_Core: ghi thêm đỉnh RAM và đĩa đã dùng |
| Build đỏ | Job `FAILURE`, báo cáo JUnit có ca fail, không archive artifact, tiến trình tạm được dọn |
| DB bắt buộc | Suite PostgreSQL chạy, 0 skip; `schema_migrations` không đổi ở lần hai; smoke test thấy giá trị nhận diện |
| Skip có kiểm soát | Thiếu tệp đã khai → skip có lý do; có tệp hợp lệ → test chạy; tệp hỏng → fail; suite bắt buộc không chạy ca nào → đỏ |
| Dọn dẹp | Sau thành công, fail và abort: không còn PostgreSQL hay API của build |
| Vận hành không đổi | Working tree và crontab vận hành không đổi do CI |

**Cách thử build đỏ:** một job kiểm chứng riêng, tắt polling, không nối CD, chạy trên cùng agent. Checkout đúng SHA
pilot đã duyệt, rồi cố ý làm hỏng một test **chỉ trong workspace của job**, chạy đúng lệnh test và bước xuất JUnit
của pilot. Không commit hay push thay đổi gây lỗi.

### Mốc 2: polling đạt
1. Thêm `pollSCM('H/5 * * * *')` bằng một commit riêng, push.
2. Chạy **Build Now** để Jenkins nạp cấu hình mới.
3. Push một thay đổi hợp lệ tiếp theo; Jenkins tự lên lịch và build đúng SHA đó. Ghi riêng thời gian chờ agent nếu có.

## Việc của chủ dự án, chủ máy, chủ repo

- **Chủ máy:** duyệt và chạy các lệnh `sudo` (cài KVM, tạo máy ảo, luật tường lửa); xác minh mật khẩu PostgreSQL.
- **Chủ repo:** xác nhận trước mỗi đợt push.
- **Trên giao diện Jenkins:** thêm agent, đặt controller 0 executor, tạo job, vô hiệu hóa job cũ.

## Nối sang CD (mỗi phần có thiết kế riêng)

1. **CI:** theo "Thứ tự và nghiệm thu" ở trên.
2. **Staging triển khai tay:** hợp đồng giữa hai repo (bản StockSenseVN nào đọc được schema nào của AI_Core); runbook
   cấu hình, migration, kiểm tra sau deploy, rollback.
3. **CD có phê duyệt:** job deploy riêng, chỉ nhận artifact đã qua CI từ revision được phép phát hành, không build
   lại từ đầu nhánh; mỗi release ghi cặp phiên bản hai repo và phiên bản dữ liệu/model nếu có; job CI không có quyền
   deploy.
4. **Tên miền cho người được mời:** Jenkins không nằm trong phần mở ra ngoài; mở sau khi nghiệm thu HTTPS và kiểm
   soát truy cập.
5. **LLM trong chat:** thiết kế riêng đã có.

## Để người triển khai tự quyết

Cách viết marker và `conftest.py`; cách kiểm số ca đã chạy; tên stage và job; giá trị mốc của smoke test.
