# Jenkins CI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Jenkins build và test StockSenseVN rồi AI_Core trên một máy ảo cô lập, đỏ khi bước bắt buộc hỏng, rồi tự build revision mới nó phát hiện.

**Architecture:** Controller Jenkins trên máy thật (0 executor) mở SSH tới agent `ci-linux` trong máy ảo KVM; tường lửa nftables trên máy thật chặn máy ảo tới máy thật và mạng riêng. Mỗi repo có `Jenkinsfile` mỏng, lệnh thật nằm trong `ci/` để chạy thử được tại máy và dùng lại trong job thử build đỏ.

**Tech Stack:** Jenkins 2.580.3, libvirt/KVM, nftables, Ubuntu 26.04, Node 22, Python 3.14, PostgreSQL 18, vitest, pytest. Không thêm plugin Jenkins.

**Spec:** `docs/superpowers/specs/2026-11-28-jenkins-ci-design.md` (repo AI_Core). Đọc cả hai trước khi làm.

**Ai làm:** **[Chủ máy]** = lệnh `sudo` hoặc việc trên máy, cần duyệt riêng. **[UI]** = thao tác trên giao diện Jenkins. **[Chủ repo]** = xác nhận push. Còn lại do người triển khai.

**Thứ tự:** Task 1→3 dựng máy ảo; 4→5 chuẩn bị StockSenseVN; 6→7 nghiệm thu StockSenseVN; 8→10 AI_Core. Task 4, 5, 8 không cần máy ảo, làm được trong lúc chờ chủ máy.

## Global Constraints

- Commit local: được, chỉ file CI/test/docs; không secret, dữ liệu thật hay cấu hình máy cá nhân. Script máy ảo, tường lửa, khóa SSH, địa chỉ mạng thật nằm ở `~/ci-vm/`, **ngoài mọi repo** (repo công khai).
- **Không push** nếu chưa có xác nhận của chủ repo cho đúng đợt đó. Không push `ci/fail-check`.
- **Không chạy `sudo`** nếu chủ máy chưa duyệt đúng bước đó.
- Chưa cấp secret deploy, không đụng production, không xóa `docs/ci/`. Không thêm các file chưa track có sẵn vào commit.
- Không sửa gì trong thư mục làm việc `../StockSenseVN`; làm ở worktree `../StockSenseVN-ci`.
- Không đổi mã trong `ai_core/`. Không chạy `ai_core.models.mmf.holdout`, không sửa `docs/reports/mmf_lock.json`. Không đụng worktree `AI_Core-r13`.
- Không `|| true` cho lệnh test. `UNSTABLE`, `ABORTED` không tính là đạt.
- Bản pilot **không có** khối `triggers`.
- Máy ảo: 4 vCPU, 8 GB RAM, 60 GB đĩa; agent 1 executor, nhãn `ci-linux`; user `ci` không có `sudo`; không mount thư mục máy thật.
- Cả hai pipeline: `agent { label 'ci-linux' }`, `skipDefaultCheckout()`, `deleteDir()` rồi `checkout scm`, `disableConcurrentBuilds()`, `buildDiscarder(logRotator(numToKeepStr: '20', artifactNumToKeepStr: '5'))`, `TZ=Asia/Ho_Chi_Minh`, `CI=true`; log in URL repo, nhánh, `git rev-parse HEAD`, phiên bản runtime.

## Review Focus

1. PostgreSQL hoặc API còn sót do build bị abort hay mất agent → build sau tự dọn rồi chạy được (Task 4, bước 3).
2. `DATABASE_URL` thiếu hoặc rỗng → smoke test dừng trước khi API khởi động, không lùi về mock (Task 4, bước 4).
3. Máy ảo đi vòng qua IPv6 link-local của cầu mạng ảo → vẫn bị chặn (Task 3, bước 3).
4. Máy thật khởi động lại → luật tường lửa có trước khi máy ảo chạy; nạp luật lỗi thì libvirt không khởi động (Task 2, bước 6).
5. Tệp khai trong `needs_data` tồn tại nhưng rỗng hoặc hỏng → test **fail**, không skip; `needs_data()` không có đường dẫn → lỗi (Task 8, bước 1).

## File Structure

| Nơi | Tệp | Trách nhiệm |
|---|---|---|
| `~/ci-vm/` (không commit) | `ci-isolation.nft`, `ci-isolation.service`, `user-data`, `meta-data` | Tường lửa và máy ảo |
| StockSenseVN | `ci/pg.sh` | Vòng đời PostgreSQL tạm, dọn phần sót |
| StockSenseVN | `ci/smoke.sh` | Migrate hai lần, smoke test API |
| StockSenseVN | `Jenkinsfile` | Thứ tự stage |
| AI_Core | `tests/conftest.py`, `tests/test_needs_data.py` | Marker `needs_data` và test của nó |
| AI_Core | `ci/check_junit.py`, `tests/test_ci_check_junit.py` | Cổng chống xanh rỗng |
| AI_Core | `ci/pg.sh`, `ci/test.sh` | PostgreSQL tạm; ba suite `pg`, `base`, `mmf` |
| AI_Core | `requirements/ci.txt`, `requirements/ci-mmf.txt`, `Jenkinsfile`, `CLAUDE.md` | Môi trường, pipeline, tài liệu |

---

### Task 1: [Chủ máy] Xác minh mật khẩu PostgreSQL thật

Điều kiện của spec trước build đầu tiên. Làm tách khỏi Jenkins và máy ảo.

- [ ] **Step 1: So cấu hình vận hành với giá trị công khai, không in giá trị.** Chạy ở thư mục `AI_Core`:

```bash
python3 - <<'EOF'
import re
from pathlib import Path
from urllib.parse import urlsplit, unquote
def values(path):
    for line in Path(path).read_text().splitlines():
        m = re.match(r"([A-Z_]+)=(.*)", line)
        if not m: continue
        key, val = m[1], m[2].strip().strip("\"'")
        if key == "POSTGRES_PASSWORD": yield key, val
        elif key.endswith("DATABASE_URL"): yield key, unquote(urlsplit(val).password or "")
public = {v for _, v in values("../StockSenseVN/.env.example") if v}
for f in ["../StockSenseVN/.env", ".env"]:
    for key, val in values(f):
        print(f, key, "TRÙNG" if val in public else "KHÁC" if val else "KHÔNG CÓ MẬT KHẨU")
EOF
```

Expected: mỗi dòng chỉ có tên tệp, tên khóa và `TRÙNG`/`KHÁC`. Nếu cấu hình vận hành nằm ở nơi khác (biến môi trường của lệnh khởi động), kiểm cả nơi đó.

- [ ] **Step 2: Nếu có dòng `TRÙNG`, coi mật khẩu đã lộ.** `sudo -u postgres psql` rồi `\password <role>` (không nằm trong lịch sử shell); cập nhật mọi `.env` ở trên; khởi động lại dịch vụ phụ thuộc.
- [ ] **Step 3: Kiểm chạy lại.** Step 1 cho toàn `KHÁC`. API đọc được database; chạy `.venv/bin/python -m ai_core.fusion.stocksense_news` (mã thoát 0); dòng kế tiếp trong `logs/live.log` không có lỗi xác thực. Ghi ngày và kết quả (không ghi giá trị) vào báo cáo nghiệm thu.

---

### Task 2: [Chủ máy] Cài KVM, tường lửa, tạo máy ảo

**Files:** Create `~/ci-vm/{ci-isolation.nft,ci-isolation.service,user-data,meta-data}` (ngoài repo).

**Interfaces:** Produces: máy ảo `ci-agent`, IP cố định `192.168.122.50`, user `ci`, SSH chỉ bằng khóa.

- [ ] **Step 1: Ghi hiện trạng mạng để quay lại được.** `sudo nft list ruleset > ~/ci-vm/ruleset-before.nft; sudo ufw status verbose`. Nếu `ufw` đang bật, kiểm ở step 4 rằng DHCP/DNS và forward từ `virbr0` không bị nó chặn.
- [ ] **Step 2: Viết `~/ci-vm/ci-isolation.nft`.**

```nft
table inet ci_isolation
delete table inet ci_isolation
table inet ci_isolation {
  chain in {
    type filter hook input priority -10; policy accept;
    iifname "virbr0" ct state established,related accept
    iifname "virbr0" meta nfproto ipv4 udp dport { 53, 67 } accept
    iifname "virbr0" meta nfproto ipv4 tcp dport 53 accept
    iifname "virbr0" drop
  }
  chain fwd {
    type filter hook forward priority -10; policy accept;
    iifname "virbr0" ct state established,related accept
    iifname "virbr0" meta nfproto ipv6 drop
    iifname "virbr0" ip daddr { 0.0.0.0/8, 10.0.0.0/8, 100.64.0.0/10, 127.0.0.0/8, 169.254.0.0/16, 172.16.0.0/12, 192.168.0.0/16, 224.0.0.0/4, 240.0.0.0/4 } drop
    iifname "virbr0" tcp dport { 80, 443 } accept
    iifname "virbr0" drop
  }
  chain out {
    type filter hook output priority -10; policy accept;
    oifname "virbr0" ip daddr 192.168.122.50 tcp dport 22 ct state new meta skuid != "jenkins" drop
  }
}
```

`drop` ở một chain là quyết định cuối, nên luật của libvirt không mở lại được. Dùng service riêng; **không** bật `nftables.service` vì `/etc/nftables.conf` mặc định có `flush ruleset`, sẽ xóa luật của Tailscale và các dịch vụ khác.

- [ ] **Step 3: Viết `ci-isolation.service`** (`Type=oneshot`, `RemainAfterExit=yes`, `ExecStart=/usr/sbin/nft -f /etc/ci-isolation.nft`, `Before=libvirtd.service`, `WantedBy=multi-user.target`) và drop-in `/etc/systemd/system/libvirtd.service.d/ci-isolation.conf` có `Requires=ci-isolation.service` và `After=ci-isolation.service`.
- [ ] **Step 4: Bật luật rồi cài ảo hóa.** Chép hai tệp vào `/etc/ci-isolation.nft`, `/etc/systemd/system/`; `sudo systemctl daemon-reload && sudo systemctl enable --now ci-isolation`; `sudo apt-get install qemu-system-x86 libvirt-daemon-system virtinst cloud-image-utils`; `sudo virsh net-start default; sudo virsh net-autostart default`. Expected: `sudo nft list table inet ci_isolation` ra ba chain.
- [ ] **Step 5: Tạo máy ảo.**
  - Tải ảnh cloud Ubuntu 26.04 (resolute) amd64 và `SHA256SUMS`, `SHA256SUMS.gpg` từ `cloud-images.ubuntu.com` vào thư mục mới, rỗng; kiểm chữ ký và checksum, sai thì dừng. URL cụ thể chưa được kiểm khi viết plan.
  - `ssh-keygen -t ed25519 -N '' -f ~/ci-vm/agent_ed25519`.
  - `user-data`: một user `ci` (`sudo: false`, `lock_passwd: true`, khóa công khai ở trên), `ssh_pwauth: false`, gói `openjdk-21-jre-headless git nodejs npm postgresql-18 python3.14-venv python3-pip curl`, `runcmd: [systemctl disable --now postgresql]`.
  - MAC cố định + `virsh net-update default add ip-dhcp-host` cho `192.168.122.50`.
  - `virt-install --name ci-agent --vcpus 4 --memory 8192 --disk` (qcow2 60 GB từ ảnh trên) `--import --cloud-init user-data=...,meta-data=... --network network=default,mac=... --os-variant` (giá trị gần nhất của `virt-install --osinfo list`) `--noautoconsole`; **không** `--filesystem`. `sudo virsh autostart ci-agent`.
  - Expected: sau khi cloud-init xong, `sudo -u jenkins ssh -i <khóa> ci@192.168.122.50 'java -version && node --version && /usr/lib/postgresql/18/bin/initdb --version'` chạy được. `<khóa>` là bản sao tạm do `jenkins` sở hữu (`install -o jenkins -m 600` vào `mktemp -d`), xóa ngay sau khi thử.
- [ ] **Step 6: Khởi động lại máy thật** (chủ máy chọn giờ ngoài 15:00–16:30 vì cron). Expected: `systemctl is-active ci-isolation libvirtd` đều `active`; bảng `ci_isolation` có đủ; `ci-agent` đang chạy. Thêm kiểm: đổi tạm tệp luật thành sai cú pháp, `systemctl restart ci-isolation` phải lỗi và `libvirtd` không khởi động mới được; khôi phục tệp.

**Quay lại:** `virsh destroy/undefine ci-agent --remove-all-storage`, `systemctl disable --now ci-isolation`, `nft delete table inet ci_isolation`, xóa drop-in.

---

### Task 3: Nối agent và nghiệm thu Mốc 0

- [ ] **Step 1: [UI] Thêm agent.** Manage Jenkins → Nodes → New Node `ci-agent`: Permanent, 1 executor, label `ci-linux`, "Only build jobs with label expressions matching this node", remote root `/home/ci/agent`, Launch via SSH, host `192.168.122.50`, credential "SSH Username with private key" user `ci` (dán khóa riêng, sau đó `shred` mọi bản sao ngoài Jenkins), Host Key Verification "Manually provided key" lấy bằng `sudo -u jenkins ssh-keyscan -t ed25519 192.168.122.50`.
- [ ] **Step 2: [UI] Built-in node: Number of executors = 0.**
- [ ] **Step 3: [UI] Job tối giản `ci-isolation-check`** (Pipeline script, không SCM, không trigger), một stage trên `ci-linux`. Địa chỉ thật của máy thật điền trong job, không commit. Script `#!/bin/bash` + `set -eu` với:

```bash
fail() { echo "LỖI: $1"; exit 1; }
blocked() { if timeout 5 bash -c "</dev/tcp/$1/$2" 2>/dev/null; then fail "tới được $1:$2"; fi; echo "chặn đúng $1:$2"; }
reach() { timeout 15 bash -c "</dev/tcp/$1/$2" || fail "không ra được $1:$2"; }
for h in github.com registry.npmjs.org pypi.org files.pythonhosted.org download.pytorch.org; do reach $h 443; done
for p in 22 5432 8080 3000 9090; do blocked 192.168.122.1 $p; blocked "$HOST_LAN_IP" $p; blocked "$HOST_TS_IP" $p; done
blocked "$LAN_GATEWAY" 80; blocked "$LAN_GATEWAY" 53
# IPv6 link-local (HOST_LL6 = địa chỉ fe80:: của virbr0). Lỗi phân giải hay lỗi khác ngoài timeout/refused phải đỏ.
IF=$(ip -o -4 route show default | awk '{print $5}')
python3 - "$HOST_LL6" "$IF" <<'PY'
import socket, sys
for port in (22, 8080):
    s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM); s.settimeout(5)
    try:
        s.connect((sys.argv[1], port, 0, socket.if_nametoindex(sys.argv[2])))
    except (TimeoutError, ConnectionRefusedError):
        print("chặn đúng IPv6", port)
    else:
        sys.exit(f"LỖI: tới được IPv6 cổng {port}")
PY
if sudo -n true 2>/dev/null; then fail "user agent có sudo"; fi
if grep -E ' (9p|virtiofs|nfs4?|cifs) ' /proc/mounts; then fail "có mount từ ngoài"; fi
if [ -e /home/administrator ]; then fail "thấy /home/administrator"; fi
```

- [ ] **Step 4: Chứng minh phép kiểm có nghĩa.** Từ máy thật: `192.168.122.1` cổng `22` và `8080` **mở** (`timeout 5 bash -c '</dev/tcp/192.168.122.1/8080'` thoát 0), nên "chặn đúng" từ máy ảo là do tường lửa. Cổng `5432` chỉ nghe loopback nên bị chặn sẵn; ghi rõ như vậy.
- [ ] **Step 5: Chạy job.** Expected: `SUCCESS`, chạy trên `ci-agent`. Lưu console log. **Chưa đạt thì không chạy build nào khác.**

---

### Task 4: StockSenseVN: PostgreSQL tạm và smoke test

**Files:** Create `ci/pg.sh`, `ci/smoke.sh` trong worktree `../StockSenseVN-ci`.

**Interfaces:** Produces: `bash ci/smoke.sh` (chạy sau `npm ci`, từ gốc repo; thoát 0 = đạt). `ci/pg.sh` để `source`: `ci_cleanup_stale` ; `ci_pg_start` (đặt `CI_PG_DIR`, `DATABASE_URL`) ; `ci_pg_stop`.

- [ ] **Step 1: Tạo worktree.** `git -C ../StockSenseVN worktree add ../StockSenseVN-ci -b ci-jenkins origin/feature/tuanhm-work`; ghi lại `git -C ../StockSenseVN status --short` để so ở cuối. `npm ci && npm test` → Expected: 229 test đạt.
- [ ] **Step 2: Viết `ci/pg.sh` và `ci/smoke.sh`.** Lấy khung từ `AI_Core/docs/ci/StockSenseVN-backend.Jenkinsfile`, đổi các điểm sau.
  - `ci_pg_start`: `CI_PG_DIR=$(mktemp -d /tmp/ci-pg.XXXXXX)` (quyền 700, đường dẫn socket ngắn); `initdb --auth-local=peer --auth-host=reject --encoding=UTF8 --locale=C.UTF-8` với `-U "$(id -un)"`; `-o "-k $CI_PG_DIR -c listen_addresses=''"`; database `ci_test`; `DATABASE_URL="postgresql://$(id -un)@localhost/ci_test?host=$CI_PG_DIR"`. Peer không chạy được thì thoát lỗi, không lùi về `trust`.
  - Trước lệnh ghi đầu tiên: `psql "$DATABASE_URL" -Atc "select current_database(), current_setting('data_directory')"` phải bằng đúng `ci_test|$CI_PG_DIR/data`.
  - `ci_pg_stop`: `pg_ctl -m immediate stop` rồi mới `rm -rf -- "${CI_PG_DIR:?}"`.
  - `ci_cleanup_stale`: với mỗi `/tmp/ci-pg.*` **thuộc user đang chạy**: kill PID trong `api.pid` (chỉ khi `/proc/<pid>/cmdline` chứa `apps/api/src/server.js`), `pg_ctl stop`, xóa. In từng thư mục đã dọn.
  - `smoke.sh`: `set -euo pipefail`; gọi `ci_cleanup_stale` trước tiên, rồi kiểm cổng 3999 trống; `trap` trên `EXIT` dừng API rồi `ci_pg_stop`; ghi `api.pid` vào `CI_PG_DIR`.
  - Migrate: `node db/migrate.js`; chụp `psql -Atc 'select version,checksum,applied_at from schema_migrations order by version'`; migrate lần hai; chụp lại; `diff` phải rỗng và bản chụp không rỗng.
  - Seed `node db/seed-demo.js`, rồi `SENTINEL="CI-${BUILD_NUMBER:-local}-$(od -An -N4 -tx4 /dev/urandom | tr -d ' ')"`, `update symbols set name=:'s' where symbol='FPT'` (đúng 1 dòng), và `! grep -rqF "$SENTINEL" mocks db`.
  - Khởi động API qua hàm `start_api`: dòng đầu `: "${DATABASE_URL:?thiếu DATABASE_URL, không khởi động API}"`; biến `API_HOST=127.0.0.1 API_PORT=3999 PRICE_CATCHUP=off LIVE_BOARD_INTERVAL_MS=0 DNSE_CHART_ENABLED=false`.
  - Chờ `GET /api/v1/me` trả 401; log phải có `auth source: postgres`.
  - `POST /api/v1/auth/login` `{"email":"retail@stocksense.vn","password":"retail12345678"}` với cookie jar trong `CI_PG_DIR` → 200 (tài khoản demo, chỉ tồn tại trong database tạm). `GET /api/v1/symbols?q=FPT` kèm cookie; dùng `node -e` kiểm phần tử có `symbol==="FPT"` trong `data.items` (xác nhận tên khóa theo hàm `envelope`) có `name === SENTINEL`.
- [ ] **Step 3: Chạy đạt và thử phần sót.** `bash ci/smoke.sh` → Expected: `--- Đạt`; `pgrep -af "ci-pg\.|server.js"` rỗng, không còn `/tmp/ci-pg.*`. Rồi chạy lại, `kill -9` tiến trình bash của script khi API đã lên (để `trap` không chạy), chạy `bash ci/smoke.sh` lần nữa → Expected: in dòng đã dọn thư mục sót và `--- Đạt`.
- [ ] **Step 4: Thử các đường hỏng** (sửa tạm, khôi phục sau mỗi lần). Mỗi trường hợp phải thoát khác 0 và dọn sạch: (a) `DATABASE_URL=` ngay trước `start_api` → dừng với thông báo thiếu, không có log API; (b) bỏ câu `update` sentinel → lỗi ở bước so tên; (c) thêm một migration tạm có SQL sai.
- [ ] **Step 5: Commit** `ci/pg.sh ci/smoke.sh` trên `ci-jenkins`: `ci: temporary PostgreSQL and API smoke test`.

---

### Task 5: StockSenseVN: Jenkinsfile pilot

**Files:** Create `Jenkinsfile`.

**Interfaces:** Consumes: `bash ci/smoke.sh`.

- [ ] **Step 1: Viết `Jenkinsfile`** theo Global Constraints, timeout tạm 20 phút, **không có `triggers`**. Stage: `Lấy code` (`deleteDir()`, `checkout scm`, in URL, nhánh, SHA, `node --version`, `psql --version`) → `Cài thư viện` (`npm ci`) → `Test` (`npx vitest run --reporter=default --reporter=junit --outputFile.junit=reports/junit.xml`; `post { always { junit testResults: 'reports/junit.xml', allowEmptyResults: false } }`) → `Build web` (`npm run build:web`) → `Migrate và smoke test` (`bash ci/smoke.sh`). `archiveArtifacts 'apps/web/dist/**'` đặt trong `post { success { ... } }` của pipeline.
- [ ] **Step 2: Chạy đúng các lệnh `sh` tại worktree.** Expected: 229 test đạt, có `reports/junit.xml`, build web được, smoke đạt. `grep -c triggers Jenkinsfile` → 0.
- [ ] **Step 3: Commit:** `ci: Jenkins pilot pipeline (no polling)`.

---

### Task 6: StockSenseVN: nghiệm thu Mốc 1

- [ ] **Step 1: [Chủ repo] Xin xác nhận push.** Chỉ khi Task 1 và 3 đã đạt. Đưa `git log origin/feature/tuanhm-work..ci-jenkins --stat`. Được đồng ý: `git push origin ci-jenkins:feature/tuanhm-work`.
- [ ] **Step 2: [UI] Tạo job `stocksense`:** Pipeline script from SCM, Git `https://github.com/TuanJS-TEC/StockSenseVN.git`, branch `*/feature/tuanhm-work`, Script Path `Jenkinsfile`, không trigger, không tham số. Disable job `stocksense-backend`.
- [ ] **Step 3: Cold build (Build Now).** Expected: `SUCCESS` trên `ci-agent`; log có SHA bằng SHA đã push; JUnit 229 test; có artifact; log smoke có `--- Đạt`. Ghi thời gian, đặt timeout = làm tròn lên của 3 lần thời gian đó.
- [ ] **Step 4: [UI] Build đỏ.** Job tạm `stocksense-fail-check`: Pipeline script, dán `Jenkinsfile` pilot với **đúng hai sửa đổi**: (1) `checkout scm` → `git url: <cùng URL>, branch: 'feature/tuanhm-work'` rồi `sh 'git checkout --detach <SHA pilot>'`; (2) thêm ngay sau đó một stage ghi `apps/api/src/zz_ci_fail.test.js` chứa một test `expect(1).toBe(2)`. Không trigger. Expected: `FAILURE`; trang Test có đúng 1 ca fail; không có artifact; các stage sau Test bị bỏ qua.
- [ ] **Step 5: Dọn khi fail và abort.** Trong job tạm, đổi sửa đổi (2) thành chèn `exit 1` vào `ci/smoke.sh` sau khi API lên (chỉ trong workspace) → `FAILURE`. Chạy lại, đổi thành `sleep 600` và bấm Abort → `ABORTED`. Sau mỗi lần, chạy job kiểm trên agent: `if pgrep -af "postgres.*ci-pg|apps/api/src/server[.]js"; then exit 1; fi; if ls -d /tmp/ci-pg.*; then exit 1; fi`. Nếu abort để sót, chạy build `stocksense` kế tiếp phải tự dọn và đạt; ghi đúng điều quan sát được.
- [ ] **Step 6: [UI] Xóa job `stocksense-fail-check`.** Kiểm `git -C ../StockSenseVN status --short` y hệt Task 4 step 1 và `crontab -l` không đổi. Ghi báo cáo Mốc 1.

---

### Task 7: StockSenseVN: bật polling, nghiệm thu Mốc 2

- [ ] **Step 1:** Thêm `triggers { pollSCM('H/5 * * * *') }` vào `Jenkinsfile`; commit riêng `ci: poll feature/tuanhm-work`.
- [ ] **Step 2: [Chủ repo]** Xác nhận, push. **[UI]** Build Now để Jenkins nạp cấu hình. Expected: `SUCCESS`; trang cấu hình job hiện Poll SCM.
- [ ] **Step 3: [Chủ repo]** Xác nhận rồi push một thay đổi hợp lệ tiếp theo (thêm mục "CI" ngắn vào `README.md`: chạy gì, ở đâu). Expected: trong khoảng 5 phút có build "Started by an SCM change", SHA trong log bằng SHA vừa push, `SUCCESS`. Ghi riêng thời gian chờ agent.

---

### Task 8: AI_Core: marker `needs_data` và cổng JUnit

**Files:** Create `tests/conftest.py`, `tests/test_needs_data.py`, `ci/check_junit.py`, `tests/test_ci_check_junit.py`; Modify `pyproject.toml` (đăng ký marker) và 7 tệp test: `tests/fusion/{test_alignment,test_direction,test_live}.py`, `tests/models/mmf/{test_mmf_frame,test_mmf_fundamentals,test_mmf_fund_quarter,test_mmf_variants}.py`, cùng `tests/prices/test_sessions.py`.

**Interfaces:** Produces: `@pytest.mark.needs_data("data/…", …)` (đường dẫn tính từ `config.rootpath`; thiếu **bất kỳ** đường dẫn nào → skip với lý do `thiếu dữ liệu: <đường dẫn>`). `python ci/check_junit.py <xml> [--no-skips]` → mã 0 đạt, 1 hỏng và in lý do.

- [ ] **Step 0: Ghi mốc trên máy có dữ liệu, trước khi sửa gì.** Chạy hai lệnh test trong `CLAUDE.md` với `--junitxml` vào scratchpad; lưu số đạt, skip, fail và danh sách ca skip.
- [ ] **Step 1: Viết test cho marker.** `tests/test_needs_data.py`:

```python
from pathlib import Path
import pytest

pytest_plugins = ["pytester"]
CONFTEST = (Path(__file__).parent / "conftest.py").read_text()
BODY = """
import pytest
@pytest.mark.needs_data("data/x.csv")
def test_reads():
    from pathlib import Path
    assert Path("data/x.csv").read_text() == "ok"
"""


def run(pytester, content, body=BODY):
    pytester.makeconftest(CONFTEST)
    pytester.makeini("[pytest]\nmarkers =\n    needs_data(*paths): cần tệp trong data/\n")
    pytester.makepyfile(body)
    if content is not None:
        pytester.mkdir("data").joinpath("x.csv").write_text(content)
    return pytester.runpytest_subprocess("-rs", "--strict-markers")


def test_missing_file_skips_with_path(pytester):
    r = run(pytester, None)
    r.assert_outcomes(skipped=1)
    r.stdout.fnmatch_lines(["*thiếu dữ liệu: data/x.csv*"])


def test_present_file_runs(pytester):
    run(pytester, "ok").assert_outcomes(passed=1)


@pytest.mark.parametrize("content", ["", "broken"])
def test_present_but_bad_file_fails(pytester, content):
    run(pytester, content).assert_outcomes(failed=1)


def test_marker_without_path_is_an_error(pytester):
    r = run(pytester, None, "import pytest\n@pytest.mark.needs_data()\ndef test_x(): pass\n")
    assert r.ret != 0
    r.stdout.fnmatch_lines(["*needs_data*"])
```

và `tests/test_ci_check_junit.py`:

```python
import subprocess, sys
from pathlib import Path
import pytest

SCRIPT = Path(__file__).parents[1] / "ci" / "check_junit.py"


def check(tmp_path, tests, skipped, *flags):
    xml = tmp_path / "r.xml"
    xml.write_text(f'<testsuites><testsuite tests="{tests}" skipped="{skipped}" failures="0" errors="0"/></testsuites>')
    return subprocess.run([sys.executable, SCRIPT, xml, *flags]).returncode


@pytest.mark.parametrize("tests,skipped,flags,code", [
    (5, 0, [], 0), (5, 2, [], 0),
    (0, 0, [], 1), (5, 5, [], 1),
    (5, 1, ["--no-skips"], 1), (5, 0, ["--no-skips"], 0),
])
def test_gate(tmp_path, tests, skipped, flags, code):
    assert check(tmp_path, tests, skipped, *flags) == code


def test_missing_report_is_red(tmp_path):
    assert subprocess.run([sys.executable, SCRIPT, tmp_path / "none.xml"]).returncode == 1
```

- [ ] **Step 2: Chạy, phải hỏng.** `.venv/bin/python -m pytest -q tests/test_needs_data.py tests/test_ci_check_junit.py` → FAIL (chưa có `conftest.py`, `check_junit.py`).
- [ ] **Step 3: Viết `tests/conftest.py`** (hook `pytest_collection_modifyitems` thêm marker `skip`; `needs_data` không có đối số → `pytest.UsageError`) **và `ci/check_junit.py`** (chỉ stdlib; cộng thuộc tính mọi `testsuite`). Đăng ký marker trong `[tool.pytest.ini_options] markers`.
- [ ] **Step 4: Chạy lại** → PASS.
- [ ] **Step 5: Đánh dấu test.** 40 ca đã biết và đầu vào thiếu được báo đầu tiên: `test_alignment` (2 ca giá → `data/prices/ACB_stock.parquet`; `test_volcast_reads_canonical_prices` → `data/prices/FPT_stock.csv` và parquet, vì `volcast.load_history` glob `*_stock.csv` rỗng gây `No objects to concatenate`); `test_direction` (`test_build_frame_real_data` → giá; 4 ca còn lại và `test_live::test_direction_probs_latest_session_per_symbol` → `data/news/bctc.parquet`); `test_mmf_frame`, `test_mmf_variants`, ca ở `tests/prices/test_sessions.py` → `data/prices/FPT_stock.parquet`; `test_mmf_fundamentals` → `data/news/bctc.parquet`; `test_mmf_fund_quarter` → `data/reference/bctc_quarter_vci_income_statement.parquet`. Đọc từng ca và khai **mọi** đầu vào nó đọc, không chỉ cái báo lỗi đầu tiên. Đánh dấu từng ca, không đánh dấu cả module nếu module còn ca chạy được không cần dữ liệu.
- [ ] **Step 6: Kiểm trên clone sạch** (commit tạm hoặc chép diff vào clone trong scratchpad): hai nhóm test đều thoát 0; mọi skip mới có lý do `thiếu dữ liệu:`; không còn fail/error.
- [ ] **Step 7: Kiểm trên máy có dữ liệu:** số đạt và skip bằng mốc Step 0 (cộng test mới thêm), không ca nào skip vì `thiếu dữ liệu`.
- [ ] **Step 8: Rà điểm mù.** Lập bảng: mỗi hàm đọc dữ liệu mà các ca bị skip đi qua (`load_prices`, `load_raw`/`build_panel`, `volcast.load_history`, `fundamentals`, `fund_quarter`) và test nào trên clone sạch vẫn chạy nó (dùng `--cov` nếu có, không thì grep và đọc test). Hàm nào không còn ca nào thì thêm một test với fixture tổng hợp trong `tmp_path`, không sửa `ai_core/`. Hàm không nhận được đường dẫn nên không thử được nếu không sửa `ai_core/` thì ghi vào báo cáo.
- [ ] **Step 9: Commit:** `test: needs_data marker and JUnit gate for CI`.

---

### Task 9: AI_Core: môi trường sạch, script CI, Jenkinsfile pilot

**Files:** Create `requirements/ci.txt`, `requirements/ci-mmf.txt`, `ci/pg.sh`, `ci/test.sh`, `Jenkinsfile`; Modify `CLAUDE.md`.

**Interfaces:** Consumes: `ci/check_junit.py`. Produces: `bash ci/test.sh pg|base|mmf` với `CI_VENV`, `CI_VENV_MMF` là thư mục venv; ghi `reports/<suite>.xml`.

- [ ] **Step 1: Viết requirements.** `ci.txt`: dòng `--extra-index-url https://download.pytorch.org/whl/cpu`, `torch==2.14.1+cpu` và ghim theo `.venv`: `pandas==2.3.3 numpy==2.3.5 pyarrow==26.0.0 scipy==1.18.1 scikit-learn==1.9.1 joblib==1.6.0 transformers==5.20.2 accelerate==1.15.0 selectolax==1.0.1 beautifulsoup4==4.15.0 requests==2.34.2 psycopg[binary]==3.3.8 pytest==9.1.1 streamlit==1.66.1 vnfinancialdata==0.1.2` (mỗi gói một dòng). `ci-mmf.txt`: `-r ci.txt`, `shap==0.54.1 lime==0.2.0.1 slicer==0.0.8 scikit-image==0.26.0 imageio==2.38.1 tifffile==2026.11.8 lazy-loader==0.6`.
- [ ] **Step 2: Cài sạch tại máy làm kiểm tra sớm** (hai venv mới trong scratchpad từ `/usr/bin/python3.14`, `pip install --no-cache-dir -r …`, `pip install --no-deps -e <clone sạch>`, `pip check`). Expected: `pip check` sạch, `torch.cuda.is_available()` là `False` và phiên bản có `+cpu`. Thiếu import (ứng viên: `matplotlib`, `vnstock==4.0.9`) thì chỉ thêm gói mà một test thật sự cần, ghim theo `.venv`, và ghi lý do. Bản `+cpu` không có cho Python 3.14 thì dừng và báo.
- [ ] **Step 3: Viết `ci/pg.sh`** cùng hợp đồng với Task 4 (khác: biến xuất ra là `STOCKSENSE_TEST_DATABASE_URL`, cùng giá trị `DATABASE_URL`) **và `ci/test.sh`:** `set -euo pipefail`; suite `pg` = `tests/fusion/test_stocksense.py tests/fusion/test_stocksense_news.py` (tự `ci_cleanup_stale`, `ci_pg_start`, kiểm đúng database, `trap ci_pg_stop EXIT`; `check_junit.py --no-skips`), chạy bằng `$CI_VENV`; suite `base` = `tests/prices tests/news tests/models/volcast tests/models/rangecast tests/fusion/test_board.py tests/test_architecture.py tests/test_live_schedule.py tests/test_paths.py`, bằng `$CI_VENV`; suite `mmf` = `tests` trừ (`--ignore`) mọi đường dẫn của hai suite kia, bằng `$CI_VENV_MMF`. Mỗi suite: `-rs --strict-markers --junitxml=reports/<suite>.xml`, rồi `check_junit.py`. Tên suite khác → thoát 2.
- [ ] **Step 4: Chạy ba suite trên clone sạch bằng venv mới.** Expected: cả ba thoát 0; `pg` có 0 skip, và danh sách ca chạy chứa đủ 33 ca từng skip (đối chiếu theo tên). Đây là lần đầu 33 ca này chạy: ca nào fail thì dùng superpowers:systematic-debugging và báo, không skip nó.
- [ ] **Step 5: Thử cổng:** `STOCKSENSE_TEST_DATABASE_URL` bị `unset` bên trong suite `pg` (sửa tạm) → đỏ vì `--no-skips`; khôi phục.
- [ ] **Step 6: Viết `Jenkinsfile`** theo Global Constraints, timeout tạm 60 phút, không `triggers`. Stage: `Lấy code` → `Môi trường` (hai venv mới trong workspace, `--no-cache-dir`, `pip check`, in `pip freeze` ra `reports/freeze-*.txt`) → `PostgreSQL` → `Test nền` → `Test mmf`, mỗi stage test có `post { always { junit testResults: 'reports/<suite>.xml', allowEmptyResults: false } }`. Stage `Môi trường` bắt đầu lấy mẫu `free -m` 5 giây một lần vào tệp; `post { always }` của pipeline dừng lấy mẫu, in đỉnh RAM đã dùng, `du -sh .`, `df -h /`; archive `reports/freeze-*.txt` khi thành công.
- [ ] **Step 7: Cập nhật `CLAUDE.md`** mục test: ba suite và cách chạy; ba loại kết quả (bắt buộc đã chạy; cần dữ liệu được phép skip; kiểm định model **không** thuộc CI v1); sửa số test mong đợi theo số đo ở Task 8 (số cũ `258 passed + 22 skipped` đã lỗi thời).
- [ ] **Step 8: Commit:** `ci: AI_Core Jenkins pilot (no polling)`.

---

### Task 10: AI_Core: nghiệm thu pilot rồi polling

- [ ] **Step 1: [Chủ repo]** Xác nhận push; đưa `git log origin/multimodal-decision..HEAD --stat` (gồm cả commit tài liệu). `git push origin multimodal-decision`.
- [ ] **Step 2: [UI] Job `ai-core`:** như Task 6 step 2 với repo AI-Core-for-stock-predict, branch `*/multimodal-decision`.
- [ ] **Step 3: Cold build.** Expected: `SUCCESS`; ba báo cáo JUnit; `pg` 0 skip; log có SHA, phiên bản Python, đỉnh RAM, đĩa dùng. **Báo số đo cho chủ dự án để chốt cấu hình máy ảo**, đặt timeout theo thời gian đo.
- [ ] **Step 4: [UI] Build đỏ** bằng job tạm `ai-core-fail-check`, đúng hai sửa đổi như Task 6 step 4; test cố ý sai ghi vào `tests/prices/test_zz_ci_fail.py` (`def test_zz(): assert False`). Expected: `FAILURE` ở stage `Test nền`, báo cáo có đúng 1 fail, không archive. Thêm một lần Abort trong stage `PostgreSQL` (chèn `sleep 600` vào test tạm của suite `pg`) và kiểm dọn như Task 6 step 5. Xóa job tạm.
- [ ] **Step 5:** Kiểm working tree và `crontab -l` vận hành không đổi do CI. Ghi báo cáo Mốc 1.
- [ ] **Step 6: Polling:** như Task 7 (commit riêng → push có xác nhận → Build Now → push hợp lệ tiếp theo, thay đổi là dòng trạng thái CI trong `CLAUDE.md` → build đúng SHA).
