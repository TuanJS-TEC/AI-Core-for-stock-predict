# Jenkins CI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Jenkins build và test StockSenseVN rồi AI_Core trên một máy ảo cô lập, đỏ khi bước bắt buộc hỏng, rồi tự build revision mới nó phát hiện.

**Architecture:** Controller Jenkins trên máy thật (0 executor) mở SSH tới agent `ci-linux` trong máy ảo KVM; tường lửa nftables trên máy thật chặn máy ảo tới máy thật và mạng riêng. Mỗi repo có `Jenkinsfile` mỏng, lệnh thật nằm trong `ci/` để chạy thử được tại máy và dùng lại trong job thử build đỏ.

**Tech Stack:** Jenkins 2.580.3, libvirt/KVM, nftables, Ubuntu 26.04, Node 22, Python 3.14, PostgreSQL 18, vitest, pytest. Không thêm plugin Jenkins.

**Spec:** `docs/superpowers/specs/2026-11-28-jenkins-ci-design.md` (repo AI_Core). Đọc cả hai trước khi làm.

**Ai làm:** **[Chủ máy]** = lệnh `sudo` hoặc việc trên máy, cần duyệt riêng. **[UI]** = thao tác trên giao diện Jenkins. **[Chủ repo]** = xác nhận push. Còn lại do người triển khai.

**Thứ tự:**
1. **Làm ngay, không cần sudo hay push:** chụp mốc trạng thái (working tree hai repo, `crontab -l`), worktree hai repo, Task 4, 5, 8 và Task 9 bước 1–5 (cài sạch AI_Core sớm, song song Task 8).
2. **Chủ máy duyệt riêng:** Task 1 nếu phải đổi gì trong vận hành; Task 2–3. Máy ảo khởi động thủ công trong pilot.
3. Nghiệm thu StockSenseVN (Task 6, 7). 4. Lặp lại cho AI_Core (Task 9 bước 6–8, Task 10).

**Trạng thái duyệt (2026-11-28):** được làm local (mục 1). **Task 2–3 chưa được chạy, autostart máy ảo chưa được bật, chưa được push.** Task 2–3 chỉ là runbook chờ chủ máy duyệt.

## Kết quả phần local (2026-11-28)

Đã làm: Task 4, 5, 8, 9. **Chưa làm:** Task 1–3 (chủ máy), 6, 7, 10. Chưa push.
Mọi kết quả dưới đây chạy tại máy thật bằng user vận hành, **chưa** chạy trên agent hay Jenkins; cú pháp
`Jenkinsfile` chưa được kiểm.

| Phần | Kết quả |
|---|---|
| StockSenseVN (`../StockSenseVN-ci`, nhánh `ci-jenkins`) | 229 test đạt, build web được, `ci/smoke.sh` đạt; `ci/pg.test.sh` 17 phép kiểm đạt |
| AI_Core, venv cài mới hoàn toàn | `pg` 42 đạt, 0 skip (đủ 33 ca từng skip); `base` 313 đạt, 1 skip; `mmf` 280 đạt, 40 skip; phân hoạch 675 = 42 + 314 + 319 |
| Skip còn lại | 40 ca `thiếu dữ liệu`; 1 module `test_dnse_stream` thiếu `vnstock_oapi` (trên máy vận hành cũng skip) |
| Trên bản sao có dữ liệu (đo ở Task 8) | không ca nào đổi trạng thái so với mốc, không ca nào skip vì thiếu dữ liệu |
| `Jenkinsfile` AI_Core (Task 9 bước 6–8) | 7 khối `sh` trích từ tệp, chạy theo thứ tự trên clone sạch với venv mới: đều đạt (`mmf` 283 đạt, 40 skip; phân hoạch 678 = 42 + 314 + 322). Đỉnh RAM đo tại máy gồm cả tiến trình khác, **không** dùng để chốt máy ảo; workspace 3,7 GB |
| Trên bản sao có dữ liệu, code cuối | nhóm 1: 323 đạt, 33 skip (356 đạt khi có PostgreSQL tạm); nhóm 2: 322 đạt, 1 skip |
| Cài sạch | venv nền 79 giây, 1,8 GB; venv mmf 80 giây, 1,9 GB; `torch 2.14.1+cpu`, không build CUDA, không gói `nvidia-*`; tổ hợp ghi ở `requirements/ci-freeze-2026-11-28.txt` |

**Task 1 (2026-11-28): đạt, không phải đổi mật khẩu.** Mọi nguồn chuỗi kết nối (`StockSenseVN/.env`, `StockSenseVN-chat/.env`, `AI_Core/.env` mà `jobs/live_update.sh` đọc; API/worker khởi động bằng `--env-file` từ `StockSenseVN/.env`, không có unit systemd) đều KHÁC giá trị công khai; server đòi mật khẩu qua TCP (`fe_sendauth: no password supplied`) và cron vẫn nối được 2 phút một lần, nên role `stocksense` không dùng giá trị công khai. Chưa đọc `pg_hba` (cần sudo).

**Task 2 chuẩn bị (2026-11-28, chưa chạy sudo):** tệp ở `~/ci-vm/` kèm `RUNBOOK.md`. Tên chain đổi thành `ci_in/ci_fwd/ci_out`: `fwd` là từ khóa nft, bản cũ báo `syntax error, unexpected fwd`. URL ảnh `resolute` và gói `nodejs` 22.22.1, `postgresql-18`, `python3.14-venv`, `openjdk-21-jre-headless` đã kiểm có trên 26.04.

**Task 2–3, Mốc 0 (2026-11-28): đạt.** libvirt 12.0 (`libvirtd` qua socket), mạng `ci-net` và máy ảo `ci-agent` (Ubuntu 26.04, chữ ký ảnh và checksum đạt, 4 vCPU/8 GB/60 GB, không autostart, không mount). Agent nối qua SSH, host key lấy từ console serial; controller 0 executor; job `stocksense-backend` đã disable. Cấu hình Jenkins làm bằng script `init.groovy.d` chạy một lần rồi xóa (không dùng UI). Job `ci-isolation-check` #1 `SUCCESS`: ra được 5 host 443; 5 địa chỉ máy thật x 7 cổng và 4 đích nội bộ không tới được; bộ đếm `ci_in` +181, `ci_fwd` dải riêng +44; listener đối chứng 18999 không nhận gói nào từ máy ảo. **Khác plan:** libvirt đặt `disable_ipv6=1` trên `virbr-ci` nên gói IPv6 bị kernel loại trước nft: bộ đếm IPv6 của `ci_fwd` giữ 0, bằng chứng là `Ip6InDiscards` của `virbr-ci` +7 và timeout; host chỉ có link-local trên `vnet0`. `ci_fwd` drop cuối tăng do máy ảo gọi dịch vụ ngoài 80/443 (đúng chính sách). Gói libvirt tự tạo mạng `default` (`virbr0`, autostart), máy ảo CI không dùng. Bằng chứng ở `~/ci-vm/m0/`.

## Tạm dừng 2026-11-28 tối: làm tiếp từ đây

**Đã xong:** Task 1, 2, 3 (Mốc 0), 4, 5, 8, 9 bước 1–8. Pilot StockSenseVN đã chạy thử đúng các lệnh của `Jenkinsfile` trên máy ảo bằng user `ci` (qua git bundle, không push): `npm ci` (npm 9.2), test + JUnit, build web, `smoke.sh` đạt, 9 giây, không sót tiến trình.

**Đang chờ (Task 6 bước 1):**
1. Chủ repo push (máy này không có credential GitHub cho git; push từ terminal VS Code): `git -C ../StockSenseVN-ci push origin 612e460f09867e61e790eae23a8130b006ab6ead:refs/heads/feature/tuanhm-work` (fast-forward từ `dc95da3`, 4 commit, đã được chủ repo đồng ý 2026-11-28).
2. Quyền gọi API Jenkins: chủ máy tự tạo API token `claude-ci` (user `tuanhm` › Security) và ghi vào `~/ci-vm/jenkins-curl.conf` (600, dòng `user = "tuanhm:<token>"`, dùng `curl -K`). Người triển khai không tự tạo token cho tài khoản người khác.
3. Sudo cho người triển khai: quy tắc tạm đã gỡ khi tạm dừng; chủ máy tạo lại `/etc/sudoers.d/90-claude-ci-temp` nếu muốn giao tiếp.

**Sau đó:** Task 6 bước 2–6 (job `stocksense`, cold build, timeout = 3 x thời gian đo, job `stocksense-fail-check` cho test fail / smoke fail / abort, kiểm dọn dẹp, so `~/ci-vm/stocksense-status-before.txt` và `~/ci-vm/crontab-before.md5`), Task 7 (polling), Task 10 (AI_Core).

**Trước mỗi lần dùng máy ảo:** theo `~/ci-vm/RUNBOOK.md` mục "Khởi động thủ công" (kiểm đủ 3 chain `ci_` rồi mới `virsh start`).

**Trạng thái máy khi dừng:** `ci-isolation` bật; máy ảo `ci-agent` đang chạy, không autostart; node Jenkins `ci-agent` (credential `ci-agent-ssh`, scope System); controller 0 executor; job `stocksense-backend` disabled; job `ci-isolation-check` giữ làm bằng chứng. Khóa riêng `~/ci-vm/agent_ed25519` đã shred (bản duy nhất còn lại nằm trong credential Jenkins). Mạng `default` (`virbr0`) của gói libvirt vẫn autostart, CI không dùng.
`docs/` trong `../StockSenseVN` là bản copy chưa commit theo yêu cầu chủ dự án: khi so working tree ở Task 6 bước 6, đó không phải thay đổi do CI.

Khác plan: thêm `ci/pg.test.sh` (hai repo) và `tests/test_data_readers_synthetic.py`; thêm `tabulate==0.10.0` (17 ca cần);
thêm `ci/ram.sh` (đo đỉnh RAM, có test riêng) và `/reports/`, `/.ci-venvs/` vào `.gitignore`; **không** thêm `matplotlib`, `plotly`, `vnstock` (không ca nào cần). `fusion.direction.e1_rows` (bảng phụ lục cũ) không
có test nào trên clone sạch. Phụ thuộc gián tiếp không ghim: chỉ phụ thuộc trực tiếp được ghim.

## Global Constraints

- Commit local: được, chỉ file CI/test/docs; không secret, dữ liệu thật hay cấu hình máy cá nhân. Script máy ảo, tường lửa, khóa SSH, địa chỉ mạng thật nằm ở `~/ci-vm/`, **ngoài mọi repo** (repo công khai).
- **Không push** nếu chưa có xác nhận của chủ repo cho đúng đợt đó. Không push `ci/fail-check`.
- **Không chạy `sudo`** nếu chủ máy chưa duyệt đúng bước đó.
- Chưa cấp secret deploy, không đụng production, không xóa `docs/ci/`. Không thêm các file chưa track có sẵn vào commit.
- Không sửa gì trong thư mục làm việc `../StockSenseVN`; làm ở worktree `../StockSenseVN-ci`. Task 8–9 làm ở worktree `../AI_Core-ci` (nhánh local `ci-jenkins`). Working tree vận hành và `AI_Core-r13` giữ nguyên.
- Mỗi đợt push ghi rõ **SHA nguồn và nhánh đích**: `git push origin <SHA>:refs/heads/<nhánh đích>`.
- Đổi timeout sau khi đo là đổi `Jenkinsfile`: commit được xem lại và push có xác nhận.
- Không đổi mã trong `ai_core/`. Không chạy `ai_core.models.mmf.holdout`, không sửa `docs/reports/mmf_lock.json`. Không đụng worktree `AI_Core-r13`.
- Không `|| true` cho lệnh test. `UNSTABLE`, `ABORTED` không tính là đạt.
- Bản pilot **không có** khối `triggers`.
- Máy ảo: 4 vCPU, 8 GB RAM, 60 GB đĩa; agent 1 executor, nhãn `ci-linux`; user `ci` không có `sudo`; không mount thư mục máy thật.
- Cả hai pipeline: `agent { label 'ci-linux' }`, `skipDefaultCheckout()`, `deleteDir()` rồi `checkout scm`, `disableConcurrentBuilds()`, `buildDiscarder(logRotator(numToKeepStr: '20', artifactNumToKeepStr: '5'))`, `TZ=Asia/Ho_Chi_Minh`, `CI=true`; log in URL repo, nhánh, `git rev-parse HEAD`, phiên bản runtime.

## Review Focus

1. PostgreSQL hoặc API còn sót do build bị abort hay mất agent → build sau tự dọn rồi chạy được (Task 4, bước 3).
2. `DATABASE_URL` thiếu hoặc rỗng → smoke test dừng trước khi API khởi động, không lùi về mock (Task 4, bước 4).
3. Máy ảo đi vòng qua IPv6 link-local của cầu mạng ảo → vẫn bị chặn, chứng minh bằng bộ đếm (Task 3).
4. Máy thật khởi động lại → máy ảo **không** tự chạy; chỉ khởi động sau khi xác nhận bảng luật đã nạp (Task 2, bước 6).
5. Tệp khai trong `needs_data` tồn tại nhưng rỗng hoặc hỏng → test **fail**, không skip; đối số sai hoặc trỏ ra ngoài `data/` → lỗi (Task 8, bước 1).

## File Structure

| Nơi | Tệp | Trách nhiệm |
|---|---|---|
| `~/ci-vm/` (không commit) | `ci-isolation.nft`, `ci-isolation.service`, `user-data`, `meta-data` | Tường lửa và máy ảo |
| StockSenseVN | `ci/pg.sh` | Vòng đời PostgreSQL tạm, dọn phần sót |
| StockSenseVN | `ci/smoke.sh` | Migrate hai lần, smoke test API |
| StockSenseVN | `Jenkinsfile` | Thứ tự stage |
| AI_Core | `tests/conftest.py`, `tests/test_needs_data.py` | Marker `needs_data` và test của nó |
| AI_Core | `ci/check_junit.py`, `tests/test_ci_check_junit.py` | Cổng chống xanh rỗng |
| AI_Core | `ci/pg.sh`, `ci/test.sh`, `ci/check_partition.py` | PostgreSQL tạm; ba suite `pg`, `base`, `mmf`; ba suite không trùng, không sót |
| AI_Core | `requirements/ci-torch.txt`, `requirements/ci.txt`, `requirements/ci-mmf.txt`, `Jenkinsfile`, `CLAUDE.md` | Môi trường, pipeline, tài liệu |

---

### Task 1: [Chủ máy] Xác minh mật khẩu PostgreSQL thật

Điều kiện của spec trước build đầu tiên. Làm tách khỏi Jenkins và máy ảo.

- [ ] **Step 1: Xác định cấu hình mà dịch vụ **đang dùng**.** Liệt kê từng tiến trình hay cron nối database và nơi nó lấy chuỗi kết nối: `jobs/live_update.sh` đọc `STOCKSENSE_DATABASE_URL` trong `.env` của AI_Core; API và worker StockSenseVN theo **lệnh khởi động thực tế** (biến môi trường trên lệnh, `--env-file`, unit systemd). Hai tệp `.env` cùng `KHÁC` chưa đủ để kết luận.
- [ ] **Step 2: So các nguồn đó với giá trị công khai, không in giá trị.** Mẫu cho hai tệp `.env`; thêm nguồn tìm được ở step 1. Chạy ở thư mục `AI_Core`:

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

- [ ] **Step 3: Nếu có `TRÙNG`, coi mật khẩu đã lộ.** Đổi mật khẩu là **thay đổi production riêng, chủ máy duyệt và tự làm** (`\password <role>` trong `psql`, cập nhật mọi nơi ở step 1, khởi động lại dịch vụ phụ thuộc, tự chọn phép kiểm chạy lại). Đừng chạy job đẩy dữ liệu (ví dụ `ai_core.fusion.stocksense_news` ghi vào database) chỉ để kiểm nếu chưa chủ ý muốn nó ghi.
- [ ] **Step 4:** CI chỉ nhận **kết quả**: ngày và "không còn dùng giá trị công khai". CI không nhận giá trị credential.

---

### Task 2: [Chủ máy] Cài KVM, tường lửa, tạo máy ảo

**Chưa được chạy. Chờ chủ máy duyệt từng bước.**

**Files:** Create `~/ci-vm/{ci-net.xml,ci-isolation.nft,ci-isolation.service,user-data,meta-data}` (ngoài repo).

**Interfaces:** Produces: mạng libvirt riêng `ci-net` (cầu `virbr-ci`), máy ảo `ci-agent` IP cố định `192.168.150.50`, user `ci`, SSH chỉ bằng khóa. Không dùng mạng `default`: luật áp theo cầu mạng, nên cầu đó chỉ được có máy ảo CI.

- [ ] **Step 1: Kiểm kê trước khi chốt luật.** `ip -4 route show table all`, `ip -6 route`, subnet LAN và VPN (Tailscale dùng bảng định tuyến 52), máy ảo hay container đang có, `sudo nft list ruleset > ~/ci-vm/ruleset-before.nft`, `sudo ufw status verbose`. `192.168.150.0/24` không được trùng route nào. Mọi đích nội bộ tìm được phải nằm trong danh sách chặn; đích nội bộ có địa chỉ **công cộng** thì thêm riêng. Ghi lại dịch vụ đang chạy để sau khi áp luật kiểm chúng không bị ảnh hưởng.

Chính sách thực tế, ghi đúng như vậy: **máy ảo ra được Internet qua TCP 80/443 tới mọi địa chỉ công cộng** và DNS qua dnsmasq của `ci-net`. Đây không phải danh sách "chỉ GitHub, npm, PyPI".

- [ ] **Step 2: Viết `~/ci-vm/ci-isolation.nft`.**

```nft
table inet ci_isolation
delete table inet ci_isolation
table inet ci_isolation {
  chain ci_in {
    type filter hook input priority -10; policy accept;
    iifname "virbr-ci" ct state established,related accept
    iifname "virbr-ci" meta nfproto ipv4 udp dport { 53, 67 } accept
    iifname "virbr-ci" meta nfproto ipv4 tcp dport 53 accept
    iifname "virbr-ci" counter drop
  }
  chain ci_fwd {
    type filter hook forward priority -10; policy accept;
    iifname "virbr-ci" ct state established,related accept
    iifname "virbr-ci" meta nfproto ipv6 counter drop
    iifname "virbr-ci" ip daddr { 0.0.0.0/8, 10.0.0.0/8, 100.64.0.0/10, 127.0.0.0/8, 169.254.0.0/16, 172.16.0.0/12, 192.168.0.0/16, 224.0.0.0/4, 240.0.0.0/4 } counter drop
    iifname "virbr-ci" tcp dport { 80, 443 } accept
    iifname "virbr-ci" counter drop
  }
  chain ci_out {
    type filter hook output priority -10; policy accept;
    oifname "virbr-ci" ip daddr 192.168.150.50 tcp dport 22 ct state new meta skuid != "jenkins" counter drop
  }
}
```

`drop` ở một chain là quyết định cuối, nên luật của libvirt không mở lại được. Dùng service riêng; **không** bật `nftables.service` vì `/etc/nftables.conf` mặc định có `flush ruleset`, sẽ xóa luật của Tailscale và các dịch vụ khác.

- [ ] **Step 3: Viết `ci-isolation.service`** (`Type=oneshot`, `RemainAfterExit=yes`, `ExecStart=/usr/sbin/nft -f /etc/ci-isolation.nft`, `WantedBy=multi-user.target`). Không gắn cứng drop-in vào `libvirtd.service`: libvirt có thể chạy bằng daemon tách riêng (`virtqemud`, `virtnetworkd`) với socket activation.
- [ ] **Step 4: Bật luật, cài ảo hóa, xác định cơ chế khởi động.** Chép hai tệp vào `/etc/ci-isolation.nft`, `/etc/systemd/system/`; `sudo systemctl daemon-reload && sudo systemctl enable --now ci-isolation`; `sudo apt-get install qemu-system-x86 libvirt-daemon-system virtinst cloud-image-utils`. Ghi lại daemon, socket và cơ chế autostart thật trên máy (`systemctl list-units --all 'libvirt*' 'virt*'`). Định nghĩa `ci-net` từ `ci-net.xml` (NAT, cầu `virbr-ci`, `192.168.150.1/24`, DHCP tĩnh cho MAC của máy ảo, không IPv6). **Không** `net-autostart`, **không** `virsh autostart`. Expected: `sudo nft list table inet ci_isolation` ra ba chain `ci_in`, `ci_fwd`, `ci_out`; các dịch vụ ghi ở step 1 vẫn chạy.
- [ ] **Step 5: Tạo máy ảo.**
  - Tải ảnh cloud Ubuntu 26.04 (resolute) amd64 và `SHA256SUMS`, `SHA256SUMS.gpg` từ `cloud-images.ubuntu.com` vào thư mục mới, rỗng; kiểm chữ ký và checksum, sai thì dừng. URL cụ thể chưa được kiểm khi viết plan.
  - `ssh-keygen -t ed25519 -N '' -f ~/ci-vm/agent_ed25519`.
  - `user-data`: một user `ci` (`sudo: false`, `lock_passwd: true`, khóa công khai ở trên), `ssh_pwauth: false`, gói `openjdk-21-jre-headless git nodejs npm postgresql-18 python3.14-venv python3-pip curl`, `runcmd: [systemctl disable --now postgresql]`.
  - MAC cố định, DHCP tĩnh `192.168.150.50` trong `ci-net`.
  - `virt-install --name ci-agent --vcpus 4 --memory 8192 --disk` (qcow2 60 GB từ ảnh trên) `--import --cloud-init user-data=...,meta-data=... --network network=ci-net,mac=... --os-variant` (giá trị gần nhất của `virt-install --osinfo list`) `--noautoconsole`; **không** `--filesystem`, **không** `--autostart`. Ghi console serial ra tệp (`--serial` / `--console` kèm log) để lấy host key ở Task 3.
  - Expected: sau khi cloud-init xong, `sudo -u jenkins ssh -i <khóa> ci@192.168.150.50 'java -version && node --version && /usr/lib/postgresql/18/bin/initdb --version'` chạy được. `<khóa>` là bản sao tạm do `jenkins` sở hữu (`install -o jenkins -m 600` vào `mktemp -d`), xóa ngay sau khi thử.
- [ ] **Step 6: Quy trình khởi động thủ công (cả pilot).** Mỗi lần: (1) `sudo nft list table inet ci_isolation` ra đủ ba chain, không ra thì dừng; (2) `sudo virsh net-start ci-net; sudo virsh start ci-agent`. Sau lần khởi động lại máy thật kế tiếp (chủ máy chọn giờ, không cố tạo ra): `virsh list --all` cho thấy `ci-agent` đang tắt và `ci-net` chưa chạy.

**Autostart:** ngoài phạm vi pilot. Muốn bật sau thì phải nghiệm thu cả đường khởi động bình thường lẫn đường luật lỗi **khi máy ảo đang tắt**, theo daemon đã xác định ở step 4. Không cố nạp luật lỗi trên máy đang vận hành chỉ để thử.

**Quay lại:** `virsh destroy/undefine ci-agent --remove-all-storage`, `virsh net-destroy/net-undefine ci-net`, `systemctl disable --now ci-isolation`, `nft delete table inet ci_isolation`.

---

### Task 3: Nối agent và nghiệm thu Mốc 0

**Chưa được chạy. Chờ chủ máy duyệt.** Đạt khi chứng minh được **cả hai**: Jenkins vào agent được, và đường từ agent tới tài nguyên nội bộ bị tường lửa chặn.

- [ ] **Step 1: [UI] Thêm agent.** Manage Jenkins → Nodes → New Node `ci-agent`: Permanent, 1 executor, label `ci-linux`, "Only build jobs with label expressions matching this node", remote root `/home/ci/agent`, Launch via SSH, host `192.168.150.50`, credential "SSH Username with private key" user `ci`, **scope System** (không đưa vào pipeline; dán khóa riêng, sau đó `shred` mọi bản sao ngoài Jenkins), Host Key Verification "Manually provided key". Khóa công khai của host phải lấy **qua kênh tin cậy của máy chủ**: khối `SSH HOST KEY KEYS` mà cloud-init in ra console serial, hoặc đọc `/etc/ssh/ssh_host_ed25519_key.pub` từ đĩa khách khi máy ảo tắt. **Không** lấy bằng `ssh-keyscan`: nó chỉ nhận khóa đầu bên kia trình ra. Plugin cần dùng đã có: SSH Build Agents (`ssh-slaves`), Git, Pipeline, JUnit, Credentials (kiểm 2026-11-28); thiếu thì dừng xin quyết định.
- [ ] **Step 2: [UI] Built-in node: Number of executors = 0.**
- [ ] **Step 3: [Chủ máy] Listener đối chứng.** Chạy tạm trên máy thật hai listener do chủ máy kiểm soát ở một cổng cao chưa dùng (ví dụ 18999): TCP trên `0.0.0.0` và `::`, UDP trên `0.0.0.0`, in ra mỗi kết nối hay gói nhận được. Kiểm từ phía được phép (máy thật tới `192.168.150.1:18999` và tới địa chỉ IPv6 link-local của `virbr-ci`) rằng listener **thật sự mở**. Nếu có máy khác trong LAN do chủ máy quản, đặt thêm một listener ở đó. **Không** mở PostgreSQL hay Jenkins thật để làm đối chứng. Tắt listener sau Mốc 0.
- [ ] **Step 4: [UI] Job tối giản `ci-isolation-check`** (Pipeline script, không SCM, không trigger) trên `ci-linux`; địa chỉ thật điền trong job, không commit. Chạy từng nhóm đích thành một stage để chủ máy đọc bộ đếm trước và sau. Script `#!/bin/bash` + `set -eu`:

```bash
fail() { echo "LỖI: $1"; exit 1; }
reach() { timeout 15 bash -c "</dev/tcp/$1/$2" || fail "không ra được $1:$2"; }
# "không kết nối được" mới chỉ là một nửa bằng chứng; nửa còn lại là bộ đếm drop tăng (step 5)
no_tcp() { if timeout 5 bash -c "</dev/tcp/$1/$2" 2>/dev/null; then fail "tới được $1:$2"; fi; echo "không kết nối được $1:$2"; }
send_udp() { python3 -c 'import socket,sys; socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"ci-probe", (sys.argv[1], int(sys.argv[2])))' "$1" "$2"; }
for h in github.com registry.npmjs.org pypi.org files.pythonhosted.org download.pytorch.org; do reach $h 443; done
for ip in 192.168.150.1 "$HOST_LAN_IP" "$HOST_TS_IP"; do for p in 18999 22 5432 8080 3000 9090; do no_tcp "$ip" $p; done; send_udp "$ip" 18999; done
for ip in $INTERNAL_TARGETS; do no_tcp "$ip" 80; send_udp "$ip" 53; done     # gateway LAN, một máy VPN, đích nội bộ ở Task 2 step 1
IF=$(ip -o -4 route show default | awk '{print $5}')
python3 - "$HOST_LL6" "$IF" <<'PY'
import socket, sys
s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM); s.settimeout(5)
try:
    s.connect((sys.argv[1], 18999, 0, socket.if_nametoindex(sys.argv[2])))
except TimeoutError:                      # drop = timeout; refused nghĩa là gói đã tới nơi: không đạt
    print("IPv6 link-local: timeout")
else:
    sys.exit("LỖI: tới được IPv6")
PY
if sudo -n true 2>/dev/null; then fail "user agent có sudo"; fi
if grep -E ' (9p|virtiofs|nfs4?|cifs) ' /proc/mounts; then fail "có mount từ ngoài"; fi
if [ -e /home/administrator ]; then fail "thấy /home/administrator"; fi
```

- [ ] **Step 5: [Chủ máy] Đối chiếu bộ đếm và listener.** `sudo nft list table inet ci_isolation` trước và sau mỗi stage: bộ đếm của đúng rule drop (`ci_in`, `ci_fwd`, IPv6) **tăng**; listener đối chứng **không nhận** kết nối hay gói nào từ máy ảo. Không tăng bộ đếm thì phép thử đó chưa chứng minh gì. Phép thử SSH ngược: một user thường trên máy thật không mở được SSH vào máy ảo và bộ đếm chain `ci_out` tăng; Jenkins thì vào được.
- [ ] **Step 6:** Job `SUCCESS` trên `ci-agent`; lưu console log, hai lần liệt kê bộ đếm và log listener. **Chưa đạt thì không chạy build nào khác.**

---

### Task 4: StockSenseVN: PostgreSQL tạm và smoke test

**Files:** Create `ci/pg.sh`, `ci/smoke.sh` trong worktree `../StockSenseVN-ci`.

**Interfaces:** Produces: `bash ci/smoke.sh` (chạy sau `npm ci`, từ gốc repo; thoát 0 = đạt). `ci/pg.sh` để `source`: `ci_lock` ; `ci_cleanup_stale` ; `ci_pg_start` (đặt `CI_PG_DIR`, `DATABASE_URL`) ; `ci_pg_stop` ; `ci_record_pid <tên> <pid>`.

Quy tắc dọn an toàn (thay cho các dòng cũ nếu khác nhau):
- Thư mục trạng thái **riêng cho repo**: `CI_STATE=/tmp/ci-stocksense-$(id -u)` (700, phải do user này sở hữu và không phải symlink); mỗi lần chạy một thư mục con. Chỉ dọn trong đó.
- `ci_lock`: `flock -n` trên `$CI_STATE/lock`, giữ suốt lần chạy. Không lấy được khóa → thoát lỗi, **không dọn gì**.
- `ci_record_pid` ghi `pid`, thời điểm bắt đầu tiến trình (trường 22 của `/proc/<pid>/stat`) và `boot_id`. Chỉ dừng khi cả ba khớp.
- **Không xóa `PGDATA` khi chưa xác nhận PostgreSQL đã dừng** (`pg_ctl status` trả 3). Chưa xác nhận được → để nguyên, in đường dẫn, thoát lỗi.

- [ ] **Step 1: Tạo worktree.** `git -C ../StockSenseVN worktree add ../StockSenseVN-ci -b ci-jenkins origin/feature/tuanhm-work`; ghi lại `git -C ../StockSenseVN status --short` để so ở cuối. `npm ci && npm test` → Expected: 229 test đạt.
- [ ] **Step 2: Viết `ci/pg.sh` và `ci/smoke.sh`.** Lấy khung từ `AI_Core/docs/ci/StockSenseVN-backend.Jenkinsfile`, đổi các điểm sau.
  - `ci_pg_start`: `CI_PG_DIR=$(mktemp -d "$CI_STATE/run.XXXXXX")` (đường dẫn socket ngắn); `initdb --auth-local=peer --auth-host=reject --encoding=UTF8 --locale=C.UTF-8` với `-U "$(id -un)"`; `-o "-k $CI_PG_DIR -c listen_addresses=''"`; database `ci_test`; `DATABASE_URL="postgresql://$(id -un)@localhost/ci_test?host=$CI_PG_DIR"`. Peer không chạy được thì thoát lỗi, không lùi về `trust`.
  - Trước lệnh ghi đầu tiên, hỏi `current_database()` và `current_setting('data_directory')` bằng **cả** `psql -X -v ON_ERROR_STOP=1` **và** client Node (`pg`, cùng `DATABASE_URL` mà migrate và API dùng); cả hai phải ra đúng `ci_test` và `$CI_PG_DIR/data`. Mọi lệnh `psql` dùng `-X -v ON_ERROR_STOP=1`.
  - `ci_pg_stop`: `pg_ctl -m immediate stop`, xác nhận đã dừng, rồi mới `rm -rf -- "${CI_PG_DIR:?}"`.
  - `ci_cleanup_stale`: chỉ các thư mục `$CI_STATE/run.*` (gọi sau `ci_lock`): dừng API theo bản ghi pid đã xác minh, dừng PostgreSQL, xóa khi đã xác nhận dừng. In từng thư mục đã dọn.
  - `smoke.sh`: `set -euo pipefail`; không đọc `.env`; `ci_lock`, `ci_cleanup_stale`, rồi kiểm cổng 3999 trống; `trap` trên `EXIT` dừng API rồi `ci_pg_stop`; `ci_record_pid api $API_PID`.
  - Migrate: `node db/migrate.js`; chụp `psql -Atc 'select version,checksum,applied_at from schema_migrations order by version'`; migrate lần hai; chụp lại; `diff` phải rỗng và bản chụp không rỗng.
  - Seed `node db/seed-demo.js`, rồi `SENTINEL="CI-${BUILD_NUMBER:-local}-$(od -An -N4 -tx4 /dev/urandom | tr -d ' ')"`, `update symbols set name=:'s' where symbol='FPT' returning symbol` (`psql -q`; đầu ra phải đúng một dòng `FPT`), và `! grep -rqF "$SENTINEL" mocks db`.
  - Khởi động API qua hàm `start_api`: dòng đầu `: "${DATABASE_URL:?thiếu DATABASE_URL, không khởi động API}"`; biến `API_HOST=127.0.0.1 API_PORT=3999 PRICE_CATCHUP=off LIVE_BOARD_INTERVAL_MS=0 DNSE_CHART_ENABLED=false`.
  - Chờ `GET /api/v1/me` trả 401; log phải có `auth source: postgres`.
  - `POST /api/v1/auth/login` `{"email":"retail@stocksense.vn","password":"retail12345678"}` với cookie jar trong `CI_PG_DIR` → 200 (tài khoản demo, chỉ tồn tại trong database tạm). `GET /api/v1/symbols?q=FPT` kèm cookie; dùng `node -e` kiểm phần tử có `symbol==="FPT"` trong `data.items` (xác nhận tên khóa theo hàm `envelope`) có `name === SENTINEL`.
- [ ] **Step 3: Chạy đạt và thử phần sót** (tại máy, trong worktree, chỉ đụng thư mục trạng thái của CI). `bash ci/smoke.sh` → `--- Đạt`; sau đó `$CI_STATE` không còn `run.*`, và các PID **mà script đã ghi lại** đều không còn. Rồi chạy lại, `kill -9` tiến trình bash của script khi API đã lên, chạy lần nữa → in dòng đã dọn thư mục sót và `--- Đạt`. Thêm: giữ khóa bằng một tiến trình khác → smoke thoát lỗi và không dọn; sửa `boot_id`/thời điểm bắt đầu trong bản ghi pid → tiến trình đó không bị kill.
- [ ] **Step 4: Thử các đường hỏng** (sửa tạm, khôi phục sau mỗi lần). Mỗi trường hợp phải thoát khác 0 và dọn sạch: (a) `DATABASE_URL=` ngay trước `start_api` → dừng với thông báo thiếu, không có log API; (b) bỏ câu `update` sentinel → lỗi ở bước so tên; (c) thêm một migration tạm có SQL sai.
  Khi chạy tại máy: không dùng database thật, không đọc `.env` vận hành, không bật tác vụ nền ngoài phạm vi (`env -i` với `HOME`, `PATH` tối thiểu).
- [ ] **Step 5: Commit** `ci/pg.sh ci/smoke.sh` trên `ci-jenkins`: `ci: temporary PostgreSQL and API smoke test`.

---

### Task 5: StockSenseVN: Jenkinsfile pilot

**Files:** Create `Jenkinsfile`.

**Interfaces:** Consumes: `bash ci/smoke.sh`.

- [ ] **Step 1: Viết `Jenkinsfile`** theo Global Constraints, timeout tạm 20 phút, **không có `triggers`**. Stage: `Lấy code` (`deleteDir()`, `checkout scm`, in URL, nhánh, SHA, `node --version`, `psql --version`) → `Cài thư viện` (`npm ci`) → `Test` (`npx vitest run --reporter=default --reporter=junit --outputFile.junit=reports/junit.xml`; `post { always { junit testResults: 'reports/junit.xml', allowEmptyResults: false } }`) → `Build web` (`npm run build:web`) → `Migrate và smoke test` (`bash ci/smoke.sh`). `archiveArtifacts 'apps/web/dist/**'` đặt trong `post { success { ... } }` của pipeline.
- [ ] **Step 2: Chốt vị trí test cố ý hỏng.** Tạo tạm `apps/api/src/zz_ci_fail.test.js`; `npx vitest list` phải liệt kê nó (khớp `include` trong `vitest.config.js`); `npx vitest run` phải fail đúng test đó; xóa tệp.
- [ ] **Step 3: Chạy đúng các lệnh `sh` tại worktree.** Expected: 229 test đạt, có `reports/junit.xml`, build web được, smoke đạt. `grep -c triggers Jenkinsfile` → 0.
- [ ] **Step 4: Commit:** `ci: Jenkins pilot pipeline (no polling)`.

---

### Task 6: StockSenseVN: nghiệm thu Mốc 1

- [ ] **Step 1: [Chủ repo] Xin xác nhận push.** Chỉ khi Task 1 và 3 đã đạt. Đưa `git log origin/feature/tuanhm-work..ci-jenkins --stat`. Ghi SHA nguồn trong yêu cầu. Được đồng ý: `git push origin <SHA>:refs/heads/feature/tuanhm-work`.
- [ ] **Step 2: [UI] Tạo job `stocksense`:** Pipeline script from SCM, Git `https://github.com/TuanJS-TEC/StockSenseVN.git`, branch `*/feature/tuanhm-work`, Script Path `Jenkinsfile`, không trigger, không tham số. Disable job `stocksense-backend`.
- [ ] **Step 3: Cold build (Build Now).** Expected: `SUCCESS` trên `ci-agent`; log có SHA bằng SHA đã push; JUnit 229 test; có artifact; log smoke có `--- Đạt`. Ghi thời gian, đặt timeout = làm tròn lên của 3 lần thời gian đó.
- [ ] **Step 4: [UI] Build đỏ.** Job tạm `stocksense-fail-check`: Pipeline script, dán `Jenkinsfile` pilot với **đúng hai sửa đổi**: (1) `checkout scm` → `git url: <cùng URL>, branch: 'feature/tuanhm-work'` rồi `sh 'git checkout --detach <SHA pilot>'`; (2) thêm ngay sau đó một stage ghi `apps/api/src/zz_ci_fail.test.js` chứa một test `expect(1).toBe(2)`. Không trigger. Expected: `FAILURE`; log cho thấy đúng `zz_ci_fail.test.js` được thu thập và fail; trang Test có đúng 1 ca fail; không có artifact; các stage sau Test bị bỏ qua.
- [ ] **Step 5: Dọn khi fail và abort.** Trong job tạm, đổi sửa đổi (2) thành chèn `exit 1` vào `ci/smoke.sh` sau khi API lên (chỉ trong workspace) → `FAILURE`. Chạy lại, đổi thành `sleep 600` và bấm Abort → `ABORTED`. Sau mỗi lần, chạy job kiểm trên agent (máy ảo dùng riêng cho CI): không còn `/tmp/ci-stocksense-*/run.*`; các PID script đã ghi không còn; thêm `if pgrep -af "postgres.*ci-stocksense|apps/api/src/server[.]js"; then exit 1; fi` như lớp kiểm phụ. Nếu abort để sót, chạy build `stocksense` kế tiếp phải tự dọn và đạt; ghi đúng điều quan sát được.
- [ ] **Step 6: [UI] Xóa job `stocksense-fail-check`.** Kiểm `git -C ../StockSenseVN status --short` y hệt Task 4 step 1 và `crontab -l` không đổi. Ghi báo cáo Mốc 1.

---

### Task 7: StockSenseVN: bật polling, nghiệm thu Mốc 2

- [ ] **Step 1:** Thêm `triggers { pollSCM('H/5 * * * *') }` vào `Jenkinsfile`; commit riêng `ci: poll feature/tuanhm-work`.
- [ ] **Step 2: [Chủ repo]** Xác nhận, push. **[UI]** Build Now để Jenkins nạp cấu hình. Expected: `SUCCESS`; trang cấu hình job hiện Poll SCM.
- [ ] **Step 3: [Chủ repo]** Xác nhận rồi push một thay đổi hợp lệ tiếp theo (thêm mục "CI" ngắn vào `README.md`: chạy gì, ở đâu). Expected: trong khoảng 5 phút có build "Started by an SCM change", SHA trong log bằng SHA vừa push, `SUCCESS`. Ghi riêng thời gian chờ agent.

---

### Task 8: AI_Core: marker `needs_data` và cổng JUnit

**Files:** Create `tests/conftest.py`, `tests/test_needs_data.py`, `ci/check_junit.py`, `tests/test_ci_check_junit.py`; Modify `pyproject.toml` (đăng ký marker) và 7 tệp test: `tests/fusion/{test_alignment,test_direction,test_live}.py`, `tests/models/mmf/{test_mmf_frame,test_mmf_fundamentals,test_mmf_fund_quarter,test_mmf_variants}.py`, cùng `tests/prices/test_sessions.py`.

**Interfaces:** Produces: `@pytest.mark.needs_data("data/…", …)` (chỉ nhận chuỗi tương đối, nằm dưới `data/` sau khi chuẩn hóa; đối số khác → `pytest.UsageError`; đường dẫn tính từ `config.rootpath`; thiếu **bất kỳ** đường dẫn nào → skip với lý do `thiếu dữ liệu: <đường dẫn>`).

Cổng JUnit cũng đỏ khi: XML hỏng, `failures` hoặc `errors` > 0, số đếm không phải số nguyên không âm, `skipped` > `tests`. Chỉ cộng các `testsuite` lá (không có `testsuite` con). `python ci/check_junit.py <xml> [--no-skips]` → mã 0 đạt, 1 hỏng và in lý do.

- [ ] **Step 0: Ghi mốc trên máy có dữ liệu, trước khi sửa gì** (phép đo riêng). Trong một bản sao trong scratchpad, **chép** (không symlink) phần `data/` mà test đọc; chạy hai lệnh test trong `CLAUDE.md` với `--junitxml`; lưu số đạt, skip, fail và danh sách ca skip.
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


@pytest.mark.parametrize("args", ["", "1", "'x.csv'", "'/etc/hostname'", "'data/../pyproject.toml'", "'data'"])
def test_bad_marker_argument_is_an_error(pytester, args):
    r = run(pytester, None, f"import pytest\n@pytest.mark.needs_data({args})\ndef test_x(): pass\n")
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


@pytest.mark.parametrize("xml,code", [
    ("<testsuites", 1),
    ('<testsuite tests="3" failures="1" errors="0" skipped="0"/>', 1),
    ('<testsuite tests="3" failures="0" errors="1" skipped="0"/>', 1),
    ('<testsuite tests="x" failures="0" errors="0" skipped="0"/>', 1),
    ('<testsuite tests="1" failures="0" errors="0" skipped="2"/>', 1),
    ('<testsuite tests="-1" failures="0" errors="0" skipped="0"/>', 1),
    ("<testsuites/>", 1),
    # nút tổng hợp và nút con: chỉ cộng lá, nên đây là 0 ca thực chạy
    ('<testsuite tests="9" failures="0" errors="0" skipped="0"><testsuite tests="2" failures="0" errors="0" skipped="2"/></testsuite>', 1),
])
def test_bad_or_nested_reports(tmp_path, xml, code):
    path = tmp_path / "r.xml"
    path.write_text(xml)
    assert subprocess.run([sys.executable, SCRIPT, path]).returncode == code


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

**Files:** Create `requirements/ci-torch.txt`, `requirements/ci.txt`, `requirements/ci-mmf.txt`, `ci/pg.sh`, `ci/test.sh`, `ci/check_partition.py`, `Jenkinsfile`; Modify `CLAUDE.md`. Bước 1–2 chạy song song với Task 8.

**Interfaces:** Consumes: `ci/check_junit.py`. Produces: `bash ci/test.sh pg|base|mmf` với `CI_VENV`, `CI_VENV_MMF` là thư mục venv; ghi `reports/<suite>.xml`.

- [ ] **Step 1: Viết requirements** (phiên bản lấy từ `.venv` chỉ là **ứng viên** cho tới khi cài sạch thành công). `ci-torch.txt`: chỉ `torch==2.14.1+cpu`, cài bằng lệnh riêng `pip install --index-url https://download.pytorch.org/whl/cpu -r requirements/ci-torch.txt`; không mở index phụ cho phần còn lại. `ci.txt` (cài sau, từ PyPI): `pandas==2.3.3 numpy==2.3.5 pyarrow==26.0.0 scipy==1.18.1 scikit-learn==1.9.1 joblib==1.6.0 transformers==5.20.2 accelerate==1.15.0 selectolax==1.0.1 beautifulsoup4==4.15.0 requests==2.34.2 psycopg[binary]==3.3.8 pytest==9.1.1 streamlit==1.66.1 vnfinancialdata==0.1.2` (mỗi gói một dòng). `ci-mmf.txt`: `-r ci.txt`, `shap==0.54.1 lime==0.2.0.1 slicer==0.0.8 scikit-image==0.26.0 imageio==2.38.1 tifffile==2026.11.8 lazy-loader==0.6`.
- [ ] **Step 2: Cài sạch tại máy làm kiểm tra sớm** (hai venv mới trong scratchpad từ `/usr/bin/python3.14`, `pip install --no-cache-dir -r …`, `pip install --no-deps -e <clone sạch>`, `pip check`). Expected: `pip check` sạch; `torch.__version__` có `+cpu`, `torch.version.cuda is None`, `pip freeze` không có gói `nvidia-*` (chỉ `cuda.is_available() == False` thì chưa đủ); import được mọi gói bên thứ ba mà `ai_core` và `tests` dùng; một test đại diện chạy tensor CPU đạt. Thiếu import (ứng viên: `matplotlib`, `vnstock==4.0.9`) thì chỉ thêm gói mà một test thật sự cần, ghim theo `.venv`, và ghi lý do. Bản `+cpu` không có cho Python 3.14 thì dừng và báo.
- [ ] **Step 3: Viết `ci/pg.sh`** cùng hợp đồng với Task 4 (khác: biến xuất ra là `STOCKSENSE_TEST_DATABASE_URL`, cùng giá trị `DATABASE_URL`) **và `ci/test.sh`:** `set -euo pipefail`; suite `pg` = `tests/fusion/test_stocksense.py tests/fusion/test_stocksense_news.py` (tự `ci_cleanup_stale`, `ci_pg_start`, kiểm đúng database, `trap ci_pg_stop EXIT`; `check_junit.py --no-skips`), chạy bằng `$CI_VENV`; suite `base` = `tests/prices tests/news tests/models/volcast tests/models/rangecast tests/fusion/test_board.py tests/test_architecture.py tests/test_live_schedule.py tests/test_paths.py`, bằng `$CI_VENV`; suite `mmf` = `tests` trừ (`--ignore`) mọi đường dẫn của hai suite kia, bằng `$CI_VENV_MMF`. Mỗi suite: `-rs --strict-markers --junitxml=reports/<suite>.xml`, rồi `check_junit.py`. Tên suite khác → thoát 2.
- [ ] **Step 3b: Viết `ci/check_partition.py` và `bash ci/test.sh partition`:** `pytest --collect-only -q` cho từng suite (đúng venv của nó) và cho toàn bộ `tests` bằng `$CI_VENV_MMF`; hợp ba tập node ID phải bằng tập toàn bộ, giao từng cặp phải rỗng, không tập nào rỗng. Thử: thêm tạm một `--ignore` vào suite `mmf` → đỏ và in node ID bị sót.
- [ ] **Step 4: Chạy ba suite trên clone sạch bằng venv mới.** Expected: cả ba thoát 0; `pg` có 0 skip, và danh sách ca chạy chứa đủ 33 ca từng skip (đối chiếu theo tên). Đây là lần đầu 33 ca này chạy: ca nào fail thì dùng superpowers:systematic-debugging và báo, không skip nó.
- [ ] **Step 5: Thử cổng:** `STOCKSENSE_TEST_DATABASE_URL` bị `unset` bên trong suite `pg` (sửa tạm) → đỏ vì `--no-skips`; khôi phục.
- [ ] **Step 6: Viết `Jenkinsfile`** theo Global Constraints, timeout tạm 60 phút, không `triggers`. Stage: `Lấy code` → `Môi trường` (hai venv mới trong workspace, `--no-cache-dir`, cài `ci-torch.txt` trước, `pip check`, in `pip freeze` ra `reports/freeze-*.txt`) → `Phân hoạch suite` (`bash ci/test.sh partition`) → `PostgreSQL` → `Test nền` → `Test mmf`, mỗi stage test có `post { always { junit testResults: 'reports/<suite>.xml', allowEmptyResults: false } }`. Stage `Môi trường` bắt đầu lấy mẫu `free -m` 5 giây một lần vào tệp; `post { always }` của pipeline dừng lấy mẫu, in đỉnh RAM đã dùng, `du -sh .`, `df -h /`; archive `reports/freeze-*.txt` khi thành công.
- [ ] **Step 7: Cập nhật `CLAUDE.md`** mục test: ba suite và cách chạy; ba loại kết quả (bắt buộc đã chạy; cần dữ liệu được phép skip; kiểm định model **không** thuộc CI v1); sửa số test mong đợi theo số đo ở Task 8 (số cũ `258 passed + 22 skipped` đã lỗi thời).
- [ ] **Step 8: Commit:** `ci: AI_Core Jenkins pilot (no polling)`.

---

### Task 10: AI_Core: nghiệm thu pilot rồi polling

- [ ] **Step 1: [Chủ repo]** Xác nhận push; đưa `git log origin/multimodal-decision..HEAD --stat` (gồm cả commit tài liệu). Ghi SHA nguồn trong yêu cầu. `git push origin <SHA>:refs/heads/multimodal-decision`.
- [ ] **Step 2: [UI] Job `ai-core`:** như Task 6 step 2 với repo AI-Core-for-stock-predict, branch `*/multimodal-decision`.
- [ ] **Step 3: Cold build.** Expected: `SUCCESS`; ba báo cáo JUnit; `pg` 0 skip; log có SHA, phiên bản Python, đỉnh RAM, đĩa dùng. **Báo số đo cho chủ dự án để chốt cấu hình máy ảo**, đặt timeout theo thời gian đo bằng một commit `Jenkinsfile` được xem lại và push có xác nhận (cũng áp dụng cho Task 6 step 3).
- [ ] **Step 4: [UI] Build đỏ** bằng job tạm `ai-core-fail-check`, đúng hai sửa đổi như Task 6 step 4; test cố ý sai ghi vào `tests/prices/test_zz_ci_fail.py` (`def test_zz(): assert False`). Expected: `FAILURE` ở stage `Test nền`, báo cáo có đúng 1 fail, không archive. Thêm một lần Abort trong stage `PostgreSQL` (chèn `sleep 600` vào test tạm của suite `pg`) và kiểm dọn như Task 6 step 5. Xóa job tạm.
- [ ] **Step 5:** Kiểm working tree và `crontab -l` vận hành không đổi do CI. Ghi báo cáo Mốc 1.
- [ ] **Step 6: Polling:** như Task 7 (commit riêng → push có xác nhận → Build Now → push hợp lệ tiếp theo, thay đổi là dòng trạng thái CI trong `CLAUDE.md` → build đúng SHA).
