#!/usr/bin/env bash

MARGIN_H=${MARGIN_H:-6}
export VNSTOCK_OAPI_SESSION_BACKEND=file
f="${VNSTOCK_OAPI_STATE_DIR:-$HOME/.local/state/vnstock-oapi}/sessions/tcbs-default.json"

hours_left() {
  python3 -c "import json,sys,time; print((json.load(open(sys.argv[1]))['expires_at']-time.time())/3600)" "$f" 2>/dev/null || echo 0
}
enough() { python3 -c "import sys; sys.exit(not float(sys.argv[1]) >= float(sys.argv[2]))" "$1" "$MARGIN_H"; }

left=$(hours_left)
if [[ $1 == --check ]]; then
  printf 'tcbs: còn %.1f giờ (ngưỡng %s)\n' "$left" "$MARGIN_H"
  enough "$left"; exit
fi
enough "$left" && exit 0
[[ -t 0 && -t 1 ]] || exit 0
vn="${VENV_6X:-$HOME/.venv_6x}/bin/vnstock"
[[ -x $vn ]] || { echo "tcbs: thiếu $vn; tạo lại: python3 -m venv ~/.venv_6x && ~/.venv_6x/bin/pip install -r requirements/vnstock6.txt" >&2; exit 1; }

printf 'Phiên TCBS %s. Nhập OTP (Ctrl+C để bỏ qua).\n' "$([[ $left == 0 ]] && echo 'chưa có hoặc đã hết hạn' || printf 'còn %.1f giờ' "$left")"
cd "$(dirname "$0")/.." || exit 1  
for _ in 1 2 3; do
  "$vn" auth tcbs && exit 0
done
echo 'Không mở được phiên TCBS; chạy lại jobs/tcbs_login.sh khi cần.' >&2
