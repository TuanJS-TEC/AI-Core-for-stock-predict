#!/bin/bash
# Peak RAM used on the machine during a CI build: bash ci/ram.sh start|report
# Measures the whole agent (total minus available), which is what sizes the VM.
set -euo pipefail
dir=${CI_RAM_DIR:-reports}
case "${1:-}" in
  start)
    mkdir -p "$dir"
    touch "$dir/ram.run"
    # The loop ends when ram.run disappears (report, or the next build's deleteDir): nothing has to be killed.
    nohup bash -c 'while [ -f "$1/ram.run" ]; do free -m | awk "/^Mem:/ {print \$2 - \$7}" >> "$1/ram.log"; sleep "$2"; done' \
      ci-ram "$dir" "${CI_RAM_INTERVAL:-5}" >/dev/null 2>&1 &
    ;;
  report)
    rm -f "$dir/ram.run"
    if [ -s "$dir/ram.log" ]; then
      echo "đỉnh RAM đã dùng: $(sort -n "$dir/ram.log" | tail -1) MB ($(wc -l < "$dir/ram.log") mẫu)"
    else
      echo "đỉnh RAM: không có mẫu"
    fi
    ;;
  *)
    echo "cách dùng: bash ci/ram.sh start|report" >&2
    exit 2
    ;;
esac
