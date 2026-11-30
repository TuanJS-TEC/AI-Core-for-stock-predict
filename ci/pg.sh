# Same contract as StockSenseVN's ci/pg.sh (keep them in step).
# Source me. A throwaway PostgreSQL for one CI run, reachable only through a Unix socket (peer auth).
# Cleanup rules: only directories under CI_STATE, only while holding its lock, only processes whose recorded
# identity (pid, start time, boot id) still matches, and PGDATA is never removed before the server is confirmed stopped.
CI_STATE=${CI_STATE:-/tmp/ci-aicore-$(id -u)}   # short path: a Unix socket path has a ~107 byte limit
PGBIN=${PGBIN:-/usr/lib/postgresql/18/bin}

ci_lock() {
  mkdir -m 700 "$CI_STATE" 2>/dev/null || true
  if [ -L "$CI_STATE" ] || [ ! -d "$CI_STATE" ] || [ ! -O "$CI_STATE" ]; then
    echo "Lỗi: thư mục trạng thái $CI_STATE không dùng được (symlink hoặc không thuộc user này)" >&2; return 1
  fi
  exec 9>"$CI_STATE/lock"   # long-lived children must be started with 9>&- or they keep the lock after we die
  flock -n 9 || { echo "Lỗi: một lần chạy khác đang giữ khóa $CI_STATE/lock; không dọn gì" >&2; return 1; }
}

ci_proc_start() { sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | awk '{print $20}'; }   # field 22 of /proc/pid/stat
ci_boot_id() { cat /proc/sys/kernel/random/boot_id; }
ci_alive() { [ -r "/proc/$1/stat" ] && ! grep -q ') Z ' "/proc/$1/stat" 2>/dev/null; }
ci_record_pid() { printf '%s %s %s\n' "$2" "$(ci_proc_start "$2")" "$(ci_boot_id)" > "$CI_PG_DIR/$1.pid"; }

ci_stop_recorded() {   # <pid file>
  local pid start boot
  read -r pid start boot < "$1" || return 0
  [ "$boot" = "$(ci_boot_id)" ] && [ "$(ci_proc_start "$pid")" = "$start" ] || return 0   # not our process any more
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 50); do ci_alive "$pid" || return 0; sleep 0.2; done
  kill -9 "$pid" 2>/dev/null || true
}

ci_pg_state() { local rc=0; "$PGBIN/pg_ctl" -D "$1" status >/dev/null 2>&1 || rc=$?; echo "$rc"; }

ci_pg_halt() {   # <data dir>; succeeds only when the server is confirmed stopped
  [ -d "$1" ] || return 0
  [ "$(ci_pg_state "$1")" = 0 ] && { "$PGBIN/pg_ctl" -D "$1" -m immediate -w stop >/dev/null 2>&1 || true; }
  case "$(ci_pg_state "$1")" in
    3) return 0 ;;                                  # not running
    4) [ ! -e "$1/postmaster.pid" ] ;;              # not (yet) a database cluster: an interrupted initdb
    *) return 1 ;;
  esac
}

ci_remove_run() {   # <run dir>
  local record
  for record in "$1"/*.pid; do [ -f "$record" ] && ci_stop_recorded "$record"; done
  if ! ci_pg_halt "$1/data"; then
    echo "Lỗi: không xác nhận được PostgreSQL đã dừng; giữ nguyên $1" >&2; return 1
  fi
  rm -rf -- "${1:?}"
}

ci_cleanup_stale() {   # call only after ci_lock
  local run
  for run in "$CI_STATE"/run.*; do
    [ -d "$run" ] || continue
    echo "dọn phần sót: $run"
    ci_remove_run "$run" || return 1
  done
}

ci_pg_start() {   # sets CI_PG_DIR, DATABASE_URL and STOCKSENSE_TEST_DATABASE_URL
  local user actual
  user=$(id -un)
  CI_PG_DIR=$(mktemp -d "$CI_STATE/run.XXXXXX")
  "$PGBIN/initdb" -D "$CI_PG_DIR/data" -U "$user" --auth-local=peer --auth-host=reject --encoding=UTF8 --locale=C.UTF-8 >/dev/null
  "$PGBIN/pg_ctl" -D "$CI_PG_DIR/data" -l "$CI_PG_DIR/pg.log" -o "-k $CI_PG_DIR -c listen_addresses=''" -w start >/dev/null 9>&- \
    || { echo "Lỗi: PostgreSQL không khởi động được; log:" >&2; cat "$CI_PG_DIR/pg.log" >&2; return 1; }
  "$PGBIN/createdb" -h "$CI_PG_DIR" ci_test
  export DATABASE_URL="postgresql://$user@localhost/ci_test?host=$CI_PG_DIR"
  export STOCKSENSE_TEST_DATABASE_URL=$DATABASE_URL
  actual=$(psql -X -v ON_ERROR_STOP=1 "$DATABASE_URL" -Atc "select current_database() || '|' || current_setting('data_directory')")
  [ "$actual" = "ci_test|$CI_PG_DIR/data" ] || { echo "Lỗi: psql nối nhầm database: $actual" >&2; return 1; }
}

ci_pg_stop() { [ -z "${CI_PG_DIR:-}" ] && return 0; ci_remove_run "$CI_PG_DIR"; CI_PG_DIR=""; }
