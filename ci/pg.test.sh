#!/bin/bash
# Safety tests for ci/pg.sh: it deletes directories and kills processes, so prove what it will NOT touch.
# Run: bash ci/pg.test.sh   (needs the PostgreSQL 18 binaries; uses its own state directory)
set -uo pipefail
cd "$(dirname "$0")/.."
export CI_STATE="/tmp/ci-aicore-test-$$"
SLEEPERS=()
FAILED=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; FAILED=1; }
check() { local name=$1; shift; if "$@" >/dev/null 2>&1; then ok "$name"; else bad "$name"; fi; }
# refused <name> <message> <command>: the command must fail AND say why (a missing function must not count as a refusal)
refused() { local name=$1 msg=$2 out rc; shift 2; out=$("$@" 2>&1); rc=$?; if [ "$rc" != 0 ] && grep -q "$msg" <<<"$out"; then ok "$name"; else bad "$name (rc=$rc: $out)"; fi; }
sh_pg() { bash -c "set -euo pipefail; source ci/pg.sh; $1"; }   # one "CI run" = one shell
alive() { [ -r "/proc/$1/stat" ] && ! grep -q ') Z ' "/proc/$1/stat"; }
cleanup_all() {
  for p in "${SLEEPERS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  for d in "$CI_STATE"/run.*/data; do [ -d "$d" ] && /usr/lib/postgresql/18/bin/pg_ctl -D "$d" -m immediate stop >/dev/null 2>&1; done
  rm -rf -- "${CI_STATE:?}" "${CI_STATE:?}.link"
}
trap cleanup_all EXIT

out=$(sh_pg 'ci_lock; ci_pg_start >/dev/null; psql -X -v ON_ERROR_STOP=1 "$DATABASE_URL" -At -c "select current_database()" -c "show listen_addresses"; ci_pg_stop' 2>&1)
check "start gives database ci_test with no TCP listener" test "$out" = "ci_test"
check "stop removes the run directory" bash -c '! compgen -G "$CI_STATE/run.*"'

# A run that dies without cleaning up (kill -9, lost agent): server and API process stay behind.
sleep 300 & SLEEPERS+=($!); api=$!
sh_pg "ci_lock; ci_pg_start >/dev/null; ci_record_pid api $api" >/dev/null 2>&1
check "leftover run directory exists" bash -c 'compgen -G "$CI_STATE/run.*"'
check "the left-behind server does not keep the lock" sh_pg 'ci_lock'
out=$(sh_pg 'ci_lock; ci_cleanup_stale' 2>&1)
check "cleanup reports the leftover" grep -q 'dọn phần sót' <<<"$out"
check "cleanup removes the leftover directory" bash -c '! compgen -G "$CI_STATE/run.*"'
sleep 1
check "cleanup stops the recorded process" bash -c "! { [ -r /proc/$api/stat ] && ! grep -q ') Z ' /proc/$api/stat; }"

# A pid record whose start time or boot id differs belongs to some other process: leave it alone.
for field in 2 3; do
  sleep 300 & other=$!; SLEEPERS+=($other)
  sh_pg "ci_lock; ci_pg_start >/dev/null; ci_record_pid api $other; awk -v f=$field '{\$f=\$f \"9\"; print}' \"\$CI_PG_DIR/api.pid\" > \"\$CI_PG_DIR/t\"; mv \"\$CI_PG_DIR/t\" \"\$CI_PG_DIR/api.pid\"" >/dev/null 2>&1
  out=$(sh_pg 'ci_lock; ci_cleanup_stale' 2>&1)
  check "record with changed field $field: leftover is still cleaned" grep -q 'dọn phần sót' <<<"$out"
  check "record with changed field $field does not kill the process" alive "$other"
done

# While another run holds the lock, a second one must fail and must not clean anything.
bash -c 'set -euo pipefail; source ci/pg.sh; ci_lock; ci_pg_start >/dev/null; exec sleep 20' >/dev/null 2>&1 & holder=$!   # exec: one process holds the lock; SLEEPERS+=($holder)
for _ in $(seq 1 100); do psql_ready=$(compgen -G "$CI_STATE/run.*/.s.PGSQL.5432" || true); [ -n "$psql_ready" ] && break; sleep 0.2; done
refused "second run cannot take the lock" "đang giữ khóa" sh_pg 'ci_lock; ci_cleanup_stale'
check "the first run's directory is untouched" bash -c 'compgen -G "$CI_STATE/run.*/.s.PGSQL.5432"'
kill "$holder" 2>/dev/null; wait "$holder" 2>/dev/null
sh_pg 'ci_lock; ci_cleanup_stale' >/dev/null 2>&1

# If PostgreSQL cannot be confirmed stopped, PGDATA stays.
fake=$(mktemp -d /tmp/ci-fakepg.XXXXXX); printf '#!/bin/sh\nexit 0\n' > "$fake/pg_ctl"; chmod +x "$fake/pg_ctl"
mkdir -p -m 700 "$CI_STATE/run.stuck/data"
refused "cleanup fails when stop cannot be confirmed" "không xác nhận được" env PGBIN="$fake" bash -c 'set -euo pipefail; source ci/pg.sh; ci_lock; ci_cleanup_stale'
check "PGDATA is kept" test -d "$CI_STATE/run.stuck/data"
rm -rf -- "${fake:?}" "$CI_STATE/run.stuck"

mkdir -p "$CI_STATE" && ln -s "$CI_STATE" "$CI_STATE.link"
refused "a symlinked state directory is refused" "không dùng được" env CI_STATE="$CI_STATE.link" bash -c 'set -euo pipefail; source ci/pg.sh; ci_lock'

# A server that cannot start (here: socket path over the ~107 byte limit) must show why before cleanup removes its log.
long="$CI_STATE/$(printf 'x%.0s' $(seq 1 90))"; mkdir -p "$CI_STATE"
refused "a failed start shows the server log" "Unix-domain socket path" env CI_STATE="$long" bash -c 'set -euo pipefail; source ci/pg.sh; ci_lock; trap ci_pg_stop EXIT; ci_pg_start'

[ "$FAILED" = 0 ] && echo "--- pg.test.sh: đạt" || { echo "--- pg.test.sh: HỎNG"; exit 1; }
