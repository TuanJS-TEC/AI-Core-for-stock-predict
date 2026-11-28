#!/bin/sh
# For after 16:00 on a trading day, once live has stored its v1 rows (cron or by hand). Writes only under
# data/rangecast/r13/shadow. Exit status is shadow.py's: 1 = look at the record.
HERE=$(cd "$(dirname "$0")" && pwd)
LIVE=$(cd "$HERE/../../../.." && pwd)
WT="${LIVE}-r13"
case "$(date +%u:%H)" in
  [1-5]:15) echo "shadow: not between 15:00 and 16:00 on weekdays (the live sync uses the vendor quota)"; exit 2 ;;
esac
cd "$WT" || exit 2
VNSTOCK_TELEMETRY=0 VNSTOCK_DISABLE_AGENT_SETUP=1 VNSTOCK_AGENT_TARGETS=none PYTHONPATH="$WT" \
  "$LIVE/.venv/bin/python" jobs/sync_prices.py --stock-dir "$HERE/prices" >>"$HERE/sync.log" 2>&1
SYNC=$?
OUT=$(PYTHONPATH="$WT" "$LIVE/.venv/bin/python" "$HERE/shadow.py" "$SYNC" 2>&1)
CODE=$?
printf '=== %s sync exit %s, shadow exit %s\n%s\n' "$(date -Is)" "$SYNC" "$CODE" "$OUT" | tee -a "$HERE/run.log"
exit $CODE
