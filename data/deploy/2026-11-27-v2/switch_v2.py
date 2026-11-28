#!/usr/bin/env python3
"""One-time switch of the live range forecast from rangecast-v1 (15 symbols) to rangecast-v2 (31; web shows 23).
Owner approval 2026-11-26: "Duyệt chuyển v2 ngày 27/11" (docs/reports/rangecast31_release_readiness.md).

  switch_v2.py --check     preflight only, changes nothing
  switch_v2.py --go        switch; any failed step puts v1 back

Run after the 15:30 live tick of the session has pushed v1, any time before the next session closes. Order: pin the web to v1,
take data/news/live.lock, apply the code, dry-run the candidate, install it, write v2 rows, enable the 8 web symbols,
push (users still see v1), verify the v2 rows through the web's own code, then point the web at v2.
The rehearsal options point every path at throwaway copies."""
import argparse, fcntl, hashlib, json, os, shutil, signal, socket, sqlite3, subprocess, sys, time, urllib.error, urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parent
LIVE = DEPLOY.parents[2]
V1, V2 = "rangecast-v1", "rangecast-v2"
V1_SHA = "d05ff157c88dafbd2788427ebf128ce8a226ee4fb0abdeb742be7c4bdeffd332"
V2_SHA = "90918322d107d43e0408141bc9314c99100b630c57fcfe212dcf60236fd8ed7e"
OLD15 = "ACB FPT GAS HPG MBB MSN MWG SSI STB TCB VCB VIC VNM VPB VRE".split()
NEW8 = "BID CTG GVR HDB PLX SAB VHM VJC".split()
SHOWN = sorted(OLD15 + NEW8)
NODE_BIN = Path.home() / ".nvm/versions/node/v22.23.5/bin"

WEB_VIEW = """
const web = process.argv[1], pin = process.argv[2];
const { createPostgresMarketRepository } = await import(web + '/apps/api/src/market/repository.js');
const pg = (await import(web + '/node_modules/pg/lib/index.js')).default;
const pool = new pg.Pool({ connectionString: process.env.URL, options: '-c default_transaction_read_only=on' });
const repo = createPostgresMarketRepository(pool, { modelVersion: pin });
const status = await repo.status(); const out = [];
for (const item of (await repo.board()).items) for (const h of ['t2', 't5']) { const f = item.forecasts?.[h];
  if (f) out.push([item.symbol, h, f.dataDate, f.range.lowPct, f.range.highPct]); }
console.log(JSON.stringify({ version: status.modelVersion, date: status.dataDate, forecasts: out })); await pool.end();
"""


def say(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def latest_closed_session(now, holidays):
    """The newest session that has closed at `now` (machine time, Vietnam): today from 15:00 on a trading day."""
    day = now.date() if now.strftime("%H:%M") >= "15:00" else now.date() - timedelta(days=1)
    return str(np.busday_offset(day, 0, roll="backward", holidays=holidays))


def need(ok, what):
    if not ok:
        raise RuntimeError(f"requirement not met: {what}")
    say("  ok:", what)


class Switch:
    def __init__(self, a):
        self.a, self.root, self.web, self.expect = a, Path(a.root).resolve(), Path(a.web).resolve(), a.expect
        env_file = self.root / ".env"
        self.url = next(l.split("=", 1)[1].strip() for l in env_file.read_text().splitlines() if l.startswith("STOCKSENSE_DATABASE_URL="))
        self.patch, self.candidate = DEPLOY / "r13.patch", DEPLOY / "rangecast-v2.joblib"
        self.bundle = self.root / "data/rangecast/rangecast.joblib"
        self.nlp = self.root / "data/news/nlp.db"
        self.done = set()
        self.api = None

    # --- small helpers ------------------------------------------------------------------------------------------------
    def run(self, args, cwd=None, env=None, timeout=300):
        r = subprocess.run(args, cwd=cwd or self.root, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **(env or {})},
                           capture_output=True, text=True, timeout=timeout)
        if r.returncode:
            raise RuntimeError(f"{' '.join(map(str, args[:4]))} failed ({r.returncode}): {(r.stderr or r.stdout)[-900:]}")
        return r.stdout

    def py(self, *args, **env):
        return self.run([str(LIVE / ".venv/bin/python"), *args],
                        env={"PYTHONPATH": str(self.root), "STOCKSENSE_DATABASE_URL": self.url, **env})

    def sql(self, query):
        return self.run(["psql", self.url, "-At", "-F", " ", "-v", "ON_ERROR_STOP=1", "-c", query]).strip()

    def local_rows(self, db, version, day):
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        return {(s, f"t{h}"): (round(lo, 6), round(hi, 6)) for s, h, lo, hi in c.execute(
            "select symbol,h,lo_pct,hi_pct from range_forecast where model_version=? and base_date=?", (version, day))}

    def view(self, pin):
        out = self.run(["node", "--input-type=module", "-e", WEB_VIEW, str(self.web), pin], cwd=self.web,
                       env={"URL": self.url, "PATH": f"{NODE_BIN}:{os.environ['PATH']}"})
        return json.loads(out.strip().splitlines()[-1])

    def verify_view(self, version, symbols):
        v = self.view(version)
        need(v["version"] == version and v["date"] == self.expect, f"web code reads {version} for {self.expect}")
        got = {(s, h): (round(lo, 6), round(hi, 6)) for s, h, day, lo, hi in v["forecasts"] if day == self.expect}
        want = {k: x for k, x in self.local_rows(self.nlp, version, self.expect).items() if k[0] in symbols}
        need(len(want) == 2 * len(symbols) and all(got.get(k) == x for k, x in want.items()),
             f"{len(symbols)} symbols have both horizons of {version}, equal to the model's rows")

    # --- web API ------------------------------------------------------------------------------------------------------
    def api_pid_group(self):
        out = subprocess.run(["ss", "-ltnpH", f"sport = :{self.a.api_port}"], capture_output=True, text=True).stdout
        if "pid=" not in out:
            return None
        return os.getpgid(int(out.split("pid=")[1].split(",")[0]))

    def api_up(self):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{self.a.api_port}/api/v1/market/status", timeout=3)
        except urllib.error.HTTPError as e:
            return e.code == 401
        except OSError:
            return False
        return True

    def restart_api(self, pin):
        group = self.api_pid_group()
        if group:
            if group == os.getpgrp():
                raise RuntimeError("the API shares this script's process group; restart it by hand")
            os.killpg(group, signal.SIGTERM)
        for _ in range(100):
            if self.api_pid_group() is None:
                break
            time.sleep(0.1)
        env = {**os.environ, "PATH": f"{NODE_BIN}:{os.environ['PATH']}", "API_PORT": str(self.a.api_port),
               "FORECAST_MODEL_VERSION": pin}
        if self.a.rehearsal:      # no .env file: no live database, no SSI polling, no price catch-up
            cmd = ["node", "apps/api/src/server.js"]
            env.update(DATABASE_URL=self.url, PRICE_CATCHUP="off", LIVE_BOARD_INTERVAL_MS="0")
        else:
            cmd = ["npm", "run", "dev:api"]
        log = open(self.root / "logs/stocksense_api.log", "a")
        # a new session so it outlives this script; Python does not pass the lock's file descriptor on
        self.api = subprocess.Popen(cmd, cwd=self.web, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        for _ in range(150):
            if self.api_up():
                say(f"  ok: web API restarted, reading {pin}")
                return
            time.sleep(0.2)
        raise RuntimeError("the web API did not come back; see logs/stocksense_api.log")

    # --- steps --------------------------------------------------------------------------------------------------------
    def preflight(self):
        say("preflight")
        holidays = [l.split(",")[0] for l in (self.root / "config/hose_holidays.csv").read_text().splitlines()[1:] if l]
        newest = latest_closed_session(datetime.now(), holidays)
        need(self.a.rehearsal or newest == self.expect, f"{self.expect} is the newest closed session (now: {newest})")
        manifest = json.loads((self.root / "data/prices/manifest.json").read_text())["tickers"]
        stale = sorted(s for s, v in manifest.items() if v["last"][:10] != self.expect)
        need(len(manifest) == 31 and not stale, f"31 symbols synced to {self.expect} (stale: {stale[:8]})")
        need(sha(self.candidate) == V2_SHA, "candidate bundle is the accepted one")
        need(sha(self.bundle) == V1_SHA, "the live bundle is still v1")
        self.run(["git", "apply", "--check", str(self.patch)])
        need(True, "the release patch applies")
        need(len(self.local_rows(self.nlp, V1, self.expect)) == 30, f"v1 has stored its 30 rows for {self.expect}")
        n = self.sql(f"select count(*) from forecast_ranges f join market_batches b on b.id=f.batch_id "
                     f"where b.model_version='{V1}' and b.data_date='{self.expect}'")
        need(n == "30", f"the web database holds those 30 v1 rows (the way back), found {n}")
        snap = sqlite3.connect(f"file:{self.nlp}?mode=ro", uri=True).execute(
            "select count(distinct symbol) from fusion_decision where base_date=? and version='decision-v1-trend'", (self.expect,)).fetchone()[0]
        need(snap >= 20, f"news snapshots of {self.expect} exist for {snap} symbols")
        need(self.sql("select count(*) from information_schema.columns where table_name='forecast_ranges' and column_name='news_status'") == "1",
             "web migration 027 is applied")
        need(self.sql(f"select count(*) from symbols where symbol = any('{{{','.join(NEW8)}}}') and is_enabled and not analysis_enabled") == "8",
             "the 8 new web symbols exist and are not yet enabled")
        need(self.api_up(), "the web API answers")
        self.verify_view(V1, OLD15)

    def set_new8(self, on):
        self.sql(f"update symbols set analysis_enabled={'true' if on else 'false'}, updated_at=now() "
                 f"where symbol = any('{{{','.join(NEW8)}}}')")

    def switch(self):
        say("1. pin the web to v1 (what users see does not change)")
        self.done.add("pin")
        self.restart_api(V1)
        self.verify_view(V1, OLD15)
        say("2. take the live lock (waits for a running cron tick)")
        lock = open(self.root / "data/news/live.lock", "w")
        for _ in range(600):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(1)
        else:
            raise RuntimeError("the live lock stayed busy for 10 minutes")
        say("3. apply the v2 code")
        self.run(["git", "apply", str(self.patch)]); self.done.add("code")
        say("4. dry run of the candidate on live prices, into a scratch database")
        scratch = DEPLOY / "dryrun.db"; scratch.unlink(missing_ok=True)
        print(self.py("-m", "ai_core.models.rangecast.rangecast", "predict", "--bundle", str(self.candidate), "--db", str(scratch)))
        dry = self.local_rows(scratch, V2, self.expect)
        missing = sorted({s for s in SHOWN for h in ("t2", "t5") if (s, h) not in dry})
        need(not missing, f"all {len(SHOWN)} web symbols have both horizons for {self.expect} (missing: {missing})")
        say("5. install the bundle")
        shutil.copy2(self.bundle, DEPLOY / "rangecast-v1.joblib")
        tmp = self.bundle.with_name("rangecast.joblib.new"); shutil.copy2(self.candidate, tmp)
        self.done.add("bundle"); os.replace(tmp, self.bundle)
        say("6. write the v2 rows")
        print(self.py("-m", "ai_core.models.rangecast.rangecast", "predict"))
        need(self.local_rows(self.nlp, V2, self.expect) == dry, "stored v2 rows equal the dry run")
        say("7. enable the 8 web symbols and push (the web still reads v1)")
        self.done.add("enabled"); self.set_new8(True)
        print(self.py("-m", "ai_core.fusion.stocksense"))
        self.verify_view(V1, OLD15)
        say("8. check v2 through the web's own code before anyone sees it")
        self.verify_view(V2, SHOWN)
        if self.a.fail_before_flip:
            raise RuntimeError("rehearsal: forced failure before the web is pointed at v2")
        say("9. point the web at v2")
        self.restart_api(V2)
        self.verify_view(V2, SHOWN)
        say(f"SWITCHED: the web serves {V2} for {len(SHOWN)} symbols, session {self.expect}")

    def rollback(self):
        """v1 back, in an order that never leaves the web unpinned. Stored v2 rows stay (immutable); the pin hides them."""
        say("ROLLING BACK")
        steps = []
        if "bundle" in self.done:
            steps.append(("restore the v1 bundle", lambda: shutil.copy2(DEPLOY / "rangecast-v1.joblib", self.bundle)))
        if "code" in self.done:
            steps.append(("remove the v2 code", lambda: self.run(["git", "apply", "-R", str(self.patch)])))
        if "enabled" in self.done:
            steps.append(("disable the 8 symbols", lambda: self.set_new8(False)))
        if "pin" in self.done:
            steps.append(("web reads v1", lambda: self.restart_api(V1)))
        steps.append(("v1 check", lambda: self.verify_view(V1, OLD15)))
        failed = []
        for name, step in steps:
            try:
                step(); say("  done:", name)
            except Exception as e:
                failed.append(name); say("  ROLLBACK STEP FAILED:", name, repr(e))
        need(sha(self.bundle) == V1_SHA, "the live bundle is v1")
        say("ROLLED BACK to v1" if not failed else f"ROLLBACK INCOMPLETE, fix by hand: {failed}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--go", action="store_true")
    ap.add_argument("--root", default=str(LIVE))
    ap.add_argument("--web", default=str(LIVE.parent / "StockSenseVN"))
    ap.add_argument("--api-port", type=int, default=3100)
    ap.add_argument("--expect", default="2026-11-27", help="the session being switched on")
    ap.add_argument("--rehearsal", action="store_true", help="copies only: any day, API without .env")
    ap.add_argument("--fail-before-flip", action="store_true", help="rehearsal only: exercise the rollback")
    a = ap.parse_args(argv)
    if a.rehearsal and (Path(a.root).resolve() == LIVE or a.api_port == 3100):
        ap.error("--rehearsal needs a copy as --root and another --api-port")
    if (a.fail_before_flip or a.expect != "2026-11-27") and not a.rehearsal:
        ap.error("--expect and --fail-before-flip are for rehearsals")
    s = Switch(a)
    try:
        s.preflight()
    except Exception as e:
        say("PREFLIGHT FAILED, nothing was changed:", e)
        return 1
    if a.check:
        say("PREFLIGHT PASSED, nothing was changed")
        return 0
    try:
        s.switch()
    except BaseException as e:
        say("FAILED:", repr(e))
        s.rollback()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
