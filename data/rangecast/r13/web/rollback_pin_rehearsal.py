"""Rollback with a pinned served version, on a throwaway database. Live files are only read."""
import json, os, secrets, socket, sqlite3, subprocess, sys, time, urllib.request, http.cookiejar
from pathlib import Path
LIVE, SP = Path(sys.argv[1]), Path(sys.argv[2])
WEB, WT, R13 = LIVE.parent / "StockSenseVN-pin", Path(f"{LIVE}-r13"), LIVE / "data/rangecast/r13"
BIN, PORT, PW = "/usr/lib/postgresql/18/bin", (SP / "port").read_text().strip(), (SP / "pw").read_text().strip()
PY, V1, V2 = str(LIVE / ".venv/bin/python"), "rangecast-v1", "rangecast-v2"
D, N1, N2 = "2026-11-25", "2026-11-26", "2026-11-27"          # N1, N2: synthetic copies of D's rows
url = lambda db: f"postgresql://test:{PW}@127.0.0.1:{PORT}/{db}"

def psql(db, sql):
    r = subprocess.run([f"{BIN}/psql", url(db), "-qtA", "-v", "ON_ERROR_STOP=1"], input=sql, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr)
    return r.stdout.strip()

# a scratch copy of what push_ranges reads: live v1 rows plus the real v2 shadow rows of D, plus synthetic later days
sq = SP / "bridge.db"; sq.unlink(missing_ok=True); out = sqlite3.connect(sq)
live = sqlite3.connect(f"file:{LIVE / 'data/news/nlp.db'}?mode=ro", uri=True)
for t in ("range_forecast", "fusion_decision"):
    out.execute(live.execute("select sql from sqlite_master where name=?", (t,)).fetchone()[0])
    rows = live.execute(f"select * from {t} where base_date <= ?", (D,)).fetchall()
    out.executemany(f"insert into {t} values ({','.join('?' * len(rows[0]))})", rows)
v2 = sqlite3.connect(f"file:{R13 / 'shadow/predict.db'}?mode=ro", uri=True).execute("select * from range_forecast where base_date=?", (D,)).fetchall()
out.executemany(f"insert into range_forecast values ({','.join('?' * len(v2[0]))})", v2)
for day in (N1, N2):
    out.execute("insert into range_forecast select symbol, ?, h, close, lo_pct, hi_pct, sigma, risk_level, model_version, created_at from range_forecast where base_date=?", (day, D))
out.commit(); out.close()
stored = {(r[0], r[1], r[2], f"t{r[3]}"): (round(r[4], 6), round(r[5], 6)) for r in sqlite3.connect(sq).execute(
    "select model_version, base_date, symbol, h, lo_pct, hi_pct from range_forecast")}

PUSH = """
import os, sys
from ai_core.fusion.stocksense import connect, push_ranges
from ai_core.news import storage
with connect(os.environ["TEST_PG"]) as pg:
    print(push_ranges(storage.connect(sys.argv[1]), pg, version=sys.argv[2], since=sys.argv[3]))
"""
def push(version, day):
    """Exactly one session of one version, with the code that would push it (v1: live tree, v2: R13 worktree)."""
    one = SP / "one.db"; one.unlink(missing_ok=True)
    a, b = sqlite3.connect(sq), sqlite3.connect(one); a.backup(b)
    b.execute("delete from range_forecast where not (model_version=? and base_date=?)", (version, day)); b.commit(); b.close()
    root = LIVE if version == V1 else WT
    r = subprocess.run([PY, "-c", PUSH, str(one), version, day], cwd=root, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(root), "TEST_PG": url("web"), "PYTHONDONTWRITEBYTECODE": "1"})
    if r.returncode: raise RuntimeError(r.stderr[-800:])
    return int(r.stdout.strip().splitlines()[-1])

USER_PW = "Aa1!" + secrets.token_hex(12)
hashed = subprocess.run(["node", "--input-type=module", "-e", f"import {{ hashPassword }} from '{WEB}/apps/api/src/auth/password.js'; console.log(await hashPassword(process.env.P));"],
                        env={**os.environ, "P": USER_PW}, cwd=WEB, capture_output=True, text=True, check=True).stdout.strip()
psql("web", f"INSERT INTO users(email,password_hash,role,must_change_password,email_verified_at,created_via) VALUES ('retail@test.invalid', '{hashed}', 'retail', false, now(), 'bootstrap');")
psql("web", (R13 / "web/enable31_proposal.sql").read_text())

class Api:
    def __init__(self, pin):
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "DATABASE_URL": url("web"), "API_PORT": str(self.port),
               "PRICE_CATCHUP": "off", "LIVE_BOARD_INTERVAL_MS": "0", **({"FORECAST_MODEL_VERSION": pin} if pin else {})}
        started = time.time()
        self.log = open(SP / "api.log", "a")
        self.p = subprocess.Popen(["node", "apps/api/src/server.js"], cwd=WEB, env=env, stdout=self.log, stderr=self.log)
        for _ in range(150):
            try: socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close(); break
            except OSError: time.sleep(0.1)
        self.ready_s = round(time.time() - started, 2)
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.call("/auth/login", {"email": "retail@test.invalid", "password": USER_PW})
    def call(self, path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/v1{path}", data=body and json.dumps(body).encode(), headers={"Content-Type": "application/json"} if body else {})
        return json.load(self.opener.open(req, timeout=20))["data"]
    def stop(self):
        self.p.terminate(); self.p.wait(timeout=10); self.log.close()

results = []
def settle(): time.sleep(31)      # the API keeps status 30 s and the board 10 s
def view(api, label, want_version, want_date):
    status, items = api.call("/market/status"), api.call("/market/board")["items"]
    got = {(i["symbol"], h): i["forecasts"][h] for i in items for h in ("t2", "t5") if i["forecasts"][h]}
    wrong = [k for k, f in got.items() if stored.get((status["modelVersion"], f["dataDate"], k[0], k[1])) != (round(f["range"]["lowPct"], 6), round(f["range"]["highPct"], 6))]
    one = api.call("/symbols/FPT")["forecasts"]["t5"]
    v = {"step": label, "version": status["modelVersion"], "date": status["dataDate"], "symbols": len({s for s, _ in got}),
         "stale": sum(f["stale"] for f in got.values()), "ranges_not_matching_that_version": len(wrong),
         "volatility_total": sum(api.call("/market/summary")["volatilityLevels"].values()), "FPT_detail_date": one and one["dataDate"],
         "rows_in_forecast_ranges": int(psql("web", "select count(*) from forecast_ranges"))}
    v["ok"] = v["version"] == want_version and v["date"] == want_date and not wrong and v["FPT_detail_date"] == want_date
    results.append(v); print(json.dumps(v)); return v

api = Api(None);  view(api, "0 unpinned, as live today", V1, D); api.stop()
api = Api(V1);    view(api, "1a pinned v1, cache warm", V1, D); n = push(V2, D); settle(); view(api, f"1 pinned v1, v2 pushes {D} behind it (inserted {n})", V1, D); api.stop()
api = Api(V2);    view(api, "2 switch the read path: pinned v2", V2, D); api.stop()
api = Api(V1);    view(api, f"3 SAME-DAY ROLLBACK: pinned v1 (API ready in {api.ready_s}s)", V1, D)
n = push(V2, N1); settle(); view(api, f"4 a cron still on v2 code pushes {N1} (synthetic, inserted {n})", V1, D)
n = push(V1, N1); settle(); view(api, f"5 model side back on v1 pushes {N1} (synthetic, inserted {n})", V1, N1)
n = push(V2, N2); settle(); view(api, f"6 only v2 produced for {N2}: pinned v1 stays on its last day (inserted {n})", V1, N1); api.stop()
api = Api(None);  view(api, "7 control: pin removed, newest batch wins again", V2, N2); api.stop()
print("ALL EXPECTED:", all(r["ok"] for r in results))
(SP / "results.json").write_text(json.dumps(results, indent=2))
