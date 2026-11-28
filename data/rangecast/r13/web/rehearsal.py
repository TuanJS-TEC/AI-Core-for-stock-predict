import json, os, secrets, shutil, socket, sqlite3, subprocess, sys, time, urllib.request, http.cookiejar
from pathlib import Path
import pandas as pd

LIVE, WT, SP = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
WEB = LIVE.parent / "StockSenseVN"
R13 = LIVE / "data/rangecast/r13"
BIN, PORT, PW = "/usr/lib/postgresql/18/bin", (SP / "pgport").read_text().strip(), (SP / "pgpass").read_text().strip()
PY = str(LIVE / ".venv/bin/python")
D, NEXT = "2026-11-23", "2026-11-25"
NEW = ["BCM", "BVH", "NVL", "POW", "SHB", "SSB", "TPB", "VIB"]
url = lambda db: f"postgresql://test:{PW}@127.0.0.1:{PORT}/{db}"

def psql(db, *args, sql=None):
    r = subprocess.run([f"{BIN}/psql", "-h", "127.0.0.1", "-p", PORT, "-U", "test", "-d", db, "-qtA", "-v", "ON_ERROR_STOP=1", *args],
                       input=sql, env={**os.environ, "PGPASSWORD": PW}, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()

def new_db(name):
    for sql in (f"DROP DATABASE IF EXISTS {name}", f"CREATE DATABASE {name} TEMPLATE web"):
        psql("suite", "-c", sql)

def bridge(name, v2_db):
    """A scratch copy of the two tables push_ranges reads: live rows (read only) plus candidate v2 rows."""
    p = SP / "web" / f"{name}.db"; p.unlink(missing_ok=True)
    out = sqlite3.connect(p)
    live = sqlite3.connect(f"file:{LIVE / 'data/news/nlp.db'}?mode=ro", uri=True)
    for t in ("range_forecast", "fusion_decision"):
        out.execute(live.execute("select sql from sqlite_master where name=?", (t,)).fetchone()[0])
        rows = live.execute(f"select * from {t}").fetchall()
        out.executemany(f"insert into {t} values ({','.join('?' * len(rows[0]))})", rows)
    v2 = sqlite3.connect(f"file:{v2_db}?mode=ro", uri=True).execute("select * from range_forecast").fetchall()
    out.executemany(f"insert into range_forecast values ({','.join('?' * len(v2[0]))})", v2)
    out.commit(); out.close()
    return p

PUSH = """
import os, sys
from ai_core.fusion.stocksense import connect, push_ranges
from ai_core.news import storage
with connect(os.environ["TEST_PG"]) as pg:
    print(push_ranges(storage.connect(sys.argv[1]), pg, version=sys.argv[2], since=sys.argv[3]))
"""

def push(code_root, db, sq, version, since):
    r = subprocess.run([PY, "-c", PUSH, str(sq), version, since], cwd=code_root,
                       env={**os.environ, "PYTHONPATH": str(code_root), "TEST_PG": url(db)}, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])
    return int(r.stdout.strip().splitlines()[-1])

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); return s.getsockname()[1]

class Api:
    """The real StockSenseVN API on the throwaway database: no .env file, no SSI polling or price catch-up."""
    def __init__(self, db):
        self.port = free_port()
        env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "DATABASE_URL": url(db), "API_PORT": str(self.port),
               "PRICE_CATCHUP": "off", "LIVE_BOARD_INTERVAL_MS": "0"}
        self.log = open(SP / "web" / f"api-{db}.log", "w")
        self.p = subprocess.Popen(["node", "apps/api/src/server.js"], cwd=WEB, env=env, stdout=self.log, stderr=self.log)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close(); break
            except OSError:
                time.sleep(0.2)
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.call("/auth/login", {"email": "retail@test.invalid", "password": USER_PW})

    def call(self, path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/v1{path}", data=body and json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"} if body else {})
        return json.load(self.opener.open(req, timeout=20))["data"]

    def view(self, label):
        status, items = self.call("/market/status"), self.call("/market/board")["items"]
        shown = {i["symbol"]: i["forecasts"] for i in items if i["forecasts"]["t2"] or i["forecasts"]["t5"]}
        stale = sorted(s for s, f in shown.items() if any(x and x["stale"] for x in f.values()))
        v = {"step": label, "modelVersion": status["modelVersion"], "dataDate": status["dataDate"], "board_symbols": len(items),
             "with_forecast": len(shown), "stale": len(stale), "volatility_total": sum(self.call("/market/summary")["volatilityLevels"].values())}
        print(json.dumps(v, ensure_ascii=False))
        return v, shown

    def stop(self):
        self.p.terminate(); self.p.wait(timeout=10); self.log.close()

# ---- one retail test account in the template database
USER_PW = "Aa1!" + secrets.token_hex(12)
hashed = subprocess.run(["node", "--input-type=module", "-e",
                         f"import {{ hashPassword }} from '{WEB}/apps/api/src/auth/password.js'; console.log(await hashPassword(process.env.P));"],
                        env={**os.environ, "P": USER_PW}, cwd=WEB, capture_output=True, text=True, check=True).stdout.strip()
psql("web", "-v", f"h={hashed}", sql="DELETE FROM users WHERE email='retail@test.invalid'; INSERT INTO users(email,password_hash,role,must_change_password,email_verified_at,created_via) VALUES ('retail@test.invalid', :'h', 'retail', false, now(), 'bootstrap');")

results = []
sq = bridge("bridge", R13 / "candidate/predict.db")
expected = {(r[0], f"t{r[1]}"): (round(r[2], 6), round(r[3], 6)) for r in sqlite3.connect(sq).execute(
    "select symbol,h,lo_pct,hi_pct from range_forecast where model_version='rangecast-v2' and base_date=?", (D,))}

print("== A: step 3 (open 31 symbols) and step 4 (rollback when v1 already has a batch for that day)")
new_db("web_a"); api = Api("web_a")
results.append(api.view("A0 as live today")[0])
psql("web_a", "-f", str(R13 / "web/enable31_proposal.sql"))
results.append(api.view("A1 after enable SQL, before any price for the 8 new")[0])
# test-only price seed (thousand VND in our files, VND in the web table); real prices would come from the web's SSI sync
rows = []
for s in NEW:
    df = pd.read_parquet(R13 / f"staging/snapshots/b5bbfdba2138566c/{s}_stock.parquet").tail(130)
    rows += [f"{s}\t{str(r.time)[:10]}\t{r.open*1000:.4f}\t{r.high*1000:.4f}\t{r.low*1000:.4f}\t{r.close*1000:.4f}\ttest-seed" for r in df.itertuples()]
seed = SP / "web/price_seed.tsv"; seed.write_text("\n".join(rows) + "\n")
psql("web_a", "-c", f"\\copy daily_prices(symbol,trade_date,open,high,low,close,source) from '{seed}'")
results.append(api.view("A2 after test price seed")[0])
n = push(WT, "web_a", sq, "rangecast-v2", D)
v, shown = api.view(f"A3 push v2 for {D} (inserted {n})"); results.append(v)
got = {(s, h): (round(f[h]["range"]["lowPct"], 6), round(f[h]["range"]["highPct"], 6)) for s, f in shown.items() for h in ("t2", "t5") if f[h]}
print("   API ranges equal candidate predict.db:", got == expected, f"({len(got)} of {len(expected)} keys)")
for s in ("FPT", "VHM", "SSB"):
    d = api.call(f"/symbols/{s}")
    print(f"   /symbols/{s}: close {d['closePrice']}, t5 {d['forecasts']['t5']['range']}, baseClose {d['forecasts']['t5']['baseClose']}, news {d['forecasts']['t5']['news']['hasNews']}")
(SP / "web/api_port_a").write_text(str(api.port))
n = push(LIVE, "web_a", sq, "rangecast-v1", D)
results.append(api.view(f"A4 rollback: live v1 code pushes {D} again (inserted {n})")[0])
c = sqlite3.connect(sq)
c.execute("INSERT INTO range_forecast SELECT symbol, ?, h, close, lo_pct, hi_pct, sigma, risk_level, model_version, created_at FROM range_forecast WHERE model_version='rangecast-v1' AND base_date=?", (NEXT, D)); c.commit(); c.close()
n = push(LIVE, "web_a", sq, "rangecast-v1", NEXT)
results.append(api.view(f"A5 next session: v1 pushes {NEXT} (synthetic rows, inserted {n})")[0])
print("   batches:", psql("web_a", "-c", "select id, data_date, model_version, (select count(*) from forecast_ranges f where f.batch_id=b.id) from market_batches b order by data_date desc, id desc limit 4").replace("\n", " ; "))
api.stop()

print("== B: rollback when v1 never pushed that day")
new_db("web_b"); psql("web_b", "-c", f"DELETE FROM market_batches WHERE data_date='{D}' AND model_version='rangecast-v1'")
api = Api("web_b"); sq_b = bridge("bridge_b", R13 / "candidate/predict.db")
push(WT, "web_b", sq_b, "rangecast-v2", D); results.append(api.view("B1 v2 pushed first")[0])
n = push(LIVE, "web_b", sq_b, "rangecast-v1", D); results.append(api.view(f"B2 rollback: live v1 pushes {D} for the first time (inserted {n})")[0])
api.stop()

print("== C: first v2 day, one old symbol missing from v2 (scenario S1d)")
new_db("web_c"); api = Api("web_c"); sq_c = bridge("bridge_c", SP / "scen/S1d thieu 1 ma cu (FPT)/v2.db")
results.append(api.view("C0 as live today")[0])
n = push(WT, "web_c", sq_c, "rangecast-v2", D)
v, shown = api.view(f"C1 push v2 without FPT (inserted {n})"); results.append(v)
print("   FPT has any forecast on the board:", "FPT" in shown)
api.stop()
(SP / "web/rehearsal.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
