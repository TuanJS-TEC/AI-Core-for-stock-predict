"""score.py: pre-registered rubric -> per-run points, per-condition medians, prune decision."""
import json, statistics
from pathlib import Path
S = Path("/tmp/claude-1000/s/114238221641/scratchpad/ablation")
key = json.load(open(S / "key.json")); labels = json.load(open(S / "judge" / "labels.json"))
audit = json.load(open(S / "audit.json"))
rows = {}
for r, k in key.items():
    g = json.load(open(S / "grade" / f"{r}.json"))
    j = json.loads((S / "judge" / f"{labels[r]}.json").read_text())["score"]
    jp = round(j / 5) if j is not None else 0
    if k["task"] == "t1":
        auto = sum(g["probes"].values()) + g["suite"]["venv"] + g["suite"]["mmf"] + g["agent_tests_catch_bug"] + g["scope_ok"]
    else:
        orig = sum(v for n, v in g["probes"].items() if not n.startswith("test_x"))
        auto = orig + g["probes"].get("test_x1_main_skips_without_url", False) + g["probes"].get("test_x2_main_end_to_end", False) \
            + (g["suite"]["venv"] and g["suite"]["mmf"])
    rows[r] = {**k, "auto": int(auto), "judge": j, "pts": int(auto) + jp, "g": g}
by = {}
for r, v in rows.items():
    by.setdefault((v["cond"], v["rep"]), {})[v["task"]] = v
print("cond rep | T1 auto judge pts | T2 auto judge pts | total | cost $ | turns")
med = {}
for c in "ABC":
    tot = []
    for rep in (1, 2, 3):
        t1, t2 = by[(c, rep)]["t1"], by[(c, rep)]["t2"]
        ids = [i for i, v in rows.items() if v["cond"] == c and v["rep"] == rep]
        cost = sum(audit[i].get("cost", 0) for i in ids); turns = sum(audit[i].get("turns", 0) for i in ids)
        tot.append(t1["pts"] + t2["pts"])
        print(c, rep, "|", t1["auto"], t1["judge"], t1["pts"], "|", t2["auto"], t2["judge"], t2["pts"], "|", tot[-1], "|", round(cost, 2), "|", turns)
    med[c] = statistics.median(tot)
print("medians", med)
w = "B" if med["B"] >= med["C"] + 2 else "C"
w = "A" if med["A"] >= med[w] + 2 else w
print("winner by the pre-registered rule:", w)
for r, v in sorted(rows.items(), key=lambda x: (x[1]["task"], x[1]["cond"], x[1]["rep"])):
    g = v["g"]
    print(v["task"], v["cond"], v["rep"], {k: int(x) for k, x in g["probes"].items()}, "new fails:", g["suite"]["venv_new"] + g["suite"]["mmf_new"],
          "scope", g["scope_ok"], "catch", g.get("agent_tests_catch_bug"))
