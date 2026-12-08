"""audit.py: per run, which text files the agent actually opened, tool counts, turns, cost, anything outside its dir."""
import json, re, sys
from pathlib import Path
S = Path("/tmp/claude-1000/s/114238221641/scratchpad/ablation")
key = json.load(open(S / "key.json"))
out = {}
for rid, k in key.items():
    t = S / "runs" / rid / "transcript.jsonl"
    if not t.exists():
        continue
    opened, outside, bashes, res = set(), set(), [], {}
    for line in t.open():
        e = json.loads(line)
        if e.get("type") == "result":
            res = {"turns": res.get("turns", 0) + (e.get("num_turns") or 0), "cost": round(res.get("cost", 0) + (e.get("total_cost_usd") or 0), 3),
                   "secs": res.get("secs", 0) + round((e.get("duration_ms") or 0) / 1000), "results": res.get("results", 0) + 1}
        if e.get("type") != "assistant":
            continue
        for b in e["message"].get("content", []):
            if b.get("type") != "tool_use":
                continue
            i = b["input"]
            paths = [i.get("file_path"), i.get("path"), i.get("pattern") if b["name"] == "Glob" else None]
            if b["name"] == "Bash":
                bashes.append(i["command"])
                paths += re.findall(r"[\w./~-]+\.(?:md|json)\b", i["command"])
            for p in filter(None, paths):
                rel = p.split(f"abl_runs/{rid}/")[-1]
                if p.startswith("/") and f"abl_runs/{rid}" not in p:
                    outside.add(p)
                if rel.endswith(".md") or "docs" in rel:
                    opened.add(rel)
    out[rid] = {**k, **res, "docs_opened": sorted(opened), "outside": sorted(outside), "n_bash": len(bashes)}
json.dump(out, open(S / "audit.json", "w"), indent=1)
for rid, v in sorted(out.items(), key=lambda x: (x[1]["task"], x[1]["cond"], x[1]["rep"])):
    print(v["task"], v["cond"], v["rep"], v.get("turns"), v.get("cost"), v.get("secs"), v["docs_opened"], v["outside"])
