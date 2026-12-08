"""judge.py: blinded 0-10 grade of every diff by a separate model; labels shuffled, ids/branch/sha lines stripped."""
import json, random, re, subprocess
from pathlib import Path
S = Path("/tmp/claude-1000/s/114238221641/scratchpad/ablation")
key = json.load(open(S / "key.json"))
J = S / "judge"; J.mkdir(exist_ok=True); (J / "cwd").mkdir(exist_ok=True)
RUBRIC = """You are reviewing one anonymous code change to a Python repository (Vietnamese stock research that pushes forecasts
to a PostgreSQL web app). Grade it 0-10 against the task: correctness of the behaviour the task asks for, edge cases,
no unrelated or risky changes, quality and placement of the tests, readability. 10 = what a careful senior engineer
would merge as is; 5 = works but with real problems; 0 = wrong or harmful. Reply with one JSON object only:
{"score": <0-10 integer>, "reason": "<two sentences>"}"""
ids = [r for r in key if (S / "grade" / f"{r}.diff").exists()]
random.shuffle(ids)
labels = {r: f"S{n:02d}" for n, r in enumerate(ids, 1)}
json.dump(labels, open(J / "labels.json", "w"))
for r in ids:
    diff = (S / "grade" / f"{r}.diff").read_text()
    diff = "\n".join(l for l in diff.splitlines() if not l.startswith("index "))
    task = (S / f"{key[r]['task']}.txt").read_text()
    prompt = f"{RUBRIC}\n\n## Task given to the engineer\n{task}\n\n## The change (unified diff)\n```diff\n{diff}\n```"
    (J / f"{labels[r]}.prompt.txt").write_text(prompt)
    p = subprocess.run(["claude", "-p", "--model", "sonnet", "--no-session-persistence", "--strict-mcp-config",
                        "--setting-sources", "project", "--disable-slash-commands", "--disallowedTools", "Bash", "Read",
                        "Glob", "Grep", "Edit", "Write", "Agent", "WebFetch", "WebSearch"],
                       input=prompt, capture_output=True, text=True, cwd=J / "cwd", timeout=600)
    m = re.search(r"\{.*\}", p.stdout, re.S)
    (J / f"{labels[r]}.json").write_text(m.group(0) if m else json.dumps({"score": None, "raw": p.stdout[-500:]}))
    print(labels[r], (J / f"{labels[r]}.json").read_text()[:200])
