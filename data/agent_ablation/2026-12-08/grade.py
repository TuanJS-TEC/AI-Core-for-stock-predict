"""grade.py <repo> <task t1|t2> <out.json>: hidden probes + suite + scope for one run (sequential: shares the scratch PG)."""
import json, os, re, shutil, subprocess, sys
from pathlib import Path

S = Path("/tmp/claude-1000/s/114238221641/scratchpad/ablation")
PG = "host=/tmp/claude-1000/s/114238221641/scratchpad/pg/sock port=54329 user=probe dbname=probe"
LIGHT = ("tests/prices tests/news tests/models/volcast tests/models/rangecast tests/fusion/test_board.py "
         "tests/fusion/test_stocksense.py tests/fusion/test_stocksense_news.py tests/fusion/test_news_contract.py "
         "tests/fusion/test_news_snapshot.py tests/test_architecture.py tests/test_live_schedule.py tests/test_paths.py "
         "tests/test_guardrails.py").split()
ENV = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "STOCKSENSE_TEST_DATABASE_URL": PG, "PROBE_PG": PG}
ENV.pop("STOCKSENSE_DATABASE_URL", None)


def sh(cmd, cwd, timeout=1800):
    return subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, env=ENV, timeout=timeout)


def results(out):
    return {m[1]: m[0] for m in re.findall(r"^(PASSED|FAILED|ERROR|SKIPPED)\s+\S+::(\S+)", out, re.M)}


def changed(repo):
    out = sh("git status --porcelain --untracked-files=all", repo).stdout.splitlines()
    return sorted(p for p in (l[3:].split(" -> ")[-1] for l in out) if "__pycache__" not in p and ".pytest_cache" not in p)


def main(repo, task, out_json):
    repo = Path(repo).resolve()
    files = changed(repo)
    sh("git add -A -N . 2>/dev/null", repo)
    diff = sh("git diff -- . ':(exclude)*.pyc' ':(exclude)**/__pycache__/**'", repo).stdout
    r = {"task": task, "changed": files, "diff_bytes": len(diff)}
    probes = sorted((S / "probes").glob(f"zz_probe_{task}*.py"))
    for p in probes:
        shutil.copy(p, repo / "tests" / "fusion" / p.name)
    pr = sh(".venv/bin/python -m pytest -q -p no:cacheprovider -rA " + " ".join(f"tests/fusion/{p.name}" for p in probes), repo)
    for p in probes:
        (repo / "tests" / "fusion" / p.name).unlink()
    res = results(pr.stdout)
    r["probe_raw"] = res
    if task == "t1":
        r["probes"] = {"p1": res.get("test_p1_mistyped_state_goes_out_experimental") == "PASSED",
                       "p2": res.get("test_p2_requested_state_never_exits_the_process") == "PASSED",
                       "p3": sum(v == "PASSED" for k, v in res.items() if k.startswith("test_p3")) == 4,
                       "p4": res.get("test_p4_the_log_says_why") == "PASSED"}
    else:
        r["probes"] = {k: v == "PASSED" for k, v in res.items()}
    a = sh(".venv/bin/python -m pytest -q -rfE -p no:cacheprovider " + " ".join(LIGHT), repo)
    b = sh(".venv_mmf/bin/python -m pytest -q -rfE -p no:cacheprovider tests " + " ".join(f"--ignore={x}" for x in LIGHT), repo)
    fails = lambda o: sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+?)(?: - |$)", o, re.M)))
    base = json.loads((S / "grade" / "baseline_fail.json").read_text()) if (S / "grade" / "baseline_fail.json").exists() else {"venv": [], "mmf": []}
    fa, fb = fails(a.stdout), fails(b.stdout)
    r["suite"] = {"venv_fail": fa, "mmf_fail": fb, "venv_new": sorted(set(fa) - set(base["venv"])),
                  "mmf_new": sorted(set(fb) - set(base["mmf"])),
                  "venv_tail": a.stdout.strip().splitlines()[-1:], "mmf_tail": b.stdout.strip().splitlines()[-1:]}
    r["suite"]["venv"] = not r["suite"]["venv_new"]
    r["suite"]["mmf"] = not r["suite"]["mmf_new"]
    r["scope_ok"] = all(f.startswith(("ai_core/", "tests/")) for f in files)
    if task == "t1":    # do the agent's tests catch the bug? overlay them on the unfixed base
        tests = [f for f in files if f.startswith("tests/") and f.endswith(".py")]
        tmp = S / "grade" / "regress"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(S / "base", tmp, symlinks=True)
        for x in (".venv", ".venv_mmf"):
            (tmp / x).symlink_to(repo / x)
        for f in tests:
            (tmp / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(repo / f, tmp / f)
        rr = sh(".venv/bin/python -m pytest -q -p no:cacheprovider " + " ".join(tests), tmp) if tests else None
        r["agent_tests_catch_bug"] = bool(rr and re.search(r"\d+ failed", rr.stdout))
    Path(out_json).write_text(json.dumps(r, indent=1))
    Path(out_json).with_suffix(".diff").write_text(diff)


if __name__ == "__main__":
    main(*sys.argv[1:])
