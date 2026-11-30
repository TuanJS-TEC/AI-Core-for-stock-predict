"""ci/ram.sh: peak RAM of a CI build, to size the agent VM."""
import os
import subprocess
import time
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "ci" / "ram.sh"


def ram(tmp_path, action):
    env = {**os.environ, "CI_RAM_DIR": str(tmp_path), "CI_RAM_INTERVAL": "0.1"}
    # capture_output with a timeout: a sampler that keeps the pipes open would hang the Jenkins sh step
    return subprocess.run(["bash", str(SCRIPT), action], env=env, capture_output=True, text=True, timeout=5)


def samples(tmp_path):
    log = tmp_path / "ram.log"
    return log.read_text().split() if log.exists() else []


def test_report_gives_the_peak_and_ends_the_sampler(tmp_path):
    assert ram(tmp_path, "start").returncode == 0
    deadline = time.time() + 5
    while len(samples(tmp_path)) < 2 and time.time() < deadline:
        time.sleep(0.05)
    assert len(samples(tmp_path)) >= 2 and all(s.isdecimal() and int(s) > 0 for s in samples(tmp_path))
    with open(tmp_path / "ram.log", "a") as f:
        f.write("999999999\n")                       # a known peak, followed by lower samples
    time.sleep(0.3)
    r = ram(tmp_path, "report")
    assert r.returncode == 0 and "đỉnh RAM đã dùng: 999999999 MB" in r.stdout, r.stdout + r.stderr
    time.sleep(0.3)
    after = len(samples(tmp_path))
    time.sleep(0.4)
    assert len(samples(tmp_path)) == after           # stopped


def test_report_without_samples_is_not_an_error(tmp_path):
    r = ram(tmp_path, "report")
    assert r.returncode == 0 and "không có mẫu" in r.stdout, r.stdout + r.stderr


def test_unknown_action_is_an_error(tmp_path):
    assert ram(tmp_path, "nope").returncode == 2
