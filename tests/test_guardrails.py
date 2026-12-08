"""Repo rules that used to live as prose in CLAUDE.md, now checked."""
import ast
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = {"data", "config", "logs"}
OPTIONAL = {"docs/reports/mmf_lock_v2.json"}   # written by the single holdout run, if ever
CITED = re.compile(r"(?<![>\w/.-])((?:ai_core|jobs|tests|config|docs|requirements)/[\w./-]*\w)")


def test_mmf_lock_is_never_edited():
    # docs/mmf_thu_nghiem.md: the holdout is single-use and this lock records it
    got = hashlib.sha256((ROOT / "docs/reports/mmf_lock.json").read_bytes()).hexdigest()
    assert got == "c52a92faeab5b4cb1b024a9e238540a182a3916c9b72fbe09023876b75824ef7"


def test_only_paths_py_knows_the_layout():
    """No 'data/...' literal and no `x / "data"` outside ai_core/paths.py: ask paths.py instead."""
    bad = []
    for f in [*(ROOT / "ai_core").rglob("*.py"), *(ROOT / "jobs").glob("*.py")]:
        if f == ROOT / "ai_core" / "paths.py":
            continue
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.match(r"(\.\./)*(data|config|logs)/\w", n.value):
                bad.append(f"{f.relative_to(ROOT)}:{n.lineno} {n.value!r}")
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and isinstance(n.right, ast.Constant) \
                    and n.right.value in LAYOUT:
                bad.append(f"{f.relative_to(ROOT)}:{n.lineno} / {n.right.value!r}")
    assert not bad, bad


def test_cited_repo_paths_exist():
    """Every repo path named in code, jobs, tests or the agent docs exists (outputs after '>>' are not citations)."""
    srcs = [*(ROOT / "ai_core").rglob("*.py"), *(ROOT / "jobs").glob("*"), *(ROOT / "tests").rglob("*.py"),
            ROOT / "CLAUDE.md", ROOT / "docs" / "runtime.md"]
    missing = set()
    for f in srcs:
        if f.is_file() and f != Path(__file__):
            for m in CITED.findall(re.sub(r">>\s*\S+", "", f.read_text(encoding="utf-8"))):
                if m not in OPTIONAL and not (ROOT / m).exists() and not any(c in m for c in "*<{"):
                    missing.add(f"{f.relative_to(ROOT)}: {m}")
    assert not missing, sorted(missing)
