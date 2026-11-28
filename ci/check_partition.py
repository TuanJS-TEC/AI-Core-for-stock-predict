"""CI gate: python ci/check_partition.py <all.txt> <suite.txt>...   (each file: `pytest --collect-only -q` output)

Every suite must collect something, no test may be in two suites, and together they must equal the full set,
so a wrong --ignore cannot silently drop tests while all stages stay green."""
import sys
from pathlib import Path


def node_ids(path):
    return {line.strip() for line in Path(path).read_text().splitlines() if line.startswith("tests/") and "::" in line}


def problems(everything, suites):
    """everything: set of node ids; suites: {name: set}. Yields human-readable reasons."""
    seen = set()
    for name, ids in suites.items():
        if not ids:
            yield f"suite {name} không thu thập được test nào"
        for node in sorted(ids & seen):
            yield f"chạy hai lần (có trong suite {name}): {node}"
        seen |= ids
    for node in sorted(everything - seen):
        yield f"không suite nào chạy: {node}"
    for node in sorted(seen - everything):
        yield f"không có trong tập đầy đủ: {node}"


def main(argv):
    if len(argv) < 2:
        print("check_partition: cách dùng: check_partition.py <all.txt> <suite.txt>...")
        return 2
    everything, suites = node_ids(argv[0]), {Path(p).stem: node_ids(p) for p in argv[1:]}
    found = list(problems(everything, suites))
    for reason in found[:20]:
        print(f"check_partition: {reason}")
    sizes = ", ".join(f"{name}={len(ids)}" for name, ids in suites.items())
    print(f"check_partition: {'HỎNG, ' + str(len(found)) + ' lỗi' if found else 'đạt'}: tất cả={len(everything)}, {sizes}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
