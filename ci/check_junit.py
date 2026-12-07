"""CI gate for one JUnit report: python ci/check_junit.py <report.xml> [--no-skips]

pytest exits 0 when every test was skipped, so a required suite must also prove that it ran something.
"""
import sys
import xml.etree.ElementTree as ET


def check(path, no_skips=False):
    """Why the report is not acceptable, or None."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as e:
        return f"không đọc được báo cáo {path}: {e}"
    total = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for suite in root.iter("testsuite"):
        if suite.find(".//testsuite") is not None:
            continue   # an aggregate node: counting it and its children would count twice
        counts = {key: suite.get(key, "") for key in total}
        if not all(value.isdecimal() for value in counts.values()):
            return f"số đếm không hợp lệ: {counts}"
        if int(counts["skipped"]) > int(counts["tests"]):
            return f"skipped lớn hơn tests: {counts}"
        for key, value in counts.items():
            total[key] += int(value)
    if total["failures"] or total["errors"]:
        return f"có test hỏng: {total}"
    if total["tests"] - total["skipped"] <= 0:
        return f"không có test nào thực sự chạy: {total}"
    if no_skips and total["skipped"]:
        return f"suite bắt buộc có test bị skip: {total}"
    return None


def main(argv):
    if not 1 <= len(argv) <= 2 or argv[1:] not in ([], ["--no-skips"]):
        print("check_junit: cách dùng: check_junit.py <report.xml> [--no-skips]")
        return 2
    problem = check(argv[0], no_skips=len(argv) == 2)
    print(f"check_junit: {argv[0]}: {problem or 'đạt'}")
    return 1 if problem else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
