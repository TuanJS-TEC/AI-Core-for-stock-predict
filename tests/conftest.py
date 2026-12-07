"""needs_data("data/...", ...): skip a test only when a data file it declares is absent (a clean CI checkout).
A declared file that exists but is empty or broken still runs the test, so the test fails."""
import os

import pytest


def _declared(item, mark):
    ok = mark.args and not mark.kwargs and all(
        isinstance(p, str) and not os.path.isabs(p) and os.path.normpath(p).startswith("data" + os.sep)
        for p in mark.args)
    if not ok:
        raise pytest.UsageError(f"{item.nodeid}: needs_data takes one or more relative paths under data/, got "
                                f"{mark.args!r} {mark.kwargs!r}")
    return mark.args


def pytest_collection_modifyitems(config, items):
    for item in items:
        paths = [p for mark in item.iter_markers("needs_data") for p in _declared(item, mark)]
        # lexists: a dangling link counts as present, so the test runs and fails instead of skipping
        missing = [p for p in paths if not os.path.lexists(config.rootpath / p)]
        if missing:
            item.add_marker(pytest.mark.skip(reason="thiếu dữ liệu: " + ", ".join(missing)))
