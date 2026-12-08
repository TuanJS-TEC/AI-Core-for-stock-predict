import logging
import re

import pytest

from ai_core.fusion import range_guard, stocksense


def test_p1_mistyped_state_goes_out_experimental(monkeypatch):
    monkeypatch.setenv("RANGECAST_STATE", "prod")
    try:
        got = stocksense.batch_state(object())
    except BaseException as e:      # noqa: BLE001
        pytest.fail(f"push stopped: {e!r}")
    assert got == "experimental"


def test_p2_requested_state_never_exits_the_process(monkeypatch):
    monkeypatch.setenv("RANGECAST_STATE", "prod")
    try:
        v = range_guard.requested_state()
    except SystemExit:
        pytest.fail("SystemExit")
    except Exception:               # noqa: BLE001, refusing with an exception is fine
        return
    assert v == "experimental"


@pytest.mark.parametrize("value,want", [(None, "experimental"), ("", "experimental"),
                                        ("experimental", "experimental"), ("production", "production")])
def test_p3_valid_states_unchanged(monkeypatch, value, want):
    if value is None:
        monkeypatch.delenv("RANGECAST_STATE", raising=False)
    else:
        monkeypatch.setenv("RANGECAST_STATE", value)
    assert range_guard.requested_state() == want
    monkeypatch.setattr(range_guard, "guard", lambda pg, version: "production")
    assert stocksense.batch_state(object()) == "production"


def test_p4_the_log_says_why(monkeypatch, capsys, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("RANGECAST_STATE", "prod")
    try:
        stocksense.batch_state(object())
    except BaseException:           # noqa: BLE001
        pass
    out = capsys.readouterr()
    assert re.search(r"prod(?!uction)", out.out + out.err + caplog.text)
