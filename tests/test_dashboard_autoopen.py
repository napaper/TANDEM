"""The dashboard may open on a desk. It must never open on a VM.

`should_open` is a pure function of the environment, so the whole guard can be
exercised without a browser being involved anywhere. Nothing in this file opens
a window: if a test ever did, it would pop up in CI, which is exactly the
failure mode the guard exists to prevent.
"""
import sys

import pytest

from tandem.reporting import autoopen


@pytest.fixture
def desk(monkeypatch):
    """A local interactive session: no batch or remote markers, stdout a tty."""
    for var in autoopen._BATCH_ENV + autoopen._REMOTE_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    return monkeypatch


class TestItOpensOnALocalDesk:
    def test_plain_local_session_opens(self, desk):
        decision, reason = autoopen.should_open()
        assert decision is True
        assert "local interactive" in reason


class TestItStaysShutEverywhereElse:
    @pytest.mark.parametrize("var", autoopen._BATCH_ENV)
    def test_batch_environment_blocks(self, desk, var):
        desk.setenv(var, "1")
        decision, reason = autoopen.should_open()
        assert decision is False
        assert var in reason

    @pytest.mark.parametrize("var", autoopen._REMOTE_ENV)
    def test_remote_session_blocks(self, desk, var):
        desk.setenv(var, "10.0.0.1 22 10.0.0.2 33000")
        decision, reason = autoopen.should_open()
        assert decision is False
        assert var in reason

    def test_headless_linux_blocks(self, desk):
        desk.setattr(sys, "platform", "linux")
        desk.delenv("DISPLAY", raising=False)
        desk.delenv("WAYLAND_DISPLAY", raising=False)
        decision, reason = autoopen.should_open()
        assert decision is False
        assert "DISPLAY" in reason

    def test_linux_with_a_display_is_fine(self, desk):
        desk.setattr(sys, "platform", "linux")
        desk.setenv("DISPLAY", ":0")
        assert autoopen.should_open()[0] is True

    def test_piped_output_blocks(self, desk):
        desk.setattr(sys.stdout, "isatty", lambda: False, raising=False)
        decision, reason = autoopen.should_open()
        assert decision is False
        assert "not a terminal" in reason

    def test_windows_without_display_is_not_headless(self, desk):
        # DISPLAY is a POSIX notion. Judging Windows by it would switch the
        # feature off on the one machine it is meant for.
        desk.setattr(sys, "platform", "win32")
        desk.delenv("DISPLAY", raising=False)
        assert autoopen.should_open()[0] is True


class TestTheFlagWins:
    def test_no_open_beats_a_friendly_environment(self, desk):
        assert autoopen.should_open(explicit=False) == (False, "--no-open")

    def test_open_beats_a_hostile_environment(self, desk):
        desk.setenv("CI", "1")
        desk.setattr(sys.stdout, "isatty", lambda: False, raising=False)
        decision, reason = autoopen.should_open(explicit=True)
        assert decision is True
        assert "forced" in reason


class TestBuildingIsSeparateFromOpening:
    def test_missing_results_builds_nothing(self, tmp_path):
        assert autoopen.build_and_maybe_open(tmp_path) is None

    def test_headless_still_gets_a_dashboard_just_no_window(self, desk, tmp_path, capsys):
        """The point of the split: a VM run is not denied its dashboard."""
        (tmp_path / "multi_stage_results.json").write_text("{}", encoding="utf-8")
        desk.setenv("CI", "1")
        opened = []
        desk.setattr(autoopen, "open_path", lambda p: opened.append(p) or True)
        built = []
        desk.setattr("tandem.reporting.dashboard.write_dashboard",
                     lambda d: built.append(d) or (d / "dashboard.html"))

        result = autoopen.build_and_maybe_open(tmp_path)

        assert built == [tmp_path], "dashboard must still be written"
        assert opened == [], "nothing may be opened in a batch environment"
        assert result == tmp_path / "dashboard.html"
        assert "not opened" in capsys.readouterr().out

    def test_local_session_opens_exactly_once(self, desk, tmp_path):
        (tmp_path / "multi_stage_results.json").write_text("{}", encoding="utf-8")
        opened = []
        desk.setattr(autoopen, "open_path", lambda p: opened.append(p) or True)
        desk.setattr("tandem.reporting.dashboard.write_dashboard",
                     lambda d: (d / "dashboard.html"))

        autoopen.build_and_maybe_open(tmp_path)

        assert opened == [tmp_path / "dashboard.html"], "exactly one popup per run"
