"""Owner decision 2026-12-11 (#1372, D19 amendment): uncapped race-day scaling with ¥100–¥10,000
per-ticket stakes in ``countries/japan/config/betting.yaml``.

Pins the end-to-end contract across:
- ``countries/japan/config/betting.yaml`` (``day_cap_yen: null``, ``flat_stake_yen: null``,
  ``min_stake_yen: 100``, ``max_stake_yen: 10000``)
- ``bets/log.py`` (``Limits``, ``CapCheck``, ``load_limits``, ``BetLog.check`` and ``record``)
- ``bets/cli.py`` and ``bets/shortlist.py`` (``check``, ``record``, ``shortlist``)
- ``bets/pat.py`` (``PlacerLimits``, ``load_placer_limits``, ``Placer._guard``)
- ``board/plans_live.py`` (``cost_yen`` is ``None`` when ``flat_stake_yen`` is ``None``)
"""

from __future__ import annotations

import sys
from datetime import date, timedelta, timezone
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from horsetrack.cli import app
from horsetrack.core import paths
from horsetrack.countries.japan.bets import pat
from horsetrack.countries.japan.bets.log import (
    BetLog,
    BetRefused,
    CapCheck,
    Limits,
    bet_log_path,
    load_limits,
)
from horsetrack.countries.japan.bets.shortlist import shortlist_text

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pat_fakes import (  # noqa: E402
    SECRETS,
    SERVICES,
    FakeBoards,
    FakeClock,
    FakeDriver,
    FakeKeychain,
    jst,
)

UTC = timezone.utc
REPO = Path(__file__).resolve().parents[4]
BETTING_YAML = REPO / "src" / "horsetrack" / "countries" / "japan" / "config" / "betting.yaml"
DAY = date(2026, 12, 5)
runner = CliRunner()


@pytest.fixture(autouse=True)
def data_dir_env(tmp_path, monkeypatch) -> Path:
    import subprocess

    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data))
    fake_kc = FakeKeychain(subprocess.run, {SERVICES[k]: SECRETS[k] for k in SERVICES})
    monkeypatch.setattr(subprocess, "run", fake_kc)
    return data


def _bet(stake: int, *, race: int = 1, horse: int = 4, day: date = DAY) -> dict:
    return {
        "race_id": f"jra:{day.isoformat()}:NAK:{race:02d}",
        "pool": "WIN",
        "combination": str(horse),
        "stake_yen": stake,
        "placed_utc": f"{day.isoformat()}T01:00:00+00:00",
    }


def test_shipped_betting_yaml_configures_uncapped_100_to_10000_scaling() -> None:
    raw = yaml.safe_load(BETTING_YAML.read_text(encoding="utf-8"))
    assert raw["day_cap_yen"] is None
    assert raw["flat_stake_yen"] is None
    assert raw["min_stake_yen"] == 100
    assert raw["max_stake_yen"] == 10_000
    assert raw["research_day_cap_yen"] is None
    assert raw["placer_test_stake_yen"] == 100
    assert raw["placer_max_tests_per_day"] == 6
    assert raw["placer_close_s"] == 60
    assert raw["placer_margin_s"] == 20
    assert raw["placer_whitelist"] == []

    limits = load_limits()
    assert limits == Limits(
        day_cap_yen=None,
        flat_stake_yen=None,
        min_stake_yen=100,
        max_stake_yen=10_000,
    )

    placer_limits = pat.load_placer_limits()
    assert placer_limits.day_cap_yen is None
    assert placer_limits.flat_stake_yen is None
    assert placer_limits.min_stake_yen == 100
    assert placer_limits.max_stake_yen == 10_000
    assert placer_limits.test_stake_yen == 100
    assert placer_limits.max_tests_per_day == 6
    assert placer_limits.whitelist == ()


def test_bet_log_uncapped_scaling_accepts_100_to_10000_and_flags_above_max() -> None:
    limits = load_limits()
    log = BetLog(bet_log_path(DAY), day=DAY, limits=limits)

    for stake in (100, 700, 4_300, 10_000):
        chk = log.check(stake)
        assert chk == CapCheck(fits=True, staked_yen=0, remaining_yen=None, off_flat=False)

    # Record ¥80,000 across 8 races (past the old ¥30,000 cap): never over_cap, never off_flat
    for r in range(1, 9):
        stored = log.record(_bet(10_000, race=r, horse=r))
        assert stored["over_cap"] is False
        assert stored["off_flat"] is False
    assert log.staked_yen() == 80_000
    assert log.check(10_000) == CapCheck(
        fits=True, staked_yen=80_000, remaining_yen=None, off_flat=False
    )

    # A manual bet above max_stake_yen (¥15,000) is still recorded as a fact, flagged off_flat=True
    assert log.check(15_000) == CapCheck(
        fits=True, staked_yen=80_000, remaining_yen=None, off_flat=True
    )
    high = log.record(_bet(15_000, race=9, horse=9))
    assert high["over_cap"] is False
    assert high["off_flat"] is True
    assert log.staked_yen() == 95_000

    # Non-JRA-unit stakes are still refused
    for invalid in (0, 50, 150, -100):
        with pytest.raises(BetRefused):
            log.check(invalid)


def test_limits_validation_rejects_invalid_min_and_max_stakes() -> None:
    with pytest.raises(ValueError, match="min_stake_yen"):
        Limits(day_cap_yen=None, flat_stake_yen=None, min_stake_yen=50, max_stake_yen=10_000)
    with pytest.raises(ValueError, match="max_stake_yen"):
        Limits(day_cap_yen=None, flat_stake_yen=None, min_stake_yen=100, max_stake_yen=10_050)
    with pytest.raises(ValueError, match="max_stake_yen"):
        Limits(day_cap_yen=None, flat_stake_yen=None, min_stake_yen=1_000, max_stake_yen=500)


def test_cli_check_record_and_shortlist_support_uncapped_scaling() -> None:
    res_chk = runner.invoke(
        app, ["japan", "bets", "check", "--date", DAY.isoformat(), "--stake", "4700"]
    )
    assert res_chk.exit_code == 0, res_chk.output
    assert "uncapped" in res_chk.output.lower()
    assert "off" not in res_chk.output.lower()

    # Record ¥40,000 across 4 bets: all exit 0
    for r in range(1, 5):
        res_rec = runner.invoke(
            app,
            [
                "japan",
                "bets",
                "record",
                "--date",
                DAY.isoformat(),
                "--race-id",
                f"jra:{DAY.isoformat()}:NAK:{r:02d}",
                "--pool",
                "WIN",
                "--combination",
                str(r),
                "--stake",
                "10000",
            ],
        )
        assert res_rec.exit_code == 0, res_rec.output
        assert "over_cap" not in res_rec.output

    # Check ¥12,000 (> max_stake_yen=10,000): still fits uncapped day, reports off_flat range notice
    res_high = runner.invoke(
        app, ["japan", "bets", "check", "--date", DAY.isoformat(), "--stake", "12000"]
    )
    assert res_high.exit_code == 0, res_high.output
    assert "10,000" in res_high.output

    # Shortlist formatting under uncapped limits
    limits = load_limits()
    text = shortlist_text(
        [],
        day=DAY,
        check=CapCheck(fits=True, staked_yen=40_000, remaining_yen=None, off_flat=False),
        limits=limits,
        played=None,
    )
    assert "uncapped" in text.lower()
    assert "10,000" in text


def test_pat_placer_supports_uncapped_variable_stakes_and_enforces_max_10000() -> None:
    post_1 = jst(DAY, 10, 5)
    post_2 = jst(DAY, 10, 35)
    post_3 = jst(DAY, 11, 5)
    pat.arm_day(DAY, now=jst(DAY, 7, 0))

    # Seed ¥60,000 already staked on the day (above legacy ¥30,000 cap)
    log = BetLog(bet_log_path(DAY), day=DAY, limits=load_limits())
    for r in range(1, 7):
        log.record(_bet(10_000, race=r, horse=r))
    assert log.staked_yen() == 60_000

    # 1. Shipped placer limits (whitelist empty): ¥100 test bet succeeds even with ¥60,000 staked
    clock = FakeClock(post_1 - timedelta(seconds=180))
    driver = FakeDriver(clock, close_shown=lambda _rid: post_1 - timedelta(seconds=60))
    placer = pat.Placer(DAY, driver=driver, clock=clock)
    boards_1 = FakeBoards(clock, post_1, lag_s=45.0)
    res_test = placer.attempt(
        pat.Selection(race_id=f"jra:{DAY.isoformat()}:HSN:01", horse_no=3, reason="favourite"),
        post_utc=post_1,
        read_board=boards_1,
        stake_yen=100,
        test=True,
    )
    assert res_test.outcome == "placed"
    assert log.staked_yen() == 60_100

    # 2. Whitelisted variable-stake played bet: ¥6,400 succeeds; ¥10,100 (> 10,000) is refused
    wl_limits = pat.PlacerLimits(
        day_cap_yen=None,
        flat_stake_yen=None,
        test_stake_yen=100,
        max_tests_per_day=6,
        close_s=60,
        margin_s=20,
        whitelist=("opt_kelly_v3",),
        min_stake_yen=100,
        max_stake_yen=10_000,
    )
    clock2 = FakeClock(post_2 - timedelta(seconds=180))
    driver2 = FakeDriver(clock2, close_shown=lambda _rid: post_2 - timedelta(seconds=60))
    placer2 = pat.Placer(DAY, driver=driver2, clock=clock2, limits=wl_limits)
    boards_2 = FakeBoards(clock2, post_2, lag_s=45.0)
    res_var = placer2.attempt(
        pat.Selection(race_id=f"jra:{DAY.isoformat()}:HSN:02", horse_no=5, reason="opt_kelly_v3"),
        post_utc=post_2,
        read_board=boards_2,
        stake_yen=6_400,
        test=False,
    )
    assert res_var.outcome == "placed"
    assert log.staked_yen() == 66_500

    clock3 = FakeClock(post_3 - timedelta(seconds=180))
    driver3 = FakeDriver(clock3, close_shown=lambda _rid: post_3 - timedelta(seconds=60))
    placer3 = pat.Placer(DAY, driver=driver3, clock=clock3, limits=wl_limits)
    boards_3 = FakeBoards(clock3, post_3, lag_s=45.0)
    res_over = placer3.attempt(
        pat.Selection(race_id=f"jra:{DAY.isoformat()}:HSN:03", horse_no=2, reason="opt_kelly_v3"),
        post_utc=post_3,
        read_board=boards_3,
        stake_yen=10_100,
        test=False,
    )
    assert res_over.outcome == "refused"
    assert driver3.submitted == []
    assert log.staked_yen() == 66_500
