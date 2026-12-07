"""Ticket #1300: `market` emulates the logger's lag by time-to-post band at BET and T-3.

Contract pinned here: a carried board (JRA-VAN, Team-Nave) is out at its stamp + its pool's lag
for the band of its stamp's minutes to post ("pre_t20" m > 20, "t20_t6" 6 < m <= 20, "t6_t2"
2 < m <= 6, "t2_close" m <= 2; board.availability), read from the versioned lag file
`reports/logger-board-lag.json` (a pool's `bands`, each `{"lag_s": ...}`). A pool without bands,
and an old-format file, keep the single lag: the selection as before.

TN (2021): Team-Nave Win and Place every minute T-15 .. T-1, every board new prices. Expected
values by hand ("T-m" is m minutes before post; BET d = post - 66 s, T-3 d = post - 180 s):

- Banded file: Win {pre_t20 210, t20_t6 210, t6_t2 210, t2_close 30}, Place one lag 210.
  BET: Win T-2 is out post - 90 s (age 54); Place T-5 out post - 90 s (T-4 out post - 30 s): 234.
  T-3: Win T-4 .. T-6 (t6_t2, 210 s) are out after d, T-7 out post - 210 s: age 240 (lagging
  every board by the late tier's 30 s would give T-4, 60). Place T-7: 240.
- Old-format file (one 210 s lag): BET Win T-5 (234), T-3 Win T-7 (240).

Data: market_synth's world under tmp, HORSETRACK_DATA_DIR there. Every number is made up.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the module this ticket changes)
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
import market_synth as ms
from market_synth import Race, runner_page

NAME = "market"
BET = "BET"
BET_S = 66
HELD = date(2026, 11, 15)  # stood in as the one holdout day (no race on it)
POST_CLOSE_MIN = 1
WIN_BANDS = {"pre_t20": 210, "t20_t6": 210, "t6_t2": 210, "t2_close": 30}


def tn_win(m: int) -> tuple[float, ...]:
    return (round(2.0 + 0.1 * m, 1), round(3.0 + 0.1 * (m * m % 7), 1), round(6.0 - 0.1 * m, 1))


def tn_place(m: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lo = (round(1.2 + 0.1 * (m % 4), 1), round(1.5 + 0.1 * (m * 3 % 5), 1), 2.0)
    return lo, tuple(round(x + 0.5, 1) for x in lo)


TN = Race("jra:2021-06-05:TOK:01", "10:10", 3, 2)
for _m in range(15, 0, -1):
    TN.tn.append(runner_page("WIN", TN.t(_m), tn_win(_m)))
    TN.tn.append(runner_page("PLACE", TN.t(_m), *tn_place(_m)))


def entry(lag_s: int, bands: dict[str, int] | None = None) -> dict:
    body: dict = {"lag_s": lag_s, "post_close_min": POST_CLOSE_MIN}
    if bands is not None:
        body["bands"] = {b: {"lag_s": s, "n": 20, "fallback": None} for b, s in bands.items()}
    return body


def lag_file(kind: str) -> dict:
    if kind == "single":  # #1257's format: no version, no bands
        return {**entry(210), "statistic": "synthetic",
                "pools": {"WIN": entry(210), "PLACE": entry(210)}}  # fmt: skip
    return {
        "version": 2,
        **entry(210),
        "statistic": "synthetic",
        "pools": {"WIN": entry(210, WIN_BANDS), "PLACE": entry(210)},
    }


@pytest.fixture(scope="module", params=["banded", "single"])
def world(request, tmp_path_factory: pytest.TempPathFactory):
    """The world written once per lag file, `market` built at BET and T-3 for 2021."""
    root = (tmp_path_factory.mktemp(f"market-{request.param}") / "data").resolve()
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root))
        syn.stand_in(mp, {HELD})
        ms.write_world(root, [TN], held={HELD})
        path = Path(ms.lag_path(root))
        path.write_text(json.dumps(lag_file(request.param)), encoding="utf-8")
        for decision in (BET, "T-3"):
            build_concept(NAME, decision, 2021)
        yield request.param, root


def age(row: dict, name: str) -> float:
    assert name in row and name + "__reason" in row, f"{name}: not built"
    assert syn.isnull(row[name + "__reason"]), (name, row[name + "__reason"])
    return float(row[name])


EXPECTED = {  # (kind, decision) -> (Win board age s, Place board age s)
    ("banded", BET): (120 - BET_S, 300 - BET_S),
    ("banded", "T-3"): (420 - 180, 420 - 180),
    ("single", BET): (300 - BET_S, 300 - BET_S),
    ("single", "T-3"): (420 - 180, 420 - 180),
}


@pytest.mark.parametrize("decision", [BET, "T-3"])
def test_each_carried_board_is_out_at_its_stamp_plus_its_bands_lag(world, decision) -> None:
    kind, root = world
    got = syn.by_key(syn.read_store(root, NAME, decision, 2021))
    win, place = EXPECTED[(kind, decision)]
    for h in (1, 2, 3):
        row = got[TN.key(h)]
        assert age(row, "win_board_age_s") == pytest.approx(win), (kind, decision, h)
        assert age(row, "place_board_age_s") == pytest.approx(place), (kind, decision, h)
