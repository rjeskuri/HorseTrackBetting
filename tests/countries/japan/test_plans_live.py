"""Ticket #820: one plan per race, from the plan family's leaderboard rows and the live ensemble.

Contract pinned here for `horsetrack.countries.japan.board.plans_live` (the coder implements what
these tests call; `build_best_bets`'s `plans` are in test_best_bets.py, the page in
test_best_bets_page.py):

- `race_plan(race, *, rows, board, models, now, inputs=None, names=None) -> dict`:
  - `race`: the card as a `predicted_final.RaceInput` (its race_id and `brackets`, horse ->
    bracket); `board`: the race's projected (predicted final) `RaceBoard`, its `post_utc` set;
    `models`: the `ShadowModels` (`ordering` for the Place, Quinella and bracket chances,
    `ensemble` the pointer's `EnsembleEntry` or None); `now`: an aware datetime; `inputs`: the
    race's ensemble member inputs (`ensemble_live.member_inputs_live`'s frame) or None; `names`:
    horse number -> name from the card log.
  - The checkpoint is `best_bets.checkpoint_for` of the minutes from `now` to `board.post_utc`
    (decision.yaml's primary_min as the final minute); the rows read are T-11's at T-11 and T-6's
    at T-6 and at the final checkpoint.
  - Candidates: `rows` of a `japan-plans-*` family, selection `predicted_final@T-k`, kind "rule"
    (no placebo comparator), not descriptive, with a shrunk return, n >= 100 and n_meetings >= 20.
    The variant in the option id ('<family>/<pool>|cover<n>|k<k>@T-<k>', '-' for none) gives the
    plan's (pool, cover_n, k).
  - p is `ensemble_live.ensemble_p(inputs, models.ensemble.fit, q_proj=...)` at q = the board's
    1/Win odds over its Win runners (the projected board: the stack's fit predicts at ln q_proj).
    The plan is the candidate of the highest shrunk return whose `betting.plans.build_plan`
    (model chances from `plans.model_chances` on p, crowd chances from `plans.crowd_chances` on
    the board, the board's Win runners the starters, `race.brackets`) buys something. A cover +
    upside variant is a candidate only when its shrunk return is above that of the upside-only row
    of the same pool, k and checkpoint.
  - Returns {"plan": {...}, "reason": None}, or {"plan": None, "reason": <non-empty text>} when
    there is no plan: no ensemble entry, no inputs, an ensemble that cannot be formed
    (`MissingInput`, whose text is the reason), or no candidate buying on the board.
  - `plan`: pool, cover_n (int or None), k (float or None), option_id, shrunk_per_100,
    return_per_100, ci_lo, ci_hi, n, n_meetings, variants_searched (the row's), provisional
    (`models.ensemble.provisional`), tickets [{"pool", "combination", "horses"}] (combination the
    feed's text, "7" or "3,7" or brackets "2,7"; horses [{"no", "name"}] in combination order for
    a horse pool), and cost_yen = the number of tickets x betting.yaml's flat_stake_yen, read at
    each call.

Every row, board and fit is synthetic (best_bets_fakes.py, "plans (#820)"); every expected ticket
is worked out by hand there (`ref_tickets`), from p read by `ensemble_live_fakes.reference_p`.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from horsetrack.core import config as core_config
from horsetrack.core import paths
from horsetrack.countries.japan.board.ensemble_live import MissingInput, ensemble_p
from horsetrack.countries.japan.board.snapshot import RaceBoard
from horsetrack.countries.japan.models.v0.shadow_values import ShadowModels
from horsetrack.countries.japan.research import predicted_final as pf

# isort: split
import best_bets_fakes as fx
import ensemble_live_fakes as elf
from decision_fakes import shipped_primary_min
from shadow_fakes import FakeWin

UTC = timezone.utc


class _Module:
    """`plans_live`, imported at first use: until the ticket creates it each test fails on its own
    (ImportError) instead of the whole file failing to collect."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("horsetrack.countries.japan.board.plans_live"), name)


pl = _Module()


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(d))
    return d


# --------------------------------------------------------------------------- the race

POST = datetime(2025, 11, 29, 3, 25, tzinfo=UTC)
RACE_ID = "jra:2025-11-29:NAK:07"
WIN = {1: 3.2, 2: 4.5, 3: 6.0, 4: 8.5, 5: 11.0, 6: 15.0, 7: 22.0, 8: 30.0, 9: 45.0, 10: 80.0}
BRACKETS = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 7, 9: 8, 10: 8}  # JRA's draw of 10
NAMES = {h: f"Synthetic Runner {chr(64 + h)}" for h in WIN}
_Q = fx.normalised_inverse(WIN)
QUIN = {c: round(max(1.0, 0.775 / v), 1) for c, v in fx.harville_pairs(_Q).items()}
BRACKET = {c: round(max(1.0, 0.775 / v), 1) for c, v in fx.bracket_pairs(_Q, BRACKETS).items()}

# the board feature per scenario: p_h / q_h = exp(x_h) / sum q exp(x) (best_bets_fakes)
BOOSTS = {
    "strong": {9: 1.3},  # horse 9 at ~3.5 x its crowd chance; every pair and bracket with it too
    "mid": {6: 0.4},  # horse 6 at ~1.45 x: upside at 1.1 and 1.25, none at 1.5 or 2
    "two": {4: 0.4, 8: 1.26},  # 8 above 2 x, 4 between 1.25 and 1.5 x; 4 jumps the crowd's 3
    "none": {},  # p = q: no upside at any k
}
WIN_KS = (1.1, 1.25, 1.5, 2.0)


def board() -> RaceBoard:
    at = POST - timedelta(minutes=12)
    return RaceBoard(
        race_id=RACE_ID,
        post_utc=POST,
        at_utc=at,
        capture_utc=at,
        final=False,
        win=dict(WIN),
        place={},
        wide={},
        totals={},
        scratched=frozenset(),
        quinella=dict(QUIN),
        bracket=dict(BRACKET),
    )


def card() -> pf.RaceInput:
    return pf.RaceInput(
        race_id=RACE_ID,
        race_date=POST.date(),
        meeting_id=RACE_ID.rsplit(":", 1)[0],
        race_class="C1",
        surface="turf",
        boards={},
        final=None,
        paid=pd.DataFrame(columns=["race_id", "pool", "combination", "dividend", "is_refund"]),
        brackets=dict(BRACKETS),
    )


def models(*, provisional: bool = True, ensemble="steered") -> ShadowModels:
    entry = fx.ensemble_entry(provisional=provisional) if ensemble == "steered" else ensemble
    return ShadowModels(
        win=FakeWin(),
        ordering=fx.HARVILLE,
        nowcast=fx.make_nowcast(),
        ids={"win": "win-a1", "ordering": fx.HARVILLE.fit_id, "nowcast": fx.FIT_ID},
        ensemble=entry,
    )


def inputs(scenario: str, checkpoint: int = 11) -> pd.DataFrame:
    return fx.steered_inputs(WIN, checkpoint, BOOSTS[scenario])


def p_of(scenario: str, checkpoint: int = 11) -> dict[int, float]:
    return fx.reference_p(inputs(scenario, checkpoint), fx.steered_fit(), WIN)


def tickets_by_hand(scenario: str, pool: str, cover_n, k, checkpoint: int = 11) -> set:
    return fx.ref_tickets(
        pool, cover_n, k, p_of(scenario, checkpoint),
        win=WIN, quinella=QUIN, bracket=BRACKET, brackets=BRACKETS,
    )  # fmt: skip


def at(checkpoint: int | str) -> datetime:
    """A `now` at T-11 (15 min out), T-6 (4 min out) or the final checkpoint (inside the
    shipped primary_min)."""
    if checkpoint == 11:
        return POST - timedelta(minutes=15)
    if checkpoint == 6:
        return POST - timedelta(minutes=4)
    return POST - timedelta(minutes=shipped_primary_min()) + timedelta(seconds=30)


def plan_for(rows, scenario: str, *, when=11, checkpoint=11, **kw) -> dict:
    kw.setdefault("models", models())
    kw.setdefault("inputs", inputs(scenario, checkpoint))
    kw.setdefault("names", dict(NAMES))
    return pl.race_plan(card(), rows=list(rows), board=board(), now=at(when), **kw)


def _premises() -> None:
    """The scenarios do what their comments say, read by hand (never by the code under test)."""
    margin = 0.02
    for name in BOOSTS:
        p = p_of(name)
        assert math.isclose(sum(p.values()), 1.0, rel_tol=1e-9), name
        ratios = [
            *fx.upside_ratios("WIN", p, win=WIN).values(),
            *fx.upside_ratios("QUINELLA", p, win=WIN, quinella=QUIN).values(),
            *fx.upside_ratios(
                fx.BRACKET_Q, p, win=WIN, bracket=BRACKET, brackets=BRACKETS
            ).values(),
        ]
        for r in ratios:  # no ratio sits on a k: the expected tickets do not hang on rounding
            assert all(abs(r - k) > margin for k in WIN_KS), (name, r)
    win_mid = fx.upside_ratios("WIN", p_of("mid"), win=WIN)
    assert {c for c, r in win_mid.items() if r >= 1.25} == {(6,)}
    assert max(win_mid.values()) < 1.5
    assert not tickets_by_hand("mid", "QUINELLA", None, 1.5)
    assert tickets_by_hand("mid", "QUINELLA", None, 1.25)
    assert tickets_by_hand("strong", "WIN", None, 2.0) == {("WIN", "9")}
    assert tickets_by_hand("two", "WIN", None, 2.0) == {("WIN", "8")}
    assert sorted(p_of("two"), key=lambda h: -p_of("two")[h])[:3] == [1, 2, 4]
    for k in WIN_KS:
        assert not tickets_by_hand("none", "WIN", None, k), k
        assert not tickets_by_hand("none", "QUINELLA", None, k), k


_premises()


def check_plan(
    got: dict, row, tickets: set, *, provisional: bool, stake: int | None, where=""
) -> None:
    assert set(got) >= {"plan", "reason"}, (where, sorted(got))
    assert got["reason"] is None, (where, got["reason"])
    plan = got["plan"]
    assert plan is not None, where
    assert plan["option_id"] == row.option_id, (where, plan["option_id"], row.option_id)
    variant = row.option_id.split("/", 1)[1]
    pool, cover, k = variant.split("@")[0].split("|")
    assert plan["pool"] == pool, where
    cover_n = None if cover == "cover-" else int(cover.removeprefix("cover"))
    k_value = None if k == "k-" else float(k.removeprefix("k"))
    assert plan["cover_n"] == cover_n, (where, plan["cover_n"])
    assert (plan["k"] is None) if k_value is None else math.isclose(plan["k"], k_value), where
    for name in ("shrunk_per_100", "return_per_100", "ci_lo", "ci_hi"):
        assert math.isclose(plan[name], getattr(row, name)), (where, name, plan[name])
    assert (plan["n"], plan["n_meetings"]) == (row.n, row.n_meetings), where
    assert plan["variants_searched"] == row.variants_searched, where
    assert plan["provisional"] is provisional, where
    keys = [(t["pool"], t["combination"]) for t in plan["tickets"]]
    assert len(keys) == len(set(keys)), (where, keys)
    assert set(keys) == tickets, (where, sorted(keys), sorted(tickets))
    for t in plan["tickets"]:
        if t["pool"] == fx.BRACKET_Q:
            continue
        horses = [int(h) for h in t["combination"].split(",")]
        assert [h["no"] for h in t["horses"]] == horses, (where, t)
        assert [h["name"] for h in t["horses"]] == [NAMES[h] for h in horses], (where, t)
    expected_cost = None if stake is None else len(tickets) * stake
    assert plan["cost_yen"] == expected_cost, (where, plan["cost_yen"], len(tickets))


# --------------------------------------------------------------------------- the chosen plan


def ladder(checkpoint: int = 11, **shrunk) -> list:
    """WIN k2 > Quinella k1.25 > WIN k1.1, upside only, at T-`checkpoint`."""
    values = {"win2": 150.0, "quin125": 120.0, "win11": 105.0, **shrunk}
    return [
        fx.plan_row("WIN", None, 2.0, values["win2"], checkpoint=checkpoint, n=412, meetings=57),
        fx.plan_row("QUINELLA", None, 1.25, values["quin125"], checkpoint=checkpoint,
                    raw=161.0, variants=300),
        fx.plan_row("WIN", None, 1.1, values["win11"], checkpoint=checkpoint, n=100, meetings=20),
    ]  # fmt: skip


TOP_CASES = [
    # (id, scenario, rows, when (now's checkpoint), rows' checkpoint, expected (pool, cover, k))
    ("strong: the top row buys", "strong", ladder(), 11, 11, ("WIN", None, 2.0)),
    ("two: the top row buys", "two", ladder(), 11, 11, ("WIN", None, 2.0)),
    ("mid: the top row buys nothing", "mid", ladder(), 11, 11, ("QUINELLA", None, 1.25)),
    ("strong: another leaderboard", "strong", ladder(quin125=160.0), 11, 11,
     ("QUINELLA", None, 1.25)),
    ("mid: two rows buy nothing", "mid", ladder(quin125=96.0, win11=104.0) +
     [fx.plan_row("QUINELLA", None, 1.5, 130.0)], 11, 11, ("WIN", None, 1.1)),
    ("mid at T-6: T-6's rows", "mid", ladder() + ladder(6, win11=125.0), 6, 6,
     ("WIN", None, 1.1)),
    ("mid at the final checkpoint: T-6's rows", "mid", ladder() + ladder(6, win11=125.0),
     "final", 6, ("WIN", None, 1.1)),
]  # fmt: skip


@pytest.mark.parametrize(
    ("scenario", "rows", "when", "checkpoint", "want"),
    [c[1:] for c in TOP_CASES],
    ids=[c[0] for c in TOP_CASES],
)
def test_the_top_ranked_plan_that_buys_on_the_board_is_chosen(
    scenario, rows, when, checkpoint, want
):
    """One plan: the eligible plan row of the highest shrunk return at the current checkpoint
    whose plan buys something on the board with the ensemble's p; a top row buying nothing is
    skipped for the next. Placebo twins, descriptive pairing rows, rows under the thresholds or
    unmeasured, other families' rows and the other checkpoint's rows never count, though each
    ranks above every candidate here."""
    rows = rows + fx.plan_distractors(checkpoint)
    got = plan_for(rows, scenario, when=when, checkpoint=checkpoint)
    pool, cover_n, k = want
    option = fx.plan_option(pool, cover_n, k, checkpoint)
    (row,) = [r for r in rows if r.option_id == option]
    tickets = tickets_by_hand(scenario, pool, cover_n, k, checkpoint)
    assert tickets, "premise: the expected plan buys"
    check_plan(got, row, tickets, provisional=True, stake=fx.flat_stake_shipped(), where=option)


def test_no_plan_row_buying_on_the_board_gives_a_reason_and_no_plan():
    """p = q: no upside-only plan buys at any k, so there is no plan, and the entry says why; an
    empty leaderboard likewise."""
    upside_only = (("WIN", 2.0), ("QUINELLA", 1.25), ("WIN", 1.1))
    rows = [fx.plan_row(pool, None, k, 150.0 - 10 * i) for i, (pool, k) in enumerate(upside_only)]
    for case, these in (("no buyer", rows + fx.plan_distractors(11)[:2]), ("no rows", [])):
        got = plan_for(these, "none")
        assert got["plan"] is None, (case, got["plan"])
        assert isinstance(got["reason"], str) and got["reason"].strip(), (case, got)


# --------------------------------------------------------------------------- the cover rule


COVER_CASES = [
    # (id, scenario, rows (pool, cover_n, k, shrunk, checkpoint), expected (pool, cover_n, k))
    ("cover above its upside-only row is kept", "mid",
     [("WIN", 1, 1.25, 130.0, 11), ("WIN", None, 1.25, 110.0, 11),
      ("QUINELLA", None, 1.25, 100.0, 11)],
     ("WIN", 1, 1.25)),
    ("upside only above the cover is the plan", "mid",
     [("WIN", 1, 1.25, 130.0, 11), ("WIN", None, 1.25, 135.0, 11)],
     ("WIN", None, 1.25)),
    ("a cover below an upside-only row that buys nothing is still dropped", "mid",
     [("WIN", None, 2.0, 140.0, 11), ("WIN", 1, 2.0, 130.0, 11),
      ("QUINELLA", None, 1.25, 100.0, 11)],
     ("QUINELLA", None, 1.25)),
    ("only the same k's upside-only row counts", "mid",
     [("WIN", None, 1.5, 140.0, 11), ("WIN", 2, 1.25, 130.0, 11),
      ("WIN", None, 1.25, 120.0, 11)],
     ("WIN", 2, 1.25)),
    ("only the same checkpoint's upside-only row counts", "mid",
     [("WIN", None, 1.25, 150.0, 6), ("WIN", 1, 1.25, 130.0, 11),
      ("WIN", None, 1.25, 110.0, 11)],
     ("WIN", 1, 1.25)),
    ("only the same pool's upside-only row counts", "mid",
     [("WIN", None, 1.5, 160.0, 11), ("QUINELLA", 3, 1.5, 125.0, 11),
      ("QUINELLA", None, 1.5, 105.0, 11)],
     ("QUINELLA", 3, 1.5)),
    ("a Quinella cover above its upside-only row", "strong",
     [("QUINELLA", 2, 1.5, 125.0, 11), ("QUINELLA", None, 1.5, 105.0, 11),
      ("WIN", None, 1.1, 100.0, 11)],
     ("QUINELLA", 2, 1.5)),
    ("a Quinella cover below its upside-only row", "two",
     [("QUINELLA", None, 2.0, 135.0, 11), ("QUINELLA", 3, 2.0, 125.0, 11)],
     ("QUINELLA", None, 2.0)),
    ("a bracket cover above its upside-only row", "strong",
     [("BRACKET_QUINELLA", 3, 1.25, 118.0, 11), ("BRACKET_QUINELLA", None, 1.25, 90.0, 11)],
     ("BRACKET_QUINELLA", 3, 1.25)),
    ("a bracket cover below its upside-only row", "two",
     [("BRACKET_QUINELLA", 3, 2.0, 118.0, 11), ("BRACKET_QUINELLA", None, 2.0, 121.0, 11)],
     ("BRACKET_QUINELLA", None, 2.0)),
]  # fmt: skip


@pytest.mark.parametrize(
    ("scenario", "specs", "want"), [c[1:] for c in COVER_CASES], ids=[c[0] for c in COVER_CASES]
)
def test_cover_only_when_its_row_beats_upside_only(scenario, specs, want):
    """The owner's rule (2026-11-29): a cover + upside variant is the plan only when its row
    ranks above the upside-only row of the same pool, k and checkpoint; otherwise it is passed
    over, even when that upside-only row buys nothing on the board."""
    rows = [fx.plan_row(pool, n, k, s, checkpoint=c) for pool, n, k, s, c in specs]
    got = plan_for(rows + fx.plan_distractors(11), scenario)
    pool, cover_n, k = want
    (row,) = [r for r in rows if r.option_id == fx.plan_option(pool, cover_n, k, 11)]
    tickets = tickets_by_hand(scenario, pool, cover_n, k)
    assert tickets, "premise: the expected plan buys"
    if cover_n is not None:  # the cover adds tickets the upside alone would not buy
        assert tickets - tickets_by_hand(scenario, pool, None, k), "premise: the cover adds"
    stake = fx.flat_stake_shipped()
    check_plan(got, row, tickets, provisional=True, stake=stake, where=row.option_id)


# --------------------------------------------------------------------------- the cost


def use_flat_stake(request, tmp_path, yen: int) -> None:
    """Point the config at a copy of the shipped Japan config whose betting.yaml names `yen` as
    the flat stake; restored at teardown."""
    countries = tmp_path / f"countries-stake-{yen}"
    shutil.copytree(Path(core_config._COUNTRIES) / "japan" / "config",
                    countries / "japan" / "config")  # fmt: skip
    path = countries / "japan" / "config" / "betting.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["flat_stake_yen"] = yen
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    before = core_config._COUNTRIES

    def restore() -> None:
        core_config._COUNTRIES = before
        core_config.load_country_yaml.cache_clear()
        core_config.load_source.cache_clear()

    request.addfinalizer(restore)
    core_config._COUNTRIES = countries
    core_config.load_country_yaml.cache_clear()
    core_config.load_source.cache_clear()


COST_CASES = [  # (scenario, (pool, cover_n, k)): plans of 1 to many tickets
    ("strong", ("WIN", None, 2.0)),
    ("two", ("WIN", 2, 1.25)),
    ("mid", ("QUINELLA", None, 1.25)),
    ("strong", ("QUINELLA", 3, 2.0)),
    ("strong", ("BRACKET_QUINELLA", 4, 1.5)),
]


def test_cost_is_tickets_times_the_flat_stake(request, tmp_path):
    """cost_yen = the plan's tickets x betting.yaml's flat_stake_yen: the shipped value, and
    another value once the owner changes the file (read at each call, never a constant)."""
    counts = set()
    for stake in (fx.flat_stake_shipped(), 300, 2500):
        if stake != fx.flat_stake_shipped():
            use_flat_stake(request, tmp_path, stake)
        for scenario, (pool, cover_n, k) in COST_CASES:
            row = fx.plan_row(pool, cover_n, k, 140.0)
            rows = [row]
            if cover_n is not None:
                rows.append(fx.plan_row(pool, None, k, 100.0))
            tickets = tickets_by_hand(scenario, pool, cover_n, k)
            counts.add(len(tickets))
            got = plan_for(rows, scenario)
            where = f"{scenario} {row.option_id} at {stake} yen"
            check_plan(got, row, tickets, provisional=True, stake=stake, where=where)
    assert len(counts) >= 4, counts  # premise: the plans differ in size


# --------------------------------------------------------------------------- honest gaps


def _missing_text(inputs_frame: pd.DataFrame, fit: dict) -> str:
    """MissingInput's text for these inputs, from ensemble_live itself (the feed's status)."""
    with pytest.raises(MissingInput) as caught:
        ensemble_p(inputs_frame, fit, q_proj={h: 1.0 / o for h, o in WIN.items()})
    return str(caught.value)


def test_a_race_without_an_ensemble_figure_has_no_plan_and_says_why():
    """No ensemble entry, no member inputs, a live fit without member fits, or an input missing
    for a runner: no plan, and a reason (MissingInput's text where the ensemble raised it). The
    same race with the ensemble has a plan, so the gap is the ensemble's."""
    rows = ladder() + fx.plan_distractors(11)
    ok = plan_for(rows, "strong")
    assert ok["plan"] is not None and ok["reason"] is None

    bare = elf.live_fit(3, member_fits=False)
    holed = inputs("strong")
    holed.loc[holed["horse_no"] == 4, fx.BOARD_FEATURE] = float("nan")
    cases = {
        "no ensemble entry": dict(models=models(ensemble=None)),
        "no member inputs": dict(inputs=None),
        "no member fits": dict(models=models(ensemble=fx.ensemble_entry(fit=bare))),
        "an input missing": dict(inputs=holed),
    }
    texts = {
        "no member fits": _missing_text(inputs("strong"), bare),
        "an input missing": _missing_text(holed, fx.steered_fit()),
    }
    for case, kw in cases.items():
        got = plan_for(rows, "strong", **kw)
        assert got["plan"] is None, (case, got["plan"])
        reason = got["reason"]
        assert isinstance(reason, str) and reason.strip(), (case, got)
        if case in texts:
            assert reason == texts[case], (case, reason, texts[case])


def test_provisional_follows_the_ensemble_pointer():
    """The plan's provisional flag is the pointer's ensemble entry's, not a constant."""
    rows = ladder()
    for flag in (True, False):
        got = plan_for(rows, "strong", models=models(provisional=flag))
        row = rows[0]
        check_plan(got, row, tickets_by_hand("strong", "WIN", None, 2.0), provisional=flag,
                   stake=fx.flat_stake_shipped(), where=f"provisional {flag}")  # fmt: skip


# --------------------------------------------------------------------------- flat only (#1051)

FLAT_ONLY = "flat only (owner 2026-12-01)"


def test_jump_races_get_no_ensemble_plan():
    """Owner 2026-12-01, "get jumps out of the ensemble": a race whose card surface is a jump has
    no plan, whatever the rows and the ensemble would say, and the reason is "flat only (owner
    2026-12-01)". The same race on turf or dirt, with the same rows, board and inputs, has its
    plan as before, so the surface alone is the difference; no other surface is held back."""
    cases = (
        ("strong", 11, 11),
        ("two", 11, 11),
        ("mid", 6, 6),
        ("mid", 6, "final"),
    )
    for scenario, checkpoint, when in cases:
        rows = ladder() + ladder(6, win11=125.0) + fx.plan_distractors(checkpoint)
        where = (scenario, checkpoint, when)
        flat = []
        for surface in ("turf", "dirt", "jump"):
            got = pl.race_plan(
                dataclasses.replace(card(), surface=surface),
                rows=rows,
                board=board(),
                now=at(when),
                models=models(),
                inputs=inputs(scenario, checkpoint),
                names=dict(NAMES),
            )
            if surface == "jump":
                assert got == {"plan": None, "reason": FLAT_ONLY}, (where, got)
            else:
                assert got["plan"] is not None and got["reason"] is None, (where, surface, got)
                flat.append(got)
        assert flat[0] == flat[1], where  # turf and dirt agree: the plan is the surface's alone

    # a flat race that has no ensemble keeps its own reason: flat-only is not every gap's text
    got = plan_for(ladder(), "strong", models=models(ensemble=None))
    assert got["plan"] is None and got["reason"] and got["reason"] != FLAT_ONLY
