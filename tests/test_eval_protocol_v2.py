"""Ticket #1141: the evaluation protocol v2 (epic #1136): the embargo in every selection step, the
played stake and cap in every new frozen Win spec, one board-availability rule for history,
Team-Nave and live, and the two nulls.

Contract pinned here (the coder implements what these tests call):

The embargo. A selection step for fold f (a stack fold, its label the ISO date of its test start,
so labels sort as strings) reads only rows of earlier folds whose `race_date` is on or before f's
`train_end`, the destination fold's `core.eval.folds.Fold.train_end` (not its label less the
embargo). Each selector takes it as `train_ends`, a mapping from fold label to a `datetime.date`;
left None, a selector reads the earlier folds' rows as before (the v1 rule, kept for old records):
- `watch_confirm.walk_forward_k(rows, *, ks, n_min, objective, n_boot, seed, train_ends=None)`;
- `board_shape._selector(bets, names, spec, *, train_ends=None) -> (bets, picks)`, picks a mapping
  fold -> the policy name picked;
- `move_interaction._recency_p(table, design, move, spec, extra, *, train_ends=None)
  -> (p, fits, picks)`, picks a mapping fold -> the half-life picked (None without one);
- `move_interaction._selector(candidates, races, spec, *, train_ends=None)`, its picks in the
  returned policy's `params["selector_picks"]`.
Moving an outcome inside the embargo (after f's train_end, before f) never changes f's choice;
one on f's train_end itself can.

Stake and cap as played. `watch_confirm.watch_spec(protocol=2, **overrides)`,
`board_shape.shape_spec(protocol=2, **overrides)` and `move_interaction.move_spec(protocol=2,
**overrides)` give each study's new version: a family id of its own (never an existing one), and
`family_spec(spec)` (and watch_confirm's `placebo_family_spec(spec)`) carrying `"stake_yen"` and
`"day_cap_yen"`, read from `countries/japan/config/betting.yaml` (`flat_stake_yen`,
`day_cap_yen`) when the spec is made: 1000 and 30000 today. The v1 specs (and v3 for the move
interaction) hash as they were frozen. A protocol-2 watch-confirm run settles every bet at that
stake (the ledger's stake, the record's `stake_yen`) uncapped, the cap a descriptive figure (the
owner, #1148 issuecomment-7415608179, 2026-12-05: the headline and the ledger hold every bet, the
record's `return_per_100_capped` the return under `day_cap`), and picks each fold's walk-forward
k under the embargo (`params["picks"]`); a protocol-2
board-shape run picks each policy's k_w (`params["k_w_picks"]`) and the selector's policy
(`params["picks"]`) under it too.

One availability rule. `horsetrack.countries.japan.board.availability.board_available(rows,
race_id, pool, decision_utc, *, lag_s, cutoff_utc=None)`: among the race's rows of `pool`, a
board is the rows of one stamp (a row's page clock `source_update_utc`, else its `snapshot_utc`,
floored to the minute); it is available at the first `fetched_utc` of its rows, or, for rows
without one (JRA-VAN or Team-Nave history), at its stamp + `lag_s`. The answer is the latest
board stamped at or before `cutoff_utc` (default `decision_utc`) and available by
`decision_utc`: `odds` (combination -> price, priced rows only), `stamp_utc`, `avail_utc`,
`age_s` (cutoff_utc - stamp_utc in seconds) and `skip_reason` (None with a board; otherwise a
non-empty text, with no odds and every time None). `snapshot.history_checkpoint` and
`snapshot.live_checkpoint_by_stamp` name their T-k boards by it (cutoff post - k): with the
minute post - k missing both give the board of the minute before, its `RaceBoard.stamp_utc`
that board's stamp and the new `RaceBoard.age_s` 60. Live decides at now only from the wall
clock post - k on (the history at post - k + lag): before it `live_checkpoint_by_stamp` is None.
The Team-Nave blocks `tn_late_t<k>` pick what it picks at decision post - k + lag_s, cutoff
post - k. #1147: their lag_s is Team-Nave's calibrated lag (`teamnave.parity.load_lag()`, never
the JRA-VAN lag file), each pool its own board_available call (Place never moves a Win column:
`_win_avail_utc`, `_place_stamp_utc`, `_place_age_s`, `_place_avail_utc`), the previous Win board
and the 10-minute path from the boards out by the same decision. The rule's behaviour #1141 left
untested is pinned here too: a priced fallback keeps a newer SCR (a dash is no scratch), a late
response with an older stamp never rolls the choice back, live Place newer than Win, repeated polls
of one stamp one board, and `snapshot.history_checkpoint(rule=2)`.

The nulls, `horsetrack.countries.japan.research.nulls` (`MIN_SEEDS == 20`; fewer distinct seeds
is a ValueError):
- `placebo_full_null(rows, policy, *, seeds) -> DataFrame` (seed, n_bets, return_per_100): per
  seed `policy(watch_confirm.placebo_full(rows, seed=seed))`, the policy's whole fitting and
  selection rerun on the permuted rows, its bets (stake, payout) settled;
- `odds_matched_draw(bets, candidates, *, seed, edges) -> DataFrame`: candidate rows drawn
  uniformly without replacement within each (member_fold, Win odds band) cell, as many as the bets
  hold there; a band is the first edge the `win_odds` is at or below, above the last its own;
- `odds_matched_null(bets, candidates, *, seeds, edges) -> DataFrame` (seed, n_bets,
  return_per_100): each seed's draw settled as Win bets.

Every value is synthetic; the data directory, registries and configs are temporary.
"""

from __future__ import annotations

import math
import shutil
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import config as core_config
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.registry import Registry, _spec_hash
from horsetrack.countries.japan.board import snapshot
from horsetrack.countries.japan.board.snapshot import BoardLag
from horsetrack.countries.japan.research import board_shape as bs
from horsetrack.countries.japan.research import ensemble as E
from horsetrack.countries.japan.research import move_interaction as mi
from horsetrack.countries.japan.research import watch_confirm as wc

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS / "countries" / "japan" / "research"))
sys.path.insert(0, str(TESTS / "countries" / "japan" / "frame"))
import ensemble_support as S  # noqa: E402
import watch_confirm_support as W  # noqa: E402
from day_cap_support import legacy_hash, legacy_placebo_body  # noqa: E402

UTC = timezone.utc
STAKE, CAP = 1000, 30000  # countries/japan/config/betting.yaml (owner, #453)
F1, F2, F3 = "2020-01-01", "2020-04-01", "2020-07-01"
# each fold's Fold.train_end as walk_forward gives it on the rows below (fold_train_ends): F3's
# first day 2020-07-04, so its train_end is 2020-06-27, three days after its label less the
# 7-day embargo
TRAIN_ENDS = {F1: date(2019, 12, 31), F2: date(2020, 3, 31), F3: date(2020, 6, 27)}
EDGE_DAY = date(2020, 6, 27)  # F3's train_end: an F2 row there is F3's to read
GAP_DAYS = (date(2020, 6, 28), date(2020, 6, 30))  # F2 rows after F3's train_end: the embargo


def nulls():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import nulls as module

    return module


def availability():
    from horsetrack.countries.japan.board import availability as module

    return module


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).isoformat()


def fold_train_ends(days) -> dict[str, date]:
    """Each fold's `Fold.train_end` (core.eval.folds.walk_forward, Japan's scheme) over `days`
    after a monthly history from 2014-06 (the scheme's 22 training quarters), by fold label."""
    history = [date(y, m, 8) for y in range(2014, 2020) for m in range(1, 13)]
    history = [d for d in history if date(2014, 6, 1) <= d <= date(2019, 12, 8)]
    dates = pd.Series(sorted(set(history) | {pd.Timestamp(d).date() for d in days}))
    folds = walk_forward(dates, scheme=load_country_scheme("japan"))
    return {f.test_start.isoformat(): f.train_end for f in folds}


# =========================================================================== 1. the embargo


WF_KS = (1.05, 1.2)
WF_RATIOS = {"a": 1.1, "b": 1.3, "c": 0.8, "d": 0.8}  # a bets at 1.05 only, b at both


def _wf_race(race: str, day: date, fold: str, winner: str, dividend: float) -> list[dict]:
    return [
        {
            "race_id": race,
            "horse_id": f"{race}-{h}",
            "meeting_id": f"M-{race}",  # a meeting per race: the lower bound has 30 to draw
            "race_date": day,
            "checkpoint": 11,
            "member_fold": fold,
            "p": r * 0.25,
            "ln_q_proj": math.log(0.25),
            "won": h == winner,
            "win_dividend": dividend if h == winner else math.nan,
        }
        for h, r in WF_RATIOS.items()
    ]


def wf_rows(*, gap: str = "d", edge: str = "d") -> pd.DataFrame:
    """Three folds at T-11, four runners a race at q_proj 1/4: `a` (ratio 1.1) wins every race
    before F3's train_end at 300 yen, so 1.05 has the best return there and 1.2 none. Ten races
    of F2 on EDGE_DAY (F3's train_end) and ten on GAP_DAYS are won by `edge` and `gap` (`d` bets
    at no k; `b`, flagged at both ks, pays 3000 and 2000 yen), and F3 has three races."""
    out = []
    for i in range(5):
        out += _wf_race(f"F1-R{i}", date(2020, 1, 10) + timedelta(days=7 * i), F1, "a", 300.0)
        out += _wf_race(f"F2-R{i}", date(2020, 4, 10) + timedelta(days=7 * i), F2, "a", 300.0)
    for i in range(10):
        out += _wf_race(f"EDGE-R{i}", EDGE_DAY, F2, edge, 3000.0)
        out += _wf_race(f"GAP-R{i}", GAP_DAYS[i % 2], F2, gap, 2000.0)
    for i in range(3):
        out += _wf_race(f"F3-R{i}", date(2020, 7, 4) + timedelta(days=7 * i), F3, "c", 500.0)
    frame = pd.DataFrame(out)
    frame["checkpoint"] = frame["checkpoint"].astype(np.int64)
    return frame


def own_wf_pick(rows: pd.DataFrame, fold: str, train_end: date, n_min: int) -> float | None:
    """The k of WF_KS with the best return per 100 yen over the earlier folds' rows on or before
    `train_end`, among the ks with at least n_min bets there (from first principles)."""
    labels = rows["member_fold"].astype(str).to_numpy()
    days = np.array([d <= train_end for d in rows["race_date"]], dtype=bool)
    earlier = rows.loc[(labels < fold) & days]
    best, best_ret = None, -math.inf
    for k in WF_KS:
        n, ret = W.own_return(earlier, k)
        if n >= n_min and ret > best_ret:
            best, best_ret = k, ret
    return best


def _wf_picks(rows: pd.DataFrame, objective: str, **kw) -> dict[str, float | None]:
    table = wc.walk_forward_k(
        rows, ks=WF_KS, n_min=5, objective=objective, n_boot=400, seed=1141, **kw
    )
    return {
        str(f): (None if pd.isna(k) else float(k))
        for f, k in zip(table["member_fold"], table["k"], strict=True)
    }


@pytest.mark.parametrize("objective", ["mean", "lower"])
def test_walk_forward_k_never_reads_an_outcome_inside_the_embargo(objective):
    """F3's k reads F1 and F2 only up to F3's train_end: F2's races after it (the embargo) won by
    a runner flagged at both ks leave F3's pick where it was, though they would move a pick that
    read every earlier fold's row; the same outcomes on F3's train_end itself move it (to 1.2),
    so the pick reads up to the destination fold's train_end, not its label less the embargo."""
    base, gap, edge = wf_rows(), wf_rows(gap="b"), wf_rows(edge="b")
    ends = fold_train_ends(base["race_date"])
    assert {f: ends[f] for f in TRAIN_ENDS} == TRAIN_ENDS  # premise: Fold.train_end
    # premise: the embargo's outcomes would move a pick that read every earlier fold's rows
    assert _wf_picks(base, objective)[F3] != _wf_picks(gap, objective)[F3]

    got = {name: _wf_picks(r, objective, train_ends=TRAIN_ENDS) for name, r in
           (("base", base), ("gap", gap), ("edge", edge))}  # fmt: skip
    for name, picks in got.items():
        assert set(picks) == {F1, F2, F3}, name
        assert picks[F1] is None, f"{name}: the first fold has no earlier fold to pick on"
    assert got["gap"][F3] == got["base"][F3], "an outcome after F3's train_end moved F3's k"
    assert got["edge"][F3] != got["base"][F3], "an outcome on F3's train_end did not count"
    assert got["base"][F2] == got["gap"][F2] == got["edge"][F2], "F2 reads F1 only"
    if objective == "mean":
        for name, rows in (("base", base), ("gap", gap), ("edge", edge)):
            for fold in (F2, F3):
                want = own_wf_pick(rows, fold, TRAIN_ENDS[fold], 5)
                assert got[name][fold] == want, (name, fold, got[name][fold], want)
        assert (got["base"][F3], got["edge"][F3]) == (1.05, 1.2)


# two policies over three folds, the first the incumbent: X returns 120 per 100 yen before F3's
# train_end, Y 80; on EDGE_DAY and GAP_DAYS each has ten bets that X loses and Y wins `edge` /
# `gap` yen on (per 1,000-yen bet)
SEL_X, SEL_Y = "incumbent@T-6", "candidate@T-6|fav_share"


def selector_bets(*, gap: float = 0.0, edge: float = 0.0) -> dict[str, pd.DataFrame]:
    out = {}
    for name, early, late_gap, late_edge in ((SEL_X, 1200.0, 0.0, 0.0), (SEL_Y, 800.0, gap, edge)):
        rows = []

        def bet(race: str, day: date, fold: str, payout: float, rows=rows, name=name) -> None:
            rows.append(
                {
                    "race_id": race,
                    "horse_id": f"{race}-{name[:1]}",
                    "meeting_id": f"M-{day.isoformat()}",
                    "race_date": day,
                    "member_fold": fold,
                    "stake": float(STAKE),
                    "payout": payout,
                    "ratio_6": 1.2,
                    "_by": 1.2,
                }
            )

        for i in range(5):
            bet(f"F1-R{i}", date(2020, 2, 2) + timedelta(days=7 * i), F1, early)
            bet(f"F2-R{i}", date(2020, 4, 12) + timedelta(days=7 * i), F2, early)
        for i in range(10):
            bet(f"EDGE-R{i}", EDGE_DAY, F2, late_edge)
            bet(f"GAP-R{i}", GAP_DAYS[i % 2], F2, late_gap)
        for i in range(3):
            bet(f"F3-R{i}", date(2020, 7, 4) + timedelta(days=7 * i), F3, 0.0)
        out[name] = pd.DataFrame(rows)
    return out


def _leaky_selector_pick(bets: dict[str, pd.DataFrame], fold: str, n_min: int) -> str:
    """The pick of a selector that reads every earlier fold's bets (the v1 rule)."""
    best, best_ret = SEL_X, -math.inf
    for name in (SEL_X, SEL_Y):
        b = bets[name]
        earlier = b.loc[b["member_fold"].astype(str).to_numpy() < fold]
        if len(earlier) >= n_min:
            ret = 100.0 * earlier["payout"].sum() / earlier["stake"].sum()
            if ret > best_ret:
                best, best_ret = name, ret
    return best


def test_board_shape_selector_never_reads_an_outcome_inside_the_embargo():
    """The board-shape selector picks F3's policy on the bets up to F3's train_end: Y's wins in
    the embargo leave the incumbent picked, though a selector reading every earlier bet would
    take Y; Y's wins on F3's train_end itself make Y the pick."""
    spec = bs.shape_spec(n_min=5)
    base, gap, edge = selector_bets(), selector_bets(gap=5000.0), selector_bets(edge=5000.0)
    ends = fold_train_ends(base[SEL_X]["race_date"])
    assert {f: ends[f] for f in TRAIN_ENDS} == TRAIN_ENDS  # premise: Fold.train_end
    assert _leaky_selector_pick(gap, F3, 5) == SEL_Y != _leaky_selector_pick(base, F3, 5)

    picks = {}
    for name, bets in (("base", base), ("gap", gap), ("edge", edge)):
        chosen, picked = bs._selector(bets, [SEL_X, SEL_Y], spec, train_ends=TRAIN_ENDS)
        picks[name] = {str(f): v for f, v in picked.items()}
        f3 = chosen.loc[chosen["member_fold"].astype(str).to_numpy() == F3]
        want = bets[picks[name][F3]]
        assert len(f3) == int((want["member_fold"].astype(str) == F3).sum()), name
        assert set(f3["horse_id"]) <= set(want["horse_id"]), f"{name}: F3 bet another policy"
    assert picks["base"][F3] == SEL_X
    assert picks["gap"][F3] == SEL_X, "an outcome after F3's train_end moved the selector"
    assert picks["edge"][F3] == SEL_Y, "an outcome on F3's train_end did not count"
    assert picks["base"][F2] == picks["gap"][F2] == picks["edge"][F2] == SEL_X


def test_move_interaction_selector_never_reads_an_outcome_inside_the_embargo():
    """The move-interaction nested selector likewise: per fold the design record with the best
    return over the earlier folds' bets up to the fold's train_end."""
    spec = mi.move_spec(n_min=5, embargo_days=7)
    table_rows = []
    for bets in selector_bets().values():
        table_rows.append(bets[["race_id", "member_fold", "meeting_id"]])
    table = pd.concat(table_rows, ignore_index=True).drop_duplicates("race_id")
    races = mi._Races(table)

    def policies(bets: dict[str, pd.DataFrame]) -> list:
        return [
            mi._Policy(name, "design", 6, {}, b, np.ones(len(races.ids), dtype=bool))
            for name, b in bets.items()
        ]

    leaky = mi._selector(policies(selector_bets(gap=5000.0)), races, spec)
    assert leaky.params["selector_picks"][F3] == SEL_Y, "premise: v1 reads the embargo's bets"

    picks = {}
    for name, bets in (
        ("base", selector_bets()),
        ("gap", selector_bets(gap=5000.0)),
        ("edge", selector_bets(edge=5000.0)),
    ):
        chosen = mi._selector(policies(bets), races, spec, train_ends=TRAIN_ENDS)
        picks[name] = {str(f): v for f, v in chosen.params["selector_picks"].items()}
    assert picks["base"][F3] == SEL_X
    assert picks["gap"][F3] == SEL_X, "an outcome after F3's train_end moved the selector"
    assert picks["edge"][F3] == SEL_Y, "an outcome on F3's train_end did not count"


# the half-life selector: two-runner races, r11 +1 (A) or -1 (B). F1's early races (January,
# February) go to A, its late ones (March, before F2's train_end) to B, so a short half-life
# leans to B and a long one to A on F2. F2's races before F3's train_end go to A; its races in
# the embargo (after F3's train_end) go to `gap`.
HL_TRAIN_ENDS = {F1: date(2019, 12, 29), F2: date(2020, 3, 29), F3: date(2020, 6, 25)}
HALF_LIVES = (0.05, 50.0)


def hl_table(*, pre: str = "A", gap: str = "A") -> pd.DataFrame:
    rng = np.random.default_rng(1141)
    out = []

    def race(name: str, day: date, fold: str, winner: str) -> None:
        for h, r11 in (("A", 1.0), ("B", -1.0)):
            out.append(
                {
                    "race_id": name,
                    "horse_id": f"{name}-{h}",
                    "meeting_id": f"M-{day.isoformat()}",
                    "race_date": day,
                    "member_fold": fold,
                    "r11": r11,
                    "observed": float(rng.normal(0.0, 0.02)),
                    "ln_q_proj6": math.log(0.5),
                    "won": h == winner,
                    "win_dividend": 180.0 if h == winner else math.nan,
                }
            )

    flip = {"A": "B", "B": "A"}
    for i in range(60):
        race(f"E{i}", date(2020, 1, 5) + timedelta(days=i % 45), F1, "A" if i % 10 else "B")
    for i in range(30):
        race(f"L{i}", date(2020, 3, 1) + timedelta(days=i % 20), F1, "B" if i % 10 else "A")
    for i in range(30):
        race(f"P{i}", date(2020, 4, 5) + timedelta(days=(2 * i) % 75), F2,
             pre if i % 10 else flip[pre])  # fmt: skip
    for i in range(40):
        race(f"G{i}", date(2020, 6, 26) + timedelta(days=i % 5), F2, gap)
    for i in range(10):
        race(f"T{i}", date(2020, 7, 2) + timedelta(days=i), F3, "A")
    return pd.DataFrame(out)


def test_half_life_selector_never_reads_an_outcome_inside_the_embargo():
    """The recency variant's half-life for F3 is scored on F2's races up to F3's train_end: B
    winning F2's races in the embargo leaves the long half-life picked, though it moves a pick
    that read every earlier race; B winning F2's races before the train_end moves it."""
    spec = mi.move_spec(half_lives=HALF_LIVES, ridge=1.0, n_min=5, embargo_days=7)
    base, gap, pre = hl_table(), hl_table(gap="B"), hl_table(pre="B")
    ends = fold_train_ends(base["race_date"])
    assert {f: ends[f] for f in HL_TRAIN_ENDS} == HL_TRAIN_ENDS  # premise: Fold.train_end
    leaky = {
        name: mi._recency_p(t, "additive", "observed", spec, ())[2][F3]
        for name, t in (("base", base), ("gap", gap))
    }
    assert leaky["base"] != leaky["gap"], "premise: the embargo's races would move a leaky pick"

    picks = {}
    for name, t in (("base", base), ("gap", gap), ("pre", pre)):
        p, _, picked = mi._recency_p(t, "additive", "observed", spec, (), train_ends=HL_TRAIN_ENDS)
        picks[name] = {str(f): h for f, h in picked.items()}
        assert picks[name].get(F1) is None and picks[name].get(F2) is None, name
        folds = t["member_fold"].astype(str).to_numpy()
        assert np.isfinite(p[folds == F3]).all(), f"{name}: F3 has no p"
    assert picks["base"][F3] == 50.0, "the long half-life predicts F2's A wins"
    assert picks["gap"][F3] == picks["base"][F3], "an outcome after F3's train_end moved it"
    assert picks["pre"][F3] == 0.05, "F2's outcomes before F3's train_end did not count"


# =========================================================================== 2. stake and cap

# the specs as frozen before this ticket: their records stay on the record, unchanged
V1_HASHES = {
    "watch_confirm": "9c63938def5efee299755cb78c54820b3a514e060acc748e0c916c11cdad42eb",
    "watch_confirm_flat": "7f3ef1c22153cac47cd193edec3c4e21a02540c944490e6c10b9536e932248bb",
    "placebo": "0a5332887e1e4f4ae9e3052d123676f224dc163bdc1f9266dbd587b7ac250294",
    "placebo_flat": "2a625fca7bc19601fc9374ae6c7017110566cd14d8f5c69a0e762549c75da67b",
    "board_shape": "c0118cdad1107a212deb04f78232056ab812597ef2c6be5b6ce8155a428e51d6",
    "move_interaction": "7a0f781595795ab5d0caa75a83d35a50d322ff0e5b5370a6c2f95b7a1e984024",
}
OLD_FAMILIES = {
    "japan-watch-confirm-v1",
    "japan-watch-confirm-v1-flat",
    "japan-watch-confirm-placebo-v1",
    "japan-watch-confirm-placebo-v1-flat",
    "japan-board-shape-v1",
    "japan-move-interaction-v1",
    "japan-move-interaction-v2",
    "japan-move-interaction-v3",
}


def v1_hashes() -> dict[str, str]:
    """The bodies as frozen: watch-confirm's less the research cap a family frozen since #1162
    records."""
    watch, flat = wc.watch_spec(), wc.flat_watch_spec()
    return {
        "watch_confirm": legacy_hash(wc.family_spec(watch)),
        "watch_confirm_flat": legacy_hash(wc.family_spec(flat)),
        "placebo": _spec_hash(
            legacy_placebo_body(wc.placebo_family_spec(watch), wc.family_spec(watch))
        ),
        "placebo_flat": _spec_hash(
            legacy_placebo_body(wc.placebo_family_spec(flat), wc.family_spec(flat))
        ),
        "board_shape": _spec_hash(bs.family_spec(bs.shape_spec())),
        "move_interaction": _spec_hash(mi.family_spec(mi.move_spec())),
    }


def betting_config(root: Path, monkeypatch: pytest.MonkeyPatch, stake: int, cap: int) -> None:
    """A copy of countries/ under `root` whose japan betting.yaml holds `stake` and `cap`, read in
    place of the committed one (load_country_yaml's cache cleared before and after)."""
    real = Path(core_config._COUNTRIES)
    shutil.copytree(real / "japan" / "config", root / "japan" / "config")
    path = root / "japan" / "config" / "betting.yaml"
    text = path.read_text(encoding="utf-8")
    text = text.replace("day_cap_yen: 30000", f"day_cap_yen: {cap}")
    text = text.replace("flat_stake_yen: 1000", f"flat_stake_yen: {stake}")
    assert f"day_cap_yen: {cap}" in text and f"flat_stake_yen: {stake}" in text  # premise
    path.write_text(text, encoding="utf-8")
    core_config.load_country_yaml.cache_clear()
    monkeypatch.setattr(core_config, "_COUNTRIES", root)


@pytest.fixture
def config_cache():
    core_config.load_country_yaml.cache_clear()
    yield
    core_config.load_country_yaml.cache_clear()


@pytest.mark.parametrize(("stake", "cap"), [(STAKE, CAP), (2500, 40000)])
def test_new_win_specs_carry_the_played_stake_and_cap(
    tmp_path, monkeypatch, config_cache, stake, cap
):
    """Each rerun's spec (protocol 2) carries the stake and the day cap betting.yaml holds when it
    is made (the committed ¥1,000 and ¥30,000, and another pair written in its place), under a
    family id of its own; the specs frozen before keep their hashes, so their records stand."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
    if (stake, cap) != (STAKE, CAP):
        betting_config(tmp_path / "countries", monkeypatch, stake, cap)
    new = {
        "watch_confirm": wc.watch_spec(protocol=2),
        "board_shape": bs.shape_spec(protocol=2),
        "move_interaction": mi.move_spec(protocol=2),
    }
    bodies = {
        "watch_confirm": wc.family_spec(new["watch_confirm"]),
        "placebo": wc.placebo_family_spec(new["watch_confirm"]),
        "board_shape": bs.family_spec(new["board_shape"]),
        "move_interaction": mi.family_spec(new["move_interaction"]),
    }
    for name, body in bodies.items():
        assert body.get("stake_yen") == stake, (name, body.get("stake_yen"))
        assert body.get("day_cap_yen") == cap, (name, body.get("day_cap_yen"))
        assert body["family_id"] not in OLD_FAMILIES, (name, body["family_id"])
    ids = [body["family_id"] for body in bodies.values()]
    assert len(set(ids)) == len(ids), ids
    for name, spec in new.items():
        assert spec.family_id == bodies[name]["family_id"], name
    assert v1_hashes() == V1_HASHES, "a spec frozen before #1141 changed: its records would orphan"


# the run: the synthetic watch-confirm world, a heavy race day and a race day in an embargo
HEAVY_DAY = date(2020, 5, 10)  # 2020-Q2, a scored fold; no other meeting that day
HEAVY_RACES = 31
GAP_DAY = date(2020, 3, 30)  # 2020-Q1, after 2020-Q2's train_end (2020-03-29, its first day 04-05)
GAP_RACES = 30
Q2 = "2020-04-01"
VENUES = {"HV": "06", "GP": "07"}  # meeting tag -> venue; the base meetings are "05"
RUN_KS = (1.0, 1.1, 1.25, 1.5)


def _relabel(table: pd.DataFrame, tag: str) -> pd.DataFrame:
    out = table.copy()
    for column in ("race_id", "horse_id", "meeting_id"):
        if column in out.columns:
            out[column] = out[column].astype(str).str.replace("M000-", f"{tag}-", regex=False)
    return out


def _spine(frame: pd.DataFrame) -> pd.DataFrame:
    """venue, race_no, horse_no and post_utc: base meetings post every 30 minutes, the heavy and
    the gap meetings every 10, from 00:50 UTC."""
    tag = frame["meeting_id"].astype(str).str.split("-").str[0]
    venue = tag.map(VENUES).fillna("05").to_numpy()
    race_no = frame["race_id"].astype(str).str.rsplit("-R", n=1).str[1].astype(int) + 1
    horse_no = frame["horse_id"].astype(str).str.rsplit("-H", n=1).str[1].astype(int) + 1
    start = pd.to_datetime(
        [datetime(d.year, d.month, d.day, 0, 50, tzinfo=UTC) for d in frame["race_date"]],
        utc=True,
    )
    step = np.where(tag.isin(list(VENUES)).to_numpy(), 10, 30)
    post = start + pd.to_timedelta((race_no.to_numpy() - 1) * step, unit="min")
    return frame.assign(
        venue=venue,
        race_no=race_no.to_numpy(dtype=np.int64),
        horse_no=horse_no.to_numpy(dtype=np.int64),
        post_utc=post,
    )


def _dividend(ln_q_final: np.ndarray) -> np.ndarray:
    return np.floor(80.0 / np.exp(ln_q_final) / 10.0) * 10.0


def _heavy(frame: pd.DataFrame) -> pd.DataFrame:
    """The heavy day's crowd: in each race only its runner H00 shortens from T-11 to T-6 (m > 0),
    the others drift (T-6 = T-11 + 0.3 for H00, renormalised); race 31's H00 wins, every other
    race is won by its H01, which never rises."""
    out = frame.copy()
    on = np.array([d == HEAVY_DAY for d in out["race_date"]], dtype=bool)
    cp = out["checkpoint"].to_numpy()
    horse = out["horse_id"].astype(str)
    t11 = out.loc[on & (cp == 11), ["race_id", "horse_id", "ln_q_proj"]]
    at6 = np.flatnonzero(on & (cp == 6))
    keys = out.iloc[at6][["race_id", "horse_id"]]
    ln = keys.merge(t11, on=["race_id", "horse_id"], how="left", validate="one_to_one")
    ln = ln["ln_q_proj"].to_numpy(dtype=float)
    ln = ln + np.where(horse.iloc[at6].str.endswith("-H00").to_numpy(), 0.3, 0.0)
    total = pd.Series(np.exp(ln)).groupby(keys["race_id"].to_numpy()).transform("sum")
    out.iloc[at6, out.columns.get_loc("ln_q_proj")] = ln - np.log(total.to_numpy())
    race_no = out["race_id"].astype(str).str.rsplit("-R", n=1).str[1].astype(int) + 1
    winner = np.where(race_no.to_numpy() == HEAVY_RACES, "-H00", "-H01")
    won = np.array([h.endswith(w) for h, w in zip(horse, winner, strict=True)], dtype=bool)
    paid = np.where(won, _dividend(out["ln_q_final"].to_numpy(dtype=float)), np.nan)
    out.loc[on, "won"] = won[on]
    out.loc[on, "win_dividend"] = paid[on]
    return out


def _board_odds(frame: pd.DataFrame) -> pd.DataFrame:
    """#1148: each row's Win price on its checkpoint's board, which a protocol-2 run needs for its
    odds-matched null: the crowd's share at that checkpoint (ln_q_proj) at `_dividend`'s 80%."""
    return frame.assign(win_odds=0.8 / np.exp(frame["ln_q_proj"].to_numpy(dtype=float)))


def run_world() -> S.World:
    base = W.make_world(seed=1141, late=False)
    frames, members = [base.frame], [base.members]
    for tag, day, n, seed in (
        ("HV", HEAVY_DAY, HEAVY_RACES, 11411),
        ("GP", GAP_DAY, GAP_RACES, 11412),
    ):
        one = S.make_world(seed=seed, beta_board=1.2, beta_form=0.6, days=[day],
                           races_per_meeting=n)  # fmt: skip
        frames.append(_relabel(one.frame, tag))
        members.append(_relabel(one.members, tag))
    frame = _board_odds(_heavy(_spine(pd.concat(frames, ignore_index=True))))
    return S.World(frame=frame, members=pd.concat(members, ignore_index=True))


def v2_watch_spec():
    return wc.watch_spec(
        protocol=2,
        stack=E.ensemble_spec(**{**E.V2, "members": (S.BOARD, S.FORM)}),
        points=((1.0, False),),
        k_grid=RUN_KS,
        n_min=10,
        watch_k=(1.05,),
        move_c=(0.0,),
        n_boot=30,
        seed=1141,
        flat_only=False,
    )


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def run_watch(root: Path, world: S.World, mp: pytest.MonkeyPatch):
    """Freeze and run the protocol-2 watch-confirm family on `world` under `root`."""
    data_dir = root / "data"
    mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(mp)
    files = S.write_members(world.members, root / "inputs")
    registry_path = root / "registry" / "japan.jsonl"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry = Registry(registry_path, holdout_log=root / "holdout.jsonl")
    spec = v2_watch_spec()
    wc.freeze(registry, spec)
    result = wc.run(
        files, frame=world.frame, spec=spec, registry=registry, out_dir=data_dir / "reports"
    )
    records = [r for r in registry.records() if r.family_id == spec.family_id]
    return spec, records, result, data_dir


@pytest.mark.parametrize(("stake", "cap"), [(STAKE, CAP), (2000, 50000)])
def test_a_31_bet_day_is_scored_uncapped_with_its_capped_return_beside(
    tmp_path, monkeypatch, config_cache, stake, cap
):
    """The crowd-move rule (every runner whose share rose from T-11 to T-6) bets once in each of
    the heavy day's 31 races. Amended for #1148 (the owner, issuecomment-7415608179, 2026-12-05:
    protocol 2 scores uncapped, the cap descriptive): every one of the 31 is settled at
    betting.yaml's stake, race 31's winner paid, and the record's headline is that ledger's return;
    the return under the cap (only the first cap / stake in decision order: 30 at ¥1,000 under
    ¥30,000, 25 at ¥2,000 under ¥50,000) is the record's `return_per_100_capped`, beside its cap.
    Every settled bet of every variant stakes the played stake and pays its dividend times
    stake / 100."""
    world = run_world()
    frame = world.frame
    heavy = frame.loc[[d == HEAVY_DAY for d in frame["race_date"]]]
    pivot = heavy.pivot_table(index="horse_id", columns="checkpoint", values="ln_q_proj")
    rose = set(pivot.index[(pivot[6] - pivot[11]).to_numpy() > 0])
    assert len(rose) == HEAVY_RACES and all(h.endswith("-H00") for h in rose)  # premise
    winners = set(heavy.loc[heavy["won"].astype(bool), "horse_id"])
    assert winners & rose == {f"HV-{HEAVY_DAY.isoformat()}-R{HEAVY_RACES - 1:02d}-H00"}  # premise

    if (stake, cap) != (STAKE, CAP):
        betting_config(tmp_path / "countries", monkeypatch, stake, cap)
    spec, records, result, _ = run_watch(tmp_path / "run", world, monkeypatch)
    keep = cap // stake

    scored = [r for r in records if r.status == "scored"]
    assert scored, [r.status for r in records]
    for r in scored:
        assert r.params.get("stake_yen") == stake, (r.variant, r.params.get("stake_yen"))
        assert r.params.get("day_cap") == cap, (r.variant, r.params.get("day_cap"))

    ledger = pd.read_parquet(result.ledger)
    assert len(ledger), "an empty ledger"
    assert set(ledger["stake"].astype(float)) == {float(stake)}, set(ledger["stake"])
    outcome = frame.loc[frame["checkpoint"].to_numpy() == 11, ["horse_id", "won", "win_dividend"]]
    joined = ledger.merge(
        outcome.rename(columns={"horse_id": "combination"}), on="combination", how="left"
    )
    want = np.where(
        joined["won"].astype(bool).to_numpy(),
        joined["win_dividend"].to_numpy(dtype=float) * stake / 100.0,
        0.0,
    )
    assert np.allclose(joined["paid"].to_numpy(dtype=float), want), "a bet paid off its dividend"
    assert (joined["paid"] > 0).any(), "premise: some bet won"
    # #1148 (owner, issuecomment-7415608179): the ledger holds every bet, the cap drops none
    per_day = ledger.groupby([ledger["option_id"], ledger["race_date"].astype(str)]).size()
    assert per_day.max() > keep, "the ledger holds capped bets: protocol 2 scores uncapped"

    option = f"{spec.family_id}/crowd_move@T-6|m>0"
    every = ledger.loc[ledger["option_id"] == option]
    crowd = every.loc[every["race_date"].astype(str) == HEAVY_DAY.isoformat()]
    numbers = sorted(int(r.rsplit("-R", 1)[1]) + 1 for r in crowd["race_id"].astype(str))
    assert numbers == list(range(1, HEAVY_RACES + 1)), numbers
    assert set(crowd["combination"]) <= rose
    winner = frame.loc[
        (frame["horse_id"] == f"HV-{HEAVY_DAY.isoformat()}-R{HEAVY_RACES - 1:02d}-H00")
        & (frame["checkpoint"].to_numpy() == 6),
        "win_dividend",
    ]
    assert float(crowd["paid"].sum()) == pytest.approx(float(winner.iloc[0]) * stake / 100.0)
    record = next(r for r in scored if r.variant == "crowd_move@T-6|m>0")
    metrics = {m.metric: m for m in record.metrics}
    assert int(metrics["n_bets"].value) == len(every), (metrics["n_bets"].value, len(every))
    uncapped = 100.0 * float(every["paid"].sum()) / float(every["stake"].sum())
    assert metrics["return_per_100"].value == pytest.approx(uncapped), "the headline is capped"
    capped = record.params.get("return_per_100_capped")
    assert capped is not None and math.isfinite(float(capped)), capped
    assert float(capped) != pytest.approx(uncapped), "the capped figure is the headline's"


def _gap_winners(rows: pd.DataFrame) -> dict[str, str]:
    """Per gap-day race, its runner flagged at k = 1.0 only (1.0 <= ratio < 1.1), the highest."""
    gap = rows.loc[[d == GAP_DAY for d in rows["race_date"]]]
    r = W.ratio(gap)
    gap = gap.assign(_r=r).loc[(r >= 1.0) & (r < 1.1)]
    top = gap.sort_values(["race_id", "_r"], ascending=[True, False]).drop_duplicates("race_id")
    return dict(zip(top["race_id"].astype(str), top["horse_id"].astype(str), strict=True))


def _leaky_pick(rows: pd.DataFrame, fold: str) -> float | None:
    """The v1 rule: the k of RUN_KS with the best mean return over every earlier fold's rows."""
    earlier = rows.loc[rows["member_fold"].astype(str).to_numpy() < fold]
    best, best_ret = None, -math.inf
    for k in RUN_KS:
        n, ret = W.own_return(earlier, k)
        if n >= 10 and ret > best_ret:
            best, best_ret = k, ret
    return best


@pytest.fixture(scope="module")
def gap_worlds(tmp_path_factory) -> dict:
    """World A (the run world) and world B, the same but for the outcomes of the gap day (after
    2020-Q2's train_end, before 2020-Q2): in each gap race its runner flagged at k = 1.0 only wins
    at 5000. With A's protocol-2 watch-confirm records and the T-11 walk-forward rows of both."""
    a = run_world()
    with pytest.MonkeyPatch.context() as mp:
        _, rec_a, _, data_a = run_watch(tmp_path_factory.mktemp("watch-a"), a, mp)
    wf = next(r for r in rec_a if r.variant.startswith("walk_forward_mean@T-11"))
    export = S.read_export(data_a / "features" / "japan" / "members", str(wf.params["member"]))
    rows = S.at_checkpoint(a.frame, 11, export).merge(
        export[["race_id", "horse_id", "member_fold"]].astype({"race_id": str, "horse_id": str}),
        on=["race_id", "horse_id"],
    )
    winners = _gap_winners(rows)
    assert len(winners) >= 5, "premise: the gap day has runners flagged at k = 1.0 only"

    frame = a.frame.copy()
    on = np.array([d == GAP_DAY for d in frame["race_date"]], dtype=bool)
    race = frame["race_id"].astype(str)
    chosen = race.isin(list(winners)).to_numpy()
    won = np.array([winners.get(r) == h for r, h in zip(race, frame["horse_id"].astype(str),
                                                        strict=True)])  # fmt: skip
    keep = on & ~chosen  # races without such a runner keep their outcome
    new_won = np.where(keep | ~on, frame["won"].astype(bool).to_numpy(), won)
    new_paid = np.where(
        keep | ~on, frame["win_dividend"].to_numpy(dtype=float), np.where(won, 5000.0, np.nan)
    )
    frame["won"], frame["win_dividend"] = new_won, new_paid
    b = S.World(frame=frame, members=a.members)
    rows_b = rows.drop(columns=["won", "win_dividend"]).merge(
        frame.loc[frame["checkpoint"].to_numpy() == 11, ["race_id", "horse_id", "won",
                                                          "win_dividend"]],
        on=["race_id", "horse_id"],
    )  # fmt: skip
    assert _leaky_pick(rows, Q2) != _leaky_pick(rows_b, Q2), "premise: the gap moves a v1 pick"
    return {"a": a, "b": b, "rec_a": rec_a, "wf": wf}


def test_a_v2_run_picks_each_folds_k_under_the_embargo(gap_worlds, tmp_path, monkeypatch):
    """Two runs on worlds that differ only in the outcomes of the race day after 2020-Q2's
    train_end: every walk-forward pick of 2020-Q2 (each rule, objective and checkpoint, the
    placebo's too) is the same in both, though a pick reading every earlier fold's row moves."""
    rec_a, wf = gap_worlds["rec_a"], gap_worlds["wf"]
    _, rec_b, _, _ = run_watch(tmp_path / "b", gap_worlds["b"], monkeypatch)
    picks_a = {r.variant: r.params["picks"] for r in rec_a if "picks" in r.params}
    picks_b = {r.variant: r.params["picks"] for r in rec_b if "picks" in r.params}
    assert picks_a and set(picks_a) == set(picks_b), (sorted(picks_a), sorted(picks_b))
    assert picks_a[wf.variant].get(Q2) is not None, "premise: 2020-Q2 has a pick"
    for variant, picks in picks_a.items():
        assert picks.get(Q2) == picks_b[variant].get(Q2), (variant, picks.get(Q2), picks_b[variant])


def run_shape(root: Path, world: S.World, mp: pytest.MonkeyPatch) -> list:
    """Freeze and run the protocol-2 board-shape family on `world` under `root`: its records."""
    data_dir = root / "data"
    mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(mp)
    files = S.write_members(world.members, root / "inputs")
    registry_path = root / "registry" / "japan.jsonl"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry = Registry(registry_path, holdout_log=root / "holdout.jsonl")
    spec = bs.shape_spec(
        protocol=2,
        stack=E.ensemble_spec(**{**E.V2, "members": (S.BOARD, S.FORM)}),
        variables=("fav_share",),
        k_grid=RUN_KS,
        n_min=10,
        move_c=0.0,
        n_boot=30,
        seed=1141,
        flat_only=False,
    )
    bs.freeze(registry, spec)
    bs.run(files, frame=world.frame, spec=spec, registry=registry, out_dir=data_dir / "reports")
    return [r for r in registry.records() if r.family_id == spec.family_id]


def test_a_v2_board_shape_run_picks_each_folds_k_and_policy_under_the_embargo(
    gap_worlds, tmp_path, monkeypatch
):
    """The board-shape run on the same two worlds: each policy's walk-forward k_w of 2020-Q2
    (`params["k_w_picks"]`) and the nested selector's policy of 2020-Q2 (`params["picks"]`) are
    the same in both (a v1 run, reading every earlier fold's rows, moves the k_w picks)."""
    rec_a = run_shape(tmp_path / "a", gap_worlds["a"], monkeypatch)
    rec_b = run_shape(tmp_path / "b", gap_worlds["b"], monkeypatch)
    by_b = {r.variant: r for r in rec_b}
    assert rec_a and {r.variant for r in rec_a} == set(by_b), [r.variant for r in rec_a]
    kw = {r.variant: r.params["k_w_picks"] for r in rec_a if "k_w_picks" in r.params}
    chosen = {r.variant: r.params["picks"] for r in rec_a if "picks" in r.params}
    assert kw and chosen, "premise: the records carry their picks"
    assert any(picks.get(Q2) is not None for picks in kw.values()), "premise: a 2020-Q2 k_w"
    for variant, picks in kw.items():
        assert picks.get(Q2) == by_b[variant].params["k_w_picks"].get(Q2), (variant, "k_w")
    for variant, picks in chosen.items():
        assert picks.get(Q2) == by_b[variant].params["picks"].get(Q2), (variant, "selector")


# =========================================================================== 3. one board rule

RACE = "jra:2025-06-01:TOK:05"  # synthetic, a development day
POST = datetime(2025, 6, 1, 6, 0, tzinfo=UTC)
OTHER = "jra:2025-06-01:TOK:06"
RUNNERS = (1, 2, 3, 4, 5)
WIN_MIN = (20, 15, 12, 11, 10, 8, 7, 5, 4, 3, 2)  # minutes before the post: 9 and 6 missing
PLACE_MIN = (20, 15, 12, 11, 10, 9, 8, 6, 5, 3, 2)  # 7 and 4 missing
SCRATCHED_FROM = 8  # runner 3 reads SCR on every board from post - 8 on


def at(minutes: float, seconds: int = 0) -> datetime:
    return POST - timedelta(minutes=minutes) + timedelta(seconds=seconds)


def win_price(h: int, m: int) -> float:
    return round(2.0 + h + 0.1 * m, 2)


def place_price(h: int, m: int) -> tuple[float, float]:
    lo = round(1.1 + 0.2 * h + 0.01 * m, 2)
    return lo, round(lo + 0.5, 2)


def history_board_rows(race: str = RACE, *, win=WIN_MIN, place=PLACE_MIN) -> list[dict]:
    """JRA-VAN history rows: stamped (snapshot_utc, a whole minute), no fetch time, no page
    clock; runner 3 SCR from SCRATCHED_FROM minutes before the post on."""
    out = []
    for pool, minutes in (("WIN", win), ("PLACE", place)):
        for m in minutes:
            for h in RUNNERS:
                scr = h == 3 and m <= SCRATCHED_FROM
                lo, hi = (win_price(h, m), None) if pool == "WIN" else place_price(h, m)
                out.append(
                    {
                        "race_id": race,
                        "pool": pool,
                        "combination": str(h),
                        "odds": None if scr else lo,
                        "odds_hi": None if scr else hi,
                        "status_raw": "SCR" if scr else None,
                        "snapshot_utc": at(m),
                        "fetched_utc": None,
                        "source_update_utc": None,
                    }
                )
    return out


def live_board_rows(lag_s: int, minutes=WIN_MIN) -> list[dict]:
    """The same boards as our logger writes them: one page per stamp (Win and Place), its page
    clock 23 s past the stamp minute, fetched lag_s after the stamp and again 20 s later."""
    out = []
    for m in minutes:
        for extra in (0, 20):
            fetched = _iso(at(m, lag_s + extra))
            for h in RUNNERS:
                scr = h == 3 and m <= SCRATCHED_FROM
                lo, hi = place_price(h, m)
                for pool, odds, top in (("WIN", win_price(h, m), None), ("PLACE", lo, hi)):
                    out.append(
                        {
                            "race_id": RACE,
                            "pool": pool,
                            "combination": str(h),
                            "odds": None if scr else odds,
                            "odds_hi": None if scr else top,
                            "status_raw": "SCR" if scr else None,
                            "snapshot_utc": fetched,
                            "fetched_utc": fetched,
                            "source_update_utc": _iso(at(m, 23)),
                        }
                    )
    return out


def own_pick(minutes, cutoff: datetime, decision: datetime, lag_s: int) -> int | None:
    """The minute of the latest board stamped by the cutoff and out (stamp + lag) by the
    decision."""
    ok = [m for m in minutes if at(m) <= cutoff and at(m, lag_s) <= decision]
    return min(ok) if ok else None


def prices(pool: str, m: int) -> dict[int, float]:
    out = {}
    for h in RUNNERS:
        if h == 3 and m <= SCRATCHED_FROM:
            continue
        out[h] = win_price(h, m) if pool == "WIN" else place_price(h, m)[0]
    return out


def by_runner(odds) -> dict[int, float]:
    return {int(c): float(v) for c, v in (odds or {}).items()}


# (pool, cutoff minutes before the post, decision as (minutes, seconds), lag_s, cutoff given)
AVAILABLE_CASES = [
    ("WIN", 6, (6, 70), 70, True),  # post - 6 missing: the post - 7 board, 60 s old
    ("WIN", 9, (9, 45), 45, True),  # post - 9 missing: post - 10
    ("WIN", 11, (11, 70), 70, True),  # present, out at the decision itself: age 0
    ("WIN", 6, (7, 69), 70, True),  # a second before post - 7 is out: post - 8, 120 s old
    ("WIN", 6, (7, 130), 130, True),  # post - 7 out at the decision under a longer lag: taken
    ("WIN", 6, (6, 0), 70, True),  # at post - 6 itself: post - 8 (post - 7 out at post - 5:50)
    ("PLACE", 6, (6, 70), 70, True),  # Place has post - 6
    ("PLACE", 4, (4, 70), 70, True),  # Place lacks post - 4: post - 5
    ("WIN", 2, (-10, 0), 70, True),  # a decision long after: still nothing after the cutoff
    ("WIN", 9, (9, 0), 45, False),  # no cutoff: the decision is the cutoff
    ("WIN", 25, (25, 70), 70, True),  # before the first board: none
]


@pytest.mark.parametrize(("pool", "k", "decision", "lag_s", "given"), AVAILABLE_CASES)
def test_board_available_takes_the_latest_board_out_by_the_decision(
    pool, k, decision, lag_s, given
):
    """board_available: the latest board of the pool stamped at or before the cutoff whose stamp
    + lag is at or before the decision, its age the cutoff less its stamp; with a minute missing,
    the board of the minute before (or older) and its age; none, a skip reason."""
    av = availability()
    rows = history_board_rows() + history_board_rows(OTHER, win=(1, 6, 9), place=(1, 4, 7))
    decide = at(decision[0], decision[1])
    cutoff = at(k) if given else decide
    kw = {"cutoff_utc": cutoff} if given else {}
    got = av.board_available(rows, RACE, pool, decide, lag_s=lag_s, **kw)
    minutes = WIN_MIN if pool == "WIN" else PLACE_MIN
    m = own_pick(minutes, cutoff, decide, lag_s)
    if m is None:
        assert got.skip_reason and isinstance(got.skip_reason, str), got
        assert not got.odds and got.stamp_utc is None and got.avail_utc is None, got
        assert got.age_s is None, got
        return
    assert got.skip_reason is None, got
    assert got.stamp_utc == at(m), (got.stamp_utc, at(m))
    assert got.avail_utc == at(m, lag_s), (got.avail_utc, at(m, lag_s))
    assert got.age_s == pytest.approx((cutoff - at(m)).total_seconds()), got.age_s
    assert by_runner(got.odds) == prices(pool, m), got.odds


def test_board_available_reads_a_logged_board_from_its_first_fetch():
    """On our own logs a board is out at its first fetch (no lag added), never before; a page
    fetched after the decision is not read."""
    av = availability()
    rows = live_board_rows(70)
    for k, (dm, ds), want in (
        (6, (7, 70), 7),  # post - 6 missing; post - 7 first fetched at post - 5:50, the decision
        (6, (7, 69), 8),  # one second before it: post - 8
        (9, (9, 70), 10),  # post - 9 missing
        (11, (5, 0), 11),  # long after, the cutoff holds
        (4, (4, 70), 4),  # present, at its first fetch
    ):
        got = av.board_available(rows, RACE, "WIN", at(dm, ds), lag_s=0, cutoff_utc=at(k))
        assert got.stamp_utc == at(want), (k, dm, ds, got.stamp_utc)
        assert got.avail_utc == at(want, 70), (k, got.avail_utc)
        assert got.age_s == pytest.approx((at(k) - at(want)).total_seconds()), (k, got.age_s)
        assert by_runner(got.odds) == prices("WIN", want), k


LIVE_LAG = 70


def test_history_and_live_name_the_same_board_when_the_minute_is_missing():
    """The same series as JRA-VAN history (stamp + lag) and as our logs (fetched lag s after the
    stamp, page clock 23 s past it), the pages stamped post - 11 and post - 6 missing: the
    history checkpoint and the live checkpoint are the board of the minute before, with its
    stamp, an age of 60 s and the same prices; board_available gives the same on both rows."""
    av = availability()
    minutes = tuple(m for m in range(20, 1, -1) if m not in (11, 6))
    history = history_board_rows(win=minutes, place=minutes)
    logged = live_board_rows(LIVE_LAG, minutes)
    lag = BoardLag(lag_s=LIVE_LAG, post_close_min=1)
    for k in (11, 6):
        used = k + 1
        hist = snapshot.history_checkpoint(history, RACE, post_utc=POST, k=k, lag=lag)
        assert hist is not None, k
        assert hist.win == prices("WIN", used), (k, hist.win)
        assert hist.stamp_utc == at(used), (k, hist.stamp_utc)
        assert hist.age_s == pytest.approx(60.0), (k, hist.age_s)
        for now in (at(k, LIVE_LAG), at(2), POST):
            live = snapshot.live_checkpoint_by_stamp(logged, RACE, post_utc=POST, k=k, now=now)
            where = (k, now)
            assert live is not None, f"{where}: no live board while the minute before was fetched"
            assert live.win == hist.win and live.place == hist.place, where
            assert live.stamp_utc == hist.stamp_utc, (where, live.stamp_utc)
            assert live.age_s == pytest.approx(60.0), (where, live.age_s)
            assert live.ready_utc == at(used, LIVE_LAG), (where, live.ready_utc)
        for pool in ("WIN", "PLACE"):
            got = {
                name: av.board_available(
                    rows, RACE, pool, at(k, LIVE_LAG), lag_s=LIVE_LAG, cutoff_utc=at(k)
                )
                for name, rows in (("history", history), ("live", logged))
            }
            for name, one in got.items():
                assert one.stamp_utc == at(used), (k, pool, name, one.stamp_utc)
                assert one.avail_utc == at(used, LIVE_LAG), (k, pool, name, one.avail_utc)
                assert one.age_s == pytest.approx(60.0), (k, pool, name, one.age_s)
                assert by_runner(one.odds) == prices(pool, used), (k, pool, name)


def test_the_live_checkpoint_is_decided_from_the_wall_clock_post_minus_k_on():
    """#1141 review: live_checkpoint_by_stamp decides T-k at now only from the wall clock post - k
    on (the history decides at post - k + lag): before it, a second, a minute or five minutes
    early, there is no board (None) though older pages were fetched; from it on, the latest page
    stamped by post - k out by now (fetched lag s after its stamp), its stamp, age and ready time
    (the minutes 9 and 6 are missing)."""
    logged = live_board_rows(LIVE_LAG)
    for k in (11, 6):
        start = at(k)
        for now in (at(k, -1), at(k + 1), at(k + 5)):
            where = (k, now)
            assert own_pick(WIN_MIN, start, now, LIVE_LAG) is not None, where  # premise
            got = snapshot.live_checkpoint_by_stamp(logged, RACE, post_utc=POST, k=k, now=now)
            assert got is None, (where, got and got.stamp_utc)
        for now in (start, at(k, LIVE_LAG), at(k, LIVE_LAG + 61), at(2), POST):
            where = (k, now)
            m = own_pick(WIN_MIN, start, now, LIVE_LAG)
            got = snapshot.live_checkpoint_by_stamp(logged, RACE, post_utc=POST, k=k, now=now)
            assert got is not None, where
            assert got.stamp_utc == at(m), (where, got.stamp_utc, at(m))
            assert got.ready_utc == at(m, LIVE_LAG), (where, got.ready_utc)
            assert got.age_s == pytest.approx((start - at(m)).total_seconds()), (where, got.age_s)
            assert got.win == prices("WIN", m), (where, got.win)


def _tn_board_rows(tn, race) -> list[dict]:
    """A Team-Nave race's store rows as board rows: TAN as WIN, FUKU as PLACE, stamped at their
    stamp_utc, no fetch time; a label row (no stamp) is on no board."""
    out = []
    for kind, pool in (("TAN", "WIN"), ("FUKU", "PLACE")):
        for r in tn.tn_rows(race, kind):
            out.append(
                {
                    "race_id": r["race_id"],
                    "pool": pool,
                    "combination": r["combination"],
                    "odds": r["odds"],
                    "odds_hi": r["odds_hi"],
                    "status_raw": "SCR" if r["scratched"] else None,
                    "snapshot_utc": r["stamp_utc"],
                    "fetched_utc": None,
                    "source_update_utc": None,
                }
            )
    return out


def _tn_path(board_rows, race_id: str, decide: datetime, cutoff: datetime, lag_s: float) -> int:
    """The distinct Win stamps of `board_rows` with a price, stamped in (cutoff - 10 min, cutoff]
    and out (stamp + lag_s) by `decide`: the boards the 10-minute path counts."""
    stamps = set()
    for r in board_rows:
        if r["race_id"] != race_id or r["pool"] != "WIN" or r["snapshot_utc"] is None:
            continue
        if r["odds"] is None or r["status_raw"] == "SCR":
            continue
        stamp = r["snapshot_utc"]
        if (
            cutoff - timedelta(minutes=10) < stamp <= cutoff
            and stamp + timedelta(seconds=lag_s) <= decide
        ):
            stamps.add(stamp)
    return len(stamps)


def test_tn_late_reads_the_board_the_shared_rule_picks(tmp_path, monkeypatch):
    """#1147 (revising #1141's interim): tn_late_t<k> chooses each pool's board through
    board_available at decision post - k + Team-Nave's lag, cutoff post - k. The lag is the
    calibrated Team-Nave lag file's (a JRA-VAN lag file of another value is written beside it and
    never read). Per runner: the Win board's stamp, age, prices and availability
    (`_win_avail_utc`); the Place board's own stamp, age, prices and availability (a newer Place
    board never moves a Win column); the row's avail the later of the two; the previous Win board
    the one board_available names at the same decision with the cutoff one minute before the
    picked stamp (never another poll of the same stamp, never a page of dashes); the 10-minute
    path the distinct priced Win boards out by the decision. Races: RA (Win missing at post - 9,
    - 7 and - 4) and RF (post - 8 polled three times, a page of dashes at post - 5 naming horse 2
    scratched, Place stamped where Win is not)."""
    av = availability()
    import pyarrow.parquet as pq

    from horsetrack.countries.japan.frame.build import build_year
    from horsetrack.countries.japan.frame.spec import block_file, frame_dir

    # isort: split
    import frame_synth as fs
    import test_tn_late_blocks as tn

    root = (tmp_path / "data").resolve()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    tn.hold(monkeypatch, frozenset())
    tn.world(root, (*tn.RACES, tn.R2020))
    cases = {tn.RA: (9, 7, 4), tn.RF: (10, 8, 6, 5, 4)}
    names = sorted({f"tn_late_t{k}" for ks in cases.values() for k in ks})
    tn.write_lag(root, BoardLag(lag_s=165, post_close_min=9))  # JRA-VAN's: never read
    for lag in (tn.TN_A, tn.TN_B):
        tn.write_tn_lag(root, lag)
        build_year(tn.YEAR, blocks=names)
        shift = timedelta(seconds=lag.lag_s)
        for race, ks in cases.items():
            board_rows = _tn_board_rows(tn, race)
            for k in ks:
                name = f"tn_late_t{k}"
                table = pq.read_table(frame_dir() / block_file(tn.block_of(name), tn.YEAR))
                rows = {
                    r["horse_id"]: r for r in fs.plain_rows(table) if r["race_id"] == race.race_id
                }
                cutoff = race.post_utc - timedelta(minutes=k)
                decide = cutoff + shift
                win, place = (
                    av.board_available(board_rows, race.race_id, pool, decide, lag_s=lag.lag_s,
                                       cutoff_utc=cutoff)
                    for pool in ("WIN", "PLACE")
                )  # fmt: skip
                assert win.stamp_utc is not None and place.stamp_utc is not None, (race, k)
                before = av.board_available(
                    board_rows, race.race_id, "WIN", decide, lag_s=lag.lag_s,
                    cutoff_utc=win.stamp_utc - timedelta(minutes=1),
                )  # fmt: skip
                gone = {str(r["combination"]) for _, r in (*win.rows, *place.rows)
                        if r.get("status_raw") == "SCR"}  # fmt: skip
                n10 = _tn_path(board_rows, race.race_id, decide, cutoff, lag.lag_s)
                for h, horse in enumerate(race.horses, start=1):
                    row, want = rows[horse], tn.expected(race, h, k, lag)
                    where = (race.race_id, lag, k, h)

                    def got(suffix, row=row, k=k):
                        return tn.col(row, k, suffix)

                    def at(suffix, row=row, k=k):
                        return tn.utc_of(tn.col(row, k, suffix))

                    assert at("stamp_utc") == win.stamp_utc == want["stamp_utc"], where
                    assert got("age_s") == pytest.approx(win.age_s), where
                    assert win.age_s == pytest.approx(want["age_s"]), where
                    assert at("win_avail_utc") == win.avail_utc == want["win_avail_utc"], where
                    assert win.avail_utc == win.stamp_utc + shift, where  # Team-Nave's lag
                    assert at("place_stamp_utc") == place.stamp_utc, where
                    assert got("place_age_s") == pytest.approx(place.age_s), where
                    assert at("place_avail_utc") == place.avail_utc, where
                    avail = max(win.avail_utc, place.avail_utc)
                    assert at("avail_utc") == avail == want["avail_utc"], where
                    assert at("prev_stamp_utc") == before.stamp_utc, where
                    assert got("n_snapshots_10m") == n10 == want["n_snapshots_10m"], where
                    prev = by_runner(before.odds)
                    if h in prev:
                        assert got("prev_win_odds") == pytest.approx(prev[h]), where
                    else:
                        assert tn.missing(got("prev_win_odds")), where
                    assert bool(got("scratched")) is (str(h) in gone), where
                    w, p = by_runner(win.odds), by_runner(place.odds)
                    if str(h) in gone:
                        assert tn.missing(got("win_odds")), where
                        assert tn.missing(got("place_lo")), where
                        continue
                    assert got("win_odds") == pytest.approx(w[h]), where
                    assert got("place_lo") == pytest.approx(p[h]), where


# ------------------------------------------------- #1147: the rule's contract, pinned (#1141 code)


def logged_page(pool: str, m: int, fetched_s: float, *, shift: float = 0.0, runners=RUNNERS,
                scratched=()) -> list[dict]:  # fmt: skip
    """One logged page of `pool` stamped post - m (its page clock 23 s past the minute), fetched
    `fetched_s` seconds after the stamp minute; prices moved by `shift`; `scratched` runners SCR."""
    fetched = _iso(at(m, fetched_s))
    out = []
    for h in runners:
        lo, hi = (win_price(h, m), None) if pool == "WIN" else place_price(h, m)
        scr = h in scratched
        out.append(
            {
                "race_id": RACE,
                "pool": pool,
                "combination": str(h),
                "odds": None if scr else round(lo + shift, 2),
                "odds_hi": None if scr or hi is None else round(hi + shift, 2),
                "status_raw": "SCR" if scr else None,
                "snapshot_utc": fetched,
                "fetched_utc": fetched,
                "source_update_utc": _iso(at(m, 23)),
            }
        )
    return out


def clean_history(*, win=(), place=()) -> list[dict]:
    """JRA-VAN history rows of RACE (stamp = snapshot_utc, no fetch time, no page clock) with every
    runner priced: no scratch unless a test adds one."""
    out = []
    for pool, minutes in (("WIN", win), ("PLACE", place)):
        for m in minutes:
            for h in RUNNERS:
                lo, hi = (win_price(h, m), None) if pool == "WIN" else place_price(h, m)
                out.append({"race_id": RACE, "pool": pool, "combination": str(h), "odds": lo,
                            "odds_hi": hi, "status_raw": None, "snapshot_utc": at(m),
                            "fetched_utc": None, "source_update_utc": None})  # fmt: skip
    return out


def full(pool: str, m: int) -> dict[int, float]:
    """Every runner's price on the clean boards stamped post - m (the low figure for Place)."""
    return {h: win_price(h, m) if pool == "WIN" else place_price(h, m)[0] for h in RUNNERS}


def _dash_page(pool: str, m: int, *, scr: tuple[int, ...], dash: str | None) -> list[dict]:
    """A JRA-VAN history page with no price: `scr` runners SCR, the rest a dash (`dash` the
    status text, None for a bare null price)."""
    return [
        {
            "race_id": RACE,
            "pool": pool,
            "combination": str(h),
            "odds": None,
            "odds_hi": None,
            "status_raw": "SCR" if h in scr else dash,
            "snapshot_utc": at(m),
            "fetched_utc": None,
            "source_update_utc": None,
        }
        for h in RUNNERS
    ]


@pytest.mark.parametrize("dash", ["----", None], ids=["dash-text", "null-price"])
@pytest.mark.parametrize("scr", [(3,), ()], ids=["names-a-scratch", "dashes-only"])
def test_a_priced_fallback_keeps_a_newer_scratch_and_a_dash_is_no_scratch(dash, scr):
    """The Win page stamped post - 6 has no price (a page of dashes, perhaps naming runner 3
    scratched): board_available passes it over for post - 7, runner 3 off the board when the newer
    page names it SCR, every dashed runner kept at its post - 7 price (a dash is no news); Place
    has its own priced post - 6 board. history_checkpoint(rule=2) builds the same board: Win from
    post - 7 without the scratched runner, Place from post - 6, the scratch in `scratched`, named
    by Win's stamp (60 s old)."""
    av = availability()
    lag = BoardLag(lag_s=70, post_close_min=2)
    rows = clean_history(win=(9, 8, 7), place=(9, 8, 7))
    rows += _dash_page("WIN", 6, scr=scr, dash=dash)
    for h in RUNNERS:  # Place at post - 6: priced but for the runner the Win dashes name SCR
        lo, hi = place_price(h, 6)
        gone = h in scr
        rows.append({"race_id": RACE, "pool": "PLACE", "combination": str(h),
                     "odds": None if gone else lo, "odds_hi": None if gone else hi,
                     "status_raw": "SCR" if gone else None, "snapshot_utc": at(6),
                     "fetched_utc": None, "source_update_utc": None})  # fmt: skip
    decide, cutoff = at(6, lag.lag_s), at(6)
    win = av.board_available(rows, RACE, "WIN", decide, lag_s=lag.lag_s, cutoff_utc=cutoff)
    place = av.board_available(rows, RACE, "PLACE", decide, lag_s=lag.lag_s, cutoff_utc=cutoff)
    want_win = {h: win_price(h, 7) for h in RUNNERS if h not in scr}
    assert win.stamp_utc == at(7) and win.avail_utc == at(7, lag.lag_s), win
    assert win.age_s == pytest.approx(60.0)
    assert by_runner(win.odds) == want_win
    named = {str(r["combination"]) for _, r in win.rows if r.get("status_raw") == "SCR"}
    assert named == {str(h) for h in scr}, "the newer SCR rows ride with the older board"
    assert place.stamp_utc == at(6) and place.age_s == pytest.approx(0.0)
    assert by_runner(place.odds) == {h: place_price(h, 6)[0] for h in RUNNERS if h not in scr}

    board = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=6, lag=lag, rule=2)
    assert board is not None
    assert board.win == want_win
    assert board.place == {h: place_price(h, 6) for h in RUNNERS if h not in scr}
    assert set(board.scratched) == set(scr)
    assert board.stamp_utc == at(7) and board.age_s == pytest.approx(60.0)
    assert board.ready_utc == at(7, lag.lag_s)


def test_a_late_response_with_an_older_stamp_never_rolls_the_choice_back():
    """Our logs: post - 8 fetched, then post - 7, then a late response still stamped post - 8 and
    a post - 9 page seen for the first time after both: the choice stays the newest stamp out
    (post - 7, out at its first fetch), never the page fetched last; before post - 7 is fetched it
    is post - 8."""
    av = availability()
    rows = (
        logged_page("WIN", 8, 50)
        + logged_page("WIN", 7, 50)
        + logged_page("WIN", 8, 65 + 60)  # post - 8 again, fetched after post - 7 (at post - 5:55)
        + logged_page("WIN", 9, 70 + 180)  # post - 9 first seen at post - 4:50
    )
    for now in (at(6, 70), at(6, 110), at(3)):
        got = av.board_available(rows, RACE, "WIN", now, lag_s=0, cutoff_utc=at(6))
        assert got.stamp_utc == at(7), (now, got.stamp_utc)
        assert got.avail_utc == at(7, 50), (now, got.avail_utc)
        assert by_runner(got.odds) == full("WIN", 7), now
        live = snapshot.live_checkpoint_by_stamp(rows, RACE, post_utc=POST, k=6, now=now)
        assert live is not None and live.stamp_utc == at(7), (now, live and live.stamp_utc)
        assert live.win == full("WIN", 7) and live.ready_utc == at(7, 50), now
    early = av.board_available(rows, RACE, "WIN", at(7, 49), lag_s=0, cutoff_utc=at(7))
    assert early.stamp_utc == at(8) and early.avail_utc == at(8, 50), early
    assert by_runner(early.odds) == full("WIN", 8)


def test_live_place_newer_than_win_is_its_own_board_and_never_delays_win():
    """Live, the Place page stamped post - 6 is out while Win's newest is post - 7:
    live_checkpoint_by_stamp's Win is post - 7's, its Place post - 6's once fetched (post - 7's
    before), and the board is named, ready and aged by Win alone whenever Place arrives."""
    av = availability()
    rows = []
    for m in (9, 8, 7):
        rows += logged_page("WIN", m, 50) + logged_page("PLACE", m, 50)
    for place_s in (40, 200):  # the Place page stamped post - 6 out early, or very late
        logged = rows + logged_page("PLACE", 6, place_s)
        for now, place_m in ((at(6, place_s - 1), 7), (at(6, place_s), 6), (at(2), 6)):
            where = (place_s, now)
            board = snapshot.live_checkpoint_by_stamp(logged, RACE, post_utc=POST, k=6, now=now)
            assert board is not None, where
            assert board.win == full("WIN", 7), where
            assert board.place == {h: place_price(h, place_m) for h in RUNNERS}, where
            assert board.stamp_utc == at(7) and board.ready_utc == at(7, 50), where
            assert board.age_s == pytest.approx(60.0), where
            place = av.board_available(logged, RACE, "PLACE", now, lag_s=0, cutoff_utc=at(6))
            assert place.stamp_utc == at(place_m), where
            assert place.age_s == pytest.approx(60.0 * (place_m - 6)), where


def test_repeated_polls_of_one_stamp_are_one_board():
    """The page stamped post - 7 polled three times (fetched 40, 70 and 100 s after the minute,
    each poll's prices its own): one board, out at its first fetch, per runner the latest poll out
    by the decision; with post - 6 missing it is the board at T-6 (60 s old) and the board before
    it is post - 8, never another poll of post - 7. History rows repeated for one stamp are one
    board too."""
    av = availability()
    rows = logged_page("WIN", 8, 50)
    for poll, fetched_s in enumerate((40, 70, 100)):
        rows += logged_page("WIN", 7, fetched_s, shift=0.5 * poll)
    for decide, poll in ((at(7, 40), 0), (at(7, 69), 0), (at(7, 70), 1), (at(7, 100), 2),
                         (at(4), 2)):  # fmt: skip
        for cutoff, age in ((at(7), 0.0), (at(6), 60.0)):
            if decide < cutoff:
                continue
            got = av.board_available(rows, RACE, "WIN", decide, lag_s=0, cutoff_utc=cutoff)
            where = (decide, cutoff)
            assert got.stamp_utc == at(7) and got.avail_utc == at(7, 40), where
            assert got.age_s == pytest.approx(age), where
            want = {h: round(p + 0.5 * poll, 2) for h, p in full("WIN", 7).items()}
            assert by_runner(got.odds) == pytest.approx(want), where
    before = av.board_available(rows, RACE, "WIN", at(4), lag_s=0, cutoff_utc=at(7, -60))
    assert before.stamp_utc == at(8), before.stamp_utc
    # JRA-VAN history: the same stamp written twice is one board (the later row on a tie)
    history = clean_history(win=(8, 7))
    again = [
        {**r, "odds": round(r["odds"] + 1.0, 2)} for r in history if r["snapshot_utc"] == at(7)
    ]
    got = av.board_available(history + again, RACE, "WIN", at(6, 70), lag_s=70,
                             cutoff_utc=at(6))  # fmt: skip
    assert got.stamp_utc == at(7) and got.avail_utc == at(7, 70)
    assert by_runner(got.odds) == {h: round(win_price(h, 7) + 1.0, 2) for h in RUNNERS}


@pytest.mark.parametrize("post_close_min", [2, 7])
def test_history_checkpoint_rule_2_is_each_pools_own_coherent_board(post_close_min):
    """history_checkpoint(rule=2): each pool's own board_available board, one stamp a pool. Win
    lacks post - 6 and its post - 7 page lacks runner 5: Win is post - 7 without runner 5 (rule 1,
    the frozen per-price rule, mixes in runner 5 from post - 8); Place is its own post - 6 board,
    or post - 7 when post_close_min 7 keeps post - 6 off every board; the board named by Win's
    stamp, ready at stamp + lag, 60 s old. T-11 reads post - 11 on both."""
    lag = BoardLag(lag_s=70, post_close_min=post_close_min)
    rows = clean_history(win=(12, 11, 9, 8, 7), place=(12, 11, 10, 9, 8, 7, 6))
    rows = [r for r in rows if not (r["pool"] == "WIN" and r["snapshot_utc"] == at(7)
                                    and r["combination"] == "5")]  # fmt: skip
    board = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=6, lag=lag, rule=2)
    assert board is not None
    assert board.win == {h: win_price(h, 7) for h in RUNNERS if h != 5}
    place_m = 6 if post_close_min < 6 else 7
    assert board.place == {h: place_price(h, place_m) for h in RUNNERS}
    assert board.stamp_utc == at(7) and board.ready_utc == at(7, 70)
    assert board.age_s == pytest.approx(60.0)
    frozen = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=6, lag=lag)
    assert frozen is not None and frozen.win[5] == win_price(5, 8), "rule 1 is the frozen rule"
    t11 = snapshot.history_checkpoint(rows, RACE, post_utc=POST, k=11, lag=lag, rule=2)
    assert t11 is not None
    assert t11.win == {h: win_price(h, 11) for h in RUNNERS}
    assert t11.place == {h: place_price(h, 11) for h in RUNNERS}
    assert t11.stamp_utc == at(11) and t11.age_s == pytest.approx(0.0)


# =========================================================================== 4. the nulls

NULL_KS = (1.0, 1.5, 2.0, 3.0)
SEEDS = tuple(range(1141, 1161))  # 20


def null_rows() -> pd.DataFrame:
    """The synthetic world's T-11 and T-6 rows from 2019-07 with the board member's p and the
    stack fold of each race day's quarter."""
    world = W.make_world(seed=1142, late=False)
    rows = W.rows_with_p(world, S.BOARD)
    rows = rows.loc[[d >= date(2019, 7, 1) for d in rows["race_date"]]].reset_index(drop=True)
    rows["member_fold"] = [S.quarter_start(d).isoformat() for d in rows["race_date"]]
    return rows


def wf_policy(rows: pd.DataFrame) -> pd.DataFrame:
    """A Win policy with a selection step: the T-11 walk-forward k, then ¥1,000 on every runner
    at ratio >= its fold's k."""
    t11 = rows.loc[rows["checkpoint"].to_numpy() == 11].reset_index(drop=True)
    picks = wc.walk_forward_k(t11, ks=NULL_KS, n_min=10, objective="mean", n_boot=50, seed=1)
    table = dict(zip(picks["member_fold"].astype(str), picks["k"].astype(float), strict=True))
    k = np.array([table.get(f, math.nan) for f in t11["member_fold"].astype(str)], dtype=float)
    bets = t11.loc[W.ratio(t11) >= k]
    won = bets["won"].to_numpy(dtype=bool)
    paid = np.where(won, bets["win_dividend"].to_numpy(dtype=float) * STAKE / 100.0, 0.0)
    return bets.assign(stake=float(STAKE), payout=paid)


def settle(bets: pd.DataFrame) -> tuple[int, float]:
    if not len(bets):
        return 0, math.nan
    return len(bets), 100.0 * float(bets["payout"].sum()) / float(bets["stake"].sum())


def test_placebo_full_null_reruns_the_policy_and_its_selection_on_every_seed():
    """placebo_full_null: one row per seed, the policy (its walk-forward selection included)
    rerun on that seed's placebo_full rows and settled; at least 20 distinct seeds."""
    nl = nulls()
    rows = null_rows()
    got = nl.placebo_full_null(rows, wf_policy, seeds=SEEDS)
    assert list(got["seed"].astype(int)) == list(SEEDS)
    want = {s: settle(wf_policy(wc.placebo_full(rows, seed=s))) for s in SEEDS}
    assert len({round(v[1], 9) for v in want.values()}) > 5, "premise: the seeds differ"
    real = settle(wf_policy(rows))
    assert any(abs(v[1] - real[1]) > 1e-9 for v in want.values()), "premise: a placebo differs"
    for seed, n, ret in zip(got["seed"], got["n_bets"], got["return_per_100"], strict=True):
        assert int(n) == want[int(seed)][0], seed
        assert float(ret) == pytest.approx(want[int(seed)][1]), seed
    assert nl.MIN_SEEDS == 20
    for seeds in (SEEDS[:19], (*SEEDS[:19], SEEDS[0])):
        with pytest.raises(ValueError):
            nl.placebo_full_null(rows, wf_policy, seeds=seeds)


EDGES = (3.0, 7.0, 15.0)
# (fold, band) -> (bets, candidates, Win dividend of every candidate there, None: all lose);
# band 0 is odds <= 3.0, band 3 above 15.0
CELLS = {
    (F1, 0): (2, 5, 250.0),
    (F1, 1): (3, 6, None),
    (F1, 2): (0, 4, 1100.0),
    (F1, 3): (1, 5, None),
    (F2, 0): (0, 3, 200.0),
    (F2, 1): (1, 4, 600.0),
    (F2, 2): (2, 5, None),
    (F2, 3): (2, 6, 3000.0),
}
BAND_ODDS = {0: (1.8, 3.0), 1: (3.1, 7.0), 2: (7.5, 15.0), 3: (15.1, 40.0)}  # edges inclusive


def odds_world() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bets and candidate runners per (fold, Win odds band), the band's edge odds included; every
    candidate of a cell pays alike, so a band-matched draw's return is fixed by the bets' mix."""
    bets, candidates = [], []
    for (fold, band), (n_bets, n_cand, dividend) in CELLS.items():
        lo, hi = BAND_ODDS[band]
        for i in range(n_cand):
            odds = hi if i == 0 else round(lo + (hi - lo) * i / (n_cand + 1), 2)
            candidates.append(
                {
                    "race_id": f"{fold}-b{band}-r{i}",
                    "horse_id": f"{fold}-b{band}-h{i}",
                    "member_fold": fold,
                    "win_odds": odds,
                    "won": dividend is not None,
                    "win_dividend": dividend if dividend is not None else math.nan,
                }
            )
        for i in range(n_bets):
            bets.append(
                {
                    "race_id": f"{fold}-b{band}-bet{i}",
                    "horse_id": f"{fold}-b{band}-x{i}",
                    "member_fold": fold,
                    "win_odds": lo if i % 2 else hi,
                    "won": i == 0,
                    "win_dividend": 900.0 if i == 0 else math.nan,
                    "stake": float(STAKE),
                }
            )
    return pd.DataFrame(bets), pd.DataFrame(candidates)


def band_of(odds: float) -> int:
    return next((i for i, edge in enumerate(EDGES) if odds <= edge), len(EDGES))


def test_the_odds_matched_null_draws_each_folds_odds_band_mix():
    """odds_matched_draw draws, per seed, as many candidates in each (fold, Win odds band) as the
    bets hold there, without replacement and only from that cell; seeded, and every candidate of
    a cell is drawn by some seed. odds_matched_null settles each seed's draw: its return is the
    bets' band mix at the cells' payouts, not the candidates' overall mix."""
    nl = nulls()
    bets, candidates = odds_world()
    cell_of = {
        h: (f, band_of(o))
        for h, f, o in zip(
            candidates["horse_id"], candidates["member_fold"], candidates["win_odds"], strict=True
        )
    }
    want_counts = Counter(
        (f, band_of(o)) for f, o in zip(bets["member_fold"], bets["win_odds"], strict=True)
    )
    assert want_counts == Counter({c: v[0] for c, v in CELLS.items() if v[0]})  # premise
    seen: dict[tuple, set] = {}
    draws = []
    for seed in range(40):
        drawn = nl.odds_matched_draw(bets, candidates, seed=seed, edges=EDGES)
        ids = list(drawn["horse_id"].astype(str))
        assert len(ids) == len(set(ids)), seed
        assert set(ids) <= set(cell_of), seed
        assert Counter(cell_of[h] for h in ids) == want_counts, seed
        for h in ids:
            seen.setdefault(cell_of[h], set()).add(h)
        draws.append(frozenset(ids))
    again = nl.odds_matched_draw(bets, candidates, seed=7, edges=EDGES)
    assert frozenset(again["horse_id"].astype(str)) == draws[7], "the draw is not seeded"
    assert len(set(draws)) > 1, "every seed drew the same runners"
    for cell, (n_bets, n_cand, _) in CELLS.items():
        if n_bets:
            assert len(seen[cell]) == n_cand, (cell, sorted(seen[cell]))

    paid = sum(n * (v or 0.0) for n, _, v in CELLS.values())
    expected = 100.0 * paid / (100.0 * len(bets))
    overall = float(np.nansum(candidates["win_dividend"])) / len(candidates)
    assert abs(expected - overall) > 1.0, "premise: the band mix moves the return"
    got = nl.odds_matched_null(bets, candidates, seeds=SEEDS, edges=EDGES)
    assert list(got["seed"].astype(int)) == list(SEEDS)
    assert set(got["n_bets"].astype(int)) == {len(bets)}
    assert np.allclose(got["return_per_100"].to_numpy(dtype=float), expected), got
