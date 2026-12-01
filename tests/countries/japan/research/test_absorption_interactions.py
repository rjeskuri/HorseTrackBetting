"""Ticket #1069: scratch and announcement absorption against the flag and the move (Astra's test 2,
epic #1022's shared protocol).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.absorption_interactions``:

The events and the packs
- The events are #829's (``absorption_mining.FEATURES``): ``late_scratch``,
  ``win_scratch_absorbed``, ``win_weight_move``, ``field_8_to_7``, ``going_change``; their input
  ("events") is ``absorption_mining.absorption_features``'s output (race_id, horse_no, horse_id,
  checkpoint and the five columns), possibly at several checkpoints.
- ``PACKS``: a mapping of exactly three packs (N = 3) to their events:
  ``"scratch"`` -> late_scratch, win_scratch_absorbed, field_8_to_7;
  ``"weight_going"`` -> win_weight_move, going_change; ``"both"`` -> all five (order free).
- The decision is at T-6. r11 is the ratio p / exp(ln_q_proj) of the stack's p at T-11 and
  m = ln_q_proj(T-6) - ln_q_proj(T-11), as in ``research/watch_confirm.py`` (#1045).

``interaction_features(rows, events, *, pack) -> pd.DataFrame``
- ``rows``: one row per race x horse x checkpoint with race_id, horse_id, checkpoint, p and
  ln_q_proj (other checkpoints and columns may be present: won, win_dividend, ln_q_final,
  starter, ...; none is read). ``events``: as above; only its rows at checkpoint 6 are read.
- One row per runner of ``rows`` at both T-11 and T-6 (race_id, horse_id), whether or not
  ``events`` holds it, with columns ``r11``, ``m`` and, for each event e of ``PACKS[pack]``:
  ``f"{e}_x_r11"`` = e * r11 and ``f"{e}_x_m"`` = e * m, and ``f"{e}_missing"``: 1 when e is
  missing for the runner at T-6 (NaN there, or no events row), else 0. A missing event is
  labelled, never filled: its two interactions are NaN (a known 0 gives 0.0, not NaN).
- ``model_columns(pack) -> tuple[str, ...]``: the columns of that output the pack's stage fits.
  It holds every ``{e}_x_r11`` and ``{e}_x_m`` of the pack, no raw event, and no column that is
  constant within every race (a race-level value cancels in a within-race conditional logit,
  #829): a race-level event (late_scratch, field_8_to_7, going_change) or its missing label enters
  only through a runner-level partner.

The family (pre-registered, every run a registry record, licensed outputs through write_report)
- ``interaction_spec(**overrides)``: a frozen spec with (at least) ``family_id`` (default the
  module's ``FAMILY``), ``stack`` (an ``ensemble.EnsembleSpec``; the v2 stack, whose members
  include the existing absorption member ``board_absorption_v1``), ``k_grid`` and ``n_min`` (the
  walk-forward k's grid and minimum bets), ``n_boot`` and ``seed``. The tests override those.
- ``family_spec(spec) -> dict`` (plain JSON), ``freeze(registry, spec) -> str`` (freezes it on
  ``spec.family_id``), and the exception class ``FamilyNotFrozen``.
- ``run(member_files, *, frame, events, spec, registry, out_dir)``: refuses with
  ``FamilyNotFrozen``, before it reads a member file and with nothing recorded or written, unless
  ``spec.family_id`` is frozen with exactly ``family_spec(spec)``. Otherwise (holdout days dropped,
  the holdout never opened) it appends one licensed record per variant to ``spec.family_id``,
  2N + 3 = 9 of them, ``params["rule"]`` one of:
  * ``"incumbent"``: #1045's frozen watch-confirm on the stack's out-of-fold p at ridge 100, no
    quadratic (``watch_confirm.oof_grid``'s point (100.0, False)): watched at T-11 when r11 >= the
    fold's k_w, k_w picked walk-forward on ``spec.k_grid`` by the earlier folds' mean return at
    T-11 among the ks with at least ``spec.n_min`` bets (none in a fold without one), Win ¥100 at
    T-6 on the watched runners with m > 0.02; its own record holds its bets on every scored race
    (metrics ``n_bets`` and ``return_per_100``);
  * ``"pack"``, one per pack (``params["pack"]`` its name): the pack's interactions in a
    within-race stage fitted on earlier folds only; it carries ``gain_per_100``, its return per
    ¥100 less the incumbent's on their common races (n the races, lo <= value <= hi when set): the
    incremental value over the stack with the existing absorption member;
  * ``"placebo"``, one per pack (``params["pack"]``): the pack with its event columns permuted
    within comparable board states;
  * ``"selector"``: the nested walk-forward choice among the packs;
  * ``"c4"``: the combined C4 evaluation.
  It writes the private report through ``write_report`` under ``out_dir``; the result has
  ``report`` (a path).

All data is synthetic and made up (D21); registries are temp files and the data directory a temp
directory. Expected values come from the tests' own maths, never from the code under test.
"""

from __future__ import annotations  # noqa: I001 (the support modules sort as third-party)

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ensemble_support as S
import watch_confirm_support as W
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, is_licensed_record
from horsetrack.countries.japan.research import absorption_mining as am
from horsetrack.countries.japan.research import ensemble as E
from horsetrack.countries.japan.research import watch_confirm as wcm

WATCH, DECISION = 11, 6
SCRATCH = ("late_scratch", "win_scratch_absorbed", "field_8_to_7")
WEIGHT_GOING = ("win_weight_move", "going_change")
PACKS = {"scratch": SCRATCH, "weight_going": WEIGHT_GOING, "both": SCRATCH + WEIGHT_GOING}
RACE_LEVEL = ("late_scratch", "field_8_to_7", "going_change")
RULES = ("incumbent", "pack", "placebo", "selector", "c4")
ABSORPTION = "board_absorption_v1"
CONFIRM_C = 0.02
# the synthetic run's grids
K_GRID = (1.0, 1.05, 1.1, 1.2, 1.5)
N_MIN = 5


def ai():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import absorption_interactions as module

    return module


# --------------------------------------------------------------------------- shared helpers


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the study never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def board_rows(runners: dict[str, list[int]], *, seed: int, checkpoints=(WATCH, DECISION)):
    """The stack's rows: per race x horse x checkpoint a p and an ln_q_proj (each a distribution
    over the race's runners there), the outcome columns beside them."""
    rng = np.random.default_rng(seed)
    out = []
    for race, horses in runners.items():
        n = len(horses)
        winner = int(rng.integers(0, n))
        for cp in checkpoints:
            p = rng.dirichlet(np.full(n, 2.0))
            q = rng.dirichlet(np.full(n, 2.0))
            out.append(
                pd.DataFrame(
                    {
                        "race_id": race,
                        "horse_id": [f"{race}-H{h}" for h in horses],
                        "horse_no": np.asarray(horses, dtype=np.int64),
                        "checkpoint": np.full(n, cp, dtype=np.int64),
                        "p": p,
                        "ln_q_proj": np.log(q),
                        "won": np.arange(n) == winner,
                        "win_dividend": np.where(np.arange(n) == winner, 420.0, np.nan),
                        "ln_q_final": np.log(rng.dirichlet(np.full(n, 2.0))),
                        "starter": np.ones(n, dtype=bool),
                    }
                )
            )
    return pd.concat(out, ignore_index=True)


def own_r11_m(rows: pd.DataFrame) -> pd.DataFrame:
    """r11 and m per runner at both T-11 and T-6, from first principles."""
    cols = ["race_id", "horse_id", "p", "ln_q_proj"]
    t11 = rows.loc[rows["checkpoint"].to_numpy() == WATCH, cols]
    t6 = rows.loc[rows["checkpoint"].to_numpy() == DECISION, cols]
    both = t11.merge(t6, on=["race_id", "horse_id"], suffixes=("_11", "_6"), validate="1:1")
    both["r11"] = both["p_11"] / np.exp(both["ln_q_proj_11"])
    both["m"] = both["ln_q_proj_6"] - both["ln_q_proj_11"]
    both = both.astype({"race_id": str, "horse_id": str})
    return both.set_index(["race_id", "horse_id"]).sort_index()[["r11", "m"]]


def built(rows: pd.DataFrame, events: pd.DataFrame, pack: str) -> pd.DataFrame:
    """`interaction_features` keyed by (race_id, horse_id), its pinned columns checked."""
    out = ai().interaction_features(rows, events, pack=pack)
    assert isinstance(out, pd.DataFrame)
    needed = ["race_id", "horse_id", "r11", "m"]
    for e in PACKS[pack]:
        needed += [f"{e}_x_r11", f"{e}_x_m", f"{e}_missing"]
    missing = [c for c in needed if c not in out.columns]
    assert not missing, f"interaction_features(pack={pack!r}) lacks {missing}"
    keyed = out.assign(race_id=out["race_id"].astype(str), horse_id=out["horse_id"].astype(str))
    assert not keyed.duplicated(["race_id", "horse_id"]).any(), "one row per runner"
    return keyed.set_index(["race_id", "horse_id"]).sort_index()


def floats(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


# --------------------------------------------------------------------------- the event fixture

# race -> runners; the events at T-6 of each race (a race-level event one value for the race, a
# runner-level one drawn per runner), with NaN where the event is missing
FIXTURE_RUNNERS = {
    "R1": [1, 2, 3, 4, 5, 6],
    "R2": [1, 2, 3, 4, 5, 6, 7],
    "R3": [1, 2, 3, 4, 5],
    "R4": [1, 2, 3, 4, 5, 6, 7, 8],
    "R5": [1, 2, 3, 4, 5, 6],
    "R6": [2, 3, 5, 7, 8, 9, 11, 12, 14],
}
# late_scratch, field_8_to_7, going_change (race-level); absorbed and weight: "draw", "nan" or a
# set of horse numbers whose weight move is missing
FIXTURE_EVENTS = {
    "R1": dict(late=1.0, field=1.0, going=1.0, absorbed="draw", weight="draw"),
    "R2": dict(late=0.0, field=0.0, going=0.0, absorbed="nan", weight="draw"),
    "R3": dict(late=1.0, field=0.0, going=math.nan, absorbed="draw", weight="nan"),
    "R4": dict(late=0.0, field=0.0, going=1.0, absorbed="nan", weight={4}),
    "R5": dict(late=1.0, field=1.0, going=0.0, absorbed="draw", weight="draw"),
    "R6": dict(late=1.0, field=0.0, going=1.0, absorbed="draw", weight="draw"),
}
ABSENT = ("R5", 3)  # a runner on both boards with no events row at all


def fixture_events(*, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for race, horses in FIXTURE_RUNNERS.items():
        spec = FIXTURE_EVENTS[race]
        n = len(horses)
        absorbed = rng.uniform(-0.2, 0.6, n) if spec["absorbed"] == "draw" else np.full(n, np.nan)
        weight = rng.normal(0.0, 0.15, n)
        if spec["weight"] == "nan":
            weight[:] = np.nan
        elif isinstance(spec["weight"], set):
            weight[[i for i, h in enumerate(horses) if h in spec["weight"]]] = np.nan
        part = pd.DataFrame(
            {
                "race_id": race,
                "horse_no": np.asarray(horses, dtype=np.int64),
                "horse_id": [f"{race}-H{h}" for h in horses],
                "checkpoint": np.full(n, DECISION, dtype=np.int64),
                "late_scratch": spec["late"],
                "win_scratch_absorbed": absorbed,
                "win_weight_move": weight,
                "field_8_to_7": spec["field"],
                "going_change": spec["going"],
            }
        )
        if race == ABSENT[0]:
            part = part.loc[part["horse_no"] != ABSENT[1]]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def expected_events(events: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """The T-6 event values on `index` (race_id, horse_id), NaN for a runner without a row."""
    keyed = events.assign(race_id=events["race_id"].astype(str))
    keyed = keyed.assign(horse_id=keyed["horse_id"].astype(str))
    return keyed.set_index(["race_id", "horse_id"])[list(am.FEATURES)].reindex(index)


# --------------------------------------------------------------------------- DoD: race-level events


def test_race_level_events_enter_only_through_runner_level_interactions():
    """#829's finding: a race-level constant cancels in a within-race conditional logit. Every
    pack's model columns are runner-level: each of its events (race-level ones included) enters as
    event x r11 and event x m, with the values e * r11 and e * m from the test's own r11 and m, and
    no model column (a raw event, a raw missing label or anything else) is constant within every
    race of a fixture whose events vary across races and whose r11 and m vary within them."""
    module = ai()
    assert {name: frozenset(events) for name, events in module.PACKS.items()} == {
        name: frozenset(events) for name, events in PACKS.items()
    }, "three packs: the scratch events, the weight and going events, and both"
    assert set(PACKS["both"]) == set(am.FEATURES), "premise: the packs cover #829's events"

    rows = board_rows(FIXTURE_RUNNERS, seed=1069)
    events = fixture_events(seed=1069)
    own = own_r11_m(rows)
    for pack, names in PACKS.items():
        out = built(rows, events, pack)
        assert list(out.index) == list(own.index), f"{pack}: one row per runner on both boards"
        np.testing.assert_allclose(floats(out["r11"]), own["r11"].to_numpy(), rtol=1e-9)
        np.testing.assert_allclose(floats(out["m"]), own["m"].to_numpy(), rtol=1e-9, atol=1e-12)
        value = expected_events(events, out.index)
        for e in names:
            known = np.isfinite(value[e].to_numpy(dtype=float))
            for partner in ("r11", "m"):
                got = floats(out[f"{e}_x_{partner}"])[known]
                want = (value[e].to_numpy(dtype=float) * own[partner].to_numpy())[known]
                np.testing.assert_allclose(
                    got, want, rtol=1e-9, atol=1e-12, err_msg=f"{e}x{partner}"
                )

        columns = tuple(module.model_columns(pack))
        assert columns, f"{pack}: no model column"
        absent = [c for c in columns if c not in out.columns]
        assert not absent, f"{pack}: model columns {absent} are not in the features"
        for e in names:
            for partner in ("r11", "m"):
                assert f"{e}_x_{partner}" in columns, f"{pack}: {e} x {partner} is not fitted"
        raw = sorted(set(columns) & set(am.FEATURES))
        assert not raw, f"{pack}: raw events {raw} are model columns"
        race_ids = out.index.get_level_values("race_id")
        for column in columns:
            spread = (
                pd.Series(floats(out[column]), index=race_ids).dropna().groupby(level=0).nunique()
            )
            assert (spread >= 2).any(), (
                f"{pack}: model column {column} is constant within every race (race-level)"
            )

    # the race-level events' interactions follow r11 and m inside a race with the event, and are
    # zero in a race without it
    out = built(rows, events, "both")
    for race, flag in (("R1", 1.0), ("R2", 0.0)):
        sub, ref = out.loc[race], own.loc[race]
        for e in ("late_scratch", "field_8_to_7", "going_change"):
            np.testing.assert_allclose(floats(sub[f"{e}_x_r11"]), flag * ref["r11"].to_numpy())
            np.testing.assert_allclose(floats(sub[f"{e}_x_m"]), flag * ref["m"].to_numpy())


# --------------------------------------------------------------------------- DoD: missing events


def test_missing_events_are_labelled_not_filled():
    """A missing event (NaN at T-6: no late scratch for win_scratch_absorbed, no board around the
    weights, the going not known by post - 6 min; or no events row for the runner) is labelled
    `<event>_missing` = 1 and its interactions stay NaN: not 0, not a race or column mean. A known
    event is labelled 0, a known 0 gives interactions 0.0, and the unlabelled runner is kept."""
    rows = board_rows(FIXTURE_RUNNERS, seed=7)
    events = fixture_events(seed=7)
    own = own_r11_m(rows)
    absent_key = (ABSENT[0], f"{ABSENT[0]}-H{ABSENT[1]}")
    for pack, names in PACKS.items():
        out = built(rows, events, pack)
        assert absent_key in out.index, f"{pack}: the runner without events was dropped"
        value = expected_events(events, out.index)
        for e in names:
            missing = ~np.isfinite(value[e].to_numpy(dtype=float))
            assert missing.any() and (~missing).any(), f"premise: {e} is missing somewhere"
            label = floats(out[f"{e}_missing"])
            np.testing.assert_array_equal(
                label, missing.astype(float), err_msg=f"{pack}: {e}_missing is not the label"
            )
            for partner in ("r11", "m"):
                got = floats(out[f"{e}_x_{partner}"])
                filled = np.isfinite(got[missing])
                assert not filled.any(), (
                    f"{pack}: {e} x {partner} filled on {int(filled.sum())} missing runners"
                )
                assert np.isfinite(got[~missing]).all(), f"{pack}: {e} x {partner} lost known rows"
        # a known zero is an event that did not happen, not a missing one
        if "late_scratch" in names:
            r2 = out.loc["R2"]
            assert (floats(r2["late_scratch_missing"]) == 0.0).all()
            assert (floats(r2["late_scratch_x_r11"]) == 0.0).all()
        if "going_change" in names:
            r3, r2 = out.loc["R3"], out.loc["R2"]
            assert (floats(r3["going_change_missing"]) == 1.0).all(), "R3's going is unknown"
            assert np.isnan(floats(r3["going_change_x_m"])).all()
            assert (floats(r2["going_change_missing"]) == 0.0).all()
            assert (floats(r2["going_change_x_m"]) == 0.0).all()
    assert len(own) == len(built(rows, events, "both")), "every runner on both boards is kept"


# --------------------------------------------------------------------------- DoD: no late events

POST1 = pd.Timestamp("2019-06-01 06:00", tz="UTC")
POST2 = POST1 + pd.Timedelta(minutes=30)
MINUTES = (490.0, 55.0, 30.0, 15.0, 11.0, 8.0, 6.0, 4.0, 3.0)
MEETING = "2019-06-01:TOK"


@dataclass(frozen=True)
class PanelRace:
    race_id: str
    post: pd.Timestamp
    odds: dict  # horse_no -> morning Win odds
    scratches: dict  # horse_no -> minutes before the post from which it is null and scratched
    shake_below: float | None = None  # prices on captures after post - this many minutes shaken


def capture_panel(*races: PanelRace) -> pd.DataFrame:
    """The capture panel (load_captures' columns that absorption_features reads)."""
    rows = []
    for race in races:
        for minutes in MINUTES:
            stamp = race.post - pd.Timedelta(minutes=minutes)
            for h, base in race.odds.items():
                odds = base * (1.0 + 0.02 * h * (1.0 - minutes / 490.0))
                if race.shake_below is not None and minutes < race.shake_below:
                    odds *= 3.0 if h % 2 else 0.35
                gone = h in race.scratches and minutes <= race.scratches[h]
                rows.append(
                    {
                        "race_id": race.race_id,
                        "horse_no": h,
                        "stamp_utc": stamp,
                        "horse_id": f"{race.race_id}-H{h}",
                        "kind": "morning" if minutes == 490.0 else "window",
                        "min_to_post": minutes,
                        "win_odds": np.nan if gone else round(odds, 1),
                        "scratched": gone,
                    }
                )
    out = pd.DataFrame(rows)
    return out.astype(
        {
            "horse_no": "int64",
            "stamp_utc": "datetime64[us, UTC]",
            "min_to_post": "float64",
            "win_odds": "float32",
            "scratched": "bool",
        }
    )


def going_table(going2: str) -> pd.DataFrame:
    """Race 1's going known from post - 60 min; race 2's (`going2`) only from post - 4 min."""
    return pd.DataFrame(
        {
            "race_id": ["G-R1", "G-R2"],
            "meeting_id": [MEETING, MEETING],
            "surface": ["turf", "turf"],
            "post_utc": [POST1, POST2],
            "going": ["good", going2],
            "going_avail_utc": [POST1 - pd.Timedelta(minutes=60), POST2 - pd.Timedelta(minutes=4)],
        }
    )


def event_table(panel: pd.DataFrame, going: pd.DataFrame, checkpoints) -> pd.DataFrame:
    times = am.scratch_times(panel)
    return pd.concat(
        [am.absorption_features(panel, times, checkpoint=k, going=going) for k in checkpoints],
        ignore_index=True,
    )


def at_checkpoint(events: pd.DataFrame, k: int) -> pd.DataFrame:
    sub = events.loc[events["checkpoint"].to_numpy() == k]
    return sub.sort_values(["race_id", "horse_no"]).reset_index(drop=True)


ODDS1 = {1: 2.4, 2: 4.8, 3: 6.5, 4: 9.0, 5: 12.0, 6: 18.0, 7: 25.0, 8: 40.0}
ODDS2 = {1: 3.1, 2: 3.9, 3: 7.2, 4: 8.8, 5: 11.0, 6: 15.5, 7: 30.0, 8: 55.0}


def scenario(kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows, events) of two races of one meeting. Race 1: horse 8 scratched at post - 30 min
    (late, known at T-11 and T-6). `kind`:
    - "base": race 2 unchanged, its going (the same as race 1's) known only from post - 4 min;
    - "after": what happens after post - 6 min: race 2's horse 5 scratched at post - 3 min, every
      price of both races shaken on the post - 4 and - 3 min captures, race 2's going announced
      different at post - 4 min, an adversarial T-3 board in the rows, other winners and final
      prices, horse 5 not a starter;
    - "before": race 2's horse 5 scratched at post - 8 min (after T-11, before T-6), so it is on
      the T-11 board only."""
    shake = 5.0 if kind == "after" else None
    scratch2 = {"base": {}, "after": {5: 3.0}, "before": {5: 8.0}}[kind]
    panel = capture_panel(
        PanelRace("G-R1", POST1, ODDS1, {8: 30.0}, shake),
        PanelRace("G-R2", POST2, ODDS2, scratch2, shake),
    )
    going = going_table("heavy" if kind == "after" else "good")
    events = event_table(panel, going, (WATCH, DECISION, 3))

    runners = {"G-R1": [1, 2, 3, 4, 5, 6, 7], "G-R2": [1, 2, 3, 4, 5, 6, 7, 8]}
    rows = board_rows(runners, seed=1069)
    if kind == "before":  # scratched before T-6: off the T-6 board
        off = (rows["race_id"] == "G-R2") & (rows["horse_no"] == 5) & (rows["checkpoint"] == 6)
        rows = rows.loc[~off.to_numpy()].reset_index(drop=True)
    if kind == "after":
        late = board_rows({"G-R1": runners["G-R1"], "G-R2": [1, 2, 3, 4, 6, 7, 8]}, seed=3)
        late = late.loc[late["checkpoint"] == WATCH].assign(checkpoint=np.int64(3))
        late = late.assign(p=late["p"][::-1].to_numpy())
        rows = rows.assign(
            won=rows["horse_no"].to_numpy() == 8,
            win_dividend=np.where(rows["horse_no"].to_numpy() == 8, 9990.0, np.nan),
            ln_q_final=rows["ln_q_final"].to_numpy()[::-1],
            starter=~((rows["race_id"] == "G-R2") & (rows["horse_no"] == 5)).to_numpy(),
        )
        rows = pd.concat([rows, late], ignore_index=True)
    return rows, events


def test_events_after_the_decision_are_not_read():
    """An event stamped after post - 6 min (a scratch at post - 3, prices shaken at post - 4 and
    - 3, a going announced at post - 4), and every row after T-6 or after the race (a T-3 board,
    winners, final prices, the starter flag), never changes the features at the T-6 decision; an
    event between T-11 and T-6 (a scratch at post - 8) does. The events come from #829's
    absorption_features at T-11, T-6 and T-3 on the capture panel."""
    base_rows, base_events = scenario("base")
    after_rows, after_events = scenario("after")
    before_rows, before_events = scenario("before")

    # premises, on #829's code: the late events change T-3's events and not T-6's
    pd.testing.assert_frame_equal(at_checkpoint(base_events, 6), at_checkpoint(after_events, 6))
    late3 = at_checkpoint(after_events, 3)
    base3 = at_checkpoint(base_events, 3)
    r2 = late3["race_id"] == "G-R2"
    assert (late3.loc[r2, "late_scratch"] == 1.0).all(), "premise: T-3 sees the post - 3 scratch"
    assert (base3.loc[base3["race_id"] == "G-R2", "late_scratch"] == 0.0).all()
    assert (late3.loc[r2, "going_change"] == 1.0).all(), "premise: T-3 sees the going change"
    six = at_checkpoint(before_events, 6)
    assert (six.loc[six["race_id"] == "G-R2", "late_scratch"] == 1.0).all(), (
        "premise: T-6 sees the post - 8 scratch"
    )
    eleven = at_checkpoint(before_events, WATCH)
    assert (eleven.loc[eleven["race_id"] == "G-R2", "late_scratch"] == 0.0).all(), (
        "premise: T-11 does not see the post - 8 scratch"
    )

    for pack in PACKS:
        base = built(base_rows, base_events, pack)
        after = built(after_rows, after_events, pack)
        pd.testing.assert_frame_equal(
            base.sort_index(axis=1), after.sort_index(axis=1), check_exact=False, rtol=1e-12
        )

    # the decision reads T-6's events, not T-11's: the post - 8 scratch reaches race 2's runners
    base = built(base_rows, base_events, "scratch").loc["G-R2"]
    before = built(before_rows, before_events, "scratch").loc["G-R2"]
    assert (floats(base["late_scratch_x_r11"]) == 0.0).all()
    own = own_r11_m(before_rows).loc["G-R2"]
    assert "G-R2-H5" not in before.index, "the runner off the T-6 board is not decided at T-6"
    np.testing.assert_allclose(
        floats(before["late_scratch_x_r11"]), own.loc[before.index, "r11"].to_numpy()
    )


# --------------------------------------------------------------------------- the family's run


def stack_spec():
    """The v2 stack on the synthetic world's two members: the absorption member and form."""
    return E.ensemble_spec(**{**E.V2, "members": (ABSORPTION, S.FORM)})


def small_spec(**overrides):
    fields = dict(stack=stack_spec(), k_grid=K_GRID, n_min=N_MIN, n_boot=50, seed=1069)
    return ai().interaction_spec(**(fields | overrides))


@dataclass(frozen=True)
class RunWorld:
    frame: pd.DataFrame
    members: pd.DataFrame
    events: pd.DataFrame


def make_run_world(*, seed: int) -> RunWorld:
    """ensemble_support's world (2014-06 to 2021-06, the scored stack folds 2020-Q1 on), its board
    member named as the existing absorption member, every race flat, and #829's events at T-11
    and T-6 with a planted signal in the scratch events only: in a race with a late scratch
    (about 60%), the winner took most of the scratched horse's money (win_scratch_absorbed 0.75,
    the others 0 to 0.06), so only a pack with the scratch interactions can find it; the weight
    and going events are noise, sometimes missing."""
    world = S.make_world(seed=seed, beta_board=1.2, beta_form=0.6, races_per_meeting=10)
    members = world.members.assign(
        member=world.members["member"].str.replace(S.BOARD, ABSORPTION, regex=False)
    )
    frame = world.frame.assign(surface="turf")
    rng = np.random.default_rng(seed)
    t6 = frame.loc[frame["checkpoint"] == DECISION, ["race_id", "horse_id", "won"]]
    parts = []
    for race, sub in t6.groupby("race_id", sort=True):
        n = len(sub)
        won = sub["won"].to_numpy(dtype=bool)
        late = bool(rng.random() < 0.6)
        absorbed = np.where(won, 0.75, rng.uniform(0.0, 0.06, n)) if late else np.full(n, np.nan)
        weight = rng.normal(0.0, 0.1, n)
        weight[rng.random(n) < 0.05] = np.nan
        draw = rng.random()
        part = pd.DataFrame(
            {
                "race_id": race,
                "horse_no": np.arange(1, n + 1, dtype=np.int64),
                "horse_id": sub["horse_id"].to_numpy(),
                "late_scratch": float(late),
                "win_scratch_absorbed": absorbed,
                "win_weight_move": weight,
                "field_8_to_7": float(late and rng.random() < 0.3),
                "going_change": math.nan if draw < 0.1 else float(draw < 0.4),
            }
        )
        for cp in (WATCH, DECISION):
            parts.append(part.assign(checkpoint=np.int64(cp)))
    events = pd.concat(parts, ignore_index=True)
    return RunWorld(frame=frame, members=members, events=events[[*am.KEYS, *am.FEATURES]])


def write_members(members: pd.DataFrame, folder: Path) -> list[Path]:
    """One member-format file per stem (the absorption member's per checkpoint, form's one)."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = members[list(S.EXPORT)]
    out = []
    for cp in (WATCH, DECISION):
        path = folder / f"{ABSORPTION}-t{cp}.parquet"
        rows.loc[rows["member"] == f"{ABSORPTION}-t{cp}"].reset_index(drop=True).to_parquet(
            path, index=False
        )
        out.append(path)
    path = folder / f"{S.FORM}.parquet"
    rows.loc[rows["member"].str.startswith(f"{S.FORM}-")].reset_index(drop=True).to_parquet(
        path, index=False
    )
    return [*out, path]


@dataclass(frozen=True)
class Run:
    world: RunWorld
    files: list[Path]
    data_dir: Path
    registry: Registry
    spec: object
    result: object


_RUNS: dict[Path, Run] = {}


@pytest.fixture(scope="module")
def run_root(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("t1069-run")


def shared_run(root: Path) -> Run:
    """The synthetic run (frozen, then run), made once per module inside the first test that needs
    it, so a missing module fails that test rather than a fixture; a run that raised is tried
    afresh in its own folder by the next test."""
    if root in _RUNS:
        return _RUNS[root]
    attempt = root / f"attempt-{sum(1 for _ in root.iterdir())}"
    data_dir = attempt / "data"
    world = make_run_world(seed=1069)
    files = write_members(world.members, attempt / "inputs")
    registry = new_registry(attempt)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        module = ai()
        spec = small_spec()
        module.freeze(registry, spec)
        result = module.run(
            files,
            frame=world.frame,
            events=world.events,
            spec=spec,
            registry=registry,
            out_dir=data_dir / "reports",
        )
    _RUNS[root] = Run(world, files, data_dir, registry, spec, result)
    return _RUNS[root]


def family_records(run: Run) -> list[RunRecord]:
    return [r for r in run.registry.records() if r.family_id == run.spec.family_id]


def by_rule(run: Run, rule: str) -> list[RunRecord]:
    return [r for r in family_records(run) if r.params.get("rule") == rule]


def metric(record: RunRecord, name: str) -> FoldMetric | None:
    hits = [m for m in record.metrics if m.metric == name]
    assert len(hits) <= 1, f"{record.variant}: {len(hits)} {name} metrics"
    return hits[0] if hits else None


def test_every_pack_placebo_incumbent_selector_and_c4_is_a_record(run_root):
    """DoD: the frozen family's run appends 2N + 3 = 9 licensed records: one per pack, one
    placebo per pack, the incumbent, the selector and the C4 row; (family_id, variant) unique;
    the frozen spec is family_spec(spec); the report is written privately."""
    run = shared_run(run_root)
    module = ai()
    assert run.registry.frozen_spec(run.spec.family_id) == json.loads(
        json.dumps(module.family_spec(run.spec))
    ), "the family is frozen with its plain-JSON spec"
    records = family_records(run)
    variants = [r.variant for r in records]
    assert len(set(variants)) == len(variants), "a variant recorded twice"
    ruled = [r for r in records if r.params.get("rule") in RULES]
    assert len(ruled) == 2 * len(PACKS) + 3, (
        f"{len(ruled)} pack, placebo, incumbent, selector and C4 records, not 2N + 3 = 9"
    )
    for rule in ("incumbent", "selector", "c4"):
        assert len(by_rule(run, rule)) == 1, f"{len(by_rule(run, rule))} {rule} records"
    for rule in ("pack", "placebo"):
        packs = sorted(str(r.params.get("pack")) for r in by_rule(run, rule))
        assert packs == sorted(PACKS), f"{rule} records cover {packs}, not every pack once"
    for record in ruled:
        assert is_licensed_record(record), f"{record.variant} is not licensed (D21)"
        assert record.status in {"scored", "failed"}, record.status
    for rule in ("incumbent", "pack", "placebo", "selector"):
        for record in by_rule(run, rule):
            assert record.status == "scored", f"{record.variant}: {record.status}, {record.notes}"
    report = Path(run.result.report)
    assert report.is_file(), "no private report"
    assert run.data_dir in report.parents, "the report is outside the data directory"


def own_incumbent(run: Run, data_dir: Path) -> tuple[int, float]:
    """#1045's frozen watch-confirm on the stack (ridge 100, no quadratic): k_w per fold from the
    test's own walk-forward picks on the T-11 rows, Win at T-6 on r11 >= k_w and m > 0.02."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        grid = wcm.oof_grid(
            run.files, frame=run.world.frame, spec=stack_spec(), points=[(100.0, False)]
        )
    grid = grid.astype({"race_id": str, "horse_id": str})
    frame = run.world.frame.astype({"race_id": str, "horse_id": str})
    at = {}
    for cp in (WATCH, DECISION):
        preds = grid.loc[grid["checkpoint"] == cp, ["race_id", "horse_id", "p", "member_fold"]]
        rows = frame.loc[frame["checkpoint"] == cp]
        at[cp] = rows.merge(preds, on=["race_id", "horse_id"], how="inner", validate="1:1")
    picks = W.own_picks(at[WATCH], K_GRID, N_MIN)
    both = W.paired_boards(pd.concat([at[WATCH], at[DECISION]], ignore_index=True))
    folds = at[WATCH][["race_id", "horse_id", "member_fold"]].astype(str)
    both = both.merge(folds, on=["race_id", "horse_id"], how="left", validate="1:1")
    k = np.array([math.nan if picks.get(f) is None else picks[f] for f in both["member_fold"]])
    bet = (both["ratio_11"].to_numpy() >= k) & (both["m"].to_numpy() > CONFIRM_C)
    n = int(bet.sum())
    won = bet & both["won"].to_numpy(dtype=bool)
    paid = float(np.nansum(both["win_dividend"].to_numpy(dtype=float)[won]))
    return n, (paid / n if n else math.nan)


def test_the_incumbent_is_the_frozen_watch_confirm_with_the_absorption_member(run_root, tmp_path):
    """The comparison's incumbent is the same stack with the existing absorption member, under
    #1045's frozen watch-confirm (ridge 100, k_w walk-forward on the mean, m > 0.02): its record's
    bets and return per ¥100 are the test's own on the same out-of-fold p."""
    run = shared_run(run_root)
    n, ret = own_incumbent(run, tmp_path / "own")
    assert n > 0, "premise: the incumbent bets"
    (incumbent,) = by_rule(run, "incumbent")
    bets = metric(incumbent, "n_bets")
    assert bets is not None and int(bets.value) == n, (
        f"incumbent: {None if bets is None else bets.value} bets, the frozen rule makes {n}"
    )
    got = metric(incumbent, "return_per_100")
    assert got is not None and got.value == pytest.approx(ret, rel=1e-9), (
        f"incumbent: return {None if got is None else got.value}, the frozen rule {ret}"
    )


def test_incremental_value_over_the_absorption_member_is_reported_per_pack(run_root):
    """DoD: each pack's record carries gain_per_100, its return per ¥100 less the incumbent's on
    their common races, with its interval. The planted scratch signal is found out of fold only
    by the packs that hold the scratch interactions: their gains are positive and above the
    weight-and-going pack's and above their own placebos'."""
    run = shared_run(run_root)
    gains: dict[str, FoldMetric] = {}
    for record in by_rule(run, "pack"):
        gain = metric(record, "gain_per_100")
        assert gain is not None, f"{record.variant}: no gain_per_100 over the incumbent"
        assert math.isfinite(gain.value), f"{record.variant}: gain {gain.value}"
        assert gain.n >= 1, f"{record.variant}: the gain is on {gain.n} races"
        if gain.lo is not None and gain.hi is not None:
            assert gain.lo <= gain.value <= gain.hi, f"{record.variant}: {gain}"
        gains[str(record.params["pack"])] = gain
    assert sorted(gains) == sorted(PACKS), f"gains reported for {sorted(gains)}"

    placebo = {}
    for record in by_rule(run, "placebo"):
        gain = metric(record, "gain_per_100")
        placebo[str(record.params["pack"])] = None if gain is None else gain.value

    for pack in ("scratch", "both"):
        assert gains[pack].value > 0.0, f"{pack}: gain {gains[pack].value} on a planted signal"
        if placebo.get(pack) is not None and math.isfinite(placebo[pack]):
            assert gains[pack].value > placebo[pack], (
                f"{pack}: gain {gains[pack].value} not above its placebo's {placebo[pack]}"
            )
    assert gains["scratch"].value > gains["weight_going"].value, (
        "the scratch pack holds the planted signal; the weight and going pack does not"
    )


# --------------------------------------------------------------------------- pre-registration

REFUSALS = ("never frozen", "frozen with another spec", "no member file read before the check")


@pytest.mark.parametrize("case", REFUSALS)
def test_run_refuses_before_the_family_is_frozen(case, tmp_path):
    """Pre-registration: `run` refuses with FamilyNotFrozen unless the family is frozen with
    exactly this spec, before it opens a member file, with no record appended and no file written
    (no member export, ledger or report)."""
    module = ai()
    rows = board_rows({"R1": [1, 2, 3]}, seed=1)
    frame = rows.assign(
        race_date=pd.Timestamp("2020-03-01").date(),
        meeting_id="M1",
        era_pre_reform=False,
        surface="turf",
    )
    events = fixture_events(seed=1)
    files = [tmp_path / "inputs" / f"{ABSORPTION}-t11.parquet"]
    if case != "no member file read before the check":
        files = write_members(make_member_rows(rows), tmp_path / "inputs")
    registry = new_registry(tmp_path)
    if case == "frozen with another spec":
        registry.freeze_family(
            small_spec().family_id, module.family_spec(small_spec(k_grid=(1.0, 1.3)))
        )
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with pytest.raises(module.FamilyNotFrozen):
            module.run(
                files,
                frame=frame,
                events=events,
                spec=small_spec(),
                registry=registry,
                out_dir=data_dir / "reports",
            )
    recorded = [r for r in registry.records() if r.family_id == small_spec().family_id]
    assert recorded == [], "a refused run appended a record"
    assert registry.records() == [], "a refused run appended a record"
    written = [p for p in data_dir.rglob("*") if p.is_file()] if data_dir.exists() else []
    assert written == [], f"a refused run wrote {written}"


def make_member_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Member-format rows of both stems for `rows`' runners (the refusal test's inputs)."""
    parts = []
    for cp in (WATCH, DECISION):
        at = rows.loc[rows["checkpoint"] == cp]
        for stem in (ABSORPTION, S.FORM):
            parts.append(
                pd.DataFrame(
                    {
                        "race_id": at["race_id"].to_numpy(),
                        "horse_id": at["horse_id"].to_numpy(),
                        "member": f"{stem}-t{cp}",
                        "logp": np.log(at["p"].to_numpy()),
                        "p": at["p"].to_numpy(),
                        "member_fold": "2020-01-01",
                        "member_train_end": pd.Timestamp("2019-12-01"),
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)
