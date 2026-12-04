"""Synthetic ledgers, pointers and reference maths for #1032's tests (test_race_type_confirm.py,
test_leaderboard_backfill_race_types.py), on top of #1031's `race_type_search_support`.

The races are #1031's planted fixture (`S.planted_races`: two venues on five race days a quarter
over 2018-Q1..2019-Q4, 12 races a meeting, races 1-3 maiden turf) with the going relabelled on two
quarters: 'heavy' on every race of 2018-Q1 (a cell tested in discovery with no confirmation race)
and 'firm' on every race of 2019-Q4 (a cell that exists only in the confirmation window, so never
tested). An option betting every race has eight scored quarters: at share 0.5, 2018 is its
discovery window and 2019 its confirmation window.

An option's payout rule is windowed: `windowed(dp, dr, cp, cr)` sets the expected return per yen
of a maiden turf race (`S.is_planted`) and of any other race, in discovery (2018) and in
confirmation (2019). Every value is made up (D21).

The reference maths is the test's own: each option's split (`S.reference_discovery`), each cell's
confirmation races from the labels, and normal z statistics of the confirmation return against
100 and against the option's other confirmation races (the meeting-clustered variance of the
ratio estimator and of the difference). The tests use the z values only to decide whether a
cell's status is clear (far from the bar either way) before they read it, never to pin a
bootstrap figure.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import race_type_search_support as S

FAMILY = "japan-synth-plans-v1"  # the ledgers' own families
OTHER_FAMILY = "japan-synth-coplacer-v1"
HELD = f"{FAMILY}/WIN-held@T-11"  # the plant holds in confirmation: above 100, beats the rest
FADED = f"{FAMILY}/WIN-faded@T-11"  # the plant beats its other races but stays under 100
GONE = f"{OTHER_FAMILY}/PLACE-gone@T-6"  # the plant falls under 100 and under its other races
TWIN = f"{FAMILY}/WIN-twin-placebo@T-11"  # a within-race placebo twin (ledger rows placebo True)
NOISE = f"{FAMILY}/PLACE-noise@T-11"  # flat noise, no survivor
CONFIRMATION_START = date(2019, 1, 1)
COLUMNS = S.PLANTED_COLUMNS  # class_group, surface, going
MIN_RACES, MIN_MEETINGS = 20, 8
N_BOOT = 200
ONLY_DISCOVERY = frozenset({("going", "heavy")})
ONLY_CONFIRMATION_LEVEL = ("going", "firm")
CLEAR_YES, CLEAR_NO = 3.5, 0.5  # z above: the one-sided bound clears the bar; below: it cannot
STATUSES = ("confirmed", "promising", "provisional", "not_confirmed")


# --------------------------------------------------------------------------- races and ledgers


def races(seed: int = 31) -> pd.DataFrame:
    """The planted races with 2018-Q1's going 'heavy' and 2019-Q4's 'firm' (module docstring)."""
    out = S.planted_races(seed=seed)
    quarter = out["race_date"].map(S.quarter_of)
    out.loc[quarter == (2018, 1), "going"] = "heavy"
    out.loc[quarter == (2019, 4), "going"] = "firm"
    return out


def labels(race_frame: pd.DataFrame, checkpoints: Sequence[int] = (11, 6)) -> pd.DataFrame:
    """history_labels' format at each checkpoint (the same race type at both)."""
    return pd.concat([S.labels_of(race_frame, k) for k in checkpoints], ignore_index=True)


def windowed(
    discovery_plant: float,
    discovery_rest: float,
    confirmation_plant: float,
    confirmation_rest: float,
) -> Callable[[Mapping[str, object]], float]:
    def multiple(race) -> float:
        plant = S.is_planted(race)
        if race["race_date"] < CONFIRMATION_START:
            return discovery_plant if plant else discovery_rest
        return confirmation_plant if plant else confirmation_rest

    return multiple


PATTERNS = {
    "held": windowed(1.4, 0.75, 1.4, 0.75),
    "faded": windowed(1.4, 0.75, 0.85, 0.5),
    "gone": windowed(1.4, 0.75, 0.6, 0.75),
}


def option_bets(
    race_frame: pd.DataFrame,
    option: str,
    *,
    multiple: Callable[[Mapping[str, object]], float],
    seed: int,
    family: str = FAMILY,
    pool: str = "WIN",
    checkpoint: int = 11,
    hit: float = 0.8,
    placebo: bool = False,
) -> pd.DataFrame:
    return S.make_bets(
        race_frame,
        family_id=family,
        option_id=option,
        multiple=multiple,
        hit=hit,
        seed=seed,
        checkpoint=checkpoint,
        pool=pool,
        placebo=placebo,
    )


def keep_everything_ledgers(seed: int = 31) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bets, labels): HELD, its within-race twin TWIN (flat 0.75, placebo) and NOISE (flat 0.75,
    Place), every race of the confirmation races."""
    frame = races(seed)
    bets = pd.concat(
        [
            option_bets(frame, HELD, multiple=PATTERNS["held"], seed=20),
            option_bets(frame, TWIN, multiple=lambda r: 0.75, seed=520, hit=0.4, placebo=True),
            option_bets(frame, NOISE, multiple=lambda r: 0.75, seed=920, hit=0.4, pool="PLACE"),
        ],
        ignore_index=True,
    )
    return bets, labels(frame)


# --------------------------------------------------------------------------- reference maths


def option_rows(bets: pd.DataFrame, option: str) -> pd.DataFrame:
    return bets[bets["option_id"] == option]


def discovery_bets(bets: pd.DataFrame, option: str, share: float = 0.5) -> pd.DataFrame:
    rows = option_rows(bets, option)
    return rows[S.reference_discovery(rows, share)]


def confirmation_bets(bets: pd.DataFrame, option: str, share: float = 0.5) -> pd.DataFrame:
    rows = option_rows(bets, option)
    return rows[~S.reference_discovery(rows, share)]


def labels_at(label_frame: pd.DataFrame, checkpoint: int) -> pd.DataFrame:
    return label_frame[label_frame["checkpoint"] == checkpoint]


def checkpoint_of(bets: pd.DataFrame, option: str) -> int:
    ks = set(option_rows(bets, option)["checkpoint"].astype(int))
    assert len(ks) == 1, (option, ks)
    return ks.pop()


def tested_cells(
    bets: pd.DataFrame,
    label_frame: pd.DataFrame,
    option: str,
    *,
    columns: Sequence[str] = COLUMNS,
    crossings: bool = True,
    min_races: int = MIN_RACES,
    min_meetings: int = MIN_MEETINGS,
) -> set[frozenset]:
    """The option's cells tested in its discovery window (the test's own count)."""
    at = labels_at(label_frame, checkpoint_of(bets, option))
    return set(
        S.reference_tested(
            discovery_bets(bets, option),
            at,
            columns,
            crossings=crossings,
            min_races=min_races,
            min_meetings=min_meetings,
        )
    )


def confirmation_cells(
    bets: pd.DataFrame,
    label_frame: pd.DataFrame,
    option: str,
    *,
    columns: Sequence[str] = COLUMNS,
    crossings: bool = True,
) -> dict[frozenset, set[str]]:
    """Every cell with a race of the option's confirmation window, and its race ids."""
    mine = confirmation_bets(bets, option)
    at = labels_at(label_frame, checkpoint_of(bets, option))
    return S.reference_cells(
        at[at["race_id"].isin(set(mine["race_id"]))], columns, crossings=crossings
    )


def cell_figures(bets: pd.DataFrame, races_in: set[str]) -> dict[str, float]:
    """A cell's return per 100 yen, n_races, n_meetings and clustered SE over `bets`' races."""
    return S.reference_stats(bets, races_in)


def z_values(bets: pd.DataFrame, races_in: set[str]) -> tuple[float, float]:
    """(z of the cell's return against 100, z of its return against the option's other races in
    `bets`), each with the meeting-clustered variance of the ratio estimator (of the difference)."""
    per = bets.groupby("race_id").agg(
        stake=("stake", "sum"), paid=("paid", "sum"), meeting=("meeting_id", "first")
    )
    inside = per.index.isin(set(races_in))
    cell, rest = per[inside], per[~inside]

    def residuals(part):
        total = float(part["stake"].sum())
        ratio = float(part["paid"].sum()) / total
        return ratio, (part["paid"] - ratio * part["stake"]) / total

    ratio, e = residuals(cell)
    se = 100.0 * math.sqrt(float((e.groupby(cell["meeting"]).sum() ** 2).sum()))
    z_be = (100.0 * ratio - 100.0) / se if se > 0 else math.copysign(math.inf, ratio - 1.0)
    if rest.empty:
        return z_be, math.nan
    rest_ratio, rest_e = residuals(rest)
    d = pd.concat([e, -rest_e]).groupby(pd.concat([cell["meeting"], rest["meeting"]])).sum()
    se_d = 100.0 * math.sqrt(float((d**2).sum()))
    diff = 100.0 * (ratio - rest_ratio)
    z_pa = diff / se_d if se_d > 0 else math.copysign(math.inf, diff)
    return z_be, z_pa


def clear(z: float) -> bool | None:
    """True when a one-sided bound at D7's level surely clears 0 at this z, False when it surely
    does not, None in between."""
    if math.isnan(z):
        return None
    if z > CLEAR_YES:
        return True
    if z < CLEAR_NO:
        return False
    return None


def expected_status(bar: str, be: bool | None, pa: bool | None) -> str | None:
    """The status a survivor with enough confirmation races takes under the frozen `bar` (the
    owner's tiers: 'confirmed' only on the break-even bound, 'promising' on the paired bound),
    or None when its figures sit too near a bar to say."""
    if bar in ("break_even", "both") and be is True:
        return "confirmed"
    if bar == "beats_all_races":
        return {True: "promising", False: "not_confirmed"}.get(pa)
    if bar == "break_even":
        return "not_confirmed" if be is False else None
    # both: the break-even tier is not met
    if be is None:
        return None
    return {True: "promising", False: "not_confirmed"}.get(pa)


# --------------------------------------------------------------------------- the stage


def search():
    # imported here so each test fails on its own while the functions do not exist
    from horsetrack.countries.japan.research import race_type_search as module

    return module


def make_spec(family_id: str, options, **overrides):
    values = {
        "family_id": family_id,
        "ticket": 1032,
        "options": tuple(options),
        "columns": COLUMNS,
        "crossings": True,
        "min_races": MIN_RACES,
        "min_meetings": MIN_MEETINGS,
        "discovery_share": 0.5,
        "fdr_q": 0.10,
        "bar": "both",
        "seed": 11,
    }
    values.update(overrides)
    values["columns"] = tuple(values["columns"])
    return search().SearchSpec(**values)


def freeze(registry, spec, discovery, n_boot: int = N_BOOT) -> str:
    body = search().confirmation_spec(spec, discovery, n_boot=n_boot)
    json.dumps(body)  # plain JSON
    return registry.freeze_family(f"{spec.family_id}-confirmation", body)


def confirm(bets, label_frame, spec, discovery, registry, out_dir, *, stacks, n_boot=N_BOOT):
    return search().confirm(
        bets,
        label_frame,
        spec,
        discovery,
        registry=registry,
        out_dir=out_dir,
        n_boot=n_boot,
        stacks=stacks,
    )


def field(entry, name: str):
    """A short-list entry's (or its figures') field, from a mapping or an attribute."""
    if isinstance(entry, Mapping):
        return entry[name]
    return getattr(entry, name)


def entries_by_key(short_list) -> dict[tuple[str, frozenset], object]:
    out = {}
    for entry in short_list:
        key = (str(field(entry, "option_id")), S.cell_key(field(entry, "cell")))
        assert key not in out, f"{key} listed twice on the short list"
        out[key] = entry
    return out


def option_in(option_id: str, options: Sequence[str]) -> str:
    """The one ledger option named inside a leaderboard row's option id."""
    named = [o for o in options if o in option_id]
    assert len(named) == 1, (option_id, named)
    return named[0]


def files_under(path: Path) -> dict[Path, bytes]:
    if not path.exists():
        return {}
    return {p: p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------- the pointer


def _fits():
    from horsetrack.countries.japan.board.snapshot import DecisionGrid
    from horsetrack.countries.japan.models.v0.calibration import WinCalibration
    from horsetrack.countries.japan.models.v0.nowcast import DriftCell, NowcastV0
    from horsetrack.countries.japan.models.v0.ordering import OrderingFit

    grid = DecisionGrid((60, 30, 16, 5, 2, 1), 2)
    pools = ("WIN", "PLACE", "QUINELLA_PLACE")
    win = WinCalibration(
        knots=(-4.0, -0.5),
        coef=(1.1,),
        fit_id="win-s1032",
        train_start=date(2015, 1, 4),
        train_end=date(2024, 12, 28),
        n_races=133,
    )
    ordering = OrderingFit("discounted_harville", (0.91, 0.7), "ord-s1032", 99)
    nowcast = NowcastV0(
        bands=(2.0, 5.0, 10.0, 20.0, 50.0, 100.0),
        grid=grid,
        prior_n=50.0,
        days=("2026-11-21", "2026-11-22"),
        sigma0={(pool, tau): 0.05 + 0.01 * tau / 60 for pool in pools for tau in grid.minutes},
        cells={("WIN", 2, 1): DriftCell("WIN", 2, 1, 7, -0.011, 0.04)},
        fit_id="now-s1032",
    )
    return {"win-s1032.json": win, "ordering-s1032.json": ordering, "now-s1032.json": nowcast}


FIT_NAMES = {
    "win": "win-s1032.json",
    "ordering": "ordering-s1032.json",
    "nowcast": "now-s1032.json",
}


def ensemble_fit(version: str) -> tuple[str, dict]:
    """(file name, the live fit's JSON) of the all-race stack `stack_c4_<version>`."""
    fit_id = {"v2": "c4v2c4v2c4v2", "v3": "c4v3c4v3c4v3"}[version]
    return f"ensemble-{fit_id}.json", {
        "model": "ensemble_c4",
        "family_id": f"japan-ensemble-c4-{version}",
        "member": f"stack_c4_{version}",
        "members": ["board_flow_v1", "form_ae_v1"],
        "fit_id": fit_id,
        "provisional": True,
        "checkpoints": {"11": {}, "6": {}},
    }


SEGMENT_FIT = (
    "ensemble-5e95e95e95e9.json",
    {
        "model": "ensemble_c4",
        "family_id": "japan-ensemble-c4-seg-debut-maiden-v1",
        "member": "stack_seg_debut_maiden_v1",
        "fit_id": "5e95e95e95e9",
        "checkpoints": {"11": {}},
    },
)


def write_pointer(
    pointer: Path,
    *,
    ensemble: str | None = "v2",
    write_fit: bool = True,
    segments: bool = False,
) -> Path:
    """current.json at `pointer` naming the three v0 fits (written beside it) and, with
    `ensemble`, an "ensemble" entry naming `stack_c4_<ensemble>`'s live fit (the file written
    only with `write_fit`); with `segments`, a #1033 "ensemble_segments" entry too."""
    folder = pointer.parent
    folder.mkdir(parents=True, exist_ok=True)
    for name, fit in _fits().items():
        (folder / name).write_text(fit.to_json(), encoding="utf-8")
    current: dict = dict(FIT_NAMES)
    if ensemble is not None:
        name, body = ensemble_fit(ensemble)
        if write_fit:
            (folder / name).write_text(json.dumps(body, indent=2), encoding="utf-8")
        current["ensemble"] = {"members": body["members"], "fit": name, "provisional": True}
    if segments:
        name, body = SEGMENT_FIT
        (folder / name).write_text(json.dumps(body, indent=2), encoding="utf-8")
        current["ensemble_segments"] = {
            "debut_maiden": {
                "segment": [["debut_maiden", "yes"]],
                "members": ["board_flow_v1", "form_ae_v1", "debut_v1"],
                "fit": name,
                "provisional": True,
            }
        }
    pointer.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    return pointer


def resolve(pointer: Path, name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else pointer.parent / path


def short_list_file_entries(data) -> list[Mapping]:
    """The entries of a short-list file: the JSON list itself, or the one list of entries (each a
    mapping with option_id and cell) a JSON object holds."""
    if isinstance(data, list):
        return data
    assert isinstance(data, Mapping), type(data)
    lists = [
        v
        for v in data.values()
        if isinstance(v, list) and all(isinstance(e, Mapping) and "option_id" in e for e in v)
    ]
    assert len(lists) == 1, f"no single list of entries in the short list's keys {list(data)}"
    return lists[0]


def nan_safe(value) -> float:
    return float("nan") if value is None else float(value)


def isclose(a, b, rel: float = 1e-9) -> bool:
    return bool(np.isclose(float(a), float(b), rtol=rel, atol=1e-9))
