"""Ticket #1277: the concept `field_relative` (docs/feature-spec.md 2.8) in the feature store.

Contract pinned here (the coder follows it):

- `features.field_relative` declares `NAME = "field_relative"` and `CONCEPT` (a
  `registry.Concept`, `fill=Fill.FOLD_MEAN`), registered in `registry.default_registry()` after
  `form`, `jrdb` and `connections`; history builder `history(year, decision, spine)` (a live builder
  is not pinned here).
- Inputs are read from the store's built concepts at the SAME decision time (the store files
  `<store>/<concept>/<decision>/<YYYY>.parquet`, column-scoped: the fixture's input files hold only
  the input columns below), never re-derived: the fixture writes no `runs` block. The race facts
  come from the frame's `card` block (`race_class`, `weight_type`, `actual_wt_kg`, `is_scratched`).
  The inputs, by short name: `figure` = form `last1_figure`, `figure_decayed` = form
  `form_figure_decayed`, `finish_pct` = form `form_finish_pct_decayed` (lower is better: 0 is a
  win), `idm` = jrdb `jrdb_kyi_idm`, `total_index` = jrdb `jrdb_kyi_total_index`, `jockey_ae` =
  connections `jockey_ae`, `trainer_ae` = connections `trainer_ae` (all others: higher is better).
- Per input `<s>`, three features, each over the race's HOLDERS only (runners not scratched in the
  card whose input value is present at the decision):
  - `field_rank_<s>`: the holder's rank, 1 = the best (highest; lowest for finish_pct), ties
    averaged, divided by the number of holders (so in (0, 1], the best smallest).
  - `field_gap_<s>`: the absolute distance to the best holder's value (0 for the best).
  - `field_z_<s>`: (value - holders' mean) / holders' population sd (ddof 0), in the input's own
    sign; with one holder NaN `structurally_undefined`.
  A runner whose input is missing has the three NaN with the input's own reason; a scratched runner
  has them NaN `structurally_undefined` and never enters another runner's rank, gap, z or count.
- Crossings (race facts only crossed with a runner trait, spec 1.1 "Race-wide flags"):
  - `class_x_figure_decayed` = form.CLASS_LEVELS[card race_class] * form_figure_decayed; NaN with
    the figure's reason when it is missing, `not_published` for a null race_class.
  - `handicap_x_carried_weight` = card actual_wt_kg when weight_type == "handicap", else 0.0;
    `not_published` for a null weight_type.
  - `field_size_x_figure_rank` = field size (the race's runners not scratched) *
    `field_rank_figure_decayed`; NaN with that rank's reason when it is NaN.
- Every declared feature varies within at least one race of the fixture (no race-constant column).

Data: synthetic frame files (spine, card) and synthetic input store files under tmp
(HORSETRACK_DATA_DIR there), one race day 2004-06-05 with four races. Expected values are worked
out by hand (the literal tables) or by `reference` below, a direct transcription of the definitions
above; the code under test is never called to produce one.
"""

from __future__ import annotations

import math
import statistics
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core import paths

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.features import field_relative
from horsetrack.countries.japan.features.registry import Fill, Reason, default_registry
from horsetrack.countries.japan.features.store import build_concept

# isort: split
# (its own block: the sibling helper modules)
import feature_store_synth as syn
from form_synth import jst, write_card

# The decision times this module pins (#1290 adds BET to the store's: test_feature_bet_decision.py).
DECISIONS = ("T-3", "T-10")
FR = "field_relative"
YEAR = 2004
DAY = date(2004, 6, 5)
U = Reason.STRUCTURALLY_UNDEFINED
A = Reason.HISTORY_ABSENT
NP = Reason.NOT_PUBLISHED
NY = Reason.NOT_YET_AVAILABLE
SNY = Reason.SOURCE_NOT_YET_EXISTING
BF = Reason.BUILD_FAILURE

# short name -> (input concept, input feature, higher is better)
INPUTS = {
    "figure": ("form", "last1_figure", True),
    "figure_decayed": ("form", "form_figure_decayed", True),
    "finish_pct": ("form", "form_finish_pct_decayed", False),
    "idm": ("jrdb", "jrdb_kyi_idm", True),
    "total_index": ("jrdb", "jrdb_kyi_total_index", True),
    "jockey_ae": ("connections", "jockey_ae", True),
    "trainer_ae": ("connections", "trainer_ae", True),
}
KINDS = ("rank", "gap", "z")
CROSSINGS = ("class_x_figure_decayed", "handicap_x_carried_weight", "field_size_x_figure_rank")
FIELD_FEATURES = [f"field_{k}_{s}" for s in INPUTS for k in KINDS]
ALL_FEATURES = [*FIELD_FEATURES, *CROSSINGS]

# ---------------------------------------------------------------------------------------------
# The fixture: four races of 2004-06-05
# ---------------------------------------------------------------------------------------------

H1, H2, H3, H4, H5, H6 = (f"20001000{n:02d}" for n in range(1, 7))  # R1; H6 scratched
J1, J2, J3 = (f"20002000{n:02d}" for n in range(1, 4))  # R2
K1, K2 = "2000300001", "2000300002"  # R3
L1, L2 = "2000400001", "2000400002"  # R4
R1 = "jra:2004-06-05:TOK:11"  # C2 handicap, five runners after one scratch
R2 = "jra:2004-06-05:TOK:05"  # OP set weights, two holders of most inputs
R3 = "jra:2004-06-05:TOK:01"  # maiden, one holder of every input
R4 = "jra:2004-06-05:TOK:07"  # no race_class and no weight_type printed

# race -> (post, race_class, weight_type, [(horse, horse_no, carried kg, scratched)])
RACES = {
    R1: ("15:25", "C2", "handicap", [
        (H1, 1, 57.0, False), (H2, 2, 55.0, False), (H3, 3, 54.0, False),
        (H4, 4, 56.5, False), (H5, 5, 52.0, False), (H6, 6, 58.0, True),
    ]),
    R2: ("12:10", "OP", "set", [(J1, 1, 57.0, False), (J2, 2, 57.0, False), (J3, 3, 55.0, False)]),
    R3: ("10:00", "MAIDEN", "age", [(K1, 1, 54.0, False), (K2, 2, 55.0, False)]),
    R4: ("13:20", None, None, [(L1, 1, 56.0, False), (L2, 2, 54.0, False)]),
}  # fmt: skip
RACE_OF = {h: r for r, (_, _, _, runners) in RACES.items() for (h, *_) in runners}
SCRATCHED = {h for _, (_, _, _, runners) in RACES.items() for (h, _, _, s) in runners if s}

# The inputs at T-3: a float, or the Reason the input store gives for a missing value.
T3 = {
    "figure_decayed": {
        H1: 5.0, H2: 3.0, H3: 3.0, H4: U, H5: 1.0, H6: 9.0,
        J1: 4.0, J2: 2.0, J3: A, K1: 1.5, K2: U, L1: 2.5, L2: 0.5,
    },
    "figure": {
        H1: 2.0, H2: NP, H3: 4.0, H4: -1.0, H5: 4.0, H6: 10.0,
        J1: -0.5, J2: 0.5, J3: U, K1: 3.0, K2: A, L1: 1.0, L2: 2.0,
    },
    "finish_pct": {
        H1: 0.5, H2: 0.2, H3: A, H4: 0.2, H5: 0.8, H6: 0.0,
        J1: 0.6, J2: 0.1, J3: U, K1: 0.4, K2: NP, L1: 0.3, L2: 0.7,
    },
    "idm": {
        H1: 50.0, H2: 61.0, H3: 47.0, H4: 55.0, H5: NP, H6: 70.0,
        J1: 58.0, J2: 49.0, J3: SNY, K1: 44.0, K2: NP, L1: 52.0, L2: 51.0,
    },
    "total_index": {
        H1: NP, H2: 40.5, H3: 52.0, H4: 52.0, H5: 33.0, H6: 80.0,
        J1: 30.0, J2: 45.0, J3: NY, K1: 20.0, K2: BF, L1: 10.0, L2: 12.0,
    },
    "jockey_ae": {
        H1: 0.9, H2: 1.1, H3: 1.3, H4: 0.7, H5: 1.0, H6: 2.0,
        J1: 1.05, J2: 0.95, J3: A, K1: 0.8, K2: NY, L1: 1.2, L2: 0.6,
    },
    "trainer_ae": {
        H1: 1.2, H2: NP, H3: 0.8, H4: 0.8, H5: 0.8, H6: 0.1,
        J1: 0.7, J2: 1.4, J3: NP, K1: 1.1, K2: A, L1: 0.9, L2: 1.0,
    },
}  # fmt: skip


def at_t10(short: str, value: float | Reason) -> float | Reason:
    """The T-10 store differs from T-3: higher-is-better inputs negated, finish_pct as 1 - v (so
    every field order reverses); the missing values and their reasons stay."""
    if isinstance(value, Reason):
        return value
    return 1.0 - value if short == "finish_pct" else -value


def inputs_at(decision: str) -> dict[str, dict[str, float | Reason]]:
    if decision == "T-3":
        return T3
    return {s: {h: at_t10(s, v) for h, v in col.items()} for s, col in T3.items()}


# ---------------------------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------------------------


def starters() -> list[syn.Starter]:
    return [
        syn.Starter(race, horse, no, post)
        for race, (post, _, _, runners) in RACES.items()
        for (horse, no, _, _) in runners
    ]


def card_rows() -> list[dict]:
    rows = []
    for race, (_, race_class, weight_type, runners) in RACES.items():
        field_size = sum(1 for *_, s in runners if not s)
        for horse, no, kg, scratched in runners:
            rows.append(
                {
                    "race_id": race, "horse_id": horse, "race_class": race_class,
                    "weight_type": weight_type, "distance_m": 1600, "surface": "turf",
                    "field_size": field_size, "race_status": "normal", "horse_no": no,
                    "draw": no, "actual_wt_kg": kg, "is_scratched": scratched,
                    "card_avail_utc": jst(DAY), "has_card": 1,
                }
            )  # fmt: skip
    return rows


def write_input_stores(data: Path, decision: str, values: dict | None = None) -> None:
    """One store file per input concept at `decision`, in the store's layout (keys, race_date,
    each input's value and `__reason`), every spine row of the day, only the input columns;
    `values` (short -> horse -> value or Reason) defaults to `inputs_at(decision)`."""
    values = inputs_at(decision) if values is None else values
    keys = [s.key for s in syn.spine_order(starters())]
    for concept in sorted({c for c, _, _ in INPUTS.values()}):
        columns: dict[str, pa.Array] = {
            "race_id": pa.array([k[0] for k in keys], pa.string()),
            "horse_id": pa.array([k[1] for k in keys], pa.string()),
            "race_date": pa.array([DAY for _ in keys], pa.date32()),
        }
        for short, (owner, name, _) in INPUTS.items():
            if owner != concept:
                continue
            cells = [values[short][h] for _, h in keys]
            columns[name] = pa.array(
                [None if isinstance(v, Reason) else v for v in cells], pa.float64()
            )
            columns[name + "__reason"] = pa.array(
                [v.value if isinstance(v, Reason) else None for v in cells], pa.string()
            )
        path = syn.store_path(data, concept, decision, YEAR)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), path)


def write_world(data: Path) -> None:
    syn.write_record(data, "spine", YEAR, syn.write_spine(data, YEAR, starters()))
    write_card(data, card_rows())
    for decision in DECISIONS:
        write_input_stores(data, decision)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "data").resolve()
    root.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(root))
    write_world(root)
    return root


@pytest.fixture
def built(data: Path) -> Path:
    for decision in DECISIONS:
        build_concept(FR, decision, YEAR)
    return data


def store(data: Path, decision: str) -> dict[tuple[str, str], dict]:
    return syn.by_key(syn.read_store(data, FR, decision, YEAR))


def row(rows: dict, horse: str) -> dict:
    return rows[(RACE_OF[horse], horse)]


def assert_value(got_row: dict, name: str, expected: float | Reason, where: object) -> None:
    value, reason = got_row[name], got_row[name + "__reason"]
    if isinstance(expected, Reason):
        assert syn.isnull(value), (where, name, value, "expected NaN", expected.value)
        assert reason == expected.value, (where, name, reason, expected.value)
    else:
        assert not syn.isnull(value), (where, name, "missing", reason, "expected", expected)
        assert value == pytest.approx(expected, rel=1e-9, abs=1e-12), (where, name, value)
        assert syn.isnull(reason), (where, name, reason)


# ---------------------------------------------------------------------------------------------
# The reference: a transcription of the contract's definitions
# ---------------------------------------------------------------------------------------------


def reference(short: str, decision: str, race: str) -> dict[str, dict[str, float | Reason]]:
    """horse -> {kind: expected value or Reason} for the input `short` in `race` at `decision`."""
    higher = INPUTS[short][2]
    column = inputs_at(decision)[short]
    runners = [h for (h, *_) in RACES[race][3]]
    holders = {
        h: column[h] for h in runners if h not in SCRATCHED and not isinstance(column[h], Reason)
    }
    n = len(holders)
    out: dict[str, dict[str, float | Reason]] = {}
    for h in runners:
        if h in SCRATCHED:
            out[h] = dict.fromkeys(KINDS, U)
            continue
        v = column[h]
        if isinstance(v, Reason):
            out[h] = dict.fromkeys(KINDS, v)
            continue
        others = list(holders.values())
        better = sum(1 for o in others if (o > v if higher else o < v))
        tied = sum(1 for o in others if o == v)  # self included
        rank = better + (tied + 1) / 2
        best = max(others) if higher else min(others)
        if n >= 2:
            z: float | Reason = (v - statistics.fmean(others)) / statistics.pstdev(others)
        else:
            z = U
        out[h] = {"rank": rank / n, "gap": abs(best - v), "z": z}
    return out


# ---------------------------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------------------------


def test_the_default_registry_declares_field_relative_after_its_inputs() -> None:
    reg = default_registry()
    names = list(reg.concepts())
    assert FR in names, names
    for upstream in ("form", "jrdb", "connections"):
        assert upstream in names and names.index(FR) > names.index(upstream), names
    assert field_relative.NAME == FR and reg.concept(FR) is field_relative.CONCEPT
    assert field_relative.CONCEPT.fill is Fill.FOLD_MEAN
    assert callable(field_relative.CONCEPT.history)
    declared = {f.name: f for f in field_relative.CONCEPT.features}
    missing = [n for n in ALL_FEATURES if n not in declared]
    assert not missing, missing
    for short, (_, name, _) in INPUTS.items():
        source = reg.feature(name)
        for kind in KINDS:
            f = declared[f"field_{kind}_{short}"]
            # its lineage names the store feature it reads; it can carry the input's reasons
            assert any(name in i for i in f.inputs), (f.name, f.inputs)
            assert source.reasons <= f.reasons, (f.name, f.reasons, source.reasons)
            assert U in f.reasons, f.name  # a scratched runner; z with one holder
    for name in CROSSINGS:
        assert any("card" in i for i in declared[name].inputs), (name, declared[name].inputs)
    assert NP in declared["class_x_figure_decayed"].reasons
    assert NP in declared["handicap_x_carried_weight"].reasons


# ---------------------------------------------------------------------------------------------
# Rank, gap and z: worked by hand
# ---------------------------------------------------------------------------------------------


def test_rank_gap_and_z_over_holders_with_ties_nans_and_a_scratch(built: Path) -> None:
    # R1, figure_decayed: H1 5, H2 3, H3 3, H4 missing (structurally_undefined), H5 1, and H6 9
    # scratched. Holders H1, H2, H3, H5 (n = 4, mean 3, population sd sqrt(2)). Counting the
    # scratched H6 would give H1 rank 2/5, gap 4 and another mean.
    rows = store(built, "T-3")
    r2 = math.sqrt(2.0)
    expected = {
        H1: {"rank": 0.25, "gap": 0.0, "z": r2},
        H2: {"rank": 0.625, "gap": 2.0, "z": 0.0},
        H3: {"rank": 0.625, "gap": 2.0, "z": 0.0},
        H4: {"rank": U, "gap": U, "z": U},
        H5: {"rank": 1.0, "gap": 4.0, "z": -r2},
        H6: {"rank": U, "gap": U, "z": U},
    }
    for horse, kinds in expected.items():
        for kind, value in kinds.items():
            assert_value(row(rows, horse), f"field_{kind}_figure_decayed", value, horse)


def test_lower_is_better_for_finish_pct(built: Path) -> None:
    # R1, finish_pct: H1 0.5, H2 0.2, H3 missing (history_absent), H4 0.2, H5 0.8, H6 0.0
    # scratched. Holders H1, H2, H4, H5: the two 0.2s share ranks 1 and 2.
    rows = store(built, "T-3")
    expected = {
        H2: {"rank": 0.375, "gap": 0.0},
        H4: {"rank": 0.375, "gap": 0.0},
        H1: {"rank": 0.75, "gap": 0.3},
        H5: {"rank": 1.0, "gap": 0.6},
        H3: {"rank": A, "gap": A},
        H6: {"rank": U, "gap": U},
    }
    for horse, kinds in expected.items():
        for kind, value in kinds.items():
            assert_value(row(rows, horse), f"field_{kind}_finish_pct", value, horse)
    # z keeps the input's own sign: the worst finisher has the largest z
    assert row(rows, H5)["field_z_finish_pct"] > 0 > row(rows, H2)["field_z_finish_pct"]


def test_z_with_two_holders_and_with_one(built: Path) -> None:
    rows = store(built, "T-3")
    # R2: J1 4, J2 2, J3 missing (history_absent): population z is +1 and -1
    for horse, value in {J1: 1.0, J2: -1.0, J3: A}.items():
        assert_value(row(rows, horse), "field_z_figure_decayed", value, horse)
    for horse, value in {J1: 0.5, J2: 1.0}.items():
        assert_value(row(rows, horse), "field_rank_figure_decayed", value, horse)
    # R3: K1 the only holder: rank 1/1, gap 0, z undefined
    assert_value(row(rows, K1), "field_rank_figure_decayed", 1.0, K1)
    assert_value(row(rows, K1), "field_gap_figure_decayed", 0.0, K1)
    assert_value(row(rows, K1), "field_z_figure_decayed", U, K1)
    for kind in KINDS:
        assert_value(row(rows, K2), f"field_{kind}_figure_decayed", U, K2)


# ---------------------------------------------------------------------------------------------
# Rank, gap and z: every input, every race, both decision times
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("decision", DECISIONS)
def test_every_input_follows_the_contract_at_its_own_decision_time(
    built: Path, decision: str
) -> None:
    # The T-10 input store reverses every field order, so reading the other decision's store (or
    # a missing value's reason taken from anywhere but the input) fails here.
    rows = store(built, decision)
    for short in INPUTS:
        for race in RACES:
            for horse, kinds in reference(short, decision, race).items():
                for kind, value in kinds.items():
                    where = (decision, short, race, horse)
                    assert_value(row(rows, horse), f"field_{kind}_{short}", value, where)


def test_a_scratched_runners_value_never_moves_the_field(data: Path) -> None:
    build_concept(FR, "T-3", YEAR)
    before = store(data, "T-3")
    # H6 (scratched) now holds the worst value of every input instead of the best
    changed = {
        short: {**T3[short], H6: -1000.0 if higher else 1000.0}
        for short, (_, _, higher) in INPUTS.items()
    }
    write_input_stores(data, "T-3", changed)
    build_concept(FR, "T-3", YEAR)
    after = store(data, "T-3")
    for key, old in before.items():
        for name in ALL_FEATURES:
            if key[1] == H6 and name in ("class_x_figure_decayed", "handicap_x_carried_weight"):
                continue  # the scratched runner's own crossings are not pinned
            for column in (name, name + "__reason"):
                a, b = old[column], after[key][column]
                assert (syn.isnull(a) and syn.isnull(b)) or a == b, (key, column, a, b)


# ---------------------------------------------------------------------------------------------
# Crossings
# ---------------------------------------------------------------------------------------------

CROSSED = {
    # class level (C2 2, OP 4, MAIDEN 0) x figure_decayed; R4 prints no class
    "class_x_figure_decayed": {
        H1: 10.0, H2: 6.0, H3: 6.0, H4: U, H5: 2.0,
        J1: 16.0, J2: 8.0, J3: A, K1: 0.0, K2: U, L1: NP, L2: NP,
    },
    # carried kg in the handicap R1, 0 in a set-weight or age-weight race; R4 prints no type
    "handicap_x_carried_weight": {
        H1: 57.0, H2: 55.0, H3: 54.0, H4: 56.5, H5: 52.0,
        J1: 0.0, J2: 0.0, J3: 0.0, K1: 0.0, K2: 0.0, L1: NP, L2: NP,
    },
    # field size (runners not scratched: R1 5, R2 3, R3 2, R4 2) x field_rank_figure_decayed
    "field_size_x_figure_rank": {
        H1: 1.25, H2: 3.125, H3: 3.125, H4: U, H5: 5.0, H6: U,
        J1: 1.5, J2: 3.0, J3: A, K1: 2.0, K2: U, L1: 1.0, L2: 2.0,
    },
}  # fmt: skip


@pytest.mark.parametrize("name", CROSSINGS)
def test_race_context_crossings(built: Path, name: str) -> None:
    rows = store(built, "T-3")
    assert CROSSED[name].keys() >= {h for h in RACE_OF if h not in SCRATCHED}
    for horse, value in CROSSED[name].items():
        assert_value(row(rows, horse), name, value, horse)


# ---------------------------------------------------------------------------------------------
# The owner's wave-3 rule: no race-constant column
# ---------------------------------------------------------------------------------------------


def test_every_declared_feature_varies_within_a_race(built: Path) -> None:
    rows = store(built, "T-3")
    by_race: dict[str, list[dict]] = {}
    for (race, _), r in rows.items():
        by_race.setdefault(race, []).append(r)
    declared = [f.name for f in field_relative.CONCEPT.features]
    assert set(ALL_FEATURES) <= set(declared)
    constant = []
    for name in declared:
        varies = any(
            len({r[name] for r in race_rows if not syn.isnull(r[name])}) >= 2
            for race_rows in by_race.values()
        )
        if not varies:
            constant.append(name)
    assert not constant, f"race-constant features: {constant}"
