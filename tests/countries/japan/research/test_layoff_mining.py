"""Ticket #828: the layoff and fitness mining family, the form member `layoff_v1` (epic #790).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.layoff_mining``:

``layoff_features(card, form, *, race_date, at) -> pd.DataFrame``

- ``card``: one row per runner of the race day, with race_id, race_date (a ``datetime.date``),
  horse_id, jockey_code, trainer_code, actual_wt_kg, horse_wt_kg (the race-day body weight in kg,
  NaN when not reported) and post_utc (the race's post, an aware UTC timestamp).
- ``form``: the full form history, one row per run of a horse in the columns of the frame's
  ``runs`` block (#907, ``frame.blocks.runs.load_runs``; the jravan ``horse_runs`` of #377/#403
  holds the same runs): horse_id, race_id, race_date (a ``datetime.date``), jurisdiction
  (``"jra"``, ``"nar"`` or ``"overseas"``), trainer_code, horse_wt_kg (NaN where not weighed),
  finish_pos and win_odds (NaN for a NAR or overseas run). Rows come in any order and may include
  the card's own races and runs after ``race_date``.
- ``at``: the decision time, an aware UTC timestamp.
- A past run is known from 00:00 JST of the day after its race (availability.yaml's
  ``horse_runs`` rule), so only the form's runs with race_date before ``race_date`` count, whatever
  their jurisdiction; the race-day body weight follows the runners' rule: a card row's horse_wt_kg
  is known only when ``at >= post_utc - 60 min`` of its own race, and null before.
- Output: one row per card row, columns race_id, horse_id and every name of ``FEATURES`` (a tuple
  of the family's feature columns), which includes:

  * ``days_since_run``: days from the horse's latest earlier run (JRA, NAR or overseas) to
    race_date; NaN when the form holds no earlier run;
  * ``runs_since_layoff``: the horse's earlier runs since its latest layoff, a gap of
    ``LAYOFF_DAYS`` (60) days or more between consecutive runs, the gap from its last run to
    race_date included (so 0 when today's race is the first back); every earlier run when no gap
    reached 60 days; NaN when the form holds no earlier run;
  * ``no_run_found``: 1.0 when the form holds no earlier run of the horse, else 0.0. No run found
    is not a confirmed debut: no feature that names a debut may be set for such a horse (only a
    verified debut label may say debut; a trainer-level ``*_ae`` rate is not a horse's flag);
  * ``body_wt_vs_median_kg``: the announced race-day horse_wt_kg minus the median horse_wt_kg of
    the horse's earlier runs that carry one; NaN while the weight is not announced, when it is not
    reported, and when no earlier run carries a weight.

  Features these tests do not name (workouts since the last run, the trainer's layoff A/E, the
  JRDB rest reason in a private variant) may take further keyword inputs with defaults; with the
  inputs above alone the call works and returns every column of ``FEATURES``.

The mining family (``research/mining.py``, #807/#808), as #810's:

- ``FAMILY == "japan-mining-layoff-v1"``, ``MEMBER == "layoff_v1"``, ``LAYOFF_DAYS == 60``;
  ``mining_spec(**overrides) -> MiningSpec``: family_id FAMILY, ticket 828, features FEATURES,
  checkpoints (11, 6), discovery_end 2019-12-31, member MEMBER; overrides replace fields.
- ``confirm(frame, spec, discovery, *, registry, out_dir, n_boot=1000) -> mining.Confirmation``:
  ``mining.confirm`` on that spec (``<family_id>-confirmation`` frozen by the caller), its members
  named ``layoff_v1-t<k>`` (real run) and ``layoff_v1-placebo-t<k>`` (placebo) in the table, the
  registry records and their files under ``features/japan/members/`` in the data directory.

Every value is made up (D21); every date is before the holdout start; the data directory is a temp
directory. Expected values are worked out from the test's own tuples (`ref_layoff`, `ref_median`),
never by the code under test.
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import math
import statistics
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

import mining_confirm_support as C
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import mining

# isort: split
# (its own block: the module this ticket creates)
from horsetrack.countries.japan.research import layoff_mining

layoff_features = layoff_mining.layoff_features

FAMILY = "japan-mining-layoff-v1"
MEMBER = "layoff_v1"
LAYOFF_DAYS = 60
NAMED = ("days_since_run", "runs_since_layoff", "no_run_found", "body_wt_vs_median_kg")
MEMBERS = {
    ("real", 11): "layoff_v1-t11",
    ("real", 6): "layoff_v1-t6",
    ("placebo", 11): "layoff_v1-placebo-t11",
    ("placebo", 6): "layoff_v1-placebo-t6",
}
RACE_DAY = date(2019, 6, 30)
POST = pd.Timestamp("2019-06-30 05:25", tz="UTC")  # 14:25 JST
HOUR = pd.Timedelta(minutes=60)


# --------------------------------------------------------------------------- helpers


def form_frame(rows, *, seed: int = 0) -> pd.DataFrame:
    """A form frame from (horse_id, race_date, jurisdiction[, horse_wt_kg[, race_id]]) tuples, in
    a shuffled order."""
    out = []
    for i, row in enumerate(rows):
        horse, day, where = row[:3]
        weight = row[3] if len(row) > 3 else None
        race_id = row[4] if len(row) > 4 else f"{where}:{day.isoformat()}:V{i % 9 + 1}:{i:03d}"
        out.append(
            {
                "horse_id": horse,
                "race_id": race_id,
                "race_date": day,
                "jurisdiction": where,
                "trainer_code": "T1",
                "horse_wt_kg": math.nan if weight is None else float(weight),
                "finish_pos": 1 + i % 8,
                "win_odds": 8.5 if where == "jra" else math.nan,
            }
        )
    frame = pd.DataFrame(
        out,
        columns=[
            "horse_id",
            "race_id",
            "race_date",
            "jurisdiction",
            "trainer_code",
            "horse_wt_kg",
            "finish_pos",
            "win_odds",
        ],
    )
    order = np.random.default_rng(seed).permutation(len(frame))
    return frame.iloc[order].reset_index(drop=True)


def card_frame(rows, *, day: date = RACE_DAY) -> pd.DataFrame:
    """A card from (race_id, horse_id, post_utc[, horse_wt_kg]) tuples."""
    return pd.DataFrame(
        [
            {
                "race_id": r[0],
                "race_date": day,
                "horse_id": r[1],
                "jockey_code": f"J{i % 3}",
                "trainer_code": "T1",
                "actual_wt_kg": 57.0,
                "horse_wt_kg": math.nan if len(r) < 4 or r[3] is None else float(r[3]),
                "post_utc": r[2],
            }
            for i, r in enumerate(rows)
        ]
    )


def by_horse(features: pd.DataFrame, card: pd.DataFrame) -> dict[str, pd.Series]:
    assert len(features) == len(card), "one row per card row"
    assert list(features.columns[:2]) == ["race_id", "horse_id"]
    assert set(NAMED) <= set(layoff_mining.FEATURES), "the tested features are in FEATURES"
    assert list(features.columns[2:]) == list(layoff_mining.FEATURES)
    assert set(zip(features["race_id"], features["horse_id"], strict=True)) == set(
        zip(card["race_id"], card["horse_id"], strict=True)
    )
    return {row.horse_id: row for _, row in features.iterrows()}


def ref_layoff(days: list[date], race_day: date) -> tuple[float, float]:
    """(days_since_run, runs_since_layoff) from the run dates alone; NaN without an earlier run."""
    prior = sorted(d for d in days if d < race_day)
    if not prior:
        return math.nan, math.nan
    seq = [*prior, race_day]
    start = 0
    for i in range(1, len(seq)):
        if (seq[i] - seq[i - 1]).days >= LAYOFF_DAYS:
            start = i
    return float((race_day - prior[-1]).days), float(len(prior) - start)


def ref_median(weights: list[tuple[date, float | None]], race_day: date) -> float:
    past = [w for d, w in weights if d < race_day and w is not None]
    return float(statistics.median(past)) if past else math.nan


def approx_or_nan(got, expected) -> bool:
    if math.isnan(expected):
        return got is None or (isinstance(got, float) and math.isnan(got)) or pd.isna(got)
    return got == pytest.approx(expected)


# --------------------------------------------------------------------------- DoD 1: full form

# horse -> its runs as (days before RACE_DAY, jurisdiction); a negative offset is a later run
FULL_FORM = {
    "H1": [(200, "jra"), (21, "nar")],  # a NAR run between JRA runs: 21 days, not 200
    "H2": [(300, "jra"), (45, "overseas")],  # an overseas run: 45 days
    "H3": [(400, "jra"), (370, "jra"), (90, "jra")],  # JRA only: first back from 90 days
    "H4": [(150, "nar"), (120, "nar"), (30, "nar")],  # a NAR transfer, never a JRA run
    "H5": [(80, "nar"), (50, "jra"), (20, "nar")],  # no gap reaches 60: every run counts
    "H6": [(130, "jra"), (70, "nar"), (10, "jra")],  # gaps of exactly 60: two layoffs
    "H7": [(129, "jra"), (70, "nar"), (11, "jra")],  # gaps of 59: none
    "H8": [(40, "jra"), (0, "jra"), (-10, "nar")],  # today's own race and a later run
    "H9": [(-5, "nar"), (365, "overseas"), (64, "nar"), (3, "jra")],
}


def _full_form_rows() -> list[tuple]:
    return [
        (horse, RACE_DAY - timedelta(days=off), where)
        for horse, runs in FULL_FORM.items()
        for off, where in runs
    ]


@pytest.mark.parametrize("shift", [0, 25, 61])
def test_a_nar_run_shortens_the_layoff(shift):
    """days_since_run and runs_since_layoff read every earlier run, NAR and overseas included, and
    no run on or after the race day; checked on three race days over the same form."""
    day = RACE_DAY + timedelta(days=shift)
    form = form_frame(_full_form_rows(), seed=shift)
    post = POST + pd.Timedelta(days=shift)
    card = card_frame(
        [(f"jra:{day.isoformat()}:TOK:{i + 1:02d}", h, post) for i, h in enumerate(FULL_FORM)],
        day=day,
    )
    at = post - pd.Timedelta(minutes=11)
    out = by_horse(layoff_features(card, form, race_date=day, at=at), card)
    for horse, runs in FULL_FORM.items():
        dates = [RACE_DAY - timedelta(days=off) for off, _ in runs]
        since, layoff_runs = ref_layoff(dates, day)
        assert approx_or_nan(out[horse]["days_since_run"], since), (horse, shift)
        assert approx_or_nan(out[horse]["runs_since_layoff"], layoff_runs), (horse, shift)
        expected_flag = 1.0 if math.isnan(since) else 0.0
        assert out[horse]["no_run_found"] == pytest.approx(expected_flag), (horse, shift)

    if shift == 0:  # the ticket's case, by hand: the NAR run, not the JRA run 200 days back
        assert out["H1"]["days_since_run"] == pytest.approx(21.0)
        assert out["H2"]["days_since_run"] == pytest.approx(45.0)
        assert out["H4"]["days_since_run"] == pytest.approx(30.0)
        assert out["H1"]["runs_since_layoff"] == pytest.approx(1.0)
        assert out["H3"]["runs_since_layoff"] == pytest.approx(0.0)
        assert out["H5"]["runs_since_layoff"] == pytest.approx(3.0)
        assert out["H6"]["runs_since_layoff"] == pytest.approx(1.0)
        assert out["H7"]["runs_since_layoff"] == pytest.approx(3.0)
        assert out["H8"]["days_since_run"] == pytest.approx(40.0)


def test_only_the_jra_runs_give_a_longer_layoff():
    """The same horses with their NAR and overseas runs taken out of the form: the layoff is read
    from the JRA runs left, so it is the outside runs that shortened it."""
    jra_only = [r for r in _full_form_rows() if r[2] == "jra"]
    card = card_frame(
        [(f"jra:{RACE_DAY.isoformat()}:TOK:{i + 1:02d}", h, POST) for i, h in enumerate(FULL_FORM)]
    )
    out = by_horse(
        layoff_features(card, form_frame(jra_only), race_date=RACE_DAY, at=POST - HOUR / 2), card
    )
    assert out["H1"]["days_since_run"] == pytest.approx(200.0)
    assert out["H2"]["days_since_run"] == pytest.approx(300.0)
    assert out["H1"]["runs_since_layoff"] == pytest.approx(0.0)
    # H4 has no JRA run at all: with the NAR runs gone nothing is found
    assert math.isnan(float(out["H4"]["days_since_run"]))
    assert out["H4"]["no_run_found"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- DoD 2: no run found


def _debut_flags(columns) -> list[str]:
    return [c for c in columns if "debut" in c.lower() and not c.lower().endswith("_ae")]


@pytest.mark.parametrize("empty", [False, True])
def test_no_previous_run_found_is_not_a_confirmed_debut(empty):
    """A horse with no earlier run in the form gets no_run_found 1 and null layoff features, and
    no debut flag is set for it: absent form is unknown, not a debut. A horse whose only earlier
    run is a NAR run is not 'no run found'."""
    race = f"jra:{RACE_DAY.isoformat()}:NAK:03"
    rows = [
        ("N1", RACE_DAY, "jra", 470.0, race),  # its own race today: not an earlier run
        ("N1", RACE_DAY + timedelta(days=14), "jra", 472.0),  # a later run
        ("T1", RACE_DAY - timedelta(days=35), "nar", 455.0),  # a NAR transfer
        ("J1", RACE_DAY - timedelta(days=28), "jra", 500.0),
    ]
    form = form_frame([] if empty else rows)
    card = card_frame(
        [(race, "N0", POST, 468.0), (race, "N1", POST, 470.0), (race, "T1", POST, 459.0),
         (race, "J1", POST, 502.0)]
    )  # fmt: skip
    out = by_horse(layoff_features(card, form, race_date=RACE_DAY, at=POST - HOUR / 4), card)
    unknown = ("N0", "N1", "T1", "J1") if empty else ("N0", "N1")
    for horse in out:
        found = horse not in unknown
        assert out[horse]["no_run_found"] == pytest.approx(0.0 if found else 1.0), horse
        for name in ("days_since_run", "runs_since_layoff"):
            assert math.isnan(float(out[horse][name])) != found, (horse, name)
        for flag in _debut_flags(layoff_mining.FEATURES):
            value = out[horse][flag]
            assert pd.isna(value) or float(value) == 0.0, f"{horse}: {flag} says debut"
    for horse in unknown:
        assert math.isnan(float(out[horse]["body_wt_vs_median_kg"])), horse
    if not empty:
        assert out["T1"]["days_since_run"] == pytest.approx(35.0)
        assert out["T1"]["body_wt_vs_median_kg"] == pytest.approx(4.0)
        assert out["J1"]["body_wt_vs_median_kg"] == pytest.approx(2.0)


# --------------------------------------------------------------------------- as-of: body weight

POST_A = POST  # 05:25 UTC
POST_B = POST + pd.Timedelta(minutes=75)  # 06:40 UTC
RACE_A = f"jra:{RACE_DAY.isoformat()}:TOK:09"
RACE_B = f"jra:{RACE_DAY.isoformat()}:TOK:11"
# horse -> (race, post, today's weight, earlier and other runs as (days before RACE_DAY, weight))
WEIGHTS = {
    "A1": (RACE_A, POST_A, 480.0, [(200, 470.0), (120, 476.0), (60, 490.0), (30, None)]),
    "A2": (RACE_A, POST_A, 498.0, [(90, 500.0), (40, 504.0)]),
    "A3": (RACE_A, POST_A, None, [(50, 460.0)]),  # today's weight not reported
    "B1": (RACE_B, POST_B, 452.0, [(70, 440.0)]),
    "B2": (RACE_B, POST_B, 466.0, [(45, None), (20, None)]),  # no earlier weight
}


def _weight_form() -> pd.DataFrame:
    rows = []
    for horse, (race, _, today, past) in WEIGHTS.items():
        rows += [(horse, RACE_DAY - timedelta(days=off), "jra", w) for off, w in past]
        # today's own run (its weight in the form too) and a later run: never past weights
        rows.append((horse, RACE_DAY, "jra", today, race))
        rows.append((horse, RACE_DAY + timedelta(days=21), "jra", 600.0))
    return form_frame(rows, seed=7)


@pytest.mark.parametrize("bump", [0.0, 6.0])
@pytest.mark.parametrize(
    "at",
    [
        POST_A - pd.Timedelta(minutes=90),
        POST_A - pd.Timedelta(minutes=61),
        POST_A - HOUR,  # race A's weights announced (the gate is inclusive)
        POST_A - pd.Timedelta(minutes=11),
        POST_B - pd.Timedelta(minutes=61),
        POST_B - HOUR,  # race B's too
        POST_B - pd.Timedelta(minutes=6),
    ],
)
def test_body_weight_change_uses_only_announced_weights(at, bump):
    """body_wt_vs_median_kg is null until post - 60 min of the runner's own race, then today's
    weight minus the median of the weights of earlier runs only (not today's own run, not a later
    one, not a run without a weight)."""
    card = card_frame(
        [
            (race, horse, post, None if today is None else today + bump)
            for horse, (race, post, today, _) in WEIGHTS.items()
        ]
    )
    out = by_horse(layoff_features(card, _weight_form(), race_date=RACE_DAY, at=at), card)
    for horse, (_, post, today, past) in WEIGHTS.items():
        announced = at >= post - HOUR
        median = ref_median([(RACE_DAY - timedelta(days=o), w) for o, w in past], RACE_DAY)
        expected = today + bump - median if announced and today is not None else math.nan
        assert approx_or_nan(out[horse]["body_wt_vs_median_kg"], expected), (horse, at, bump)
    if at == POST_B - HOUR and bump == 0.0:  # by hand
        assert out["A1"]["body_wt_vs_median_kg"] == pytest.approx(4.0)
        assert out["A2"]["body_wt_vs_median_kg"] == pytest.approx(-4.0)
        assert out["B1"]["body_wt_vs_median_kg"] == pytest.approx(12.0)


# --------------------------------------------------------------------------- DoD 3, 4: the member


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def test_member_export_joins_in_stacking(tmp_path, monkeypatch):
    """The family's spec, and its confirmation members layoff_v1-t<k> and layoff_v1-placebo-t<k>
    written under the members folder in the harness's format, joining through
    stacking.join_members on every scored row."""
    spec = layoff_mining.mining_spec()
    assert spec.family_id == FAMILY and spec.ticket == 828 and spec.member == MEMBER
    assert tuple(spec.features) == tuple(layoff_mining.FEATURES)
    assert tuple(spec.checkpoints) == (11, 6) and spec.discovery_end == date(2019, 12, 31)
    assert layoff_mining.FAMILY == FAMILY and layoff_mining.MEMBER == MEMBER
    assert layoff_mining.LAYOFF_DAYS == LAYOFF_DAYS

    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    frame = C.make_frame()  # #808's synthetic harness frame, its planted features
    spec = layoff_mining.mining_spec(features=C.NAMES, seed=11)
    assert spec.family_id == FAMILY and spec.features == C.NAMES and spec.seed == 11
    registry = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    discovery = mining.discover(
        C.early(frame), spec, registry=registry, out_dir=data_dir / "reports"
    )
    assert C.survivor_set(discovery) == C.SURVIVORS  # premise
    registry.freeze_family(
        f"{FAMILY}-confirmation", mining.confirmation_spec(spec, discovery, n_boot=200)
    )

    result = layoff_mining.confirm(
        frame,
        spec,
        discovery,
        registry=registry,
        out_dir=data_dir / "reports" / "mining",
        n_boot=200,
    )
    assert isinstance(result, mining.Confirmation)
    named = {
        (str(r), int(cp)): str(m)
        for r, cp, m in result.table[["run", "checkpoint", "member"]].itertuples(index=False)
    }
    assert named == MEMBERS
    records = [r for r in registry.records() if r.family_id == f"{FAMILY}-confirmation"]
    assert {(r.params["run"], r.params["checkpoint"], r.params["member"]) for r in records} == {
        (run, cp, m) for (run, cp), m in MEMBERS.items()
    }
    members_dir = data_dir / "features" / "japan" / "members"
    assert sorted(result.members) == sorted(MEMBERS.values()), "rows and placebo exported"
    for name, path in result.members.items():
        assert path.parent == members_dir and path.is_file(), name
    assert all(p.stem.startswith(MEMBER) for p in members_dir.glob("*.parquet"))

    exports = []
    for name, path in result.members.items():
        preds = pd.read_parquet(path)
        assert len(preds) > 0, name
        assert set(C.STACKING_COLUMNS) <= set(preds.columns), name
        assert set(preds["member"].astype(str)) == {name}
        exports.append(preds[list(C.STACKING_COLUMNS)].astype({"race_id": str, "horse_id": str}))
    predictions = pd.concat(exports, ignore_index=True)

    late = np.array([d > C.DISCOVERY_END for d in frame["race_date"]])
    scored = frame.loc[late]
    keys = set(zip(scored["race_id"].astype(str), scored["horse_id"].astype(str), strict=True))
    rows = frame[["race_id", "horse_id", "race_date"]].drop_duplicates(["race_id", "horse_id"])
    rows = rows.astype({"race_id": str, "horse_id": str}).reset_index(drop=True)
    folds = [
        f
        for f in walk_forward(rows["race_date"], scheme=load_country_scheme("japan"))
        if f.test_start > C.DISCOVERY_END
    ]
    assert [f.test_start for f in folds] == list(C.QUARTERS)
    names = sorted(MEMBERS.values())
    level2 = stacking.join_members(rows, folds, predictions, members=names)
    assert len(level2.frame) == len(keys), "every scored row joins with every member"
    assert len(level2.provenance) == len(keys) * len(names)
    assert all(len(f.test_idx) for f in level2.folds)
    # D9's five seasons cannot hold on three synthetic quarters; the provenance is the check.
    assert len(stacking.check_level2(level2, min_seasons=0)) == len(folds)
