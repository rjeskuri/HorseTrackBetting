"""The v0 ordering refitted per walk-forward fold (#797): `fit_ordering_folds`, `OrderingFolds`,
the out-of-fold provenance file and `horsetrack japan ordering-fit --folds`.

Every expected value is derived here from the synthetic races and the fold windows: a fold's fit
is compared with `fit_ordering` (#115's tested in-sample fit) on exactly the fold's training rows,
and the fold each race or date belongs to is found from `walk_forward`'s windows. All data is
synthetic; the data dir is a tmp folder.

Rulings this file pins (reversible API details the ticket leaves open):
- A fold id is its test window's first day, `fold.test_start.isoformat()` (rating's `oof_fold`
  and the meld use the same label); `fit_ordering_folds` returns its fits keyed so, in fold order.
- `folds` are `walk_forward` folds over `frame["race_date"]`: positions into `frame`, as
  `calibration.oof_predict` takes them.
- `OrderingFolds.from_folds(folds, fits)` builds the lookup; a fold absent from `fits` (a failed
  fold) is outside the scored folds, so `for_date` raises KeyError for its dates.
- The command is `horsetrack japan ordering-fit --folds --oof PATH`, PATH being #114's
  win_calibration OOF (p_cal as p_win, joined to the store's results as `run_fit` does); the folds
  are Japan's folds.yaml over the fit races' dates. It writes `ordering_folds_oof-<id>.parquet`
  under `data_dir()/models/japan/v0/`, one row per scored race with `race_id`, `fold` (the fold
  id), `fit_id` and `train_end`. A fold that cannot fit is a failed registry record, its races are
  not in the file, and the command still exits 0.
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horsetrack.core.eval.folds import FoldScheme, load_country_scheme, walk_forward
from horsetrack.core.eval.registry import default_registry
from horsetrack.countries.japan.models.v0 import ordering
from horsetrack.countries.japan.models.v0.ordering import COLUMNS, OrderingFit, fit_ordering

FAMILY = "discounted_harville"
RUN_FAMILY = "japan-v0-ordering-folds-v1"
DATA_VAR = "HORSETRACK_DATA_DIR"
FIRST_DAY = date(2014, 6, 7)  # the v0 fit's first development day (a Saturday)

QUARTERLY = FoldScheme(
    unit="quarter",
    test_length=1,
    step=1,
    min_train=2,
    window="expanding",
    embargo_days=7,
    anchor_month=1,
)
MONTHLY_ROLLING = FoldScheme(
    unit="month",
    test_length=1,
    step=1,
    min_train=6,
    window="rolling",
    embargo_days=7,
    anchor_month=1,
)
SCHEMES = {"quarterly-expanding": QUARTERLY, "monthly-rolling": MONTHLY_ROLLING}


# ---------------------------------------------------------------------------------------------
# Synthetic races
# ---------------------------------------------------------------------------------------------


def weekend_days(start: date, end: date) -> list[date]:
    days, d = [], start
    while d <= end:
        if d.weekday() >= 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def make_races(
    rng,
    days,
    *,
    per_day=3,
    n_runners=8,
    lam_start=(0.6, 0.5),
    lam_end=(1.4, 1.1),
    dead_heat_share=0.0,
    incomplete_share=0.0,
):
    """Races on `days` from the discounted model, the discounts drifting linearly over time (so
    fits on different spans differ), sorted by race_id then horse_no.

    A `dead_heat_share` of races get a dead heat for first; an `incomplete_share` lose their
    third finisher (finish_pos missing). Both kinds are left out by `fit_ordering`."""
    n = len(days) * per_day
    t = np.linspace(0.0, 1.0, n)
    lam = np.column_stack([a + (b - a) * t for a, b in zip(lam_start, lam_end, strict=True)])
    logits = rng.normal(0.0, 1.0, size=(n, n_runners))
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    logp = np.log(p)
    rows = np.arange(n)
    taken = np.zeros_like(p, dtype=bool)
    key = rng.random((n, n_runners)) + 3.0
    for stage in range(3):
        scale = np.ones(n) if stage == 0 else lam[:, stage - 1]
        score = scale[:, None] * logp + rng.gumbel(size=p.shape)
        score[taken] = -np.inf
        pick = score.argmax(axis=1)
        taken[rows, pick] = True
        key[rows, pick] = stage
    order = np.argsort(key, axis=1)
    finish = np.empty((n, n_runners), dtype=float)
    finish[rows[:, None], order] = np.arange(1, n_runners + 1)[None, :]
    dead_heat = np.zeros((n, n_runners), dtype=bool)

    kind = rng.random(n)
    tie = kind < dead_heat_share
    second = finish == 2
    finish[tie[:, None] & second] = 1.0
    dead_heat[tie[:, None] & (finish == 1)] = True
    gone = (kind >= dead_heat_share) & (kind < dead_heat_share + incomplete_share)
    finish[gone[:, None] & (finish == 3)] = np.nan

    race_dates = np.repeat(np.array(days, dtype=object), per_day)
    race_no = np.tile(np.arange(1, per_day + 1), len(days))
    race_ids = [
        f"jra:{d.isoformat()}:TOK:{k:02d}" for d, k in zip(race_dates, race_no, strict=True)
    ]
    return pd.DataFrame(
        {
            "race_id": np.repeat(race_ids, n_runners),
            "race_date": np.repeat(race_dates, n_runners),
            "horse_no": np.tile(np.arange(1, n_runners + 1), n),
            "p_win": p.ravel(),
            "finish_pos": finish.ravel(),
            "dead_heat": dead_heat.ravel(),
        }
    )


def shuffled(rng, frame):
    return frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)


def fold_id(fold) -> str:
    return fold.test_start.isoformat()


def perturb_outside(frame, keep_idx):
    """Every row not in `keep_idx` changed: p_win sharpened (renormalised per race) and the first
    and third finishers swapped. Rows in `keep_idx` are untouched."""
    out = frame.copy()
    outside = np.ones(len(frame), dtype=bool)
    outside[np.asarray(keep_idx)] = False
    p = out["p_win"].to_numpy(copy=True)
    p[outside] = p[outside] ** 1.7
    out["p_win"] = p
    totals = out.groupby("race_id")["p_win"].transform("sum").to_numpy()
    out.loc[outside, "p_win"] = p[outside] / totals[outside]
    pos = out["finish_pos"].to_numpy(copy=True)
    first, third = outside & (pos == 1), outside & (pos == 3)
    pos[first], pos[third] = 3.0, 1.0
    out["finish_pos"] = pos
    return out


def development_frame(seed, **kwargs):
    rng = np.random.default_rng(seed)
    frame = make_races(rng, weekend_days(date(2018, 1, 6), date(2019, 12, 29)), **kwargs)
    return rng, shuffled(rng, frame)


# ---------------------------------------------------------------------------------------------
# fit_ordering_folds
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scheme_name", list(SCHEMES))
def test_each_fold_fits_only_its_training_races(scheme_name):
    """A fold's fit counts exactly its training races and does not move when every row outside
    its training rows (embargo, test window, later rows, and for a rolling window the rows before
    it) is changed, while a fit that took in its test window would."""
    rng, frame = development_frame(797)
    folds = walk_forward(frame["race_date"], scheme=SCHEMES[scheme_name])
    assert len(folds) >= 5

    fits = ordering.fit_ordering_folds(frame, folds=folds, family=FAMILY)

    assert list(fits) == [fold_id(f) for f in folds]
    for fold in folds:
        fit = fits[fold_id(fold)]
        assert isinstance(fit, OrderingFit)
        assert fit.family == FAMILY
        assert fit.n_races == frame.iloc[fold.train_idx]["race_id"].nunique(), fold_id(fold)
        latest = max(frame.iloc[fold.train_idx]["race_date"])
        assert latest <= fold.train_end < fold.test_start

    for m in (0, len(folds) // 2, len(folds) - 1):
        fold = folds[m]
        changed = perturb_outside(frame, fold.train_idx)
        refit = ordering.fit_ordering_folds(changed, folds=folds, family=FAMILY)
        assert refit[fold_id(fold)] == fits[fold_id(fold)], fold_id(fold)
        # The change is not vacuous: a fit that also read the fold's test window sees it.
        seen = np.union1d(fold.train_idx, fold.test_idx)
        leaky_before = fit_ordering(frame.iloc[seen], family=FAMILY)
        leaky_after = fit_ordering(changed.iloc[seen], family=FAMILY)
        assert leaky_before.lambdas != leaky_after.lambdas


@pytest.mark.parametrize(
    "scheme_name, seed, dead_heat_share, incomplete_share",
    [
        ("quarterly-expanding", 7971, 0.0, 0.0),
        ("quarterly-expanding", 7972, 0.06, 0.04),
        ("monthly-rolling", 7973, 0.05, 0.05),
    ],
)
def test_fold_fit_equals_fit_ordering_on_the_same_rows(
    scheme_name, seed, dead_heat_share, incomplete_share
):
    """Each fold's fit is `fit_ordering` on the fold's training rows: same discounts, fit id and
    race count (dead heats and incomplete results left out the same way); and the fits differ
    from fold to fold, so one fit reused for every fold cannot pass."""
    _, frame = development_frame(
        seed, dead_heat_share=dead_heat_share, incomplete_share=incomplete_share
    )
    folds = walk_forward(frame["race_date"], scheme=SCHEMES[scheme_name])

    fits = ordering.fit_ordering_folds(frame, folds=folds, family=FAMILY)

    assert len(fits) == len(folds)
    for fold in folds:
        expected = fit_ordering(frame.iloc[fold.train_idx], family=FAMILY)
        assert fits[fold_id(fold)] == expected, fold_id(fold)
    assert len({fit.fit_id for fit in fits.values()}) == len(folds)
    whole = fit_ordering(frame, family=FAMILY)
    assert all(fit.fit_id != whole.fit_id for fit in fits.values())


# ---------------------------------------------------------------------------------------------
# OrderingFolds.for_date
# ---------------------------------------------------------------------------------------------


def test_for_date_returns_the_fit_of_the_fold_holding_the_date():
    """Every calendar day of a scored test window maps to that fold's fit; a day before the first
    window, after the last, or in a failed fold's window raises KeyError."""
    _, frame = development_frame(7974)
    folds = walk_forward(frame["race_date"], scheme=QUARTERLY)
    fits = ordering.fit_ordering_folds(frame, folds=folds, family=FAMILY)
    lookup = ordering.OrderingFolds.from_folds(folds, fits)

    def holding(day):
        for fold in folds:
            if fold.test_start <= day <= fold.test_end:
                return fold
        return None

    day = folds[0].test_start - timedelta(days=40)
    n_inside = 0
    while day <= folds[-1].test_end + timedelta(days=40):
        fold = holding(day)
        if fold is None:
            with pytest.raises(KeyError):
                lookup.for_date(day)
        else:
            n_inside += 1
            assert lookup.for_date(day) == fits[fold_id(fold)], day
        day += timedelta(days=1)
    assert n_inside == (folds[-1].test_end - folds[0].test_start).days + 1

    # A fold with no fit (it failed) is not a scored fold.
    failed = folds[2]
    partial = {k: v for k, v in fits.items() if k != fold_id(failed)}
    lookup = ordering.OrderingFolds.from_folds(folds, partial)
    for day in (failed.test_start, failed.test_start + timedelta(days=45), failed.test_end):
        with pytest.raises(KeyError):
            lookup.for_date(day)
    assert lookup.for_date(failed.test_start - timedelta(days=1)) == fits[fold_id(folds[1])]
    assert lookup.for_date(failed.test_end + timedelta(days=1)) == fits[fold_id(folds[3])]


# ---------------------------------------------------------------------------------------------
# The command: horsetrack japan ordering-fit --folds
# ---------------------------------------------------------------------------------------------

RUNNERS_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("race_date", pa.date32()),
        ("horse_no", pa.int32()),
        ("win_odds", pa.float64()),
        ("finish_pos", pa.int32()),
        ("is_scratched", pa.bool_()),
        ("dead_heat", pa.bool_()),
    ]
)
RACES_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("meeting_id", pa.string()),
        ("race_date", pa.date32()),
        ("venue", pa.string()),
        ("race_no", pa.int32()),
        ("race_class", pa.string()),
        ("race_class_raw", pa.string()),
    ]
)
OOF_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("horse_no", pa.int64()),
        ("fold", pa.int64()),
        ("q", pa.float64()),
        ("p_cal", pa.float64()),
    ]
)
SHIPPED_ID = "0123456789ab"


def development_races(seed, *, last_day=date(2020, 9, 27), training_dead_heats=False):
    """Two races every weekend day from 2014-06-07 to `last_day`. With `training_dead_heats`,
    every race before 2020 has a dead heat for first, so the first scored fold (2020-Q1) has no
    race to fit on."""
    rng = np.random.default_rng(seed)
    frame = make_races(rng, weekend_days(FIRST_DAY, last_day), per_day=2, n_runners=8)
    if training_dead_heats:
        early = (frame["race_date"] < date(2020, 1, 1)).to_numpy()
        pos = frame["finish_pos"].to_numpy(copy=True)
        tie = early & ((pos == 1) | (pos == 2))
        pos[tie] = 1.0
        frame["finish_pos"] = pos
        frame.loc[tie, "dead_heat"] = True
    return frame


def write_development_data(tmp_path, monkeypatch, frame):
    """The store's runners and races and #114's OOF (p_cal = the frame's p_win) under a tmp data
    dir, all sorted by race_id then horse_no; returns (data dir, OOF path)."""
    data = (tmp_path / "data").resolve()
    monkeypatch.setenv(DATA_VAR, str(data))
    store = data / "processed" / "jra"
    store.mkdir(parents=True)
    q = frame["p_win"].to_numpy() ** 0.7
    q = q / frame.assign(q=q).groupby("race_id")["q"].transform("sum").to_numpy()
    runners = pd.DataFrame(
        {
            "race_id": frame["race_id"],
            "race_date": frame["race_date"],
            "horse_no": frame["horse_no"].astype("int32"),
            "win_odds": 0.8 / q,
            "finish_pos": pd.array(frame["finish_pos"], dtype="Int32"),
            "is_scratched": False,
            "dead_heat": frame["dead_heat"],
        }
    )
    pq.write_table(
        pa.Table.from_pandas(runners, schema=RUNNERS_SCHEMA, preserve_index=False),
        store / "runners.parquet",
    )
    races = frame.drop_duplicates("race_id")[["race_id", "race_date"]].reset_index(drop=True)
    races = races.assign(
        meeting_id=[f"jra:{d.isoformat()}:TOK" for d in races["race_date"]],
        venue="TOK",
        race_no=[int(r.rsplit(":", 1)[1]) for r in races["race_id"]],
        race_class="C1",
        race_class_raw="1-win",
    )
    pq.write_table(
        pa.Table.from_pandas(races, schema=RACES_SCHEMA, preserve_index=False),
        store / "races.parquet",
    )
    oof = pd.DataFrame(
        {
            "race_id": frame["race_id"],
            "horse_no": frame["horse_no"].astype("int64"),
            "fold": 0,
            "q": q,
            "p_cal": frame["p_win"],
        }
    )
    models = data / "models" / "japan" / "v0"
    models.mkdir(parents=True)
    oof_path = models / "win_calibration_oof-aaaaaaaaaaaa.parquet"
    pq.write_table(pa.Table.from_pandas(oof, schema=OOF_SCHEMA, preserve_index=False), oof_path)
    return data, oof_path


def run_command(oof_path):
    from typer.testing import CliRunner

    from horsetrack.cli import app

    return CliRunner().invoke(app, ["japan", "ordering-fit", "--folds", "--oof", str(oof_path)])


def japan_folds(frame):
    folds = walk_forward(frame["race_date"], scheme=load_country_scheme("japan"))
    # Japan's 22-quarter burn-in from 2014-06-07 puts the first scored quarter at 2020-Q1.
    assert [f.test_start for f in folds] == [date(2020, 1, 1), date(2020, 4, 1), date(2020, 7, 1)]
    return folds


def read_oof_file(data):
    found = sorted((data / "models" / "japan" / "v0").glob("ordering_folds_oof-*.parquet"))
    assert len(found) == 1, found
    return pd.read_parquet(found[0])


def as_day(value):
    return pd.Timestamp(value).date()


def test_oof_file_names_the_fold_and_fit_of_every_scored_race(tmp_path, monkeypatch):
    """One row per race of every scored test window, none for a training-only race; each row
    names its fold, the fold's train_end and the fit id of `fit_ordering` on the races up to that
    train_end (from 2014-06-07, the embargo week left out)."""
    frame = development_races(7975)
    data, oof_path = write_development_data(tmp_path, monkeypatch, frame)
    folds = japan_folds(frame)

    result = run_command(oof_path)

    assert result.exit_code == 0, result.output
    oof = read_oof_file(data)
    assert {"race_id", "fold", "fit_id", "train_end"} <= set(oof.columns)
    assert not oof["race_id"].duplicated().any()
    races = frame.drop_duplicates("race_id").set_index("race_id")["race_date"]
    scored = races[races >= folds[0].test_start]
    assert set(oof["race_id"]) == set(scored.index)

    by_race = oof.set_index("race_id")
    for fold in folds:
        in_window = scored[(scored >= fold.test_start) & (scored <= fold.test_end)].index
        assert len(in_window) > 0
        rows = by_race.loc[in_window]
        expected = fit_ordering(frame[frame["race_date"] <= fold.train_end][COLUMNS], family=FAMILY)
        assert set(rows["fold"].astype(str)) == {fold_id(fold)}
        assert {as_day(v) for v in rows["train_end"]} == {fold.train_end}
        assert set(rows["fit_id"]) == {expected.fit_id}, fold_id(fold)
    assert oof["fit_id"].nunique() == len(folds)


def test_the_folds_run_records_one_registry_record_per_fold_failed_folds_included(
    tmp_path, monkeypatch
):
    """Family japan-v0-ordering-folds-v1 gets one record per fold: 2020-Q1, with no clean race
    before it, is a failed record and has no OOF rows; the other two are scored and name their
    fold's fit id."""
    frame = development_races(7976, training_dead_heats=True)
    data, oof_path = write_development_data(tmp_path, monkeypatch, frame)
    folds = japan_folds(frame)

    result = run_command(oof_path)

    assert result.exit_code == 0, result.output
    records = default_registry("japan").records(RUN_FAMILY)
    assert len(records) == len(folds)
    assert sorted(r.status for r in records) == ["failed", "scored", "scored"]

    oof = read_oof_file(data)
    first = folds[0]
    assert not (oof["fold"].astype(str) == fold_id(first)).any()
    races = frame.drop_duplicates("race_id").set_index("race_id")["race_date"]
    assert set(oof["race_id"]) == set(races[races >= folds[1].test_start].index)

    named = {v for r in records if r.status == "scored" for v in r.components.values()}
    for fold in folds[1:]:
        expected = fit_ordering(frame[frame["race_date"] <= fold.train_end][COLUMNS], family=FAMILY)
        assert expected.fit_id in named, fold_id(fold)


def test_the_folds_run_leaves_the_shipped_ordering_fit_and_its_pointer_unchanged(
    tmp_path, monkeypatch
):
    """The in-sample ordering fit, its manifest and current.json are byte for byte as they were,
    and the pointer still names the shipped fit."""
    frame = development_races(7977)
    data, oof_path = write_development_data(tmp_path, monkeypatch, frame)
    models = data / "models" / "japan" / "v0"
    shipped = OrderingFit(FAMILY, (0.81, 0.67), SHIPPED_ID, 12345)
    fit_path = models / f"ordering-{SHIPPED_ID}.json"
    manifest_path = models / f"manifest-ordering-{SHIPPED_ID}.json"
    pointer = models / "current.json"
    fit_path.write_text(shipped.to_json())
    manifest_path.write_text(json.dumps({"fit_id": SHIPPED_ID, "n_races": 12345}, indent=2))
    pointer.write_text(
        json.dumps({"win": "win_calibration-bbbbbbbbbbbb.json", "ordering": fit_path.name})
    )
    before = {p: p.read_bytes() for p in (fit_path, manifest_path, pointer)}

    result = run_command(oof_path)

    assert result.exit_code == 0, result.output
    read_oof_file(data)  # the run did write its folds
    assert {p: p.read_bytes() for p in before} == before
    assert json.loads(pointer.read_text())["ordering"] == fit_path.name
    assert OrderingFit.from_json(fit_path.read_text()) == shipped
