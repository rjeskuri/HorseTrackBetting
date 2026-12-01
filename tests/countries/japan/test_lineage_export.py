"""The lineage members' out-of-fold per-runner export (#752; #95's members, #538's E37 study),
so #98's meld can read them (`models.meld.member_frame`) beside its other members.

Contract pinned here, in `horsetrack.countries.japan.studies.lineage`:

- `lineage_export(level1, features, members, outer, selection, base_u, base_se, *,
  checkpoint=None, log=print) -> pd.DataFrame`. level1: the study's level-1 frame (race_id,
  horse_id, race_date, finish_pos, jockey_key, trainer_key, sire_id; any index). features: lineage
  variant key -> its `lineage_feature` as a float array per level1 row. members: rating pair
  (drift_var_per_day, scale) -> the rating member per level1 row (a Series on level1's index).
  outer: the outer folds (`core.eval.folds.Fold`, positions into level1). selection: one
  `studies.ability.select_discounts` row per outer fold (fold, drift_var_per_day, scale, "pooled
  w2", "pooled w3"). base_u, base_se: the base member's u and se_u per level1 row (NaN off the
  outer test rows). Returns one row per level1 row in some outer fold's test rows and no other:
  race_id, horse_id, race_date, oof_fold (the fold's test start, ISO, e.g. "2024-04-01") and, per
  variant key, `u_<key>` and `se_u_<key>`: the u and se_u of the study's lineage member on that
  fold, i.e. AbilityModel(k=3, discounts (1, w2, w3), the entities `studies.ability.fit_entities`
  keeps under the sire rule, features [rating, lineage]) fitted on the fold's training rows at the
  fold's rating pair, or the base member's u and se_u where the fold's training rows have the
  feature 0 throughout (the spec's empty_feature rule).
  checkpoint: a file path (its directory exists). After each finished fold the work so far is
  saved there; a run started with the checkpoint of a stopped run fits only what that run had not
  finished, at most the fold it was stopped in, and returns the same frame as a run never stopped.
- `write_export(export, spec_hash, builds) -> Path`: the export as parquet under
  `$HORSETRACK_DATA_DIR/features/japan/`, its name carrying spec_hash[:12] and a digest of
  `builds` (another spec or other builds: another file), readable column- and date-scoped as
  `studies.meld.read_members` reads its exports.

Not pinned: the checkpoint's format and name, extra export columns (the base member's u, the
fold's selection), the row order, the log text, the run's wiring (`run_study`) and its records.
Expected values are `models.ability.AbilityModel` fits made by `lineage_export_synth.reference`
(library code on main, not the code under test) and the folds' own indices. Every RNG is seeded.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import collections
import hashlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from horsetrack.countries.japan.models import ability as ability_model
from horsetrack.countries.japan.models import meld
from horsetrack.countries.japan.studies.lineage import lineage_export, write_export

# isort: split
from lineage_export_synth import (
    LATE,
    VARIANT_KEYS,
    Inputs,
    label,
    make_inputs,
    reference,
    with_places_reversed,
)

KEY = ["race_id", "horse_id"]
SPEC_HASH = hashlib.sha256(b"the lineage export spec").hexdigest()
BUILDS = {"store": "jra-2026-11-30", "pedigree": "netkeiba-2026-11-29"}


class Stop(BaseException):
    """A stop mid-run (as a kill or Ctrl-C): not an Exception, so no fit-failure handler
    swallows it."""


def export(inputs: Inputs, **kwargs) -> pd.DataFrame:
    """lineage_export on the inputs, quietly."""
    return lineage_export(
        inputs.level1,
        inputs.features,
        inputs.members,
        inputs.outer,
        inputs.selection,
        inputs.base_u,
        inputs.base_se,
        log=lambda *_: None,
        **kwargs,
    )


def keyed(frame: pd.DataFrame) -> pd.DataFrame:
    """The export on (race_id, horse_id), checked unique."""
    out = frame.astype({"race_id": object, "horse_id": object}).set_index(KEY)
    assert out.index.is_unique, "the export repeats a (race_id, horse_id)"
    return out.sort_index()


def outer_rows(inputs: Inputs) -> pd.DataFrame:
    """Every outer test row of level1 with its fold label and its position in level1."""
    parts = []
    for fold in inputs.outer:
        part = inputs.level1.iloc[fold.test_idx][KEY].astype(object).copy()
        part["fold"] = label(fold)
        part["position"] = fold.test_idx
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def inputs() -> Inputs:
    return make_inputs()


@pytest.fixture(scope="module")
def uninterrupted(inputs) -> pd.DataFrame:
    return export(inputs)


# ---------------------------------------------------------------------------------------------
# DoD: the export exists: each outer test row once, each variant's out-of-fold u and se_u
# ---------------------------------------------------------------------------------------------


def test_export_holds_each_variants_fold_fit_on_every_outer_test_row(inputs, uninterrupted):
    """One row per outer test row (none from the inner quarters before 2024), race_date the row's
    own, and per variant the u and se_u of the study's lineage member fitted on the row's fold:
    four folds at other rating pairs and discounts, three variants (one whose first two folds
    train on a zero feature and so carry the base member). The variants and the folds' settings
    move the values, so a constant, a shared column or one fold's fit for all fails."""
    got = keyed(uninterrupted)
    rows = outer_rows(inputs)
    assert set(got.index) == set(map(tuple, rows[KEY].to_numpy()))
    assert len(got) == len(rows) < len(inputs.level1)
    values = [f"{p}_{k}" for k in VARIANT_KEYS for p in ("u", "se_u")]
    for col in ("race_date", "oof_fold", *values):
        assert col in got.columns, col

    at = got.reindex(pd.MultiIndex.from_frame(rows[KEY]))
    want_date = inputs.level1["race_date"].to_numpy()[rows["position"].to_numpy()]
    np.testing.assert_array_equal(
        pd.to_datetime(at["race_date"]).to_numpy().astype("datetime64[D]"),
        pd.to_datetime(want_date).to_numpy().astype("datetime64[D]"),
    )
    pos = rows["position"].to_numpy()
    for key in VARIANT_KEYS:
        u, se = reference(inputs, key)
        np.testing.assert_allclose(at[f"u_{key}"].to_numpy(float), u[pos], rtol=0, atol=1e-6)
        np.testing.assert_allclose(at[f"se_u_{key}"].to_numpy(float), se[pos], rtol=0, atol=1e-6)
        assert np.isfinite(at[f"u_{key}"].to_numpy(float)).all(), key
        assert (at[f"se_u_{key}"].to_numpy(float) > 0).all(), key

    # the zero-feature folds take the base member; the fitted folds do not
    early = rows["fold"].isin(["2024-01-01", "2024-04-01"]).to_numpy()
    np.testing.assert_allclose(at[f"u_{LATE}"].to_numpy(float)[early], inputs.base_u[pos][early])
    assert np.abs(at[f"u_{LATE}"].to_numpy(float)[~early] - inputs.base_u[pos][~early]).min() > 0
    a, b = (at[f"u_{k}"].to_numpy(float) for k in VARIANT_KEYS[:2])
    assert np.abs(a - b).max() > 1e-3, "the fixture should tell the variants apart"


# ---------------------------------------------------------------------------------------------
# Tests that must pass: the export's oof_fold is out of fold for its row
# ---------------------------------------------------------------------------------------------


def test_each_rows_oof_fold_is_the_quarter_it_is_tested_in_and_never_trained_on(
    inputs, uninterrupted
):
    """Every row's oof_fold names the outer fold whose test rows hold it: its race day falls in
    that quarter, and none of the fold's training rows is from its race or from that day on."""
    got = keyed(uninterrupted)
    rows = outer_rows(inputs)
    at = got.reindex(pd.MultiIndex.from_frame(rows[KEY]))
    assert at["oof_fold"].astype(str).str.strip().tolist() == rows["fold"].tolist()

    by_label = {label(f): f for f in inputs.outer}
    days = inputs.level1["race_date"].to_numpy().astype("datetime64[D]")
    races = inputs.level1["race_id"].to_numpy(dtype=object)
    for fold_label, part in rows.groupby("fold"):
        fold = by_label[fold_label]
        trained = set(races[fold.train_idx])
        assert not trained & set(part["race_id"]), fold_label
        mine = days[part["position"].to_numpy()]
        assert mine.min() >= np.datetime64(fold.test_start, "D")
        assert mine.min() > days[fold.train_idx].max(), fold_label


def test_a_folds_rows_ignore_its_own_and_later_outcomes_and_follow_earlier_ones(
    inputs, uninterrupted
):
    """The leakage test, per outer fold j: reversing every finishing order of j's test rows
    leaves every exported value of folds up to j (j's own rows included) exactly as it was, and
    moves some value of fold j + 1, which trains on them, so the test can fail."""
    base = keyed(uninterrupted)
    values = [f"u_{k}" for k in VARIANT_KEYS] + [f"se_u_{k}" for k in VARIANT_KEYS]
    labels = [label(f) for f in inputs.outer]
    for j, fold in enumerate(inputs.outer[:-1]):
        changed = keyed(export(with_places_reversed(inputs, fold.test_idx)))
        assert changed.index.equals(base.index)
        upto = base["oof_fold"].astype(str).isin(labels[: j + 1]).to_numpy()
        np.testing.assert_array_equal(
            changed.loc[upto, values].to_numpy(float),
            base.loc[upto, values].to_numpy(float),
            err_msg=f"fold {labels[j]}'s outcomes reached a row of a fold up to it",
        )
        nxt = base["oof_fold"].astype(str).eq(labels[j + 1]).to_numpy()
        before, after = base.loc[nxt, values], changed.loc[nxt, values]
        moved = np.abs(after.to_numpy(float) - before.to_numpy(float))
        assert moved.max() > 1e-6, f"fold {labels[j + 1]} should train on {labels[j]}'s outcomes"


# ---------------------------------------------------------------------------------------------
# DoD: models.meld.member_frame accepts the export beside #98's members
# ---------------------------------------------------------------------------------------------


def test_the_written_export_lands_under_features_japan_named_by_spec_and_builds(
    tmp_path, monkeypatch, uninterrupted
):
    """write_export puts a parquet under the data dir's features/japan, named by the spec's
    digest and the builds' (another spec, other builds: other files; the same: the same file),
    and it reads back with every column and value, date-scoped as the meld reads its exports."""
    data = tmp_path / "data"
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(data))
    path = write_export(uninterrupted, SPEC_HASH, BUILDS)
    assert path.parent.resolve() == (data / "features" / "japan").resolve()
    assert path.suffix == ".parquet" and path.is_file()
    assert SPEC_HASH[:12] in path.name

    other_spec = hashlib.sha256(b"another spec").hexdigest()
    names = {
        path.name,
        write_export(uninterrupted, other_spec, BUILDS).name,
        write_export(uninterrupted, SPEC_HASH, BUILDS | {"store": "jra-2026-12-01"}).name,
    }
    assert len(names) == 3, "the name should follow both the spec and the builds"
    assert write_export(uninterrupted, SPEC_HASH, dict(reversed(BUILDS.items()))).name == path.name

    back = pq.read_table(path).to_pandas()
    pd.testing.assert_frame_equal(
        keyed(back)[sorted(keyed(uninterrupted).columns)].drop(columns="race_date"),
        keyed(uninterrupted)[sorted(keyed(uninterrupted).columns)].drop(columns="race_date"),
        check_dtype=False,
    )
    start = pd.Timestamp("2024-07-01")
    scoped = pq.read_table(
        path,
        columns=["race_id", "horse_id", "race_date", "oof_fold", f"u_{LATE}"],
        filters=[("race_date", ">=", start)],
    ).to_pandas()
    want = pd.to_datetime(uninterrupted["race_date"]) >= start
    assert len(scoped) == int(want.sum()) > 0
    assert set(scoped["oof_fold"].astype(str)) == {"2024-07-01", "2024-10-01"}


def test_member_frame_takes_the_export_beside_another_member(tmp_path, monkeypatch, inputs):
    """The written export, read back and turned into members as the meld turns u columns (the
    log-softmax within each race), aligns in `models.meld.member_frame` beside a synthetic
    rating member on a base whose fold is each row's D9 quarter: no race is dropped, and each
    lineage column is its u's log-softmax over the race's starters."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path / "data"))
    rows = pq.read_table(write_export(export(inputs), SPEC_HASH, BUILDS)).to_pandas()
    ids = {k: rows[k].to_numpy(dtype=object) for k in ("race_id", "horse_id")}
    codes = pd.factorize(ids["race_id"])[0]
    members = {
        key: pd.DataFrame(
            {**ids, "oof_fold": rows["oof_fold"].to_numpy(dtype=object)}
            | {"logp": meld._log_softmax(rows[f"u_{key}"].to_numpy(float), codes)}
        )
        for key in VARIANT_KEYS
    }
    base = outer_rows(inputs)[[*KEY, "fold"]]
    rng = np.random.default_rng(7520)
    other = base[KEY].assign(oof_fold=base["fold"], logp=rng.normal(-2.0, 0.5, len(base)))
    framed = meld.member_frame({"rating": other, **members}, base)

    assert len(framed) == len(base), "a race was dropped: some runner lacks a lineage member"
    want = rows.set_index(KEY)
    for key in VARIANT_KEYS:
        assert np.isfinite(framed[key]).all()
        sums = np.exp(framed[key]).groupby(framed["race_id"].to_numpy()).sum()
        np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9)
        u = want.loc[pd.MultiIndex.from_frame(framed[KEY]), f"u_{key}"].to_numpy(float)
        shifted = framed[key].to_numpy() - u
        spread = pd.Series(shifted).groupby(framed["race_id"].to_numpy()).agg(np.ptp)
        assert spread.max() < 1e-9, f"{key}: logp is not u less a per-race constant"


# ---------------------------------------------------------------------------------------------
# DoD / tests that must pass: a stopped run resumes from its last finished fold
# ---------------------------------------------------------------------------------------------


def counting_fit(monkeypatch, stop_after: int | None = None) -> list[int]:
    """Patch AbilityModel.fit (the library's, wherever it is called from) to record each fit's
    training size and, when stop_after is given, to raise Stop instead of the fit after that
    many fits. Returns the record."""
    seen: list[int] = []
    real = ability_model.AbilityModel.fit

    def fit(self, frame):
        if stop_after is not None and len(seen) >= stop_after:
            raise Stop()
        seen.append(len(frame))
        return real(self, frame)

    monkeypatch.setattr(ability_model.AbilityModel, "fit", fit)
    return seen


@pytest.mark.parametrize("stopped_share", [0.2, 0.55, 0.85])
def test_a_resumed_export_equals_an_uninterrupted_one_and_refits_no_finished_fold(
    tmp_path, monkeypatch, inputs, uninterrupted, stopped_share
):
    """An uninterrupted run fits T models, at most M of them on one fold's training rows. A run
    stopped after k of its fits (early, midway, late), then started again with the same
    checkpoint, returns a frame equal to the uninterrupted one, fitting at most T - k + M - 1
    models (all but the finished folds' fits, at most the stopped fold redone). A third start
    with the finished checkpoint fits nothing and returns the same frame again."""
    with monkeypatch.context() as patch:
        full = counting_fit(patch)
        again = export(inputs)
    total = len(full)
    per_fold = max(collections.Counter(full).values())
    assert total >= 8 and len(collections.Counter(full)) == len(inputs.outer)
    pd.testing.assert_frame_equal(keyed(again), keyed(uninterrupted))

    checkpoint = tmp_path / "lineage-checkpoint"
    k = max(1, int(round(total * stopped_share)))
    with monkeypatch.context() as patch:
        counting_fit(patch, stop_after=k)
        with pytest.raises(Stop):
            export(inputs, checkpoint=checkpoint)

    with monkeypatch.context() as patch:
        resumed_fits = counting_fit(patch)
        resumed = export(inputs, checkpoint=checkpoint)
    assert 0 < len(resumed_fits) <= total - k + per_fold - 1, (
        f"resumed {len(resumed_fits)} fits of {total} after {k} finished "
        f"(at most {per_fold} a fold)"
    )
    pd.testing.assert_frame_equal(
        keyed(resumed), keyed(uninterrupted), check_exact=False, rtol=0, atol=1e-10
    )

    with monkeypatch.context() as patch:
        third = counting_fit(patch)
        finished = export(inputs, checkpoint=checkpoint)
    assert third == [], "a finished checkpoint should leave nothing to fit"
    pd.testing.assert_frame_equal(
        keyed(finished), keyed(uninterrupted), check_exact=False, rtol=0, atol=1e-10
    )


def test_a_checkpointed_run_never_stopped_equals_one_without_a_checkpoint(
    tmp_path, inputs, uninterrupted
):
    """The checkpoint changes nothing in a run that is never stopped."""
    got = export(inputs, checkpoint=tmp_path / "fresh-checkpoint")
    pd.testing.assert_frame_equal(
        keyed(got), keyed(uninterrupted), check_exact=False, rtol=0, atol=1e-10
    )
