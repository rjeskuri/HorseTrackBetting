"""Ticket #813: gradient-boosting all-feature variants as ensemble members.

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.ensemble_gbm`` beside the mining harness (``mining.py``):

- ``FAMILY = "japan-ensemble-gbm-v1"``, ``TICKET = 813``; the frozen grid ``FORMS = ("input",
  "offset")`` (form a: ln_q_final among the inputs; form b: ln q as an offset, how it enters
  being the coder's ruling), ``MAX_DEPTHS = (3, 6)``, ``LEARNING_RATES = (0.05, 0.1)``,
  ``MAX_ITER = 300``.
- ``GbmSpec`` (frozen, keyword-only): ``features`` (required), ``family_id = FAMILY``, ``ticket =
  TICKET``, ``checkpoints = (11, 6)``, ``scored_after = date(2019, 12, 31)``, ``forms = FORMS``,
  ``max_depths = MAX_DEPTHS``, ``learning_rates = LEARNING_RATES``, ``max_iter = MAX_ITER``,
  ``k_grid = (1.1, 1.25, 1.5, 2.0)``, ``seed = TICKET``. Tests pass a smaller ``max_iter`` or grid
  to stay quick on tiny frames.
- ``variants(spec) -> list[Variant]``: one per grid point (form x max_depth x learning_rate),
  each with ``form``, ``max_depth``, ``learning_rate`` and a distinct, file-safe ``name``; its
  members are ``gbm_<name>_v1-t<k>`` (real) and ``gbm_<name>_v1-placebo-t<k>`` (the same pipeline
  on the features shuffled within race), as ``mining._member_name`` names a member's checkpoint
  and placebo.
- ``family_spec(spec) -> dict``: plain JSON, the pre-registered spec, changed by any field of the
  grid, the features or the seed.
- ``run(frame, spec, *, registry, out_dir, n_boot=1000) -> GbmRun`` (``table``, ``members`` by
  name -> path, ``report``): freezes ``family_spec(spec)`` on ``spec.family_id`` first (another
  spec frozen there is ``FamilyAlreadyFrozen``; an ``out_dir`` inside the repository is
  ``LicensedOutputInRepo``; both before any fit or file). The frame is ``mining.confirm``'s
  (race_id, horse_id, race_date, meeting_id, checkpoint, won, ln_q_final, ln_q_proj,
  win_dividend, era_pre_reform and the features). Per checkpoint, variant, run and
  ``core.eval.folds.walk_forward`` fold of config/folds.yaml whose test window starts after
  ``scored_after``, it fits a scikit-learn histogram gradient-boosting model on the fold's
  training rows only (each feature's raw value one column of the model's X), with early stopping
  on an inner chronological split of those training rows (the latest of them validate), and
  predicts the fold's test rows with ln_q_proj in place of ln_q_final, p the softmax of the
  logits within race. Each member's out-of-fold rows go to
  ``$HORSETRACK_DATA_DIR/features/japan/members/<member>.parquet`` in
  ``models.stacking.join_members``'s long format (race_id, horse_id, member, logp, p,
  member_fold, member_train_end = the fold's train_end).
- One registry record per (variant, run, checkpoint, k) in ``spec.family_id``, params holding
  ``form``, ``max_depth``, ``learning_rate``, ``run`` ("real" or "placebo"), ``checkpoint``, ``k``
  and ``member``; each is a leaderboard row (``leaderboard_backfill.legacy_rows``) with option id
  ``<family>/<variant>``, kind "member" (real) or "comparator" (placebo), pool WIN, selection
  ``predicted_final@T-<k>``, withheld (D21), measured from the Win bets at p / exp(ln_q_proj) >= k
  settled at win_dividend (``mining.win_bets``'s rule).

The races are synthetic (``ensemble_gbm_support``); registries are temp files and the data
directory a temp directory.
"""

from __future__ import annotations  # noqa: I001 (the support modules sort as third-party)

import itertools
import json
import math
import re
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble._hist_gradient_boosting import gradient_boosting as hgb

import ensemble_gbm_support as E
from horsetrack.core import env, paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.registry import FamilyAlreadyFrozen, Registry
from horsetrack.core.eval.reports import LicensedOutputInRepo
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import ensemble_gbm as G
from horsetrack.countries.japan.research import leaderboard_backfill

RUNS = ("real", "placebo")
N_BOOT = 50


# --------------------------------------------------------------------------- shared runs


def _spec(**overrides) -> G.GbmSpec:
    fields = {"features": tuple(E.MAIN_EFFECTS), "seed": 813} | overrides
    return G.GbmSpec(**fields)


def member(variant, run: str, checkpoint: int) -> str:
    return f"gbm_{variant.name}_v1{'' if run == 'real' else '-placebo'}-t{int(checkpoint)}"


def expected_members(spec) -> set[str]:
    return {member(v, run, cp) for v in G.variants(spec) for run in RUNS for cp in spec.checkpoints}


def members_dir(data_dir: Path) -> Path:
    return data_dir / "features" / "japan" / "members"


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the GBM members never open it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


@dataclass(frozen=True)
class Run:
    result: object
    frame: pd.DataFrame
    spec: object
    registry: Registry
    data_dir: Path
    exports: dict  # member -> its parquet's rows


def _registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def run_gbm(frame: pd.DataFrame, spec, root: Path) -> Run:
    root.mkdir(parents=True, exist_ok=True)
    data_dir = root / "data"
    registry = _registry(root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        result = G.run(
            frame, spec, registry=registry, out_dir=data_dir / "reports" / "gbm", n_boot=N_BOOT
        )
    exports = {
        p.stem: pd.read_parquet(p).astype({"race_id": str, "horse_id": str})
        for p in sorted(members_dir(data_dir).glob("*.parquet"))
    }
    return Run(result, frame, spec, registry, data_dir, exports)


@pytest.fixture(scope="module")
def base(tmp_path_factory) -> Run:
    """The full 2 x 2 x 2 grid at T-11 and T-6 on small races (max_iter cut for speed)."""
    frame = E.make_frame(seed=813, effects=E.MAIN_EFFECTS, races_per_meeting=4)
    spec = _spec(max_iter=60)
    return run_gbm(frame, spec, tmp_path_factory.mktemp("t813-base"))


# --------------------------------------------------------------------------- DoD 1: a race model


def test_probabilities_sum_to_one_within_each_race(base):
    """Every member (each grid variant, real and placebo, at T-11 and T-6) predicts every scored
    row once: p in (0, 1], logp = ln p, p summing to 1 over each race, and the projected crowd's
    order kept (ln q is an input of both forms)."""
    names = expected_members(base.spec)
    assert len(names) == 8 * len(RUNS) * 2
    assert set(base.exports) == names, "one parquet per member, named for it"
    assert set(base.result.members) == names
    for name, preds in base.exports.items():
        cp = int(name.rsplit("-t", 1)[1])
        assert set(E.STACKING_COLUMNS) <= set(preds.columns), name
        assert sorted({str(m) for m in preds["member"]}) == [name]
        got = list(zip(preds["race_id"], preds["horse_id"], strict=True))
        assert len(got) == len(set(got)), f"{name}: a row predicted twice"
        assert set(got) == E.keys(E.scored_rows(base.frame, cp)), f"{name}: every scored row"
        p = preds["p"].to_numpy(dtype=float)
        assert np.all(np.isfinite(p) & (p > 0) & (p <= 1)), name
        assert np.allclose(preds["logp"].to_numpy(dtype=float), np.log(p), rtol=0, atol=1e-9)
        sums = preds.groupby("race_id")["p"].sum().to_numpy(dtype=float)
        assert np.allclose(sums, 1.0, rtol=0, atol=1e-9), f"{name}: p sums to 1 within race"
        rows = E.with_p(base.frame, cp, preds)
        rows = rows.assign(logp=np.log(rows["p"].to_numpy(dtype=float)))
        assert E.within_race_corr(rows, "logp", "ln_q_proj") > 0.3, (
            f"{name}: p does not follow the projected crowd within race"
        )


# --------------------------------------------------------------------------- DoD 2: no leakage


class FitSpy:
    """Every histogram gradient-boosting fit and prediction, by the race days of the rows it saw
    (read back from the `tag` feature, the race day's ordinal)."""

    def __init__(self, ordinals):
        self.ordinals = np.array(sorted(ordinals), dtype=float)
        self.keep: list = []  # every estimator fitted, kept alive so ids are not reused
        self.trained: dict[int, frozenset] = {}  # id -> days of its current fit (X and X_val)
        self.fit_x: dict[int, frozenset] = {}  # id -> days of its current fit's X
        self.fits: list[tuple[frozenset, frozenset]] = []  # (X days, X_val days)
        self.untagged_fits = 0
        self.predictions: list[tuple[frozenset, frozenset, frozenset]] = []  # (X, trained, pred)

    def days(self, X) -> frozenset | None:
        if X is None:
            return None
        try:
            a = np.asarray(X, dtype=float)
        except (TypeError, ValueError):
            return None
        if a.ndim != 2 or a.size == 0:
            return None
        for j in range(a.shape[1]):
            col = a[:, j][np.isfinite(a[:, j])]
            if col.size and np.isin(col, self.ordinals).all():
                return frozenset(int(v) for v in np.unique(col))
        return None

    def install(self, mp: pytest.MonkeyPatch) -> None:
        base = hgb.BaseHistGradientBoosting
        fit, raw, staged = base.fit, base._raw_predict, base._staged_raw_predict
        spy = self

        def spy_fit(est, X, y, sample_weight=None, **kwargs):
            x_days = spy.days(X)
            val = kwargs.get("X_val")
            val_days = spy.days(val) if val is not None else frozenset()
            if x_days is None or val_days is None:
                spy.untagged_fits += 1
            else:
                key = id(est)
                spy.keep.append(est)
                warm = bool(getattr(est, "warm_start", False)) and key in spy.trained
                before = spy.trained.get(key, frozenset()) if warm else frozenset()
                spy.trained[key] = before | x_days | val_days
                spy.fit_x[key] = (spy.fit_x.get(key, frozenset()) if warm else frozenset()) | x_days
                spy.fits.append((x_days, val_days))
            return fit(est, X, y, sample_weight, **kwargs)

        def record(est, X):
            days = spy.days(X)
            key = id(est)
            if days is not None and key in spy.trained:
                spy.predictions.append((spy.fit_x[key], spy.trained[key], days))

        def spy_raw(est, X, *args, **kwargs):
            record(est, X)
            return raw(est, X, *args, **kwargs)

        def spy_staged(est, X, *args, **kwargs):
            record(est, X)
            yield from staged(est, X, *args, **kwargs)

        mp.setattr(base, "fit", spy_fit)
        mp.setattr(base, "_raw_predict", spy_raw)
        mp.setattr(base, "_staged_raw_predict", spy_staged)


def _ordinal(day: date) -> int:
    return day.toordinal()


def test_each_fold_trains_only_on_its_training_rows_and_tunes_on_an_inner_split(tmp_path):
    """Spy on every gradient-boosting fit and prediction (by the race days of the rows each saw):

    - no model predicts a scored race day it was fitted or early-stopped on, nor one before the
      last day it trained on (every prediction of a scored day is out of sample and later);
    - every scored race day is predicted by a model whose every training and validation row lies
      on or before its fold's train_end (2019-12-29, 2020-03-29, 2020-06-28);
    - per fold, each (variant, run) tunes on an inner chronological split: a validation set (the
      X_val of an early-stopped fit, or rows a fitted model scores) inside the fold's training
      rows, ending on the fold's last training day, every row of it no earlier than the rows the
      model was fitted on."""
    tag = "race_day_tag"
    frame = E.make_frame(
        seed=8131, effects=E.MAIN_EFFECTS, checkpoints=(11,), races_per_meeting=3, tag=tag
    )
    spec = _spec(
        features=(*E.MAIN_EFFECTS, tag),
        checkpoints=(11,),
        max_depths=(3,),
        learning_rates=(0.1,),
        max_iter=40,
    )
    spy = FitSpy({_ordinal(d) for d in E.DAYS})
    with pytest.MonkeyPatch.context() as mp:
        spy.install(mp)
        run = run_gbm(frame, spec, tmp_path / "leak")
    assert set(run.exports) == expected_members(spec), "the run made its members"

    assert spy.fits, "no gradient-boosting fit was seen"
    assert spy.untagged_fits == 0, "a fit's X does not carry each feature's raw value as a column"
    train_end = {q: _ordinal(E.TRAIN_END[q]) for q in E.QUARTERS}
    last_train = {q: _ordinal(E.LAST_TRAIN_DAY[q]) for q in E.QUARTERS}
    fold_of = {_ordinal(d): E.quarter_start(d) for d in E.SCORED_DAYS}
    scored = set(fold_of)

    # every prediction of a scored day is out of sample and from a model trained before it
    for _, trained, predicted in spy.predictions:
        for d in predicted & scored:
            assert d not in trained, f"a model predicts {date.fromordinal(d)}, a day it saw"
            assert max(trained) < d, (
                f"a model trained to {date.fromordinal(max(trained))} predicts "
                f"{date.fromordinal(d)}"
            )

    # every scored day has a prediction from a model trained within its fold's window
    clean = set()
    for _, trained, predicted in spy.predictions:
        for d in predicted & scored:
            if max(trained) <= train_end[fold_of[d]]:
                clean.add(d)
    missing = sorted(date.fromordinal(d) for d in scored - clean)
    assert not missing, f"no prediction from a model inside its fold's training window: {missing}"

    # the inner chronological split, per fold: (fitted days, validation days) pairs
    pairs = [(x, v) for x, v in spy.fits if v]
    pairs += [(x, p - t) for x, t, p in spy.predictions if p - t]
    per_run = len(G.variants(spec)) * len(RUNS)
    for q in E.QUARTERS:
        tuned = [
            (x, v)
            for x, v in pairs
            if x and max(v) == last_train[q] and max(v) <= train_end[q] and min(v) >= max(x)
        ]
        assert len(tuned) >= per_run, (
            f"fold {q}: {len(tuned)} early-stopping validations on an inner chronological split "
            f"ending on its last training day {E.LAST_TRAIN_DAY[q]}, expected one per variant and "
            f"run ({per_run})"
        )
    # premise: the validations differ by fold (an expanding window, not one split reused)
    assert len({max(v) for _, v in pairs}) >= len(E.QUARTERS)


# --------------------------------------------------------------------------- DoD 3: variants


GRID_OVERRIDES = {
    "max_depths": {"max_depths": (3,)},
    "learning_rates": {"learning_rates": (0.1,)},
    "max_iter": {"max_iter": 100},
    "forms": {"forms": ("input",)},
    "features": {"features": ("feat_up", "feat_down")},
    "seed": {"seed": 814},
}


def test_every_grid_variant_is_a_registered_variant(base):
    """The frozen grid is 2 forms x max_depth {3, 6} x learning_rate {0.05, 0.1} at max_iter 300;
    the family is frozen with the spec first; each grid point at each checkpoint and k is one
    registry record for the real member and one for its placebo, and each record a leaderboard
    row whose return is the Win bets at p / q_proj >= k of that member's exported rows."""
    assert G.FAMILY == "japan-ensemble-gbm-v1"
    assert G.FORMS == ("input", "offset")
    default = G.GbmSpec(features=("x",))
    assert default.family_id == G.FAMILY and default.ticket == 813
    assert default.max_depths == (3, 6) and default.learning_rates == (0.05, 0.1)
    assert default.max_iter == 300 and default.checkpoints == (11, 6)
    grid = {(v.form, int(v.max_depth), float(v.learning_rate)) for v in G.variants(default)}
    assert grid == set(itertools.product(G.FORMS, (3, 6), (0.05, 0.1)))

    spec, registry = base.spec, base.registry
    variants = G.variants(spec)
    names = [v.name for v in variants]
    assert len(variants) == 8 and len(set(names)) == 8
    assert all(re.fullmatch(r"[A-Za-z0-9_.-]+", n) for n in names), names

    # frozen first, with exactly the spec; any change of the grid, features or seed is another spec
    body = json.loads(json.dumps(G.family_spec(spec)))
    assert registry.frozen_spec(spec.family_id) == body
    for label, change in GRID_OVERRIDES.items():
        other = json.loads(json.dumps(G.family_spec(_spec(**({"max_iter": 60} | change)))))
        assert other != body, f"family_spec ignores {label}"

    records = registry.records(spec.family_id)
    keyed = {}
    for r in records:
        p = r.params
        key = (
            str(p["form"]),
            int(p["max_depth"]),
            float(p["learning_rate"]),
            str(p["run"]),
            int(p["checkpoint"]),
            float(p["k"]),
        )
        assert key not in keyed, f"two records for {key}"
        keyed[key] = r
    by_grid = {(v.form, int(v.max_depth), float(v.learning_rate)): v for v in variants}
    expected = {
        (f, d, lr, run, cp, k)
        for (f, d, lr) in by_grid
        for run in RUNS
        for cp in spec.checkpoints
        for k in (float(k) for k in spec.k_grid)
    }
    assert set(keyed) == expected
    assert len({r.variant for r in records}) == len(records), "each record its own variant"
    assert len(base.result.table) == len(records)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(base.data_dir))
        rows = {
            r.option_id: r
            for r in leaderboard_backfill.legacy_rows(registry)
            if r.family_id == spec.family_id
        }
    measured = 0
    for (form, depth, lr, run, cp, k), record in keyed.items():
        assert record.status == "scored", (record.variant, record.notes)
        name = member(by_grid[(form, depth, lr)], run, cp)
        assert record.params["member"] == name
        row = rows.get(f"{spec.family_id}/{record.variant}")
        assert row is not None, f"no leaderboard row for {record.variant}"
        assert row.kind == ("member" if run == "real" else "comparator"), record.variant
        assert row.pool == "WIN" and row.selection == f"predicted_final@T-{cp}", record.variant
        assert row.withheld, "the frame is built on JRA-VAN boards: withheld (D21)"
        assert row.variants_searched >= len(variants)
        bets = E.with_p(base.frame, cp, base.exports[name])
        n, ret = E.settle(bets, k)
        if n == 0:
            assert not row.measured, f"{record.variant}: measured without a bet"
            continue
        assert row.measured, f"{record.variant}: {n} bets but an unmeasured row"
        if E.closest_ratio_gap(bets, k) > 1e-9:
            assert row.return_per_100 == pytest.approx(ret, rel=1e-9), record.variant
            assert row.n == n, record.variant
        measured += 1
    assert measured >= len(variants), "the rows are measured, not only listed"
    assert Path(base.result.report).is_file()


@pytest.mark.parametrize("case", ["frozen-with-another-spec", "out-dir-in-repo"])
def test_refusals_come_before_any_fit(tmp_path, monkeypatch, case):
    """The family is frozen first: another spec frozen on it refuses; a report directory inside
    the repository refuses (the inputs are licensed, D21). Neither fits, writes a member or
    appends a record."""
    frame = E.make_frame(seed=8132, effects=E.MAIN_EFFECTS, checkpoints=(11,), races_per_meeting=2)
    spec = _spec(checkpoints=(11,), max_iter=20)
    registry = _registry(tmp_path)
    data_dir = tmp_path / "data"
    out_dir = data_dir / "reports"
    if case == "frozen-with-another-spec":
        registry.freeze_family(spec.family_id, {"another": "spec"})
        error = FamilyAlreadyFrozen
    else:
        out_dir = env.repo_root() / ".t813-reports-must-not-exist"
        error = LicensedOutputInRepo

    def no_fit(*args, **kwargs):
        raise AssertionError("a model was fitted before the refusal")

    monkeypatch.setattr(hgb.BaseHistGradientBoosting, "fit", no_fit)
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    existed = out_dir.exists()
    try:
        with pytest.raises(error):
            G.run(frame, spec, registry=registry, out_dir=out_dir, n_boot=N_BOOT)
        assert out_dir.exists() == existed, "the refused run made its report directory"
    finally:
        if case == "out-dir-in-repo" and out_dir.exists() and not existed:
            shutil.rmtree(out_dir)
    assert not list(members_dir(data_dir).glob("*.parquet"))
    assert registry.records(spec.family_id) == []


# --------------------------------------------------------------------------- DoD 4: stacking


def test_the_export_joins_in_stacking(base):
    """Every member's export joins in `stacking.join_members` over the scored folds (2020-Q1 to Q3)
    with its provenance: member_fold names the row's fold and member_train_end is that fold's
    train_end, so `check_level2` accepts every row."""
    names = sorted(base.exports)
    assert set(names) == expected_members(base.spec)
    race_day = {
        str(r): d for r, d in zip(base.frame["race_id"], base.frame["race_date"], strict=True)
    }
    exports = []
    for name in names:
        preds = base.exports[name]
        quarters = preds["race_id"].map(race_day).map(E.quarter_start)
        trained = pd.to_datetime(preds["member_train_end"]).dt.date
        assert (trained == quarters.map(E.TRAIN_END)).all(), f"{name}: member_train_end"
        labels = preds.groupby(quarters)["member_fold"].nunique()
        assert (labels == 1).all() and preds["member_fold"].astype(str).str.strip().ne("").all()
        assert preds.groupby("member_fold")["race_id"].count().size == len(E.QUARTERS), name
        exports.append(preds[list(E.STACKING_COLUMNS)])
    predictions = pd.concat(exports, ignore_index=True)

    frame = base.frame
    level2_rows = frame[["race_id", "horse_id", "race_date"]].drop_duplicates(
        ["race_id", "horse_id"]
    )
    level2_rows = level2_rows.astype({"race_id": str, "horse_id": str}).reset_index(drop=True)
    folds = [
        f
        for f in walk_forward(level2_rows["race_date"], scheme=load_country_scheme("japan"))
        if f.test_start > E.SCORED_AFTER
    ]
    assert [f.test_start for f in folds] == list(E.QUARTERS)
    level2 = stacking.join_members(level2_rows, folds, predictions, members=names)
    scored = E.keys(E.scored_rows(frame, base.spec.checkpoints[0]))
    assert E.keys(level2.frame) == scored, "every scored row joins with every member"
    assert len(level2.provenance) == len(scored) * len(names)
    assert all(len(f.test_idx) for f in level2.folds)
    # D9's five seasons cannot hold on three synthetic quarters; the provenance is the check.
    windows = stacking.check_level2(level2, min_seasons=0)
    assert len(windows) == len(folds)


# --------------------------------------------------------------------------- the planted signal


def test_a_planted_interaction_is_learnt(tmp_path):
    """The winner depends on 1.5 x int_a x int_b beside ln q, an interaction the crowd's price
    misses and neither feature alone shows. Out of fold, each form's real member beats the final
    price on log loss by a wide margin; its placebo (the features shuffled within race) does
    not."""
    a, b, gamma = E.INTERACTION
    frame = E.make_frame(
        seed=8133,
        effects={"noise_a": 0.0},
        interaction=E.INTERACTION,
        checkpoints=(11,),
        races_per_meeting=8,
    )
    spec = _spec(
        features=E.INTERACTION_FEATURES, checkpoints=(11,), max_depths=(3,), learning_rates=(0.1,)
    )
    run = run_gbm(frame, spec, tmp_path / "planted")
    scored = E.scored_rows(frame, 11)
    market = E.mean_log_loss(
        scored["won"].to_numpy(), np.exp(scored["ln_q_final"].to_numpy()), scored["race_id"]
    )
    oracle = E.oracle_log_loss(scored, E.INTERACTION)
    assert market - oracle > 0.3, "premise: the planted interaction is there to learn"

    variants = G.variants(spec)
    assert {v.form for v in variants} == set(G.FORMS)
    for v in variants:
        losses = {}
        for run_name in RUNS:
            preds = run.exports[member(v, run_name, 11)]
            rows = E.with_p(frame, 11, preds)
            assert E.keys(rows) == E.keys(scored), f"{v.name} {run_name}: every scored row"
            losses[run_name] = E.mean_log_loss(
                rows["won"].to_numpy(), rows["p"].to_numpy(), rows["race_id"].to_numpy()
            )
        assert losses["real"] < market - 0.15, (
            f"{v.name}: out-of-fold log loss {losses['real']:.3f} against the market's "
            f"{market:.3f} (oracle {oracle:.3f})"
        )
        assert losses["placebo"] > market - 0.05, f"{v.name}: the placebo learns the interaction"
        assert losses["placebo"] > losses["real"] + 0.1, v.name
        assert math.isfinite(losses["real"])
