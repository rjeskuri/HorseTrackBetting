"""Ticket #808: the mining harness's confirmation stage, its member export and its bets.

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.mining`` beside #807's discovery half:

- ``confirmation_spec(spec, discovery) -> dict``: plain JSON (``Registry.freeze_family`` takes
  it), changed by the survivors (a sign, a survivor dropped), the k grid and the seed.
- The caller freezes it on ``<family_id>-confirmation`` (the discovery half's stage naming,
  ``<family_id>-discovery``). ``confirm(frame, spec, discovery, *, registry, out_dir,
  n_boot=1000) -> Confirmation`` never freezes: it raises ``FamilyNotFrozen`` unless that family
  is frozen with exactly ``confirmation_spec(spec, discovery)``, before any fit, record or file.
- The frame has the discovery frame's columns over every year (pre-reform, discovery, later).
  The scored folds are the ``core.eval.folds.walk_forward`` folds (config/folds.yaml) of its race
  days whose test window starts after ``spec.discovery_end`` (here 2020-Q1 to 2020-Q3). Each fits
  u = ln_q_final + beta . x on the survivors (with the era term) on its training rows only, every
  row on or before its train_end (pre-reform rows included), and predicts its test rows at the
  checkpoint with ln_q_proj in place of ln_q_final.
- One member per (run, checkpoint), run ``"real"`` (the survivors) or ``"placebo"`` (the same
  pipeline on the features shuffled within race), each written to
  ``$HORSETRACK_DATA_DIR/features/japan/members/<member>.parquet`` in
  ``models.stacking.join_members``'s long format: race_id, horse_id, member, logp, p,
  member_fold, member_train_end (p sums to 1 over a race, logp = ln p, member_fold names the
  fold, member_train_end is its train_end).
- ``Confirmation.table``: one row per (run, checkpoint, k of ``spec.k_grid``), columns run,
  checkpoint, k, member (the member scored), n_bets, return_per_100, ci_lo, ci_hi (NaN without a
  bet; the bounds from the D7 meeting bootstrap) and log_loss_gain (the member's mean per-race
  ``core.eval.scoring.gain`` over the final price at that checkpoint, nats).
- ``win_bets(rows, *, k) -> DataFrame``: one row per horse with p / exp(ln_q_proj) >= k
  (race_id and horse_id kept), with ``stake`` 100 and ``payout`` its win_dividend when it won,
  else 0.

The races are synthetic (``mining_confirm_support``); discovery keeps the two planted features
at both checkpoints, checked as each test's premise. Registries are temp files; the data
directory is a temp directory.
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mining_confirm_support as C
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.models import condlogit, stacking
from horsetrack.countries.japan.research import mining
from horsetrack.countries.japan.research.mining import Survivor, discover

FAMILY = "japan-mining-808-confirm"
CONFIRMATION = f"{FAMILY}-confirmation"
RUNS = ("real", "placebo")


# --------------------------------------------------------------------------- shared runs


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: confirmation never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


@dataclass(frozen=True)
class Prepared:
    frame: pd.DataFrame
    spec: mining.MiningSpec
    discovery: mining.Discovery
    registry_bytes: bytes  # the registry after discovery, before any confirmation freeze


@dataclass(frozen=True)
class Run:
    confirmation: object
    data_dir: Path
    registry: Registry
    predictions: dict  # (run, checkpoint) -> the member's export with race_date


@pytest.fixture(scope="module")
def prepared(tmp_path_factory) -> Prepared:
    root = tmp_path_factory.mktemp("t808-discovery")
    frame = C.make_frame()
    spec = C.spec(FAMILY)
    registry = Registry(root / "registry.jsonl", holdout_log=root / "holdout.jsonl")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root / "data"))
        _forbid_holdout(mp)
        discovery = discover(
            C.early(frame), spec, registry=registry, out_dir=root / "data" / "reports"
        )
    assert C.survivor_set(discovery) == C.SURVIVORS  # the premise of every test here
    return Prepared(frame, spec, discovery, registry.path.read_bytes())


def _registry(prepared: Prepared, root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(prepared.registry_bytes)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def members_dir(data_dir: Path) -> Path:
    return data_dir / "features" / "japan" / "members"


def _predictions(table: pd.DataFrame, data_dir: Path, frame: pd.DataFrame) -> dict:
    days = C.race_dates(frame)
    days.index = days.index.astype(str)
    out = {}
    for (run, cp), names in table.groupby(["run", "checkpoint"])["member"]:
        assert names.nunique() == 1, f"{run} at T-{cp} names several members"
        preds = pd.read_parquet(members_dir(data_dir) / f"{names.iloc[0]}.parquet")
        preds = preds.astype({"race_id": str, "horse_id": str})
        preds["race_date"] = preds["race_id"].map(days)
        out[(str(run), int(cp))] = preds
    return out


def run_confirm(prepared: Prepared, root: Path, frame: pd.DataFrame) -> Run:
    """`confirm` on `frame` into a fresh copy of the discovery registry, the confirmation spec
    frozen as the caller freezes it, a data directory of its own."""
    root.mkdir(parents=True, exist_ok=True)
    data_dir = root / "data"
    registry = _registry(prepared, root)
    spec, discovery = prepared.spec, prepared.discovery
    registry.freeze_family(CONFIRMATION, mining.confirmation_spec(spec, discovery))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        result = mining.confirm(
            frame, spec, discovery, registry=registry, out_dir=data_dir / "reports" / "mining"
        )
    assert isinstance(result, mining.Confirmation)
    assert isinstance(result.table, pd.DataFrame)
    return Run(result, data_dir, registry, _predictions(result.table, data_dir, frame))


@pytest.fixture(scope="module")
def base_run(prepared, tmp_path_factory) -> Run:
    return run_confirm(prepared, tmp_path_factory.mktemp("t808-base"), prepared.frame.copy())


@pytest.fixture
def fit_calls(monkeypatch) -> list:
    """Every call to the conditional-logit fit, wherever mining reaches it from."""
    calls: list = []
    original = condlogit.fit_conditional_logit

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    for module in (condlogit, mining):
        if hasattr(module, "fit_conditional_logit"):
            monkeypatch.setattr(module, "fit_conditional_logit", spy)
    return calls


def files_under(path: Path) -> list[Path]:
    return [p for p in path.rglob("*") if p.is_file()] if path.exists() else []


def scored_keys(frame: pd.DataFrame) -> set[tuple[str, str]]:
    late = np.array([d > C.DISCOVERY_END for d in frame["race_date"]])
    rows = frame.loc[late]
    return set(zip(rows["race_id"].astype(str), rows["horse_id"].astype(str), strict=True))


# --------------------------------------------------------------------------- DoD 1: frozen spec


def _flip_first(discovery):
    s = discovery.survivors[0]
    return replace(
        discovery, survivors=[Survivor(s.feature, s.checkpoint, -s.sign), *discovery.survivors[1:]]
    )


def _drop_last(discovery):
    return replace(discovery, survivors=list(discovery.survivors[:-1]))


FROZEN = {
    "nothing": None,
    "another-k-grid": lambda s, d: mining.confirmation_spec(replace(s, k_grid=(1.1, 1.5)), d),
    "another-seed": lambda s, d: mining.confirmation_spec(replace(s, seed=s.seed + 1), d),
    "a-flipped-sign": lambda s, d: mining.confirmation_spec(s, _flip_first(d)),
    "a-dropped-survivor": lambda s, d: mining.confirmation_spec(s, _drop_last(d)),
    "a-key-added": lambda s, d: {**mining.confirmation_spec(s, d), "edited": "after the freeze"},
    "exact": lambda s, d: mining.confirmation_spec(s, d),
}


@pytest.mark.parametrize(
    ("frozen", "called", "refused"),
    [
        ("nothing", "same", True),
        ("another-k-grid", "same", True),
        ("another-seed", "same", True),
        ("a-flipped-sign", "same", True),
        ("a-dropped-survivor", "same", True),
        ("a-key-added", "same", True),
        ("exact", "a-dropped-survivor", True),  # the call's discovery is not the frozen one
        ("exact", "same", False),
    ],
)
def test_confirm_refuses_an_unfrozen_or_changed_spec(
    frozen, called, refused, prepared, tmp_path, monkeypatch, fit_calls
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    out_dir = data_dir / "reports" / "mining"
    registry = _registry(prepared, tmp_path)
    spec, discovery = prepared.spec, prepared.discovery
    if FROZEN[frozen] is not None:
        registry.freeze_family(CONFIRMATION, FROZEN[frozen](spec, discovery))
    before = registry.records()
    before_spec = registry.frozen_spec(CONFIRMATION)
    used = discovery if called == "same" else _drop_last(discovery)

    if refused:
        with pytest.raises(mining.FamilyNotFrozen):
            mining.confirm(prepared.frame.copy(), spec, used, registry=registry, out_dir=out_dir)
        assert fit_calls == []
        assert registry.records() == before
        assert registry.frozen_spec(CONFIRMATION) == before_spec, "confirm froze a spec itself"
        assert files_under(data_dir) == []
    else:
        result = mining.confirm(
            prepared.frame.copy(), spec, used, registry=registry, out_dir=out_dir
        )
        assert isinstance(result, mining.Confirmation)
        assert len(registry.records()) > len(before)
        assert files_under(members_dir(data_dir))


# --------------------------------------------------------------------------- DoD 2: walk-forward

PERTURBATIONS = {
    # (rows whose race gets another winner, features changed after, untouched, changed quarters)
    "wins-moved-after-the-q2-cut": (
        lambda days: days > C.TRAIN_END[C.Q2],
        None,
        (C.Q1, C.Q2),
        (C.Q3,),
    ),
    "wins-moved-after-the-q1-cut-and-later-features": (
        lambda days: days > C.TRAIN_END[C.Q1],
        C.TEST_END[C.Q1],
        (C.Q1,),
        (C.Q2, C.Q3),
    ),
    "wins-moved-before-the-reform": (
        lambda days: days < C.REFORM_DAY,
        None,
        (),
        (C.Q1, C.Q2, C.Q3),
    ),
}


@pytest.mark.parametrize("case", list(PERTURBATIONS))
def test_each_fold_fits_only_on_its_training_rows(case, prepared, base_run, tmp_path):
    frame = prepared.frame
    assert set(base_run.predictions) == {(r, cp) for r in RUNS for cp in C.CHECKPOINTS}

    # Provenance: each exported row names its fold and that fold's train_end, before its race.
    for (run, cp), preds in base_run.predictions.items():
        quarter = preds["race_date"].map(C.quarter_start)
        assert set(quarter) == set(C.QUARTERS), (run, cp, sorted(set(quarter)))
        trained_to = pd.to_datetime(preds["member_train_end"]).dt.date
        assert (trained_to == quarter.map(C.TRAIN_END)).all(), (run, cp)
        assert (
            pd.to_datetime(preds["member_train_end"]) < pd.to_datetime(preds["race_date"])
        ).all()
        labels = preds.groupby(quarter)["member_fold"].unique()
        assert all(len(v) == 1 and str(v[0]).strip() for v in labels), (run, cp, labels)
        assert len({str(v[0]) for v in labels}) == len(C.QUARTERS), (run, cp)

    # Each fold's own fit, applied with ln_q_proj: within a quarter the real member's
    # ln p - ln_q_proj is, race by race, one linear function of the survivors' features.
    for cp in C.CHECKPOINTS:
        rows = C.at_checkpoint(frame, cp, base_run.predictions[("real", cp)])
        quarter = rows["race_date"].map(C.quarter_start)
        for q in C.QUARTERS:
            sub = rows.loc[(quarter == q).to_numpy()]
            target, design = C.tilt(sub), C.demeaned(sub, C.SURVIVING)
            coef, *_ = np.linalg.lstsq(design, target, rcond=None)
            assert np.max(np.abs(design @ coef - target)) < 1e-5, (cp, q)
            assert np.std(target) > 0.1, (cp, q)  # the member departs from the crowd

    # Change rows after a fold's train_end: its predictions stay; a fold that trains on them moves.
    pick, features_after, untouched, changed = PERTURBATIONS[case]
    days = np.array(list(frame["race_date"]), dtype=object)
    perturbed = C.move_wins(frame, pick(days))
    if features_after is not None:
        perturbed = C.shift_features(perturbed, after=features_after)
    moved = perturbed["won"].to_numpy() != frame["won"].to_numpy()
    assert moved.sum() > 100, "the perturbation moves the wins of many races"
    other = run_confirm(prepared, tmp_path / "perturbed", perturbed)

    for key, before in base_run.predictions.items():
        after = other.predictions[key]
        both = before.merge(
            after[["race_id", "horse_id", "p"]],
            on=["race_id", "horse_id"],
            suffixes=("", "_after"),
            validate="one_to_one",
        )
        assert len(both) == len(before) == len(after), key
        quarter = both["race_date"].map(C.quarter_start)
        diff = np.abs(both["p"].to_numpy(dtype=float) - both["p_after"].to_numpy(dtype=float))
        for q in untouched:
            at = (quarter == q).to_numpy()
            assert diff[at].max() < 1e-9, f"{key} {q}: a row after train_end moved the fit"
        if key[0] == "real":
            for q in changed:
                at = (quarter == q).to_numpy()
                assert diff[at].max() > 1e-4, f"{key} {q}: its training rows changed, p did not"


# --------------------------------------------------------------------------- DoD 3: the export


def test_oof_export_has_stackings_columns_and_provenance(prepared, base_run):
    frame, table = prepared.frame, base_run.confirmation.table
    names = sorted({str(m) for m in table["member"]})
    pairs = {(str(r), int(cp)) for r, cp in zip(table["run"], table["checkpoint"], strict=True)}
    assert pairs == {(r, cp) for r in RUNS for cp in C.CHECKPOINTS}
    assert len(names) == len(pairs), "one member per (run, checkpoint)"
    files = sorted(members_dir(base_run.data_dir).glob("*.parquet"))
    assert sorted(p.stem for p in files) == names

    keys = scored_keys(frame)
    exports = []
    for path in files:
        preds = pd.read_parquet(path)
        assert set(C.STACKING_COLUMNS) <= set(preds.columns), path.name
        assert sorted({str(m) for m in preds["member"]}) == [path.stem]
        got = list(zip(preds["race_id"].astype(str), preds["horse_id"].astype(str), strict=True))
        assert len(got) == len(set(got)) and set(got) == keys, "every scored row, once"
        p = preds["p"].to_numpy(dtype=float)
        assert np.all((p > 0) & (p <= 1)), path.name
        assert np.allclose(preds["logp"].to_numpy(dtype=float), np.log(p), rtol=0, atol=1e-9)
        sums = preds.groupby(preds["race_id"].astype(str))["p"].sum()
        assert np.allclose(sums.to_numpy(dtype=float), 1.0, rtol=0, atol=1e-9), path.name
        exports.append(preds[list(C.STACKING_COLUMNS)].astype({"race_id": str, "horse_id": str}))
    predictions = pd.concat(exports, ignore_index=True)

    level2_rows = frame[["race_id", "horse_id", "race_date"]].drop_duplicates(
        ["race_id", "horse_id"]
    )
    level2_rows = level2_rows.astype({"race_id": str, "horse_id": str}).reset_index(drop=True)
    folds = [
        f
        for f in walk_forward(level2_rows["race_date"], scheme=load_country_scheme("japan"))
        if f.test_start > C.DISCOVERY_END
    ]
    assert [f.test_start for f in folds] == list(C.QUARTERS)
    level2 = stacking.join_members(level2_rows, folds, predictions, members=names)
    assert len(level2.frame) == len(keys), "every scored row joins with every member"
    assert len(level2.provenance) == len(keys) * len(names)
    assert all(len(f.test_idx) for f in level2.folds)
    # D9's five seasons cannot hold on three synthetic quarters; the provenance is the check.
    windows = stacking.check_level2(level2, min_seasons=0)
    assert len(windows) == len(folds)


# --------------------------------------------------------------------------- the bets

R = math.nan
BET_ROWS = pd.DataFrame(
    [
        # race, horse, meeting, p, q at ln_q_proj, won, win_dividend
        ("R1", "R1-H1", "M1", 0.30, 0.20, True, 520.0),  # p / q 1.5
        ("R1", "R1-H2", "M1", 0.10, 0.30, False, R),  # 0.33
        ("R1", "R1-H3", "M1", 0.60, 0.50, False, R),  # 1.2
        ("R2", "R2-H1", "M1", 0.55, 0.25, False, R),  # 2.2
        ("R2", "R2-H2", "M1", 0.20, 0.15, True, 1230.0),  # 1.33
        ("R2", "R2-H3", "M1", 0.25, 0.60, False, R),  # 0.42
        ("R3", "R3-H1", "M2", 0.40, 0.35, True, 280.0),  # 1.14
        ("R3", "R3-H2", "M2", 0.35, 0.30, False, R),  # 1.17
        ("R3", "R3-H3", "M2", 0.25, 0.35, False, R),  # 0.71
    ],
    columns=["race_id", "horse_id", "meeting_id", "p", "q", "won", "win_dividend"],
)
BET_ROWS["ln_q_proj"] = np.log(BET_ROWS["q"])
BET_CASES = [
    # (races, k, the horses bet, return per 100 yen); derived by hand from BET_ROWS
    (("R1",), 1.25, {"R1-H1"}, 520.0),  # the ticket's bet: p 0.30, q 0.20, a 520 dividend
    (("R1", "R2", "R3"), 1.1, {"R1-H1", "R1-H3", "R2-H1", "R2-H2", "R3-H1", "R3-H2"}, 2030 / 6),
    (("R1", "R2", "R3"), 1.25, {"R1-H1", "R2-H1", "R2-H2"}, 1750 / 3),
    (("R1", "R2", "R3"), 1.4, {"R1-H1", "R2-H1"}, 520 / 2),
    (("R1", "R2", "R3"), 2.0, {"R2-H1"}, 0.0),
    (("R1", "R2", "R3"), 3.0, set(), None),
    (("R3",), 1.1, {"R3-H1", "R3-H2"}, 280 / 2),
]


def test_win_bets_at_k_settle_at_the_final_dividend(prepared, base_run):
    for races, k, horses, per_100 in BET_CASES:
        rows = BET_ROWS.loc[BET_ROWS["race_id"].isin(races)].drop(columns="q")
        bets = mining.win_bets(rows.reset_index(drop=True), k=k)
        assert set(bets["horse_id"]) == horses and len(bets) == len(horses), (races, k)
        if not horses:
            continue
        assert np.allclose(bets["stake"].to_numpy(dtype=float), 100.0), (races, k)
        paid = BET_ROWS.set_index("horse_id")["win_dividend"].fillna(0.0)
        expected = paid.loc[list(bets["horse_id"])].to_numpy(dtype=float)
        assert np.allclose(bets["payout"].to_numpy(dtype=float), expected), (races, k)
        got = 100.0 * float(bets["payout"].sum()) / float(bets["stake"].sum())
        assert got == pytest.approx(per_100, rel=1e-12), (races, k)

    # In the run, every (run, checkpoint, k) is the same rule on that member's exported p.
    table = base_run.confirmation.table
    keys = Counter(
        (str(r), int(cp), float(k))
        for r, cp, k in table[["run", "checkpoint", "k"]].itertuples(index=False)
    )
    grid = {(r, cp, float(k)) for r in RUNS for cp in C.CHECKPOINTS for k in prepared.spec.k_grid}
    assert set(keys) == grid and set(keys.values()) == {1}
    bounded = 0
    for row in table.itertuples(index=False):
        rows = C.at_checkpoint(
            prepared.frame,
            int(row.checkpoint),
            base_run.predictions[(str(row.run), int(row.checkpoint))],
        )
        assert C.closest_ratio_gap(rows, float(row.k)) > 1e-7, "no horse sits on the threshold"
        n, per_100 = C.settle(rows, float(row.k))
        assert int(row.n_bets) == n, (row.run, row.checkpoint, row.k)
        if n == 0:
            assert math.isnan(float(row.return_per_100)), (row.run, row.checkpoint, row.k)
            continue
        ret, lo, hi = float(row.return_per_100), float(row.ci_lo), float(row.ci_hi)
        assert ret == pytest.approx(per_100, rel=1e-9), (row.run, row.checkpoint, row.k)
        assert math.isfinite(lo) and math.isfinite(hi) and lo <= ret <= hi, (row.run, row.k)
        bounded += lo < ret < hi
    assert bounded >= 4, "the meeting bootstrap gives the measured returns real bounds"
    assert (table["n_bets"] > 0).sum() >= 8 and (table["n_bets"] == 0).any()


# --------------------------------------------------------------------------- the comparator


def test_the_placebo_member_is_scored_beside_the_real_one(prepared, base_run):
    table = base_run.confirmation.table
    for run in RUNS:
        got = table.loc[table["run"] == run]
        assert len(got) == len(C.CHECKPOINTS) * len(prepared.spec.k_grid), run

    for cp in C.CHECKPOINTS:
        real = C.at_checkpoint(prepared.frame, cp, base_run.predictions[("real", cp)])
        placebo = C.at_checkpoint(prepared.frame, cp, base_run.predictions[("placebo", cp)])
        assert len(real) == len(placebo) == len(scored_keys(prepared.frame))
        both = real.merge(placebo[["race_id", "horse_id", "p"]], on=["race_id", "horse_id"])
        assert np.mean(np.abs(both["p_x"] - both["p_y"])) > 0.01, "the placebo is another member"

        # The placebo departs from the crowd on shuffled features, not on the real ones.
        signal = C.demeaned(real, ["feat_up"]) - C.demeaned(real, ["feat_down"])
        signal = signal.ravel()
        assert np.corrcoef(C.tilt(real), signal)[0, 1] > 0.8, cp
        shuffled = C.tilt(placebo)
        assert np.std(shuffled) < 1e-9 or abs(np.corrcoef(shuffled, signal)[0, 1]) < 0.3, cp

        # Both carry the log-loss gain over the final price, as the tests compute it.
        gains = {}
        for run, rows in (("real", real), ("placebo", placebo)):
            gains[run] = C.mean_gain(rows)
            at = table.loc[(table["run"] == run) & (table["checkpoint"] == cp), "log_loss_gain"]
            assert np.allclose(at.to_numpy(dtype=float), gains[run], rtol=1e-9, atol=1e-12), (
                run,
                cp,
            )
        assert gains["real"] > 0.1, gains  # the planted effects are worth much more than that
        assert abs(gains["placebo"]) < 0.05, gains
        assert gains["real"] - gains["placebo"] > 0.1, gains

    # The real member bets where the shuffled one has nothing to bet on.
    for k in prepared.spec.k_grid:
        n = {
            run: int(
                table.loc[
                    (table["run"] == run) & (table["k"] == k) & (table["checkpoint"] == 11),
                    "n_bets",
                ].iloc[0]
            )
            for run in RUNS
        }
        assert n["real"] > n["placebo"], (k, n)
