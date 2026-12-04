"""Ticket #1025: gradient boosting v2, the rule findings and the late path as inputs (epic #1022).

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.ensemble_gbm`` beside v1 (#813), which does not change:
``FAMILY``, ``GbmSpec``, ``feature_union``, ``variants`` and ``member_name`` of a v1 spec, and
``family_spec(GbmSpec(features=feature_union()))`` (its spec hash is pinned below), its members and
its records.

- ``FAMILY_V2 == "japan-ensemble-gbm-v2"``.
- ``v2_spec(*, base=None, packs=None, **overrides)``: the v2 spec passed to ``run`` and
  ``family_spec``. ``base`` is v1's inputs (default ``feature_union()``), ``packs`` the owner's
  packs to include (default every one of ``PACKS`` below; ``()`` none), ``overrides`` replace the
  grid fields v1's ``GbmSpec`` has (checkpoints, max_depths, learning_rates, max_iter, k_grid,
  seed). The spec has ``family_id == FAMILY_V2``, ``ticket == 1025``, v1's default grid
  (``FORMS`` x (3, 6) x (0.05, 0.1), max_iter 300) and ``features``: every feature column any of
  its variants reads, each once, ``base`` first, then the rule and late-path columns
  (``RULE_COLUMNS``, ``rule_features.rule_indicators``' columns), then the packs' columns. ``run``
  needs each in the frame (numeric, NaN allowed); a term a variant derives (year, an interaction,
  a training weight) comes from the frame's run columns and those features.
- ``variants(v2 spec)``: each variant has a distinct, file-safe ``name``, ``form``,
  ``max_depth``, ``learning_rate`` and ``features`` (the feature columns it reads beside ln q and
  era_pre_reform):
  - v1's grid, form x max_depth x learning_rate, on ``base`` plus ``RULE_COLUMNS``;
  - the rules-only input (ln q, era and ``RULE_COLUMNS`` alone), one grid point per form;
  - with no packs, nothing else.
- ``family_spec(v2 spec)``: plain JSON, frozen on FAMILY_V2 before any fit, with ``features``
  (the spec's), ``variants`` (every variant's name, in ``variants`` order) and ``packs``: for each
  owner pack, ``{"pairs": [[with, without], ...]}``, each a counted variant with the pack and the
  same design (form, max_depth, learning_rate) without it, both named in ``variants``.
- ``run(frame, v2 spec, *, registry, out_dir, n_boot)``: as v1 (``mining.confirm``'s frame), each
  variant's members ``gbm_<name>_v2-t<k>`` and ``gbm_<name>_v2-placebo-t<k>`` written to
  ``features/japan/members/`` in ``stacking.join_members``' format; one record per (variant, run,
  checkpoint, k) on FAMILY_V2 whose params hold ``member``, ``run``, ``checkpoint`` and ``k``,
  each a leaderboard row (``leaderboard_backfill.legacy_rows``) as v1's are.
- ``horsetrack japan ensemble-gbm freeze --v2`` freezes ``family_spec(v2_spec())`` on FAMILY_V2,
  fitting and reading nothing; ``run --v2`` exists.

The races are synthetic (``ensemble_gbm_support``'s days and folds); the rule columns are drawn
here, not computed from boards. Registries are temp files and the data directory a temp directory.
"""

from __future__ import annotations  # noqa: I001 (the support modules sort as third-party)

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble._hist_gradient_boosting import gradient_boosting as hgb

import ensemble_gbm_support as E
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.registry import Registry, _spec_hash, default_registry
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import ensemble_gbm as G
from horsetrack.countries.japan.research import leaderboard_backfill, market_form, money_flow

RUNS = ("real", "placebo")
N_BOOT = 50
RULE_COLUMNS = (
    "win_rank",
    "fav_odds",
    "fav_q",
    "e15_coplacer",
    "flat_quintile",
    "flattest",
    "tail_51",
    "tail_101",
    "late_change_5",
    "c1_drift",
)
# The owner's packs on #1025 (2026-12-01), each a counted variant against the same design without it
PACKS = (
    "price_ratio",
    "move",
    "timing",
    "d_hat",
    "race_type",
    "era_term",
    "recency",
    "effect_x_year",
    "sales",
    "trajectory",
)
COLUMN_PACKS = ("price_ratio", "move", "timing", "d_hat", "race_type", "sales", "trajectory")
BASE = ("feat_up", "feat_down", "noise_a")  # the synthetic stand-in for v1's inputs
SMALL = {"checkpoints": (11,), "max_depths": (3,), "learning_rates": (0.1,)}

# v1 as frozen on main before #1025 (the registry's own spec hash, `_spec_hash`, of
# family_spec(GbmSpec(features=feature_union()))), its grid names and its member names
V1_SPEC_HASH = "0e05387760b86cc9a3db9f7a51dc9754cb75d279e338d18dd901101a17ce7690"
V1_VARIANTS = [
    "input_d3_lr0p05",
    "input_d3_lr0p1",
    "input_d6_lr0p05",
    "input_d6_lr0p1",
    "offset_d3_lr0p05",
    "offset_d3_lr0p1",
    "offset_d6_lr0p05",
    "offset_d6_lr0p1",
]


# --------------------------------------------------------------------------- the races


def make_frame(
    *,
    seed: int,
    columns,
    gamma: float = 0.0,
    checkpoints=(11,),
    races_per_meeting: int = 4,
    short_share: float = 0.8,
    flat_share: float = 0.5,
) -> pd.DataFrame:
    """One row per race x horse x checkpoint in `mining.confirm`'s columns and every name in
    `columns` (float32). The rule columns follow a drawn board: odds 0.8 / q, win_rank by odds,
    e15_coplacer on ranks 2 and 3 behind a favourite at or under 1.5, flattest a race-level coin
    (flat_quintile 5 then, else 1 to 4), the tails above 51 and 101, late_change_5 and c1_drift
    noise. Every other column is N(0, 1) noise. The winner is drawn from
    softmax(ln q + gamma x e15_coplacer x flattest): the planted rule interaction."""
    rng = np.random.default_rng(seed)
    columns = list(dict.fromkeys(columns))
    parts = []
    for m, day in enumerate(E.DAYS):
        meeting = f"M{m:03d}-{day.isoformat()}"
        for r in range(races_per_meeting):
            race = f"{meeting}-R{r:02d}"
            n = int(rng.integers(8, 13))
            logits = rng.normal(0.0, 1.0, n)
            if rng.random() < short_share:  # a short favourite
                logits[int(rng.integers(n))] += float(rng.uniform(3.2, 4.5))
            ln_q = logits - np.log(np.exp(logits).sum())
            q = np.exp(ln_q)
            odds = np.maximum(1.1, 0.8 / q)
            order = np.lexsort((np.arange(n), odds))
            rank = np.empty(n)
            rank[order] = np.arange(1, n + 1)
            fav = float(odds[order[0]])
            e15 = ((rank == 2) | (rank == 3)) & (fav <= 1.5)
            flat = bool(rng.random() < flat_share)
            u = ln_q + gamma * (e15 & flat)
            p = np.exp(u - u.max())
            winner = int(rng.choice(n, p=p / p.sum()))
            won = np.arange(n) == winner
            dividend = np.where(won, np.floor(80.0 / q / 10.0) * 10.0, np.nan)
            for cp in checkpoints:
                proj = ln_q + rng.normal(0.0, 0.1, n)
                proj = proj - np.log(np.exp(proj).sum())
                rules = {
                    "win_rank": rank,
                    "fav_odds": np.full(n, fav),
                    "fav_q": np.full(n, float(q.max())),
                    "e15_coplacer": e15.astype(float),
                    "flat_quintile": np.full(n, 5.0 if flat else float(rng.integers(1, 5))),
                    "flattest": np.full(n, float(flat)),
                    "tail_51": (odds > 51.0).astype(float),
                    "tail_101": (odds > 101.0).astype(float),
                    "late_change_5": rng.normal(0.0, 0.1, n),
                    "c1_drift": proj - ln_q,
                }
                part = {
                    "race_id": [race] * n,
                    "horse_id": [f"{race}-H{i:02d}" for i in range(n)],
                    "race_date": [day] * n,
                    "meeting_id": [meeting] * n,
                    "checkpoint": np.full(n, cp, dtype=np.int64),
                    "won": won,
                    "ln_q_final": ln_q,
                    "ln_q_proj": proj,
                    "win_dividend": dividend,
                    "era_pre_reform": np.full(n, day < E.C.REFORM_DAY, dtype=bool),
                    "starter": np.ones(n, dtype=bool),
                }
                for name in columns:
                    value = rules[name] if name in rules else rng.normal(0.0, 1.0, n)
                    part[name] = np.asarray(value, dtype=np.float32)
                parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- shared runs


def v2_member(variant, run: str, checkpoint: int) -> str:
    return f"gbm_{variant.name}_v2{'' if run == 'real' else '-placebo'}-t{int(checkpoint)}"


def v1_member(variant, run: str, checkpoint: int) -> str:
    return f"gbm_{variant.name}_v1{'' if run == 'real' else '-placebo'}-t{int(checkpoint)}"


def members_dir(data_dir: Path) -> Path:
    return data_dir / "features" / "japan" / "members"


def _registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the GBM members never open it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def _run(frame, spec, registry: Registry, data_dir: Path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        return G.run(
            frame, spec, registry=registry, out_dir=data_dir / "reports" / "gbm", n_boot=N_BOOT
        )


def _exports(data_dir: Path, pattern: str) -> dict[str, pd.DataFrame]:
    return {
        p.stem: pd.read_parquet(p).astype({"race_id": str, "horse_id": str})
        for p in sorted(members_dir(data_dir).glob(pattern))
    }


def _file_hashes(data_dir: Path, pattern: str) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(members_dir(data_dir).glob(pattern))
    }


@dataclass(frozen=True)
class Pair:
    frame: pd.DataFrame
    v1_spec: object
    v2_spec: object
    registry: Registry
    data_dir: Path
    v1_records: list
    v1_frozen: str
    v1_files: dict
    v2_result: object
    exports: dict  # v2 member -> its rows


@pytest.fixture(scope="module")
def pair(tmp_path_factory) -> Pair:
    """v1 then v2 (every owner pack, one grid point, T-11) in one registry and data directory."""
    root = tmp_path_factory.mktemp("t1025-pair")
    data_dir = root / "data"
    registry = _registry(root)
    v2_spec = G.v2_spec(base=BASE, max_iter=30, **SMALL)
    frame = make_frame(seed=1025, columns=v2_spec.features, gamma=1.0, races_per_meeting=3)
    v1_spec = G.GbmSpec(features=BASE, max_iter=30, **SMALL)
    _run(frame, v1_spec, registry, data_dir)
    v1_records = registry.records(G.FAMILY)
    v1_frozen = registry.frozen_spec_hash(G.FAMILY)
    v1_files = _file_hashes(data_dir, "*_v1*.parquet")
    result = _run(frame, v2_spec, registry, data_dir)
    exports = _exports(data_dir, "*_v2*.parquet")
    return Pair(
        frame,
        v1_spec,
        v2_spec,
        registry,
        data_dir,
        v1_records,
        v1_frozen,
        v1_files,
        result,
        exports,
    )


def expected_v2_members(spec) -> set[str]:
    return {
        v2_member(v, run, cp) for v in G.variants(spec) for run in RUNS for cp in spec.checkpoints
    }


# --------------------------------------------------------------------------- DoD 2: v1 unchanged


def test_v1s_family_spec_is_unchanged(pair):
    """v1's frozen spec still hashes as it did on main, its grid and member names are v1's, and a
    v2 run beside it changes none of v1's frozen spec, records or member files and writes nothing
    on v1's family."""
    assert G.FAMILY == "japan-ensemble-gbm-v1"
    assert G.feature_union() == tuple(
        dict.fromkeys((*money_flow.FEATURE_COLUMNS, *market_form.FEATURES))
    )
    body = G.family_spec(G.GbmSpec(features=G.feature_union()))
    assert _spec_hash(json.loads(json.dumps(body))) == V1_SPEC_HASH, "v1's frozen spec moved"
    v1 = G.variants(G.GbmSpec(features=G.feature_union()))
    assert [v.name for v in v1] == V1_VARIANTS
    assert [G.member_name(v, run, 11) for v in v1 for run in RUNS] == [
        v1_member(v, run, 11) for v in v1 for run in RUNS
    ]

    registry = pair.registry
    assert registry.frozen_spec_hash(G.FAMILY) == pair.v1_frozen
    assert registry.frozen_spec(G.FAMILY) == json.loads(json.dumps(G.family_spec(pair.v1_spec)))
    assert registry.records(G.FAMILY) == pair.v1_records, "a v1 record changed after the v2 run"
    assert len(pair.v1_records) == 2 * len(RUNS) * len(pair.v1_spec.k_grid)
    assert _file_hashes(pair.data_dir, "*_v1*.parquet") == pair.v1_files, "a v1 member changed"
    assert G.FAMILY_V2 != G.FAMILY
    v2_records = registry.records(G.FAMILY_V2)
    assert v2_records and all(r.family_id == G.FAMILY_V2 for r in v2_records)
    assert not any("_v1" in str(r.params.get("member", "")) for r in v2_records)
    assert set(pair.v2_result.members) == expected_v2_members(pair.v2_spec)


# --------------------------------------------------------------------------- the wiring


def _grid(spec) -> set[tuple[str, int, float]]:
    return {
        (str(f), int(d), float(r))
        for f in spec.forms
        for d in spec.max_depths
        for r in spec.learning_rates
    }


def test_v2_inputs_are_v1s_union_plus_the_rule_and_late_path_columns():
    """The default v2 spec reads v1's feature_union() first, then every rule and late-path column;
    with no packs its variants are exactly v1's grid on those inputs plus the rules-only input at
    one grid point per form; the frozen body lists its features and variants."""
    assert G.FAMILY_V2 == "japan-ensemble-gbm-v2"
    union = G.feature_union()
    spec = G.v2_spec()
    assert spec.family_id == G.FAMILY_V2 and int(spec.ticket) == 1025
    features = tuple(spec.features)
    assert len(features) == len(set(features)), "a feature twice"
    assert features[: len(union)] == union, "v1's inputs first, in v1's order"
    assert features[len(union) : len(union) + len(RULE_COLUMNS)] == RULE_COLUMNS
    assert tuple(spec.forms) == G.FORMS
    assert tuple(spec.max_depths) == (3, 6) and tuple(spec.learning_rates) == (0.05, 0.1)
    assert int(spec.max_iter) == 300 and tuple(spec.checkpoints) == (11, 6)

    for base in (union, BASE):
        bare = G.v2_spec(base=base, packs=())
        assert tuple(bare.features) == (*base, *RULE_COLUMNS)
        found = G.variants(bare)
        names = [v.name for v in found]
        assert len(names) == len(set(names))
        assert all(re.fullmatch(r"[A-Za-z0-9_.-]+", n) for n in names), names
        full = {
            (v.form, int(v.max_depth), float(v.learning_rate))
            for v in found
            if set(v.features) == set(base) | set(RULE_COLUMNS)
        }
        assert full == _grid(bare), "v1's grid on v1's inputs plus the rule columns"
        rules = [v for v in found if set(v.features) == set(RULE_COLUMNS)]
        assert sorted(v.form for v in rules) == sorted(G.FORMS), "rules-only: one per form"
        assert all((v.form, int(v.max_depth), float(v.learning_rate)) in _grid(bare) for v in rules)
        assert len(found) == len(_grid(bare)) + len(G.FORMS), "with no packs, nothing else"

        body = json.loads(json.dumps(G.family_spec(bare)))
        assert body["features"] == list(bare.features)
        assert body["variants"] == names

    # every variant of the full spec reads only the spec's features, so the frame carries them
    for v in G.variants(spec):
        assert set(v.features) <= set(features), v.name


def test_each_owner_pack_is_a_counted_variant_against_the_same_design_without_it():
    """The frozen v2 spec names each of the owner's packs (price ratios, the move, timing, d-hat,
    race-type interactions, the era term, recency weighting, effect x year, sales counts, the
    trajectory) with its pairs: a variant with the pack and the same design without it, both
    counted variants. A column pack adds columns; the trajectory pack adds the trajectory
    columns."""
    from horsetrack.countries.japan.research import rule_features

    spec = G.v2_spec()
    body = json.loads(json.dumps(G.family_spec(spec)))
    by_name = {v.name: v for v in G.variants(spec)}
    assert body["variants"] == list(by_name), "the frozen body counts every variant"
    missing = [p for p in PACKS if p not in body.get("packs", {})]
    assert not missing, f"packs not in the frozen spec: {missing}"
    for pack in PACKS:
        pairs = body["packs"][pack]["pairs"]
        assert pairs, f"{pack}: no counted variant"
        added = set()
        for with_, without in pairs:
            assert with_ in by_name and without in by_name, (pack, with_, without)
            assert with_ != without
            a, b = by_name[with_], by_name[without]
            assert (a.form, int(a.max_depth), float(a.learning_rate)) == (
                b.form,
                int(b.max_depth),
                float(b.learning_rate),
            ), f"{pack}: {with_} and {without} are not the same design"
            if pack in COLUMN_PACKS:
                assert set(a.features) > set(b.features), f"{pack}: {with_} adds no column"
            added |= set(a.features) - set(b.features)
        if pack == "trajectory":
            assert set(rule_features.TRAJECTORY_COLUMNS) <= added
    assert len(G.variants(G.v2_spec(packs=()))) < len(by_name), "the packs add variants"


# --------------------------------------------------------------------------- DoD 3: records, rows


def test_every_v2_variant_and_placebo_is_a_registered_record(pair):
    """The v2 family is frozen with its spec first; every variant (the grid, the rules-only input
    and each pack's) at each checkpoint and k is one record for the real member and one for its
    placebo, each scored and each a leaderboard row whose return is the Win bets at
    p / q_proj >= k of that member's exported rows."""
    spec, registry = pair.v2_spec, pair.registry
    assert registry.frozen_spec(G.FAMILY_V2) == json.loads(json.dumps(G.family_spec(spec)))
    found = G.variants(spec)
    assert len(found) > len(G.variants(G.v2_spec(base=BASE, packs=(), **SMALL)))
    names = expected_v2_members(spec)
    assert set(pair.exports) == names, "one parquet per v2 member, named for it"
    assert set(pair.v2_result.members) == names

    records = registry.records(G.FAMILY_V2)
    keyed = {}
    for r in records:
        key = (str(r.params["member"]), float(r.params["k"]))
        assert key not in keyed, f"two records for {key}"
        keyed[key] = r
    by_member = {
        v2_member(v, run, cp): (v, run, cp)
        for v in found
        for run in RUNS
        for cp in spec.checkpoints
    }
    assert set(keyed) == {(m, float(k)) for m in by_member for k in spec.k_grid}
    assert len({r.variant for r in records}) == len(records), "each record its own variant"
    assert len(pair.v2_result.table) == len(records)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(pair.data_dir))
        rows = {
            r.option_id: r
            for r in leaderboard_backfill.legacy_rows(registry)
            if r.family_id == G.FAMILY_V2
        }
    measured = 0
    for (name, k), record in keyed.items():
        _, run, cp = by_member[name]
        assert record.status == "scored", (record.variant, record.notes)
        assert str(record.params["run"]) == run and int(record.params["checkpoint"]) == cp
        assert int(record.params["variants_searched"]) >= len(found)
        row = rows.get(f"{G.FAMILY_V2}/{record.variant}")
        assert row is not None, f"no leaderboard row for {record.variant}"
        assert row.kind == ("member" if run == "real" else "comparator"), record.variant
        assert row.pool == "WIN" and row.selection == f"predicted_final@T-{cp}", record.variant
        assert row.withheld, "the frame is built on JRA-VAN boards: withheld (D21)"
        bets = E.with_p(pair.frame, cp, pair.exports[name])
        n, ret = E.settle(bets, k)
        if n == 0:
            assert not row.measured, f"{record.variant}: measured without a bet"
            continue
        assert row.measured, f"{record.variant}: {n} bets but an unmeasured row"
        if E.closest_ratio_gap(bets, k) > 1e-9:
            assert row.return_per_100 == pytest.approx(ret, rel=1e-9), record.variant
            assert row.n == n, record.variant
        measured += 1
    assert measured >= len(found), "the rows are measured, not only listed"
    assert Path(pair.v2_result.report).is_file()


# --------------------------------------------------------------------------- DoD 3: stacking


def test_the_v2_export_joins_in_stacking(pair):
    """Every v2 member's export joins in `stacking.join_members` over the scored folds with its
    provenance (member_fold names the row's fold, member_train_end that fold's train_end), and
    `check_level2` accepts every row: the C4 feed."""
    names = sorted(pair.exports)
    assert set(names) == expected_v2_members(pair.v2_spec)
    frame = pair.frame
    race_day = {str(r): d for r, d in zip(frame["race_id"], frame["race_date"], strict=True)}
    exports = []
    for name in names:
        preds = pair.exports[name]
        assert set(E.STACKING_COLUMNS) <= set(preds.columns), name
        assert sorted({str(m) for m in preds["member"]}) == [name]
        p = preds["p"].to_numpy(dtype=float)
        assert np.all(np.isfinite(p) & (p > 0) & (p <= 1)), name
        sums = preds.groupby("race_id")["p"].sum().to_numpy(dtype=float)
        assert np.allclose(sums, 1.0, rtol=0, atol=1e-9), f"{name}: p sums to 1 within race"
        quarters = preds["race_id"].map(race_day).map(E.quarter_start)
        trained = pd.to_datetime(preds["member_train_end"]).dt.date
        assert (trained == quarters.map(E.TRAIN_END)).all(), f"{name}: member_train_end"
        assert (preds.groupby(quarters)["member_fold"].nunique() == 1).all(), name
        exports.append(preds[list(E.STACKING_COLUMNS)])
    predictions = pd.concat(exports, ignore_index=True)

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
    scored = E.keys(E.scored_rows(frame, 11))
    assert E.keys(level2.frame) == scored, "every scored row joins with every member"
    assert len(level2.provenance) == len(scored) * len(names)
    windows = stacking.check_level2(level2, min_seasons=0)
    assert len(windows) == len(folds)


# --------------------------------------------------------------------------- the planted rule


def _loss(frame: pd.DataFrame, preds: pd.DataFrame) -> float:
    rows = E.with_p(frame, 11, preds)
    assert E.keys(rows) == E.keys(E.scored_rows(frame, 11)), "every scored row"
    return E.mean_log_loss(
        rows["won"].to_numpy(), rows["p"].to_numpy(dtype=float), rows["race_id"].to_numpy()
    )


def test_a_planted_rule_interaction_is_learnt(tmp_path):
    """E15 co-placers in the flattest races win more often than q says (the planted
    gamma x e15_coplacer x flattest). Out of fold, each form's v2 member on v1's inputs plus the
    rule columns beats the same form fitted on v1's inputs alone, and the final price; the offset
    form's placebo (the features shuffled within race, ln q not among them) does not learn it."""
    gamma = 3.0
    spec = G.v2_spec(base=BASE, packs=(), **SMALL)
    frame = make_frame(
        seed=7, columns=spec.features, gamma=gamma, races_per_meeting=8, short_share=0.9
    )
    scored = E.scored_rows(frame, 11)
    won, race = scored["won"].to_numpy(), scored["race_id"].to_numpy()
    ln_q = scored["ln_q_final"].to_numpy(dtype=float)
    planted = (scored["e15_coplacer"] * scored["flattest"]).to_numpy(dtype=float) == 1.0
    wins, chance = int(won[planted].sum()), float(np.exp(ln_q)[planted].sum())
    assert wins > 3 * chance, f"premise: the co-placers win {wins} against q's {chance:.1f}"
    market = E.mean_log_loss(won, np.exp(ln_q), race)
    u = pd.Series(ln_q + gamma * planted)
    oracle = E.mean_log_loss(won, np.exp(u) / np.exp(u).groupby(race).transform("sum"), race)
    assert market - oracle > 0.2, "premise: the planted rule is there to learn"

    v1_spec = G.GbmSpec(features=BASE, **SMALL)
    _run(frame, v1_spec, _registry(tmp_path / "v1"), tmp_path / "v1" / "data")
    v1_exports = _exports(tmp_path / "v1" / "data", "*.parquet")
    _run(frame, spec, _registry(tmp_path / "v2"), tmp_path / "v2" / "data")
    v2_exports = _exports(tmp_path / "v2" / "data", "*.parquet")

    full = set(BASE) | set(RULE_COLUMNS)
    for form in G.FORMS:
        (v1,) = [v for v in G.variants(v1_spec) if v.form == form]
        (v2,) = [v for v in G.variants(spec) if v.form == form and set(v.features) == full]
        v1_loss = _loss(frame, v1_exports[v1_member(v1, "real", 11)])
        real = _loss(frame, v2_exports[v2_member(v2, "real", 11)])
        assert real < v1_loss - 0.1, (
            f"{form}: v2's out-of-fold log loss {real:.3f} against v1's inputs' {v1_loss:.3f} "
            f"(market {market:.3f}, oracle {oracle:.3f})"
        )
        assert real < market - 0.1, f"{form}: {real:.3f} against the market's {market:.3f}"
        assert math.isfinite(real)
        if form == "offset":
            placebo = _loss(frame, v2_exports[v2_member(v2, "placebo", 11)])
            assert placebo > real + 0.1, f"the offset placebo learns the rule ({placebo:.3f})"


# --------------------------------------------------------------------------- the command


def test_freeze_v2_freezes_the_v2_spec_without_fitting(tmp_path, monkeypatch):
    """`horsetrack japan ensemble-gbm freeze --v2` freezes family_spec(v2_spec()) on FAMILY_V2,
    leaves v1's family unfrozen and fits, runs and records nothing; again is a no-op; `run --v2`
    is a command."""
    from typer.testing import CliRunner

    from horsetrack.cli import app

    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))

    def refuse(*args, **kwargs):
        raise AssertionError("freeze --v2 fitted or ran")

    monkeypatch.setattr(hgb.BaseHistGradientBoosting, "fit", refuse)
    monkeypatch.setattr(G, "run", refuse)
    runner = CliRunner()
    for _ in range(2):
        result = runner.invoke(app, ["japan", "ensemble-gbm", "freeze", "--v2"])
        assert result.exit_code == 0, (result.output, result.exception)
    registry = default_registry("japan")
    assert registry.frozen_spec(G.FAMILY_V2) == json.loads(json.dumps(G.family_spec(G.v2_spec())))
    assert registry.frozen_spec(G.FAMILY) is None, "freeze --v2 froze v1"
    assert registry.records(G.FAMILY_V2) == []
    help_ = runner.invoke(app, ["japan", "ensemble-gbm", "run", "--help"])
    assert help_.exit_code == 0 and "--v2" in re.sub(r"\x1b\[[0-9;]*m", "", help_.output)
