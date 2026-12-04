"""Ticket #1072: does board shape change where the stack's flag is useful (Astra's test 6,
`research/board_shape.py`).

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.board_shape``:

The context variables
- ``VARIABLES``: the N = 3 continuous context variables, as column names: ``"fav_share"`` (the
  favourite's share), ``"entropy_norm"`` (-sum q ln q / ln n) and ``"top2_gap"`` (the top share less
  the second). Fixed transformations, no cut-off.
- ``shape_features(rows) -> DataFrame``: ``rows`` is the harness frame's long format, one row per
  race x horse x checkpoint with race_id, horse_id, checkpoint and ln_q_proj (the crowd's share on
  the DECISION board at that checkpoint; ln_q_final, starter and other columns may be present and
  are never read). Per race x checkpoint, over the runners priced on that board (a finite
  ln_q_proj) and with q = exp(ln_q_proj) normalised to sum to 1 among them: ``field_size`` (n, the
  priced runners), ``fav_share`` (max q), ``entropy_norm`` (-sum q ln q / ln n) and ``top2_gap``
  (the largest q less the second largest). One row per race x checkpoint with race_id and
  checkpoint. A runner scratched after the decision is still on the decision board; the final
  price is never read.
- ``permute_within_field_band(features, *, variable, seed) -> DataFrame``: the placebo. The
  features (``shape_features``' output) with ``variable`` permuted across races whose field_size
  falls in the same `race_types` field band (config/race_types.yaml's ``field_band``); every key,
  field_size and other column unchanged; seeded and deterministic.

How a variable enters
- ``fit_candidate(train, *, members, variable, ridge, adjusted=False) -> meta.MetaFit``: ONE
  offset meta-model (`models.meta.fit_meta`) on the training rows (race_id, horse_id, won,
  ln_q_final, ln_q_proj, starter, era_pre_reform, the member columns and the variable's column),
  the variable a continuous `MetaSpec.segment_cols` column, so each member's coefficient is
  alpha_k(z) = alpha_k0 + alpha_kz * z (terms ``<member>`` and ``<member>:<variable>``), never a
  separate fit per cell. Unadjusted, its segment columns are the variable (and at most
  ``ensemble.ERA``); its ``predict(frame, q)`` reads the variable's raw column.
- ``CONTROLS``: three column names, the runner's rank, its odds and the field size on the decision
  board. With ``adjusted=True`` the fit also carries ``<member>:<control>`` for each, derived from
  ln_q_proj by the function, and the variable's effect is its ``<member>:<variable>`` coefficient
  after them.

The family
- ``shape_spec(**overrides)``: the frozen spec dataclass, fields (at least) ``family_id``,
  ``stack`` (an ``ensemble.EnsembleSpec``, default the refreshed ``stack_c4_v2``), ``variables``
  (default ``VARIABLES``), ``n_min``, ``seed`` and ``n_boot``.
- ``family_spec(spec) -> dict``: plain JSON frozen on ``spec.family_id``; its ``"variants"``
  mapping has ``"run"`` = 2N + 3 (N candidates, N placebos, the incumbent, one nested selector,
  one combined C4).
- ``freeze(registry, spec) -> str``; ``FamilyNotFrozen``.
- ``run(member_files, *, frame, spec, registry, out_dir)``: refuses with ``FamilyNotFrozen``
  before it reads anything (no record, no file) unless ``spec.family_id`` is frozen with exactly
  ``family_spec(spec)``; never opens the holdout; appends one record per variant to
  ``spec.family_id``, params ``"rule"`` one of ``RULES`` below and, for a candidate or a placebo,
  ``"variable"`` its variable.

All data is synthetic (made up here, in ensemble_support and watch_confirm_support); registries
are temp files and the data directory a temp directory.
"""

from __future__ import annotations  # noqa: I001 (the support modules sort as third-party)

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ensemble_support as S
import watch_confirm_support as W
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.models import meta
from horsetrack.countries.japan.research import ensemble as E
from horsetrack.countries.japan.research import race_types

VARIABLES = ("fav_share", "entropy_norm", "top2_gap")
RULES = {"candidate", "placebo", "incumbent", "selector", "c4"}


def bs():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import board_shape as module

    return module


# --------------------------------------------------------------------------- reference maths


def own_shape(shares) -> dict[str, float]:
    """The three variables of one board from its shares, from first principles."""
    q = np.asarray(shares, dtype=float)
    q = q / q.sum()
    n = len(q)
    top = np.sort(q)[::-1]
    return {
        "field_size": n,
        "fav_share": float(top[0]),
        "entropy_norm": float(-(q * np.log(q)).sum() / math.log(n)),
        "top2_gap": float(top[0] - top[1]),
    }


def board_rows(race: str, checkpoint: int, shares, *, horses=None, final=None, starter=None):
    """One race's rows at one checkpoint: ln_q_proj from `shares` (NaN for an unpriced runner)."""
    shares = np.asarray(shares, dtype=float)
    n = len(shares)
    horses = horses or [f"{race}-H{i:02d}" for i in range(n)]
    with np.errstate(divide="ignore", invalid="ignore"):
        ln_proj = np.log(shares)
    return pd.DataFrame(
        {
            "race_id": race,
            "horse_id": horses,
            "checkpoint": np.full(n, checkpoint, dtype=np.int64),
            "ln_q_proj": ln_proj,
            "ln_q_final": np.full(n, np.nan) if final is None else np.asarray(final, float),
            "starter": np.ones(n, dtype=bool) if starter is None else np.asarray(starter, bool),
        }
    )


def keyed(features: pd.DataFrame) -> pd.DataFrame:
    out = features.assign(
        race_id=features["race_id"].astype(str),
        checkpoint=features["checkpoint"].astype(np.int64),
    )
    assert not out.duplicated(["race_id", "checkpoint"]).any(), "one row per race x checkpoint"
    return out.set_index(["race_id", "checkpoint"]).sort_index()


# --------------------------------------------------------------------------- the variables


def test_entropy_uses_decision_board_shares_and_field_size():
    """The variables are read off the decision board at its checkpoint: its shares (normalised
    over the runners priced there) and its field size, not the final price's shares nor the
    final field, and not another checkpoint's board."""
    # Race A: six runners on the T-11 board; H05 is gone before T-6 (absent from T-6's rows);
    # H04 is on the T-6 board but scratched after it (no final price). The final shares differ.
    horses = [f"A-H{i:02d}" for i in range(6)]
    t11 = [0.30, 0.22, 0.18, 0.12, 0.10, 0.08]
    t6 = [0.40, 0.25, 0.15, 0.12, 0.08]
    final = [np.log(0.55), np.log(0.20), np.log(0.15), np.log(0.10), np.nan]
    a11 = board_rows("A", 11, t11, horses=horses)
    a6 = board_rows("A", 6, t6, horses=horses[:5], final=final, starter=[1, 1, 1, 1, 0])
    # Race B: a uniform board of eight priced runners plus one unpriced at T-6 (not in the field)
    b6 = board_rows("B", 6, [1 / 8] * 8 + [np.nan], final=np.log([0.3] + [0.1] * 7 + [np.nan]))
    # Race C: tied favourites; Race D: a board whose ln_q_proj is not normalised (shares x e^0.3)
    c6 = board_rows("C", 6, [0.3, 0.3, 0.2, 0.2])
    d6 = board_rows("D", 6, np.array([0.5, 1 / 3, 1 / 6]) * math.exp(0.3))
    rows = pd.concat([a11, a6, b6, c6, d6], ignore_index=True)

    got = keyed(bs().shape_features(rows))

    expected = {
        ("A", 11): own_shape(t11),
        ("A", 6): own_shape(t6),
        ("B", 6): own_shape([1 / 8] * 8),
        ("C", 6): own_shape([0.3, 0.3, 0.2, 0.2]),
        ("D", 6): own_shape([0.5, 1 / 3, 1 / 6]),
    }
    assert set(got.index) == set(expected), f"race x checkpoint rows: {sorted(got.index)}"
    for key, want in expected.items():
        for column, value in want.items():
            assert got.loc[key, column] == pytest.approx(value, abs=1e-9), (key, column)

    # the hand values the table above stands for
    assert got.loc[("A", 6), "field_size"] == 5, "the scratched-later runner is on the T-6 board"
    assert got.loc[("A", 11), "field_size"] == 6
    assert got.loc[("B", 6), "field_size"] == 8, "an unpriced runner is not in the field"
    assert got.loc[("B", 6), "entropy_norm"] == pytest.approx(1.0, abs=1e-12)
    assert got.loc[("C", 6), "top2_gap"] == pytest.approx(0.0, abs=1e-12)
    final_entropy = own_shape([0.55, 0.20, 0.15, 0.10])["entropy_norm"]
    assert abs(got.loc[("A", 6), "entropy_norm"] - final_entropy) > 0.01, "read the final price"


def test_shape_features_match_hand_formulas_over_varied_boards():
    """A table of random boards (2 to 18 runners, flat to lopsided, two checkpoints each with its
    own board): every variable equals its hand-computed value, so no fixed answer passes."""
    rng = np.random.default_rng(1072)
    frames, expected = [], {}
    for r in range(40):
        for cp in (11, 6):
            n = int(rng.integers(2, 19))
            shares = rng.dirichlet(np.full(n, float(rng.choice([0.3, 1.0, 5.0]))))
            shares = np.clip(shares, 1e-6, None)
            frames.append(board_rows(f"R{r:02d}", cp, shares))
            expected[(f"R{r:02d}", cp)] = own_shape(shares)
    got = keyed(bs().shape_features(pd.concat(frames, ignore_index=True)))
    assert set(got.index) == set(expected)
    for key, want in expected.items():
        for column, value in want.items():
            assert got.loc[key, column] == pytest.approx(value, rel=1e-9, abs=1e-9), (key, column)
    # the inputs span the variables (a premise of the table)
    assert got["entropy_norm"].max() - got["entropy_norm"].min() > 0.3
    assert got["fav_share"].max() - got["fav_share"].min() > 0.3


# --------------------------------------------------------------------------- the placebo


def own_band(n: int) -> str:
    rule = race_types.bands()["field_band"]
    for edge, label in rule["edges"]:
        if n <= float(edge):
            return str(label)
    return str(rule["above"])


def test_placebo_permutes_the_variable_within_field_size_bands():
    """The placebo moves the variable between races of the same field band only: each band keeps
    its multiset of values, no value crosses a band, the other columns stay, and the seed fixes
    the permutation."""
    rng = np.random.default_rng(7)
    sizes = [6, 7, 8, 10, 11, 12, 14, 16]
    offset = {"small": 0.0, "mid": 10.0, "large": 20.0}
    races = []
    for r in range(90):
        n = int(rng.choice(sizes))
        races.append(
            {
                "race_id": f"P{r:02d}",
                "checkpoint": 6,
                "field_size": n,
                "fav_share": offset[own_band(n)] + rng.random(),
                "entropy_norm": rng.random(),
                "top2_gap": rng.random(),
            }
        )
    features = pd.DataFrame(races)
    assert set(map(own_band, features["field_size"])) == set(offset), "premise: three bands"

    module = bs()
    out = keyed(module.permute_within_field_band(features, variable="fav_share", seed=3))
    before = keyed(features)
    assert set(out.index) == set(before.index)
    for column in ("field_size", "entropy_norm", "top2_gap"):
        assert np.allclose(out.loc[before.index, column], before[column]), column
    bands = before["field_size"].map(own_band)
    moved = 0
    for band, base in offset.items():
        idx = bands.index[bands == band]
        new = out.loc[idx, "fav_share"].to_numpy(dtype=float)
        old = before.loc[idx, "fav_share"].to_numpy(dtype=float)
        assert sorted(new) == pytest.approx(sorted(old)), f"{band}: the band's values changed"
        assert ((new >= base) & (new < base + 1)).all(), f"{band}: a value crossed a band"
        moved += int((new != old).sum())
    assert moved >= len(before) // 2, "the placebo left most values where they were"

    again = keyed(module.permute_within_field_band(features, variable="fav_share", seed=3))
    other = keyed(module.permute_within_field_band(features, variable="fav_share", seed=4))
    assert np.array_equal(again["fav_share"], out["fav_share"]), "not deterministic"
    assert not np.array_equal(other["fav_share"], out["fav_share"]), "the seed is ignored"
    # another variable permuted, fav_share untouched
    gap = keyed(module.permute_within_field_band(features, variable="top2_gap", seed=3))
    assert np.allclose(gap["fav_share"], before["fav_share"])
    assert not np.allclose(gap["top2_gap"], before["top2_gap"])


# --------------------------------------------------------------------------- how a variable enters


def planted(seed: int, *, races: int, modifier, z_of=None, sizes=None) -> pd.DataFrame:
    """Training rows: u = ln q + modifier(z, n) * m1 + 0.4 * m2, the winner drawn from softmax(u);
    z a race-level value (`z_of(q)` of the race's shares, else uniform on [0, 1])."""
    rng = np.random.default_rng(seed)
    frames = []
    for r in range(races):
        n = int(rng.choice(sizes)) if sizes else int(rng.integers(7, 13))
        logits = rng.normal(0.0, 0.8, n)
        ln_q = logits - np.log(np.exp(logits).sum())
        z = float(z_of(np.exp(ln_q))) if z_of else float(rng.random())
        m1, m2 = rng.normal(0.0, 1.0, n), rng.normal(0.0, 1.0, n)
        u = ln_q + modifier(z, n) * m1 + 0.4 * m2
        p = np.exp(u - u.max())
        winner = int(rng.choice(n, p=p / p.sum()))
        frames.append(
            pd.DataFrame(
                {
                    "race_id": f"R{r:04d}",
                    "horse_id": [f"R{r:04d}-H{i:02d}" for i in range(n)],
                    "won": np.arange(n) == winner,
                    "ln_q_final": ln_q,
                    "ln_q_proj": ln_q,
                    "starter": True,
                    "era_pre_reform": False,
                    "m1": m1,
                    "m2": m2,
                    "z": z,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def probe(variable: str, zs) -> pd.DataFrame:
    """One two-runner race per z: m1 = (1, 0), m2 = (0, 0), equal shares."""
    frames = [
        pd.DataFrame(
            {
                "race_id": f"Z{i}",
                "horse_id": [f"Z{i}-a", f"Z{i}-b"],
                "won": [True, False],
                "ln_q_final": np.log([0.5, 0.5]),
                "ln_q_proj": np.log([0.5, 0.5]),
                "starter": True,
                "era_pre_reform": False,
                "m1": [1.0, 0.0],
                "m2": [0.0, 0.0],
                variable: z,
            }
        )
        for i, z in enumerate(zs)
    ]
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize(("a0", "a1"), [(0.3, 1.5), (1.5, -2.0)])
def test_context_enters_as_an_interaction_not_a_per_cell_strategy(a0, a1):
    """Each variable modifies the member contributions as one continuous interaction column in
    one meta-model (alpha_k(z) = alpha_k0 + alpha_kz z), not a strategy per cell: the fit is a
    single MetaFit with the variable among its segment columns and a `<member>:<variable>` term
    per member, its member weight is linear in z (no step), and it recovers the planted
    alpha_0 + alpha_1 z whatever the variable's name."""
    module = bs()
    base = planted(1072 + int(10 * a1), races=3000, modifier=lambda z, n: a0 + a1 * z)
    zs = (0.1, 0.35, 0.5, 0.9)
    for variable in VARIABLES:
        train = base.rename(columns={"z": variable})
        fit = module.fit_candidate(train, members=["m1", "m2"], variable=variable, ridge=0.0)
        assert isinstance(fit, meta.MetaFit), "one fitted meta-model, not one per cell"
        assert isinstance(fit.spec, meta.MetaSpec) and fit.spec.form == "offset"
        assert variable in fit.spec.segment_cols, f"{variable} does not enter as a segment column"
        assert set(fit.spec.segment_cols) <= {variable, E.ERA}, (
            f"cells or bands beside the variable: {fit.spec.segment_cols}"
        )
        terms = {t for t in fit.coef.index if E.ERA not in t}
        assert terms == {"m1", "m2", f"m1:{variable}", f"m2:{variable}"}, terms

        # the member's weight at z, read off the fitted model's own predictions on probe races
        p = fit.predict(probe(variable, zs), np.full(2 * len(zs), 0.5))
        weight = np.log(p[0::2] / p[1::2])  # log(p_a / p_b) = alpha_1(z) * (1 - 0)
        slope = (weight[-1] - weight[0]) / (zs[-1] - zs[0])
        assert weight[1] != pytest.approx(weight[2], abs=1e-6), "z = 0.35 and 0.5 share a cell"
        for z, w in zip(zs, weight, strict=True):
            assert w == pytest.approx(weight[0] + slope * (z - zs[0]), abs=1e-9), "not linear"
        assert slope == pytest.approx(a1, abs=0.4), f"{variable}: slope {slope}, planted {a1}"
        assert weight[0] - slope * zs[0] == pytest.approx(a0, abs=0.25), f"{variable}: intercept"


def fav_share(q: np.ndarray) -> float:
    return float(q.max())


def t_stat(fit: meta.MetaFit, term: str) -> float:
    return float(fit.coef[term] / fit.se[term])


def test_each_effect_is_adjusted_for_rank_odds_and_field_size():
    """The effect reported is the variable's interaction after the runner's rank, its odds and
    the field size on the decision board: a field-size effect that the favourite's share only
    stands in for vanishes once adjusted, and a real effect of the favourite's share survives."""
    module = bs()
    assert len(module.CONTROLS) == 3 and len(set(module.CONTROLS)) == 3

    # fields of 6 or 14: the member's weight steps with the field size only; fav_share is lower in
    # the larger field, so unadjusted it looks like a (negative) fav_share effect
    confounded = planted(
        11, races=3000, modifier=lambda z, n: 0.2 + 1.0 * (n == 14), z_of=fav_share, sizes=(6, 14)
    ).rename(columns={"z": "fav_share"})
    raw = module.fit_candidate(confounded, members=["m1"], variable="fav_share", ridge=0.0)
    adjusted = module.fit_candidate(
        confounded, members=["m1"], variable="fav_share", ridge=0.0, adjusted=True
    )
    for control in module.CONTROLS:
        assert f"m1:{control}" in adjusted.coef.index, f"no m1:{control} in the adjusted fit"
    assert t_stat(raw, "m1:fav_share") < -6, "premise: unadjusted, the field size shows through"
    assert abs(t_stat(adjusted, "m1:fav_share")) < 2.5, "the field-size effect survives adjustment"

    # a real fav_share effect, the same fields: it stays after adjustment
    real = planted(
        12, races=3000, modifier=lambda z, n: -0.5 + 4.0 * z, z_of=fav_share, sizes=(6, 14)
    ).rename(columns={"z": "fav_share"})
    kept = module.fit_candidate(
        real, members=["m1"], variable="fav_share", ridge=0.0, adjusted=True
    )
    assert t_stat(kept, "m1:fav_share") > 6, "adjustment removed a real effect"


# --------------------------------------------------------------------------- the family


def v2_stack():
    """The v2 stack spec on the synthetic world's two members."""
    return E.ensemble_spec(**{**E.V2, "members": (S.BOARD, S.FORM)})


def small_spec(**overrides):
    fields = dict(
        stack=v2_stack(),
        variables=("fav_share", "entropy_norm"),
        n_min=10,
        n_boot=50,
        seed=1072,
    )
    return bs().shape_spec(**(fields | overrides))


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the study never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


@pytest.fixture(scope="module")
def world() -> S.World:
    """#1045's synthetic world (development days 2014-2021 plus late development and holdout
    days), every race flat."""
    out = W.make_world(seed=1072, late=True, races_per_meeting=4)
    surface = np.where(out.frame["race_id"].str.endswith(("0", "2", "4", "6", "8")), "turf", "dirt")
    return S.World(frame=out.frame.assign(surface=surface), members=out.members)


def test_family_spec_declares_2n_plus_3_variants():
    """Pre-registration: N candidates, N placebos, the incumbent, one nested selector and one C4
    row, for the default three variables on the refreshed v2 stack and for fewer."""
    module = bs()
    default = module.shape_spec()
    assert set(default.variables) == set(VARIABLES) and len(default.variables) == 3
    assert default.stack.stack == "stack_c4_v2"
    assert module.family_spec(default)["variants"]["run"] == 9
    for variables in (("fav_share",), ("fav_share", "top2_gap"), VARIABLES):
        spec = small_spec(variables=variables)
        assert module.family_spec(spec)["variants"]["run"] == 2 * len(variables) + 3, variables
    a = module.family_spec(small_spec(variables=("fav_share",)))
    b = module.family_spec(small_spec(variables=("top2_gap",)))
    assert a != b, "the frozen spec does not name its variables"


REFUSALS = ("never frozen", "frozen with another spec", "no member file read before the check")


@pytest.mark.parametrize("case", REFUSALS)
def test_run_refuses_before_the_family_is_frozen(case, tmp_path, world):
    """Pre-registration: `run` refuses with FamilyNotFrozen unless the family is frozen with
    exactly this spec, before it opens a member file, with no record appended and no file
    written."""
    module = bs()
    spec = small_spec()
    files = S.write_members(world.members, tmp_path / "inputs")
    registry = new_registry(tmp_path)
    if case == "frozen with another spec":
        registry.freeze_family(spec.family_id, module.family_spec(small_spec(seed=1)))
    if case == "no member file read before the check":
        files = [tmp_path / "absent" / f"{S.BOARD}-t11.parquet"]
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with pytest.raises(module.FamilyNotFrozen):
            module.run(
                files, frame=world.frame, spec=spec, registry=registry, out_dir=data_dir / "reports"
            )
    assert registry.records() == [], "a refused run appended a record"
    written = [p for p in data_dir.rglob("*") if p.is_file()] if data_dir.exists() else []
    assert written == [], f"a refused run wrote {written}"


def test_every_variable_placebo_incumbent_selector_and_c4_is_a_record(tmp_path, world):
    """A frozen run on the synthetic world appends one record per variant: a candidate and a
    placebo per variable, the incumbent, the nested selector and the combined C4, without ever
    opening the holdout."""
    module = bs()
    variables = ("fav_share", "entropy_norm")
    spec = small_spec(variables=variables)
    files = S.write_members(world.members, tmp_path / "inputs")
    registry = new_registry(tmp_path)
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        module.freeze(registry, spec)
        module.run(
            files, frame=world.frame, spec=spec, registry=registry, out_dir=data_dir / "reports"
        )
    records = [r for r in registry.records() if r.family_id == spec.family_id]
    assert len(records) == 2 * len(variables) + 3, [r.variant for r in records]
    assert len({r.variant for r in records}) == len(records), "a variant recorded twice"
    rules = Counter(r.params.get("rule") for r in records)
    assert rules == {"candidate": 2, "placebo": 2, "incumbent": 1, "selector": 1, "c4": 1}, rules
    for kind in ("candidate", "placebo"):
        named = {r.params.get("variable") for r in records if r.params.get("rule") == kind}
        assert named == set(variables), f"{kind} records name {named}"
