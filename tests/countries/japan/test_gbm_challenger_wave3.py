"""The LightGBM challenger rerun with wave 3's concepts (ticket #1338, epic #1185).

Contract pinned here (`horsetrack.countries.japan.studies.gbm_challenger_wave3`, a new module,
imported as `gw`; #1306's machinery is `studies.gbm_challenger` (`gc`), whose family
`japan-gbm-challenger-v1` and frozen spec stay as they are; `wr` is `studies.win_return`, #1294's
protocol). The owner's decisions of 2026-12-09 on the ticket govern: the full store at BET (T-3 the
challenger decision), the native-NaN member beside the fold-mean fills, every member's out-of-fold
p, f, u and fits exported, paired against #1328's anchor (`japan-win-return-v3`) and against
#1306's chosen member, the money row through #1294's protocol.

- Constants: `FAMILY_ID == "japan-gbm-challenger-v2"`, `TICKET == 1338`, `HYPOTHESIS_ID`, `ANCHOR`
  and `PREVIOUS` (the two values of the comparison's `reference` column, distinct), and
  `SpecNotFrozen` (`gc.SpecNotFrozen` or a subclass of it).
- `build_spec(anchor, previous, *, added, added_fills, configs, rounds_grid, native_nan) -> dict`,
  plain JSON. `anchor` is #1328's spec (`wr.build_spec`'s output; its family_id must be
  `japan-win-return-v3`), `previous` #1306's (`gc.build_spec`'s; its family_id must be
  `japan-gbm-challenger-v1`); `added` maps each family the rerun adds to its columns (none of them
  an anchor family), `added_fills` maps each anchor decision to the added families' declared fills;
  configs, rounds_grid and native_nan as in `gc.build_spec` (the configs in order, then the
  native-NaN twin). Anything else above is a ValueError. The spec holds: family_id, ticket;
  `anchor` = {"family_id", "spec_hash" (the hash `Registry.freeze_family` gives the anchor spec),
  "model": `wr.MAIN_MODEL`}; `previous` = {"family_id", "spec_hash" (likewise for #1306's spec),
  "members" (#1306's member names)}; `families` = the anchor's then `added`; `fills[d]` = the
  anchor's then `added_fills[d]`; `members`, `configs`, `rounds_grid`, `variants` = members x
  decisions, `primary_decision` (the anchor's BET); every other key of `gc.SAME_AS_ANCHOR`
  unchanged from the anchor.
- `previous_predictions(spec, decision) -> DataFrame` (quarter, race_id, horse_id, p): #1306's
  out-of-fold p, read only from its export, `gc.model_dir(decision) / f"{previous family}-{previous
  hash[:16]}" / quarter / f"{member}-predictions.parquet"`, for the one member of
  `spec["previous"]["members"]` exported there (the spec does not name which one #1306 chose, D21).
  Never another family version's or an unfrozen quarter's file; a frozen quarter without the file
  is an error naming it, and a quarter holding two members' exports a ValueError.
- `score_study(frames, *, spec, registry, git_sha, sources=(), data_builds=None, log=None,
  workers=1)`: refused with `SpecNotFrozen`, before anything is read, fitted, recorded or written,
  unless the registry holds `spec` frozen under FAMILY_ID, the anchor family named by the spec is
  `japan-win-return-v3` frozen with the spec's anchor hash, and the previous family named by the
  spec is `japan-gbm-challenger-v1` frozen with the spec's previous hash. Otherwise as
  `gc.score_study` on the spec's families and fills, with: `comparison` gaining a `reference`
  column (ANCHOR: paired against the anchor's export; PREVIOUS: against #1306's chosen member's),
  both for every working member x decision x period; the frozen selection and the money row read
  off the ANCHOR rows; every working member's folds exported (not only the chosen one's) under
  `gc.model_dir(decision) / f"{FAMILY_ID}-{spec hash[:16]}" / quarter / f"{member}.json"` and
  `f"{member}-predictions.parquet"` (race_id, horse_id, p, f, u), each JSON loadable by
  `gc.ChallengerModel.load` and stamped with FAMILY_ID; one registry record per member x decision
  (development metrics "ll_gain_vs_anchor" and "ll_gain_vs_previous"), plus the money row's
  (outcome-conditional, #1336) when the chosen member wins.

The world is `gbm_challenger_wave3_synth` (#1306's synthetic world plus an added family); the
anchor's and #1306's exports are hand-written; expected values come from the frames and the exports
as written, never from the module under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.registry import Registry, is_outcome_conditional
from horsetrack.countries.japan.studies import gbm_challenger as gc
from horsetrack.countries.japan.studies import gbm_challenger_wave3 as gw
from horsetrack.countries.japan.studies import win_return as wr

import gbm_challenger_synth as gs
import gbm_challenger_wave3_synth as g3
import win_return_synth as synth

GIT = "0" * 40
BUILDS = {"store_market": "market/BET/2019-2021@synthetic"}
STRICT = {"rtol": 1e-9, "atol": 1e-12}
KEYS = gs.KEYS
QUARTERS = gs.QUARTERS
DECISIONS = gs.DECISIONS
PERIODS = ["all", *QUARTERS]
ROUNDS = [0, 4, 12]
FAST = {"learning_rate": 0.2, "min_data_in_leaf": 40, "num_threads": 1, "seed": 0}
CONFIGS = {
    "leaves7": {**FAST, "num_leaves": 7},
    "leaves15": {**FAST, "num_leaves": 15},
    "broken": {"num_leaves": 1, "num_threads": 1},  # LightGBM refuses it when the fold is fitted
}
NATIVE = "leaves7"
PREVIOUS_CONFIGS = {"p7": {**FAST, "num_leaves": 7}, "p15": {**FAST, "num_leaves": 15}}
EXPORTED = "p7_native_nan"  # the member #1306's export holds: its last, not its first
OTHER = ("decisions", "quarters", "embargo_days", "inner_splits", "neutral", "late")
OTHER += ("eligibility", "policy", "settlement", "stake", "payout_rate", "price_columns")
OTHER += ("bootstrap", "odds_edges", "null_seeds")


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


@pytest.fixture(scope="module")
def world():
    return g3.world()


def _previous(anchor=None) -> dict:
    return gc.build_spec(
        gs.anchor_spec() if anchor is None else anchor,
        configs=PREVIOUS_CONFIGS,
        rounds_grid=[0, 4],
        native_nan="p7",
    )


def _spec(anchor=None, previous=None, *, configs=CONFIGS, added=None, added_fills=None) -> dict:
    anchor = gs.anchor_spec() if anchor is None else anchor
    return gw.build_spec(
        anchor,
        _previous(anchor) if previous is None else previous,
        added=g3.ADDED if added is None else added,
        added_fills=g3.ADDED_FILLS if added_fills is None else added_fills,
        configs=configs,
        rounds_grid=ROUNDS,
        native_nan=NATIVE,
    )


def _names(spec) -> list[str]:
    return [m["name"] for m in spec["members"]]


def _twin(spec) -> str:
    (twin,) = [m["name"] for m in spec["members"] if m["native_nan"]]
    return twin


def _working(spec) -> list[str]:
    return [m["name"] for m in spec["members"] if m["config"] != "broken"]


def _index(rows: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(rows[KEYS])


def _race_table(rows: pd.DataFrame, column: str) -> pd.Series:
    first = rows.drop_duplicates("race_id")
    return pd.Series(first[column].to_numpy(), index=first["race_id"].to_numpy())


def _tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "decisions, quarters, embargo",
    [(["BET", "T-3"], ["2021Q1", "2021Q2"], 7), (["BET"], ["2021Q2"], 9)],
)
def test_the_spec_is_a_later_version_on_the_anchors_families_plus_the_added_ones(
    decisions, quarters, embargo
):
    anchor = gs.anchor_spec(decisions, quarters, embargo)
    fills = {d: g3.ADDED_FILLS[d] for d in decisions}
    spec = _spec(anchor, added_fills=fills)
    assert json.loads(json.dumps(spec)) == spec
    assert spec["family_id"] == gw.FAMILY_ID == g3.V2_FAMILY != gc.FAMILY_ID
    assert spec["ticket"] == gw.TICKET == 1338
    assert gw.ANCHOR != gw.PREVIOUS
    assert issubclass(gw.SpecNotFrozen, gc.SpecNotFrozen)
    assert spec["families"] == {**anchor["families"], **g3.ADDED}
    assert list(spec["families"]) == [*anchor["families"], *g3.ADDED]
    for decision in decisions:
        assert spec["fills"][decision] == {**anchor["fills"][decision], **fills[decision]}
    assert set(spec["fills"]) == set(decisions)
    for key in OTHER:
        assert spec[key] == anchor[key], key
    assert spec["primary_decision"] == "BET"
    assert spec["configs"] == CONFIGS and list(spec["configs"]) == list(CONFIGS)
    members = spec["members"]
    assert [m["config"] for m in members] == [*CONFIGS, NATIVE]
    assert [bool(m["native_nan"]) for m in members] == [False] * len(CONFIGS) + [True]
    assert len(set(_names(spec))) == len(members)
    assert sorted(spec["rounds_grid"]) == ROUNDS
    assert spec["variants"] == (len(CONFIGS) + 1) * len(decisions)


def test_the_spec_names_1328s_anchor_and_1306s_family_with_the_hashes_they_are_frozen_under(
    tmp_path,
):
    """The ticket's own test: the spec names the anchor family `japan-win-return-v3` and its spec
    hash, and #1306's `japan-gbm-challenger-v1` with its spec hash."""
    for k, quarters in enumerate([["2021Q1", "2021Q2"], ["2021Q1"]]):
        anchor = gs.anchor_spec(quarters=quarters)
        previous = _previous(anchor)
        registry = gs.registry(tmp_path / f"r{k}")
        anchor_hash = registry.freeze_family(g3.ANCHOR_FAMILY, anchor)
        previous_hash = registry.freeze_family(g3.V1_FAMILY, previous)
        spec = _spec(anchor, previous)
        assert spec["anchor"] == {
            "family_id": g3.ANCHOR_FAMILY,
            "spec_hash": anchor_hash,
            "model": wr.MAIN_MODEL,
        }
        assert spec["previous"]["family_id"] == g3.V1_FAMILY
        assert spec["previous"]["spec_hash"] == previous_hash
        assert spec["previous"]["members"] == [m["name"] for m in previous["members"]]
        assert EXPORTED in spec["previous"]["members"]
    assert gs.frozen_hash(g3.ANCHOR_FAMILY, gs.anchor_spec()) != anchor_hash  # varies with it


def test_the_spec_refuses_another_anchor_or_previous_family_and_a_malformed_added_family():
    anchor = gs.anchor_spec()
    previous = _previous(anchor)

    def refused(**kwargs):
        args = {
            "anchor": anchor,
            "previous": previous,
            "added": g3.ADDED,
            "added_fills": g3.ADDED_FILLS,
        } | kwargs
        with pytest.raises(ValueError):
            gw.build_spec(
                args["anchor"],
                args["previous"],
                added=args["added"],
                added_fills=args["added_fills"],
                configs=CONFIGS,
                rounds_grid=ROUNDS,
                native_nan=NATIVE,
            )

    refused(anchor={**anchor, "family_id": "japan-win-return-v2"})
    refused(previous={**previous, "family_id": "japan-gbm-challenger-v0"})
    refused(previous={**previous, "family_id": g3.V2_FAMILY})
    refused(added={"alpha": ["beta_level"]})  # an anchor family
    refused(added={"beta": ["x_signal"]})  # an anchor column
    refused(added_fills={"BET": g3.ADDED_FILLS["BET"]})  # no fill at T-3
    refused(added_fills={"BET": {}, "T-3": g3.ADDED_FILLS["T-3"]})  # beta without a fill at BET


def test_scoring_refuses_another_anchor_or_previous_family_or_hash_before_anything_is_read(
    world, tmp_path
):
    anchor = gs.anchor_spec()
    previous = _previous(anchor)
    spec = _spec(anchor, previous)
    frames = {d: world[d].copy() for d in DECISIONS}
    renamed_anchor = copy.deepcopy(spec)
    renamed_anchor["anchor"]["family_id"] = "japan-win-return-v2"
    renamed_previous = copy.deepcopy(spec)
    renamed_previous["previous"]["family_id"] = "japan-gbm-challenger-v0"

    # (name, [(family, spec) frozen], the spec scored)
    cases = [
        ("nothing", [], spec),
        ("only the rerun", [(gw.FAMILY_ID, spec)], spec),
        ("no previous", [(g3.ANCHOR_FAMILY, anchor), (gw.FAMILY_ID, spec)], spec),
        ("no anchor", [(g3.V1_FAMILY, previous), (gw.FAMILY_ID, spec)], spec),
        (
            "another anchor hash",
            [
                (g3.ANCHOR_FAMILY, gs.anchor_spec(quarters=["2021Q1"])),
                (g3.V1_FAMILY, previous),
                (gw.FAMILY_ID, spec),
            ],
            spec,
        ),
        (
            "another previous hash",
            [
                (g3.ANCHOR_FAMILY, anchor),
                (g3.V1_FAMILY, _previous(gs.anchor_spec(quarters=["2021Q1"]))),
                (gw.FAMILY_ID, spec),
            ],
            spec,
        ),
        (
            "an anchor of another family, frozen with that hash",
            [
                (g3.ANCHOR_FAMILY, anchor),
                ("japan-win-return-v2", anchor),
                (g3.V1_FAMILY, previous),
                (gw.FAMILY_ID, renamed_anchor),
            ],
            renamed_anchor,
        ),
        (
            "a previous of another family, frozen with that hash",
            [
                (g3.ANCHOR_FAMILY, anchor),
                (g3.V1_FAMILY, previous),
                ("japan-gbm-challenger-v0", previous),
                (gw.FAMILY_ID, renamed_previous),
            ],
            renamed_previous,
        ),
        (
            "the rerun frozen with another spec",
            [(g3.ANCHOR_FAMILY, anchor), (g3.V1_FAMILY, previous), (gw.FAMILY_ID, spec)],
            _spec(anchor, previous, configs={NATIVE: CONFIGS[NATIVE]}),
        ),
    ]
    for k, (name, frozen, scored) in enumerate(cases):
        registry = gs.registry(tmp_path / f"case{k}")
        for family, frozen_spec in frozen:
            registry.freeze_family(family, frozen_spec)
        with pytest.raises(gw.SpecNotFrozen):
            gw.score_study(frames, spec=scored, registry=registry, git_sha=GIT)
        assert registry.records() == [], name
    assert not (tmp_path / "data" / "features").exists()  # nothing read, nothing exported


# ---------------------------------------------------------------------------------------------
# #1306's export
# ---------------------------------------------------------------------------------------------


def test_1306s_chosen_member_is_read_from_its_export_only(world, tmp_path):
    anchor = gs.anchor_spec()
    previous = _previous(anchor)
    previous_hash = gs.frozen_hash(g3.V1_FAMILY, previous)
    spec = _spec(anchor, previous)
    data = tmp_path / "data"
    written = g3.write_previous(data, previous, previous_hash, world, EXPORTED)
    for decision in DECISIONS:
        got = gw.previous_predictions(spec, decision).set_index(KEYS)
        want = written[written["decision"] == decision].set_index(KEYS)
        assert got.index.is_unique
        assert set(got.index) == set(want.index), decision
        got = got.loc[want.index]
        np.testing.assert_allclose(got["p"].to_numpy(float), want["p"].to_numpy(float), **STRICT)
        assert (got["quarter"].to_numpy() == want["quarter"].to_numpy()).all()

    root = g3.previous_root(data, "T-3", previous_hash)
    pd.read_parquet(root / "2021Q1" / f"{EXPORTED}-predictions.parquet").to_parquet(
        root / "2021Q1" / "p15-predictions.parquet", index=False
    )
    with pytest.raises(ValueError):  # two of #1306's members in one quarter: which was chosen?
        gw.previous_predictions(spec, "T-3")
    (root / "2021Q1" / "p15-predictions.parquet").unlink()
    (root / "2021Q2" / f"{EXPORTED}-predictions.parquet").unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="2021Q2"):
        gw.previous_predictions(spec, "T-3")


# ---------------------------------------------------------------------------------------------
# The study on a synthetic world
# ---------------------------------------------------------------------------------------------


def _refuse(*args, **kwargs):
    raise AssertionError("the anchor is read from its exported out-of-fold predictions only")


@dataclasses.dataclass
class Run:
    frames: dict
    spec: dict
    spec_hash: str
    registry: Registry
    result: object
    data: Path
    anchor: pd.DataFrame
    previous: pd.DataFrame
    before: dict


def _score(frames: dict, anchor: dict, spec: dict, root: Path, make_p) -> Run:
    registry = gs.registry(root)
    anchor_hash = registry.freeze_family(g3.ANCHOR_FAMILY, anchor)
    previous = _previous(anchor)
    previous_hash = registry.freeze_family(g3.V1_FAMILY, previous)
    data = root / "data"
    written = gs.write_anchor(data, anchor, anchor_hash, frames, make_p)
    prior = g3.write_previous(data, previous, previous_hash, frames, EXPORTED)
    models = data / "features" / "japan" / "models"
    before = {
        "condlogit": _tree(models / "condlogit"),
        "v1": {d: _tree(g3.previous_root(data, d, previous_hash)) for d in anchor["decisions"]},
    }
    spec_hash = registry.freeze_family(gw.FAMILY_ID, spec)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data))
        mp.setattr(wr, "fit_win_model", _refuse)
        mp.setattr(wr, "score_study", _refuse)
        mp.setattr(wr.WinModel, "load", _refuse)
        result = gw.score_study(
            {d: frames[d].copy() for d in anchor["decisions"]},
            spec=spec,
            registry=registry,
            git_sha=GIT,
            sources=("jravan",),
            data_builds=dict(BUILDS),
        )
    return Run(frames, spec, spec_hash, registry, result, data, written, prior, before)


@pytest.fixture(scope="module")
def base(world, tmp_path_factory):
    anchor = gs.anchor_spec()
    root = tmp_path_factory.mktemp("base")
    return _score(world, anchor, _spec(anchor), root, gs.weak_anchor_p)


def _pred(run: Run, member: str, decision: str, quarter: str | None = None) -> pd.DataFrame:
    pred = run.result.predictions
    sub = pred[(pred["member"] == member) & (pred["decision"] == decision)]
    if quarter is not None:
        sub = sub[sub["quarter"] == quarter]
    return sub.set_index(KEYS)


def test_every_working_member_predicts_the_scored_runners_and_the_twin_is_its_own_variant(base):
    working = _working(base.spec)
    assert set(base.result.predictions["member"]) == set(working)  # the broken config: none
    for decision in DECISIONS:
        rows = gs.scored_rows(base.frames[decision])
        idx = _index(rows)
        race = rows["race_id"].to_numpy()
        for member in working:
            sub = _pred(base, member, decision)
            assert sub.index.is_unique and set(sub.index) == set(idx), (member, decision)
            p = sub.loc[idx, "p"].to_numpy(float)
            np.testing.assert_allclose(pd.Series(p).groupby(race).sum(), 1.0, **STRICT)
        twin = _pred(base, _twin(base.spec), decision).loc[idx, "p"].to_numpy(float)
        filled = _pred(base, NATIVE, decision).loc[idx, "p"].to_numpy(float)
        assert np.abs(twin - filled).max() > 1e-6


def _gains(run: Run, decision: str, reference: pd.DataFrame) -> dict[str, pd.Series]:
    rows = gs.scored_rows(run.frames[decision])
    idx = _index(rows)
    race = rows["race_id"].to_numpy()
    ref = reference[reference["decision"] == decision].set_index(KEYS).loc[idx]
    ref_loss = synth.winner_loss(race, rows["won"], ref["p"].to_numpy(float))
    return {
        member: ref_loss
        - synth.winner_loss(race, rows["won"], _pred(run, member, decision).loc[idx, "p"])
        for member in _working(run.spec)
    }


def test_paired_log_loss_against_the_anchor_and_against_1306s_chosen_member(base):
    """By hand from each export as written: the ANCHOR rows against the anchor's p, the PREVIOUS
    rows against #1306's chosen member's p, per member x decision x period."""
    table = base.result.comparison
    assert set(table["reference"]) == {gw.ANCHOR, gw.PREVIOUS}
    for decision in DECISIONS:
        rows = gs.scored_rows(base.frames[decision])
        meeting = _race_table(rows, "meeting_id")
        quarter = _race_table(rows, "quarter")
        for reference, written in ((gw.ANCHOR, base.anchor), (gw.PREVIOUS, base.previous)):
            for member, gain in _gains(base, decision, written).items():
                for period in PERIODS:
                    mask = (quarter[gain.index] == period).to_numpy()
                    sub = gain if period == "all" else gain[mask]
                    row = table[
                        (table["member"] == member)
                        & (table["decision"] == decision)
                        & (table["reference"] == reference)
                        & (table["period"] == period)
                    ]
                    assert len(row) == 1, (reference, member, decision, period)
                    row = row.iloc[0]
                    assert row["races"] == len(sub)
                    assert row["meetings"] == meeting[sub.index].nunique()
                    assert row["gain"] == pytest.approx(float(sub.mean()), rel=1e-9, abs=1e-12)
                    assert row["lo"] <= row["gain"] <= row["hi"]
    assert set(table["member"]) == set(_working(base.spec))


def test_the_choice_and_the_money_row_are_read_off_the_anchor_comparison(base):
    table = base.result.comparison
    rows = table[
        (table["decision"] == "BET")
        & (table["period"] == "all")
        & (table["reference"] == gw.ANCHOR)
    ].set_index("member")
    finite = [m for m in _names(base.spec) if m in rows.index and np.isfinite(rows.loc[m, "gain"])]
    best = max(finite, key=lambda m: rows.loc[m, "gain"])
    within = [m for m in finite if rows.loc[m, "gain"] >= rows.loc[best, "lo"]]
    selection = base.result.selection
    assert selection.member == within[0]
    assert bool(selection.wins) is bool(rows.loc[selection.member, "lo"] > 0) is True

    money = base.result.money
    assert money is not None
    bet = gs.scored_rows(base.frames["BET"]).reset_index(drop=True)
    p = _pred(base, selection.member, "BET").loc[_index(bet), "p"].to_numpy(float)
    backed = p * bet["odds_d"].to_numpy(float) >= 1.0  # #1294's rule at the board
    assert backed.any()
    assert set(_index(money.bets)) == set(_index(bet[backed]))
    total = money.returns.set_index("period").loc["all"]
    assert int(total["n_bets"]) == int(backed.sum())
    assert float(total["staked"]) == pytest.approx(100.0 * backed.sum())


def test_every_members_folds_are_exported_in_1294s_layout_with_the_added_family_and_reload(base):
    """The owner's export: each working member's fold model and p, f, u per decision x quarter
    (not only the chosen one's), with the added family's columns at the decision's fill (the
    twin: native NaN); #1306's export and the anchor's are left as they were."""
    arts, fits = base.result.artifacts, base.result.fits
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(base.data))
        roots = {d: Path(gc.model_dir(d)).resolve() for d in DECISIONS}
    working = _working(base.spec)
    assert len(arts) == len(working) * len(DECISIONS) * len(QUARTERS)
    for decision in DECISIONS:
        rows = gs.scored_rows(base.frames[decision])
        for member in working:
            native = member == _twin(base.spec)
            for quarter in QUARTERS:
                row = arts[
                    (arts["member"] == member)
                    & (arts["decision"] == decision)
                    & (arts["quarter"] == quarter)
                ]
                assert len(row) == 1, (member, decision, quarter)
                folder = roots[decision] / f"{g3.V2_FAMILY}-{base.spec_hash[:16]}" / quarter
                path = Path(row["path"].iloc[0]).resolve()
                exported = Path(row["predictions_path"].iloc[0]).resolve()
                assert path == folder / f"{member}.json"
                assert exported == folder / f"{member}-predictions.parquet"

                state = json.loads(path.read_text("utf-8"))
                assert state["family_id"] == g3.V2_FAMILY
                methods = {s["family"]: s["method"] for s in state["fills"]}
                assert set(methods) == {"alpha", "beta"}
                for family in ("alpha", "beta"):
                    declared = base.spec["fills"][decision][family]
                    assert methods[family] == ("native_nan" if native else declared)
                assert {"beta_level", "beta_rate"} <= set(state["names"])

                sub = rows[rows["quarter"] == quarter]
                idx = _index(sub)
                want = _pred(base, member, decision, quarter).loc[idx]
                table = pd.read_parquet(exported)
                assert {"race_id", "horse_id", "p", "f", "u"} <= set(table.columns)
                table = table.set_index(KEYS)
                assert set(table.index) == set(idx)
                table = table.loc[idx]
                loaded = gc.ChallengerModel.load(path)
                fit = fits[
                    (fits["member"] == member)
                    & (fits["decision"] == decision)
                    & (fits["quarter"] == quarter)
                ]
                assert loaded.rounds == int(fit["rounds"].iloc[0])
                got = loaded.predict(sub)
                for column in ("p", "f", "u"):
                    expected = want[column].to_numpy(dtype=float)
                    np.testing.assert_allclose(
                        np.asarray(getattr(got, column), dtype=float), expected, **STRICT
                    )
                    np.testing.assert_allclose(
                        table[column].to_numpy(dtype=float), expected, **STRICT
                    )
    models = base.data / "features" / "japan" / "models"
    assert _tree(models / "condlogit") == base.before["condlogit"]
    previous_hash = base.spec["previous"]["spec_hash"]
    for decision in DECISIONS:
        assert (
            _tree(g3.previous_root(base.data, decision, previous_hash))
            == base.before["v1"][decision]
        )


def _development(record, metric: str):
    found = [m for m in record.metrics if m.fold == "development" and m.metric == metric]
    assert len(found) == 1, (record.variant, metric)
    return found[0]


def test_one_record_per_member_and_decision_with_both_gains_and_the_money_row_withheld(base):
    records = base.registry.records(gw.FAMILY_ID)
    money = [r for r in records if r.params.get("price") == wr.BOARD]
    members = [r for r in records if r.params.get("price") != wr.BOARD]
    want = sorted((m, d) for m in _names(base.spec) for d in DECISIONS)
    assert sorted((r.params["member"], r.params["decision"]) for r in members) == want
    table = base.result.comparison
    for record in members:
        assert record.family_id == g3.V2_FAMILY and record.ticket == 1338
        assert record.holdout_open is None
        assert not is_outcome_conditional(record)
        if record.params["member"] == "broken":
            assert record.status == "failed" and (record.notes or {}).get("error")
            continue
        assert record.status == "scored"
        for reference, metric in (
            (gw.ANCHOR, "ll_gain_vs_anchor"),
            (gw.PREVIOUS, "ll_gain_vs_previous"),
        ):
            row = table[
                (table["member"] == record.params["member"])
                & (table["decision"] == record.params["decision"])
                & (table["reference"] == reference)
                & (table["period"] == "all")
            ].iloc[0]
            got = _development(record, metric)
            assert got.value == pytest.approx(float(row["gain"]))
            assert got.n == int(row["races"])
    (record,) = money
    assert record.params["member"] == base.result.selection.member
    assert (record.params["decision"], record.params["rule"]) == ("BET", wr.RULE)
    assert record.outcome_conditional is True and is_outcome_conditional(record)
    total = base.result.money.returns.set_index("period").loc["all"]
    assert _development(record, "return_per_100").value == pytest.approx(
        float(total["return_per_100"])
    )
    size = base.registry.family_size(gw.FAMILY_ID)
    assert base.result.variant_count == size == base.spec["variants"] + 1
    assert base.registry.records(gc.FAMILY_ID) == []  # #1306's family gains no record
