"""The LightGBM challenger to #1294's ridge anchor (ticket #1306, epic #1185).

Contract pinned here (`horsetrack.countries.japan.studies.gbm_challenger`, a new module, imported
as `gc`; `wr` is `studies.win_return`, #1294's frozen protocol; the model is #1305's
`models.gbm_softmax`):

- Constants: `FAMILY_ID` (a family of its own, not `wr.FAMILY_ID`), `TICKET = 1306`,
  `HYPOTHESIS_ID`, `MAX_CONFIGS = 4`, `ANCHOR` (the `member` label of the anchor's rows in the
  calibration table) and `SpecNotFrozen` (`wr.SpecNotFrozen` or a subclass of it).
- `build_spec(anchor, *, configs, rounds_grid, native_nan) -> dict`, plain JSON. `anchor` is
  #1294's spec (`wr.build_spec`'s output, the one frozen under `anchor["family_id"]`); `configs`
  an ordered mapping of 1 to MAX_CONFIGS config names to LightGBM params (fit_gbm_softmax's
  `params`; not vetted here: a config LightGBM refuses fails at fit time), simplest first;
  `rounds_grid` the boosting-round counts (>= 0, at least one) the inner chronological folds pick
  from; `native_nan` the config whose native-NaN twin is the one extra counted variant. Zero or
  more than MAX_CONFIGS configs, an unknown `native_nan`, or an empty or negative grid is a
  ValueError. The spec holds: family_id FAMILY_ID, ticket 1306; `anchor` = {"family_id":
  anchor's, "spec_hash": the sha256 `Registry.freeze_family` gives the anchor spec, "model":
  `wr.MAIN_MODEL`}; `configs` as given; `members`, a list of {"name", "config", "native_nan"}: each
  config in order with native_nan False, then the twin (config `native_nan`, native_nan True),
  names unique; `rounds_grid` (the grid's values); `variants` = len(members) x len(decisions);
  and, unchanged from the anchor, every key of `SAME_AS_ANCHOR` (decisions, quarters, folds,
  families, declared fills, late tier, eligibility, settlement, bootstrap, nulls' settings).
- `anchor_predictions(spec, decision) -> DataFrame`: the anchor's out-of-fold predictions, read
  only from #1294's export of the frozen anchor, `wr.model_dir(decision) / f"{anchor
  family_id}-{anchor spec_hash[:16]}" / quarter / f"{wr.MAIN_MODEL}-predictions.parquet"` for each
  quarter of the spec; columns quarter, race_id, horse_id, p (others allowed). It never loads or
  refits the ridge, and never reads another model's, another family version's or an unfrozen
  quarter's file; a frozen quarter without its file is an error (FileNotFoundError or ValueError)
  naming the quarter.
- `paired_log_loss(rows, p, anchor, *, spec) -> DataFrame`: `rows` the scored runners (race_id,
  horse_id, race_date, meeting_id, quarter, won), `p` the member's p aligned with them, `anchor`
  the anchor's race_id, horse_id, p in any order (rows of races not in `rows` ignored; a runner of
  `rows` without an anchor row is a ValueError). One row per period, "all" then each spec quarter:
  period, races, meetings, gain (the mean per race of the anchor's winner log loss minus the
  member's, -(1/k) sum ln p over a race's k winners; positive: the member is better), lo, hi
  (`core.eval.bootstrap.paired_bootstrap` of the per-race gains, whole meetings resampled, with
  the spec's bootstrap n_boot, level and seed).
- `calibration_by_band(rows, p, *, edges) -> DataFrame`: per band of odds_d (#1294's bands: band
  i the first i with odds_d <= edges[i], else len(edges)) holding a runner, ascending: band,
  runners, expected (the sum of p), observed (the sum of y, y = 1/k on each of a race's k winners).
- `fit_fold(train, test, *, spec, member, decision) -> FoldFit`: `train` and `test` study-frame
  rows (priced at d, kept races); q_d is 1/odds_d normalised within each race. The member's
  config at `spec["rounds_grid"]`: the decision's declared fills fitted on `train` (the native-NaN
  twin hands NaN to LightGBM), the offset b ln q_d with ln q_d a feature (#1305), the rounds
  picked on inner chronological folds of `train` (`spec["inner_splits"]`,
  `spec["embargo_days"]`), then refitted on all of `train` at that count. `test` is read by the
  final predict only. `FoldFit`: `rounds` (int), `cv_loss` ({grid count (int): pooled inner
  winner log loss}), `model` (a ChallengerModel) and `p`, `f`, `u` on `test`'s rows.
- `ChallengerModel`: `.rounds`, `.predict(frame)` -> p, f, u on a study frame's priced rows
  (whole races; the fills applied, q_d from odds_d), `.save(path)`, `ChallengerModel.load(path)`.
- `select(comparison, spec) -> Selection(member, wins)`: the frozen rule, read off the BET rows of
  period "all" only: among members with a finite gain, the best is the highest gain (lowest
  paired log loss); the chosen member is the first, in `spec["members"]` order, whose gain is at
  least the best's lo; `wins` when the chosen member's lo is above 0. No finite gain: member None.
- `money_row(rows, p, *, spec) -> MoneyRow(bets, returns, nulls)`: #1294's money protocol for one
  row, unchanged and called through `win_return` at run time (`wr.place_bets` / `wr.stakes` at
  `wr.BOARD`, `wr.receipts`, `wr.summarise`, `wr.matched_stakes`) on `rows` as given (BET's
  scored runners with their quarter). `bets`: one row per bet (race_id, horse_id, quarter,
  meeting_id, p, odds, stake, received); `returns`: per period ("all", each quarter) n_bets,
  staked, received, return_per_100, lo, hi; `nulls`: null (`wr.MATCHED` per spec null seed, or
  `wr.CASH`), seed, period and the same figures.
- `model_dir(decision) -> Path`: under `<data dir>/features/japan/models/`, named after the
  decision.
- `score_study(frames, *, spec, registry, git_sha, sources=(), data_builds=None, log=None)
  -> ChallengerResult`. Refused with `SpecNotFrozen`, before anything is read, fitted, recorded or
  written, unless the registry holds `spec` frozen under FAMILY_ID and the anchor's family frozen
  with `spec["anchor"]["spec_hash"]`. Per decision: #1294's eligibility (the anchor's rows); per
  quarter one fold per member, trained on the kept rows at least embargo_days before the quarter;
  the anchor read through `anchor_predictions`; per member x decision the paired log loss and the
  calibration; the chosen member's folds exported under `model_dir(decision) /
  f"{FAMILY_ID}-{spec hash[:16]}" / quarter / f"{member}.json"` and
  `f"{member}-predictions.parquet"` (race_id, horse_id, p, f, u); the money row at BET when it
  wins; a member whose fit fails is recorded failed and the study goes on. `ChallengerResult`:
  `predictions` (member, decision, quarter, race_id, horse_id, p, f, u; u = ln q_d + f, f
  race-centred, p = softmax(u) within the race), `comparison` (member, decision, period, races,
  meetings, gain, lo, hi), `calibration` (member or ANCHOR, decision, band, runners, expected,
  observed), `fits` (member, decision, quarter, rounds, last_train_day), `artifacts` (member,
  decision, quarter, path, predictions_path), `selection` (a Selection), `money` (a MoneyRow, or
  None when the chosen member does not win), `variant_count` and `failures`.
- Registry: one record per member x decision whatever its status (params "member" and
  "decision"; a scored one carries the development "ll_gain_vs_anchor" metric, its comparison
  gain over its races), and when the chosen member wins one more, the money row (params
  "member", "decision" BET, "price" `wr.BOARD`, "rule" `wr.RULE` and #1294's leaderboard block:
  pool WIN, selection decision_time), with its development return_per_100 (n in bets).
  `variant_count` is `registry.family_size(FAMILY_ID)`: spec["variants"], plus one with the money
  row.

The world is `gbm_challenger_synth` (#1294's synthetic world on a shorter calendar) and the anchor
its hand-written export; expected values come from the frames, the anchor as written and #1294's
own settlement functions (the protocol the money row must reuse), never from the module under test.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import dataclasses
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.leaderboard import rows_from_registry
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import gbm_challenger as gc
from horsetrack.countries.japan.studies import win_return as wr

import gbm_challenger_synth as gs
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
SAME_AS_ANCHOR = (
    "decisions",
    "quarters",
    "embargo_days",
    "inner_splits",
    "families",
    "fills",
    "neutral",
    "late",
    "eligibility",
    "policy",
    "settlement",
    "stake",
    "payout_rate",
    "price_columns",
    "bootstrap",
    "odds_edges",
    "null_seeds",
)
SUMMARY = ("n_bets", "staked", "received", "return_per_100", "lo", "hi")
NAN = float("nan")


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


@pytest.fixture(scope="module")
def world():
    return gs.world()


def _spec(anchor=None, *, configs=CONFIGS, rounds_grid=ROUNDS, native_nan=NATIVE) -> dict:
    return gc.build_spec(
        gs.anchor_spec() if anchor is None else anchor,
        configs=configs,
        rounds_grid=rounds_grid,
        native_nan=native_nan,
    )


def _names(spec) -> list[str]:
    return [m["name"] for m in spec["members"]]


def _twin(spec) -> str:
    (twin,) = [m["name"] for m in spec["members"] if m["native_nan"]]
    return twin


def _working(spec) -> list[str]:
    return [m["name"] for m in spec["members"] if m["config"] != "broken"]


def _quarter_start(label: str) -> date:
    return date(int(label[:4]), 3 * (int(label[-1]) - 1) + 1, 1)


def _index(rows: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(rows[KEYS])


def _race_table(rows: pd.DataFrame, column: str) -> pd.Series:
    first = rows.drop_duplicates("race_id")
    return pd.Series(first[column].to_numpy(), index=first["race_id"].to_numpy())


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def test_the_spec_freezes_at_most_four_configs(tmp_path):
    anchor = gs.anchor_spec()
    names = ["c1", "c2", "c3", "c4", "c5"]
    assert gc.MAX_CONFIGS == 4
    for n in range(1, 5):
        configs = {k: {"num_leaves": 3 + 4 * i, "num_threads": 1} for i, k in enumerate(names[:n])}
        spec = gc.build_spec(anchor, configs=configs, rounds_grid=[0, 5], native_nan="c1")
        assert spec["configs"] == configs and list(spec["configs"]) == names[:n]
        assert len(spec["members"]) == n + 1  # the native-NaN twin is one more counted variant
        assert spec["variants"] == (n + 1) * len(anchor["decisions"])
        registry = gs.registry(tmp_path / f"n{n}")
        registry.freeze_family(gc.FAMILY_ID, spec)
        assert registry.frozen_spec(gc.FAMILY_ID) == spec
    five = {k: {"num_leaves": 7} for k in names}
    for configs in ({}, five):
        with pytest.raises(ValueError):
            gc.build_spec(anchor, configs=configs, rounds_grid=[0, 5], native_nan="c1")


@pytest.mark.parametrize(
    "decisions, quarters, embargo",
    [(["BET", "T-3"], ["2021Q1", "2021Q2"], 7), (["BET"], ["2021Q2"], 9)],
)
def test_the_spec_takes_the_anchors_decisions_quarters_eligibility_and_folds(
    tmp_path, decisions, quarters, embargo
):
    anchor = gs.anchor_spec(decisions, quarters, embargo)
    spec = gc.build_spec(anchor, configs=CONFIGS, rounds_grid=[12, 0, 4], native_nan="leaves15")
    assert json.loads(json.dumps(spec)) == spec
    assert spec["family_id"] == gc.FAMILY_ID != wr.FAMILY_ID
    assert spec["ticket"] == gc.TICKET == 1306
    for key in SAME_AS_ANCHOR:
        assert spec[key] == anchor[key], key
    anchor_hash = gs.registry(tmp_path).freeze_family(wr.FAMILY_ID, anchor)
    assert spec["anchor"]["family_id"] == wr.FAMILY_ID
    assert spec["anchor"]["spec_hash"] == anchor_hash
    assert spec["anchor"]["model"] == wr.MAIN_MODEL
    members = spec["members"]
    assert [m["config"] for m in members] == [*CONFIGS, "leaves15"]
    assert [bool(m["native_nan"]) for m in members] == [False] * len(CONFIGS) + [True]
    assert len(set(_names(spec))) == len(members)
    assert sorted(spec["rounds_grid"]) == [0, 4, 12]
    assert spec["variants"] == (len(CONFIGS) + 1) * len(decisions)


def test_the_spec_refuses_an_unknown_native_nan_config_and_an_empty_or_negative_grid():
    anchor = gs.anchor_spec()
    with pytest.raises(ValueError):
        gc.build_spec(anchor, configs=CONFIGS, rounds_grid=ROUNDS, native_nan="absent")
    for grid in ([], [-1, 4]):
        with pytest.raises(ValueError):
            gc.build_spec(anchor, configs=CONFIGS, rounds_grid=grid, native_nan=NATIVE)


def test_scoring_refuses_an_unfrozen_spec_or_anchor_before_anything_is_read_or_written(
    world, tmp_path
):
    anchor = gs.anchor_spec()
    spec = _spec(anchor)
    frames = {d: world[d].copy() for d in DECISIONS}

    def refused(registry, scored=spec):
        with pytest.raises(gc.SpecNotFrozen):
            gc.score_study(frames, spec=scored, registry=registry, git_sha=GIT)

    nothing = gs.registry(tmp_path / "nothing")
    refused(nothing)
    no_anchor = gs.registry(tmp_path / "no-anchor")
    no_anchor.freeze_family(gc.FAMILY_ID, spec)
    refused(no_anchor)
    other_anchor = gs.registry(tmp_path / "other-anchor")
    other_anchor.freeze_family(wr.FAMILY_ID, gs.anchor_spec(quarters=["2021Q1"]))
    other_anchor.freeze_family(gc.FAMILY_ID, spec)
    refused(other_anchor)
    changed = gs.registry(tmp_path / "changed")
    changed.freeze_family(wr.FAMILY_ID, anchor)
    changed.freeze_family(gc.FAMILY_ID, spec)
    refused(changed, _spec(anchor, rounds_grid=[0, 4]))
    for registry in (nothing, no_anchor, other_anchor, changed):
        assert registry.records() == []
    assert not (tmp_path / "data" / "features").exists()  # no anchor read, no fold exported


# ---------------------------------------------------------------------------------------------
# Pure pieces: the anchor's artifacts, the paired log loss, calibration, selection
# ---------------------------------------------------------------------------------------------


def _refuse(*args, **kwargs):
    raise AssertionError("the anchor is read from its exported out-of-fold predictions only")


def test_the_anchor_comparison_reads_only_the_out_of_fold_artifacts(world, tmp_path, monkeypatch):
    """Beside each frozen quarter's export sit an unreadable fitted model, another model's
    predictions, another family version's export and an unfrozen quarter's corrupt file; the
    ridge cannot be loaded or refitted. The reader returns exactly the export as written."""
    anchor = gs.anchor_spec()
    anchor_hash = gs.frozen_hash(wr.FAMILY_ID, anchor)
    spec = _spec(anchor)
    data = tmp_path / "data"
    written = gs.write_anchor(data, anchor, anchor_hash, world, gs.weak_anchor_p)
    monkeypatch.setattr(wr, "fit_win_model", _refuse)
    monkeypatch.setattr(wr, "score_study", _refuse)
    monkeypatch.setattr(wr.WinModel, "load", _refuse)
    for decision in DECISIONS:
        got = gc.anchor_predictions(spec, decision).set_index(KEYS)
        want = written[written["decision"] == decision].set_index(KEYS)
        assert got.index.is_unique
        assert set(got.index) == set(want.index), decision
        got = got.loc[want.index]
        np.testing.assert_allclose(got["p"].to_numpy(float), want["p"].to_numpy(float), **STRICT)
        assert (got["quarter"].to_numpy() == want["quarter"].to_numpy()).all()

    missing = gs.anchor_root(data, "T-3", anchor_hash) / "2021Q2"
    (missing / f"{wr.MAIN_MODEL}-predictions.parquet").unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="2021Q2"):
        gc.anchor_predictions(spec, "T-3")


def _toy_rows() -> pd.DataFrame:
    races = [  # race, quarter, meeting, field, winners
        ("r1", "2021Q1", "m1", 3, [1]),
        ("r2", "2021Q1", "m1", 4, [0, 2]),  # a dead heat
        ("r3", "2021Q1", "m2", 3, [0]),
        ("r4", "2021Q1", "m2", 3, [2]),
        ("r5", "2021Q2", "m3", 4, [3]),
        ("r6", "2021Q2", "m4", 3, [1]),
        ("r7", "2021Q2", "m4", 5, [4]),
    ]
    out = []
    for race, quarter, meeting, field, winners in races:
        day = pd.Timestamp("2021-02-06" if quarter == "2021Q1" else "2021-05-08")
        for k in range(field):
            out.append(
                {
                    "race_id": race,
                    "horse_id": f"{race}-h{k}",
                    "race_date": day,
                    "meeting_id": meeting,
                    "quarter": quarter,
                    "won": k in winners,
                }
            )
    return pd.DataFrame(out)


def test_paired_log_loss_is_per_race_by_runner_with_meeting_clustered_bounds():
    spec = _spec()
    rows = _toy_rows()
    race = rows["race_id"].to_numpy()
    member = gs.race_softmax(np.random.default_rng(1).normal(size=len(rows)), race)
    anchor_p = gs.race_softmax(np.random.default_rng(2).normal(size=len(rows)), race)
    gain = synth.winner_loss(race, rows["won"], anchor_p) - synth.winner_loss(
        race, rows["won"], member
    )
    meeting = _race_table(rows, "meeting_id")
    quarter = _race_table(rows, "quarter")
    anchor = pd.DataFrame({"race_id": race, "horse_id": rows["horse_id"], "p": anchor_p})

    table = gc.paired_log_loss(rows, member, anchor, spec=spec).set_index("period")
    assert list(table.index) == PERIODS
    for period in PERIODS:
        sub = gain if period == "all" else gain[(quarter.reindex(gain.index) == period).to_numpy()]
        iv = paired_bootstrap(sub, meeting, **gs.BOOT)
        row = table.loc[period]
        assert row["races"] == len(sub)
        assert row["meetings"] == meeting.reindex(sub.index).nunique()
        assert row["gain"] == pytest.approx(float(sub.mean()), rel=1e-12, abs=1e-12)
        assert row["lo"] == pytest.approx(iv.lo, rel=1e-12, abs=1e-12)
        assert row["hi"] == pytest.approx(iv.hi, rel=1e-12, abs=1e-12)

    # joined by runner: any order, and another race's rows change nothing
    extra = pd.DataFrame({"race_id": ["r9", "r9"], "horse_id": ["r9-h0", "r9-h1"], "p": [0.5, 0.5]})
    shuffled = pd.concat([anchor, extra]).sample(frac=1.0, random_state=3)
    again = gc.paired_log_loss(rows, member, shuffled, spec=spec).set_index("period")
    for column in ("races", "gain", "lo", "hi"):
        np.testing.assert_allclose(
            again.loc[PERIODS, column].to_numpy(float), table[column].to_numpy(float), **STRICT
        )
    # a scored runner the anchor did not predict is an error, never a silent gap
    with pytest.raises(ValueError):
        gc.paired_log_loss(rows, member, anchor[anchor["horse_id"] != "r3-h1"], spec=spec)


def test_calibration_counts_each_odds_band_with_its_edge_inside():
    rows = pd.DataFrame(
        {
            "race_id": ["A", "A", "A", "B", "B", "B"],
            "horse_id": ["A1", "A2", "A3", "B1", "B2", "B3"],
            "odds_d": [3.0, 3.1, 31.0, 2.0, 10.0, 30.0],
            "won": [False, True, False, True, True, False],  # B is a dead heat
        }
    )
    p = np.array([0.5, 0.4, 0.1, 0.6, 0.3, 0.1])
    table = gc.calibration_by_band(rows, p, edges=[3.0, 10.0, 30.0])
    assert [int(b) for b in table["band"]] == [0, 1, 2, 3]
    assert [int(n) for n in table["runners"]] == [2, 2, 1, 1]
    np.testing.assert_allclose(table["expected"].to_numpy(float), [1.1, 0.7, 0.1, 0.1], **STRICT)
    np.testing.assert_allclose(table["observed"].to_numpy(float), [0.5, 1.5, 0.0, 0.0], **STRICT)


SELECTION = [  # BET "all" (gain, lo) per member in spec order A, B, C, twin; chosen; wins
    pytest.param(
        [(0.010, 0.006), (0.012, 0.008), (0.011, 0.007), (0.009, 0.004)],
        0,
        True,
        id="the simplest within the best's bound",
    ),
    pytest.param(
        [(0.004, 0.001), (0.012, 0.008), (0.011, 0.009), (0.002, -0.001)],
        1,
        True,
        id="the simpler of two within the bound",
    ),
    pytest.param(
        [(0.002, -0.001), (0.003, 0.000), (0.015, 0.010), (0.001, -0.002)],
        2,
        True,
        id="only the best within its bound",
    ),
    pytest.param(
        [(0.003, 0.001), (NAN, NAN), (0.006, 0.004), (0.020, 0.012)],
        3,
        True,
        id="a failed member skipped, the twin best",
    ),
    pytest.param(
        [(-0.010, -0.015), (-0.002, -0.004), (-0.005, -0.008), (-0.003, -0.006)],
        1,
        False,
        id="every member worse than the anchor",
    ),
    pytest.param(
        [(0.001, -0.002), (0.002, -0.001), (NAN, NAN), (NAN, NAN)],
        0,
        False,
        id="better on average, not beyond the bound",
    ),
    pytest.param([(NAN, NAN)] * 4, None, False, id="nothing scored"),
]


@pytest.mark.parametrize("bet_all, chosen, wins", SELECTION)
def test_the_selection_is_the_lowest_paired_log_loss_then_the_simplest_within_its_bound(
    bet_all, chosen, wins
):
    """Decoy rows (T-3's overall and BET's per-quarter comparison) favour another member: the
    frozen rule reads BET's overall rows only."""
    configs = {"A": {"num_leaves": 3}, "B": {"num_leaves": 7}, "C": {"num_leaves": 15}}
    spec = _spec(configs=configs, native_nan="A")
    names = _names(spec)
    assert names[:3] == ["A", "B", "C"] and len(names) == 4
    decoy = names[0 if chosen is None else (chosen + 1) % 4]
    rows = []
    for name, (gain, lo) in zip(names, bet_all, strict=True):
        hi = gain + (gain - lo)
        rows.append(
            {"member": name, "decision": "BET", "period": "all", "races": 100, "meetings": 20}
            | {"gain": gain, "lo": lo, "hi": hi}
        )
        good = name == decoy
        for decision, period in (("T-3", "all"), ("BET", "2021Q1")):
            rows.append(
                {"member": name, "decision": decision, "period": period, "races": 50}
                | {"meetings": 10, "gain": 0.9 if good else -0.9}
                | {"lo": 0.8 if good else -1.0, "hi": 1.0 if good else -0.8}
            )
    got = gc.select(pd.DataFrame(rows), spec)
    assert got.member == (None if chosen is None else names[chosen])
    assert bool(got.wins) is wins


def _by_hand(rows: pd.DataFrame, p: np.ndarray, factor: float = 1.0):
    """The frozen rule and settlement by hand: 100 where factor x p x odds_d >= 1; a non-starter
    refunded, a winner paid stake / 100 x its own dividend, else 0."""
    odds = rows["odds_d"].to_numpy(dtype=float)
    stake = np.where(factor * np.asarray(p, dtype=float) * odds >= 1.0, 100.0, 0.0)
    starter = rows["starter"].to_numpy(dtype=bool)
    won = rows["won"].to_numpy(dtype=bool)
    dividend = rows["win_dividend"].to_numpy(dtype=float)
    paid = np.where(won, stake / 100.0 * np.nan_to_num(dividend), 0.0)
    return stake, np.where(stake > 0, np.where(starter, paid, stake), 0.0)


def _same_summary(row, want: dict) -> None:
    for key in SUMMARY:
        assert float(row[key]) == pytest.approx(
            float(want[key]), rel=1e-12, abs=1e-12, nan_ok=True
        ), key


def _masks(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    label = rows["quarter"].to_numpy()
    return {"all": np.ones(len(rows), dtype=bool), **{q: label == q for q in QUARTERS}}


def test_the_money_row_reuses_1294s_settlement_unchanged(world, monkeypatch):
    spec = _spec()
    rows = gs.scored_rows(world["BET"]).reset_index(drop=True)
    signal = np.nan_to_num(rows["x_signal"].to_numpy(dtype=float))
    p = gs.race_softmax(np.log(gs.market_q(rows)) + 0.8 * signal, rows["race_id"].to_numpy())
    stake, received = _by_hand(rows, p)
    bet = stake > 0
    assert bet.sum() > 20 and received.sum() > 0
    assert (bet & ~rows["starter"].to_numpy(dtype=bool)).any()  # a refund among the bets

    money = gc.money_row(rows, p, spec=spec)
    bets = money.bets.set_index(KEYS)
    want = _index(rows[bet])
    assert bets.index.is_unique and set(bets.index) == set(want)
    bets = bets.loc[want]
    np.testing.assert_allclose(bets["stake"].to_numpy(float), 100.0)
    np.testing.assert_allclose(bets["received"].to_numpy(float), received[bet], **STRICT)
    np.testing.assert_allclose(bets["odds"].to_numpy(float), rows["odds_d"][bet], **STRICT)
    returns = money.returns.set_index("period")
    for period, mask in _masks(rows).items():
        _same_summary(returns.loc[period], wr.summarise(rows[mask], stake[mask], **gs.BOOT))
    nulls = money.nulls
    for seed in gs.NULL_SEEDS:
        matched = wr.matched_stakes(rows, stake, price=wr.BOARD, edges=gs.EDGES, seed=seed)
        row = nulls[
            (nulls["null"] == wr.MATCHED) & (nulls["seed"] == seed) & (nulls["period"] == "all")
        ]
        assert len(row) == 1, seed
        _same_summary(row.iloc[0], wr.summarise(rows, matched, **gs.BOOT))
    cash = nulls[(nulls["null"] == wr.CASH) & (nulls["period"] == "all")]
    assert len(cash) == 1 and float(cash.iloc[0]["return_per_100"]) == 100.0

    # #1294's rule and settlement are read at run time: change them there and the row follows
    real_stakes, real_receipts = wr.stakes, wr.receipts
    monkeypatch.setattr(wr, "stakes", lambda p, odds: real_stakes(2.0 * np.asarray(p), odds))
    monkeypatch.setattr(wr, "receipts", lambda frame, stake: 2.0 * real_receipts(frame, stake))
    again = gc.money_row(rows, p, spec=spec)
    stake2, received2 = _by_hand(rows, p, factor=2.0)
    bet2 = stake2 > 0
    assert bet2.sum() > bet.sum()
    got = again.bets.set_index(KEYS)
    assert set(got.index) == set(_index(rows[bet2]))
    got = got.loc[_index(rows[bet2])]
    np.testing.assert_allclose(got["received"].to_numpy(float), 2.0 * received2[bet2], **STRICT)
    total = again.returns.set_index("period").loc["all"]
    assert float(total["staked"]) == pytest.approx(stake2.sum())
    assert float(total["received"]) == pytest.approx(2.0 * received2.sum())


# ---------------------------------------------------------------------------------------------
# One fold: the rounds
# ---------------------------------------------------------------------------------------------


def _poisoned(test: pd.DataFrame) -> pd.DataFrame:
    """The outer test rows with each race's win moved to the runner the planted signal likes
    least, and their other features shifted."""
    out = test.reset_index(drop=True)
    race = out["race_id"].to_numpy()
    least = pd.Series(out["x_signal"].fillna(np.inf).to_numpy(float)).groupby(race).idxmin()
    won = np.zeros(len(out), dtype=bool)
    won[least.to_numpy()] = True
    return out.assign(
        won=won,
        win_dividend=np.where(won, 500.0, np.nan),
        x_noise=out["x_noise"] + 5.0,
        late_move=-out["late_move"],
    )


def test_rounds_are_chosen_without_the_outer_test_rows(world):
    """The rounds, the inner losses and the refit come from the training rows alone: test rows
    whose outcomes punish every tree (a pick that looked at them would keep the market) and whose
    features are shifted change none of them."""
    spec = _spec()
    frame = world["BET"]
    train = gs.training_rows(frame, "2021Q1").reset_index(drop=True)
    test = gs.scored_rows(frame, ["2021Q1"]).reset_index(drop=True)
    poisoned = _poisoned(test)

    a = gc.fit_fold(train.copy(), test.copy(), spec=spec, member=NATIVE, decision="BET")
    b = gc.fit_fold(train.copy(), poisoned.copy(), spec=spec, member=NATIVE, decision="BET")

    assert set(a.cv_loss) == set(ROUNDS)
    assert a.rounds in ROUNDS and a.rounds > 0  # the planted signal: some trees beat the market
    assert a.cv_loss[a.rounds] == min(a.cv_loss.values())
    assert b.rounds == a.rounds
    for r in ROUNDS:
        assert b.cv_loss[r] == pytest.approx(a.cv_loss[r], rel=1e-12)
    assert a.model.rounds == a.rounds  # refitted at exactly the chosen count
    np.testing.assert_allclose(np.asarray(a.model.predict(test).p), a.p, **STRICT)
    np.testing.assert_allclose(np.asarray(b.model.predict(test).p), a.p, **STRICT)

    race = poisoned["race_id"].to_numpy()
    trees = synth.winner_loss(race, poisoned["won"], b.model.predict(poisoned).p)
    market = synth.winner_loss(race, poisoned["won"], gs.market_q(poisoned))
    assert trees.mean() > market.mean()


# ---------------------------------------------------------------------------------------------
# The study on a synthetic world
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Run:
    frames: dict
    spec: dict
    spec_hash: str
    registry: Registry
    result: object
    data: Path
    anchor: pd.DataFrame


def _score(frames: dict, anchor: dict, spec: dict, root: Path, make_p) -> Run:
    registry = gs.registry(root)
    anchor_hash = registry.freeze_family(wr.FAMILY_ID, anchor)
    data = root / "data"
    written = gs.write_anchor(data, anchor, anchor_hash, frames, make_p)
    spec_hash = registry.freeze_family(gc.FAMILY_ID, spec)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data))
        mp.setattr(wr, "fit_win_model", _refuse)
        mp.setattr(wr, "score_study", _refuse)
        mp.setattr(wr.WinModel, "load", _refuse)
        result = gc.score_study(
            {d: frames[d].copy() for d in anchor["decisions"]},
            spec=spec,
            registry=registry,
            git_sha=GIT,
            sources=("jravan",),
            data_builds=dict(BUILDS),
        )
    return Run(frames, spec, spec_hash, registry, result, data, written)


@pytest.fixture(scope="module")
def base(world, tmp_path_factory):
    anchor = gs.anchor_spec()
    return _score(world, anchor, _spec(anchor), tmp_path_factory.mktemp("base"), gs.weak_anchor_p)


def _pred(run: Run, member: str, decision: str, quarter: str | None = None) -> pd.DataFrame:
    pred = run.result.predictions
    sub = pred[(pred["member"] == member) & (pred["decision"] == decision)]
    if quarter is not None:
        sub = sub[sub["quarter"] == quarter]
    return sub.set_index(KEYS)


def test_every_working_member_predicts_exactly_the_scored_runners_at_each_decision(base):
    working = _working(base.spec)
    assert set(base.result.predictions["member"]) == set(working)  # the broken config: none
    for decision in DECISIONS:
        rows = gs.scored_rows(base.frames[decision])
        idx = _index(rows)
        race = rows["race_id"].to_numpy()
        ln_q = np.log(gs.market_q(rows))
        for member in working:
            sub = _pred(base, member, decision)
            assert sub.index.is_unique and set(sub.index) == set(idx), (member, decision)
            sub = sub.loc[idx]
            assert (sub["quarter"].to_numpy() == rows["quarter"].to_numpy()).all()
            p, f, u = (sub[c].to_numpy(dtype=float) for c in ("p", "f", "u"))
            np.testing.assert_allclose(pd.Series(p).groupby(race).sum(), 1.0, **STRICT)
            np.testing.assert_allclose(pd.Series(f).groupby(race).sum(), 0.0, atol=1e-9)
            np.testing.assert_allclose(u, ln_q + f, **STRICT)
            np.testing.assert_allclose(p, gs.race_softmax(u, race), **STRICT)
        twin = _pred(base, _twin(base.spec), decision).loc[idx, "p"].to_numpy(float)
        filled = _pred(base, NATIVE, decision).loc[idx, "p"].to_numpy(float)
        assert np.abs(twin - filled).max() > 1e-6  # native NaN is a variant, not a copy


def test_each_fold_trains_only_before_its_cutoff_at_a_count_from_the_grid(base):
    fits = base.result.fits
    for member in _working(base.spec):
        for decision in DECISIONS:
            for quarter in QUARTERS:
                row = fits[
                    (fits["member"] == member)
                    & (fits["decision"] == decision)
                    & (fits["quarter"] == quarter)
                ]
                assert len(row) == 1, (member, decision, quarter)
                assert int(row["rounds"].iloc[0]) in ROUNDS
                last = pd.Timestamp(row["last_train_day"].iloc[0]).date()
                cutoff = _quarter_start(quarter) - timedelta(days=gs.EMBARGO)
                assert cutoff - timedelta(days=30) < last <= cutoff


def test_paired_log_loss_against_the_anchor_per_quarter_and_overall(base):
    """By hand from the anchor as written and the members' predictions; the anchor lacks the
    planted signal, so every working member beats it at BET."""
    table = base.result.comparison
    for decision in DECISIONS:
        rows = gs.scored_rows(base.frames[decision])
        idx = _index(rows)
        race = rows["race_id"].to_numpy()
        anchor = base.anchor[base.anchor["decision"] == decision].set_index(KEYS).loc[idx]
        anchor_loss = synth.winner_loss(race, rows["won"], anchor["p"].to_numpy(float))
        meeting = _race_table(rows, "meeting_id")
        quarter = _race_table(rows, "quarter")
        for member in _working(base.spec):
            p = _pred(base, member, decision).loc[idx, "p"].to_numpy(float)
            gain = anchor_loss - synth.winner_loss(race, rows["won"], p)
            for period in PERIODS:
                sub = gain if period == "all" else gain[(quarter[gain.index] == period).to_numpy()]
                row = table[
                    (table["member"] == member)
                    & (table["decision"] == decision)
                    & (table["period"] == period)
                ]
                assert len(row) == 1, (member, decision, period)
                row = row.iloc[0]
                assert row["races"] == len(sub)
                assert row["meetings"] == meeting[sub.index].nunique()
                assert row["gain"] == pytest.approx(float(sub.mean()), rel=1e-9, abs=1e-12)
                assert row["lo"] <= row["gain"] <= row["hi"]
            if decision == "BET":
                overall = table[
                    (table["member"] == member)
                    & (table["decision"] == "BET")
                    & (table["period"] == "all")
                ]
                assert overall["lo"].iloc[0] > 0, member


def test_calibration_by_odds_band_for_each_member_and_the_anchor(base):
    table = base.result.calibration
    for decision in DECISIONS:
        rows = gs.scored_rows(base.frames[decision])
        races = rows["race_id"].nunique()
        for member in [*_working(base.spec), gc.ANCHOR]:
            sub = table[(table["member"] == member) & (table["decision"] == decision)]
            assert int(sub["runners"].sum()) == len(rows), (member, decision)
            assert float(sub["expected"].sum()) == pytest.approx(races, rel=1e-9)
            assert float(sub["observed"].sum()) == pytest.approx(races, rel=1e-9)
        anchor = base.anchor[base.anchor["decision"] == decision].set_index(KEYS).loc[_index(rows)]
        odds = rows["odds_d"].to_numpy(float)
        band = sum((odds > e).astype(int) for e in gs.EDGES)
        want = pd.Series(anchor["p"].to_numpy(float)).groupby(band).sum()
        got = table[(table["member"] == gc.ANCHOR) & (table["decision"] == decision)]
        got = got.set_index(got["band"].astype(int))["expected"]
        assert list(got.index) == list(want.index)
        np.testing.assert_allclose(got.to_numpy(float), want.to_numpy(float), **STRICT)


def test_the_study_chooses_by_the_frozen_rule_and_the_choice_beats_the_anchor(base):
    bet_all = base.result.comparison
    bet_all = bet_all[(bet_all["decision"] == "BET") & (bet_all["period"] == "all")]
    bet_all = bet_all.set_index("member")
    finite = [
        m for m in _names(base.spec) if m in bet_all.index and np.isfinite(bet_all.loc[m, "gain"])
    ]
    assert "broken" not in finite and set(finite) == set(_working(base.spec))
    best = max(finite, key=lambda m: bet_all.loc[m, "gain"])
    within = [m for m in finite if bet_all.loc[m, "gain"] >= bet_all.loc[best, "lo"]]
    assert base.result.selection.member == within[0]
    assert bool(base.result.selection.wins) is True


def test_the_winning_member_is_one_more_row_of_1294s_money_protocol_at_the_board(base):
    selection, money = base.result.selection, base.result.money
    assert money is not None
    rows = gs.scored_rows(base.frames["BET"]).reset_index(drop=True)
    p = _pred(base, selection.member, "BET").loc[_index(rows), "p"].to_numpy(float)
    stake, received = _by_hand(rows, p)
    bet = stake > 0
    assert bet.any()
    bets = money.bets.set_index(KEYS)
    assert bets.index.is_unique and set(bets.index) == set(_index(rows[bet]))
    np.testing.assert_allclose(
        bets.loc[_index(rows[bet]), "received"].to_numpy(float), received[bet], **STRICT
    )
    returns = money.returns.set_index("period")
    for period, mask in _masks(rows).items():
        want = wr.summarise(rows[mask], stake[mask], **gs.BOOT)
        row = returns.loc[period]
        for key in ("n_bets", "staked", "received", "return_per_100"):
            assert float(row[key]) == pytest.approx(float(want[key]), nan_ok=True), (period, key)
        if want["n_bets"]:
            assert row["lo"] <= row["return_per_100"] <= row["hi"]
    nulls = money.nulls
    for period in PERIODS:
        for seed in gs.NULL_SEEDS:
            row = nulls[
                (nulls["null"] == wr.MATCHED)
                & (nulls["seed"] == seed)
                & (nulls["period"] == period)
            ]
            assert len(row) == 1, (period, seed)
            assert int(row["n_bets"].iloc[0]) == int(returns.loc[period, "n_bets"])
        cash = nulls[(nulls["null"] == wr.CASH) & (nulls["period"] == period)]
        assert len(cash) == 1 and float(cash["return_per_100"].iloc[0]) == 100.0


def test_the_chosen_members_folds_are_exported_in_1294s_layout_and_reload(base):
    chosen = base.result.selection.member
    arts, fits = base.result.artifacts, base.result.fits
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(base.data))
        roots = {d: Path(gc.model_dir(d)).resolve() for d in DECISIONS}
    models = (base.data / "features" / "japan" / "models").resolve()
    for decision in DECISIONS:
        assert models in roots[decision].parents and roots[decision].name == decision
        rows = gs.scored_rows(base.frames[decision])
        for quarter in QUARTERS:
            row = arts[
                (arts["member"] == chosen)
                & (arts["decision"] == decision)
                & (arts["quarter"] == quarter)
            ]
            assert len(row) == 1, (decision, quarter)
            folder = roots[decision] / f"{gc.FAMILY_ID}-{base.spec_hash[:16]}" / quarter
            path = Path(row["path"].iloc[0]).resolve()
            exported = Path(row["predictions_path"].iloc[0]).resolve()
            assert path == folder / f"{chosen}.json"
            assert exported == folder / f"{chosen}-predictions.parquet"

            sub = rows[rows["quarter"] == quarter]
            idx = _index(sub)
            want = _pred(base, chosen, decision, quarter).loc[idx]
            table = pd.read_parquet(exported)
            assert {"race_id", "horse_id", "p", "f", "u"} <= set(table.columns)
            table = table.set_index(KEYS)
            assert set(table.index) == set(idx)
            table = table.loc[idx]
            loaded = gc.ChallengerModel.load(path)
            fit = fits[
                (fits["member"] == chosen)
                & (fits["decision"] == decision)
                & (fits["quarter"] == quarter)
            ]
            assert loaded.rounds == int(fit["rounds"].iloc[0])
            got = loaded.predict(sub)
            for column in ("p", "f", "u"):
                expected = want[column].to_numpy(dtype=float)
                actual = np.asarray(getattr(got, column), dtype=float)
                np.testing.assert_allclose(actual, expected, err_msg=column, **STRICT)
                np.testing.assert_allclose(
                    table[column].to_numpy(dtype=float), expected, err_msg=column, **STRICT
                )


def _split_records(registry: Registry):
    records = registry.records(gc.FAMILY_ID)
    money = [r for r in records if r.params.get("price") == wr.BOARD]
    members = [r for r in records if r.params.get("price") != wr.BOARD]
    return members, money


def _development(record, metric: str):
    found = [m for m in record.metrics if m.fold == "development" and m.metric == metric]
    assert len(found) == 1, (record.variant, metric)
    return found[0]


def test_one_record_per_member_and_decision_failures_included_and_the_variant_count(base):
    members, money = _split_records(base.registry)
    want = sorted((m, d) for m in _names(base.spec) for d in DECISIONS)
    assert sorted((r.params["member"], r.params["decision"]) for r in members) == want
    comparison = base.result.comparison
    for record in members:
        assert record.ticket == 1306 and record.holdout_open is None
        if record.params["member"] == "broken":
            assert record.status == "failed"
            assert (record.notes or {}).get("error")
            continue
        assert record.status == "scored"
        metric = _development(record, "ll_gain_vs_anchor")
        row = comparison[
            (comparison["member"] == record.params["member"])
            & (comparison["decision"] == record.params["decision"])
            & (comparison["period"] == "all")
        ].iloc[0]
        assert metric.value == pytest.approx(float(row["gain"]))
        assert metric.n == int(row["races"])

    selection = base.result.selection
    assert len(money) == 1
    (record,) = money
    params = record.params
    assert (params["member"], params["decision"]) == (selection.member, "BET")
    assert (params["price"], params["rule"]) == (wr.BOARD, wr.RULE)
    assert record.status == "scored"
    total = base.result.money.returns.set_index("period").loc["all"]
    ret = _development(record, "return_per_100")
    assert ret.value == pytest.approx(float(total["return_per_100"]))
    assert ret.n == int(total["n_bets"])
    rows = {r.option_id: r for r in rows_from_registry(base.registry)}
    board = rows[f"{gc.FAMILY_ID}/{record.variant}"]
    assert (board.pool, board.selection, board.n_unit) == ("WIN", "decision_time", "bets")
    assert board.return_per_100 == pytest.approx(float(total["return_per_100"]))

    assert base.spec["variants"] == len(base.spec["members"]) * len(DECISIONS)
    size = base.registry.family_size(gc.FAMILY_ID)
    assert base.result.variant_count == size == base.spec["variants"] + 1


def test_a_challenger_the_anchor_beats_gets_no_money_row(world, tmp_path_factory):
    anchor = gs.anchor_spec(decisions=["BET"], quarters=["2021Q1"])
    spec = _spec(anchor, configs={NATIVE: CONFIGS[NATIVE]}, native_nan=NATIVE)
    run = _score(world, anchor, spec, tmp_path_factory.mktemp("loses"), gs.strong_anchor_p)
    table = run.result.comparison
    overall = table[(table["decision"] == "BET") & (table["period"] == "all")]
    assert len(overall) == 2 and (overall["hi"] < 0).all()  # the oracle anchor wins clearly
    assert run.result.selection.member in _names(spec)
    assert not run.result.selection.wins
    assert run.result.money is None
    members, money = _split_records(run.registry)
    assert money == []
    assert sorted((r.params["member"], r.params["decision"]) for r in members) == sorted(
        (m, "BET") for m in _names(spec)
    )
    size = run.registry.family_size(gc.FAMILY_ID)
    assert run.result.variant_count == size == spec["variants"] == 2
    arts = run.result.artifacts
    assert (arts["member"] == run.result.selection.member).sum() == 1  # its one fold, exported
