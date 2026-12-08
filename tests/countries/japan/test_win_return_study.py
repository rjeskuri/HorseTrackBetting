"""The first Win return study scored on a synthetic world (ticket #1294, epic #1185).

Contract pinned here (`horsetrack.countries.japan.studies.win_return`; the constants, the study
frame and `build_spec` are described in tests/countries/japan/test_win_return.py):

- `score_study(frames, *, spec, registry, git_sha, sources=(), data_builds=None, log=None)
  -> StudyResult`. `frames` maps each of spec's decisions to its study frame (every card runner,
  priced at d or not). Refused with `SpecNotFrozen`, before anything is fitted, recorded or
  written, unless `registry.frozen_spec(FAMILY_ID)` equals spec. Then per decision: the owner's
  eligibility rule of 2026-12-07 (#1292, `missing_values_run.drop_ineligible` on odds_d: (a) fewer
  than two runners priced at d, checked first; (b) no winner among them); per scored quarter
  (spec "quarters") one fold trained on the rows at least `embargo_days` before the quarter's first
  day (MAIN_MODEL from 2003, RECENT_MODEL from 2020-09-26 only, every fill and standardisation
  fitted on the fold's training rows), predicting the quarter's kept races; the frozen rule at each
  price; settlement at the actual dividend; one registry record per variant.
- `StudyResult` (DataFrames; extra columns allowed):
  - `predictions`: one row per model x decision x runner priced at d in a kept race of a scored
    quarter: model, decision, quarter ("YYYYQn"), race_id, horse_id, p; for MAIN_MODEL and
    RECENT_MODEL also f (the race-centred margin over the market), b (the fitted coefficient on
    ln q_d for that row) and u = b ln q_d + f, with p = softmax(u) within the race. MARKET's p is
    q_d; CALIBRATED's is softmax(b ln q_d), one b per fold.
  - `bets`: one row per bet: model, decision, price, quarter, race_id, horse_id, stake, received.
  - `returns`: one row per model x decision x price x period ("all" and each quarter): n_bets,
    staked, received, return_per_100 (NaN without a bet), lo, hi (one-sided meeting bootstrap).
  - `log_loss`: per model x decision x baseline (MARKET, CALIBRATED) x period: races, gain (the
    mean per-race winner log loss of the baseline minus the model's; positive: the model is
    better), lo, hi; at least for MAIN_MODEL and RECENT_MODEL against both baselines.
  - `nulls`: rows with null MATCHED (the market-only bettor of each model x decision x price,
    `matched_stakes` on spec's odds_edges and null_seeds) or CASH (no bet: return_per_100 100),
    with model, decision, price, period, n_bets, return_per_100.
  - `dropped`: one row per decision x dropped race: decision, race_id, quarter, reason
    (`missing_values_run.UNDER_TWO_PRICES` or `WINNER_UNPRICED`) and would_be_stake: for a (b)
    race the yen the betting row's policy (MAIN_MODEL at the board at d) would have staked on its
    priced runners. A dropped race is never predicted into `predictions`, bet or settled.
  - `artifacts`: one row per MAIN_MODEL and RECENT_MODEL x decision x quarter: path (the
    persisted fold model) and predictions_path (a parquet of the fold's per-runner race_id,
    horse_id, p, f, b, u), both under `model_dir(decision)`.
- `model_dir(decision) -> Path`: `<data dir>/features/japan/models/condlogit/<decision>`.
- `WinModel.load(path)`: the persisted fold model, with `.decision`, `.train_end` (its training
  cutoff, a date), `.sources` (the source versions: at least the data_builds handed to
  score_study) and `.predict(frame) -> WinPrediction(p, f, u, b)` on a study frame's priced rows.
- Registry: exactly one record per variant (`variant_keys(spec)`), params naming "model",
  "decision", "price" and "rule", so `registry.family_size(FAMILY_ID) == spec["variants"]`; each
  carries `params["leaderboard"]` (docs/specs/leaderboard.md: pool "WIN", selection
  "decision_time" at the board, "look_ahead" for the ceiling, never playable) and its development
  return_per_100 (value, lo, hi, n in bets) when it bet.

The synthetic world is `win_return_synth`; expected values are recomputed by hand from the input
frames and the result's own predictions (identities, sums), never from the module's helpers.
"""

# Ruff reads the module under test as third-party until it exists, then as first-party; the
# block is written in its final order and I001 is waived so lint passes before and after.
from __future__ import annotations  # noqa: I001

import dataclasses
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval.leaderboard import rows_from_registry
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.missing_values_run import (
    UNDER_TWO_PRICES,
    WINNER_UNPRICED,
)

import win_return_synth as synth

BOOT = {"n_boot": 200, "level": 0.95, "seed": 7}
QUARTERS = ["2021Q1", "2021Q2"]
PERIODS = ["all", *QUARTERS]
DECISIONS = ["BET", "T-3"]
BUILDS = {
    "store_market": "market/BET/2003-2021@synthetic",
    "frame_runs": "long/runs/2003-2021@synthetic",
}
GIT = "0" * 40
KEYS = ["race_id", "horse_id"]
STRICT = {"rtol": 1e-10, "atol": 1e-12}


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def _registry(path: Path) -> Registry:
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def _spec(decisions=tuple(DECISIONS), **change) -> dict:
    args = {
        "families": {"alpha": ["x_signal", "x_noise", "late_move"]},
        "fills": {d: {"alpha": "fold_mean" if d == "BET" else "median"} for d in decisions},
        "late": ["late_move"],
        "decisions": list(decisions),
        "quarters": list(QUARTERS),
        "ridge_grid": [1.0, 100.0],
        "late_grid": [1.0, 100.0],
        "inner_splits": 2,
        "embargo_days": 7,
        "bootstrap": dict(BOOT),
        "odds_edges": [3.0, 10.0, 30.0],
        "null_seeds": [11, 12],
    }
    args.update(change)
    return wr.build_spec(**args)


@dataclasses.dataclass
class Run:
    frames: dict
    spec: dict
    registry: Registry
    result: object
    data: Path


def _score(frames: dict, spec: dict, root: Path) -> Run:
    registry = _registry(root)
    registry.freeze_family(wr.FAMILY_ID, spec)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(root / "data"))
        result = wr.score_study(
            {d: f.copy() for d, f in frames.items()},
            spec=spec,
            registry=registry,
            git_sha=GIT,
            sources=("jravan",),
            data_builds=dict(BUILDS),
        )
    return Run(frames, spec, registry, result, root / "data")


@pytest.fixture(scope="module")
def frames():
    return synth.frames()


@pytest.fixture(scope="module")
def base(frames, tmp_path_factory):
    return _score(frames, _spec(), tmp_path_factory.mktemp("base"))


MODELS = (wr.MAIN_MODEL, wr.RECENT_MODEL, wr.MARKET, wr.CALIBRATED)
FITTED = (wr.MAIN_MODEL, wr.RECENT_MODEL)


def _pred(result, model: str, decision: str, quarter: str | None = None) -> pd.DataFrame:
    pred = result.predictions
    sub = pred[(pred["model"] == model) & (pred["decision"] == decision)]
    if quarter is not None:
        sub = sub[sub["quarter"] == quarter]
    return sub.set_index(KEYS).sort_index()


def _bets(result, model: str, decision: str, price: str) -> pd.DataFrame:
    bets = result.bets
    sub = bets[(bets["model"] == model) & (bets["decision"] == decision) & (bets["price"] == price)]
    return sub.set_index(KEYS).sort_index()


def _keyed(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.set_index(KEYS)


def _scored_rows(frame: pd.DataFrame, quarters=QUARTERS) -> pd.DataFrame:
    """By hand: the runners priced at d of the kept races of the scored quarters."""
    in_q = frame[[synth.quarter_of(d) in quarters for d in frame["race_date"]]]
    kept = synth.kept_races(in_q)
    return in_q[in_q["race_id"].isin(kept) & np.isfinite(in_q["odds_d"].to_numpy(dtype=float))]


def _quarter_start(label: str) -> date:
    return date(int(label[:4]), 3 * (int(label[-1]) - 1) + 1, 1)


# ---------------------------------------------------------------------------------------------
# Refusal and the model directory
# ---------------------------------------------------------------------------------------------


def test_scoring_refuses_an_unfrozen_or_changed_spec_before_anything_is_written(frames, tmp_path):
    registry = _registry(tmp_path)
    spec = _spec()
    with pytest.raises(wr.SpecNotFrozen):
        wr.score_study(frames, spec=spec, registry=registry, git_sha=GIT)
    assert registry.records() == []
    registry.freeze_family(wr.FAMILY_ID, spec)
    with pytest.raises(wr.SpecNotFrozen):
        wr.score_study(frames, spec=_spec(quarters=["2021Q1"]), registry=registry, git_sha=GIT)
    assert registry.records() == []
    assert not (tmp_path / "data" / "features").exists()  # no fold model exported


def test_the_model_directory_is_the_condlogit_folder_of_the_decision_out_of_the_tree(tmp_path):
    for decision in DECISIONS:
        want = tmp_path / "data" / "features" / "japan" / "models" / "condlogit" / decision
        assert Path(wr.model_dir(decision)).resolve() == want.resolve()


# ---------------------------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------------------------


def test_every_model_predicts_exactly_the_kept_races_of_the_scored_quarters(base):
    for decision in DECISIONS:
        rows = _scored_rows(base.frames[decision])
        want = set(zip(rows["race_id"], rows["horse_id"], strict=True))
        quarter = {
            r: synth.quarter_of(d) for r, d in zip(rows["race_id"], rows["race_date"], strict=True)
        }
        for model in MODELS:
            pred = _pred(base.result, model, decision)
            assert set(pred.index) == want, (model, decision)
            labels = pred["quarter"].to_numpy()
            races = pred.index.get_level_values("race_id")
            assert list(labels) == [quarter[r] for r in races]
            p = pred["p"].to_numpy(dtype=float)
            assert np.isfinite(p).all() and (p > 0).all()
            sums = pred["p"].groupby(races).sum().to_numpy()
            np.testing.assert_allclose(sums, 1.0, rtol=1e-9)


def test_the_market_null_is_q_at_d_and_the_calibrated_null_one_slope_on_ln_q_per_fold(base):
    """MARKET's p is the board at d normalised over the priced runners; CALIBRATED's is
    softmax(b ln q_d) with one b per decision x fold: in every race ln p - b ln q is constant."""
    for decision in DECISIONS:
        frame = base.frames[decision]
        q = pd.Series(synth.market_q(frame).to_numpy(), index=pd.MultiIndex.from_frame(frame[KEYS]))
        market = _pred(base.result, wr.MARKET, decision)
        np.testing.assert_allclose(market["p"], q.loc[market.index], rtol=1e-9)
        for quarter in QUARTERS:
            cal = _pred(base.result, wr.CALIBRATED, decision, quarter)
            lnq = np.log(q.loc[cal.index].to_numpy())
            lnp = np.log(cal["p"].to_numpy(dtype=float))
            race = cal.index.get_level_values("race_id")
            dq = lnq - pd.Series(lnq).groupby(race).transform("mean").to_numpy()
            dp = lnp - pd.Series(lnp).groupby(race).transform("mean").to_numpy()
            slope = float((dq * dp).sum() / (dq * dq).sum())
            np.testing.assert_allclose(dp, slope * dq, atol=1e-8, err_msg=f"{decision} {quarter}")


def test_fitted_models_export_p_f_b_and_u_with_u_equal_to_b_ln_q_plus_f(base):
    """The amendment's export: u = b ln q_d + f, f centred within each race, p = softmax(u)."""
    for decision in DECISIONS:
        frame = base.frames[decision]
        q = pd.Series(synth.market_q(frame).to_numpy(), index=pd.MultiIndex.from_frame(frame[KEYS]))
        for model in FITTED:
            pred = _pred(base.result, model, decision)
            race = pred.index.get_level_values("race_id")
            lnq = np.log(q.loc[pred.index].to_numpy())
            f, b, u = (pred[c].to_numpy(dtype=float) for c in ("f", "b", "u"))
            np.testing.assert_allclose(u, b * lnq + f, atol=1e-9)
            np.testing.assert_allclose(pd.Series(f).groupby(race).sum().to_numpy(), 0.0, atol=1e-8)
            e = np.exp(u - pd.Series(u).groupby(race).transform("max").to_numpy())
            p = e / pd.Series(e).groupby(race).transform("sum").to_numpy()
            np.testing.assert_allclose(pred["p"].to_numpy(dtype=float), p, rtol=1e-9)


# ---------------------------------------------------------------------------------------------
# The policy, settlement and returns
# ---------------------------------------------------------------------------------------------


def test_each_variant_bets_100_on_exactly_the_runners_with_p_times_its_price_at_least_one(base):
    """At the board the price is odds_d; the ceiling's own variant alone prices on final_odds."""
    for decision in DECISIONS:
        frame = _keyed(base.frames[decision])
        for model in MODELS:
            pred = _pred(base.result, model, decision)
            for price, column in wr.PRICE_COLUMNS.items():
                odds = frame.loc[pred.index, column].to_numpy(dtype=float)
                edge = pred["p"].to_numpy(dtype=float) * odds
                want = set(pred.index[np.isfinite(edge) & (edge >= 1.0)])
                got = _bets(base.result, model, decision, price)
                assert set(got.index) == want, (model, decision, price)
                assert (got["stake"] == wr.STAKE).all()
    assert len(_bets(base.result, wr.MAIN_MODEL, "BET", wr.BOARD)) > 20


def test_bets_settle_at_the_actual_dividend_and_returns_add_up_per_quarter_and_overall(base):
    """A refund returns the stake, a winner its own dividend (never final odds x 100, even for the
    ceiling), anything else 0; the returns table is those bets summed per period."""
    returns = base.result.returns
    seen = set()
    for decision in DECISIONS:
        frame = _keyed(base.frames[decision])
        for model in MODELS:
            for price in wr.PRICE_COLUMNS:
                bets = _bets(base.result, model, decision, price)
                rows = frame.loc[bets.index]
                stake = bets["stake"].to_numpy(dtype=float)
                want = np.where(
                    ~rows["starter"].to_numpy(dtype=bool),
                    stake,
                    np.where(
                        rows["won"].to_numpy(dtype=bool),
                        stake / 100.0 * rows["win_dividend"].to_numpy(dtype=float),
                        0.0,
                    ),
                )
                np.testing.assert_allclose(bets["received"].to_numpy(dtype=float), want)
                period = np.array([synth.quarter_of(d) for d in rows["race_date"]])
                for label in PERIODS:
                    keep = np.ones(len(bets), bool) if label == "all" else period == label
                    row = returns[
                        (returns["model"] == model)
                        & (returns["decision"] == decision)
                        & (returns["price"] == price)
                        & (returns["period"] == label)
                    ]
                    assert len(row) == 1, (model, decision, price, label)
                    row = row.iloc[0]
                    n, received = int(keep.sum()), float(want[keep].sum())
                    assert row["n_bets"] == n
                    assert row["staked"] == pytest.approx(wr.STAKE * n)
                    assert row["received"] == pytest.approx(received)
                    if n:
                        assert row["return_per_100"] == pytest.approx(100.0 * received / (100 * n))
                        assert row["lo"] <= row["hi"]
                    else:
                        assert np.isnan(row["return_per_100"])
                seen.add((model, decision, price))
    assert seen == {(m, d, p) for m in MODELS for d in DECISIONS for p in wr.PRICE_COLUMNS}


def test_the_matched_bettor_copies_each_variants_volume_and_cash_returns_its_stake(base):
    nulls, returns = base.result.nulls, base.result.returns
    overall = returns[returns["period"] == "all"]
    bet_any = False
    for row in overall.itertuples():
        if row.n_bets == 0:
            continue
        bet_any = True
        matched = nulls[
            (nulls["null"] == wr.MATCHED)
            & (nulls["model"] == row.model)
            & (nulls["decision"] == row.decision)
            & (nulls["price"] == row.price)
            & (nulls["period"] == "all")
        ]
        assert len(matched) >= 1, (row.model, row.decision, row.price)
        assert (matched["n_bets"] == row.n_bets).all()
    assert bet_any
    cash = nulls[nulls["null"] == wr.CASH]
    assert len(cash) >= 1
    assert (cash["return_per_100"] == 100.0).all()


# ---------------------------------------------------------------------------------------------
# Paired log loss
# ---------------------------------------------------------------------------------------------


def test_paired_log_loss_against_both_market_nulls_per_quarter_and_overall(base):
    """The gain is the baseline's per-race winner log loss minus the model's (dead heats averaged),
    by hand from the predictions; the planted x_signal makes the main model beat the raw market."""
    table = base.result.log_loss
    for decision in DECISIONS:
        frame = _keyed(base.frames[decision])
        loss, quarter = {}, {}
        for model in MODELS:
            pred = _pred(base.result, model, decision)
            races = pred.index.get_level_values("race_id")
            loss[model] = synth.winner_loss(races, frame.loc[pred.index, "won"], pred["p"])
            quarter.update(zip(races, pred["quarter"], strict=True))
        for model in FITTED:
            for baseline in (wr.MARKET, wr.CALIBRATED):
                gain = loss[baseline] - loss[model]
                for label in PERIODS:
                    sub = (
                        gain if label == "all" else gain[[quarter[r] == label for r in gain.index]]
                    )
                    row = table[
                        (table["model"] == model)
                        & (table["decision"] == decision)
                        & (table["baseline"] == baseline)
                        & (table["period"] == label)
                    ]
                    assert len(row) == 1, (model, decision, baseline, label)
                    row = row.iloc[0]
                    assert row["races"] == len(sub)
                    assert row["gain"] == pytest.approx(float(sub.mean()), rel=1e-9, abs=1e-12)
                    assert row["lo"] <= row["gain"] <= row["hi"]
    main = table[
        (table["model"] == wr.MAIN_MODEL)
        & (table["decision"] == "BET")
        & (table["baseline"] == wr.MARKET)
        & (table["period"] == "all")
    ].iloc[0]
    assert main["lo"] > 0


# ---------------------------------------------------------------------------------------------
# The registry and the leaderboard
# ---------------------------------------------------------------------------------------------


def _variant(record) -> tuple[str, str, str, str]:
    return tuple(record.params[k] for k in ("model", "decision", "price", "rule"))


def test_one_registry_record_per_variant_and_the_family_size_is_the_frozen_count(base):
    records = base.registry.records(wr.FAMILY_ID)
    assert sorted(_variant(r) for r in records) == sorted(
        tuple(k) for k in wr.variant_keys(base.spec)
    )
    assert base.registry.family_size(wr.FAMILY_ID) == base.spec["variants"]
    assert all(r.ticket == wr.TICKET for r in records)
    assert all(r.status == "scored" for r in records)
    assert all(r.holdout_open is None for r in records)


def test_every_variant_is_a_leaderboard_row_and_the_ceiling_is_never_playable(base):
    rows = {r.option_id: r for r in rows_from_registry(base.registry)}
    assert len(rows) == base.spec["variants"]
    returns = base.result.returns
    measured = 0
    for record in base.registry.records(wr.FAMILY_ID):
        model, decision, price, _ = _variant(record)
        row = rows[f"{wr.FAMILY_ID}/{record.variant}"]
        assert row.variants_searched == base.spec["variants"]
        ret = returns[
            (returns["model"] == model)
            & (returns["decision"] == decision)
            & (returns["price"] == price)
            & (returns["period"] == "all")
        ].iloc[0]
        if ret["n_bets"] == 0:
            continue
        measured += 1
        assert row.pool == "WIN"
        assert row.selection == ("look_ahead" if price == wr.CEILING else "decision_time")
        assert row.return_per_100 == pytest.approx(ret["return_per_100"])
        assert row.ci_lo == pytest.approx(ret["lo"])
        assert row.ci_hi == pytest.approx(ret["hi"])
        assert row.n == ret["n_bets"]
        assert row.n_unit == "bets"
    betting = base.spec["betting_row"]
    main = returns[
        (returns["model"] == betting["model"])
        & (returns["decision"] == betting["decision"])
        & (returns["price"] == betting["price"])
        & (returns["period"] == "all")
    ].iloc[0]
    assert main["n_bets"] > 0 and measured >= 2


# ---------------------------------------------------------------------------------------------
# Eligibility (#1292): dropped races
# ---------------------------------------------------------------------------------------------


def test_dropped_races_are_listed_by_reason_and_b_races_carry_their_unsettled_stake(base):
    """The planted races: (a) under two prices (one priced winner; none priced), (b) an unpriced
    winner with two equal priced runners, p = 1/2 each: at odds 1000 the rule backs both (¥200
    would-be stake), at odds 1.0 neither. None of them is predicted, bet or settled."""
    dropped = base.result.dropped
    for decision in DECISIONS:
        sub = dropped[dropped["decision"] == decision].set_index("race_id")
        assert set(sub.index) == set(synth.UNDER_TWO) | set(synth.UNPRICED_WINNER), decision
        for race, quarter in synth.UNDER_TWO.items():
            assert sub.loc[race, "reason"] == UNDER_TWO_PRICES
            assert sub.loc[race, "quarter"] == quarter
        for race, (quarter, stake) in synth.UNPRICED_WINNER.items():
            assert sub.loc[race, "reason"] == WINNER_UNPRICED
            assert sub.loc[race, "quarter"] == quarter
            assert sub.loc[race, "would_be_stake"] == pytest.approx(stake)
    planted = set(synth.PLANTED)
    assert not planted & set(base.result.bets["race_id"])
    assert not planted & set(base.result.predictions["race_id"])


# ---------------------------------------------------------------------------------------------
# Persistence: a fold's model reloads and reproduces its own predictions
# ---------------------------------------------------------------------------------------------


def test_each_folds_persisted_model_reloads_and_reproduces_its_own_predictions(base):
    arts = base.result.artifacts
    for decision in DECISIONS:
        root = (base.data / "features" / "japan" / "models" / "condlogit" / decision).resolve()
        frame = base.frames[decision]
        for model in FITTED:
            for quarter in QUARTERS:
                row = arts[
                    (arts["model"] == model)
                    & (arts["decision"] == decision)
                    & (arts["quarter"] == quarter)
                ]
                assert len(row) == 1, (model, decision, quarter)
                path = Path(row["path"].iloc[0]).resolve()
                exported_path = Path(row["predictions_path"].iloc[0]).resolve()
                assert root in path.parents and root in exported_path.parents
                loaded = wr.WinModel.load(path)
                assert loaded.decision == decision
                cutoff = _quarter_start(quarter) - timedelta(days=base.spec["embargo_days"])
                train_end = pd.Timestamp(loaded.train_end).date()
                assert cutoff - timedelta(days=30) < train_end <= cutoff
                assert set(BUILDS.items()) <= set(dict(loaded.sources).items())
                rows = _scored_rows(frame, [quarter])
                want = _pred(base.result, model, decision, quarter).loc[
                    pd.MultiIndex.from_frame(rows[KEYS])
                ]
                got = loaded.predict(rows)
                exported = pd.read_parquet(exported_path).set_index(KEYS).loc[want.index]
                for column in ("p", "f", "u", "b"):
                    expected = want[column].to_numpy(dtype=float)
                    actual = np.asarray(getattr(got, column), dtype=float)
                    np.testing.assert_allclose(actual, expected, err_msg=column, **STRICT)
                    np.testing.assert_allclose(
                        exported[column].to_numpy(dtype=float), expected, err_msg=column, **STRICT
                    )


# ---------------------------------------------------------------------------------------------
# Perturbations: what a fold may and may not read
# ---------------------------------------------------------------------------------------------


def _roll_winners(frame: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    """Within each race (planted ones excepted), the win and its dividend move one seat along the
    priced starters among `rows`: every race keeps a priced winner."""
    out = frame.copy()
    able = (
        rows
        & np.isfinite(out["odds_d"].to_numpy(dtype=float))
        & out["starter"].to_numpy(dtype=bool)
        & ~out["race_id"].isin(list(synth.PLANTED)).to_numpy()
    )
    sub = out.loc[able, ["race_id", "won", "win_dividend"]]
    for column in ("won", "win_dividend"):
        rolled = sub.groupby("race_id", sort=False)[column].transform(
            lambda s: pd.Series(np.roll(s.to_numpy(), 1), index=s.index)
        )
        out.loc[able, column] = rolled.to_numpy()
    out["won"] = out["won"].astype(bool)
    return out


def _jiggle(frame: pd.DataFrame, rows: np.ndarray, columns, seed: int) -> pd.DataFrame:
    """`columns` of `rows` moved (features shifted, prices scaled); NaN stays NaN."""
    out = frame.copy()
    rng = np.random.default_rng(seed)
    for column in columns:
        values = out.loc[rows, column].to_numpy(dtype=float)
        noise = rng.normal(0.0, 1.0, len(values))
        if column in ("odds_d", "final_odds"):
            values = values * np.exp(0.3 * noise)
        else:
            values = values + 0.7 * noise
        out.loc[rows, column] = values
    return out


def _assert_same_predictions(old, new, model: str, decision: str, quarter: str) -> None:
    before = _pred(old, model, decision, quarter)
    after = _pred(new, model, decision, quarter)
    assert set(after.index) == set(before.index), (model, decision, quarter)
    columns = ("p", "f", "u", "b") if model in FITTED else ("p",)
    for column in columns:
        np.testing.assert_allclose(
            after.loc[before.index, column].to_numpy(dtype=float),
            before[column].to_numpy(dtype=float),
            err_msg=f"{model} {decision} {quarter} {column}",
            **STRICT,
        )


def _moved(old, new, model: str, decision: str, quarter: str) -> float:
    before = _pred(old, model, decision, quarter)
    after = _pred(new, model, decision, quarter).loc[before.index]
    return float(np.abs(after["p"].to_numpy() - before["p"].to_numpy()).max())


def test_rows_after_a_folds_training_cutoff_never_move_its_predictions(base, tmp_path):
    """Fold 2021Q1 trains on rows on or before 2020-12-25 (its first day less the 7-day embargo).
    After that day every outcome moves (winners change seat, dividends follow, final odds
    rescale) and every row outside the fold's own test window (the embargo gap, 2021Q2) also
    changes its features and board odds. 2021Q1's predictions of every model at every decision
    stay put: no fill, standardisation, ridge or coefficient reads past the cutoff. 2021Q2's fold
    trains on the moved 2021Q1 outcomes, so its predictions must move (the change is real)."""
    cutoff, q1_end = pd.Timestamp("2020-12-25"), pd.Timestamp("2021-03-31")
    moved = {}
    for decision, frame in base.frames.items():
        day = frame["race_date"]
        after = (day > cutoff).to_numpy()
        outside = after & ~((day >= pd.Timestamp("2021-01-01")) & (day <= q1_end)).to_numpy()
        f = _roll_winners(frame, after)
        f = _jiggle(f, after, ["final_odds"], seed=1)
        moved[decision] = _jiggle(f, outside, [*synth.FEATURES, "odds_d"], seed=2)
    run = _score(moved, base.spec, tmp_path)
    for decision in DECISIONS:
        for model in MODELS:
            _assert_same_predictions(base.result, run.result, model, decision, "2021Q1")
    assert _moved(base.result, run.result, wr.MAIN_MODEL, "BET", "2021Q2") > 1e-6


def test_the_challenger_reads_nothing_before_2020_09_26_and_the_main_model_does(base, tmp_path):
    """RECENT_MODEL is fitted from 2020-09-26 only, fills and standardisation included: rows before
    that day (outcomes, features, prices) can change anything but its predictions. MAIN_MODEL
    trains from 2003, so the same change moves its predictions."""
    before = (base.frames["BET"]["race_date"] < pd.Timestamp(synth.LATE_START)).to_numpy()
    moved = {}
    for decision, frame in base.frames.items():
        f = _roll_winners(frame, before)
        moved[decision] = _jiggle(f, before, [*synth.FEATURES, "odds_d", "final_odds"], seed=3)
    run = _score(moved, base.spec, tmp_path)
    for decision in DECISIONS:
        for quarter in QUARTERS:
            _assert_same_predictions(base.result, run.result, wr.RECENT_MODEL, decision, quarter)
        assert _moved(base.result, run.result, wr.MAIN_MODEL, decision, "2021Q1") > 1e-6


def _same_table(old: pd.DataFrame, new: pd.DataFrame, keys: list[str]) -> None:
    pd.testing.assert_frame_equal(
        old.sort_values(keys).reset_index(drop=True),
        new[list(old.columns)].sort_values(keys).reset_index(drop=True),
        check_dtype=False,
    )


def test_final_odds_reach_the_ceiling_variants_and_nothing_else(base, tmp_path):
    """The perfect-foresight ceiling prices on the actual final odds in its own variant only: final
    odds rescaled everywhere leave every prediction, every board bet and its settlement, the board
    returns and the paired log losses unchanged, and move the ceiling's bets."""
    moved = {}
    for decision, frame in base.frames.items():
        moved[decision] = _jiggle(frame, np.ones(len(frame), bool), ["final_odds"], seed=4)
    run = _score(moved, base.spec, tmp_path)
    for decision in DECISIONS:
        for model in MODELS:
            for quarter in QUARTERS:
                _assert_same_predictions(base.result, run.result, model, decision, quarter)
    old, new = base.result, run.result
    bet_keys = ["model", "decision", "price", "race_id", "horse_id"]
    _same_table(
        old.bets[old.bets["price"] == wr.BOARD], new.bets[new.bets["price"] == wr.BOARD], bet_keys
    )
    ret_keys = ["model", "decision", "price", "period"]
    _same_table(
        old.returns[old.returns["price"] == wr.BOARD],
        new.returns[new.returns["price"] == wr.BOARD],
        ret_keys,
    )
    _same_table(old.log_loss, new.log_loss, ["model", "decision", "baseline", "period"])
    ceiling_old = _bets(old, wr.MAIN_MODEL, "BET", wr.CEILING)
    ceiling_new = _bets(new, wr.MAIN_MODEL, "BET", wr.CEILING)
    assert set(ceiling_old.index) != set(ceiling_new.index)


def test_outcomes_never_move_a_stake_or_an_a_exclusion_and_an_unpriced_win_is_reported_unsettled(
    base, tmp_path
):
    """Eligibility from information at d (owner, 2026-12-07): every 2021Q2 winner changes seat (no
    fold trains on 2021Q2) and one backed race R's win goes to its runner unpriced at d; X-A1's win
    goes to an unpriced runner too. Every stake of every variant outside R stays as it was, and the
    (a) exclusions with it (X-A1 stays (a): (a) is checked first). R turns (b): it is dropped,
    never bet or settled, and reported with the stake the policy placed on it when it was kept."""
    frame = base.frames["BET"]
    q2 = np.array([synth.quarter_of(d) == "2021Q2" for d in frame["race_date"]])
    unpriced = ~np.isfinite(frame["odds_d"].to_numpy(dtype=float))
    planted = frame["race_id"].isin(list(synth.PLANTED)).to_numpy()
    staked = _bets(base.result, wr.MAIN_MODEL, "BET", wr.BOARD).groupby(level="race_id")["stake"]
    staked = staked.sum()
    candidates = sorted(set(frame.loc[q2 & unpriced & ~planted, "race_id"]) & set(staked.index))
    assert candidates, "no backed 2021Q2 race with a runner unpriced at d"
    race = candidates[0]

    flipped = {}
    for decision, f in base.frames.items():
        in_r = (f["race_id"] == race).to_numpy()
        g = _roll_winners(f, q2 & ~in_r)
        for target in (race, "X-A1"):
            rows = (g["race_id"] == target).to_numpy()
            winner = np.flatnonzero(rows & unpriced)[0]
            g.loc[rows, "won"] = False
            g.loc[rows, "win_dividend"] = np.nan
            g.iloc[winner, g.columns.get_loc("won")] = True
            g.iloc[winner, g.columns.get_loc("win_dividend")] = 900.0
        flipped[decision] = g
    run = _score(flipped, base.spec, tmp_path)
    old, new = base.result.bets, run.result.bets
    keys = ["model", "decision", "price", "race_id", "horse_id"]
    old_stakes = old[old["race_id"] != race].set_index(keys)["stake"].sort_index()
    new_stakes = new.set_index(keys)["stake"].sort_index()
    pd.testing.assert_series_equal(new_stakes, old_stakes, check_dtype=False)
    assert race not in set(new["race_id"]) | set(run.result.predictions["race_id"])
    received = {
        name: r.result.bets[
            (r.result.bets["model"] == wr.MAIN_MODEL)
            & (r.result.bets["price"] == wr.BOARD)
            & (r.result.bets["quarter"] == "2021Q2")
        ]["received"].sum()
        for name, r in (("old", base), ("new", run))
    }
    assert received["old"] != pytest.approx(received["new"])  # the outcomes reached settlement

    for decision in DECISIONS:
        before = base.result.dropped[base.result.dropped["decision"] == decision]
        after = run.result.dropped[run.result.dropped["decision"] == decision].set_index("race_id")
        a_old = set(before.loc[before["reason"] == UNDER_TWO_PRICES, "race_id"])
        a_new = set(after.index[after["reason"] == UNDER_TWO_PRICES])
        assert a_new == a_old == set(synth.UNDER_TWO)
        b_new = set(after.index[after["reason"] == WINNER_UNPRICED])
        assert b_new == set(synth.UNPRICED_WINNER) | {race}
        assert after.loc[race, "quarter"] == "2021Q2"
    bet_dropped = run.result.dropped
    bet_dropped = bet_dropped[bet_dropped["decision"] == "BET"].set_index("race_id")
    assert bet_dropped.loc[race, "would_be_stake"] == pytest.approx(float(staked[race]))
