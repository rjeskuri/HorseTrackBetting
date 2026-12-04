"""Ticket #1070: separate the forecastable late move from winner information at T-6
(`research/late_innovation.py`, Astra's test 3; epic #1022's shared protocol of #1068-#1073).

Contract pinned here (the coder implements what these tests call), in the new module
``horsetrack.countries.japan.research.late_innovation``:

Constants
- ``ADDITIONS == ("d_hat", "unexpected", "both")``: the N = 3 additions to the incumbent, (a)
  #1050's forecast d_hat of the remaining move as a winner-model feature, (b) the unexpected
  T-11 -> T-6 move, (c) both.
- ``ERA_VARIANTS``: the owner's three era and recency variants (2026-12-01 comment: an era term,
  recency-weighted training rows, the effect x year), three distinct names.
- ``FAMILY``: the family id (a ``japan-`` id); an exception class ``FamilyNotFrozen``.

The rows (the input of everything below): a long DataFrame, one row per race x horse x checkpoint
(11 the watch, 6 the decision; other checkpoints ignored) with race_id, horse_id, meeting_id,
race_date (a ``datetime.date``), checkpoint, p (the frozen incumbent's out-of-fold stack p there),
ln_q_proj (at T-6: #1050's out-of-fold projection ``ln_q_proj_t6v1``, the forecast of ln q_final;
at T-11 the crowd's projected share there), win_odds (the Win board's odds at that checkpoint),
final_odds (the runner's final Win odds, the same on both rows), member_fold (the stack fold of the
row, an ISO date string, so folds sort as strings), won (0/1), win_dividend (yen per 100, NaN for a
loser), starter (True) and the auxiliary forecast's feature columns (``features``, read on the
T-11 row; the same at T-6 here). Every "earlier fold" is a member_fold sorting before the row's.

- ``innovation_table(rows) -> DataFrame``: one row per runner on both boards with race_id,
  horse_id, meeting_id, race_date, member_fold, won, win_dividend, starter, the features and:
  - ``ln_q_board6``: ln of 1/win_odds at T-6 normalised over the race's runners;
  - ``ln_q_proj6``: the T-6 ln_q_proj (#1050's projection, the offset of every stage);
  - ``d_hat`` = ln_q_proj6 - ln_q_board6 (#1050's forecast of the remaining move);
  - ``observed``: ln of the normalised 1/win_odds at T-6 less that at T-11;
  - ``r6`` = ln p6 - ln_q_proj6 (the incumbent's view at T-6);
  - ``ln_q_final``: ln of 1/final_odds normalised over the race's runners;
  - ``d`` = ln_q_final - ln_q_board6, the realised remaining move: a training target and a
    scoring column only, never a decision-time feature.
- ``decision_columns(spec) -> tuple[str, ...]``: every table column a stage or an auxiliary
  forecast may read at T-6. Holds ln_q_proj6, d_hat, r6, unexpected and ``spec.features``; never
  d, ln_q_final, final_odds or any other column naming the final price.
- ``cross_fit_unexpected(table, *, test_fold, features) -> DataFrame``: the unexpected move for one
  outer split: the rows the stage of outer fold ``test_fold`` trains on (``split == "train"``,
  rows of earlier folds; an embargo may drop some) and that fold's rows (``split == "test"``),
  with race_id, horse_id, member_fold, split, observed and unexpected = observed less a forecast
  of it from ``features``. Cross-fitted inside the outer training window: no forecast reads a row
  of ``test_fold`` or a later fold, and a training row's forecast never reads its own race. Every
  test row and every training row outside the first fold has a finite unexpected move.
- ``fit_stage(table, *, addition)``: the conditional-logit stage (``models/meta.fit_meta``'s
  maths) on ``table`` (race_id, won, starter, ln_q_proj6, r6, d_hat, unexpected) with ln_q_proj6
  as the offset (coefficient fixed at 1); ``addition`` "incumbent" or one of ADDITIONS. Returns an
  object whose ``coef`` is a Series on the term names: "r6" always, plus "d_hat" for "d_hat",
  "unexpected" for "unexpected", both for "both".
- ``oof_stage(table, *, addition, features) -> ndarray``: per outer fold (member_fold) the stage
  fitted on that split's training rows (their unexpected move from ``cross_fit_unexpected``)
  predicting that fold's rows: p_stage per ``innovation_table`` row, summing to 1 over a scored
  race, NaN in the first fold and where it cannot predict.
- ``winner_information(table, p) -> float``: winner information beyond the final price, the mean
  per race (races with a finite p for every runner) of ln(p_w / sum_race p) - ln_q_final_w (w the
  winner): the log-loss gain of p at ln q_final.
- ``late_spec(**overrides) -> spec``: the family's spec with (at least) the fields ``family_id``
  (default ``FAMILY``), ``additions`` (default ``ADDITIONS``), ``features``, ``k_grid``,
  ``n_min``, ``n_boot`` and ``seed``. ``counted_variants(spec) == 2 * len(spec.additions) + 3``
  (the N additions, N placebos, the incumbent, one nested selector, one combined C4); the era
  variants are counted separately.
- ``family_spec(spec) -> dict`` (plain JSON, differs with every field above) and
  ``freeze(registry, spec) -> str``.
- ``run(rows, *, spec, registry, out_dir)``: refuses with ``FamilyNotFrozen`` before it reads
  ``rows`` (no record, no file) unless ``spec.family_id`` is frozen with exactly
  ``family_spec(spec)``; drops every holdout day's rows (never opens the holdout); appends one
  record per variant to ``spec.family_id``, a variant that cannot be scored included (a failed
  record, never a missing one); writes the private report through ``write_report`` under
  ``out_dir``. Each record's params carry "role", one of "addition", "placebo", "incumbent",
  "selector", "c4" and "era"; an "addition" or "placebo" record also "addition" (of ADDITIONS);
  an "era" record also "era" (of ERA_VARIANTS) and "base" (the variant it is tested against).
  Winner information and forecast accuracy are separate metrics: every scored addition, placebo
  and incumbent record has one metric "log_loss_gain" (``winner_information`` of its out-of-fold
  p); an addition record also one "forecast_rmse:d" when it uses d_hat (the RMSE of d_hat against
  d over every development runner with both finite) and one "forecast_rmse:observed" when it uses
  the unexpected move; the incumbent has no forecast metric. Returns a result with ``report`` (a
  path), ``pairings`` (DataFrame: variant, against, gain, gain_lo, gain_hi; each addition against
  the incumbent and each era record against its base, with its CI) and ``forecast_accuracy``
  (DataFrame: addition, target ("d" or "observed"), n, rmse, rmse_zero (the no-move forecast's
  RMSE on the same runners); one row per addition x target it uses). Every record is a leaderboard
  row ``<family_id>/<variant>`` (``leaderboard_backfill.legacy_rows``).

All data is synthetic and built here; the registry is a temp file and the data directory a temp
directory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

TAKE = 0.8  # the board's payout rate in the synthetic odds
# Japan's holdout (config/holdout.yaml, from 2026-11-28): asserted with is_holdout_day before use.
LATE_DEV = (date(2026, 10, 3), date(2026, 11, 28), date(2026, 11, 30))
LATE_HOLDOUT = (date(2026, 11, 29), date(2026, 12, 1))
FEATURES = ("f1", "f2")
ROLES = ("addition", "placebo", "incumbent", "selector", "c4", "era")
REALISED = ("d", "ln_q_final", "final_odds")
ADDITION_TERMS = {
    "incumbent": set(),
    "d_hat": {"d_hat"},
    "unexpected": {"unexpected"},
    "both": {"d_hat", "unexpected"},
}


def li():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import late_innovation as module

    return module


# --------------------------------------------------------------------------- reference maths


def log_norm(x) -> np.ndarray:
    """ln of softmax(x): log shares normalised to sum 1."""
    x = np.asarray(x, dtype=float)
    top = x.max()
    return x - top - math.log(float(np.exp(x - top).sum()))


def share(odds) -> np.ndarray:
    """ln of 1/O normalised over the race, from first principles."""
    return log_norm(-np.log(np.asarray(odds, dtype=float)))


def by_key(table: pd.DataFrame, column: str) -> pd.Series:
    keys = pd.MultiIndex.from_arrays(
        [table["race_id"].astype(str), table["horse_id"].astype(str)], names=["race", "horse"]
    )
    return pd.Series(table[column].to_numpy(dtype=float), index=keys).sort_index()


def forecast_of(out: pd.DataFrame) -> pd.Series:
    """The auxiliary forecast the module used, recovered as observed - unexpected."""
    return by_key(out, "observed") - by_key(out, "unexpected")


# --------------------------------------------------------------------------- the rows


def race_rows(
    *,
    race_id: str,
    day: date,
    fold: str,
    o11,
    o6,
    final,
    lnq11,
    lnq6,
    p11,
    p6,
    feats: dict[str, np.ndarray],
    winner: int = 0,
    dividend: float = 500.0,
) -> list[dict]:
    """One race's rows at T-11 and T-6."""
    n = len(o11)
    out = []
    for cp, odds, lnq, p in ((11, o11, lnq11, p11), (6, o6, lnq6, p6)):
        for i in range(n):
            out.append(
                {
                    "race_id": race_id,
                    "horse_id": f"{race_id}-h{i + 1:02d}",
                    "meeting_id": f"M{day:%Y%m%d}",
                    "race_date": day,
                    "checkpoint": cp,
                    "p": float(p[i]),
                    "ln_q_proj": float(lnq[i]),
                    "win_odds": float(odds[i]),
                    "final_odds": float(final[i]),
                    "member_fold": fold,
                    "won": int(i == winner),
                    "win_dividend": float(dividend) if i == winner else math.nan,
                    "starter": True,
                    **{k: float(v[i]) for k, v in feats.items()},
                }
            )
    return out


# --------------------------------------------------------------------------- the table


def test_innovation_table_columns_follow_their_definitions():
    """Per runner, from first principles: ln_q_board6 the normalised 1/O at T-6, d_hat its gap to
    #1050's projection, the observed T-11 -> T-6 move, r6 = ln p6 - ln_q_proj6, ln_q_final the
    normalised 1/final odds and d its gap to the T-6 board; races of different sizes."""
    module = li()
    rng = np.random.default_rng(1070)
    rows, want = [], {}
    for r, n in enumerate((5, 8, 11)):
        race_id = f"Q{r}"
        o11 = TAKE / np.exp(log_norm(rng.normal(0, 1, n)))
        o6 = o11 * np.exp(rng.normal(0, 0.2, n))
        final = o6 * np.exp(rng.normal(0, 0.3, n))
        lnq11 = share(o11) + rng.normal(0, 0.05, n)
        lnq6 = log_norm(share(o6) + rng.normal(0, 0.2, n))
        p6 = np.exp(log_norm(lnq6 + rng.normal(0, 0.4, n)))
        rows += race_rows(
            race_id=race_id,
            day=date(2021, 3, 7),
            fold="2021-01-01",
            o11=o11,
            o6=o6,
            final=final,
            lnq11=lnq11,
            lnq6=lnq6,
            p11=np.exp(log_norm(lnq11)),
            p6=p6,
            feats={"f1": rng.normal(0, 1, n), "f2": rng.normal(0, 1, n)},
            winner=int(rng.integers(n)),
        )
        horses = [f"{race_id}-h{i + 1:02d}" for i in range(n)]
        want[race_id] = (
            horses,
            {
                "ln_q_board6": share(o6),
                "ln_q_proj6": lnq6,
                "d_hat": lnq6 - share(o6),
                "observed": share(o6) - share(o11),
                "r6": np.log(p6) - lnq6,
                "ln_q_final": share(final),
                "d": share(final) - share(o6),
            },
        )
    table = module.innovation_table(pd.DataFrame(rows))
    assert len(table) == sum(len(h) for h, _ in want.values()), "one row per runner"
    for race_id, (horses, columns) in want.items():
        got = table.loc[table["race_id"].astype(str) == race_id].copy()
        got = got.set_index(got["horse_id"].astype(str)).loc[horses]
        for column, values in columns.items():
            np.testing.assert_allclose(
                got[column].to_numpy(dtype=float), values, atol=1e-9, err_msg=f"{race_id} {column}"
            )


# --------------------------------------------------------------------------- walk-forward rows

WF_FOLDS = ("2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01")


def wf_runners(seed: int = 7, races_per_day: int = 6) -> pd.DataFrame:
    """One row per runner: keys, fold, day and the draws every world below is built from."""
    rng = np.random.default_rng(seed)
    out = []
    for fold in WF_FOLDS:
        start = date.fromisoformat(fold)
        for d in (10, 30, 50):
            day = start + timedelta(days=d)
            for r in range(races_per_day):
                race_id = f"R{day:%Y%m%d}{r:02d}"
                n = 8
                draws = {k: rng.normal(0, 1, n) for k in ("a", "f1", "f2", "g", "e", "e2", "s")}
                winner = int(rng.integers(n))
                for i in range(n):
                    out.append(
                        {
                            "race_id": race_id,
                            "horse_id": f"{race_id}-h{i + 1:02d}",
                            "fold": fold,
                            "day": day,
                            "board11": draws["a"][i],
                            "f1": draws["f1"][i] - draws["f1"].mean(),
                            "f2": draws["f2"][i] - draws["f2"].mean(),
                            "noise": rng.normal(0, 0.03),
                            "g": draws["g"][i],
                            "e": draws["e"][i],
                            "e2": draws["e2"][i],
                            "s": draws["s"][i],
                            "winner": winner,
                        }
                    )
    return pd.DataFrame(out)


def wf_rows(
    runners: pd.DataFrame,
    coef: dict[str, tuple[float, float]],
    *,
    other_finals: bool = False,
    winners: dict[str, int] | None = None,
    race_coef: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """The rows: each fold's board move delta = c1 f1 + c2 f2 + noise ((c1, c2) by fold, or by race
    in ``race_coef``); #1050's projection lnq6 = board6 + 0.5 g; the final board6 + 0.5 g + 0.3 e
    (``other_finals``: board6 + 1.5 e2, a different realised remaining move, the board, the
    projection, the stack's p, the winners and the dividends unchanged)."""
    rows: list[dict] = []
    winners = winners or {}
    race_coef = race_coef or {}
    for race_id, race in runners.groupby("race_id", sort=True):
        fold = race["fold"].iloc[0]
        c1, c2 = race_coef.get(str(race_id), coef[fold])
        v = {c: race[c].to_numpy(dtype=float) for c in DRAWS}
        board11 = log_norm(v["board11"])
        board6 = log_norm(board11 + c1 * v["f1"] + c2 * v["f2"] + v["noise"])
        lnq6 = log_norm(board6 + 0.5 * v["g"])
        final = log_norm(board6 + 0.5 * v["g"] + 0.3 * v["e"])
        if other_finals:
            final = log_norm(board6 + 1.5 * v["e2"])
        winner = winners.get(str(race_id), int(race["winner"].iloc[0]))
        base_final = log_norm(board6 + 0.5 * v["g"] + 0.3 * v["e"])
        rows += race_rows(
            race_id=str(race_id),
            day=race["day"].iloc[0],
            fold=fold,
            o11=TAKE / np.exp(board11),
            o6=TAKE / np.exp(board6),
            final=TAKE / np.exp(final),
            lnq11=board11,
            lnq6=lnq6,
            p11=np.exp(log_norm(board11 + 0.5 * v["s"])),
            p6=np.exp(log_norm(lnq6 + 0.5 * v["s"])),
            feats={"f1": v["f1"], "f2": v["f2"]},
            winner=winner,
            dividend=round(max(110.0, 100 * TAKE / math.exp(base_final[winner])), -1),
        )
    return pd.DataFrame(rows)


BASE_COEF = {f: (0.5, -0.3) for f in WF_FOLDS}
DRAWS = ("board11", "f1", "f2", "noise", "g", "e", "e2", "s")


def _oof(module, table: pd.DataFrame, addition: str) -> np.ndarray:
    p = module.oof_stage(table, addition=addition, features=FEATURES)
    p = np.asarray(p, dtype=float)
    assert p.shape == (len(table),), f"{addition}: one p per table row"
    return p


def _aligned(table: pd.DataFrame, p: np.ndarray) -> pd.Series:
    keys = pd.MultiIndex.from_arrays(
        [table["race_id"].astype(str), table["horse_id"].astype(str)], names=["race", "horse"]
    )
    return pd.Series(p, index=keys).sort_index()


# --------------------------------------------------------------------------- the ticket's tests


def test_realised_remaining_move_is_never_a_feature():
    """The realised T-6 -> final move d (and the final price it comes from) is a target, never a
    decision-time input: `decision_columns` names none of them, and redrawing every race's final
    odds (board, projection, stack p, winners and dividends unchanged) changes d but leaves every
    decision column, every cross-fitted unexpected move and every out-of-fold stage p unchanged."""
    module = li()
    spec = module.late_spec(features=FEATURES)
    columns = tuple(module.decision_columns(spec))
    for name in REALISED:
        assert name not in columns, f"{name} is a decision-time column"
    assert not [c for c in columns if "final" in c.lower()], f"a final-price column in {columns}"
    for name in ("ln_q_proj6", "d_hat", "r6", "unexpected", *FEATURES):
        assert name in columns, f"{name} is a decision-time input"

    runners = wf_runners()
    base = module.innovation_table(wf_rows(runners, BASE_COEF))
    other = module.innovation_table(wf_rows(runners, BASE_COEF, other_finals=True))
    d_moved = np.abs(by_key(other, "d") - by_key(base, "d")).max()
    assert d_moved > 0.3, "premise: the realised remaining move was redrawn"
    for column in columns:
        if column in base.columns:
            np.testing.assert_allclose(
                by_key(other, column).to_numpy(),
                by_key(base, column).to_numpy(),
                atol=1e-12,
                err_msg=f"the decision column {column} reads the final price",
            )

    for fold in WF_FOLDS[1:]:
        a = module.cross_fit_unexpected(base, test_fold=fold, features=FEATURES)
        b = module.cross_fit_unexpected(other, test_fold=fold, features=FEATURES)
        np.testing.assert_allclose(
            by_key(b, "unexpected").to_numpy(),
            by_key(a, "unexpected").to_numpy(),
            atol=1e-12,
            err_msg=f"fold {fold}'s unexpected move reads the final price",
        )

    late = base["member_fold"].astype(str).isin(WF_FOLDS[2:]).to_numpy()
    for addition in ("incumbent", *module.ADDITIONS):
        raw = _oof(module, base, addition)
        assert np.isfinite(raw[late]).all(), f"premise: {addition} predicts folds 3 and 4"
        np.testing.assert_allclose(
            _aligned(other, _oof(module, other, addition)).to_numpy(),
            _aligned(base, raw).to_numpy(),
            atol=1e-12,
            err_msg=f"{addition}'s out-of-fold p reads the realised remaining move",
        )


def test_unexpected_move_forecast_is_cross_fitted_inside_the_outer_training_fold():
    """For outer fold 3: its training split is earlier-fold rows only and its test split exactly
    fold 3's rows; redrawing the board moves of folds 3 and 4 leaves every training row's
    unexpected move and every test row's forecast unchanged; redrawing one training race's own
    move leaves that race's forecast unchanged (never in-sample) while the test rows' forecasts
    move (the training rows are read); changing fold 1's relation moves the test forecasts; and
    the forecast uses the features (it explains most of the test rows' move)."""
    module = li()
    runners = wf_runners()
    test_fold = WF_FOLDS[2]
    base = module.cross_fit_unexpected(
        module.innovation_table(wf_rows(runners, BASE_COEF)), test_fold=test_fold, features=FEATURES
    )
    split = base["split"].astype(str)
    fold = base["member_fold"].astype(str)
    assert set(split) == {"train", "test"}
    in_test = base.loc[split == "test"]
    test_keys = set(zip(in_test["race_id"], in_test["horse_id"], strict=True))
    want_test = runners.loc[runners["fold"] == test_fold]
    assert test_keys == set(zip(want_test["race_id"], want_test["horse_id"], strict=True)), (
        "the test split is exactly the outer fold's rows"
    )
    assert set(fold[split == "train"]) <= set(WF_FOLDS[:2]), "training rows from earlier folds"
    assert (fold[split == "train"] == WF_FOLDS[1]).any(), "the previous fold trains"
    test = base.loc[split == "test"]
    assert test["unexpected"].notna().all(), "every test row has an unexpected move"
    later_train = base.loc[(split == "train") & (fold != WF_FOLDS[0])]
    assert len(later_train) and later_train["unexpected"].notna().all(), (
        "training rows past the first fold carry a cross-fitted unexpected move"
    )
    var_obs = float(np.var(test["observed"].to_numpy(dtype=float)))
    var_unx = float(np.var(test["unexpected"].to_numpy(dtype=float)))
    assert var_unx < 0.25 * var_obs, (
        f"the forecast explains the move (var observed {var_obs:.3f}, unexpected {var_unx:.3f})"
    )

    # the outer test fold and the later fold re-drawn: nothing on the training side moves
    own = module.cross_fit_unexpected(
        module.innovation_table(
            wf_rows(runners, {**BASE_COEF, WF_FOLDS[2]: (-0.4, 0.6), WF_FOLDS[3]: (0.0, 0.9)})
        ),
        test_fold=test_fold,
        features=FEATURES,
    )
    assert np.abs(by_key(own, "observed") - by_key(base, "observed")).max() > 0.1, (
        "premise: fold 3's own moves were re-drawn"
    )
    train_b = base.loc[split == "train"]
    train_o = own.loc[own["split"].astype(str) == "train"]
    np.testing.assert_allclose(
        by_key(train_o, "unexpected").to_numpy(),
        by_key(train_b, "unexpected").to_numpy(),
        atol=1e-9,
        err_msg="a training row's unexpected move read the outer test fold",
    )
    np.testing.assert_allclose(
        forecast_of(own.loc[own["split"].astype(str) == "test"]).to_numpy(),
        forecast_of(test).to_numpy(),
        atol=1e-9,
        err_msg="the test rows' forecast read their own moves",
    )

    # one training race's own move re-drawn: its forecast is cross-fitted, never in-sample
    race = sorted(runners.loc[runners["fold"] == WF_FOLDS[1], "race_id"].unique())[7]
    moved = module.cross_fit_unexpected(
        module.innovation_table(wf_rows(runners, BASE_COEF, race_coef={race: (4.0, 3.0)})),
        test_fold=test_fold,
        features=FEATURES,
    )
    mine = moved["race_id"].astype(str) == race
    assert (moved.loc[mine, "split"].astype(str) == "train").all(), "premise: a training race"
    assert np.abs(by_key(moved, "observed") - by_key(base, "observed")).max() > 0.5, (
        "premise: the race's own move was re-drawn"
    )
    np.testing.assert_allclose(
        forecast_of(moved.loc[mine]).to_numpy(),
        forecast_of(base.loc[base["race_id"].astype(str) == race]).to_numpy(),
        atol=1e-9,
        err_msg="a training race's forecast was fitted on its own move (in-sample)",
    )
    shift = np.abs(
        forecast_of(moved.loc[moved["split"].astype(str) == "test"]) - forecast_of(test)
    ).max()
    assert shift > 1e-3, "the test rows' forecast ignores the training rows"

    # fold 1's relation flipped: the test forecast is fitted on the training window
    early = module.cross_fit_unexpected(
        module.innovation_table(wf_rows(runners, {**BASE_COEF, WF_FOLDS[0]: (-0.5, -0.3)})),
        test_fold=test_fold,
        features=FEATURES,
    )
    diff = np.abs(forecast_of(early.loc[early["split"].astype(str) == "test"]) - forecast_of(test))
    assert diff.max() > 0.05, "the test forecast ignores the earliest training fold"


# --------------------------------------------------------------------------- the stage


def stage_table(seed: int, *, n_races: int, b_r: float, b_d: float, b_u: float) -> pd.DataFrame:
    """Races of 8 runners whose winner is drawn from softmax(ln q_proj6 + b_r r6 + b_d d_hat +
    b_u unexpected); d_hat leans on ln q_proj6, so a fit without the offset is biased."""
    rng = np.random.default_rng(seed)
    n = 8
    raw = rng.normal(0, 1, (n_races, n))
    lnq6 = raw - np.log(np.exp(raw).sum(axis=1, keepdims=True))
    r6 = rng.normal(0, 0.5, (n_races, n))
    d_hat = 0.2 * (lnq6 - lnq6.mean(axis=1, keepdims=True)) + rng.normal(0, 0.4, (n_races, n))
    unexpected = rng.normal(0, 0.4, (n_races, n))
    u = lnq6 + b_r * r6 + b_d * d_hat + b_u * unexpected
    winner = np.argmax(u + rng.gumbel(size=(n_races, n)), axis=1)
    won = np.zeros((n_races, n), dtype=int)
    won[np.arange(n_races), winner] = 1
    race = np.repeat(np.arange(n_races), n)
    return pd.DataFrame(
        {
            "race_id": [f"S{r:05d}" for r in race],
            "horse_id": [f"S{r:05d}-{i}" for r in range(n_races) for i in range(n)],
            "member_fold": "2020-01-01",
            "ln_q_proj6": lnq6.ravel(),
            "r6": r6.ravel(),
            "d_hat": d_hat.ravel(),
            "unexpected": unexpected.ravel(),
            "won": won.ravel(),
            "win_dividend": np.where(won.ravel() == 1, 100 * TAKE / np.exp(lnq6.ravel()), np.nan),
            "starter": True,
        }
    )


def _coef(fit) -> dict[str, float]:
    return {str(k): float(v) for k, v in fit.coef.items()}


@pytest.mark.parametrize(
    ("b_d", "b_u"), ((1.2, 0.0), (0.0, -1.0), (-0.8, 1.5)), ids=("d_hat", "unexpected", "mixed")
)
def test_each_addition_enters_the_stage_beside_the_offset(b_d, b_u):
    """Every stage keeps ln q_proj6 as the offset and r6; addition (a) adds d_hat, (b) the
    unexpected move, (c) both. On races drawn with known effects, each stage carrying a drawn
    term recovers it, the incumbent carries neither, and r6 is recovered throughout."""
    module = li()
    table = stage_table(int(10 * b_d + 3 * b_u + 50), n_races=5000, b_r=0.7, b_d=b_d, b_u=b_u)
    truth = {"d_hat": b_d, "unexpected": b_u}
    for addition, terms in ADDITION_TERMS.items():
        coef = _coef(module.fit_stage(table, addition=addition))
        assert set(coef) & {"d_hat", "unexpected"} == terms, f"{addition}'s terms: {sorted(coef)}"
        assert "r6" in coef, f"{addition} keeps the incumbent's r6"
        if all(truth[t] == 0 for t in ADDITION_TERMS["both"] - terms):  # no drawn term left out
            assert coef["r6"] == pytest.approx(0.7, abs=0.2), f"{addition}: r6"
            for term in terms:
                assert coef[term] == pytest.approx(truth[term], abs=0.3), f"{addition}: {term}"


def test_the_stage_is_fitted_on_earlier_folds_only():
    """oof_stage: fold 3's p comes from stages fitted on earlier folds: re-drawing the winners of
    folds 3 and 4 leaves it unchanged, changing fold 2's winners changes it (fold 2, whose
    unexpected move every cross-fit scheme has, from fold 1); the first fold has none; each scored
    race's p sums to 1."""
    module = li()
    runners = wf_runners(seed=11, races_per_day=8)
    table = module.innovation_table(wf_rows(runners, BASE_COEF))
    fold = table["member_fold"].astype(str).to_numpy()
    races = runners.groupby("race_id")["fold"].first()
    rng = np.random.default_rng(3)
    redraw = {str(r): int(rng.integers(8)) for r, f in races.items() if f in WF_FOLDS[2:]}
    late = module.innovation_table(wf_rows(runners, BASE_COEF, winners=redraw))
    second = {str(r): 7 for r, f in races.items() if f == WF_FOLDS[1]}
    early = module.innovation_table(wf_rows(runners, BASE_COEF, winners=second))
    at = _aligned(table, (fold == WF_FOLDS[2]).astype(float)).to_numpy() == 1.0  # sorted keys
    for addition in ("incumbent", *module.ADDITIONS):
        p = _oof(module, table, addition)
        assert np.isnan(p[fold == WF_FOLDS[0]]).all(), f"{addition}: the first fold has no fit"
        scored = np.isin(fold, WF_FOLDS[2:])
        assert np.isfinite(p[scored]).all(), f"{addition}: folds 3 and 4 are predicted"
        sums = pd.Series(p[scored]).groupby(table["race_id"].to_numpy()[scored]).sum()
        np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9, err_msg=addition)
        base = _aligned(table, p).to_numpy()
        again = _aligned(late, _oof(module, late, addition)).to_numpy()
        np.testing.assert_allclose(again[at], base[at], atol=1e-12, err_msg=addition)
        moved = _aligned(early, _oof(module, early, addition)).to_numpy()
        assert np.abs(moved[at] - base[at]).max() > 1e-4, f"{addition}: fold 3 ignores fold 2"


def test_winner_information_is_the_log_loss_gain_at_the_final_price():
    """winner_information(table, p): the mean per race of ln(p_w / sum p) - ln_q_final_w, p
    renormalised within each race; a scale of p within a race changes nothing."""
    module = li()
    rng = np.random.default_rng(5)
    parts, want = [], []
    for r, n in enumerate((4, 7, 9, 12)):
        lnq_final = log_norm(rng.normal(0, 1, n))
        p = np.exp(log_norm(lnq_final + rng.normal(0, 0.5, n))) * (r + 1)  # not normalised
        w = int(rng.integers(n))
        parts.append(
            pd.DataFrame(
                {
                    "race_id": f"W{r}",
                    "horse_id": [f"W{r}-{i}" for i in range(n)],
                    "won": (np.arange(n) == w).astype(int),
                    "ln_q_final": lnq_final,
                    "starter": True,
                    "_p": p,
                }
            )
        )
        want.append(math.log(p[w] / p.sum()) - lnq_final[w])
    table = pd.concat(parts, ignore_index=True)
    got = module.winner_information(table.drop(columns="_p"), table["_p"].to_numpy())
    assert got == pytest.approx(float(np.mean(want)), abs=1e-9)
    final = np.exp(table["ln_q_final"].to_numpy())
    assert module.winner_information(table.drop(columns="_p"), final) == pytest.approx(
        0.0, abs=1e-9
    )


# --------------------------------------------------------------------------- the family


def test_the_family_counts_two_n_plus_three_variants():
    """The protocol's count: N additions freeze 2N + 3 variants (N additions, N placebos, the
    incumbent, one nested selector, one combined C4); N = 3 here, 9 variants. The era variants are
    the owner's three, and the frozen spec differs with the seed, the additions and the
    features."""
    module = li()
    assert tuple(module.ADDITIONS) == ("d_hat", "unexpected", "both")
    assert len(set(module.ERA_VARIANTS)) == 3
    assert str(module.FAMILY).startswith("japan-")
    spec = module.late_spec()
    assert spec.family_id == module.FAMILY and tuple(spec.additions) == module.ADDITIONS
    for additions, want in (
        (module.ADDITIONS, 9),
        (("d_hat", "unexpected"), 7),
        (("both",), 5),
    ):
        assert module.counted_variants(module.late_spec(additions=additions)) == want, additions
    bodies = {
        str(sorted(module.family_spec(module.late_spec(**o)).items()))
        for o in ({}, {"seed": 1}, {"additions": ("d_hat", "unexpected")}, {"features": ("f2",)})
    }
    assert len(bodies) == 4, "the frozen spec differs with the seed, the additions, the features"


# --------------------------------------------------------------------------- the run

RUN_FOLDS = (
    "2013-04-01",
    "2013-10-01",
    "2014-07-01",
    "2016-01-01",
    "2018-01-01",
    "2020-01-01",
    "2023-01-01",
    "2026-10-01",
)


def _run_days(fold: str) -> list[date]:
    if fold == RUN_FOLDS[-1]:
        return sorted(LATE_DEV + LATE_HOLDOUT)
    start = date.fromisoformat(fold)
    return [start + timedelta(days=d) for d in (5, 33, 61)]


def run_rows(seed: int = 1070, races_per_day: int = 8) -> pd.DataFrame:
    """Races with a stack signal s (the stack's p leans on it, the winner too), a T-11 -> T-6 move
    partly driven by s and f2, and a remaining move half forecast by #1050 (g); a holdout day's
    finals are wild and its winners pay a fortune, so a run that read them would differ."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for fold in RUN_FOLDS:
        for day in _run_days(fold):
            held = day in LATE_HOLDOUT
            for r in range(races_per_day):
                n = int(rng.integers(7, 11))
                a, s, f2, g, e = (rng.normal(0, 1, n) for _ in range(5))
                board11 = log_norm(a)
                board6 = log_norm(board11 + 0.1 * f2 + 0.15 * s + rng.normal(0, 0.1, n))
                lnq6 = log_norm(board6 + 0.4 * g)
                final = log_norm(board6 + 0.4 * g + 0.2 * e + 0.2 * s)
                if held:
                    final = log_norm(board6 + 3.0 * e)
                winner = int(np.argmax(final + 0.3 * s + rng.gumbel(size=n)))
                dividend = 1_000_000.0 if held else max(110.0, 100 * TAKE / math.exp(final[winner]))
                rows += race_rows(
                    race_id=f"R{day:%Y%m%d}{r:02d}",
                    day=day,
                    fold=fold,
                    o11=TAKE / np.exp(board11),
                    o6=TAKE / np.exp(board6),
                    final=TAKE / np.exp(final),
                    lnq11=log_norm(board11 + rng.normal(0, 0.05, n)),
                    lnq6=lnq6,
                    p11=np.exp(log_norm(board11 + 0.6 * s)),
                    p6=np.exp(log_norm(lnq6 + 0.6 * s)),
                    feats={"f1": board11, "f2": f2},
                    winner=winner,
                    dividend=round(dividend, -1),
                )
    return pd.DataFrame(rows)


def run_spec(**overrides):
    fields = dict(features=FEATURES, k_grid=(1.0, 1.05, 1.1, 1.2, 1.5), n_min=5, n_boot=50)
    return li().late_spec(**(fields | {"seed": 1070} | overrides))


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the study never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


@dataclass
class _Run:
    registry: Registry
    result: object
    data_dir: Path


def _do_run(root: Path, rows: pd.DataFrame) -> _Run:
    module = li()
    spec = run_spec()
    registry = new_registry(root)
    module.freeze(registry, spec)
    data_dir = root / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        result = module.run(rows, spec=spec, registry=registry, out_dir=data_dir / "reports")
    return _Run(registry, result, data_dir)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The run on every row (holdout days included), on the development rows alone, and on the
    first fold alone (nothing earlier to fit on: every variant unscorable)."""
    rows = run_rows()
    days = set(rows["race_date"])
    for day in LATE_HOLDOUT:
        assert is_holdout_day("japan", day), f"premise: {day} is a holdout day"
    for day in days - set(LATE_HOLDOUT):
        assert not is_holdout_day("japan", day), f"premise: {day} is a development day"
    dev = rows.loc[~rows["race_date"].isin(LATE_HOLDOUT)].reset_index(drop=True)
    first = rows.loc[rows["member_fold"] == RUN_FOLDS[0]].reset_index(drop=True)
    return {
        "rows": rows,
        "dev_rows": dev,
        "full": _do_run(tmp_path_factory.mktemp("full"), rows),
        "dev": _do_run(tmp_path_factory.mktemp("dev"), dev),
        "first": _do_run(tmp_path_factory.mktemp("first"), first),
    }


def family_records(run: _Run) -> list:
    family = run_spec().family_id
    return [r for r in run.registry.records() if r.family_id == family]


class _Untouchable:
    """A stand-in for the rows that fails the test if anything reads it."""

    def __getattr__(self, name):
        raise AssertionError(f"the rows were read ({name}) before the frozen check")

    def __getitem__(self, key):
        raise AssertionError("the rows were read before the frozen check")

    def __len__(self):
        raise AssertionError("the rows were read before the frozen check")

    def __iter__(self):
        raise AssertionError("the rows were read before the frozen check")


@pytest.mark.parametrize("case", ("never frozen", "frozen with another spec"))
def test_run_refuses_before_the_family_is_frozen(case, tmp_path):
    """Pre-registration: `run` refuses with FamilyNotFrozen unless the family is frozen with
    exactly this spec, before it reads the rows, with no record appended and no file written."""
    module = li()
    registry = new_registry(tmp_path)
    if case == "frozen with another spec":
        module.freeze(registry, run_spec(seed=1))
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with pytest.raises(module.FamilyNotFrozen):
            module.run(
                _Untouchable(), spec=run_spec(), registry=registry, out_dir=data_dir / "reports"
            )
    assert [r for r in registry.records() if r.family_id == run_spec().family_id] == []
    written = [p for p in data_dir.rglob("*") if p.is_file()] if data_dir.exists() else []
    assert written == [], f"a refused run wrote {written}"


def test_holdout_days_are_dropped(runs):
    """D14: a run on rows with two holdout days (wild finals, winners paying 1,000,000 yen)
    records exactly what a run on the development rows alone records, variant for variant; its
    report names no holdout race; the holdout is never opened."""
    rows = runs["rows"]
    held = set(rows.loc[rows["race_date"].isin(LATE_HOLDOUT), "race_id"].astype(str))
    assert held, "premise: the rows hold holdout races"
    full = {r.variant: r for r in family_records(runs["full"])}
    dev = {r.variant: r for r in family_records(runs["dev"])}
    assert full and set(full) == set(dev), "the same variants with and without the holdout rows"
    for variant, record in full.items():
        assert record.status == dev[variant].status, variant
        assert record.metrics == dev[variant].metrics, f"{variant} read a holdout day"
    report = Path(runs["full"].result.report).read_text(encoding="utf-8")
    assert not [r for r in held if r in report], "the report names a holdout race"


def _variant_of(records: list, role: str, addition: str | None = None) -> str:
    hits = [
        r.variant
        for r in records
        if r.params.get("role") == role
        and (addition is None or r.params.get("addition") == addition)
    ]
    assert len(hits) == 1, f"one {role} record ({addition}), got {hits}"
    return hits[0]


def test_every_variant_is_a_record_and_a_leaderboard_row(runs):
    """Every addition, placebo, the incumbent, the selector, the C4 evaluation and the three era
    variants are records of the family (one addition and one placebo record per addition), with
    unique variants, and every record is a leaderboard row `<family_id>/<variant>`."""
    module = li()
    run = runs["full"]
    records = family_records(run)
    roles = [r.params.get("role") for r in records]
    assert set(roles) == set(ROLES), f"roles {sorted(set(map(str, roles)))}"
    assert len({r.variant for r in records}) == len(records), "variants are unique"
    for role in ("addition", "placebo"):
        got = sorted(r.params.get("addition") for r in records if r.params.get("role") == role)
        assert got == sorted(module.ADDITIONS), f"{role} records by addition: {got}"
    counted = [r for r in records if r.params.get("role") != "era"]
    assert len(counted) == module.counted_variants(run_spec()), "2N + 3 counted records"
    family = run_spec().family_id
    options = {row.option_id for row in legacy_rows(run.registry) if row.family_id == family}
    missing = {f"{family}/{r.variant}" for r in records} - options
    assert not missing, f"records without a leaderboard row: {sorted(missing)[:5]}"


def test_an_unscorable_run_still_records_every_variant(runs):
    """Keep everything: on the first fold alone (no earlier fold to fit on) the run still appends
    one record per variant, the same variants as the full run, each failed or scored."""
    first = family_records(runs["first"])
    full = family_records(runs["full"])
    assert {r.variant for r in first} == {r.variant for r in full}, "a variant went unrecorded"
    assert {r.status for r in first} <= {"failed", "scored"}


def _metrics(record, name: str) -> list:
    return [m for m in record.metrics if m.metric == name]


def test_forecast_accuracy_and_winner_information_are_reported_separately(runs):
    """For each addition the forecast accuracy of what it adds (d_hat against the realised d, the
    unexpected move's forecast against the observed move) and its winner information beyond the
    final price (log-loss gain at ln q_final) are separate metrics; d_hat's RMSE is computed here
    from the development rows (the holdout's wild finals would change it); the incumbent has
    winner information and no forecast metric."""
    module = li()
    records = family_records(runs["full"])
    dev6 = runs["dev_rows"].loc[runs["dev_rows"]["checkpoint"] == 6]
    d_hat, d = [], []
    for _, race in dev6.groupby("race_id", sort=False):
        board = share(race["win_odds"])
        d_hat.append(race["ln_q_proj"].to_numpy(dtype=float) - board)
        d.append(share(race["final_odds"]) - board)
    d_hat, d = np.concatenate(d_hat), np.concatenate(d)
    rmse = float(np.sqrt(np.mean((d_hat - d) ** 2)))
    rmse_zero = float(np.sqrt(np.mean(d**2)))
    assert rmse < rmse_zero, "premise: #1050's d_hat forecasts part of the remaining move"

    uses = {"d_hat": ("d",), "unexpected": ("observed",), "both": ("d", "observed")}
    for addition in module.ADDITIONS:
        record = next(
            r
            for r in records
            if r.params.get("role") == "addition" and r.params.get("addition") == addition
        )
        gain = _metrics(record, "log_loss_gain")
        assert len(gain) == 1 and math.isfinite(gain[0].value), f"{addition}: winner information"
        for target in ("d", "observed"):
            got = _metrics(record, f"forecast_rmse:{target}")
            if target in uses[addition]:
                assert len(got) == 1 and math.isfinite(got[0].value), f"{addition}: {target}"
            else:
                assert got == [], f"{addition} does not forecast {target}"
        if "d" in uses[addition]:
            value = _metrics(record, "forecast_rmse:d")[0].value
            assert value == pytest.approx(rmse, rel=1e-6), f"{addition}: d_hat's RMSE"
    incumbent = next(r for r in records if r.params.get("role") == "incumbent")
    assert len(_metrics(incumbent, "log_loss_gain")) == 1
    assert not [m for m in incumbent.metrics if m.metric.startswith("forecast_rmse")]

    table = runs["full"].result.forecast_accuracy
    got = {
        (str(a), str(t))
        for a, t in zip(table["addition"].astype(str), table["target"].astype(str), strict=True)
    }
    assert got == {(a, t) for a, ts in uses.items() for t in ts}, f"forecast rows {sorted(got)}"
    for _, row in table.loc[table["target"].astype(str) == "d"].iterrows():
        assert float(row["rmse"]) == pytest.approx(rmse, rel=1e-6)
        assert float(row["rmse_zero"]) == pytest.approx(rmse_zero, rel=1e-6)
    for _, row in table.loc[table["target"].astype(str) == "observed"].iterrows():
        assert float(row["rmse"]) < float(row["rmse_zero"]), "the move forecast beats no move"


def _pairing(pairings: pd.DataFrame, variant: str, against: str) -> pd.Series:
    hit = pairings.loc[
        (pairings["variant"].astype(str) == variant) & (pairings["against"].astype(str) == against)
    ]
    assert len(hit) == 1, f"no single pairing of {variant} against {against}"
    return hit.iloc[0]


def _finite_ci(row: pd.Series, what: str) -> None:
    gain, lo, hi = (float(row[c]) for c in ("gain", "gain_lo", "gain_hi"))
    assert all(math.isfinite(v) for v in (gain, lo, hi)), f"{what}: {gain}, {lo}, {hi}"
    assert lo <= gain <= hi, f"{what}: the gain {gain} outside its CI [{lo}, {hi}]"


def test_additions_and_era_variants_are_paired_with_their_ci(runs):
    """Each addition's gain over the incumbent, and (owner, 2026-12-01) each era variant's gain
    over the same design without it, are reported with a finite CI."""
    module = li()
    records = family_records(runs["full"])
    pairings = runs["full"].result.pairings
    incumbent = _variant_of(records, "incumbent")
    for addition in module.ADDITIONS:
        row = _pairing(pairings, _variant_of(records, "addition", addition), incumbent)
        _finite_ci(row, f"{addition} vs the incumbent")
    variants = {r.variant for r in records}
    era = [r for r in records if r.params.get("role") == "era"]
    assert {r.params.get("era") for r in era} == set(module.ERA_VARIANTS)
    for record in era:
        base = record.params.get("base")
        assert base in variants and base != record.variant, f"{record.variant}'s base {base}"
        _finite_ci(_pairing(pairings, record.variant, base), f"{record.variant} vs {base}")
