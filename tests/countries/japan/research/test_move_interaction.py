"""Ticket #1068: does the T-11 -> T-6 move confirm the stack's flag, or is it momentum?
(`research/move_interaction.py`, Astra's test 1; the shared protocol of #1068-#1073.)

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.move_interaction``:

Constants
- ``DESIGNS == ("fixed_gate", "additive", "interaction")``: (a) the incumbent's gate re-run on the
  corrected inputs, (b) ln q_proj6 offset + b_r * r11 + b_m * move, (c) (b) plus r11 x move.
- ``MOVES == ("observed", "projected", "unexpected")``; ``COUNTED_MOVES == ("observed",
  "unexpected")`` (the projected move is descriptive only).
- ``ERA_VARIANTS``: the owner's three era and recency variants (2026-12-01 comment: an era term,
  recency-weighted training rows, the effect x year), three distinct names.
- ``FAMILY``: the family id; an exception class ``FamilyNotFrozen`` (watch_confirm's may be
  re-exported).

The rows (the input of everything below): a long DataFrame, one row per race x horse x checkpoint
(11 the watch, 6 the confirmation; other checkpoints ignored) with race_id, horse_id, meeting_id,
race_date (a ``datetime.date``), checkpoint, p (the frozen incumbent's out-of-fold stack p there),
ln_q_proj (the crowd's projected log share there), win_odds (the Win board's odds there),
member_fold (the stack fold of the row, an ISO date string, so folds sort as strings), won (0/1),
win_dividend (yen per 100, NaN for a loser), starter (True) and the forecast's feature columns
(``features``; read on the runner's T-11 row, the same at T-6 here). Every "earlier fold" below is
a member_fold that sorts before the row's own.

- ``move_table(rows, *, features) -> DataFrame``: one row per runner on both boards with race_id,
  horse_id, member_fold, r11 = ln(p11 / q_proj11) = ln p11 - ln_q_proj11, ln_q_proj6 and the three
  moves, each its own column:
  - ``observed``: the change T-11 -> T-6 of ln of the normalised 1/O (1/win_odds over the race's
    runners on that board, normalised to sum 1 at each checkpoint);
  - ``projected``: ln_q_proj(T-6) - ln_q_proj(T-11);
  - ``unexpected``: observed less a forecast of the observed move from ``features``, the forecast
    for a fold's rows fitted only on the rows of earlier folds; NaN in the first fold (no earlier
    rows).
- ``fit_stage(table, *, design, move)``: the conditional-logit stage (``models/meta.fit_meta``'s
  maths) on ``table`` (race_id, won, ln_q_proj6, r11 and the column named by ``move``) with
  ln_q_proj6 as offset (coefficient fixed at 1). Returns an object whose ``coef`` is a Series on
  the term names: "r11" and "move" for "additive", and "r11", "move" and "r11:move" for
  "interaction".
- ``oof_stage(table, *, design, move) -> ndarray``: per member_fold, the stage fitted on the rows
  of the earlier folds predicting that fold's rows; p_stage per table row (summing to 1 over each
  race), NaN in the first fold.
- ``stage_bets(table, *, k) -> DataFrame``: Win bets (race_id, horse_id, stake, payout) on the rows
  of ``table`` (the caller's eligible runners) with p_stage / exp(ln_q_proj6) >= k, ``k`` a number
  or one per row; a NaN k or NaN p_stage never bets.
- ``move_spec(**overrides) -> spec``: the family's spec with (at least) the fields ``family_id``
  (default ``FAMILY``), ``designs`` (default ``DESIGNS``), ``features``, ``k_grid``, ``n_min``,
  ``n_boot`` and ``seed``. ``counted_variants(spec) == 2 * len(spec.designs) + 3`` (the N
  candidates, N placebos, the incumbent, one nested selector, one combined C4 evaluation); the
  move-definition rows and the era variants are counted separately.
- ``family_spec(spec) -> dict`` (plain JSON, differs with every field above) and
  ``freeze(registry, spec) -> str``.
- ``run(rows, *, spec, registry, out_dir)``: refuses with ``FamilyNotFrozen`` before it reads
  ``rows`` (no record, no file) unless ``spec.family_id`` is frozen with exactly
  ``family_spec(spec)``; drops every holdout day's rows (never opens the holdout); appends one
  licensed record per variant to ``spec.family_id``; writes the private report through
  ``write_report`` under ``out_dir``. Returns a result with ``report`` (a path) and ``pairings``
  (a DataFrame: variant, against, gain, gain_lo, gain_hi; the paired gain of the record
  ``variant`` over the record ``against`` on their common races, with its CI).
  Each record's params carry "role", one of "design", "descriptive", "placebo", "incumbent",
  "selector", "c4" and "era"; a "design" or "descriptive" record also "design" (of DESIGNS) and
  "move" (of MOVES), a projected-move record always "descriptive"; an "era" record also "era" (of
  ERA_VARIANTS) and "base" (the variant of the record it is tested against). Every record is a
  leaderboard row ``<family_id>/<variant>`` (``leaderboard_backfill.legacy_rows``).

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
ROLES = ("design", "descriptive", "placebo", "incumbent", "selector", "c4", "era")


def mi():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.research import move_interaction as module

    return module


# --------------------------------------------------------------------------- reference maths


def log_norm(x: np.ndarray) -> np.ndarray:
    """ln of softmax(x): log shares normalised to sum 1."""
    x = np.asarray(x, dtype=float)
    top = x.max()
    return x - top - math.log(float(np.exp(x - top).sum()))


def own_observed(o11: np.ndarray, o6: np.ndarray) -> np.ndarray:
    """The observed move from first principles: Δ ln of the normalised 1/O."""
    return log_norm(-np.log(np.asarray(o6, float))) - log_norm(-np.log(np.asarray(o11, float)))


def by_key(table: pd.DataFrame, column: str) -> dict[tuple[str, str], float]:
    keys = zip(table["race_id"].astype(str), table["horse_id"].astype(str), strict=True)
    return dict(zip(keys, table[column].to_numpy(dtype=float), strict=True))


# --------------------------------------------------------------------------- the rows


def race_rows(
    *,
    race_id: str,
    day: date,
    fold: str,
    o11,
    o6,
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
                    "member_fold": fold,
                    "won": int(i == winner),
                    "win_dividend": float(dividend) if i == winner else math.nan,
                    "starter": True,
                    **{k: float(v[i]) for k, v in feats.items()},
                }
            )
    return out


def frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the three moves


def _training_race(rng, race_id: str, day: date, fold: str) -> list[dict]:
    """A race whose observed move equals f1 exactly (f1 is set from the boards), so the forecast
    learns forecast(f1, f2) ~ f1."""
    n = 8
    board11 = log_norm(rng.normal(0, 1, n))
    board6 = log_norm(board11 + rng.normal(0, 0.25, n))
    o11, o6 = TAKE / np.exp(board11), TAKE / np.exp(board6)
    f1 = own_observed(o11, o6)
    lnq11, lnq6 = board11, board6
    return race_rows(
        race_id=race_id,
        day=day,
        fold=fold,
        o11=o11,
        o6=o6,
        lnq11=lnq11,
        lnq6=lnq6,
        p11=np.exp(log_norm(lnq11 + rng.normal(0, 0.3, n))),
        p6=np.exp(log_norm(lnq6 + rng.normal(0, 0.3, n))),
        feats={"f1": f1, "f2": rng.normal(0, 1, n)},
        winner=int(rng.integers(n)),
    )


# race A: the nowcast's correction moves q_proj, the board does not (odds all x1.03, a pool
# rounding: the normalised 1/O is unchanged); race B: the board moves, q_proj does not
A_O11 = np.array([2.0, 3.5, 6.0, 9.0, 15.0])
A_LNQ11 = log_norm(np.log([0.30, 0.25, 0.20, 0.15, 0.10]))
A_LNQ6 = log_norm(np.log([0.36, 0.22, 0.20, 0.12, 0.10]))
A_F1 = np.array([0.20, -0.10, 0.05, -0.15, 0.0])
B_O11 = np.array([2.5, 3.0, 5.0, 8.0, 20.0])
B_O6 = np.array([2.0, 3.5, 5.0, 9.0, 18.0])
B_LNQ = log_norm(np.log([0.32, 0.26, 0.18, 0.14, 0.10]))
B_F1 = np.array([0.10, 0.0, -0.10, 0.05, -0.05])
EDGE = np.array([0.4, -0.2, 0.1, 0.0, -0.3])


def hand_built() -> pd.DataFrame:
    rng = np.random.default_rng(1068)
    rows: list[dict] = []
    for i in range(40):
        day = date(2020, 1, 5) + timedelta(days=7 * (i % 7))
        rows += _training_race(rng, f"T{i:03d}", day, "2020-01-01")
    day = date(2020, 4, 12)
    rows += race_rows(
        race_id="A",
        day=day,
        fold="2020-04-01",
        o11=A_O11,
        o6=A_O11 * 1.03,
        lnq11=A_LNQ11,
        lnq6=A_LNQ6,
        p11=np.exp(log_norm(A_LNQ11 + EDGE)),
        p6=np.exp(log_norm(A_LNQ6 + EDGE)),
        feats={"f1": A_F1, "f2": np.array([0.3, -1.0, 0.5, 1.2, -0.4])},
    )
    rows += race_rows(
        race_id="B",
        day=day,
        fold="2020-04-01",
        o11=B_O11,
        o6=B_O6,
        lnq11=B_LNQ,
        lnq6=B_LNQ,
        p11=np.exp(log_norm(B_LNQ - EDGE)),
        p6=np.exp(log_norm(B_LNQ - EDGE)),
        feats={"f1": B_F1, "f2": np.array([-0.6, 0.2, 0.9, -1.1, 0.0])},
        winner=1,
    )
    return frame(rows)


def _race(table: pd.DataFrame, race_id: str) -> pd.DataFrame:
    out = table.loc[table["race_id"].astype(str) == race_id].copy()
    return out.sort_values("horse_id").reset_index(drop=True)


def test_three_move_definitions_differ_as_defined():
    """Race A: q_proj moves T-11 -> T-6 (the nowcast's correction) while the board's normalised
    1/O does not (every price x1.03): observed 0, projected the q_proj change, unexpected the
    earlier-fold forecast's negative (the forecast learned observed ~ f1 on fold 1, so ~ -f1).
    Race B: the board moves and q_proj does not: observed as computed here, projected 0,
    unexpected observed - f1."""
    table = mi().move_table(hand_built(), features=FEATURES)
    a = _race(table, "A")
    assert len(a) == len(A_O11), "every runner of race A is on both boards"
    np.testing.assert_allclose(a["observed"], 0.0, atol=1e-9, err_msg="race A's board is flat")
    np.testing.assert_allclose(a["projected"], A_LNQ6 - A_LNQ11, atol=1e-9)
    assert np.abs(a["projected"]).max() > 0.05, "premise: q_proj moved in race A"
    np.testing.assert_allclose(
        a["unexpected"], -A_F1, atol=0.05, err_msg="unexpected = 0 - the forecast (~ f1)"
    )
    assert np.abs(a["unexpected"] - a["projected"]).max() > 0.05, "unexpected is not projected"

    b = _race(table, "B")
    want = own_observed(B_O11, B_O6)
    np.testing.assert_allclose(b["observed"], want, atol=1e-9)
    np.testing.assert_allclose(b["projected"], 0.0, atol=1e-9)
    np.testing.assert_allclose(b["unexpected"], want - B_F1, atol=0.05)


def test_r11_is_the_t11_log_ratio_to_the_projection():
    """r11 = ln(p11 / q_proj11), per runner, from the T-11 rows only."""
    table = mi().move_table(hand_built(), features=FEATURES)
    for race_id, lnq, edge in (("A", A_LNQ11, EDGE), ("B", B_LNQ, -EDGE)):
        got = _race(table, race_id)["r11"].to_numpy(dtype=float)
        want = log_norm(lnq + edge) - lnq
        np.testing.assert_allclose(got, want, atol=1e-9, err_msg=race_id)


# --------------------------------------------------------------------------- earlier folds only

WF_FOLDS = ("2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01")


@dataclass(frozen=True)
class _Runners:
    table: pd.DataFrame  # one row per runner: keys, fold, day, board11, f1, f2, noise


def wf_runners(seed: int = 7, races_per_day: int = 6) -> _Runners:
    rng = np.random.default_rng(seed)
    out = []
    for fold in WF_FOLDS:
        start = date.fromisoformat(fold)
        for d in (10, 30, 50):
            day = start + timedelta(days=d)
            for r in range(races_per_day):
                race_id = f"R{day:%Y%m%d}{r:02d}"
                n = 8
                board11 = log_norm(rng.normal(0, 1, n))
                f1, f2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
                for i in range(n):
                    out.append(
                        {
                            "race_id": race_id,
                            "horse_id": f"{race_id}-h{i + 1:02d}",
                            "fold": fold,
                            "day": day,
                            "board11": board11[i],
                            "f1": f1[i] - f1.mean(),
                            "f2": f2[i] - f2.mean(),
                            "noise": rng.normal(0, 0.03),
                        }
                    )
    return _Runners(pd.DataFrame(out))


def wf_rows(runners: _Runners, coef: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """The rows with each fold's board move set by (c1, c2): delta = c1 f1 + c2 f2 + noise."""
    rows: list[dict] = []
    for race_id, race in runners.table.groupby("race_id", sort=True):
        c1, c2 = coef[race["fold"].iloc[0]]
        board11 = race["board11"].to_numpy(dtype=float)
        f1, f2 = race["f1"].to_numpy(dtype=float), race["f2"].to_numpy(dtype=float)
        board6 = log_norm(board11 + c1 * f1 + c2 * f2 + race["noise"].to_numpy(dtype=float))
        rows += race_rows(
            race_id=str(race_id),
            day=race["day"].iloc[0],
            fold=race["fold"].iloc[0],
            o11=TAKE / np.exp(board11),
            o6=TAKE / np.exp(board6),
            lnq11=board11,
            lnq6=board11,
            p11=np.exp(board11),
            p6=np.exp(board11),
            feats={"f1": f1, "f2": f2},
        )
    return frame(rows)


def _forecast(table: pd.DataFrame) -> pd.Series:
    """The forecast the module used, recovered as observed - unexpected, by (race, horse)."""
    keys = pd.MultiIndex.from_arrays(
        [table["race_id"].astype(str), table["horse_id"].astype(str)], names=["race", "horse"]
    )
    values = table["observed"].to_numpy(dtype=float) - table["unexpected"].to_numpy(dtype=float)
    return pd.Series(values, index=keys).sort_index()


def _fold_of(table: pd.DataFrame) -> pd.Series:
    keys = pd.MultiIndex.from_arrays(
        [table["race_id"].astype(str), table["horse_id"].astype(str)], names=["race", "horse"]
    )
    return pd.Series(table["member_fold"].astype(str).to_numpy(), index=keys).sort_index()


def test_the_unexpected_move_uses_an_earlier_fold_forecast_only():
    """The forecast of a fold's moves is fitted on earlier folds only: re-drawing the board moves
    of fold 3 and fold 4 (their own observed moves) leaves folds 2 and 3's forecasts unchanged;
    changing fold 1's relation (f1's sign) changes fold 2 and 3's forecasts; the first fold has
    no forecast (NaN); and the forecast uses the features (it explains most of the move)."""
    module = mi()
    runners = wf_runners()
    base_coef = {f: (0.5, -0.3) for f in WF_FOLDS}
    base = module.move_table(wf_rows(runners, base_coef), features=FEATURES)
    folds = _fold_of(base)
    fc = _forecast(base)

    first = base.loc[base["member_fold"].astype(str) == WF_FOLDS[0], "unexpected"]
    assert len(first) and first.isna().all(), "the first fold has no earlier rows to fit on"
    later = base.loc[base["member_fold"].astype(str).isin(WF_FOLDS[2:])]
    assert later["unexpected"].notna().all(), "every later fold's runner has an unexpected move"
    var_obs = float(np.var(later["observed"].to_numpy(dtype=float)))
    var_unx = float(np.var(later["unexpected"].to_numpy(dtype=float)))
    assert var_unx < 0.25 * var_obs, (
        f"premise: the move is linear in the features, so the forecast explains most of it "
        f"(var observed {var_obs:.3f}, unexpected {var_unx:.3f})"
    )

    own = module.move_table(
        wf_rows(runners, {**base_coef, WF_FOLDS[2]: (-0.4, 0.6), WF_FOLDS[3]: (0.0, 0.9)}),
        features=FEATURES,
    )
    # fold 4's forecast may read fold 3's moves; folds 2 and 3 may read neither
    for fold in WF_FOLDS[1:3]:
        at = (folds == fold).to_numpy()
        np.testing.assert_allclose(
            _forecast(own).to_numpy()[at],
            fc.to_numpy()[at],
            atol=1e-9,
            err_msg=f"fold {fold}'s forecast read its own or a later fold's moves",
        )
    own_obs, base_obs = by_key(own, "observed"), by_key(base, "observed")
    obs_changed = max(abs(own_obs[key] - base_obs[key]) for key in base_obs)
    assert obs_changed > 0.1, "premise: fold 3's and 4's own moves were re-drawn"

    early = module.move_table(
        wf_rows(runners, {**base_coef, WF_FOLDS[0]: (-0.5, -0.3)}), features=FEATURES
    )
    for fold in WF_FOLDS[1:3]:
        at = (folds == fold).to_numpy()
        diff = np.abs(_forecast(early).to_numpy()[at] - fc.to_numpy()[at])
        assert diff.max() > 0.05, f"fold {fold}'s forecast ignores the earlier fold 1"


# --------------------------------------------------------------------------- the stage


def stage_table(
    seed: int,
    *,
    n_races: int,
    beta_r: float,
    beta_m: float,
    beta_x: float,
    folds: tuple[str, ...] = ("2020-01-01",),
) -> pd.DataFrame:
    """Races of 8 runners whose winner is drawn from softmax(ln q_proj6 + b_r r11 + b_m move +
    b_x r11 move); r11 leans on ln q_proj6, so a fit without the offset is biased."""
    rng = np.random.default_rng(seed)
    n = 8
    raw = rng.normal(0, 1, (n_races, n))
    lnq6 = raw - np.log(np.exp(raw).sum(axis=1, keepdims=True))
    r11 = 0.25 * (lnq6 - lnq6.mean(axis=1, keepdims=True)) + rng.normal(0, 0.6, (n_races, n))
    move = rng.normal(0, 0.5, (n_races, n))
    u = lnq6 + beta_r * r11 + beta_m * move + beta_x * r11 * move
    winner = np.argmax(u + rng.gumbel(size=(n_races, n)), axis=1)
    race = np.repeat(np.arange(n_races), n)
    fold = np.array(folds, dtype=object)[np.minimum(race * len(folds) // n_races, len(folds) - 1)]
    won = np.zeros((n_races, n), dtype=int)
    won[np.arange(n_races), winner] = 1
    return pd.DataFrame(
        {
            "race_id": [f"S{r:05d}" for r in race],
            "horse_id": [f"S{r:05d}-{i}" for r in range(n_races) for i in range(n)],
            "member_fold": fold,
            "ln_q_proj6": lnq6.ravel(),
            "r11": r11.ravel(),
            "observed": move.ravel(),
            "won": won.ravel(),
            "win_dividend": np.where(won.ravel() == 1, 100 * TAKE / np.exp(lnq6.ravel()), np.nan),
        }
    )


def _coef(fit) -> dict[str, float]:
    return {str(k): float(v) for k, v in fit.coef.items()}


def test_interaction_design_keeps_both_main_effects():
    """(b) has the terms r11 and move only; (c) has r11, move and r11 x move, ln q_proj6 the
    offset in both. On races drawn with main effects only, (c) recovers both and an interaction
    near 0; on races drawn with a negative move effect and a positive interaction, (c) recovers
    all three (the main effects are not absorbed into the product)."""
    module = mi()
    additive_world = stage_table(1, n_races=6000, beta_r=0.8, beta_m=1.5, beta_x=0.0)
    b = _coef(module.fit_stage(additive_world, design="additive", move="observed"))
    assert set(b) == {"r11", "move"}, f"design (b)'s terms: {sorted(b)}"
    assert b["r11"] == pytest.approx(0.8, abs=0.2) and b["move"] == pytest.approx(1.5, abs=0.3)

    c = _coef(module.fit_stage(additive_world, design="interaction", move="observed"))
    assert set(c) == {"r11", "move", "r11:move"}, f"design (c)'s terms: {sorted(c)}"
    assert c["r11"] == pytest.approx(0.8, abs=0.2) and c["move"] == pytest.approx(1.5, abs=0.3)
    assert abs(c["r11:move"]) < 0.4

    crossed = stage_table(2, n_races=6000, beta_r=0.5, beta_m=-1.0, beta_x=2.0)
    c = _coef(module.fit_stage(crossed, design="interaction", move="observed"))
    assert c["r11"] == pytest.approx(0.5, abs=0.2)
    assert c["move"] == pytest.approx(-1.0, abs=0.3)
    assert 1.0 < c["r11:move"] < 3.0, f"the interaction {c['r11:move']:.2f} (truth 2.0)"

    renamed = crossed.rename(columns={"observed": "unexpected"})
    again = _coef(module.fit_stage(renamed, design="interaction", move="unexpected"))
    for term, value in c.items():
        assert again[term] == pytest.approx(value, abs=1e-6), f"move= picks the column ({term})"


def test_the_stage_is_fitted_on_earlier_folds_only():
    """oof_stage: a fold's p_stage comes from the stage fitted on earlier folds: re-drawing the
    winners of folds 3 and 4 leaves fold 3's p unchanged, changing fold 1's winners changes it;
    the first fold has none; each scored race's p sums to 1."""
    module = mi()
    folds = WF_FOLDS
    table = stage_table(3, n_races=1200, beta_r=0.8, beta_m=1.0, beta_x=0.0, folds=folds)
    fold = table["member_fold"].astype(str).to_numpy()
    for design in ("additive", "interaction"):
        p = np.asarray(module.oof_stage(table, design=design, move="observed"), dtype=float)
        assert p.shape == (len(table),)
        assert np.isnan(p[fold == folds[0]]).all(), "the first fold has no earlier rows"
        scored = fold != folds[0]
        assert np.isfinite(p[scored]).all()
        sums = pd.Series(p[scored]).groupby(table["race_id"].to_numpy()[scored]).sum()
        np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-9)

        redrawn = table.copy()
        late = np.isin(fold, folds[2:])
        rng = np.random.default_rng(11)
        won = redrawn["won"].to_numpy().reshape(-1, 8).copy()
        races = np.flatnonzero(late.reshape(-1, 8)[:, 0])
        won[races] = 0
        won[races, rng.integers(0, 8, len(races))] = 1
        redrawn["won"] = won.ravel()
        q = redrawn["ln_q_proj6"].to_numpy()
        redrawn["win_dividend"] = np.where(won.ravel() == 1, 100 * TAKE / np.exp(q), np.nan)
        p_late = np.asarray(module.oof_stage(redrawn, design=design, move="observed"), float)
        at = fold == folds[2]
        np.testing.assert_allclose(p_late[at], p[at], atol=1e-12, err_msg=design)

        early = table.copy()
        first = (fold == folds[0]).reshape(-1, 8)[:, 0]
        won = early["won"].to_numpy().reshape(-1, 8).copy()
        r11 = early["r11"].to_numpy().reshape(-1, 8)
        won[first] = 0
        won[np.flatnonzero(first), np.argmin(r11[first], axis=1)] = 1  # the lowest r11 wins
        early["won"] = won.ravel()
        early["win_dividend"] = np.where(won.ravel() == 1, 100 * TAKE / np.exp(q), np.nan)
        p_early = np.asarray(module.oof_stage(early, design=design, move="observed"), float)
        assert np.abs(p_early[at] - p[at]).max() > 1e-3, f"{design}: fold 3 ignores fold 1"


def test_stage_bets_take_the_runners_at_or_above_k():
    """(b) and (c) bet Win on a runner when p_stage / q_proj6 >= k (k one number or one per
    row); a NaN k or a NaN p_stage never bets."""
    module = mi()
    q = np.array([0.30, 0.25, 0.20, 0.15, 0.10, 0.30, 0.40, 0.30])
    ratio = np.array([1.30, 0.90, 1.12, 1.04, 2.00, 1.20, 1.07, 0.80])
    table = pd.DataFrame(
        {
            "race_id": ["X"] * 5 + ["Y"] * 3,
            "horse_id": [f"h{i}" for i in range(8)],
            "ln_q_proj6": np.log(q),
            "p_stage": ratio * q,
            "won": [1, 0, 0, 0, 0, 0, 1, 0],
            "win_dividend": [260.0, *[math.nan] * 5, 240.0, math.nan],
            "starter": True,
        }
    )
    for k in (1.0, 1.05, 1.1, 1.25, 3.0):
        got = module.stage_bets(table, k=k)
        want = {f"h{i}" for i in range(8) if ratio[i] >= k}
        assert set(got["horse_id"].astype(str)) == want, f"k={k}"
    per_row = np.array([1.5, 1.0, 1.1, math.nan, 1.9, 1.3, 1.0, 0.5])
    got = module.stage_bets(table, k=per_row)
    assert set(got["horse_id"].astype(str)) == {"h2", "h4", "h6", "h7"}
    gaps = table.assign(p_stage=np.where(np.arange(8) == 4, np.nan, table["p_stage"]))
    assert "h4" not in set(module.stage_bets(gaps, k=1.0)["horse_id"].astype(str))


# --------------------------------------------------------------------------- the family


def test_the_family_counts_two_n_plus_three_variants():
    """The protocol's count: N designs freeze 2N + 3 variants (N candidates, N placebos, the
    incumbent, one nested selector, one combined C4 evaluation); N = 3 here, 9 variants."""
    module = mi()
    assert tuple(module.DESIGNS) == ("fixed_gate", "additive", "interaction")
    assert tuple(module.MOVES) == ("observed", "projected", "unexpected")
    assert tuple(module.COUNTED_MOVES) == ("observed", "unexpected")
    assert len(set(module.ERA_VARIANTS)) == 3
    spec = module.move_spec()
    assert spec.family_id == module.FAMILY and tuple(spec.designs) == module.DESIGNS
    for designs, want in (
        (module.DESIGNS, 9),
        (("additive", "interaction"), 7),
        (("interaction",), 5),
    ):
        assert module.counted_variants(module.move_spec(designs=designs)) == want, designs
    bodies = {
        str(sorted(module.family_spec(module.move_spec(**o)).items()))
        for o in ({}, {"seed": 1}, {"designs": ("additive", "interaction")})
    }
    assert len(bodies) == 3, "the frozen spec differs with the seed and the designs"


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


def run_rows(seed: int = 1068, races_per_day: int = 10) -> pd.DataFrame:
    """Races with a planted model signal s (the stack's p leans on it, the winner too) and a
    board move partly driven by s; a holdout day's winners pay a fortune, so a run that read them
    would differ."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for fold in RUN_FOLDS:
        for day in _run_days(fold):
            for r in range(races_per_day):
                n = int(rng.integers(7, 11))
                a = rng.normal(0, 1, n)
                s = rng.normal(0, 1, n)
                lnq11 = log_norm(a)
                board11 = log_norm(a + rng.normal(0, 0.1, n))
                f2 = rng.normal(0, 1, n)
                delta = 0.1 * f2 + 0.15 * s + rng.normal(0, 0.1, n)
                board6 = log_norm(board11 + delta)
                lnq6 = log_norm(lnq11 + delta + rng.normal(0, 0.05, n))
                winner = int(np.argmax(lnq6 + 0.5 * s + rng.gumbel(size=n)))
                held = day in LATE_HOLDOUT
                dividend = 1_000_000.0 if held else max(110.0, 100 * TAKE / math.exp(lnq6[winner]))
                rows += race_rows(
                    race_id=f"R{day:%Y%m%d}{r:02d}",
                    day=day,
                    fold=fold,
                    o11=TAKE / np.exp(board11),
                    o6=TAKE / np.exp(board6),
                    lnq11=lnq11,
                    lnq6=lnq6,
                    p11=np.exp(log_norm(lnq11 + 0.6 * s)),
                    p6=np.exp(log_norm(lnq6 + 0.6 * s)),
                    feats={"f1": lnq11, "f2": f2},
                    winner=winner,
                    dividend=round(dividend, -1),
                )
    return frame(rows)


def run_spec(**overrides):
    fields = dict(
        features=FEATURES,
        k_grid=(1.0, 1.05, 1.1, 1.2, 1.5),
        n_min=5,
        n_boot=50,
        seed=1068,
    )
    return mi().move_spec(**(fields | overrides))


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
    module = mi()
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
    """The run on every row (holdout days included) and on the development rows alone."""
    rows = run_rows()
    days = {d for d in rows["race_date"]}
    for day in LATE_HOLDOUT:
        assert is_holdout_day("japan", day), f"premise: {day} is a holdout day"
    for day in days - set(LATE_HOLDOUT):
        assert not is_holdout_day("japan", day), f"premise: {day} is a development day"
    dev = rows.loc[~rows["race_date"].isin(LATE_HOLDOUT)].reset_index(drop=True)
    full = _do_run(tmp_path_factory.mktemp("full"), rows)
    only_dev = _do_run(tmp_path_factory.mktemp("dev"), dev)
    return {"rows": rows, "full": full, "dev": only_dev}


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
    module = mi()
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
    """D14: a run on rows with two holdout days (whose winners pay 1,000,000 yen) records exactly
    what a run on the development rows alone records, variant for variant; its report names no
    holdout race; the holdout is never opened (LockedHoldout.open raises in the run)."""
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


def test_every_role_is_a_record_and_a_leaderboard_row(runs):
    """Every design, placebo, incumbent, selector and C4 evaluation (and the descriptive and era
    rows) is a record of the family, and every record is a leaderboard row
    `<family_id>/<variant>`."""
    run = runs["full"]
    records = family_records(run)
    roles = {r.params.get("role") for r in records}
    assert roles <= set(ROLES), f"unknown roles {roles - set(ROLES)}"
    assert set(ROLES) <= roles, f"missing roles {set(ROLES) - roles}"
    assert len({r.variant for r in records}) == len(records), "variants are unique"
    designs = {r.params.get("design") for r in records if r.params.get("role") == "design"}
    assert designs == set(mi().DESIGNS), f"every design is a candidate record: {designs}"
    family = run_spec().family_id
    options = {row.option_id for row in legacy_rows(run.registry) if row.family_id == family}
    missing = {f"{family}/{r.variant}" for r in records} - options
    assert not missing, f"records without a leaderboard row: {sorted(missing)[:5]}"


def test_three_move_definitions_are_reported_separately(runs):
    """Each of (b) and (c) runs on each move definition as its own record; the projected move is
    only ever descriptive, never a counted candidate."""
    module = mi()
    records = family_records(runs["full"])
    seen = {(r.params.get("design"), r.params.get("move")) for r in records}
    for design in ("additive", "interaction"):
        for move in module.MOVES:
            assert (design, move) in seen, f"no record of {design} on the {move} move"
    projected = [r for r in records if r.params.get("move") == "projected"]
    assert projected and all(r.params.get("role") == "descriptive" for r in projected)
    counted = {r.params.get("move") for r in records if r.params.get("role") == "design"}
    assert counted <= set(module.COUNTED_MOVES) | {None}, counted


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


def test_interaction_gain_over_additive_is_reported_with_its_ci(runs):
    """For each counted move the interaction design's paired gain over the additive design (main
    effects kept, the same move) is reported with its CI."""
    module = mi()
    records = family_records(runs["full"])
    pairings = runs["full"].result.pairings

    def variant(design: str, move: str) -> str:
        hits = [
            r.variant
            for r in records
            if r.params.get("design") == design
            and r.params.get("move") == move
            and r.params.get("role") in ("design", "descriptive")
        ]
        assert len(hits) == 1, f"one record of {design} on {move}, got {hits}"
        return hits[0]

    for move in module.COUNTED_MOVES:
        row = _pairing(pairings, variant("interaction", move), variant("additive", move))
        _finite_ci(row, f"interaction vs additive ({move})")


def test_each_era_variant_is_tested_against_its_base_design(runs):
    """Owner, 2026-12-01: the era term, recency weighting and the effect x year are each a
    counted variant tested against the same design without them, with its CI."""
    module = mi()
    records = family_records(runs["full"])
    variants = {r.variant for r in records}
    era = [r for r in records if r.params.get("role") == "era"]
    assert {r.params.get("era") for r in era} == set(module.ERA_VARIANTS)
    pairings = runs["full"].result.pairings
    for record in era:
        base = record.params.get("base")
        assert base in variants and base != record.variant, f"{record.variant}'s base {base}"
        _pairing(pairings, record.variant, base)
