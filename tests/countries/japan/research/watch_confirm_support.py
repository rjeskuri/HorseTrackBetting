"""Synthetic races, hand-built boards and reference maths for #1045's tests
(test_watch_confirm.py). Every value is made up (D21).

- `make_world`: ensemble_support's world (the mining harness frame and the board and form members
  in the member format) on its days (2014-06 to 2021-06, the scored stack folds 2020-Q1 on) plus
  five late meetings: three development days (`LATE_DEV`) and two days Japan's committed holdout
  marks (`LATE_HOLDOUT`, D14), so a run drops the latter and still reads the former.
- `rows_with_p`: the frame's rows at T-11 and T-6 with a member's p beside them, the rules' input.
- `hand_built`: two races whose ratio p / q_proj and crowd move are set by hand: the ticket's
  A/B/C race and a second race F/G/H, each with a filler runner taking the rest of the shares, so
  p and q_proj are distributions at every checkpoint. `with_late=True` adds an adversarial board
  after T-6 (T-2) and adversarial final odds (ln_q_final) whose moves run the other way.
- `wf_rows`: rows of five walk-forward folds with planted winners, so the best k differs by fold.
- `own_*`: the tests' own rule sets, settlement and walk-forward picks, from first principles
  (never the module under test).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import date, timedelta

import ensemble_support as S
import numpy as np
import pandas as pd

FAMILY = "japan-watch-confirm-v1"
STACK_FAMILY = "japan-ensemble-c4-v2"
STACK = "stack_c4_v2"
WATCH, CONFIRM = 11, 6
LEDGER = (
    "family_id",
    "option_id",
    "race_id",
    "race_date",
    "meeting_id",
    "checkpoint",
    "pool",
    "combination",
    "stake",
    "paid",
    "placebo",
)
# Japan's holdout (config/holdout.yaml, seeded half of race days from 2026-11-28): these days are
# development and holdout respectively; the tests assert it with `is_holdout_day` before relying
# on it.
LATE_DEV = (date(2026, 10, 3), date(2026, 11, 28), date(2026, 11, 30))
LATE_HOLDOUT = (date(2026, 11, 29), date(2026, 12, 1))
RULE_COLUMNS = ("race_id", "horse_id", "meeting_id", "race_date", "checkpoint", "p", "ln_q_proj")
OUTCOME_COLUMNS = ("won", "win_dividend")


# --------------------------------------------------------------------------- the world


def world_days(*, late: bool = True) -> list[date]:
    days = S.race_days()
    return days + sorted(LATE_DEV + LATE_HOLDOUT) if late else days


def make_world(*, seed: int, late: bool = True, races_per_meeting: int = 4) -> S.World:
    """Both members carry a planted signal (board 1.2, form 0.6), so the stack moves p well away
    from the crowd's projection."""
    return S.make_world(
        seed=seed,
        beta_board=1.2,
        beta_form=0.6,
        days=world_days(late=late),
        races_per_meeting=races_per_meeting,
    )


def race_dates(frame: pd.DataFrame) -> dict[str, date]:
    first = frame.drop_duplicates("race_id")
    return dict(zip(first["race_id"].astype(str), first["race_date"], strict=True))


def rows_with_p(world: S.World, stem: str, *, races: Iterable[str] | None = None) -> pd.DataFrame:
    """The frame's rows at T-11 and T-6 with member `<stem>-t<k>`'s p at each checkpoint."""
    frame = world.frame
    if races is not None:
        frame = frame.loc[frame["race_id"].isin(list(races))]
    parts = []
    for cp in (WATCH, CONFIRM):
        preds = world.members.loc[world.members["member"] == f"{stem}-t{cp}"]
        parts.append(S.at_checkpoint(frame, cp, preds))
    out = pd.concat(parts, ignore_index=True)
    return out.drop(columns=["ln_q_final"]).reset_index(drop=True)


# --------------------------------------------------------------------------- hand-built races

HB_DAY = date(2020, 3, 1)
# race -> meeting, filler, winner (letter, yen per 100) and per named runner:
# (q_proj at T-11, ratio at T-11, move m = ln_q_proj(T-6) - ln_q_proj(T-11), ratio at T-6)
HAND = {
    "HB-R1": {
        "meeting": "HB-M1",
        "filler": "D",
        "winner": ("A", 480.0),
        "horses": {
            "A": (0.20, 1.12, +0.05, 1.11),
            "B": (0.20, 1.12, -0.03, 1.13),
            "C": (0.20, 1.02, +0.10, 1.30),
        },
    },
    "HB-R2": {
        "meeting": "HB-M2",
        "filler": "I",
        "winner": ("H", 350.0),
        "horses": {
            "F": (0.25, 1.15, +0.04, 1.05),
            "G": (0.25, 1.20, -0.02, 1.05),
            "H": (0.25, 1.11, +0.03, 1.12),
        },
    },
}


def horse_id(race: str, letter: str) -> str:
    return f"{race}-{letter}"


def letters(keys: Iterable[tuple[str, str]]) -> set[str]:
    """(race_id, horse_id) keys of the hand-built races as their runner letters."""
    return {str(h).rsplit("-", 1)[1] for _, h in keys}


def _race_rows(race: str, spec: Mapping, *, with_late: bool) -> list[dict]:
    named = spec["horses"]
    filler = spec["filler"]
    ln11 = {h: math.log(v[0]) for h, v in named.items()}
    shares = {
        WATCH: {h: math.exp(ln11[h]) for h in named},
        CONFIRM: {h: math.exp(ln11[h] + named[h][2]) for h in named},
    }
    ratios = {
        WATCH: {h: v[1] for h, v in named.items()},
        CONFIRM: {h: v[3] for h, v in named.items()},
    }
    ln_proj = {WATCH: dict(ln11), CONFIRM: {h: ln11[h] + named[h][2] for h in named}}
    # the final odds and a board after T-6 (T-2) move every named runner the other way, and the
    # T-2 ratio sits around 1.1 so a rule reading it would flag other runners
    final = {h: ln11[h] - 3.0 * named[h][2] for h in named}
    if with_late:
        shares[2] = {h: math.exp(ln11[h] - 2.0 * named[h][2]) for h in named}
        ln_proj[2] = {h: ln11[h] - 2.0 * named[h][2] for h in named}
        ratios[2] = {h: 2.2 - named[h][3] for h in named}
    final_filler = math.log(1.0 - sum(math.exp(v) for v in final.values()))
    winner, dividend = spec["winner"]
    rows = []
    for cp in shares:
        q = shares[cp]
        q_fill = 1.0 - sum(q.values())
        p = {h: ratios[cp][h] * q[h] for h in named}
        p_fill = 1.0 - sum(p.values())
        assert q_fill > 0.05 and p_fill > 0.05, (race, cp)
        for h in [*named, filler]:
            rows.append(
                {
                    "race_id": race,
                    "horse_id": horse_id(race, h),
                    "meeting_id": spec["meeting"],
                    "race_date": HB_DAY,
                    "checkpoint": cp,
                    "p": p[h] if h in named else p_fill,
                    "ln_q_proj": ln_proj[cp][h] if h in named else math.log(q_fill),
                    "won": h == winner,
                    "win_dividend": dividend if h == winner else math.nan,
                    "ln_q_final": final[h] if h in named else final_filler,
                }
            )
    return rows


def hand_built(*, with_late: bool = False) -> pd.DataFrame:
    """The hand-built races at T-11 and T-6; with `with_late`, also the adversarial T-2 board and
    the column ln_q_final (without it, no ln_q_final column at all)."""
    rows = [r for race, spec in HAND.items() for r in _race_rows(race, spec, with_late=with_late)]
    out = pd.DataFrame(rows)
    out["checkpoint"] = out["checkpoint"].astype(np.int64)
    if not with_late:
        out = out.drop(columns=["ln_q_final"])
    return out


# --------------------------------------------------------------------------- own reference maths


def ratio(rows: pd.DataFrame) -> np.ndarray:
    return rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))


def paired_boards(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per runner at both T-11 and T-6: ratio_11, ratio_6, m, won, win_dividend."""
    keep = ["race_id", "horse_id", "ratio", "ln_q_proj", "won", "win_dividend"]
    boards = {}
    for cp in (WATCH, CONFIRM):
        at = rows.loc[rows["checkpoint"].to_numpy() == cp]
        boards[cp] = at.assign(ratio=ratio(at))[keep]
    both = boards[WATCH].merge(
        boards[CONFIRM][["race_id", "horse_id", "ratio", "ln_q_proj"]],
        on=["race_id", "horse_id"],
        suffixes=("_11", "_6"),
        validate="one_to_one",
    )
    return both.assign(m=both["ln_q_proj_6"] - both["ln_q_proj_11"])


def _keys(table: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(table["race_id"].astype(str), table["horse_id"].astype(str), strict=True))


def own_watch_confirm(
    rows: pd.DataFrame, *, k_w: float, c: float | None, still_flagged: bool
) -> set[tuple[str, str]]:
    both = paired_boards(rows)
    keep = both["ratio_11"].to_numpy() >= k_w
    if c is not None:
        keep &= both["m"].to_numpy() > c
    if still_flagged:
        keep &= both["ratio_6"].to_numpy() >= k_w
    return _keys(both.loc[keep])


def own_crowd_move(rows: pd.DataFrame, *, c: float) -> set[tuple[str, str]]:
    both = paired_boards(rows)
    return _keys(both.loc[both["m"].to_numpy() > c])


def own_payout(rows: pd.DataFrame, keys: set[tuple[str, str]]) -> float:
    """Yen returned by 100-yen Win bets on `keys`: the win_dividend of each winner among them."""
    at = rows.loc[rows["checkpoint"].to_numpy() == WATCH]
    hit = [
        k in keys for k in zip(at["race_id"].astype(str), at["horse_id"].astype(str), strict=True)
    ]
    won = at.loc[np.array(hit, dtype=bool) & at["won"].to_numpy(dtype=bool)]
    return float(won["win_dividend"].to_numpy(dtype=float).sum())


def own_return(rows: pd.DataFrame, k: float) -> tuple[int, float]:
    """Win 100 yen on every row with ratio >= k at win_dividend: (bets, return per 100 yen)."""
    bet = ratio(rows) >= k
    n = int(bet.sum())
    if n == 0:
        return 0, math.nan
    won = bet & rows["won"].to_numpy(dtype=bool)
    returned = float(np.nansum(rows["win_dividend"].to_numpy(dtype=float)[won]))
    return n, 100.0 * returned / (100.0 * n)


def own_picks(
    rows: pd.DataFrame, ks: Iterable[float], n_min: int, *, unconstrained: bool = False
) -> dict[str, float | None]:
    """Per fold (member_fold, ISO order) the k with the highest return per 100 yen over the
    earlier folds' rows among the ks with at least n_min bets there; None when no k qualifies
    (the first fold always)."""
    folds = sorted(set(rows["member_fold"].astype(str)))
    labels = rows["member_fold"].astype(str).to_numpy()
    picks: dict[str, float | None] = {}
    for fold in folds:
        earlier = rows.loc[labels < fold]
        best, best_ret = None, -math.inf
        for k in ks:
            n, ret = own_return(earlier, float(k))
            if n == 0 or (n < n_min and not unconstrained):
                continue
            if ret > best_ret:
                best, best_ret = float(k), ret
        picks[fold] = best
    return picks


def own_pick_margin(rows: pd.DataFrame, ks: Iterable[float], n_min: int) -> float:
    """The smallest gap, over folds, between the best and second-best qualifying return (inf when
    a fold has fewer than two): a premise that no pick is a tie."""
    folds = sorted(set(rows["member_fold"].astype(str)))
    labels = rows["member_fold"].astype(str).to_numpy()
    gap = math.inf
    for fold in folds:
        earlier = rows.loc[labels < fold]
        rets = []
        for k in ks:
            n, ret = own_return(earlier, float(k))
            if n >= max(n_min, 1):
                rets.append(ret)
        if len(rets) >= 2:
            top = sorted(rets, reverse=True)
            gap = min(gap, top[0] - top[1])
    return gap


def own_walk_forward(rows: pd.DataFrame, picks: Mapping[str, float | None]) -> tuple[int, float]:
    """Each fold's rows bet at its pick (no bet without one): (bets, return per 100 yen)."""
    labels = rows["member_fold"].astype(str).to_numpy()
    n_all, paid = 0, 0.0
    for fold, k in picks.items():
        if k is None:
            continue
        sub = rows.loc[labels == fold]
        n, ret = own_return(sub, float(k))
        if n:
            n_all += n
            paid += ret * n
    return n_all, (paid / n_all if n_all else math.nan)


# --------------------------------------------------------------------------- walk-forward rows

WF_FOLDS = ("2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01", "2021-01-01")
# with this seed the honest picks are None, 1.2, 1.3, 1.1, 1.05 (n_min binds on the second fold,
# where 1.3 has the best return on too few bets) and the redraw moves the last one; a pick that
# read its own fold would differ from the first fold on
WF_SEED = 28
WF_KS = (1.0, 1.05, 1.1, 1.15, 1.2, 1.3)
WF_N_MIN = 100
# the ratio band each fold's planted winners come from: the best k moves from fold to fold
WF_BANDS = ((1.3, 1.4), (1.1, 1.15), (1.2, 1.3), (1.05, 1.1), (1.15, 1.2))
WF_PERTURBED_BANDS = ((1.3, 1.4), (1.1, 1.15), (1.2, 1.3), (0.8, 1.0), (1.3, 1.4))


def wf_rows(
    *,
    seed: int,
    bands: tuple[tuple[float, float], ...] = WF_BANDS,
    redraw_from: int | None = None,
    redraw_seed: int = 0,
) -> pd.DataFrame:
    """Five folds x 6 meetings x 8 races x 8 runners at one checkpoint: ratio uniform on
    [0.8, 1.4] with q_proj = 1/8, the winner from the fold's band with probability 0.8 (else any
    runner), its dividend 300 to 900 yen. With `redraw_from`, the outcomes (won, win_dividend) of
    that fold and every later one are drawn again from `redraw_seed` (and `bands` there); the
    boards (ratios) stay, and so does every row of the earlier folds."""
    rng = np.random.default_rng(seed)
    out = []
    for f, fold in enumerate(WF_FOLDS):
        start = date.fromisoformat(fold)
        lo, hi = bands[f]
        for m in range(6):
            day = start + timedelta(days=7 * m + 5)
            meeting = f"WF-M{f}{m}"
            for r in range(8):
                race = f"{meeting}-R{r}"
                ratios = rng.uniform(0.8, 1.4, 8)
                draws = rng.random(), int(rng.integers(0, 8)), int(rng.integers(0, 8))
                dividend = 10.0 * float(rng.integers(30, 91))
                if redraw_from is not None and f >= redraw_from:
                    alt = np.random.default_rng([redraw_seed, f, m, r])
                    draws = alt.random(), int(alt.integers(0, 8)), int(alt.integers(0, 8))
                    dividend = 10.0 * float(alt.integers(30, 91))
                pick, any_runner, which = draws
                in_band = np.flatnonzero((ratios >= lo) & (ratios < hi))
                band_runner = int(in_band[which % len(in_band)]) if len(in_band) else -1
                winner = band_runner if (pick < 0.8 and band_runner >= 0) else any_runner
                won = np.arange(8) == winner
                out.append(
                    pd.DataFrame(
                        {
                            "race_id": race,
                            "horse_id": [f"{race}-H{i}" for i in range(8)],
                            "meeting_id": meeting,
                            "race_date": day,
                            "checkpoint": np.full(8, WATCH, dtype=np.int64),
                            "member_fold": fold,
                            "p": ratios / 8.0,
                            "ln_q_proj": np.full(8, math.log(1.0 / 8.0)),
                            "won": won,
                            "win_dividend": np.where(won, dividend, np.nan),
                        }
                    )
                )
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- perturbations


def redraw_outcomes(frame: pd.DataFrame, *, after: date, proj_after: date) -> pd.DataFrame:
    """The frame with every race after `after` won by its longest shot on the final price (its
    dividend priced from it) and ln_q_final shifted, and every race after `proj_after` projected
    differently too (ln_q_proj); the rows of earlier races are untouched."""
    out = frame.copy()
    day = np.array([d > after for d in out["race_date"]], dtype=bool)
    late = np.array([d > proj_after for d in out["race_date"]], dtype=bool)
    rng = np.random.default_rng(1045)
    for _, idx in out.loc[day].groupby("race_id", sort=False).groups.items():
        sub = out.loc[idx]
        first = sub.drop_duplicates("horse_id")
        ln_q = first["ln_q_final"].to_numpy(dtype=float)
        shifted = ln_q + rng.normal(0.0, 0.3, len(ln_q))
        shifted = dict(zip(first["horse_id"], shifted - np.log(np.exp(shifted).sum()), strict=True))
        winner = first["horse_id"].to_numpy()[int(np.argmin(ln_q))]
        horses = sub["horse_id"].to_numpy()
        won = horses == winner
        q_win = math.exp(shifted[winner])
        out.loc[idx, "won"] = won
        out.loc[idx, "ln_q_final"] = [shifted[h] for h in horses]
        out.loc[idx, "win_dividend"] = np.where(won, np.floor(80.0 / q_win / 10.0) * 10.0, np.nan)
    for _, idx in out.loc[late].groupby(["race_id", "checkpoint"], sort=False).groups.items():
        proj = out.loc[idx, "ln_q_proj"].to_numpy(dtype=float) + rng.normal(0.0, 0.4, len(idx))
        out.loc[idx, "ln_q_proj"] = proj - np.log(np.exp(proj).sum())
    out["won"] = out["won"].astype(bool)
    return out
