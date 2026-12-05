"""When does the stack's flag become useful? (#1134, epic #1136): the family `japan-flag-timing-v1`,
`horsetrack japan flag-timing freeze|run`.

The owner (2026-12-04): "our model flag works better when joined with t-x time instead of t-11 PLUS
seeing the rate of odd change". At which decision minute k (`KS`: 15, 11, 10 .. 1 before the post)
does the v2 stack's flag carry the most value against the final price, and does the board's rate
of change add to it? On Team-Nave's Win boards (the frame blocks `tn_late_t<k>`, #1130), with the
frozen incumbent's out-of-fold exports at T-11 and T-6 (#1045's flat `stack_c4_v2_flat_r100q0`).
The null, the starting point: no k beats the takeout and the rate adds nothing.

- `p_source(k)`: the export whose p is used at k, the latest whose checkpoint is at or before
  post - k (T-11 for 11 >= k >= 7, T-6 for k <= 6); k = 15 precedes both and takes T-11, its rows
  look-ahead and never playable. k = 1 is too late to place: shown, never ranked.
- `board_table(frame, members, *, k)`: one row per runner priced on the race's k board (has_ 1, a
  positive Win price), joined to that export: p, ln_q (1/O normalised over the board's priced
  runners), r = p / q_k, rho = ln p - ln q_k, rate_prev (the move into the k board from the race's
  Win snapshot just before it, per minute between their stamps) and rate_window ((ln q_k - ln q_k')
  / (k' - k), k' the next earlier k). A race without a k board is dropped at k, never filled.
  With `placebo_seed`, the residual ln p - ln q_src (q_src the race's board at p_source(k)) is
  permuted among each race's runners. `confirm_table(frame, members, *, k2)`: r11 and the move
  m = ln q_k2 - ln q_11 on the runners priced on both boards.
- The stage (`fit_stage`, `oof_stage`): `models.meta`'s conditional logit, the offset at
  coefficient 1, per stack fold on the earlier folds' rows up to the protocol's 7-day embargo.

The 68 variants (`variant_count`): per k `flag@k` (Win on r_k >= k_w, k_w each stack fold's
walk-forward k), `flag_placebo@k`, `rate@k` (the stage ln q_k + rho + rate terms, which nests the
flag, bet at p_stage / q_k >= its own k_w) and `rate_placebo@k` (the rate terms permuted within
race), and per k2 = 10 .. 1 `confirm@11->k2` (flag@11's watch, bet at k2 when m > c) and
`confirm_placebo@11->k2` (m permuted within race). Every bet is Win ¥100 at the final dividend, a
runner scratched after the decision refunded, capped at the ¥30,000 race day before settlement.
The flag and rate roles also carry their stage's out-of-fold winner information at ln q_final.

`run` refuses (`FamilyNotFrozen`) before it reads anything unless the family is frozen with exactly
`family_spec(spec)`; drops holdout days and jump races; appends one licensed record per variant
(Team-Nave is withheld) and writes the private report through `write_report`. Nothing here places
or sizes a bet.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from horsetrack.core import env, paths
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import LicensedOutputInRepo, is_inside, write_report
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.frame.blocks import tn_late
from horsetrack.countries.japan.models import meta
from horsetrack.countries.japan.research import ensemble, mining
from horsetrack.countries.japan.research import late_confirm as lc
from horsetrack.countries.japan.research import late_innovation as li
from horsetrack.countries.japan.research import move_interaction as mi
from horsetrack.countries.japan.research import watch_confirm as wc
from horsetrack.countries.japan.research.member_filter import Gain, paired_gain

COUNTRY, TICKET = "japan", 1134
FAMILY = "japan-flag-timing-v1"
KS = tn_late.KS  # 15, 11, 10 .. 1: the decision minutes before the post
EARLIER = dict(zip(KS[1:], KS[:-1], strict=True))  # k -> k', the next earlier decision minute
EXPORTS = (11, 6)  # the incumbent's out-of-fold exports, by checkpoint
WATCH = 11
CONFIRM_KS = tuple(k for k in KS if k < WATCH)
TOO_LATE = min(KS)  # k = 1: too late to place
INCUMBENT = lc.INCUMBENT
MOVE_C = lc.MOVE_C
STAGE_RIDGE = mi.STAGE_RIDGE
FLAG_TERMS = ("rho",)
RATE_TERMS = ("rho", "rate_prev", "rate_window")
BOARD_ROLES = ("flag", "flag_placebo", "rate", "rate_placebo")
CONFIRM_ROLES = ("confirm", "confirm_placebo")
STAKE, POOL, FOLD = wc.STAKE, wc.POOL, wc.FOLD
FOLD_SCHEME = "walk_forward:stack-folds"
SOURCES = ("teamnave", "jravan", "jrdb")
KEYS = ("race_id", "horse_id")
_KEY_TYPES = {"race_id": object, "horse_id": object}
CARRIED = (
    "race_date", "meeting_id", "venue", "race_no", "horse_no", "post_utc", "won", "win_dividend",
    mining.STARTER, "ln_q_final",
)  # fmt: skip
SEED_OFFSET = {"flag": 0, "rate": 100, "confirm": 200}  # placebo seed = spec.seed + offset + k
NOT_PLAYABLE = {
    TOO_LATE: f"k = {TOO_LATE}: too late to place (not playable)",
    max(KS): f"k = {max(KS)}: the T-{WATCH} p is not yet available at post - {max(KS)} "
    "(look-ahead, not playable)",
}
HYPOTHESIS = (
    "the v2 stack's flag (p / q_k >= k_w) carries more value against the final price at some "
    "decision minute between T-15 and T-1 than at T-11, and the board's rate of change into the k "
    "board adds to it; the null, the starting point: no k beats the takeout, the rate adds nothing"
)
TOP = lc.TOP

FamilyNotFrozen = wc.FamilyNotFrozen


def _k(k) -> int:
    if isinstance(k, bool) or int(k) != k or int(k) not in KS:
        raise ValueError(f"k must be one of {KS}, got {k!r}")
    return int(k)


def p_source(k: int) -> int:
    """The export whose p is used at decision minute k: the latest whose checkpoint is at or
    before post - k; T-11 at k = 15, which precedes both (look-ahead)."""
    k = _k(k)
    return min((cp for cp in EXPORTS if cp >= k), default=max(EXPORTS))


def playable(k: int) -> bool:
    return _k(k) not in NOT_PLAYABLE


def lookahead(k: int) -> bool:
    return _k(k) > max(EXPORTS)


def rate_terms(k: int) -> tuple[str, ...]:
    """The rate stage's terms at k: rate_prev alone at k = 15, which has no earlier board."""
    return RATE_TERMS if _k(k) in EARLIER else RATE_TERMS[:2]


# --------------------------------------------------------------------------- the tables


def _floats(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _codes(frame: pd.DataFrame) -> tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(frame["race_id"].astype(str).to_numpy(dtype=object))
    return codes, len(uniques)


def _ln_shares(odds: np.ndarray, priced: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    """ln of 1/odds normalised over each race's priced rows; NaN elsewhere."""
    inverse = np.where(priced, 1.0 / np.where(priced, odds, 1.0), 0.0)
    total = np.bincount(codes, weights=inverse, minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(priced, np.log(inverse / total[codes]), np.nan)


def _priced(frame: pd.DataFrame, k: int, column: str = "win_odds") -> tuple[np.ndarray, np.ndarray]:
    """The k block's `column` and where it prices a runner (has_ 1, a positive finite price)."""
    name = f"tn_late_t{k}"
    odds = _floats(frame[f"{name}_{column}"])
    has = _floats(frame[f"has_{name}"]) == 1
    with np.errstate(invalid="ignore"):
        return odds, has & np.isfinite(odds) & (odds > 0)


def _ln_q(frame: pd.DataFrame, k: int, codes: np.ndarray, n: int) -> np.ndarray:
    return _ln_shares(*_priced(frame, k), codes, n)


def _board(frame: pd.DataFrame, k: int) -> dict[str, np.ndarray]:
    """Frame-aligned: where the k board prices a runner, ln_q, rate_prev and rate_window."""
    codes, n = _codes(frame)
    odds, priced = _priced(frame, k)
    ln_q = _ln_shares(odds, priced, codes, n)
    ln_prev = _ln_shares(*_priced(frame, k, "prev_win_odds"), codes, n)
    name = f"tn_late_t{k}"
    gap = pd.to_datetime(frame[f"{name}_stamp_utc"], utc=True) - pd.to_datetime(
        frame[f"{name}_prev_stamp_utc"], utc=True
    )
    minutes = gap.dt.total_seconds().to_numpy(dtype=float, na_value=np.nan) / 60.0
    with np.errstate(invalid="ignore"):
        rate_prev = (ln_q - ln_prev) / np.where(minutes > 0, minutes, np.nan)
    rate_window = np.full(len(frame), np.nan)
    if k in EARLIER:
        rate_window = (ln_q - _ln_q(frame, EARLIER[k], codes, n)) / (EARLIER[k] - k)
    return {"priced": priced, "ln_q": ln_q, "rate_prev": rate_prev, "rate_window": rate_window}


def _export(members: Mapping[int, pd.DataFrame], cp: int) -> pd.DataFrame:
    member = members[cp]
    out = pd.DataFrame(
        {
            "race_id": member["race_id"].astype(str).to_numpy(dtype=object),
            "horse_id": member["horse_id"].astype(str).to_numpy(dtype=object),
            "member_fold": member["member_fold"].astype(str).to_numpy(dtype=object),
            "p": member["p"].to_numpy(dtype=float),
        }
    )
    return out.astype(_KEY_TYPES)


def _rows(frame: pd.DataFrame, at: np.ndarray, k: int) -> pd.DataFrame:
    """The frame's rows `at`: the keys, the carried labels and spine, the k board's avail time
    and post-close flag."""
    name = f"tn_late_t{k}"
    renamed = {f"{name}_avail_utc": "avail_utc", f"{name}_post_close": "post_close"}
    keep = [c for c in (*CARRIED, *renamed) if c in frame.columns]
    out = frame.iloc[at][keep].reset_index(drop=True).rename(columns=renamed)
    return out.assign(
        race_id=frame["race_id"].astype(str).to_numpy(dtype=object)[at],
        horse_id=frame["horse_id"].astype(str).to_numpy(dtype=object)[at],
    ).astype(_KEY_TYPES)


def _joined(rows: pd.DataFrame, members, cp: int) -> pd.DataFrame:
    return rows.merge(_export(members, cp), on=list(KEYS), how="inner", validate="one_to_one")


def board_table(
    frame: pd.DataFrame, members: Mapping[int, pd.DataFrame], *, k: int, placebo_seed=None
) -> pd.DataFrame:
    """One row per runner priced on the k board of each race that has one, joined to the
    `p_source(k)` export (module docstring); with `placebo_seed`, p from the residual against the
    race's p_source board permuted within the race (a race whose priced runners are not all priced
    there takes the k board as its base), ln_q and the rate columns unchanged."""
    k = _k(k)
    board = _board(frame, k)
    at = np.flatnonzero(board["priced"])
    rows = _rows(frame, at, k).assign(
        ln_q=board["ln_q"][at],
        rate_prev=board["rate_prev"][at],
        rate_window=board["rate_window"][at],
    )
    if placebo_seed is not None:
        codes, n = _codes(frame)
        rows["_ln_src"] = _ln_q(frame, p_source(k), codes, n)[at]
    out = _joined(rows, members, p_source(k))
    p, ln_q = out["p"].to_numpy(dtype=float), out["ln_q"].to_numpy(dtype=float)
    if placebo_seed is not None:
        codes, n = _codes(out)
        src = out["_ln_src"].to_numpy(dtype=float)
        whole = np.bincount(codes, weights=~np.isfinite(src), minlength=n)[codes] == 0
        base = np.where(whole, src, ln_q)
        with np.errstate(divide="ignore", invalid="ignore"):
            resid = np.log(p) - base
        moved = permute_within_race(out.assign(_resid=resid), ["_resid"], seed=placebo_seed)
        raw = np.exp(base + moved["_resid"].to_numpy(dtype=float))
        p = raw / np.bincount(codes, weights=raw, minlength=n)[codes]
        out = out.drop(columns="_ln_src").assign(p=p)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["r"] = p / np.exp(ln_q)
        out["rho"] = np.log(p) - ln_q
    first = ["race_id", "horse_id", "member_fold", "p", "ln_q", "r", "rho", "rate_prev"]
    return out[
        [*first, "rate_window", *(c for c in out.columns if c not in (*first, "rate_window"))]
    ]


def confirm_table(
    frame: pd.DataFrame, members: Mapping[int, pd.DataFrame], *, k2: int
) -> pd.DataFrame:
    """One row per runner priced on both the T-11 and the T-k2 boards: r11 (the T-11 export's p
    over q_11) and m = ln q_k2 - ln q_11, each q over its own board's priced runners."""
    k2 = _k(k2)
    if k2 >= WATCH:
        raise ValueError(f"k2 must come after T-{WATCH}, got {k2}")
    codes, n = _codes(frame)
    ln11, lnk = _ln_q(frame, WATCH, codes, n), _ln_q(frame, k2, codes, n)
    at = np.flatnonzero(np.isfinite(ln11) & np.isfinite(lnk))
    rows = _rows(frame, at, k2).assign(ln_q11=ln11[at], ln_q=lnk[at], m=lnk[at] - ln11[at])
    out = _joined(rows, members, WATCH)
    out["r11"] = out["p"].to_numpy(dtype=float) / np.exp(out["ln_q11"].to_numpy(dtype=float))
    first = ["race_id", "horse_id", "member_fold", "p", "r11", "m"]
    return out[[*first, *(c for c in out.columns if c not in first)]]


def permute_within_race(table: pd.DataFrame, columns: Sequence[str], *, seed: int) -> pd.DataFrame:
    """`columns` permuted together among each race's rows (race_id), one permutation per race from
    `seed` and the race alone (`late_innovation._permuted`); every other column and the row order
    unchanged."""
    return li._permuted(table, list(columns), seed)


# --------------------------------------------------------------------------- the stage


def _stage_frame(table: pd.DataFrame, terms: Sequence[str], offset: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": table["race_id"].astype(str).to_numpy(dtype=object),
            "won": table["won"].to_numpy(dtype=int),
            meta.Q: table[offset].to_numpy(dtype=float),
            **{t: table[t].to_numpy(dtype=float) for t in terms},
        }
    )


def _complete(frame: pd.DataFrame, terms: Sequence[str]) -> np.ndarray:
    """The rows of the races whose every row has a finite offset and terms."""
    values = frame[[*terms, meta.Q]].to_numpy(dtype=float)
    return mi._complete_races(frame["race_id"].to_numpy(), np.isfinite(values).all(axis=1))


def fit_stage(
    table: pd.DataFrame, *, terms: Sequence[str], offset: str = "ln_q", ridge: float = STAGE_RIDGE
) -> meta.MetaFit:
    """The conditional-logit stage on the table's starters of the complete races: the column
    `offset` at coefficient 1 and one coefficient per term (`.coef` on the term names)."""
    terms = list(terms)
    frame = _stage_frame(table, terms, offset)
    keep = mining.starters(table) & _complete(frame, terms)
    return meta.fit_meta(frame.loc[keep], mi._meta_spec(terms, ridge))


def oof_stage(
    table: pd.DataFrame,
    *,
    terms: Sequence[str],
    offset: str = "ln_q",
    embargo_days: int | None = None,
    ridge: float = STAGE_RIDGE,
) -> np.ndarray:
    """Per member_fold (ISO order) the stage fitted on the earlier folds' starters on race days at
    most the fold's start less the embargo (None: config/folds.yaml's) predicting that fold's
    rows: each scored race sums to 1; NaN in the first fold, over every runner of a race with a
    NaN term and in a fold the stage cannot fit."""
    terms = list(terms)
    p = np.full(len(table), np.nan)
    if not len(table):
        return p
    frame = _stage_frame(table, terms, offset)
    complete = _complete(frame, terms)
    starter = mining.starters(table)
    folds = table["member_fold"].astype(str).to_numpy(dtype=object)
    days = mi._race_days(table)
    embargo = mi._embargo_days() if embargo_days is None else embargo_days
    spec = mi._meta_spec(terms, ridge)
    offsets = frame[meta.Q].to_numpy(dtype=float)
    for i, fold in enumerate(sorted(set(folds))):
        test = (folds == fold) & complete
        train = mi._train_rows(folds, days, fold, embargo) & complete & starter
        if i == 0 or not test.any() or not train.any():
            continue
        try:
            fit = meta.fit_meta(frame.loc[train], spec)
            p[test] = fit.predict(frame.loc[test], np.exp(offsets[test]))
        except (ValueError, RuntimeError):  # a fold the stage cannot fit has no p
            continue
    return p


def _winner_information(table: pd.DataFrame, terms: Sequence[str], spec) -> tuple[float, int]:
    """The stage's out-of-fold log-loss gain per race over the offset ln q_final, on the starters
    (`late_innovation._per_race`), and the races it is measured on."""
    starters = table.loc[mining.starters(table)].reset_index(drop=True)
    p = oof_stage(starters, terms=terms, offset="ln_q_final", ridge=spec.stage_ridge)
    gains = li._per_race(starters, p)
    return (float(gains.mean()) if len(gains) else math.nan), len(gains)


# --------------------------------------------------------------------------- the spec


@dataclass(frozen=True, kw_only=True)
class FlagSpec:
    """The family's pre-registered choices."""

    family_id: str = FAMILY
    ticket: int = TICKET
    k_grid: tuple[float, ...] = wc.K_GRID
    n_min: int = wc.N_MIN
    move_c: float = MOVE_C
    n_boot: int = 1000
    seed: int = TICKET
    stage_ridge: float = STAGE_RIDGE
    incumbent: str = INCUMBENT
    sources: tuple[str, ...] = SOURCES

    def __post_init__(self) -> None:
        object.__setattr__(self, "k_grid", tuple(float(k) for k in self.k_grid))
        object.__setattr__(self, "sources", tuple(str(s) for s in self.sources))
        if not self.k_grid or "teamnave" not in self.sources:
            raise ValueError("k_grid must hold a point and sources name teamnave (D21)")
        for name in ("n_min", "n_boot", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if self.n_boot < 1 or not str(self.family_id).startswith("japan-"):
            raise ValueError("n_boot must be positive and family_id a japan- id")


def flag_spec(**overrides) -> FlagSpec:
    """The family's default spec; `overrides` replace its fields."""
    return FlagSpec(**overrides)


def variants(spec: FlagSpec | None = None) -> list[tuple[str, str, int]]:
    """(variant, role, k) for every variant, in run order."""
    out = [(f"{role}@{k}", role, k) for k in KS for role in BOARD_ROLES]
    out += [(f"{role}@{WATCH}->{k2}", role, k2) for k2 in CONFIRM_KS for role in CONFIRM_ROLES]
    return out


def variant_count(spec: FlagSpec) -> int:
    """4 per k (flag, rate and their placebos) and 2 per confirmation minute: 68."""
    return len(variants(spec))


def _seed(spec: FlagSpec, role: str, k: int) -> int:
    return spec.seed + SEED_OFFSET[role.removesuffix("_placebo")] + k


def family_spec(spec: FlagSpec) -> dict:
    """The plain-JSON spec frozen on `spec.family_id` before any scored read."""
    run = variant_count(spec)
    return {
        "family_id": spec.family_id,
        "ticket": spec.ticket,
        "hypothesis": HYPOTHESIS,
        "incumbent": {
            "member": f"features/japan/members/{spec.incumbent}-t<11|6>.parquet (flat only)",
            "why": "#1045's frozen flat watch-confirm member (ridge 100, no quadratic), the stack "
            "flag the owner asked about, as #1068-#1073",
        },
        "boards": "frame blocks tn_late_t<k> (#1130), Team-Nave's Win board stamped at or before "
        "post - k; a runner is priced at k when has_ is 1 and its Win odds positive; q_k = 1/O "
        "normalised over the race's priced runners; a race with none has no board at k: dropped "
        "at k and counted, never filled from another k or from stale odds under has_ 0",
        "ks": list(KS),
        "decision_time": "the k board is acted on when it is available, at its avail_utc (stamp "
        "+ lag_s); no race is dropped for the lag; the coverage gives per k the median, 10th and "
        "90th percentile of the decision lead post - avail_utc in seconds",
        "post_close": "boards flagged post_close kept as tn_late keeps them and counted per k "
        "(n_post_close); a k with any says so in the report",
        "p_source": {
            "rule": "the latest export whose checkpoint is at or before post - k: T-11 for "
            "11 >= k >= 7, T-6 for k <= 6; k = 15 precedes both and takes T-11 (look-ahead)",
            "map": {str(k): p_source(k) for k in KS},
            "why": "corrects the ticket's line 'the T-11 export for k >= 11 and the T-6 export "
            "otherwise', which would put the T-6 export, built on the T-6 board and features, into "
            "decisions at post - 10 .. post - 7: a look-ahead",
        },
        "playable": {str(k): why for k, why in NOT_PLAYABLE.items()}
        | {"other": "playable; non-playable rows are descriptive on the leaderboard"},
        "terms": {
            "r": "p / q_k",
            "rho": "ln p - ln q_k",
            "rate_prev": "(ln q_k - ln q_prev) per minute between the stamps, q_prev the race's "
            "Win snapshot just before the k board (prev_win_odds over its priced runners); NaN "
            "without one or with stamps not apart",
            "rate_window": "(ln q_k - ln q_k') / (k' - k), k' the next earlier k; NaN at k = 15 "
            "and for a race without a k' board",
        },
        "flag": "Win on every runner with r_k >= k_w, k_w each stack fold's walk-forward k "
        "(watch_confirm.walk_forward_k, objective mean, over the variant's own rows at k)",
        "rate": "the stage ln q_k offset + rho + rate_prev + rate_window (rate_prev alone at "
        "k = 15), which nests the flag (rho at 1, the rates at 0), out of fold; Win on "
        "p_stage / q_k >= its own walk-forward k_w; a race with a NaN rate term has no stage p "
        "and is counted",
        "confirm": f"watched at T-{WATCH} (r11 >= flag@{WATCH}'s k_w), Win at k2 = 10 .. 1 when "
        f"m = ln q_k2 - ln q_11 > {spec.move_c:g} (#1045's c)",
        "placebos": {
            "flag": "the residual ln p - ln q_src (q_src the race's board at p_source(k); the k "
            "board for a race whose priced runners are not all priced there) permuted among the "
            "race's runners, p the renormalised exp(ln q_src + residual), then the flag's rule",
            "rate": "rate_prev and rate_window permuted together within race, then the rate stage",
            "confirm": "m permuted within race, then the confirmation's rule",
            "permutation": "late_innovation._permuted: per race from the seed and the race alone; "
            "seed = spec.seed + {flag: 0, rate: 100, confirm: 200} + k",
        },
        "winner_information": "on the flag and rate roles: the stage of the role's terms at the "
        "offset ln q_final, out of fold on the starters, its mean per-race log-loss gain over "
        "ln q_final (late_innovation._per_race)",
        "stage": {
            "method": "models.meta.fit_meta, form offset, ridge on the terms; per member_fold on "
            "the earlier folds' starters on race days at most the fold's start less the embargo; "
            "the first fold has none; a race with a NaN term has no p",
            "ridge": spec.stage_ridge,
            "embargo_days": mi._embargo_days(),
        },
        "k_grid": list(spec.k_grid),
        "n_min": spec.n_min,
        "move_c": spec.move_c,
        "bets": f"Win {int(STAKE)} yen per bet settled at win_dividend, a runner scratched after "
        "the decision refunded (mining.win_payout)",
        "day_cap": f"betting.day_cap.cap_bets at {day_cap.CAP_YEN} yen per race day before "
        "settlement, decided at post - k, a race's tickets by the higher ratio",
        "pairings": "variant less against per 100 yen on the races both are scored on, one meeting "
        "bootstrap (member_filter.paired_gain): rate@k against flag@k, each real variant against "
        "its placebo",
        "payout_concentration": f"the top {TOP} payouts' share of the payout, a record metric; the "
        "return without them a sensitivity in the report",
        "bootstrap": {
            "unit": "meeting",
            "level": mining._ci_level(),
            "sided": "one-sided",
            "n_boot": spec.n_boot,
            "seed": spec.seed,
        },
        "variants": {
            "run": run,
            "rule": "4 x len(ks) + 2 x len(confirm ks)",
            "confirm_ks": list(CONFIRM_KS),
            "exploratory": 0,
            "searched": run,
        },
        "universe": "the development flat races (frame surface not 'jump', #1065) with the "
        "incumbent's rows at T-11 and T-6, from Team-Nave's first day (2020-09-26); labels (won, "
        "win_dividend, starter, ln_q_final, meeting_id) from #811's mining frame, the ones the "
        "exports were scored on",
        "holdout": "is_holdout_day days dropped before any read; LockedHoldout never opened",
        "selection": "decision_time (the board at post - k); look_ahead at k = 15",
        "report": "private, write_report: coverage by k, every variant with its return, CI, payout "
        "concentration and winner information, the pairings, stability by year and stack fold",
        "sources": list(spec.sources),
        "seed": spec.seed,
        "verdicts": "none: every variant is a ranked row (owner reframe, 2026-11-27)",
    }


def freeze(registry: Registry, spec: FlagSpec) -> str:
    """Freeze `family_spec(spec)` on `spec.family_id`; returns the spec hash."""
    return registry.freeze_family(spec.family_id, family_spec(spec))


def _check_frozen(registry: Registry, spec: FlagSpec) -> str:
    held = registry.frozen_spec_hash(spec.family_id)
    if held is None or held != _spec_hash(family_spec(spec)):
        raise FamilyNotFrozen(
            f"{spec.family_id} is not frozen with this spec: run `horsetrack japan flag-timing "
            "freeze` first; nothing was read"
        )
    return held


# --------------------------------------------------------------------------- the variants


@dataclass(eq=False)
class _Decision:
    table: pd.DataFrame  # the rows the variant can bet on
    ratio: np.ndarray  # the rule's ratio per row
    picks: pd.DataFrame  # k_w per stack fold
    keep: np.ndarray | None = None  # a further condition (the confirmation's move)
    wi: tuple[float, int] | None = None
    params: dict = field(default_factory=dict)


@dataclass(eq=False)
class _Scored:
    variant: str
    role: str
    k: int
    kept: pd.DataFrame
    summary: dict
    params: dict
    wi: tuple[float, int] | None = None
    races: dict[str, str] = field(default_factory=dict)  # race scored -> its meeting
    error: str = ""
    pairings: list[tuple[str, Gain, int]] = field(default_factory=list)


def _picks(table: pd.DataFrame, spec: FlagSpec, p=None) -> pd.DataFrame:
    rows = table.assign(ln_q_proj=table["ln_q"].to_numpy(dtype=float))
    if p is not None:
        rows = rows.assign(p=p)
    return wc.walk_forward_k(
        rows, ks=spec.k_grid, n_min=spec.n_min, objective="mean", n_boot=spec.n_boot,
        seed=spec.seed,
    )  # fmt: skip


def _flag(dev, members, k: int, spec: FlagSpec, placebo: bool) -> _Decision:
    seed = _seed(spec, "flag", k) if placebo else None
    table = board_table(dev, members, k=k, placebo_seed=seed)
    params = {"p_source": p_source(k), "terms": list(FLAG_TERMS)}
    return _Decision(
        table, table["r"].to_numpy(dtype=float), _picks(table, spec),
        wi=_winner_information(table, FLAG_TERMS, spec),
        params=params | ({"placebo_seed": seed} if placebo else {}),
    )  # fmt: skip


def _rate(dev, members, k: int, spec: FlagSpec, placebo: bool) -> _Decision:
    table, terms = board_table(dev, members, k=k), rate_terms(k)
    params = {"p_source": p_source(k), "terms": list(terms), "stage_offset": "ln_q"}
    if placebo:
        params["placebo_seed"] = _seed(spec, "rate", k)
        table = permute_within_race(table, terms[1:], seed=params["placebo_seed"])
    p = oof_stage(table, terms=terms, ridge=spec.stage_ridge)
    table = table.assign(p_stage=p)
    ratio = p / np.exp(table["ln_q"].to_numpy(dtype=float))
    n_staged = int(table.loc[np.isfinite(p), "race_id"].nunique())
    return _Decision(
        table, ratio, _picks(table, spec, p=p), wi=_winner_information(table, terms, spec),
        params=params | {"n_races_staged": n_staged},
    )  # fmt: skip


def _confirm(dev, members, k2: int, spec: FlagSpec, placebo: bool, watch) -> _Decision:
    table = confirm_table(dev, members, k2=k2)
    params = {"watch": f"flag@{WATCH}'s k_w", "move_c": spec.move_c}
    if placebo:
        params["placebo_seed"] = _seed(spec, "confirm", k2)
        table = permute_within_race(table, ["m"], seed=params["placebo_seed"])
    with np.errstate(invalid="ignore"):
        keep = table["m"].to_numpy(dtype=float) > spec.move_c
    return _Decision(table, table["r11"].to_numpy(dtype=float), watch(), keep=keep, params=params)


def _describe(role: str, k: int, spec: FlagSpec) -> str:
    base = role.removesuffix("_placebo")
    text = {
        "flag": f"Win ¥100 on r = p / q_{k} >= k_w at post - {k} (p the T-{p_source(k)} export)",
        "rate": f"Win ¥100 on the rate stage's p / q_{k} >= k_w at post - {k} (ln q_{k} + rho + "
        f"{', '.join(rate_terms(k)[1:])})",
        "confirm": f"Win ¥100 at post - {k} on flag@{WATCH}'s watched runners with ln q_{k} - "
        f"ln q_{WATCH} > {spec.move_c:g}",
    }[base]
    return f"placebo ({base} input permuted within race): {text}" if role != base else text


def _params(role: str, k: int, spec: FlagSpec) -> dict:
    out = {
        "role": role,
        "k": k,
        "playable": playable(k),
        "lookahead": lookahead(k),
        "kind": "comparator" if role.endswith("_placebo") else "rule",
        "selection": "look_ahead" if lookahead(k) else "decision_time",
        "pool": POOL,
        "stake_yen": int(STAKE),
        "description": _describe(role, k, spec),
        "exploratory_variants": 0,
        "incumbent_member": spec.incumbent,
    }
    return out | ({"not_playable": NOT_PLAYABLE[k]} if k in NOT_PLAYABLE else {})


_EMPTY = pd.DataFrame(
    {c: [] for c in ("race_id", "meeting_id", "race_date", "member_fold", "stake", "payout")}
)


def _score(variant, role, k, build: Callable[[], _Decision], spec, level) -> _Scored:
    params = _params(role, k, spec)
    try:
        d = build()
        k_w = wc._fold_k(d.table["member_fold"], d.picks)
        with np.errstate(invalid="ignore"):
            take = d.ratio >= k_w
        if d.keep is not None:
            take &= d.keep
        scored = np.isfinite(d.ratio) & np.isfinite(k_w)
        bets = wc._bets(d.table.loc[take])
        capped = day_cap.cap_bets(bets, checkpoint=k, ratio=d.ratio[take], cap_yen=day_cap.CAP_YEN)
        kept = capped.bets.reset_index(drop=True)
        summary = wc._settle(kept, n_boot=spec.n_boot, level=level, seed=spec.seed)
        summary |= mining.cap_figures(bets, capped)
        races = d.table.loc[scored, ["race_id", "meeting_id"]].astype(str)
        params |= d.params | {
            "k_w": wc._picks_param(d.picks),
            "n_races": int(d.table["race_id"].nunique()),
        }
        return _Scored(
            variant, role, k, kept, summary, params, d.wi,
            dict(zip(races["race_id"], races["meeting_id"], strict=True)),
        )  # fmt: skip
    except Exception as exc:  # a variant that cannot be scored is a failed record
        failed = dict(mining._NO_BET) | mining.NO_CAP
        return _Scored(
            variant, role, k, _EMPTY, failed, params, error=f"{type(exc).__name__}: {exc}"
        )


def _pair(a: _Scored, b: _Scored, spec: FlagSpec, level: float) -> tuple[Gain, int]:
    """a less b per 100 yen on the races both are scored on (each side's capped bets there)."""
    common = sorted(set(a.races) & set(b.races))
    if a.error or b.error or not common:
        return Gain(None, None, None), len(common)
    meetings = pd.Index(sorted({a.races[r] for r in common}))
    sums = []
    for side in (b, a):
        kept = side.kept.loc[side.kept["race_id"].astype(str).isin(common).to_numpy()]
        frame = pd.DataFrame(
            {
                "meeting": kept["meeting_id"].astype(str).to_numpy(dtype=object),
                "stake": kept["stake"].to_numpy(dtype=float),
                "payout": kept["payout"].to_numpy(dtype=float),
            }
        )
        sums.append(
            frame.groupby("meeting")[["stake", "payout"]].sum().reindex(meetings, fill_value=0.0)
        )
    rows = zip(
        meetings, sums[0]["stake"], sums[0]["payout"], sums[1]["stake"], sums[1]["payout"],
        strict=True,
    )  # fmt: skip
    return paired_gain(rows, seed=spec.seed, n_boot=spec.n_boot, level=level), len(common)


def _pairs() -> list[tuple[str, str]]:
    out = []
    for k in KS:
        out += [(f"flag@{k}", f"flag_placebo@{k}"), (f"rate@{k}", f"flag@{k}")]
        out.append((f"rate@{k}", f"rate_placebo@{k}"))
    out += [(f"confirm@{WATCH}->{k}", f"confirm_placebo@{WATCH}->{k}") for k in CONFIRM_KS]
    return out


# --------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class FlagResult:
    """One row per variant, the coverage by k, the pairings, the report and the run's counts."""

    table: pd.DataFrame
    coverage: pd.DataFrame
    pairings: pd.DataFrame
    report: Path
    counts: dict[str, int]


def run(frame, members, *, spec: FlagSpec, registry: Registry, out_dir) -> FlagResult:
    """The family's run (module docstring)."""
    out_dir = Path(out_dir)
    spec_hash = _check_frozen(registry, spec)  # before the frame or the exports are read
    if is_inside(out_dir, env.repo_root()):
        raise LicensedOutputInRepo(f"{out_dir} is inside the repository (D21)")
    try:
        return _run(frame, members, spec, registry, out_dir, spec_hash)
    except Exception as exc:
        _failed(registry, spec, spec_hash, f"{type(exc).__name__}: {exc}")
        raise


def _universe(frame: pd.DataFrame, members) -> tuple[pd.DataFrame, dict[str, int]]:
    """The development flat races with the incumbent's rows at T-11 and T-6, and the counts."""
    dev, held = wc._development(frame)
    dev, n_jumps = ensemble._flat(dev.reset_index(drop=True), True)
    exported = set.intersection(*(set(members[cp]["race_id"].astype(str)) for cp in EXPORTS))
    races = dev["race_id"].astype(str)
    inside = races.isin(exported).to_numpy()
    counts = {
        "holdout days dropped": held,
        "jump races dropped": int(n_jumps or 0),
        "races without both exports dropped": int(races[~inside].nunique()),
    }
    return dev.loc[inside].reset_index(drop=True), counts


def coverage(frame: pd.DataFrame) -> pd.DataFrame:
    """Per k over the frame's races: n_races (with a board at k), n_missing_board, n_rate_missing
    (at k with a NaN rate term), n_post_close, and the decision lead post - avail_utc in seconds
    (median, 10th and 90th percentile over the races at k)."""
    codes, n = _codes(frame)
    rows = []
    for k in KS:
        board = _board(frame, k)
        priced = board["priced"]
        on = np.bincount(codes, weights=priced, minlength=n) > 0
        terms = np.column_stack([board[t] for t in rate_terms(k)[1:]])
        bad = priced & ~np.isfinite(terms).all(axis=1)
        name = f"tn_late_t{k}"
        lead = (
            pd.to_datetime(frame["post_utc"], utc=True)
            - pd.to_datetime(frame[f"{name}_avail_utc"], utc=True)
        ).dt.total_seconds()
        lead = lead.to_numpy(dtype=float, na_value=np.nan)
        close = frame[f"{name}_post_close"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        first = pd.Series(np.flatnonzero(priced)).groupby(codes[priced]).first().to_numpy()
        leads = lead[first] if len(first) else np.zeros(0)
        leads = leads[np.isfinite(leads)]

        def q(x: float, leads=leads) -> float:
            return float(np.quantile(leads, x)) if len(leads) else math.nan

        rows.append(
            {
                "k": k,
                "n_races": int(on.sum()),
                "n_missing_board": int(n - on.sum()),
                "n_rate_missing": int((np.bincount(codes, weights=bad, minlength=n) > 0).sum()),
                "n_post_close": int(
                    (np.bincount(codes, weights=priced & close, minlength=n) > 0).sum()
                ),
                "lead_median_s": q(0.5),
                "lead_p10_s": q(0.1),
                "lead_p90_s": q(0.9),
            }
        )
    return pd.DataFrame(rows)


def _run(frame, members, spec, registry, out_dir, spec_hash) -> FlagResult:
    dev, counts = _universe(frame, members)
    cover = coverage(dev)
    level = mining._ci_level()
    watch: dict[str, pd.DataFrame] = {}

    def watch_picks() -> pd.DataFrame:
        if "picks" not in watch:
            watch["picks"] = _picks(board_table(dev, members, k=WATCH), spec)
        return watch["picks"]

    scored: dict[str, _Scored] = {}
    for variant, role, k in variants(spec):
        base, placebo = role.removesuffix("_placebo"), role.endswith("_placebo")
        make = {"flag": _flag, "rate": _rate, "confirm": _confirm}[base]
        extra = (watch_picks,) if base == "confirm" else ()
        build = partial(make, dev, members, k, spec, placebo, *extra)
        scored[variant] = _score(variant, role, k, build, spec, level)
    out = []
    for variant, against in _pairs():
        gain, races = _pair(scored[variant], scored[against], spec, level)
        scored[variant].pairings.append((against, gain, races))
        out.append(
            {"variant": variant, "against": against, "n_races": races, "gain": gain.gain,
             "gain_lo": gain.lo, "gain_hi": gain.hi}
        )  # fmt: skip
    pairings = pd.DataFrame(out, columns=["variant", "against", "n_races", "gain", "gain_lo",
                                          "gain_hi"])  # fmt: skip
    sha = mining._commit()
    notes = {ensemble.JUMP_NOTE: str(counts["jump races dropped"])}
    records = [_record(s, spec, spec_hash, sha, level, notes) for s in scored.values()]
    ids = mining._append_all(registry, records)
    table = _table(scored)
    counts |= {
        "development races": int(dev["race_id"].nunique()),
        "meetings": int(dev["meeting_id"].nunique()) if "meeting_id" in dev.columns else 0,
        "variants": len(scored),
        "variants failed": sum(bool(s.error) for s in scored.values()),
        "records": len(ids),
    }
    stamp = hashlib.sha256("".join(ids).encode("ascii")).hexdigest()[:16]
    report = write_report(
        out_dir / f"{spec.family_id}-{stamp}.md",
        _report(spec, spec_hash, cover, table, pairings, counts, scored),
        sources=spec.sources,
    )
    return FlagResult(table, cover, pairings, report, counts)


def _record(s: _Scored, spec, spec_hash, sha, level, notes) -> RunRecord:
    n = int(s.summary["n_bets"])
    metrics = [FoldMetric(FOLD, "n_bets", float(n), None, None, n)]
    if n > 0:
        share, _ = lc._concentration(s.kept)
        metrics += [
            FoldMetric(FOLD, "return_per_100", float(s.summary["return_per_100"]),
                       lc._clean(s.summary["ci_lo"]), lc._clean(s.summary["ci_hi"]), n),
            FoldMetric(FOLD, "n_meetings", float(s.summary["n_meetings"]), None, None, n),
        ]  # fmt: skip
        if math.isfinite(share):
            metrics.append(FoldMetric(FOLD, f"top{TOP}_payout_share", share, None, None, n))
    if s.wi is not None and math.isfinite(s.wi[0]):
        metrics.append(FoldMetric(FOLD, "winner_information", s.wi[0], None, None, s.wi[1]))
    pairings = []
    for against, gain, races in s.pairings:
        pairings.append(
            {"against": against, "rule": f"{s.variant} less {against} per ¥100 on the {races} "
             "races both are scored on (capped bets, one meeting bootstrap)"}
        )  # fmt: skip
        if gain.gain is not None:
            name = f"gain_per_100:{against}"
            metrics.append(FoldMetric(FOLD, name, float(gain.gain), gain.lo, gain.hi, races))
    params = s.params | {
        "ci_level": level,
        "spec_hash": spec_hash,
        "pairings": pairings,
        **mining.cap_params(s.summary, cap_yen=day_cap.CAP_YEN),
    }
    return RunRecord(
        hypothesis_id=f"P{spec.ticket}",
        family_id=spec.family_id,
        variant=s.variant,
        ticket=spec.ticket,
        git_sha=sha,
        data_builds={"tn_late": "#1130", "incumbent": f"{spec.incumbent}-t<11|6>"},
        sources=spec.sources,
        fold_scheme=FOLD_SCHEME,
        components={"harness": "research/flag_timing.py", "incumbent": "research/watch_confirm.py"},
        params=lc._clean(params),
        metrics=tuple(metrics),
        status="failed" if s.error else "scored",
        notes=dict(notes) | ({"error": s.error} if s.error else {}),
    )


def _failed(registry: Registry, spec: FlagSpec, spec_hash: str, error: str) -> None:
    """One failed record for a run that broke after the freeze check."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    registry.append(
        RunRecord(
            hypothesis_id=f"P{spec.ticket}",
            family_id=spec.family_id,
            variant="run",
            ticket=spec.ticket,
            git_sha=mining._commit(),
            data_builds={"tn_late": "#1130"},
            sources=spec.sources,
            fold_scheme=FOLD_SCHEME,
            components={"harness": "research/flag_timing.py"},
            params={"rule": "run", "spec_hash": spec_hash},
            metrics=(),
            status="failed",
            notes={"error": error, "run_utc": stamp},
        )
    )


def _table(scored: dict[str, _Scored]) -> pd.DataFrame:
    rows = []
    for variant, s in scored.items():
        share, without = lc._concentration(s.kept)
        wi, wi_races = s.wi if s.wi is not None else (math.nan, 0)
        rows.append(
            {"variant": variant, "role": s.role, "k": s.k, "playable": playable(s.k),
             "status": "failed" if s.error else "scored", **s.summary, "top_share": share,
             "without_top": without, "winner_information": wi, "wi_races": wi_races,
             "error": s.error}
        )  # fmt: skip
    return pd.DataFrame(rows)


def _report(spec, spec_hash, cover, table, pairings, counts, scored) -> str:
    num = lc._num
    lines = [
        f"# Flag timing: when does the stack's flag become useful? (Japan, #{spec.ticket})",
        "",
        f"Family `{spec.family_id}` (spec hash `{spec_hash}`), written by `horsetrack japan "
        "flag-timing run`. Private: built on licensed sources (Team-Nave, JRA-VAN, JRDB; D21).",
        "",
        "## Hypothesis",
        "",
        HYPOTHESIS + ".",
        "",
        "## Counts",
        "",
        *[f"- {name}: {value}" for name, value in counts.items()],
        "",
        "## Coverage by k (decision lead = post - avail_utc, seconds)",
        "",
        "| k | races | missing board | rate missing | post-close | lead median | lead p10 | "
        "lead p90 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in cover.itertuples():
        lines.append(
            f"| T-{r.k} | {r.n_races} | {r.n_missing_board} | {r.n_rate_missing} | "
            f"{r.n_post_close} | {num(r.lead_median_s, 0)} | {num(r.lead_p10_s, 0)} | "
            f"{num(r.lead_p90_s, 0)} |"
        )
    lines += [
        "",
        *[
            f"- T-{r.k}: {r.n_post_close} races decided on a post-close board (kept, flagged)."
            for r in cover.itertuples()
            if r.n_post_close > 0
        ],
        *[f"- {why}: its rows are descriptive, never ranked." for why in NOT_PLAYABLE.values()],
        "",
        "## Variants (every one a record; capped at the race day)",
        "",
        f"| variant | role | playable | bets | meetings | return per ¥100 | CI lo | CI hi | "
        f"top-{TOP} share | without top {TOP} | winner information (races) | status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in table.itertuples():
        lines.append(
            f"| {r.variant} | {r.role} | {'yes' if r.playable else 'no'} | {r.n_bets} | "
            f"{r.n_meetings} | {num(r.return_per_100)} | {num(r.ci_lo)} | {num(r.ci_hi)} | "
            f"{num(r.top_share, 3)} | {num(r.without_top)} | {num(r.winner_information, 4)} "
            f"({r.wi_races}) | {r.status}{': ' + r.error if r.error else ''} |"
        )
    lines += [
        "",
        "## Winner information and return per ¥100 by k",
        "",
        "| k | flag WI | flag placebo WI | rate WI | rate placebo WI | flag return | rate return |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    by = table.set_index("variant")
    for k in KS:
        wi = [num(by.at[f"{role}@{k}", "winner_information"], 4) for role in BOARD_ROLES]
        ret = [num(by.at[f"{role}@{k}", "return_per_100"]) for role in ("flag", "rate")]
        lines.append(f"| T-{k} | {' | '.join(wi)} | {' | '.join(ret)} |")
    lines += [
        "",
        "## Pairings (variant less against per ¥100, on the races both are scored on)",
        "",
        "| variant | against | races | gain | lo | hi |",
        "| --- | --- | --- | --- | --- | --- |",
        *[
            f"| {r.variant} | {r.against} | {r.n_races} | {num(r.gain)} | {num(r.gain_lo)} | "
            f"{num(r.gain_hi)} |"
            for r in pairings.itertuples()
        ],
        "",
        f"- flag@{WATCH}'s k_w by stack fold (the confirmations' watch): "
        f"{scored[f'flag@{WATCH}'].params.get('k_w')}.",
    ]
    lines += lc._stability(scored)
    lines += [
        "",
        "## Alternatives rejected and why",
        "",
        "- The ticket's literal p source (T-6 export for every k < 11): a look-ahead at post - 10 "
        ".. post - 7.",
        "- Filling a missing board from a neighbouring k: it would score a race on a board the "
        "bettor never saw at k.",
        "- A rate rule without the stage: the stage nests the flag, so its gain over the flag is "
        "the rate's.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- the inputs

TN_SUFFIXES = ("win_odds", "stamp_utc", "prev_stamp_utc", "prev_win_odds", "post_close")
LABELS = ("meeting_id", "won", "win_dividend", mining.STARTER, "ln_q_final")
MEMBER_COLUMNS = ("race_id", "horse_id", "p", "member_fold")


def real_inputs(
    end: date | None = None, incumbent: str = INCUMBENT
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """The run's inputs on the local store: the incumbent's exports (refitted when missing, as
    #1068's), #811's mining frame's labels (the ones the exports were scored on) and the master
    frame's spine, surface and tn_late blocks, column-scoped a year at a time, kept to the
    exported races from Team-Nave's first day (an earlier race has no history, not a gap)."""
    from horsetrack.countries.japan.frame.load import load_frame
    from horsetrack.countries.japan.research import market_form_run
    from horsetrack.countries.japan.teamnave.fetch import FIRST_DAY

    files = {cp: ensemble._members_dir() / f"{incumbent}-t{cp}.parquet" for cp in EXPORTS}
    if not all(p.exists() for p in files.values()):
        mi._write_incumbent(end)
    members = {
        cp: pd.read_parquet(path, columns=list(MEMBER_COLUMNS)).astype(_KEY_TYPES)
        for cp, path in files.items()
    }
    races = set.intersection(*(set(m["race_id"].astype(str)) for m in members.values()))
    mined, _ = market_form_run.load_frame(end=end or date.today())
    mined = mined.loc[mined["race_id"].astype(str).isin(races).to_numpy()]
    labels = mined[[*KEYS, "race_date", "checkpoint", *LABELS]].astype(_KEY_TYPES)
    del mined
    labels = labels.sort_values("checkpoint", ascending=False, kind="stable")
    labels = labels.drop_duplicates(list(KEYS))
    years = sorted({mining._as_day(v).year for v in pd.unique(labels["race_date"])})
    columns = ["surface", *(f"tn_late_t{k}_{s}" for k in KS for s in TN_SUFFIXES)]
    parts = []
    for year in (y for y in years if y >= FIRST_DAY.year):
        part = load_frame([year], columns=columns)
        keep = part["race_id"].astype(str).isin(races).to_numpy()
        keep &= np.array([mining._as_day(d) >= FIRST_DAY for d in part["race_date"]], dtype=bool)
        parts.append(part.loc[keep])
    if not parts:
        raise ValueError(f"no race of the exports on or after Team-Nave's {FIRST_DAY}")
    frame = pd.concat(parts, ignore_index=True).astype(_KEY_TYPES)
    frame = frame.merge(
        labels.drop(columns=["race_date", "checkpoint"]), on=list(KEYS), how="inner",
        validate="one_to_one",
    )  # fmt: skip
    return frame, members


# --------------------------------------------------------------------------- the command

flag_timing_app = typer.Typer(
    no_args_is_help=True,
    help="#1134: at which minute T-15 .. T-1 does the stack's flag carry the most value, and does "
    "the board's rate of change add to it?",
)


V2_OPTION = typer.Option(
    False,
    "--v2",
    help="The family japan-flag-timing-v2 (research/flag_timing_v2.py, protocol 2, the owner's "
    "2026-12-05 scope) instead of v1.",
)
FAMILY_ID_OPTION = typer.Option(
    "",
    "--family-id",
    help="With --v2: a v2 family of flag_timing_v2.PRESETS, e.g. japan-flag-timing-v2-flat2 (the "
    "full flat universe's incumbent); default japan-flag-timing-v2.",
)


def _v2_family(v2: bool, family_id: str) -> str:
    if family_id and not v2:
        raise typer.BadParameter("--family-id names a v2 family: give --v2 with it")
    return family_id


@flag_timing_app.command("freeze")
def freeze_command(v2: bool = V2_OPTION, family_id: str = FAMILY_ID_OPTION) -> None:
    """Freeze the family's spec in the japan registry (irreversible; again is a no-op)."""
    from horsetrack.core.eval.registry import default_registry

    if v2:
        from horsetrack.countries.japan.research import flag_timing_v2

        typer.echo(flag_timing_v2.freeze_command(family_id))
        return
    _v2_family(v2, family_id)
    spec = flag_spec()
    typer.echo(f"frozen {spec.family_id} {freeze(default_registry(COUNTRY), spec)}")


@flag_timing_app.command("export-incumbent")
def export_incumbent_command(
    end: str = typer.Option("", help="Last race day of the mining frame (YYYY-MM-DD); today."),
) -> None:
    """v2's full flat-universe incumbent (flag_timing_v2.export_incumbent): #1045's flat grid
    point on v2's members less debut_v1, as its own member, never over an existing file."""
    from horsetrack.countries.japan.research import flag_timing_v2

    for line in flag_timing_v2.export_incumbent_command(end):
        typer.echo(line)


@flag_timing_app.command("run")
def run_command(
    end: str = typer.Option("", help="Last race day of the mining frame (YYYY-MM-DD); today."),
    v2: bool = V2_OPTION,
    family_id: str = FAMILY_ID_OPTION,
) -> None:
    """Score every flag, rate and confirmation variant and its placebo on Team-Nave's boards,
    record one run per variant and write the private report; `freeze` first (with --v2, v2's
    variants and `freeze --v2`)."""
    from horsetrack.core.eval.registry import default_registry

    _v2_family(v2, family_id)
    if v2:
        from horsetrack.countries.japan.research import flag_timing_v2

        try:
            lines = flag_timing_v2.run_command(end, family_id)
        except FamilyNotFrozen as exc:
            typer.echo(f"stopped: {exc}", err=True)
            raise typer.Exit(1) from None
        for line in lines:
            typer.echo(line)
        return
    registry = default_registry(COUNTRY)
    spec = flag_spec()
    try:
        _check_frozen(registry, spec)
    except FamilyNotFrozen as exc:
        typer.echo(f"stopped: {exc}", err=True)
        raise typer.Exit(1) from None
    frame, members = real_inputs(date.fromisoformat(end) if end else None, spec.incumbent)
    result = run(
        frame, members, spec=spec, registry=registry,
        out_dir=paths.reports_dir() / "flag-timing",
    )  # fmt: skip
    for name, value in result.counts.items():
        typer.echo(f"{name}: {value}")
    typer.echo(f"report {result.report}")
