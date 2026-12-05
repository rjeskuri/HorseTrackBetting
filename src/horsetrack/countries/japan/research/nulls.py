"""The evaluation protocol v2's nulls for a Win policy's return per ¥100 (#1141, epic #1136).

Every Win policy of the protocol-2 reruns is reported against two nulls, beside its within-race
shuffled-p placebo (`watch_confirm.shuffled_p`, a descriptive row; #1227 archived the module):

- `placebo_full_null(rows, policy, *, seeds)`: the policy rerun end to end, every fitting and
  selection step it makes (a walk-forward k, a selector's pick) included, on each seed's full-model
  placebo (`placebo_full`: the residual ln(p / q_proj) permuted within race, one permutation at
  T-11 and T-6), and settled: one row per seed.
- `odds_matched_null(bets, candidates, *, seeds, edges)`: per seed, `odds_matched_draw`'s random
  Win bets with the policy's own mix of stack fold x Win odds band (`member_fold`, the band of
  `win_odds` under `edges`), drawn from the candidate runners of each cell uniformly without
  replacement, settled at win_dividend (`mining.win_payout`: a late scratch refunded). It asks
  whether the policy beats picking at random at the same prices in the same quarters.

Each takes at least `MIN_SEEDS` distinct seeds, no seed twice, and returns the columns `COLUMNS`
(seed, n_bets, return_per_100; NaN without a bet). Pure: no I/O, no registry.

#1227 archived `research/watch_confirm.py`; what the nulls read from it lives here, copied as it
stood at a593b4c: `placebo_full` (#1064, #1148), `_settle` (the headline settlement) and the
checkpoints `WATCH`, `CONFIRM` and `CHECKPOINTS`.

#1148 (the reruns; the owner's decisions of 2026-12-05): a protocol-2 run scores every Win policy
uncapped (`uncapped_summary`: the headline of every bet at the spec's stake, the day cap's return
descriptive beside it), against cash (`p_against_cash`, from the replicates of the meeting
bootstrap behind the headline's CI) and by the bets a +5% edge needs at its per-bet SD
(`bets_for_edge`), and records both nulls on it (`entry`, `error_entry`). `placebo_full_runs`
permutes once per seed and reruns every policy of a study on the same permuted rows; `OddsPool`
bands a candidate set once for every policy and seed drawn from it. The frozen body's part is
`spec_body` (each study passing what its own selection steps maximise), the record's
`record_params`, the report's `report_lines`. The capped figure is descriptive and never fails a
variant (`descriptive_cap`): when the day cap cannot order a race day it binds on (the bets lack
the spine, or hold a null there), the variant is scored on its uncapped bets, its capped return,
days bound and tickets dropped None, and its record's notes say why (`record_notes`).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd

from horsetrack.core.eval.bootstrap import cluster_means, paired_bootstrap
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.research import mining

MIN_SEEDS = 20
COLUMNS = ["seed", "n_bets", "return_per_100"]
# #1148: a protocol-2 spec's defaults. Ruling: 20 seeds from the ticket's number; the Win bands of
# config/pool_depth.yaml (odds_bands WIN: <=2, 2-3, 3-5, 5-10, 10-20, 20-50, >50).
NULL_SEEDS = tuple(range(1148, 1148 + MIN_SEEDS))
ODDS_EDGES = (2.0, 3.0, 5.0, 10.0, 20.0, 50.0)
# the owner's target (2026-12-05): +5% per ¥100 at a one-sided 5% test with 80% power
EDGE, ALPHA, POWER = 5.0, 0.05, 0.8
CASH = 100.0  # no bet returns its stake
NAMES = ("placebo_full", "odds_matched")
WATCH, CONFIRM = 11, 6  # the full placebo's checkpoints, T-11 and T-6
CHECKPOINTS = (WATCH, CONFIRM)


def check_seeds(seeds: Iterable[int]) -> tuple[int, ...]:
    """`seeds` as ints: at least `MIN_SEEDS` of them, every one distinct, else ValueError."""
    out = tuple(int(s) for s in seeds)
    if len(set(out)) != len(out):
        raise ValueError(f"a null's seeds must be distinct: {out}")
    if len(out) < MIN_SEEDS:
        raise ValueError(f"a null takes at least {MIN_SEEDS} seeds, got {len(out)}")
    return out


def check_edges(edges: Iterable[float]) -> tuple[float, ...]:
    """`edges` as floats: at least one, finite and strictly increasing, else ValueError."""
    out = tuple(float(e) for e in edges)
    if not out or not all(math.isfinite(e) for e in out):
        raise ValueError(f"edges must be finite numbers, at least one: {out}")
    if any(b <= a for a, b in zip(out, out[1:], strict=False)):
        raise ValueError(f"edges must be increasing: {out}")
    return out


def _frame(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS).astype({"seed": int, "n_bets": int})


def placebo_full(rows: pd.DataFrame, *, seed: int, columns: Sequence[str] = ("p",)) -> pd.DataFrame:
    """The full-model placebo (#1064): per race one permutation of its runners on both boards
    (the races and runners in sorted order, numpy default_rng(seed)) moves the residual
    ln(p / q_proj) across them, the same permutation at T-11 and T-6; each checkpoint's p is
    exp(ln_q_proj + the permuted residual) renormalised per race x checkpoint. A runner on one
    board only keeps its residual; rows of other checkpoints and every other column unchanged.
    #1148: each of `columns` is a p, every one moved by the same permutation (several policies'
    p on the same runners, one permutation per seed)."""
    out = rows.copy()
    cp = rows["checkpoint"].to_numpy()
    index = {
        c: pd.DataFrame(
            {
                "race_id": rows["race_id"].astype(str).to_numpy(dtype=object)[at],
                "horse_id": rows["horse_id"].astype(str).to_numpy(dtype=object)[at],
                f"i{c}": at,
            }
        )
        for c in CHECKPOINTS
        for at in [np.flatnonzero(cp == c)]
    }
    both = index[WATCH].merge(index[CONFIRM], on=["race_id", "horse_id"], validate="one_to_one")
    both = both.sort_values(["race_id", "horse_id"], ignore_index=True)
    race = pd.factorize(both["race_id"].to_numpy(dtype=object), sort=True)[0]
    u = np.random.default_rng(seed).random(len(both))
    source = np.lexsort((u, race))  # within each race's block, its runners in the order of u
    board = np.flatnonzero(np.isin(cp, CHECKPOINTS))
    ln_q = rows["ln_q_proj"].to_numpy(dtype=float)
    races = rows["race_id"].astype(str).to_numpy(dtype=object)[board]
    for column in columns:
        resid = np.log(rows[column].to_numpy(dtype=float)) - ln_q
        new = resid.copy()
        for c in CHECKPOINTS:
            at = both[f"i{c}"].to_numpy(dtype=np.int64)
            new[at] = resid[at[source]]
        table = pd.DataFrame({"race": races, "cp": cp[board], "ln_p": ln_q[board] + new[board]})
        groups = table.groupby(["race", "cp"], sort=False)["ln_p"]
        table["e"] = np.exp(table["ln_p"] - groups.transform("max"))
        total = table.groupby(["race", "cp"], sort=False)["e"].transform("sum")
        p = rows[column].to_numpy(dtype=float).copy()
        p[board] = (table["e"] / total).to_numpy(dtype=float)
        out[column] = p
    return out


def placebo_full_null(
    rows: pd.DataFrame,
    policy: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    seeds: Iterable[int],
) -> pd.DataFrame:
    """Per seed, `policy` (rows -> bets with stake and payout, its own selection steps inside) on
    `placebo_full(rows, seed=seed)`, settled: n_bets and 100 x paid / staked."""
    out = []
    for seed in check_seeds(seeds):
        bets = policy(placebo_full(rows, seed=seed))
        out.append((seed, len(bets), mining.per_100(bets)))
    return _frame(out)


def attempt(make: Callable[[], pd.DataFrame]) -> pd.DataFrame | Exception:
    """`make()`'s bets, or the exception that stopped it (one policy's failure, the rest go on)."""
    try:
        return make()
    except Exception as exc:  # recorded on that policy's null entry
        return exc


def placebo_full_runs(
    rows: pd.DataFrame,
    policies: Callable[[pd.DataFrame], Iterable[tuple[str, pd.DataFrame | Exception]]],
    *,
    seeds: Iterable[int],
    columns: Sequence[str] = ("p",),
) -> dict[str, pd.DataFrame | str]:
    """`placebo_full_null` for every policy of a study at once (#1148): per seed ONE
    `placebo_full` of `rows` (each of `columns` a policy's p, every one moved by that one
    permutation), then `policies(fake)`, each policy's (variant, bets) with every fitting and
    selection step rerun on the permuted rows (or the exception that stopped it), each settled
    at once and released. Per variant its rows (`COLUMNS`, a row per seed) or the error text
    that stopped it."""
    seeds = check_seeds(seeds)
    got: dict[str, list[tuple[int, int, float]]] = {}
    errors: dict[str, str] = {}
    for seed in seeds:
        fake = placebo_full(rows, seed=seed, columns=columns)
        for variant, bets in policies(fake):
            if variant in errors:
                continue
            if isinstance(bets, Exception):
                errors[variant] = f"seed {seed}: {type(bets).__name__}: {bets}"
                continue
            got.setdefault(variant, []).append((seed, len(bets), mining.per_100(bets)))
        del fake
    out: dict[str, pd.DataFrame | str] = dict(errors)
    for variant, held in got.items():
        if variant in errors:
            continue
        if [s for s, _, _ in held] != list(seeds):
            out[variant] = "the policy was not rerun on every seed"
        else:
            out[variant] = _frame(held)
    return out


def odds_bands(odds, edges: Sequence[float]) -> np.ndarray:
    """Each Win price's band: the first i with odds <= edges[i], else len(edges); -1 for a price
    that cannot be read (NaN), which no band holds."""
    values = np.asarray(odds, dtype=float)
    bands = np.searchsorted(np.asarray(edges, dtype=float), values, side="left")
    return np.where(np.isfinite(values), bands, -1)


KEYS = ("race_id", "horse_id")


def _cells(frame: pd.DataFrame, edges: Sequence[float]) -> list[tuple[str, int]]:
    """Each row's (member_fold, Win odds band)."""
    folds = frame["member_fold"].astype(str).to_numpy(dtype=object).tolist()
    return list(zip(folds, odds_bands(frame["win_odds"], edges).tolist(), strict=True))


class OddsPool:
    """The candidates of `odds_matched_draw`, banded once (#1148): each (member_fold, Win odds
    band) cell's candidate positions in input order and each candidate's return per 100 yen
    (`mining.win_payout`'s; a winner without a win_dividend refused only when drawn), so every
    policy and seed drawn from one candidate set draws as `odds_matched_draw` would."""

    def __init__(self, candidates: pd.DataFrame, edges: Sequence[float]) -> None:
        self.edges = check_edges(edges)
        self.candidates = candidates
        lists: dict[tuple[str, int], list[int]] = {}
        for i, cell in enumerate(_cells(candidates, self.edges)):
            lists.setdefault(cell, []).append(i)
        self.have = {cell: np.asarray(at, dtype=int) for cell, at in lists.items()}
        refund = ~mining.starters(candidates)
        won = candidates["won"].to_numpy(dtype=bool) & ~refund
        dividend = candidates["win_dividend"].to_numpy(dtype=float)
        self.bad = won & ~np.isfinite(dividend)
        self.paid = np.where(refund, 100.0, np.where(won & ~self.bad, dividend, 0.0))
        self._keys: pd.MultiIndex | None = None

    def _picks(self, bets: pd.DataFrame, seed: int) -> np.ndarray:
        want = Counter(cell for cell in _cells(bets, self.edges) if cell[1] >= 0)
        rng = np.random.default_rng(seed)
        picked: list[int] = []
        for cell in sorted(want):
            pool = self.have.get(cell, np.zeros(0, dtype=int))
            n = want[cell]
            if len(pool) < n:
                raise ValueError(f"cell {cell} has {len(pool)} candidates for {n} bets")
            picked += pool[rng.choice(len(pool), size=n, replace=False)].tolist()
        return np.asarray(sorted(picked), dtype=int)

    def draw(self, bets: pd.DataFrame, *, seed: int) -> pd.DataFrame:
        """`odds_matched_draw` from these candidates."""
        return self.candidates.iloc[self._picks(bets, seed)].reset_index(drop=True)

    def null(self, bets: pd.DataFrame, *, seeds: Iterable[int]) -> pd.DataFrame:
        """`odds_matched_null` from these candidates."""
        out = []
        for seed in check_seeds(seeds):
            at = self._picks(bets, seed)
            if self.bad[at].any():
                raise ValueError("a winning bet has no win_dividend")
            out.append((seed, len(at), float(self.paid[at].mean()) if len(at) else math.nan))
        return _frame(out)

    def matched(self, bets: pd.DataFrame) -> pd.DataFrame:
        """`bets` as the null reads them: each bet's member_fold and win_odds those of its own
        candidate row (race_id, horse_id), the decision board's; a bet that is not a candidate
        has no price, so no cell."""
        if self._keys is None:
            keys = pd.MultiIndex.from_arrays(
                [self.candidates[c].astype(str).to_numpy(dtype=object) for c in KEYS]
            )
            if not keys.is_unique:
                raise ValueError("a candidate runner is listed twice at its checkpoint")
            self._keys = keys
        at = self._keys.get_indexer(
            pd.MultiIndex.from_arrays([bets[c].astype(str).to_numpy(dtype=object) for c in KEYS])
        )
        found = at >= 0
        folds = self.candidates["member_fold"].astype(str).to_numpy(dtype=object)
        odds = self.candidates["win_odds"].to_numpy(dtype=float)
        return pd.DataFrame(
            {
                "member_fold": np.where(found, folds[np.maximum(at, 0)], None),
                "win_odds": np.where(found, odds[np.maximum(at, 0)], np.nan),
            }
        )

    def entry(self, bets: pd.DataFrame, *, seeds: Iterable[int], own: float) -> dict:
        """The odds-matched null entry of a policy's uncapped `bets` (`entry`), or its error."""
        try:
            return entry(self.null(self.matched(bets), seeds=seeds), n_bets=len(bets), own=own)
        except Exception as exc:  # recorded on the policy's record; the run goes on
            return error_entry(seeds, f"{type(exc).__name__}: {exc}")


def odds_matched_draw(
    bets: pd.DataFrame, candidates: pd.DataFrame, *, seed: int, edges: Sequence[float]
) -> pd.DataFrame:
    """Random candidates with `bets`' mix of (member_fold, Win odds band): per cell, in sorted
    cell order, as many as the bets hold there, uniformly without replacement among that cell's
    candidates (numpy default_rng(seed)). A bet or candidate without a Win price is in no cell (a
    bet of none is not matched); a cell with fewer candidates than bets is a ValueError."""
    return OddsPool(candidates, edges).draw(bets, seed=seed)


def odds_matched_null(
    bets: pd.DataFrame,
    candidates: pd.DataFrame,
    *,
    seeds: Iterable[int],
    edges: Sequence[float],
) -> pd.DataFrame:
    """Per seed, `odds_matched_draw`'s runners as flat Win bets settled at win_dividend
    (`mining.win_payout`): n_bets and the mean return per 100 yen (NaN without a bet)."""
    return OddsPool(candidates, edges).null(bets, seeds=seeds)


# --------------------------------------------------------------------------- #1148: the record


def bets_for_edge(sd: float, *, edge: float, alpha: float, power: float) -> int:
    """The bets a one-sided test at level `alpha` needs to detect a mean return per ¥100 of 100 +
    `edge` against 100 with `power`, at a per-bet SD `sd` of the return per ¥100: ((z_{1-alpha}
    + z_power) x sd / edge) ** 2 rounded up; 0 at sd 0. A negative or non-finite sd, an edge
    <= 0, or an alpha or power outside (0, 1) is a ValueError."""
    sd, edge, alpha, power = float(sd), float(edge), float(alpha), float(power)
    if not math.isfinite(sd) or sd < 0:
        raise ValueError(f"sd must be a finite number >= 0, got {sd}")
    if not math.isfinite(edge) or edge <= 0:
        raise ValueError(f"edge must be a positive number, got {edge}")
    for name, value in (("alpha", alpha), ("power", power)):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {value}")
    z = NormalDist().inv_cdf
    return int(math.ceil(((z(1.0 - alpha) + z(power)) * sd / edge) ** 2))


def per_bet(bets: pd.DataFrame) -> np.ndarray:
    """Each bet's return per ¥100: 100 x payout / stake."""
    return 100.0 * bets["payout"].to_numpy(dtype=float) / bets["stake"].to_numpy(dtype=float)


def p_against_cash(bets: pd.DataFrame, *, n_boot: int, seed: int) -> float | None:
    """The one-sided p of the bets' return per ¥100 against cash (100): (1 + the replicates at or
    below 100) / (1 + n_boot), over the replicates of the meeting bootstrap behind the headline's
    CI (`core.eval.bootstrap.cluster_means`, the per-bet returns clustered by meeting_id, the same
    n_boot and seed as `_settle`), so it is below 1 - level exactly when the CI's
    lower bound clears 100. None without a bet."""
    if not len(bets):
        return None
    codes, _ = pd.factorize(bets["meeting_id"].astype(str).to_numpy(dtype=object), sort=True)
    means = cluster_means(per_bet(bets), codes, n_boot=n_boot, seed=seed)
    return float((1 + int((means <= CASH).sum())) / (1 + len(means)))


def cash_and_power(bets: pd.DataFrame, *, n_boot: int, seed: int) -> dict:
    """p_against_cash, sd_per_100 (the per-bet SD, ddof 1; None with fewer than two bets) and
    bets_needed (`bets_for_edge` at the owner's +5%, None without an SD)."""
    sd = float(np.std(per_bet(bets), ddof=1)) if len(bets) >= 2 else None
    needed = None if sd is None else bets_for_edge(sd, edge=EDGE, alpha=ALPHA, power=POWER)
    return {
        "p_against_cash": p_against_cash(bets, n_boot=n_boot, seed=seed),
        "sd_per_100": sd,
        "bets_needed": needed,
    }


# a failed protocol-2 variant's extra figures
NO_P2 = dict.fromkeys(("p_against_cash", "sd_per_100", "bets_needed")) | {
    "return_per_100_capped": math.nan
}


CAP_NOTE = "day_cap"  # a protocol-2 record's notes: why its descriptive capped figure is missing


def _settle(bets: pd.DataFrame, *, n_boot: int, level: float, seed: int) -> dict:
    """The bets' number, refunds and meetings, return per 100 yen and one-sided meeting-bootstrap
    bounds (mining._settle's, on any set of bets)."""
    if bets.empty:
        return dict(mining._NO_BET)
    stake = bets["stake"].to_numpy(dtype=float)
    payout = bets["payout"].to_numpy(dtype=float)
    index = pd.RangeIndex(len(bets))
    interval = paired_bootstrap(
        pd.Series(100.0 * payout / stake, index=index),
        pd.Series(bets["meeting_id"].astype(str).to_numpy(dtype=object), index=index),
        n_boot=n_boot,
        level=level,
        seed=seed,
    )
    refund = (
        bets["refund"].to_numpy(dtype=bool)
        if "refund" in bets.columns
        else np.zeros(len(bets), dtype=bool)
    )
    return {
        "n_bets": len(bets),
        "n_refunds": int(refund.sum()),
        "n_meetings": int(bets["meeting_id"].nunique()),
        "return_per_100": 100.0 * float(payout.sum()) / float(stake.sum()),
        "ci_lo": interval.lo,
        "ci_hi": interval.hi,
    }


def descriptive_cap(
    bets: pd.DataFrame, *, checkpoint: int, ratio, cap_yen: int | None
) -> day_cap.Capped | str:
    """Protocol 2's day cap, descriptive (#1148): `betting.day_cap.cap_bets` of the bets, or the
    text of why it could not be applied (a race day the cap binds on that the bets cannot order:
    a spine column missing or null), so the variant is still scored on its uncapped bets."""
    try:
        return day_cap.cap_bets(bets, checkpoint=checkpoint, ratio=ratio, cap_yen=cap_yen)
    except Exception as exc:  # descriptive only: on the record's notes, never a failed variant
        return f"the descriptive capped figure was not computed: {type(exc).__name__}: {exc}"


def uncapped_summary(
    bets: pd.DataFrame, capped: day_cap.Capped | str, *, n_boot: int, level: float, seed: int
) -> dict:
    """A protocol-2 variant's figures (#1148): the headline of every bet, uncapped
    (`_settle`'s), the day cap's return (`capped`, `descriptive_cap` of the same bets) and its
    days and drops descriptive beside it, `cash_and_power`. A `capped` text (the cap could not be
    applied) leaves the capped return, days and drops None and the text under `CAP_NOTE`."""
    kept = bets.reset_index(drop=True)
    summary = _settle(kept, n_boot=n_boot, level=level, seed=seed)
    if isinstance(capped, str):
        summary |= {
            "return_per_100_uncapped": mining.per_100(bets),
            "cap_days_bound": None,
            "cap_tickets_dropped": None,
            "return_per_100_capped": math.nan,
            CAP_NOTE: capped,
        }
    else:
        summary |= mining.cap_figures(bets, capped)
        summary["return_per_100_capped"] = mining.per_100(capped.bets)
    return summary | cash_and_power(kept, n_boot=n_boot, seed=seed)


def record_notes(summary: Mapping, error: str = "") -> dict[str, str] | None:
    """A record's notes: its error (a failed variant), else why its descriptive capped figure is
    missing (`CAP_NOTE`, protocol 2), else None (a protocol-1 record's, as before)."""
    if error:
        return {"error": error}
    note = summary.get(CAP_NOTE)
    return {CAP_NOTE: str(note)} if note else None


def count_text(value) -> str:
    """A count for a report cell: "-" for one not computed (None or NaN)."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return str(int(value))


def _opt(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _count(value) -> int | None:
    held = _opt(value)
    return None if held is None else int(held)


def record_params(summary: Mapping, cap_yen: int) -> dict:
    """A protocol-2 record's params beside its uncapped headline: the cap and its descriptive
    return, days and drops (None when the cap could not be applied), the p against cash, the
    per-bet SD and the bets a +5% edge needs."""
    needed = summary.get("bets_needed")
    return {
        "day_cap": int(cap_yen),
        "return_per_100_capped": _opt(summary.get("return_per_100_capped")),
        "cap_days_bound": _count(summary.get("cap_days_bound", 0)),
        "cap_tickets_dropped": _count(summary.get("cap_tickets_dropped", 0)),
        "p_against_cash": _opt(summary.get("p_against_cash")),
        "sd_per_100": _opt(summary.get("sd_per_100")),
        "bets_needed": None if needed is None else int(needed),
    }


def entry(null: pd.DataFrame, *, n_bets: int, own: float) -> dict:
    """A record's null entry from a null's rows (`COLUMNS`): the seeds, per seed its bets and
    return per ¥100 (None without a bet), the mean of the returns that exist and (1 + #{seed
    return >= the policy's own}) / (1 + #{seeds with a return}), None when the policy has no bet
    or no seed a return."""
    n = [int(x) for x in null["n_bets"]]
    returns = [
        float(r) if k and math.isfinite(float(r)) else None
        for k, r in zip(n, null["return_per_100"], strict=True)
    ]
    have = [r for r in returns if r is not None]
    p = None
    if n_bets > 0 and math.isfinite(float(own)) and have:
        tie = 1e-9 * max(1.0, abs(float(own)))  # a seed returning the policy's own counts
        p = (1 + sum(r >= float(own) - tie for r in have)) / (1 + len(have))
    return {
        "seeds": [int(s) for s in null["seed"]],
        "n_bets": n,
        "return_per_100": returns,
        "mean": float(np.mean(have)) if have else None,
        "p_value": p,
    }


def error_entry(seeds: Iterable[int], error: str) -> dict:
    """A null that could not be computed for a policy: its error on the record (non-empty)."""
    return {
        "seeds": [int(s) for s in seeds],
        "n_bets": [],
        "return_per_100": [],
        "mean": None,
        "p_value": None,
        "error": str(error) or "unknown error",
    }


def placebo_entries(
    runs: dict[str, pd.DataFrame | str] | str,
    own: Mapping[str, tuple[int, float]],
    seeds: Iterable[int],
) -> dict[str, dict]:
    """Per variant of `own` (variant -> its uncapped bets and return) its placebo_full entry from
    `placebo_full_runs`' result (or its error; `runs` a text: the whole null failed)."""
    out = {}
    for variant, (n, ret) in own.items():
        held = runs if isinstance(runs, str) else runs.get(variant, "the policy was not rerun")
        if isinstance(held, str):
            out[variant] = error_entry(seeds, held)
        else:
            out[variant] = entry(held, n_bets=n, own=ret)
    return out


# --------------------------------------------------------------------------- #1148: the spec


def spec_body(spec, *, objective: str, descriptive: str, ledger: bool) -> dict:
    """What a protocol-2 spec freezes besides protocol_body (#1148): the nulls' seeds and odds
    bands, how it scores and selects (uncapped, the cap descriptive) and the +5% power figure.
    The study's own texts: `objective`, what each of its selection steps maximises; `descriptive`,
    its rows that carry no null; `ledger`, whether it writes a bet ledger (then of every bet)."""
    headline = (
        "the return per 100 yen of every bet at stake_yen, its one-sided meeting-bootstrap CI "
        "and its p against cash (no bet, 100) are uncapped"
    )
    return {
        "nulls": {
            "seeds": [int(s) for s in spec.null_seeds],
            "odds_edges": [float(e) for e in spec.odds_edges],
            "placebo_full": "per seed one watch_confirm.placebo_full of the policy's rows at T-11 "
            "and T-6 (the residual ln(p / q_proj) of each out-of-fold p the study's policies read "
            "permuted within race, one permutation at both checkpoints shared by every policy of "
            "the study; those p are permuted, never refitted), then every fitting and selection "
            "step the policy makes on them rerun on the permuted rows (every walk-forward k, "
            "stage fit, selector pick and half-life recomputed, never the real run's picks), its "
            "bets settled uncapped at stake_yen",
            "odds_matched": "nulls.odds_matched_null: per seed as many runners per (member_fold, "
            "Win odds band of odds_edges) as the policy bet there, drawn uniformly without "
            "replacement from the runners it could have bet at its decision checkpoint on the "
            "races its record is scored on, banded on the Win price on that checkpoint's board "
            "(the master frame's board_t11 / board_t6, never the final odds; a bet without that "
            "price is in no band and not drawn for), settled at win_dividend, a runner scratched "
            "after the decision refunded (mining.win_payout)",
            "p_value": "(1 + #{seed returns >= the policy's uncapped return}) / (1 + #{seeds "
            "with a return}); none without a bet or without a seed return",
            "failure": "a null that cannot be computed for a policy is the entry's error on its "
            "record; the run goes on",
            "descriptive": descriptive,
        },
        "scoring": {
            "primary": "uncapped",
            "selection": "uncapped",
            "capped": "descriptive",
            "headline": headline + ("; the bet ledger holds every bet" if ledger else ""),
            "objective": objective,
            "p_against_cash": "(1 + #{replicates <= 100}) / (1 + n_boot) over the replicates of "
            "the meeting bootstrap behind the headline's CI (same n_boot and seed)",
            "day_cap": "return_per_100_capped: the same bets through betting.day_cap.cap_bets at "
            "day_cap_yen, beside the days it bound and the tickets it dropped, descriptive only "
            "(the owner, #1148, 2026-12-05)",
        },
        "bets_needed": {
            "edge": EDGE,
            "alpha": ALPHA,
            "power": POWER,
            "rule": "((z_{1-alpha} + z_power) x sd_per_100 / edge) ** 2 rounded up, sd_per_100 "
            "the uncapped bets' per-bet SD of the return per 100 yen (ddof 1)",
        },
    }


# --------------------------------------------------------------------------- #1148: the report


def report_lines(rows: Iterable[tuple[str, Mapping, Mapping | None]]) -> list[str]:
    """The private report's protocol-2 table: per Win policy (variant, its summary, its nulls)
    the uncapped headline, its p against cash, the bets +5% needs, the capped return and both
    nulls' mean and p (or their error)."""
    fmt, rows = mining._fmt, list(rows)
    lines = [
        "",
        "## Against cash and the nulls (protocol 2: every bet, uncapped)",
        "",
        f"p vs cash: the one-sided meeting-bootstrap p of the return against 100; bets for +5%: "
        f"at alpha {ALPHA:g} and power {POWER:g} at the per-bet SD; each null over its seeds, "
        "its mean and the p of the policy's return (the capped return descriptive).",
        "",
        "| variant | bets | return | p vs cash | SD/bet | bets for +5% | capped | placebo_full "
        "mean | p | odds-matched mean | p |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for variant, s, held in rows:
        cells = []
        for name in NAMES:
            e = (held or {}).get(name)
            if e is None or e.get("error"):
                cells += ["error" if e else "-", "-"]
            else:
                cells += [fmt(e["mean"]), fmt(e["p_value"])]
        lines.append(
            f"| {variant.replace('|', '/')} | {int(s['n_bets'])} | {fmt(s['return_per_100'])} | "
            f"{fmt(s.get('p_against_cash'))} | {fmt(s.get('sd_per_100'))} | "
            f"{fmt(s.get('bets_needed'))} | {fmt(s.get('return_per_100_capped'))} | "
            + " | ".join(cells)
            + " |"
        )
    errors = [
        f"- {variant.replace('|', '/')} {name}: {e['error']}"
        for variant, _, held in rows
        for name, e in (held or {}).items()
        if e.get("error")
    ]
    return lines + (["", "Null errors:", "", *errors] if errors else [])
