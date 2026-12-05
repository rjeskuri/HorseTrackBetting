"""`research/nulls.py`, the evaluation protocol v2's nulls (#1141, #1148), on their own.

#1148 scored the protocol-2 reruns (watch_confirm, board_shape, move_interaction) against both
nulls; #1227 archives those studies with the tests of their run wiring. What stays is the nulls
module's own behaviour, pinned here (the placebo_full_null and odds-matched draws are in
test_eval_protocol_v2.py).

The bets a +5% edge needs. `nulls.bets_for_edge(sd, *, edge, alpha, power) -> int`: the bets a
one-sided test at level alpha needs to detect a mean return per ¥100 of 100 + edge against 100 with
the given power, at a per-bet SD `sd` of the return per ¥100: n = ((z_{1-alpha} + z_{power}) * sd /
edge) ** 2 rounded up (z the standard normal quantile); 0 when sd is 0. A negative or non-finite
sd, an edge <= 0, or an alpha or power outside (0, 1) is a ValueError.

#1227: what the nulls took from `research/watch_confirm.py` now lives in `research/nulls.py`, and
every null runs with watch_confirm gone (each test here runs with it unimportable):

- `nulls.placebo_full(rows, *, seed, columns=("p",)) -> DataFrame` is defined in nulls
  (`placebo_full.__module__`), with #1064's contract: `rows` the T-11 and T-6 rows (race_id,
  horse_id, checkpoint 11 or 6, p, ln_q_proj, other columns allowed). Per race one permutation of
  its runners (numpy default_rng(seed), the races and runners taken in sorted order, so the result
  depends on the rows' values and never on their order) moves the model's residual against the
  market, ln(p / q_proj), across the runners; the same permutation at T-11 and at T-6; each
  checkpoint's new p is exp(ln_q_proj + the permuted residual), renormalised to sum to 1 per race x
  checkpoint. Every key, row and other column is unchanged. #1148: each of `columns` is a p, every
  one moved by that same permutation; a column not named is left as it was.
- `placebo_full_null(rows, policy, *, seeds)`: per seed `policy(placebo_full(rows, seed=seed))`
  settled, (seed, n_bets, return_per_100). `placebo_full_runs(rows, policies, *, seeds, columns)`:
  per seed one `placebo_full(rows, seed=seed, columns=columns)` and every policy of `policies(fake)`
  on it; per variant its rows, the same as `placebo_full_null` gives for that policy alone, or the
  text of the first exception that stopped it ("seed <s>: <type>: <message>").
- `uncapped_summary(bets, capped, *, n_boot, level, seed)`: the headline of every bet (the
  settlement watch_confirm._settle gave): n_bets, n_refunds (the bets' `refund` flags), n_meetings,
  return_per_100 = 100 x paid / staked, and ci_lo and ci_hi, the one-sided meeting-bootstrap
  bounds (`core.eval.bootstrap.paired_bootstrap` of each bet's 100 x payout / stake clustered by
  meeting_id at that n_boot, level and seed); a `capped` text (the cap could not be applied) leaves
  return_per_100_capped NaN, cap_days_bound and cap_tickets_dropped None and the text under
  `CAP_NOTE`, beside return_per_100_uncapped, the bets' own return. No bet: n_bets 0, the figures
  NaN.

Every value is synthetic (D21).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.countries.japan.research import nulls

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS / "countries" / "japan" / "research"))
import ensemble_support as S  # noqa: E402
import watch_confirm_support as W  # noqa: E402

WATCH_CONFIRM = "horsetrack.countries.japan.research.watch_confirm"
SEEDS = tuple(range(1148, 1168))  # 20 distinct seeds


@pytest.fixture(autouse=True)
def no_watch_confirm(monkeypatch):
    """research.watch_confirm unimportable, as once it is archived: an import of it (absolute or
    from its package) raises ImportError."""
    import horsetrack.countries.japan.research as research

    monkeypatch.setitem(sys.modules, WATCH_CONFIRM, None)
    monkeypatch.delattr(research, "watch_confirm", raising=False)


def own_bets_needed(sd: float, *, edge: float, alpha: float, power: float) -> float:
    """((z_{1-alpha} + z_power) * sd / edge) ** 2, before rounding up (first principles)."""
    z = NormalDist().inv_cdf
    return ((z(1.0 - alpha) + z(power)) * sd / edge) ** 2


def ceilings(x: float) -> set[int]:
    """x rounded up, either way of a floating hair at an integer."""
    return {math.ceil(x - 1e-9), math.ceil(x + 1e-9)}


# =========================================================================== 1. the helper

# (per-bet SD of the return per 100 yen, edge, alpha, power)
POWER_CASES = [
    (300.0, 5.0, 0.05, 0.8),
    (600.0, 5.0, 0.05, 0.8),
    (300.0, 10.0, 0.05, 0.8),
    (300.0, 5.0, 0.01, 0.8),
    (300.0, 5.0, 0.05, 0.9),
    (120.0, 5.0, 0.10, 0.5),
    (45.5, 2.5, 0.025, 0.95),
    (1.0, 5.0, 0.05, 0.8),
]


def test_bets_for_edge_is_the_one_sided_sample_size_rounded_up():
    """nulls.bets_for_edge: ((z_{1-alpha} + z_power) * sd / edge) ** 2 rounded up, over SDs,
    edges, levels and powers that each move it (twice the SD four times the bets; twice the edge a
    quarter); 0 at sd 0; a bad input a ValueError."""
    got = {}
    for sd, edge, alpha, power in POWER_CASES:
        n = nulls.bets_for_edge(sd, edge=edge, alpha=alpha, power=power)
        assert isinstance(n, int) and not isinstance(n, bool), (sd, edge, alpha, power, n)
        want = own_bets_needed(sd, edge=edge, alpha=alpha, power=power)
        assert n in ceilings(want), (sd, edge, alpha, power, n, want)
        got[(sd, edge, alpha, power)] = n
    assert len(set(got.values())) == len(got), got  # every dimension moves it
    assert nulls.bets_for_edge(0.0, edge=5.0, alpha=0.05, power=0.8) == 0
    for sd, edge, alpha, power in (
        (-1.0, 5.0, 0.05, 0.8),
        (math.nan, 5.0, 0.05, 0.8),
        (math.inf, 5.0, 0.05, 0.8),
        (300.0, 0.0, 0.05, 0.8),
        (300.0, -5.0, 0.05, 0.8),
        (300.0, 5.0, 0.0, 0.8),
        (300.0, 5.0, 1.0, 0.8),
        (300.0, 5.0, 0.05, 0.0),
        (300.0, 5.0, 0.05, 1.0),
    ):
        with pytest.raises(ValueError):
            nulls.bets_for_edge(sd, edge=edge, alpha=alpha, power=power)


# =========================================================================== 2. placebo_full


@pytest.fixture(scope="module")
def world_plain() -> S.World:
    return W.make_world(seed=2045, late=False)


def _placebo_rows(world: S.World, n_races: int) -> pd.DataFrame:
    """The board member's rows at T-11 and T-6 on the first races, the T-6 rows in reverse order
    and the T-11 rows shuffled, so a positional permutation would not line up."""
    races = sorted(set(world.frame["race_id"].astype(str)))[:n_races]
    rows = W.rows_with_p(world, S.BOARD, races=races)
    t11 = rows.loc[rows["checkpoint"] == 11].sample(frac=1.0, random_state=3)
    t6 = rows.loc[rows["checkpoint"] == 6].iloc[::-1]
    return pd.concat([t6, t11], ignore_index=True)


def _centred_residuals(
    rows: pd.DataFrame, checkpoint: int, column: str = "p"
) -> dict[str, dict[str, float]]:
    """Per race, each runner's ln(column / q_proj) at `checkpoint` less the race's mean of it (a
    renormalisation shifts every runner by the same constant, so the centred values survive it)."""
    at = rows.loc[rows["checkpoint"].to_numpy() == checkpoint]
    res = np.log(at[column].to_numpy(dtype=float)) - at["ln_q_proj"].to_numpy(dtype=float)
    table = pd.DataFrame(
        {"race_id": at["race_id"].astype(str), "horse_id": at["horse_id"].astype(str), "r": res}
    )
    table["r"] = table["r"] - table.groupby("race_id")["r"].transform("mean")
    out: dict[str, dict[str, float]] = {}
    for race, group in table.groupby("race_id"):
        out[str(race)] = dict(zip(group["horse_id"], group["r"].astype(float), strict=True))
    return out


def _recover(orig: dict[str, float], new: dict[str, float], where: str) -> dict[str, str]:
    """The permutation h -> j with new[h] == orig[j] (centred residuals of one race)."""
    horses = sorted(orig)
    values = np.array([orig[h] for h in horses])
    gaps = np.diff(np.sort(values))
    assert set(new) == set(orig), f"{where}: the runners changed"
    assert gaps.min() > 1e-7, f"premise, {where}: the residuals are distinct"
    perm = {}
    for h, v in new.items():
        j = int(np.argmin(np.abs(values - v)))
        assert abs(values[j] - v) < 1e-9, (
            f"{where}: {h}'s new residual {v} is none of the race's residuals"
        )
        perm[h] = horses[j]
    assert sorted(perm.values()) == horses, f"{where}: not a permutation"
    return perm


def _keyed(rows: pd.DataFrame, column: str = "p") -> pd.Series:
    table = rows.assign(race_id=rows["race_id"].astype(str), horse_id=rows["horse_id"].astype(str))
    return table.set_index(["race_id", "horse_id", "checkpoint"])[column].astype(float).sort_index()


def test_placebo_full_is_defined_in_nulls():
    """#1227: the full-model placebo is the nulls module's own, not a name it re-exports."""
    assert callable(getattr(nulls, "placebo_full", None)), "nulls has no placebo_full"
    assert nulls.placebo_full.__module__ == nulls.__name__


def test_full_placebo_permutes_residuals_identically_at_both_checkpoints(world_plain):
    """`placebo_full` moves the model's residual ln(p / q_proj) across each race's runners with one
    permutation applied at T-11 and at T-6 alike (recovered at each checkpoint independently, they
    are the same map), so each race keeps its residuals as a multiset at each checkpoint and its
    market structure (ln_q_proj untouched); p sums to 1 per race x checkpoint; every key and other
    column is unchanged; the result is seeded, depends on the seed and never on the rows' order."""
    rows = _placebo_rows(world_plain, 300)
    sums = rows.groupby(["race_id", "checkpoint"])["p"].sum().to_numpy(dtype=float)
    np.testing.assert_allclose(sums, 1.0, atol=1e-9, err_msg="premise: p a distribution")
    out = nulls.placebo_full(rows, seed=1064)

    key = ["race_id", "horse_id", "checkpoint"]
    assert len(out) == len(rows)
    both = rows.merge(out, on=key, suffixes=("", "_f"), validate="one_to_one")
    assert len(both) == len(rows), "the placebo changed the keys"
    for column in ("ln_q_proj", "won", "win_dividend", "meeting_id", "race_date", "ln_q_final"):
        if column in rows.columns:
            np.testing.assert_array_equal(
                both[column].to_numpy(), both[f"{column}_f"].to_numpy(), err_msg=column
            )
    p = out["p"].to_numpy(dtype=float)
    assert np.all(np.isfinite(p) & (p > 0) & (p < 1))
    renorm = out.groupby(["race_id", "checkpoint"])["p"].sum().to_numpy(dtype=float)
    np.testing.assert_allclose(renorm, 1.0, atol=1e-9, err_msg="not renormalised per race")

    before = {cp: _centred_residuals(rows, cp) for cp in (11, 6)}
    after = {cp: _centred_residuals(out, cp) for cp in (11, 6)}
    moved = 0
    for race in before[11]:
        perms = {
            cp: _recover(before[cp][race], after[cp][race], f"{race} T-{cp}") for cp in (11, 6)
        }
        assert perms[11] == perms[6], f"{race}: T-11 and T-6 permuted differently"
        moved += int(any(h != j for h, j in perms[11].items()))
    assert moved >= 0.9 * len(before[11]), f"only {moved} of {len(before[11])} races permuted"

    # seeded, seed-dependent and free of the rows' order
    again = nulls.placebo_full(rows.iloc[::-1].reset_index(drop=True), seed=1064)
    np.testing.assert_allclose(_keyed(again).to_numpy(), _keyed(out).to_numpy(), atol=1e-12)
    other = nulls.placebo_full(rows, seed=1065)
    differ = (_keyed(other) - _keyed(out)).abs().groupby(level=0).max()
    assert (differ > 1e-9).sum() >= 0.5 * len(before[11]), "the seed does not change the placebo"


def test_full_placebo_never_reads_the_real_t6_ratio(world_plain):
    """The full placebo's T-6 flag is another runner's: per race, each runner's placebo T-6 ratio
    is the real T-6 ratio of the runner its T-11 residual came from (the same permutation, up to
    the race's renormalising constant), never its own unless the permutation fixes it."""
    rows = _placebo_rows(world_plain, 300)
    out = nulls.placebo_full(rows, seed=1064)
    real, fake = W.paired_boards(rows), W.paired_boards(out)
    on = ["race_id", "horse_id"]
    both = fake.merge(real[[*on, "ratio_6"]], on=on, suffixes=("", "_real"), validate="one_to_one")
    assert len(both) == len(real) == len(fake)

    orig_11 = _centred_residuals(rows, 11)
    perms = {
        race: _recover(orig_11[race], new, f"{race} T-11")
        for race, new in _centred_residuals(out, 11).items()
    }
    real_6 = dict(zip(real["horse_id"].astype(str), real["ratio_6"].astype(float), strict=True))
    own_kept, checked = 0, 0
    for race, group in both.groupby("race_id"):
        perm = perms[str(race)]
        horses = group["horse_id"].astype(str).tolist()
        fake_6 = group["ratio_6"].to_numpy(dtype=float)
        source = np.array([real_6[perm[h]] for h in horses])
        scale = fake_6 / source
        np.testing.assert_allclose(
            scale, scale[0], rtol=1e-9, err_msg=f"{race}: T-6 flag not the permuted runner's"
        )
        if any(perm[h] != h for h in horses):
            checked += 1
            own = fake_6 / group["ratio_6_real"].to_numpy(dtype=float)
            own_kept += int(np.allclose(own, own[0], rtol=1e-6))
    assert checked >= 0.9 * len(perms), "premise: the races are permuted"
    assert own_kept == 0, f"{own_kept} permuted races kept their own T-6 ratio"


def _with_second_p(rows: pd.DataFrame) -> pd.DataFrame:
    """`rows` plus p2, a second policy's p on the same runners: p times a seeded per-runner factor
    (the same at both checkpoints), renormalised per race x checkpoint."""
    keys = rows["race_id"].astype(str) + "|" + rows["horse_id"].astype(str)
    codes, uniques = pd.factorize(keys, sort=True)
    factor = np.exp(np.random.default_rng(7).normal(0.0, 0.5, len(uniques)))[codes]
    raw = pd.Series(rows["p"].to_numpy(dtype=float) * factor, index=rows.index)
    total = raw.groupby([rows["race_id"], rows["checkpoint"]]).transform("sum")
    return rows.assign(p2=(raw / total).to_numpy(dtype=float))


def test_full_placebo_moves_every_named_p_by_one_permutation(world_plain):
    """#1148: with columns=("p", "p2") both p's are moved by the same permutation per race (each
    recovered on its own residuals), each renormalised; p is moved exactly as with p alone, and a
    p not named (p2 under the default columns) is left as it was."""
    rows = _with_second_p(_placebo_rows(world_plain, 120))
    out = nulls.placebo_full(rows, seed=1148, columns=("p", "p2"))
    alone = nulls.placebo_full(rows, seed=1148)
    np.testing.assert_allclose(_keyed(out).to_numpy(), _keyed(alone).to_numpy(), atol=1e-12)
    np.testing.assert_array_equal(_keyed(alone, "p2").to_numpy(), _keyed(rows, "p2").to_numpy())
    renorm = out.groupby(["race_id", "checkpoint"])["p2"].sum().to_numpy(dtype=float)
    np.testing.assert_allclose(renorm, 1.0, atol=1e-9, err_msg="p2 not renormalised per race")
    moved = 0
    for cp in (11, 6):
        p_before, p_after = _centred_residuals(rows, cp), _centred_residuals(out, cp)
        q_before, q_after = _centred_residuals(rows, cp, "p2"), _centred_residuals(out, cp, "p2")
        for race in p_before:
            perm_p = _recover(p_before[race], p_after[race], f"{race} T-{cp} p")
            perm_q = _recover(q_before[race], q_after[race], f"{race} T-{cp} p2")
            assert perm_p == perm_q, f"{race} T-{cp}: p and p2 permuted differently"
            moved += int(any(h != j for h, j in perm_p.items()))
    assert moved >= 0.9 * 2 * len(_centred_residuals(rows, 11)), "premise: the races are permuted"


# =========================================================================== 3. the placebo nulls

STAKE = 100.0


def _bets(rows: pd.DataFrame, column: str, k: float) -> pd.DataFrame:
    """A Win policy: 100 yen on every T-6 runner whose `column` / q_proj is at least k."""
    t6 = rows.loc[rows["checkpoint"].to_numpy() == 6]
    ratio = t6[column].to_numpy(dtype=float) / np.exp(t6["ln_q_proj"].to_numpy(dtype=float))
    bets = t6.loc[ratio >= k]
    won = bets["won"].to_numpy(dtype=bool)
    paid = np.where(won, bets["win_dividend"].to_numpy(dtype=float) * STAKE / 100.0, 0.0)
    return bets.assign(stake=STAKE, payout=paid)


def _settled(bets: pd.DataFrame) -> tuple[int, float]:
    if not len(bets):
        return 0, math.nan
    return len(bets), 100.0 * float(bets["payout"].sum()) / float(bets["stake"].sum())


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def test_the_placebo_nulls_rerun_every_policy_on_each_seeds_placebo(world_plain):
    """placebo_full_null and placebo_full_runs, with watch_confirm unimportable: per seed the
    policy on that seed's placebo_full rows, settled; the runs give each policy the rows its own
    null gives, a policy reading p2 the rows of the placebo moving p2, and a failing policy the
    text of its first failure."""
    rows = _with_second_p(_placebo_rows(world_plain, 200))

    def on_p(fake):
        return _bets(fake, "p", 1.2)

    def on_p2(fake):
        return _bets(fake, "p2", 1.3)

    got = nulls.placebo_full_null(rows, on_p, seeds=SEEDS)
    assert list(got["seed"].astype(int)) == list(SEEDS)
    want = {s: _settled(on_p(nulls.placebo_full(rows, seed=s))) for s in SEEDS}
    assert len({round(v[1], 9) for v in want.values()}) > 5, "premise: the seeds differ"
    for seed, n, ret in zip(got["seed"], got["n_bets"], got["return_per_100"], strict=True):
        assert int(n) == want[int(seed)][0], seed
        assert _same(float(ret), want[int(seed)][1]), seed

    def policies(fake):
        yield "on_p", on_p(fake)
        yield "on_p2", on_p2(fake)
        yield "broken", ValueError("no board")

    runs = nulls.placebo_full_runs(rows, policies, seeds=SEEDS, columns=("p", "p2"))
    assert set(runs) == {"on_p", "on_p2", "broken"}
    assert isinstance(runs["broken"], str) and runs["broken"].startswith(f"seed {SEEDS[0]}: ")
    assert "ValueError" in runs["broken"] and "no board" in runs["broken"]
    for variant, policy in (("on_p", on_p), ("on_p2", on_p2)):
        frame = runs[variant]
        assert isinstance(frame, pd.DataFrame), (variant, frame)
        assert list(frame["seed"].astype(int)) == list(SEEDS), variant
        for seed, n, ret in zip(
            frame["seed"], frame["n_bets"], frame["return_per_100"], strict=True
        ):
            fake = nulls.placebo_full(rows, seed=int(seed), columns=("p", "p2"))
            n_want, r_want = _settled(policy(fake))
            assert int(n) == n_want and _same(float(ret), r_want), (variant, seed)


# =========================================================================== 4. uncapped_summary

# (meeting, payout in yen of a 1,000-yen bet, refunded)
SUMMARY_BETS = [
    ("M1", 0.0, False),
    ("M1", 4200.0, False),
    ("M1", 1000.0, True),
    ("M2", 0.0, False),
    ("M2", 0.0, False),
    ("M2", 2600.0, False),
    ("M3", 0.0, False),
    ("M3", 1000.0, True),
    ("M4", 9800.0, False),
    ("M4", 0.0, False),
    ("M5", 0.0, False),
    ("M5", 1700.0, False),
]


def summary_bets() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "race_id": [f"R{i}" for i in range(len(SUMMARY_BETS))],
            "horse_id": [f"H{i}" for i in range(len(SUMMARY_BETS))],
            "meeting_id": [m for m, _, _ in SUMMARY_BETS],
            "stake": 1000.0,
            "payout": [p for _, p, _ in SUMMARY_BETS],
            "refund": [r for _, _, r in SUMMARY_BETS],
        }
    )


@pytest.mark.parametrize(("n_boot", "level", "seed"), [(400, 0.95, 1227), (250, 0.9, 7)])
def test_uncapped_summary_settles_every_bet_with_meeting_bootstrap_bounds(n_boot, level, seed):
    """The headline of every bet (watch_confirm._settle's settlement, now the nulls module's):
    counts, refunds, meetings, 100 x paid / staked and the one-sided meeting-bootstrap bounds at
    the given n_boot, level and seed; a capped text gives no capped figure and keeps the text."""
    bets = summary_bets()
    note = "the descriptive capped figure was not computed: KeyError: 'post_utc'"
    got = nulls.uncapped_summary(bets, note, n_boot=n_boot, level=level, seed=seed)

    paid = sum(p for _, p, _ in SUMMARY_BETS)
    want_return = 100.0 * paid / (1000.0 * len(SUMMARY_BETS))
    index = pd.RangeIndex(len(bets))
    interval = paired_bootstrap(
        pd.Series(100.0 * bets["payout"].to_numpy() / 1000.0, index=index),
        pd.Series(bets["meeting_id"].to_numpy(dtype=object), index=index),
        n_boot=n_boot,
        level=level,
        seed=seed,
    )
    assert got["n_bets"] == 12
    assert got["n_refunds"] == 2
    assert got["n_meetings"] == 5
    assert got["return_per_100"] == pytest.approx(want_return, rel=1e-12)
    assert got["ci_lo"] == pytest.approx(interval.lo, rel=1e-12)
    assert got["ci_hi"] == pytest.approx(interval.hi, rel=1e-12)
    assert got["ci_lo"] < got["return_per_100"] < got["ci_hi"]
    assert got["return_per_100_uncapped"] == pytest.approx(want_return, rel=1e-12)
    assert math.isnan(got["return_per_100_capped"])
    assert got["cap_days_bound"] is None and got["cap_tickets_dropped"] is None
    assert got[nulls.CAP_NOTE] == note


def test_uncapped_summary_of_no_bet_is_zero_bets_and_no_figure():
    got = nulls.uncapped_summary(summary_bets().iloc[:0], "no cap", n_boot=100, level=0.95, seed=1)
    assert (got["n_bets"], got["n_refunds"], got["n_meetings"]) == (0, 0, 0)
    for name in ("return_per_100", "ci_lo", "ci_hi", "return_per_100_uncapped"):
        assert math.isnan(got[name]), name
