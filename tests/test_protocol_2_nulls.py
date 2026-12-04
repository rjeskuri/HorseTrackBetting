"""Ticket #1148 (epic #1136, #1141 part three): the protocol-2 reruns score every Win policy
uncapped and report it against both nulls of `research/nulls.py`, against cash and by the bets a
+5% edge needs; this pins the run wiring, never the real figures. The owner's binding decisions on
the ticket (issuecomment-7415608179, 2026-12-05) set the uncapped headline, the comparators and the
bets-needed figure.

Contract pinned here (the coder implements what these tests call):

The bets a +5% edge needs. `nulls.bets_for_edge(sd, *, edge, alpha, power) -> int`: the bets a
one-sided test at level alpha needs to detect a mean return per ¥100 of 100 + edge against 100 with
the given power, at a per-bet SD `sd` of the return per ¥100: n = ((z_{1-alpha} + z_{power}) * sd /
edge) ** 2 rounded up (z the standard normal quantile); 0 when sd is 0. A negative or non-finite
sd, an edge <= 0, or an alpha or power outside (0, 1) is a ValueError.

The frozen spec. Each protocol-2 spec (`watch_confirm.watch_spec(protocol=2, ...)` and
`flat_watch_spec(2)`, `board_shape.shape_spec(protocol=2, ...)`,
`move_interaction.move_spec(protocol=2, ...)`) has two fields, overridable like the others:
`null_seeds`, a tuple of at least `nulls.MIN_SEEDS` distinct ints (the default too), and
`odds_edges`, a strictly increasing tuple of Win odds (the band edges of `nulls.odds_bands`). A
protocol-2 spec with fewer or repeated seeds, or edges not strictly increasing, is a ValueError.
`family_spec(spec)` of a protocol-2 spec holds, besides any prose it adds (not pinned):
- `"nulls"`: `"seeds"` == list(null_seeds) and `"odds_edges"` == list(odds_edges), so the frozen
  hash covers them;
- `"scoring"`: `"primary": "uncapped"` (the headline return per ¥100, its CI and its p against
  cash from every bet at stake_yen), `"selection": "uncapped"` (every walk-forward k, whatever its
  objective, the mean or its lower bound, and every selector and half-life read the earlier folds'
  uncapped bets) and `"capped": "descriptive"` (the figures under day_cap_yen, descriptive only);
- `"bets_needed"`: `"edge": 5.0`, `"alpha": 0.05`, `"power": 0.8`.
A protocol-1 body has none of the three, and every spec frozen before (#1045, #1064, #1065, #1072
and move interaction v3) hashes as it was frozen, its body rebuilt as the run's freeze check
rebuilds it: a watch-confirm body (its placebo's too) with the frozen body's own cap record,
`day_cap.cap_record(frozen)`, empty for one frozen before #1162 (built with no record, a protocol-1
body is a new freeze carrying betting.yaml's research cap: another hash); `_check_frozen` accepts
each such body frozen in a registry.

The Win policies. In a protocol-2 run every scored record of a Win policy carries the figures
below: watch-confirm's real family (`P2_FAMILY` and its `-flat`), every record whose params "rule"
is not "placebo" (the shuffled-p placebo stays a descriptive row; the placebo family's own rows need
none); board shape, every record whose "rule" is not "placebo"; move interaction, every record
whose "role" is not "placebo".
- Uncapped headline: the `n_bets` and `return_per_100` metrics (and its CI) are those of every bet
  the policy made, at the spec's stake, with no day cap; the bet ledger (watch confirm, board shape)
  holds those uncapped bets. `params["return_per_100_capped"]` is the return of the same bets under
  `betting.day_cap.cap_bets` at the spec's `day_cap_yen` (descriptive; None without a bet), and
  `params["day_cap"]` that cap.
- `params["p_against_cash"]`: the one-sided p of the uncapped return per ¥100 against 100 (cash: no
  bet returns 100), in [0, 1]; below 0.5 when the CI's lower bound is above 100, above 0.5 when its
  upper bound is below 100; None without a bet.
- `params["sd_per_100"]`: the sample SD (ddof 1) of the uncapped bets' per-bet return per ¥100
  (100 x payout / stake), None with fewer than two bets; `params["bets_needed"]`:
  `bets_for_edge(sd_per_100, edge=5.0, alpha=0.05, power=0.8)` (the frozen body's), None without
  an SD.
- `params["nulls"] = {"placebo_full": entry, "odds_matched": entry}`, each entry
  `{"seeds": [int], "n_bets": [int], "return_per_100": [float | None], "mean": float | None,
  "p_value": float | None}`: the spec's null_seeds in order; per seed its bets and return per ¥100
  (None for a seed without a bet); the mean of the returns that exist; and (1 + #{seed return >= the
  policy's own uncapped return}) / (1 + #{seeds with a return}), None when the policy has no bet or
  no seed a return. A null that cannot be computed for a policy is recorded as the entry's
  `"error"` (a non-empty text) and the run goes on.
  - `placebo_full`: per seed, `watch_confirm.placebo_full` on the policy's rows at both checkpoints
    (one permutation at T-11 and T-6; watch confirm: the grid point's scored rows), then the
    policy's whole fitting and selection rerun on them (a walk-forward k, a stage fit, a selector's
    pick, a half-life recomputed from the permuted rows, never the real run's picks replayed), its
    bets settled uncapped at the spec's stake.
  - `odds_matched`: `nulls.odds_matched_null(bets, candidates, seeds=null_seeds,
    edges=odds_edges)`: the policy's uncapped bets, each with its `member_fold` and `win_odds`, the
    Win price on the board of the policy's decision checkpoint (the frame's or rows' `win_odds` on
    that checkpoint's row: T-6 for a T-6 decision, T-11 for a T-11 one; never the final odds, never
    a price derived from ln_q_proj), and as candidates the runners the policy could have bet at that
    decision on the races its record is scored on. The board price uses no information after the
    decision, so a live random bettor could play the same null.

The input. `watch_confirm.run` and `board_shape.run` read `win_odds` from the frame (one row per
race x horse x checkpoint, as `move_interaction.real_rows` already gives its rows); a protocol-2
run whose frame has no `win_odds` column raises a ValueError naming it after the freeze check and
appends the family's failed record (its notes' error naming `win_odds`), never a scored record
without the null. Protocol-1 runs are unchanged: they need no `win_odds` and carry none of these.

The board join (the command path). `horsetrack japan watch-confirm run --protocol 2` (flat or
not) and `horsetrack japan board-shape run --protocol 2` price `ensemble._real_inputs`'s frame
through `watch_confirm.with_board_odds(frame)`, reading `board_t<cp>/<year>.parquet` under
`frame_dir() / "runners"` (column `board_t<cp>_win_odds`). A decision row is a row at T-11 or T-6
with a finite ln_q_proj, the only rows a policy can bet or draw as a candidate; it gets its own
checkpoint's board price (NaN for a runner its board lacks), as before. Every other row gets NaN
`win_odds`: a row at another checkpoint or a NaN one, and a T-11 or T-6 row without ln_q_proj
(the cached frame's form history: `market_form_run.build_frame` puts every row from 1987 at both
checkpoints, long before the first board block of 2003, with no projected price). Only those
rows' years may lack a block file. A year that holds no row at T-11 or T-6 is never read, even
when its file exists. A decision row in a year without a block file is never priced NaN in
silence: the run fails. A protocol-2 run whose join fails (that, or any exception reading a
block) appends its family's failed record, with an error that names the block and its year or
`win_odds`, and the command exits non-zero. The coder chooses the seam: the join inside the run
or a guard in `run_command`. Protocol 1 and the placebo family (`--placebo`) read no board. On a
data directory whose join would fail they run and score as before.

The capped figure, descriptive (the owner's ruling: uncapped primary, capped descriptive). Under
protocol 2 the capped return never fails a variant. When `day_cap.cap_bets` cannot order a race
day the cap binds on (the bets lack a spine column, post_utc, venue, race_no or horse_no, or hold
a null there), the variant is still scored, with the figures it has when the spine is there: its
uncapped n_bets, return_per_100 and CI, p_against_cash, sd_per_100, bets_needed and both nulls;
`params["return_per_100_capped"]`, `"cap_days_bound"` and `"cap_tickets_dropped"` are None,
`"day_cap"` is still the spec's cap, and the record's notes name why (their text names the cap and
the missing column, post_utc among them). A variant whose race days stay within the cap keeps its
capped figures (nothing dropped), as before. This holds for watch confirm (its placebo family
too), board shape and move interaction; protocol 1 is not pinned here.

The spine join (the command path). The real cached frame (`market_form_run.load_frame`) holds no
spine, so `ensemble._carried` carries none. A protocol-2 `watch-confirm run` (flat or not) and
`board-shape run` give each decision row (as for the board prices) the master frame's spine,
`frame_dir() / "runners" / "spine" / <year>.parquet` (race_id, horse_id, race_date, venue, race_no,
horse_no, post_utc), reading only the decision rows' years. The cap then orders a race day by the
spine's post_utc, venue, race_no and horse_no: every variant records the capped figures the same
run records on a frame carrying that spine, and the fixed-k rule's capped return is `cap_bets` of
its bets with the spine's columns. A failed spine join (a decision row's year without a spine file,
a spine file without post_utc) follows the board join's rule: the family's failed record, its
error naming the spine block and the year or post_utc, and a non-zero exit. Protocol 1 and the
placebo family read no spine: on a data directory whose spine join would fail they run, every
record scored. `move_interaction.real_rows` already merges the spine and the boards into its rows
(#1068): pinned as it stands.

The counts. A protocol-2 board-shape or move-interaction run's `counts["holdout days dropped"]`,
and that line of its private report, is the int `watch_confirm._development` returns for its frame
or rows (the holdout days it dropped), never a null's entry, here on a world with one race day
copied onto the first holdout days of the committed definition.

The worlds: #1141's synthetic watch-confirm world (`watch_confirm_support.make_world`, its stack
folds 2020-Q1 to 2021-Q2) with a race-day spine for the day cap, every winner paying `DIVIDEND`
and a `win_odds` column built so the band settles the answer: at T-6 the winner at `ODDS_WON`
(band 0) and every loser at `ODDS_LOST` (the top band), at T-11 every runner at `ODDS_T11` (one
band). A T-6 policy's odds-matched draw then holds exactly its own winners, so every seed returns
the policy's own uncapped return; banded on any other price, or against the capped return, it
would not. The runs' day cap is `CAP_RUN` (five ¥1,000 tickets a day), so it binds and the capped
and uncapped figures differ. Move interaction gets its own rows (its frozen-member p, the boards'
`win_odds`, member_train_end). The command tests drive the null world through typer's CliRunner.
`ensemble._real_inputs` returns its frame without `win_odds` and without the spine, plus a few
races re-dated to `HISTORY_DAY` (1987) at T-11 and T-6 with no ln_q_proj. The board blocks hold
the world's `win_odds` for every year it races and none for 1987; the spine blocks hold every
world runner with each day's post order reversed from `with_spine`'s (the last race id posts
first, the runners numbered from the last horse_id), so a capped figure ordered any other way
differs, and none for 1987. The capped-figure runs drop the world's spine (or null its post_utc)
and compare each variant with the same run with the spine. The spec makers return this module's
small specs, frozen in the data directory's default registry. Every value is synthetic; the data
directories, registries and configs are temporary.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import Registry, _spec_hash, default_registry
from horsetrack.countries.japan.betting import day_cap
from horsetrack.countries.japan.frame.spec import frame_dir
from horsetrack.countries.japan.research import board_shape as bs
from horsetrack.countries.japan.research import ensemble as E
from horsetrack.countries.japan.research import move_interaction as mi
from horsetrack.countries.japan.research import nulls
from horsetrack.countries.japan.research import watch_confirm as wc

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS / "countries" / "japan" / "research"))
import ensemble_support as S  # noqa: E402
import watch_confirm_support as W  # noqa: E402

UTC = timezone.utc
STAKE = 1000  # countries/japan/config/betting.yaml's flat_stake_yen (owner, #453)
CAP_RUN = 5000  # the runs' day cap: five tickets a race day, so it binds
SEEDS = tuple(range(1148, 1168))  # 20 distinct seeds, the null_seeds of every run here
OTHER_SEEDS = tuple(range(2148, 2168))
EDGES = (3.0, 7.0, 15.0)  # band 0: odds <= 3.0, band 3: above 15.0
DIVIDEND = 600.0  # every winner's Win dividend per 100 yen
ODDS_WON, ODDS_LOST, ODDS_T11 = 2.0, 30.0, 5.0  # bands 0, 3 and 1 under EDGES
RUN_KS = (1.0, 1.1, 1.25, 1.5)
LABEL = "r1q0"  # the one grid point, ridge 1, no quadratic
POWER = {"edge": 5.0, "alpha": 0.05, "power": 0.8}  # the owner's +5% target (2026-12-05)

# the specs as frozen before this ticket: their records stay on the record, unchanged
V1_HASHES = {
    "watch_confirm": "9c63938def5efee299755cb78c54820b3a514e060acc748e0c916c11cdad42eb",
    "watch_confirm_flat": "7f3ef1c22153cac47cd193edec3c4e21a02540c944490e6c10b9536e932248bb",
    "placebo": "0a5332887e1e4f4ae9e3052d123676f224dc163bdc1f9266dbd587b7ac250294",
    "placebo_flat": "2a625fca7bc19601fc9374ae6c7017110566cd14d8f5c69a0e762549c75da67b",
    "board_shape": "c0118cdad1107a212deb04f78232056ab812597ef2c6be5b6ce8155a428e51d6",
    "move_interaction": "7a0f781595795ab5d0caa75a83d35a50d322ff0e5b5370a6c2f95b7a1e984024",
}


# the watch-confirm families frozen before #1148, as (V1_HASHES key, spec maker, placebo family)
V1_WATCH = (
    ("watch_confirm", wc.watch_spec, False),
    ("watch_confirm_flat", wc.flat_watch_spec, False),
    ("placebo", wc.watch_spec, True),
    ("placebo_flat", wc.flat_watch_spec, True),
)


def legacy_watch_body(make, placebo: bool) -> dict:
    """A watch-confirm body frozen before #1162, rebuilt as `_check_frozen` rebuilds a frozen
    body: with that body's own cap record, `day_cap.cap_record(frozen)`, empty for a body without
    research_day_cap_yen. (Built with no record, a protocol-1 body is a new freeze carrying
    betting.yaml's research cap since #1162: another hash.)"""
    record = day_cap.cap_record({})  # a body frozen before #1162 holds no cap key
    spec = make()
    return wc.placebo_family_spec(spec, record) if placebo else wc.family_spec(spec, record)


def v1_hashes() -> dict[str, str]:
    """The hashes of the families frozen before #1148, each body rebuilt as its run's freeze
    check rebuilds it (board shape and move interaction record no cap in their bodies)."""
    held = {name: _spec_hash(legacy_watch_body(make, p)) for name, make, p in V1_WATCH}
    return held | {
        "board_shape": _spec_hash(bs.family_spec(bs.shape_spec())),
        "move_interaction": _spec_hash(mi.family_spec(mi.move_spec())),
    }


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


# =========================================================================== 2. the frozen spec

P2_MAKERS = {
    "watch_confirm": wc.watch_spec,
    "board_shape": bs.shape_spec,
    "move_interaction": mi.move_spec,
}
BODY = {
    "watch_confirm": wc.family_spec,
    "board_shape": bs.family_spec,
    "move_interaction": mi.family_spec,
}


@pytest.fixture
def config_cache():
    from horsetrack.core import config as core_config

    core_config.load_country_yaml.cache_clear()
    yield
    core_config.load_country_yaml.cache_clear()


def _check_p2_body(body: dict, seeds, edges, what: str) -> None:
    assert "nulls" in body, f"{what}: the protocol-2 spec freezes no null parameters"
    held = body["nulls"]
    assert [int(s) for s in held["seeds"]] == [int(s) for s in seeds], what
    assert [float(e) for e in held["odds_edges"]] == [float(e) for e in edges], what
    scoring = body.get("scoring")
    assert isinstance(scoring, dict), f"{what}: the body does not say how it scores"
    assert scoring.get("primary") == "uncapped", (what, scoring)
    assert scoring.get("selection") == "uncapped", (what, scoring)
    assert scoring.get("capped") == "descriptive", (what, scoring)
    needed = body.get("bets_needed")
    assert isinstance(needed, dict), f"{what}: no bets-needed parameters"
    for key, value in POWER.items():
        assert needed.get(key) == pytest.approx(value), (what, key, needed.get(key))


def test_each_protocol_2_spec_freezes_its_nulls_scoring_and_power(
    tmp_path, monkeypatch, config_cache
):
    """Every protocol-2 spec (the flat watch-confirm one too) freezes at least 20 distinct null
    seeds and its increasing Win odds band edges (overridable; another seed set or other edges is
    another hash), says it scores and selects uncapped with the cap descriptive, and freezes the
    +5% edge's alpha and power. The protocol-1 bodies hold none of it and hash as frozen."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
    defaults = {name: make(protocol=2) for name, make in P2_MAKERS.items()}
    defaults["watch_confirm_flat"] = wc.flat_watch_spec(2)
    for name, spec in defaults.items():
        body = BODY.get(name, wc.family_spec)(spec)
        assert "nulls" in body, f"{name}: the protocol-2 spec freezes no null parameters"
        seeds, edges = tuple(spec.null_seeds), tuple(spec.odds_edges)
        assert len(seeds) >= nulls.MIN_SEEDS == 20 and len(set(seeds)) == len(seeds), (name, seeds)
        assert all(isinstance(s, int) for s in seeds), (name, seeds)
        assert len(edges) >= 1 and list(edges) == sorted(set(edges)), (name, edges)
        _check_p2_body(body, seeds, edges, name)

    for name, make in P2_MAKERS.items():
        body = BODY[name]
        chosen = make(protocol=2, null_seeds=SEEDS, odds_edges=EDGES)
        _check_p2_body(body(chosen), SEEDS, EDGES, name)
        base = _spec_hash(body(chosen))
        reseeded = make(protocol=2, null_seeds=OTHER_SEEDS, odds_edges=EDGES)
        rebanded = make(protocol=2, null_seeds=SEEDS, odds_edges=(2.0, 5.0, 10.0, 30.0))
        assert _spec_hash(body(reseeded)) != base, f"{name}: the seeds are not in the hash"
        assert _spec_hash(body(rebanded)) != base, f"{name}: the edges are not in the hash"

    for name, body in (
        ("watch_confirm", wc.family_spec(wc.watch_spec())),
        ("watch_confirm_flat", wc.family_spec(wc.flat_watch_spec())),
        ("placebo", wc.placebo_family_spec(wc.watch_spec())),
        ("board_shape", bs.family_spec(bs.shape_spec())),
        ("move_interaction", mi.family_spec(mi.move_spec())),
    ):
        for key in ("nulls", "scoring", "bets_needed"):
            assert key not in body, f"{name}: a protocol-1 body changed ({key})"
    assert v1_hashes() == V1_HASHES, "a spec frozen before #1148 changed: its records would orphan"
    # the round trip: each watch-confirm body frozen as it was, the run's freeze check accepts it
    for name, make, placebo in V1_WATCH:
        registry = new_registry(tmp_path / "legacy" / name)
        spec = make()
        family = wc.placebo_family_id(spec) if placebo else spec.family_id
        registry.freeze_family(family, legacy_watch_body(make, placebo))
        assert wc._check_frozen(registry, spec, placebo=placebo) == V1_HASHES[name], name


@pytest.mark.parametrize("name", sorted(P2_MAKERS))
def test_a_protocol_2_spec_refuses_too_few_seeds_repeats_or_unsorted_edges(
    tmp_path, monkeypatch, config_cache, name
):
    """Fewer than 20 seeds, a repeated seed, and edges that do not strictly increase are each a
    ValueError when the spec is made; 20 distinct seeds and increasing edges are taken."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
    make = P2_MAKERS[name]
    ok = make(protocol=2, null_seeds=SEEDS, odds_edges=EDGES)
    assert tuple(ok.null_seeds) == SEEDS and tuple(ok.odds_edges) == EDGES
    for bad in (
        {"null_seeds": SEEDS[:19]},
        {"null_seeds": (*SEEDS[:19], SEEDS[0])},
        {"odds_edges": (7.0, 3.0, 15.0)},
        {"odds_edges": (3.0, 3.0, 15.0)},
    ):
        kw = {"null_seeds": SEEDS, "odds_edges": EDGES} | bad
        with pytest.raises(ValueError):
            make(protocol=2, **kw)


# =========================================================================== the worlds


def with_spine(frame: pd.DataFrame) -> pd.DataFrame:
    """venue, race_no, horse_no and post_utc (every 30 minutes from 00:50 UTC), so the day cap can
    order a race day's tickets."""
    race_no = frame["race_id"].astype(str).str.rsplit("-R", n=1).str[1].astype(int) + 1
    horse_no = frame["horse_id"].astype(str).str.rsplit("-H", n=1).str[1].astype(int) + 1
    start = pd.to_datetime(
        [datetime(d.year, d.month, d.day, 0, 50, tzinfo=UTC) for d in frame["race_date"]],
        utc=True,
    )
    post = start + pd.to_timedelta((race_no.to_numpy() - 1) * 30, unit="min")
    return frame.assign(
        venue="05",
        race_no=race_no.to_numpy(dtype=np.int64),
        horse_no=horse_no.to_numpy(dtype=np.int64),
        post_utc=post,
    )


def null_world(seed: int = 1148) -> S.World:
    """The watch-confirm world with the spine, a constant winner's dividend, a flat surface and the
    banded `win_odds` (module docstring)."""
    base = W.make_world(seed=seed, late=False)
    frame = with_spine(base.frame)
    won = frame["won"].astype(bool).to_numpy()
    cp = frame["checkpoint"].to_numpy()
    frame["win_dividend"] = np.where(won, DIVIDEND, np.nan)
    frame["win_odds"] = np.where(cp == 6, np.where(won, ODDS_WON, ODDS_LOST), ODDS_T11)
    frame["surface"] = "turf"
    return S.World(frame=frame, members=base.members)


def null_fields(cls) -> dict:
    """SEEDS and EDGES as `cls`'s null fields; none while the spec has no such fields, so before
    the implementation the run still runs and the assertions on its records name what is missing
    (the spec tests above require the fields)."""
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in (("null_seeds", SEEDS), ("odds_edges", EDGES)) if k in names}


def stack_spec(flat: bool = False) -> E.EnsembleSpec:
    stack = E.ensemble_spec(**{**E.V2, "members": (S.BOARD, S.FORM)})
    return E.flat_family(stack) if flat else stack


def watch_spec(protocol: int = 2, flat: bool = False):
    extra = null_fields(wc.WatchConfirmSpec) | {"day_cap_yen": CAP_RUN} if protocol == 2 else {}
    if flat:
        extra |= {"family_id": f"{wc.P2_FAMILY}{E.FLAT}", "flat_only": True}
    else:
        extra |= {"flat_only": False}
    return wc.watch_spec(
        protocol=protocol,
        stack=stack_spec(flat),
        points=((1.0, False),),
        k_grid=RUN_KS,
        n_min=10,
        watch_k=(1.05,),
        move_c=(0.0,),
        n_boot=30,
        seed=1141,
        **extra,
    )


def shape_spec(protocol: int = 2):
    extra = null_fields(bs.BoardShapeSpec) | {"day_cap_yen": CAP_RUN} if protocol == 2 else {}
    return bs.shape_spec(
        protocol=protocol,
        stack=stack_spec(),
        variables=("fav_share",),
        k_grid=RUN_KS,
        n_min=10,
        move_c=0.0,
        n_boot=30,
        seed=1141,
        flat_only=False,
        **extra,
    )


# the move-interaction rows: quarterly stack folds, each fold's member_train_end eight days before
# it starts (the incumbent member's provenance), three race days a fold, eight races a day
MOVE_FOLDS = tuple(f"{y}-{m:02d}-01" for y in (2019, 2020) for m in (1, 4, 7, 10))
TAKE = 0.8
FEATURES = ("f1", "f2")


def log_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    top = x.max()
    return x - top - math.log(float(np.exp(x - top).sum()))


def move_rows(seed: int = 1148, races_per_day: int = 8) -> pd.DataFrame:
    """One row per race x runner x checkpoint (T-11, T-6): a planted signal s the incumbent's p
    leans on and the winner follows, a board move partly driven by s, the boards' win_odds, the
    stack fold and its member_train_end, the spine and the forecast's features."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for fold in MOVE_FOLDS:
        start = date.fromisoformat(fold)
        train_end = pd.Timestamp(start - timedelta(days=8))
        for offset in (5, 33, 61):
            day = start + timedelta(days=offset)
            for r in range(races_per_day):
                n = int(rng.integers(7, 11))
                a, s, f2 = rng.normal(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n)
                lnq11 = log_norm(a)
                board11 = log_norm(a + rng.normal(0, 0.1, n))
                delta = 0.1 * f2 + 0.15 * s + rng.normal(0, 0.1, n)
                board6 = log_norm(board11 + delta)
                lnq6 = log_norm(lnq11 + delta + rng.normal(0, 0.05, n))
                winner = int(np.argmax(lnq6 + 0.5 * s + rng.gumbel(size=n)))
                dividend = round(max(110.0, 100 * TAKE / math.exp(lnq6[winner])), -1)
                race = f"R{day:%Y%m%d}-R{r:02d}"
                post = datetime(day.year, day.month, day.day, 0, 50, tzinfo=UTC)
                for cp, board, lnq in ((11, board11, lnq11), (6, board6, lnq6)):
                    p = np.exp(log_norm(lnq + 0.6 * s))
                    for i in range(n):
                        rows.append(
                            {
                                "race_id": race,
                                "horse_id": f"{race}-H{i:02d}",
                                "meeting_id": f"M{day:%Y%m%d}",
                                "race_date": day,
                                "checkpoint": cp,
                                "p": float(p[i]),
                                "ln_q_proj": float(lnq[i]),
                                "win_odds": float(TAKE / math.exp(board[i])),
                                "member_fold": fold,
                                "member_train_end": train_end,
                                "won": int(i == winner),
                                "win_dividend": float(dividend) if i == winner else math.nan,
                                "starter": True,
                                "f1": float(lnq11[i]),
                                "f2": float(f2[i]),
                                "venue": "05",
                                "race_no": r + 1,
                                "horse_no": i + 1,
                                "post_utc": pd.Timestamp(post + timedelta(minutes=30 * r)),
                            }
                        )
    out = pd.DataFrame(rows)
    out["checkpoint"] = out["checkpoint"].astype(np.int64)
    out["member_train_end"] = pd.to_datetime(out["member_train_end"]).astype("datetime64[ns]")
    return out


def move_spec():
    return mi.move_spec(
        protocol=2,
        features=FEATURES,
        designs=("fixed_gate",),
        k_grid=(1.0, 1.05, 1.1, 1.2, 1.5),
        n_min=5,
        n_boot=50,
        seed=1068,
        day_cap_yen=CAP_RUN,
        **null_fields(mi.MoveSpec),
    )


# =========================================================================== the runs


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


@dataclass
class Ran:
    spec: object
    records: list
    data_dir: Path
    frame: pd.DataFrame
    ledger: pd.DataFrame | None  # the run's bet ledger (watch confirm and board shape)


def run_study(study: str, root: Path, world, mp: pytest.MonkeyPatch, *, protocol: int = 2):
    """Freeze and run one study under `root` (its own data directory and registry): (spec,
    registry, result). `world` is an S.World for watch confirm and board shape, the rows for move
    interaction."""
    data_dir = root / "data"
    mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(mp)
    registry = new_registry(root)
    out_dir = data_dir / "reports"
    if study.startswith("watch_confirm"):
        spec = watch_spec(protocol, flat=study.endswith("flat"))
        files = S.write_members(world.members, root / "inputs")
        wc.freeze(registry, spec)
        result = wc.run(files, frame=world.frame, spec=spec, registry=registry, out_dir=out_dir)
    elif study == "board_shape":
        spec = shape_spec()
        files = S.write_members(world.members, root / "inputs")
        bs.freeze(registry, spec)
        result = bs.run(files, frame=world.frame, spec=spec, registry=registry, out_dir=out_dir)
    else:
        spec = move_spec()
        mi.freeze(registry, spec)
        result = mi.run(world, spec=spec, registry=registry, out_dir=out_dir)
    return spec, registry, result


STUDIES = ("watch_confirm", "watch_confirm_flat", "board_shape", "move_interaction")


@pytest.fixture(scope="module")
def world() -> S.World:
    return null_world()


@pytest.fixture(scope="module")
def null_runs(tmp_path_factory, world) -> dict[str, Ran]:
    """Each study's protocol-2 run: watch confirm and its flat variant and board shape on the null
    world, move interaction on its rows."""
    rows = move_rows()
    days = set(rows["race_date"]) | set(world.frame["race_date"])
    assert not any(is_holdout_day("japan", d) for d in days), "premise: development days only"
    out = {}
    for study in STUDIES:
        root = tmp_path_factory.mktemp(study)
        data = rows if study == "move_interaction" else world
        with pytest.MonkeyPatch.context() as mp:
            spec, registry, result = run_study(study, root, data, mp)
        frame = rows if study == "move_interaction" else world.frame
        ledger = pd.read_parquet(result.ledger) if hasattr(result, "ledger") else None
        out[study] = Ran(spec, registry.records(spec.family_id), root / "data", frame, ledger)
    return out


def is_win_policy(study: str, record) -> bool:
    """Module docstring: a scored record of a Win policy, the placebo rows aside."""
    if record.status != "scored":
        return False
    if study == "move_interaction":
        return record.params.get("role") != "placebo"
    return record.params.get("rule") not in wc.PLACEBO_RULES


def own(record) -> tuple[int, float]:
    """The record's headline n_bets and return per 100 yen (NaN without a bet)."""
    metrics = {m.metric: m for m in record.metrics}
    n = int(metrics["n_bets"].value)
    ret = float(metrics["return_per_100"].value) if n and "return_per_100" in metrics else math.nan
    return n, ret


def entry(record, name: str) -> dict:
    held = record.params.get("nulls")
    assert isinstance(held, dict), f"{record.variant}: no nulls on the record"
    assert name in held, f"{record.variant}: no {name} null on the record"
    return held[name]


def check_entry(e: dict, *, n_policy: int, r_policy: float, what) -> None:
    """The entry's shape (module docstring) and its mean and p_value from its own seeds."""
    assert not e.get("error"), (what, e.get("error"))
    assert [int(s) for s in e["seeds"]] == list(SEEDS), (what, e["seeds"])
    n, r = list(e["n_bets"]), list(e["return_per_100"])
    assert len(n) == len(r) == len(SEEDS), (what, len(n), len(r))
    finite = []
    for i, (ni, ri) in enumerate(zip(n, r, strict=True)):
        assert int(ni) == ni and ni >= 0, (what, i, ni)
        if ni == 0:
            assert ri is None, (what, i, "a seed without a bet has no return", ri)
        else:
            assert ri is not None and math.isfinite(float(ri)), (what, i, ri)
            finite.append(float(ri))
    if finite:
        assert e["mean"] == pytest.approx(float(np.mean(finite))), (what, e["mean"])
    else:
        assert e["mean"] is None, (what, e["mean"])
    if n_policy == 0 or not finite:
        assert e["p_value"] is None, (what, e["p_value"])
        return
    eps = 1e-9 * max(1.0, abs(r_policy))
    above = sum(x > r_policy + eps for x in finite)  # strictly above, whatever the tie rule
    at_least = sum(x >= r_policy - eps for x in finite)
    lo, hi = (1 + above) / (1 + len(finite)), (1 + at_least) / (1 + len(finite))
    p = e["p_value"]
    assert p is not None and lo - 1e-12 <= float(p) <= hi + 1e-12, (what, p, lo, hi)


def check_cash_and_power(record) -> None:
    """p_against_cash agrees with the headline CI; bets_needed is bets_for_edge of the SD."""
    n, ret = own(record)
    what = record.variant
    p = record.params.get("p_against_cash", "absent")
    sd = record.params.get("sd_per_100", "absent")
    needed = record.params.get("bets_needed", "absent")
    assert "absent" not in (p, sd, needed), (what, p, sd, needed)
    if n == 0:
        assert p is None, (what, p)
    else:
        assert p is not None and 0.0 <= float(p) <= 1.0, (what, p)
        ret_metric = next(m for m in record.metrics if m.metric == "return_per_100")
        if ret_metric.lo is not None and ret_metric.lo > 100.0:
            assert float(p) < 0.5, (what, "lower bound above cash", p)
        if ret_metric.hi is not None and ret_metric.hi < 100.0:
            assert float(p) > 0.5, (what, "upper bound below cash", p)
    if n < 2:
        assert sd is None and needed is None, (what, sd, needed)
        return
    assert sd is not None and math.isfinite(float(sd)) and float(sd) >= 0.0, (what, sd)
    assert isinstance(needed, int) and needed in ceilings(own_bets_needed(float(sd), **POWER)), (
        what,
        sd,
        needed,
    )


# the Win policies each run must hold (a premise: the worlds bet them all)
WIN_KINDS = {
    "watch_confirm": (
        "rule",
        {
            "fixed_k",
            "walk_forward_mean",
            "walk_forward_lower",
            "rank",
            "watch_confirm",
            "t6_flags",
            "crowd_move",
        },
    ),  # fmt: skip
    "board_shape": ("rule", {"incumbent", "candidate", "c4", "selector"}),
    "move_interaction": ("role", {"incumbent", "design", "selector", "c4"}),
}
WIN_KINDS["watch_confirm_flat"] = WIN_KINDS["watch_confirm"]


# =========================================================================== 3. on every record


@pytest.mark.parametrize("study", STUDIES)
def test_every_protocol_2_win_policy_records_both_nulls_cash_and_power(null_runs, study):
    """Every scored Win-policy record of a protocol-2 run (watch confirm and its flat family,
    board shape, move interaction) carries the placebo_full and the odds-matched null over the
    spec's 20 seeds (per-seed bets and returns, their mean and the p of the policy's uncapped
    return), its p against cash and the bets a +5% edge needs at its SD. Every bet of these worlds
    has a Win price, so every odds-matched seed draws as many runners as the policy bet."""
    ran = null_runs[study]
    assert ran.records, f"{study}: no record"
    key, kinds = WIN_KINDS[study]
    policies = [r for r in ran.records if is_win_policy(study, r)]
    assert kinds <= {r.params.get(key) for r in policies}, (study, sorted(kinds))
    assert any(own(r)[0] > 0 for r in policies), f"premise: {study} has a policy with bets"
    placebos = [r for r in ran.records if r.status == "scored" and not is_win_policy(study, r)]
    assert placebos, f"premise: {study} records its placebo rows (they need no null)"
    if hasattr(ran.spec, "null_seeds"):
        assert tuple(ran.spec.null_seeds) == SEEDS
    for record in policies:
        n, ret = own(record)
        for name in ("placebo_full", "odds_matched"):
            check_entry(entry(record, name), n_policy=n, r_policy=ret, what=(record.variant, name))
        assert list(entry(record, "odds_matched")["n_bets"]) == [n] * len(SEEDS), record.variant
        check_cash_and_power(record)


def test_protocol_1_records_carry_none_of_it(null_runs, world, tmp_path):
    """The protocol-2 watch-confirm records carry the nulls; a protocol-1 run on the same world
    records none of the new figures, its records as before."""
    p2 = [r for r in null_runs["watch_confirm"].records if is_win_policy("watch_confirm", r)]
    assert p2 and all("nulls" in r.params for r in p2), "the protocol-2 records carry no nulls"
    with pytest.MonkeyPatch.context() as mp:
        spec, registry, _ = run_study("watch_confirm", tmp_path, world, mp, protocol=1)
    records = registry.records(spec.family_id)
    assert records and all(r.status == "scored" for r in records), [r.status for r in records]
    for key in ("nulls", "p_against_cash", "bets_needed", "return_per_100_capped"):
        assert not any(key in r.params for r in records), key


def first_holdout_days(n: int) -> list[date]:
    """The first n holdout race days of the committed definition, from its start (2026-11-28)."""
    day, out = date(2026, 11, 28), []
    while len(out) < n:
        if is_holdout_day("japan", day):
            out.append(day)
        day += timedelta(days=1)
    return out


def with_holdout_days(frame: pd.DataFrame, n: int) -> pd.DataFrame:
    """`frame` plus its first race day's rows copied onto each of the first n holdout days (ids
    tagged, post times moved with the day): rows a run drops before it reads anything else."""
    first = min(frame["race_date"])
    src = frame.loc[(frame["race_date"] == first).to_numpy()]
    copies = []
    for i, day in enumerate(first_holdout_days(n)):
        tag = f"H{i}-"
        copies.append(
            src.assign(
                race_id=tag + src["race_id"].astype(str),
                horse_id=tag + src["horse_id"].astype(str),
                meeting_id=tag + src["meeting_id"].astype(str),
                race_date=day,
                post_utc=src["post_utc"] + pd.Timedelta(days=(day - first).days),
            )
        )
    return pd.concat([frame, *copies], ignore_index=True)


@pytest.mark.parametrize(("study", "n_held"), [("board_shape", 2), ("move_interaction", 3)])
def test_a_protocol_2_run_counts_the_holdout_days_it_dropped(world, tmp_path, study, n_held):
    """A protocol-2 board-shape or move-interaction run on a frame (rows) holding n_held holdout
    days reports, in its counts and in its private report, the days the development split dropped:
    an int, never the last policy's placebo_full entry its null loop builds."""
    if study == "board_shape":
        frame = with_holdout_days(world.frame, n_held)
        data = S.World(frame=frame, members=world.members)
    else:
        frame = data = with_holdout_days(move_rows(), n_held)
    assert wc._development(frame)[1] == n_held, "premise: the copies sit on holdout days"
    with pytest.MonkeyPatch.context() as mp:
        spec, registry, result = run_study(study, tmp_path, data, mp)
    records = registry.records(spec.family_id)
    assert any(is_win_policy(study, r) and "nulls" in r.params for r in records), (
        f"premise: {study} scored a Win policy and built its nulls"
    )
    dropped = result.counts["holdout days dropped"]
    assert not isinstance(dropped, dict), (study, "a null's entry, not a count", dropped)
    assert isinstance(dropped, int) and not isinstance(dropped, bool), (study, dropped)
    assert dropped == n_held, (study, dropped)
    lines = Path(result.report).read_text(encoding="utf-8").splitlines()
    said = [line for line in lines if line.startswith("- holdout days dropped:")]
    assert said == [f"- holdout days dropped: {n_held}"], (study, said)


# =========================================================================== 4. uncapped headline


def ledger_bets(ran: Ran, record) -> pd.DataFrame:
    option = f"{ran.spec.family_id}/{record.variant}"
    return ran.ledger.loc[ran.ledger["option_id"] == option]


@pytest.mark.parametrize("study", ["watch_confirm", "board_shape"])
def test_the_headline_and_the_ledger_are_uncapped_and_the_cap_descriptive(null_runs, study):
    """With a cap of five tickets a day binding, each Win policy's headline (n_bets, return per
    ¥100) is that of every bet in its ledger rows, which keep more than five tickets on some race
    day; its per-bet SD is that of those bets, and its capped return a descriptive param beside
    the cap."""
    ran = null_runs[study]
    assert ran.ledger is not None and len(ran.ledger), "premise: a ledger"
    over = 0
    for record in ran.records:
        if not is_win_policy(study, record):
            continue
        n, ret = own(record)
        bets = ledger_bets(ran, record)
        assert len(bets) == n, (record.variant, len(bets), n)
        cap = record.params.get("day_cap")
        assert cap == CAP_RUN, (record.variant, cap)
        assert "return_per_100_capped" in record.params, record.variant
        if n == 0:
            continue
        per_bet = 100.0 * bets["paid"].to_numpy(dtype=float) / bets["stake"].to_numpy(dtype=float)
        assert set(bets["stake"].astype(float)) == {float(STAKE)}, record.variant
        assert ret == pytest.approx(float(per_bet.mean())), (record.variant, ret)
        if n >= 2:
            sd = float(np.std(per_bet, ddof=1))
            assert record.params["sd_per_100"] == pytest.approx(sd), (record.variant, sd)
        if bets.groupby(bets["race_date"].astype(str)).size().max() > CAP_RUN // STAKE:
            over += 1
            capped = record.params["return_per_100_capped"]
            assert capped is not None and math.isfinite(float(capped)), (record.variant, capped)
    assert over, "the ledgers keep no race day past the cap: the bets are capped"


def point_rows(ran: Ran, member11: str, member6: str) -> tuple[pd.DataFrame, dict[str, date]]:
    """The grid point's scored rows at T-11 and T-6 (the frame's rows, spine included, with the
    exported p and member_fold) and its stack folds' train_ends, from the run's member exports."""
    folder = ran.data_dir / "features" / "japan" / "members"
    exports, parts = [], []
    for cp, name in ((11, member11), (6, member6)):
        export = S.read_export(folder, name)
        assert len(export), f"premise: the run exported {name}"
        exports.append(export)
        keyed = export[["race_id", "horse_id", "member_fold"]].astype(
            {"race_id": str, "horse_id": str, "member_fold": str}
        )
        rows = S.at_checkpoint(ran.frame, cp, export).merge(
            keyed, on=["race_id", "horse_id"], validate="one_to_one"
        )
        parts.append(rows.loc[np.isfinite(rows["p"].to_numpy(dtype=float))])
    return pd.concat(parts, ignore_index=True), wc.fold_train_ends(*exports)


def settled(bets: pd.DataFrame) -> tuple[int, float | None]:
    """(bets, return per 100 yen or None), uncapped: every winner pays its win_dividend, every
    runner here started."""
    if not len(bets):
        return 0, None
    paid = np.where(bets["won"].astype(bool), bets["win_dividend"].astype(float), 0.0)
    return len(bets), float(paid.mean())


def at_k(rows: pd.DataFrame, k: dict | float) -> pd.DataFrame:
    if isinstance(k, dict):
        ks = np.array([k.get(f, math.nan) for f in rows["member_fold"].astype(str)], dtype=float)
    else:
        ks = np.full(len(rows), float(k))
    ks = np.where(np.isfinite(ks), ks, np.inf)  # a fold without a k bets nothing
    return rows.loc[W.ratio(rows) >= ks]


def test_a_fixed_k_rule_scores_every_bet_and_keeps_the_capped_return_beside(null_runs):
    """The T-6 fixed-k rule at 1.25 on the run's own exported p: its headline is every runner at
    ratio >= 1.25 settled at ¥1,000 (no cap); its capped return is those bets through
    betting.day_cap.cap_bets at the run's five-ticket cap (decided at T-6, a race's tickets by the
    ratio); the two differ."""
    ran = null_runs["watch_confirm"]
    by = {r.variant: r for r in ran.records}
    fixed, wf = by[f"fixed_k@T-6|{LABEL}|k1.25"], by[f"walk_forward_mean@T-11|{LABEL}"]
    rows, _ = point_rows(ran, str(wf.params["member"]), str(fixed.params["member"]))
    t6 = rows.loc[rows["checkpoint"].to_numpy() == 6].reset_index(drop=True)
    bets = at_k(t6, 1.25).reset_index(drop=True)
    n, want = settled(bets)
    capped = day_cap.cap_bets(
        bets.assign(stake=float(STAKE)), checkpoint=6, ratio=W.ratio(bets), cap_yen=CAP_RUN
    )
    _, want_capped = settled(capped.bets)
    assert capped.tickets_dropped > 0 and want_capped != pytest.approx(want), "premise: it binds"
    got_n, got = own(fixed)
    assert (got_n, got) == (n, pytest.approx(want)), (got_n, got, n, want)
    assert fixed.params.get("return_per_100_capped") == pytest.approx(want_capped)


# =========================================================================== 5. odds matched


@pytest.mark.parametrize("study", ["watch_confirm", "board_shape"])
def test_the_odds_matched_null_bands_the_win_price_of_the_decision_board(null_runs, study):
    """Banded on the decision board's Win price, a T-6 policy's draw from its uncapped bets holds
    exactly its own winners (at T-6 the winners alone are priced in band 0), so every seed returns
    the policy's own uncapped return; a T-11 policy's draw is uniform over its fold's runners
    (every T-11 price in one band), so its seeds do not all return the policy's own. Banding on
    the final odds, on ln_q_proj or on the other checkpoint's board fails one or the other."""
    ran = null_runs[study]
    checked = {6: 0, 11: 0}
    for record in ran.records:
        if not is_win_policy(study, record):
            continue
        n, ret = own(record)
        if n == 0:
            continue
        om = entry(record, "odds_matched")
        returns = [float(x) for x in om["return_per_100"]]
        cp = int(record.params["checkpoint"])
        if cp == 6:
            assert returns == pytest.approx([ret] * len(SEEDS)), (record.variant, ret, returns)
            checked[6] += 1
        elif n >= 10:
            assert any(abs(x - ret) > 1e-6 for x in returns), (record.variant, ret, returns)
            checked[11] += 1
    assert checked[6], f"premise: {study} has a T-6 policy with bets"
    if study == "watch_confirm":
        assert checked[11], "premise: a T-11 policy with at least 10 bets"


# =========================================================================== 6. placebo_full


def test_the_placebo_full_null_reruns_the_walk_forward_k_on_each_seeds_rows(null_runs):
    """The placebo_full null of the T-11 walk-forward rule picks each fold's k anew on each
    seed's permuted rows (one permutation of the point's T-11 and T-6 rows, the embargo's
    train_ends), never the real run's picks replayed (which give other bets on some seed), and
    settles them uncapped; the fixed-k rule at T-6 is its threshold on the permuted T-6 rows."""
    ran = null_runs["watch_confirm"]
    spec = ran.spec
    by = {r.variant: r for r in ran.records}
    wf, fixed = by[f"walk_forward_mean@T-11|{LABEL}"], by[f"fixed_k@T-6|{LABEL}|k1.25"]
    rows, ends = point_rows(ran, str(wf.params["member"]), str(fixed.params["member"]))
    real_picks = {str(f): (math.nan if k is None else float(k))
                  for f, k in wf.params["picks"].items()}  # fmt: skip
    assert any(math.isfinite(k) for k in real_picks.values()), "premise: the real run picked a k"

    want_wf, replayed, want_fixed = [], [], []
    for seed in SEEDS:
        fake = wc.placebo_full(rows, seed=seed)
        t11 = fake.loc[fake["checkpoint"].to_numpy() == 11].reset_index(drop=True)
        t6 = fake.loc[fake["checkpoint"].to_numpy() == 6].reset_index(drop=True)
        picks = wc.walk_forward_k(
            t11,
            ks=spec.k_grid,
            n_min=spec.n_min,
            objective="mean",
            n_boot=spec.n_boot,
            seed=spec.seed,
            train_ends=ends,
        )
        anew = dict(zip(picks["member_fold"].astype(str), picks["k"].astype(float), strict=True))
        want_wf.append(settled(at_k(t11, anew)))
        replayed.append(settled(at_k(t11, real_picks)))
        want_fixed.append(settled(at_k(t6, 1.25)))
    assert replayed != want_wf, "premise: replaying the real picks would give the same null"

    for record, want in ((wf, want_wf), (fixed, want_fixed)):
        e = entry(record, "placebo_full")
        assert [int(s) for s in e["seeds"]] == list(SEEDS), record.variant
        got = list(zip(e["n_bets"], e["return_per_100"], strict=True))
        assert [int(n) for n, _ in got] == [n for n, _ in want], (record.variant, got, want)
        for (_, r), (_, w) in zip(got, want, strict=True):
            assert (r is None and w is None) or r == pytest.approx(w), (record.variant, got, want)


# (study, model policies whose bets move with p, a no-model rule whose bets never do)
MOVING = {
    "watch_confirm": (
        [f"walk_forward_mean@T-11|{LABEL}", f"watch_confirm@T-6|{LABEL}|kwwf|m>0"],
        ["crowd_move@T-6|m>0"],
    ),
    "board_shape": (["incumbent@T-6", "c4@T-6", "selector@T-6"], []),
    "move_interaction": (["incumbent|watch_confirm", "fixed_gate|observed"], []),
}


@pytest.mark.parametrize("study", sorted(MOVING))
def test_the_placebo_full_null_moves_a_model_policy_and_leaves_a_crowd_rule(null_runs, study):
    """placebo_full permutes the stack's residual only: a policy that reads p bets otherwise on
    some seed, while the crowd-move rule (no model) returns its own uncapped figures on every
    seed."""
    ran = null_runs[study]
    by = {r.variant: r for r in ran.records}
    model, crowd = MOVING[study]
    for variant in model:
        assert variant in by, (study, variant, sorted(by))
        n, ret = own(by[variant])
        assert n > 0, f"premise: {variant} bets"
        e = entry(by[variant], "placebo_full")
        pairs = list(zip(e["n_bets"], e["return_per_100"], strict=True))
        assert any(int(k) != n or r is None or abs(float(r) - ret) > 1e-9 for k, r in pairs), (
            study,
            variant,
            "every seed returned the policy's own figures",
        )
    for variant in crowd:
        n, ret = own(by[variant])
        assert n > 0, f"premise: {variant} bets"
        e = entry(by[variant], "placebo_full")
        assert [int(k) for k in e["n_bets"]] == [n] * len(SEEDS), variant
        assert [float(r) for r in e["return_per_100"]] == pytest.approx([ret] * len(SEEDS))


# =========================================================================== 7. a failed null


@pytest.mark.parametrize("study", ["watch_confirm", "board_shape"])
def test_a_protocol_2_run_without_the_win_price_is_a_failed_record(world, tmp_path, study):
    """Without the frame's win_odds no odds-matched null can be drawn: the protocol-2 run raises a
    ValueError naming it and appends the family's failed record, never a scored record without
    the null. Protocol 1 needs no win_odds and records no null (watch confirm, the same frame)."""
    bare = S.World(frame=world.frame.drop(columns=["win_odds"]), members=world.members)
    root = tmp_path / "p2"
    with pytest.MonkeyPatch.context() as mp:
        spec = watch_spec() if study == "watch_confirm" else shape_spec()
        with pytest.raises(ValueError, match="win_odds"):
            run_study(study, root, bare, mp)
    records = new_registry(root).records(spec.family_id)
    assert records, "the failed run left no record"
    assert all(r.status == "failed" for r in records), [(r.variant, r.status) for r in records]
    assert any("win_odds" in str((r.notes or {}).get("error", "")) for r in records), [
        r.notes for r in records
    ]
    if study != "watch_confirm":
        return
    with pytest.MonkeyPatch.context() as mp:
        spec1, registry, _ = run_study("watch_confirm", tmp_path / "p1", bare, mp, protocol=1)
    records = registry.records(spec1.family_id)
    assert records and all(r.status == "scored" for r in records), [r.status for r in records]
    assert not any("nulls" in r.params for r in records)


# =========================================================================== 8. the board join

HISTORY_DAY = date(1987, 6, 7)  # market_form_run.FRAME_START's year: no board block holds it


def block_path(cp: int, year: int) -> Path:
    """One master-frame board block year under the data directory set now."""
    return frame_dir() / "runners" / f"board_t{cp}" / f"{year}.parquet"


def write_block(cp: int, year: int, prices: pd.DataFrame, *, with_price: bool = True) -> Path:
    """`prices` (race_id, horse_id, race_date, price) as the block year's file, its
    `board_t<cp>_win_odds` the price; without `with_price`, a block year lacking that column."""
    path = block_path(cp, year)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = prices[["race_id", "horse_id", "race_date"]].astype({"race_id": str, "horse_id": str})
    if with_price:
        out = out.assign(**{f"board_t{cp}_win_odds": prices["price"].to_numpy(dtype=float)})
    else:
        out = out.assign(**{f"board_t{cp}_win_pool": 1.0e6})
    out.to_parquet(path, index=False)
    return path


# the join's hand-built races: two raced in years with board blocks, one more only on the blocks;
# each runner a distinct price per checkpoint (J2020-R01's H04 missing from the T-6 board)
JOIN_DAYS = {"J2020-R01": date(2020, 3, 7), "J2020-R09": date(2020, 3, 7)}
JOIN_DAYS |= {"J2021-R03": date(2021, 5, 15)}
T11_PRICES = {("J2020-R01", i): 2.0 + 1.5 * i for i in range(5)}
T11_PRICES |= {("J2021-R03", i): 2.4 + 2.2 * i for i in range(4)}
T11_PRICES |= {("J2020-R09", i): 99.0 for i in range(3)}
T6_PRICES = {("J2020-R01", i): 30.0 - 4.0 * i for i in range(4)}
T6_PRICES |= {("J2021-R03", i): 11.0 + 0.5 * i for i in range(4)}
T6_PRICES |= {("J2020-R09", i): 98.0 for i in range(3)}


def board_rows(prices: dict, year: int) -> pd.DataFrame:
    rows = [
        {"race_id": race, "horse_id": f"{race}-H{i:02d}", "race_date": JOIN_DAYS[race], "price": p}
        for (race, i), p in prices.items()
        if JOIN_DAYS[race].year == year
    ]
    return pd.DataFrame(rows)


def join_rows(race: str, day: date, runners: int, cps, *, projected: bool) -> list[dict]:
    """One race's rows at each of `cps` (NaN a NaN checkpoint); ln_q_proj uniform, or NaN when
    not `projected` (the form history's rows)."""
    return [
        {
            "race_id": race,
            "horse_id": f"{race}-H{i:02d}",
            "meeting_id": f"M{day:%Y%m%d}",
            "race_date": day,
            "checkpoint": float(cp),
            "ln_q_proj": -math.log(runners) if projected else math.nan,
            "won": i == 0,
            "win_dividend": 450.0 if i == 0 else math.nan,
            "starter": True,
        }
        for cp in cps
        for i in range(runners)
    ]


def test_with_board_odds_prices_the_decision_rows_and_reads_no_other_year(tmp_path, monkeypatch):
    """with_board_odds gives each T-11 and T-6 row with ln_q_proj its own board's price (NaN for
    a runner the board lacks), and NaN to every other row: a T-3 row in a block year, the form
    history's T-11 and T-6 rows without ln_q_proj in 1987 (no block file), and rows at another or
    a NaN checkpoint in 1987 and in 2005 (whose block files are unreadable: a year without a
    decision row is never read)."""
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
    for cp, prices in ((11, T11_PRICES), (6, T6_PRICES)):
        for year in (2020, 2021):
            write_block(cp, year, board_rows(prices, year))
        block_path(cp, 2005).write_bytes(b"not a parquet file")
        assert not block_path(cp, HISTORY_DAY.year).exists(), "premise: no 1987 block"
    nan = math.nan
    rows = [
        *join_rows("J2020-R01", JOIN_DAYS["J2020-R01"], 5, (11, 6), projected=True),
        *join_rows("J2021-R03", JOIN_DAYS["J2021-R03"], 4, (11, 6, 3), projected=True),
        *join_rows("J1987-R01", HISTORY_DAY, 6, (11, 6), projected=False),
        *join_rows("J1987-R02", HISTORY_DAY, 3, (20, nan), projected=True),
        *join_rows("J2005-R01", date(2005, 4, 2), 4, (20, nan), projected=True),
    ]
    order = np.random.default_rng(1148).permutation(len(rows))
    frame = pd.DataFrame([rows[i] for i in order]).reset_index(drop=True)
    by_cp = {11.0: T11_PRICES, 6.0: T6_PRICES}
    want = np.array(
        [
            by_cp.get(float(r.checkpoint), {}).get(
                (r.race_id, int(r.horse_id.rsplit("-H", 1)[1])), nan
            )
            if math.isfinite(r.ln_q_proj)
            else nan
            for r in frame.itertuples(index=False)
        ]
    )
    assert np.isfinite(want).sum() == 5 + 4 + 4 + 4, "premise: the decision rows priced"

    got = wc.with_board_odds(frame.copy())
    keys = ["race_id", "horse_id"]
    assert len(got) == len(frame)
    assert got[keys].astype(str).to_numpy().tolist() == frame[keys].to_numpy().tolist()
    np.testing.assert_allclose(got[wc.WIN_ODDS].to_numpy(dtype=float), want, equal_nan=True)


def history_rows(frame: pd.DataFrame, n_races: int = 3) -> pd.DataFrame:
    """The cached frame's form history: the world's first races re-dated to HISTORY_DAY, at T-11
    and T-6 as `market_form_run.build_frame` puts every row, with no ln_q_proj."""
    first = min(frame["race_date"])
    races = sorted(set(frame.loc[frame["race_date"] == first, "race_id"].astype(str)))[:n_races]
    old = frame.loc[frame["race_id"].astype(str).isin(races)].copy()
    tag = f"{first:%Y-%m-%d}"
    assert all(tag in r for r in races), "premise: the world's race ids carry their day"
    for col in ("race_id", "horse_id"):
        old[col] = old[col].astype(str).str.replace(tag, f"{HISTORY_DAY:%Y-%m-%d}", regex=False)
    old["meeting_id"] = f"H{HISTORY_DAY:%Y%m%d}"
    old["race_date"] = HISTORY_DAY
    old["ln_q_proj"] = math.nan
    old["era_pre_reform"] = True
    return with_spine(old)


def write_world_blocks(frame: pd.DataFrame) -> None:
    """The board blocks of every year the world races, each T-k row's `win_odds` its price."""
    for cp in (11, 6):
        at = frame.loc[frame["checkpoint"].to_numpy() == cp]
        years = np.array([d.year for d in at["race_date"]])
        for year in sorted(set(years.tolist())):
            part = at.loc[years == year]
            write_block(cp, year, part.assign(price=part[wc.WIN_ODDS].to_numpy(dtype=float)))


COMMANDS = {
    "watch_confirm": (wc.watch_confirm_app, ("run", "--protocol", "2", "--no-flat-only")),
    "watch_confirm_flat": (wc.watch_confirm_app, ("run", "--protocol", "2", "--flat-only")),
    "board_shape": (bs.board_shape_app, ("run", "--protocol", "2")),
}


KEYS = ["race_id", "horse_id"]
SPINE_COLUMNS = ["race_id", "horse_id", "race_date", "venue", "race_no", "horse_no", "post_utc"]


def spine_path(year: int) -> Path:
    """One master-frame spine block year under the data directory set now."""
    return frame_dir() / "runners" / "spine" / f"{year}.parquet"


def reversed_spine(frame: pd.DataFrame) -> pd.DataFrame:
    """The master frame's spine of `frame`'s runners with a ln_q_proj (one row per race x
    runner), its post order the reverse of `with_spine`'s: each day's last race id posts first
    and is race 1 (posts 35 minutes apart from 01:05 UTC), the runners numbered from the last
    horse_id, venue "09"."""
    at = frame.loc[np.isfinite(frame["ln_q_proj"].to_numpy(dtype=float))]
    runners = at[["race_id", "horse_id", "race_date"]].astype({"race_id": str, "horse_id": str})
    runners = runners.drop_duplicates(KEYS).reset_index(drop=True)
    races = runners[["race_id", "race_date"]].drop_duplicates("race_id").sort_values("race_id")
    day = races["race_date"].astype(str)
    races["race_no"] = (
        races.groupby(day)["race_id"].transform("size") - races.groupby(day).cumcount()
    ).astype(np.int64)
    races["post_utc"] = pd.to_datetime(
        [
            datetime(d.year, d.month, d.day, 1, 5, tzinfo=UTC) + timedelta(minutes=35 * (n - 1))
            for d, n in zip(races["race_date"], races["race_no"], strict=True)
        ],
        utc=True,
    )
    out = runners.merge(races[["race_id", "race_no", "post_utc"]], on="race_id")
    index = out["horse_id"].str.rsplit("-H", n=1).str[1].astype(int)
    size = out.groupby("race_id")["horse_id"].transform("size")
    out["horse_no"] = (size - index).astype(np.int64)
    out["venue"] = "09"
    return out[SPINE_COLUMNS]


def write_spine_blocks(spine: pd.DataFrame) -> None:
    """`spine` as the spine block of each year it holds."""
    years = np.array([d.year for d in spine["race_date"]])
    for year in sorted(set(years.tolist())):
        path = spine_path(year)
        path.parent.mkdir(parents=True, exist_ok=True)
        spine.loc[years == year].to_parquet(path, index=False)


def with_spine_of(frame: pd.DataFrame, spine: pd.DataFrame) -> pd.DataFrame:
    """`frame` with its spine columns those of `spine` (NaN for a runner `spine` lacks), rows
    and their order kept."""
    keyed = spine[[*KEYS, *day_cap.SPINE]].astype({"race_id": str, "horse_id": str})
    bare = frame.drop(columns=[c for c in day_cap.SPINE if c in frame.columns])
    out = bare.assign(race_id=bare["race_id"].astype(str), horse_id=bare["horse_id"].astype(str))
    out = out.merge(keyed, on=KEYS, how="left", validate="many_to_one")
    assert len(out) == len(frame)
    return out


@dataclass
class Command:
    specs: dict  # the spec each command runs: COMMANDS' studies, and "<study>_p1" for protocol 1
    registry: Registry  # the data directory's default registry, every spec frozen in it
    spine: pd.DataFrame  # the spine blocks written (reversed_spine of the world)
    data_dir: Path


def _maker(by_protocol: dict):
    def make(protocol: int = 1, *args, **kwargs):
        return by_protocol[int(protocol)]

    return make


def command_world(mp: pytest.MonkeyPatch, root: Path, world: S.World) -> Command:
    """The null world behind the commands (module docstring)."""
    data_dir = root / "data"
    mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(mp)
    assert not is_holdout_day("japan", HISTORY_DAY), "premise: a development day"
    specs = {
        "watch_confirm": watch_spec(2),
        "watch_confirm_flat": watch_spec(2, flat=True),
        "watch_confirm_p1": watch_spec(1),
        "board_shape": shape_spec(2),
        "board_shape_p1": shape_spec(1),
    }
    registry = default_registry("japan")
    for name, spec in specs.items():
        (bs if name.startswith("board_shape") else wc).freeze(registry, spec)
    for name in ("watch_confirm", "watch_confirm_flat"):
        wc.freeze_placebo(registry, specs[name])
    write_world_blocks(world.frame)
    spine = reversed_spine(world.frame)
    write_spine_blocks(spine)
    files = S.write_members(world.members, root / "inputs")
    frame = command_frame(world)

    def real_inputs(end=None, v2=False, segment=""):
        return frame.copy(), list(files), None

    mp.setattr(E, "_real_inputs", real_inputs)
    p1 = {1: specs["watch_confirm_p1"], 2: specs["watch_confirm"]}
    mp.setattr(wc, "watch_spec", _maker(p1))
    mp.setattr(wc, "flat_watch_spec", _maker({2: specs["watch_confirm_flat"]}))
    mp.setattr(bs, "shape_spec", _maker({1: specs["board_shape_p1"], 2: specs["board_shape"]}))
    return Command(specs, registry, spine, data_dir)


def command_frame(world: S.World) -> pd.DataFrame:
    """`ensemble._real_inputs`'s frame in the command world: the form history's rows and the
    world's, with no win_odds and no spine column (the real cached frame has neither)."""
    frame = pd.concat([history_rows(world.frame), world.frame], ignore_index=True)
    return frame.drop(columns=[wc.WIN_ODDS, *day_cap.SPINE])


def _errors(records) -> list[str]:
    return [str((r.notes or {}).get("error", "")) for r in records if r.status == "failed"]


def _said(out) -> str:
    return f"exit {out.exit_code}: {out.output[-1500:]}\n{out.exception!r}"


@pytest.mark.parametrize("study", sorted(COMMANDS))
def test_a_protocol_2_run_prices_its_decision_rows_past_the_form_history(world, tmp_path, study):
    """The command on a frame that, like the real cached one, holds T-11 and T-6 rows from 1987
    without ln_q_proj and no spine column, and no 1987 board block: the run scores, no run-level
    failure, and every
    Win policy's odds-matched null is drawn on the decision boards' prices (a T-6 policy's every
    seed returns its own uncapped return, the band property of the world's T-6 board)."""
    app, args = COMMANDS[study]
    with pytest.MonkeyPatch.context() as mp:
        cmd = command_world(mp, tmp_path, world)
        assert not block_path(11, HISTORY_DAY.year).exists(), "premise: no 1987 block"
        out = CliRunner().invoke(app, list(args))
        records = cmd.registry.records(cmd.specs[study].family_id)
    assert out.exit_code == 0, _said(out)
    run_failed = [r for r in records if r.params.get("rule") == "run"]
    assert not run_failed, _errors(run_failed)
    checked = 0
    for record in records:
        if not is_win_policy(study, record):
            continue
        n, ret = own(record)
        om = entry(record, "odds_matched")
        assert not om.get("error"), (record.variant, om.get("error"))
        if n and int(record.params["checkpoint"]) == 6:
            got = [float(x) for x in om["return_per_100"]]
            assert got == pytest.approx([ret] * len(SEEDS)), (record.variant, ret, got)
            checked += 1
    assert checked, f"premise: {study} has a T-6 policy with bets"


# (checkpoint, year) of the block each failing join breaks; both years race decision rows
JOIN_FAILURES = {"missing_year": (6, 2021), "unreadable_block": (11, 2020)}


def break_join(case: str) -> None:
    """missing_year: the T-6 block of 2021 deleted; unreadable_block: the T-11 block of 2020
    rewritten without its win_odds column."""
    cp, year = JOIN_FAILURES[case]
    path = block_path(cp, year)
    assert path.exists(), "premise: the world's block"
    if case == "missing_year":
        path.unlink()
        return
    prices = pd.read_parquet(path)
    write_block(cp, year, prices.assign(price=math.nan), with_price=False)


def unaffected(study: str, cmd: Command) -> list[tuple[tuple[str, ...], str]]:
    """(args, family) of the runs that read no board: protocol 1, and the protocol-2 placebo
    family of watch confirm (flat as the study)."""
    if study == "board_shape":
        return [(("run", "--protocol", "1"), cmd.specs["board_shape_p1"].family_id)]
    flat = "--flat-only" if study.endswith("flat") else "--no-flat-only"
    return [
        (("run", "--protocol", "1", "--no-flat-only"), cmd.specs["watch_confirm_p1"].family_id),
        (
            ("run", "--protocol", "2", "--placebo", flat),
            wc.placebo_family_id(cmd.specs[study]),
        ),
    ]


@pytest.mark.parametrize("case", sorted(JOIN_FAILURES))
@pytest.mark.parametrize("study", sorted(COMMANDS))
def test_a_protocol_2_run_whose_board_join_fails_is_a_failed_record(world, tmp_path, study, case):
    """A decision row's block year missing, or a block without its win_odds column: the
    protocol-2 command exits non-zero and its family holds a failed record (no scored one) whose
    error names the block and year or win_odds. On the same data directory, protocol 1 and the
    placebo family read no board: they run and score."""
    cp, year = JOIN_FAILURES[case]
    app, args = COMMANDS[study]
    runner = CliRunner()
    with pytest.MonkeyPatch.context() as mp:
        cmd = command_world(mp, tmp_path, world)
        break_join(case)
        out = runner.invoke(app, list(args))
        records = cmd.registry.records(cmd.specs[study].family_id)
        assert out.exit_code != 0, f"{study}: the run went on past a broken join; {_said(out)}"
        assert records, f"{study}: the failed join left no record; {_said(out)}"
        assert all(r.status == "failed" for r in records), [(r.variant, r.status) for r in records]
        errors = _errors(records)
        assert any("win_odds" in e or (f"board_t{cp}" in e and str(year) in e) for e in errors), (
            errors
        )
        if case != "missing_year":
            return
        for args1, family in unaffected(study, cmd):
            out = runner.invoke(app, list(args1))
            assert out.exit_code == 0, (args1, _said(out))
            records = cmd.registry.records(family)
            assert any(r.status == "scored" for r in records), (args1, "no scored record")
            run_failed = [r for r in records if r.params.get("rule") == "run"]
            assert not run_failed, (args1, _errors(run_failed))
            if "--placebo" not in args1:
                assert not any("nulls" in r.params for r in records), args1


# =========================================================================== 9. the capped figure

CAP_FIGURES = ("return_per_100_capped", "cap_days_bound", "cap_tickets_dropped")
UNCAPPED_PARAMS = ("p_against_cash", "sd_per_100", "bets_needed", "nulls")
NO_SPINE = ("dropped", "null_post_utc")


def without_spine(frame: pd.DataFrame, mode: str) -> pd.DataFrame:
    """`frame` with its spine columns dropped, or with post_utc null on every row."""
    if mode == "dropped":
        return frame.drop(columns=list(day_cap.SPINE))
    return frame.assign(post_utc=pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]"))


def same(a, b) -> bool:
    """a equals b, floats to 1e-9 (NaN to NaN), None only to None, through dicts and lists."""
    if isinstance(a, dict) or isinstance(b, dict):
        return (
            isinstance(a, dict)
            and isinstance(b, dict)
            and a.keys() == b.keys()
            and all(same(a[k], b[k]) for k in a)
        )
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (
            isinstance(a, (list, tuple))
            and isinstance(b, (list, tuple))
            and len(a) == len(b)
            and all(same(x, y) for x, y in zip(a, b, strict=True))
        )
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        x, y = float(a), float(b)
        return (math.isnan(x) and math.isnan(y)) or math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def headline(record) -> dict:
    """The record's uncapped headline: n_bets and return_per_100, each (value, lo, hi)."""
    return {
        m.metric: (m.value, m.lo, m.hi)
        for m in record.metrics
        if m.metric in ("n_bets", "return_per_100")
    }


@pytest.mark.parametrize("mode", NO_SPINE)
@pytest.mark.parametrize("study", STUDIES)
def test_a_capped_figure_the_cap_cannot_order_never_fails_a_protocol_2_variant(
    null_runs, world, tmp_path, study, mode
):
    """The same protocol-2 run with the spine dropped, or post_utc null on every row, while the
    five-ticket cap binds: every variant keeps its status (scored) and its uncapped headline, CI,
    p against cash, SD, bets needed and both nulls, as the run with the spine. Where the cap bound
    there, return_per_100_capped, cap_days_bound and cap_tickets_dropped are None and the record's
    notes name why (the cap and post_utc); where it did not, its capped figures are as before."""
    ran = null_runs[study]
    if study == "move_interaction":
        data = without_spine(ran.frame, mode)
    else:
        data = S.World(frame=without_spine(world.frame, mode), members=world.members)
    with pytest.MonkeyPatch.context() as mp:
        spec, registry, _ = run_study(study, tmp_path, data, mp)
    got = {r.variant: r for r in registry.records(spec.family_id)}
    want = {r.variant: r for r in ran.records}
    assert set(got) == set(want), sorted(set(got) ^ set(want))
    moved = [
        (v, r.status, (r.notes or {}).get("error")) for v, r in got.items()
        if r.status != want[v].status
    ]  # fmt: skip
    assert not moved, moved
    bound = 0
    for variant, record in got.items():
        spined = want[variant]
        if spined.status != "scored":
            continue
        assert same(headline(record), headline(spined)), (variant, headline(record))
        for key in UNCAPPED_PARAMS:
            assert same(record.params.get(key), spined.params.get(key)), (variant, key)
        assert record.params.get("day_cap") == CAP_RUN, (variant, record.params.get("day_cap"))
        if not spined.params.get("cap_tickets_dropped"):
            for key in CAP_FIGURES:
                assert same(record.params.get(key), spined.params.get(key)), (variant, key)
            continue
        bound += 1
        held = {key: record.params.get(key, "absent") for key in CAP_FIGURES}
        assert all(value is None for value in held.values()), (variant, held)
        text = str(record.notes or "")
        assert "post_utc" in text and "cap" in text.lower(), (variant, record.notes)
    assert bound, f"premise: the cap binds on some {study} variant"


# =========================================================================== 10. the spine join


def joined_frame(world: S.World, spine: pd.DataFrame) -> pd.DataFrame:
    """The command frame as the protocol-2 joins leave it: each world row (every one a decision
    row) its board's win_odds and `spine`'s columns, the form history's rows neither."""
    history = history_rows(world.frame).assign(**{wc.WIN_ODDS: math.nan})
    return with_spine_of(pd.concat([history, world.frame], ignore_index=True), spine)


def forward_spine(world: S.World) -> pd.DataFrame:
    """`with_spine`'s spine of the world (race 1 the first race id), per runner."""
    return world.frame[[*KEYS, "race_date", *day_cap.SPINE]].drop_duplicates(KEYS)


@pytest.mark.parametrize("study", sorted(COMMANDS))
def test_a_protocol_2_command_orders_its_capped_figure_by_the_spine_blocks(world, tmp_path, study):
    """The command on a frame without the spine, the blocks holding each day's races in reversed
    post order and no 1987 block: the run scores every variant as the same run on the frame
    carrying the blocks' spine does, and every variant whose cap binds records that run's capped
    figures, never None; ordered by with_spine's posts instead, some capped figure differs. Watch
    confirm's fixed-k rule at T-11 and T-6 records cap_bets of its bets with the blocks' spine."""
    app, args = COMMANDS[study]
    with pytest.MonkeyPatch.context() as mp:
        cmd = command_world(mp, tmp_path / "cli", world)
        assert not spine_path(HISTORY_DAY.year).exists(), "premise: no 1987 spine block"
        out = CliRunner().invoke(app, list(args))
        records = cmd.registry.records(cmd.specs[study].family_id)
    assert out.exit_code == 0, _said(out)
    run_failed = [r for r in records if r.params.get("rule") == "run"]
    assert not run_failed, _errors(run_failed)
    cli = {r.variant: r for r in records}

    direct = {}
    for name, spine in (("blocks", cmd.spine), ("with_spine", forward_spine(world))):
        data = S.World(frame=joined_frame(world, spine), members=world.members)
        with pytest.MonkeyPatch.context() as mp:
            spec, registry, _ = run_study(study, tmp_path / name, data, mp)
        direct[name] = {r.variant: r for r in registry.records(spec.family_id)}
    want = direct["blocks"]
    assert set(cli) == set(want), sorted(set(cli) ^ set(want))
    bound = moved = 0
    for variant, w in want.items():
        g = cli[variant]
        assert g.status == w.status, (variant, g.status, (g.notes or {}).get("error"))
        if w.status != "scored":
            continue
        assert same(headline(g), headline(w)), (variant, headline(g), headline(w))
        if not w.params.get("cap_tickets_dropped"):
            continue
        bound += 1
        assert g.params.get("return_per_100_capped") is not None, (variant, g.notes)
        for key in CAP_FIGURES:
            assert same(g.params.get(key), w.params.get(key)), (variant, key, g.params.get(key))
        other = direct["with_spine"][variant].params.get("return_per_100_capped")
        moved += not same(w.params.get("return_per_100_capped"), other)
    assert bound, f"premise: the cap binds on some {study} variant"
    assert moved, "premise: the blocks' post order moves some capped figure"
    if study == "board_shape":
        return

    fixed = {cp: cli[f"fixed_k@T-{cp}|{LABEL}|k1.25"] for cp in wc.CHECKPOINTS}
    ran = Ran(cmd.specs[study], records, cmd.data_dir, with_spine_of(world.frame, cmd.spine), None)
    rows, _ = point_rows(ran, str(fixed[11].params["member"]), str(fixed[6].params["member"]))
    differs = 0
    for cp, record in fixed.items():
        at = rows.loc[rows["checkpoint"].to_numpy() == cp].reset_index(drop=True)
        bets = at_k(at, 1.25).reset_index(drop=True).assign(stake=float(STAKE))
        capped = day_cap.cap_bets(bets, checkpoint=cp, ratio=W.ratio(bets), cap_yen=CAP_RUN)
        _, expected = settled(capped.bets)
        assert capped.tickets_dropped > 0 and expected is not None, f"premise: T-{cp} binds"
        forward = with_spine_of(bets, forward_spine(world))
        alt = day_cap.cap_bets(forward, checkpoint=cp, ratio=W.ratio(forward), cap_yen=CAP_RUN)
        differs += not same(settled(alt.bets)[1], expected)
        got = record.params.get("return_per_100_capped")
        assert got is not None and got == pytest.approx(expected), (cp, got, expected)
    assert differs, "premise: the spine's order moves the fixed-k rule's capped return"


# (year of the spine block each failing join breaks; both years race decision rows)
SPINE_FAILURES = {"missing_year": 2021, "no_post_utc": 2020}


def break_spine(case: str) -> None:
    """missing_year: the 2021 spine block deleted; no_post_utc: the 2020 one rewritten without
    post_utc."""
    path = spine_path(SPINE_FAILURES[case])
    assert path.exists(), "premise: the world's spine block"
    if case == "missing_year":
        path.unlink()
        return
    pd.read_parquet(path).drop(columns=["post_utc"]).to_parquet(path, index=False)


@pytest.mark.parametrize("case", sorted(SPINE_FAILURES))
@pytest.mark.parametrize("study", sorted(COMMANDS))
def test_a_protocol_2_run_whose_spine_join_fails_is_a_failed_record(world, tmp_path, study, case):
    """A decision row's spine year missing, or a spine block without post_utc: the protocol-2
    command exits non-zero and its family holds only failed records, an error naming the spine
    block and year or post_utc. On the same data directory protocol 1 and the placebo family read
    no spine: they run and every record scores (the placebo family's capped figure, unordered,
    fails none)."""
    year = SPINE_FAILURES[case]
    app, args = COMMANDS[study]
    runner = CliRunner()
    with pytest.MonkeyPatch.context() as mp:
        cmd = command_world(mp, tmp_path, world)
        break_spine(case)
        out = runner.invoke(app, list(args))
        records = cmd.registry.records(cmd.specs[study].family_id)
        assert out.exit_code != 0, f"{study}: the run went on past a broken spine; {_said(out)}"
        assert records, f"{study}: the failed join left no record; {_said(out)}"
        assert all(r.status == "failed" for r in records), [(r.variant, r.status) for r in records]
        errors = _errors(records)
        assert any(("spine" in e and str(year) in e) or "post_utc" in e for e in errors), errors
        if case != "missing_year":
            return
        for args1, family in unaffected(study, cmd):
            out = runner.invoke(app, list(args1))
            assert out.exit_code == 0, (args1, _said(out))
            records = cmd.registry.records(family)
            unscored = [
                (r.variant, r.status, (r.notes or {}).get("error")) for r in records
                if r.status != "scored"
            ]  # fmt: skip
            assert records and not unscored, (args1, unscored[:5])


def test_move_interaction_real_rows_carry_the_spine_blocks(tmp_path, monkeypatch):
    """move_interaction.real_rows (#1068) already merges the master frame's spine and boards
    into its rows: every row the spine block's venue, race_no, horse_no and post_utc and its own
    checkpoint's board price, so a protocol-2 run on them scores every variant and records the
    capped figures wherever the cap binds (pinned as it stands)."""
    from horsetrack.countries.japan.research import market_form_run

    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))
    rows = move_rows()
    spec = move_spec()
    spine = reversed_spine(rows)
    write_spine_blocks(spine)
    write_world_blocks(rows)
    for cp in wc.CHECKPOINTS:
        member = rows.loc[rows["checkpoint"].to_numpy() == cp]
        path = E._members_dir() / f"{spec.incumbent}-t{cp}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        member[[*KEYS, "p", "member_fold", "member_train_end"]].to_parquet(path, index=False)
    bare = rows.drop(columns=["p", "member_fold", "member_train_end", wc.WIN_ODDS])
    bare = bare.drop(columns=list(day_cap.SPINE))

    def load_frame(*, end, rebuild=False):
        return bare.copy(), {}

    monkeypatch.setattr(market_form_run, "load_frame", load_frame)
    got = mi.real_rows(spec)
    assert len(got) == len(rows), (len(got), len(rows))
    want = with_spine_of(rows, spine)[[*KEYS, "checkpoint", wc.WIN_ODDS, *day_cap.SPINE]]
    held = got.astype({"race_id": str, "horse_id": str}).merge(
        want, on=[*KEYS, "checkpoint"], suffixes=("", "_want"), validate="one_to_one"
    )
    assert len(held) == len(rows)
    for col in ("venue", "race_no", "horse_no"):
        assert held[col].astype(str).tolist() == held[f"{col}_want"].astype(str).tolist(), col
    posts = pd.to_datetime(held["post_utc"], utc=True)
    assert (posts == pd.to_datetime(held["post_utc_want"], utc=True)).all()
    np.testing.assert_allclose(
        held[wc.WIN_ODDS].to_numpy(float), held[f"{wc.WIN_ODDS}_want"].to_numpy(float)
    )

    with pytest.MonkeyPatch.context() as mp:
        run_spec, registry, _ = run_study("move_interaction", tmp_path / "run", got, mp)
    records = registry.records(run_spec.family_id)
    assert records and all(r.status == "scored" for r in records), [
        (r.variant, (r.notes or {}).get("error")) for r in records if r.status != "scored"
    ]
    bound = [r for r in records if r.params.get("cap_tickets_dropped")]
    assert bound, "premise: the cap binds"
    assert all(r.params.get("return_per_100_capped") is not None for r in bound)
