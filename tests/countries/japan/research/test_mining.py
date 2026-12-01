"""Ticket #1067: a runner scratched after the decision stays in its race's decision rows; the
mining harness (`research/mining.py`) fits on the starters and settles a bet on it as a refund.

Contract pinned here (the coder implements what these tests call):

- Every harness frame carries ``starter`` (bool, never missing): True for a runner that started
  (it has a final Win price and a result), False for a runner on the T-k decision field (priced
  on the T-k board, as known then) that was scratched after T-k. A non-starter row has won False,
  ln_q_final and win_dividend NaN, and its features and ln_q_proj as known at T-k. ``starter`` is
  one of ``mining.REQUIRED`` and ``mining.CONFIRM_REQUIRED``: ``discover`` and ``confirm`` refuse
  (ValueError, before any fit, record or file) a frame without it or with a missing value.
- The fit's outcome is over the starters: discovery's and confirmation's conditional logit read
  won and ln_q_final on the starter rows only, and a race holding a non-starter stays in the fit
  on its starters. So adding non-starter rows to a frame changes no discovery statistic and no
  fold's fit. Prediction is over the decision rows: p is the softmax of u within race over every
  row, the non-starter's included, so the member's p of a race sums to 1 over its decision rows.
- ``win_bets(rows, *, k)``: a bet on a row with ``starter`` False is a refund: ``payout`` equal to
  its ``stake`` and ``refund`` True (False on every other bet); never a loss, never a win. Rows
  without a ``starter`` column are every one a starter (the bets of other callers, #1045's).
- ``Confirmation.table`` gains ``n_refunds`` (the bets at that k that were refunded);
  return_per_100 counts a refund as its stake returned, and each scored record with a bet carries
  the metric ``n_refunds``.

The races are #808's synthetic frame (``mining_confirm_support``), every runner a starter; the
late scratches are added here. Every value is made up (D21); registries and the data directory
are temp files.
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mining_confirm_support as C
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.research import mining

FAMILY = "japan-mining-1067-late-scratch"
CONFIRMATION = f"{FAMILY}-confirmation"
RUNS = ("real", "placebo")
Q_LATE = 0.08  # the late scratch's share of its race's projected board at T-k
BOOST = 2.5  # its feat_up and minus its feat_down: the member rates it far above the crowd
EVERY = 4  # one race in four gets a late scratch, in the discovery and the scored years alike


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called: the harness never opens it")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def with_late_scratches(frame: pd.DataFrame, every: int = EVERY) -> pd.DataFrame:
    """A copy with one runner ``<race>-HX`` added to every `every`-th race at each checkpoint: on
    the T-k field and scratched after it (starter False, won False, ln_q_final and win_dividend
    NaN), ln_q_proj ln 0.08 with the race's other rows scaled by 0.92, feat_up 2.5, feat_down
    -2.5 and noise_a 0. Nothing else changes."""
    races = list(dict.fromkeys(frame["race_id"]))[::every]
    hit = frame["race_id"].isin(races).to_numpy()
    proj = frame["ln_q_proj"].to_numpy(dtype=float).copy()
    proj[hit] = proj[hit] + math.log1p(-Q_LATE)
    out = frame.assign(ln_q_proj=proj)
    first = frame.loc[hit].drop_duplicates(["race_id", "checkpoint"])
    n = len(first)
    extra = first.assign(
        horse_id=(first["race_id"].astype(str) + "-HX").to_numpy(),
        won=np.zeros(n, dtype=bool),
        ln_q_final=np.full(n, np.nan),
        ln_q_proj=np.full(n, math.log(Q_LATE)),
        win_dividend=np.full(n, np.nan),
        starter=np.zeros(n, dtype=bool),
        feat_up=np.full(n, BOOST, dtype=np.float32),
        feat_down=np.full(n, -BOOST, dtype=np.float32),
        noise_a=np.zeros(n, dtype=np.float32),
    )
    late = pd.concat([out, extra], ignore_index=True)
    return late.sort_values(["race_id", "checkpoint", "horse_id"], kind="stable").reset_index(
        drop=True
    )


def late_races(frame: pd.DataFrame) -> set[str]:
    return set(frame.loc[~frame["starter"].to_numpy(dtype=bool), "race_id"].astype(str))


def _registry(root: Path) -> Registry:
    root.mkdir(parents=True, exist_ok=True)
    return Registry(root / "registry.jsonl", holdout_log=root / "holdout.jsonl")


def files_under(path: Path) -> list[Path]:
    return [p for p in path.rglob("*") if p.is_file()] if path.exists() else []


# --------------------------------------------------------------------------- shared runs


@dataclass(frozen=True)
class Discovered:
    frame: pd.DataFrame
    discovery: mining.Discovery


@dataclass(frozen=True)
class Confirmed:
    frame: pd.DataFrame
    result: mining.Confirmation
    registry: Registry
    predictions: dict  # (run, checkpoint) -> the member's export


@pytest.fixture(scope="module")
def discovered(tmp_path_factory) -> dict[str, Discovered]:
    """Discovery on the early years of the base frame and of the same frame with late scratches."""
    base = C.make_frame()
    frames = {"base": base, "late": with_late_scratches(base)}
    out = {}
    for name, frame in frames.items():
        root = tmp_path_factory.mktemp(f"t1067-discover-{name}")
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(paths.DATA_DIR_VAR, str(root / "data"))
            _forbid_holdout(mp)
            discovery = mining.discover(
                C.early(frame),
                C.spec(FAMILY),
                registry=_registry(root),
                out_dir=root / "data" / "reports",
            )
        out[name] = Discovered(frame, discovery)
    assert C.survivor_set(out["base"].discovery) == C.SURVIVORS  # the premise of every test here
    return out


def _predictions(table: pd.DataFrame, data_dir: Path) -> dict:
    out = {}
    for (run, cp), names in table.groupby(["run", "checkpoint"])["member"]:
        path = data_dir / "features" / "japan" / "members" / f"{names.iloc[0]}.parquet"
        if path.exists():
            preds = pd.read_parquet(path)
            out[(str(run), int(cp))] = preds.astype({"race_id": str, "horse_id": str})
    return out


@pytest.fixture(scope="module")
def confirmed(discovered, tmp_path_factory) -> dict[str, Confirmed]:
    """`confirm` of the base discovery on the base frame and on the frame with late scratches."""
    spec, discovery = C.spec(FAMILY), discovered["base"].discovery
    out = {}
    for name in ("base", "late"):
        frame = discovered[name].frame
        root = tmp_path_factory.mktemp(f"t1067-confirm-{name}")
        registry = _registry(root)
        registry.freeze_family(CONFIRMATION, mining.confirmation_spec(spec, discovery))
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(paths.DATA_DIR_VAR, str(root / "data"))
            _forbid_holdout(mp)
            result = mining.confirm(
                frame, spec, discovery, registry=registry, out_dir=root / "data" / "reports"
            )
        out[name] = Confirmed(frame, result, registry, _predictions(result.table, root / "data"))
    return out


# --------------------------------------------------------------------------- the test's settlement


def own_settle(rows: pd.DataFrame, k: float) -> tuple[int, int, float]:
    """Win 100 yen on every row with p / exp(ln_q_proj) >= k: (bets, refunds, return per 100 yen,
    NaN without a bet); a winner pays its win_dividend, a non-starter its stake, any other 0."""
    ratio = rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
    bet = ratio >= k
    n = int(bet.sum())
    if n == 0:
        return 0, 0, math.nan
    refund = bet & ~rows["starter"].to_numpy(dtype=bool)
    won = bet & rows["won"].to_numpy(dtype=bool)
    returned = float(np.nansum(rows["win_dividend"].to_numpy(dtype=float)[won])) + 100.0 * int(
        refund.sum()
    )
    return n, int(refund.sum()), 100.0 * returned / (100.0 * n)


# --------------------------------------------------------------------------- refunds

NA = math.nan
REFUND_ROWS = pd.DataFrame(
    [
        # race, horse, meeting, p, q at ln_q_proj, won, win_dividend, starter
        ("R1", "R1-H1", "M1", 0.30, 0.20, True, 520.0, True),  # p / q 1.5
        ("R1", "R1-H2", "M1", 0.10, 0.30, False, NA, True),  # 0.33
        ("R1", "R1-H3", "M1", 0.60, 0.50, False, NA, False),  # 1.2, scratched after T-k
        ("R2", "R2-H1", "M1", 0.55, 0.25, False, NA, False),  # 2.2, scratched after T-k
        ("R2", "R2-H2", "M1", 0.20, 0.15, True, 1230.0, True),  # 1.33
        ("R2", "R2-H3", "M1", 0.25, 0.60, False, NA, True),  # 0.42
        ("R3", "R3-H1", "M2", 0.40, 0.35, True, 280.0, True),  # 1.14
        ("R3", "R3-H2", "M2", 0.35, 0.30, False, NA, True),  # 1.17
        ("R3", "R3-H3", "M2", 0.25, 0.35, False, NA, True),  # 0.71
    ],
    columns=["race_id", "horse_id", "meeting_id", "p", "q", "won", "win_dividend", "starter"],
)
REFUND_ROWS["ln_q_proj"] = np.log(REFUND_ROWS["q"])
REFUND_CASES = [
    # (races, k, the horses bet, the refunded ones, return per 100 yen); by hand from REFUND_ROWS
    (("R1", "R2", "R3"), 1.1, {"R1-H1", "R1-H3", "R2-H1", "R2-H2", "R3-H1", "R3-H2"},
     {"R1-H3", "R2-H1"}, (520 + 100 + 100 + 1230 + 280) / 6),
    (("R1", "R2", "R3"), 1.25, {"R1-H1", "R2-H1", "R2-H2"}, {"R2-H1"}, (520 + 100 + 1230) / 3),
    (("R1", "R2", "R3"), 1.4, {"R1-H1", "R2-H1"}, {"R2-H1"}, (520 + 100) / 2),
    (("R1", "R2", "R3"), 2.0, {"R2-H1"}, {"R2-H1"}, 100.0),
    (("R1", "R2", "R3"), 3.0, set(), set(), None),
    (("R1",), 1.1, {"R1-H1", "R1-H3"}, {"R1-H3"}, (520 + 100) / 2),
    (("R3",), 1.1, {"R3-H1", "R3-H2"}, set(), 280 / 2),
]  # fmt: skip


def test_a_runner_scratched_after_the_decision_is_refunded_not_lost(confirmed):
    """A Win bet on a runner scratched after the decision gets its stake back: payout = stake,
    flagged refund, never a loss and never a win; bets on starters settle as before. In the run,
    every (run, checkpoint, k) row counts the refunds of its member's bets and returns them."""
    for races, k, horses, refunded, per_100 in REFUND_CASES:
        rows = REFUND_ROWS.loc[REFUND_ROWS["race_id"].isin(races)].drop(columns="q")
        bets = mining.win_bets(rows.reset_index(drop=True), k=k)
        assert set(bets["horse_id"]) == horses and len(bets) == len(horses), (races, k)
        if not horses:
            continue
        assert np.allclose(bets["stake"].to_numpy(dtype=float), 100.0), (races, k)
        by_horse = bets.set_index("horse_id")
        for horse in horses:
            want = 100.0 if horse in refunded else 0.0
            winner = REFUND_ROWS.set_index("horse_id").loc[horse]
            if bool(winner["won"]):
                want = float(winner["win_dividend"])
            assert float(by_horse.loc[horse, "payout"]) == pytest.approx(want), (races, k, horse)
        got = 100.0 * float(bets["payout"].sum()) / float(bets["stake"].sum())
        assert got == pytest.approx(per_100, rel=1e-12), (races, k)
        assert "refund" in bets.columns, "a bet says whether it was refunded"
        for horse in horses:
            assert bool(by_horse.loc[horse, "refund"]) is (horse in refunded), (races, k, horse)

    # rows without a starter column: every bet a starter, settled as before #1067
    plain = REFUND_ROWS.drop(columns=["q", "starter"])
    bets = mining.win_bets(plain, k=1.1)
    lost = bets.loc[bets["horse_id"].isin(["R1-H3", "R2-H1"]), "payout"].to_numpy(dtype=float)
    assert len(lost) == 2 and np.allclose(lost, 0.0)

    # the run: the late scratches the member rates highly are bet, and refunded, at every k
    late = confirmed["late"]
    table = late.result.table
    assert "n_refunds" in table.columns, "the confirmation table counts the refunds"
    refunds_at = {cp: 0 for cp in C.CHECKPOINTS}
    for row in table.itertuples(index=False):
        if row.status != "scored":
            continue
        preds = late.predictions[(str(row.run), int(row.checkpoint))]
        rows = C.at_checkpoint(late.frame, int(row.checkpoint), preds)
        assert C.closest_ratio_gap(rows, float(row.k)) > 1e-7, "no horse sits on the threshold"
        n, refunds, per_100 = own_settle(rows, float(row.k))
        key = (row.run, row.checkpoint, row.k)
        assert int(row.n_bets) == n, key
        assert int(row.n_refunds) == refunds, key
        if n:
            assert float(row.return_per_100) == pytest.approx(per_100, rel=1e-9), key
        if row.run == "real":
            refunds_at[int(row.checkpoint)] += refunds
    assert all(v > 0 for v in refunds_at.values()), f"premise: refunds at T-k {refunds_at}"

    # the base frame has no late scratch: no refund anywhere
    base = confirmed["base"].result.table
    assert "n_refunds" in base.columns
    assert (base.loc[base["status"] == "scored", "n_refunds"].astype(int) == 0).all()

    # the registry records carry the count beside n_bets
    by_key = {(str(r.run), int(r.checkpoint), float(r.k)): r for r in table.itertuples(index=False)}
    recorded = 0
    for record in late.registry.records(CONFIRMATION):
        params = record.params
        row = by_key[(str(params["run"]), int(params["checkpoint"]), float(params["k"]))]
        if record.status != "scored" or int(row.n_bets) == 0:
            continue
        values = [m.value for m in record.metrics if m.metric == "n_refunds"]
        assert values == [float(row.n_refunds)], record.variant
        recorded += 1
    assert recorded > 0


# --------------------------------------------------------------------------- the fit


def _keyed(preds: pd.DataFrame) -> pd.DataFrame:
    return preds[["race_id", "horse_id", "p"]].astype({"race_id": str, "horse_id": str})


def test_the_fit_uses_the_starters_and_keeps_the_race_of_a_late_scratch(discovered, confirmed):
    """Late scratches added to a quarter of the races, in the discovery and the scored years:
    discovery's statistics and every fold's fit are unchanged (the fit reads the starters, and
    their races stay in it), so the real member's p is unchanged on every race without one; in a
    race with one, p covers the late scratch too, sums to 1 over the decision rows, and keeps the
    starters' p ratios."""
    base, late = discovered["base"], discovered["late"]
    touched = late_races(late.frame)
    days = C.race_dates(late.frame)
    days.index = days.index.astype(str)
    assert {r for r in touched if days[r] <= C.DISCOVERY_END}, "premise: late scratches train"
    assert {r for r in touched if days[r] > C.DISCOVERY_END}, "premise: late scratches are scored"

    # discovery: the same tests, the same statistics, the same survivors
    assert late.discovery.tested == base.discovery.tested
    assert C.survivor_set(late.discovery) == C.survivor_set(base.discovery) == C.SURVIVORS
    key = ["feature", "checkpoint"]
    real_b = base.discovery.table.loc[base.discovery.table["run"] == "real"].set_index(key)
    real_l = late.discovery.table.loc[late.discovery.table["run"] == "real"].set_index(key)
    assert set(real_b.index) == set(real_l.index)
    for at in real_b.index:
        b, g = real_b.loc[at], real_l.loc[at]
        assert g["status"] == b["status"] == "scored", (at, g["error"])
        assert int(g["n_races"]) == int(b["n_races"]), at
        for column in ("z", "p"):
            assert float(g[column]) == pytest.approx(float(b[column]), rel=1e-6, abs=1e-12), at

    # confirmation: the real member's fit per fold is the base frame's
    for cp in C.CHECKPOINTS:
        b = _keyed(confirmed["base"].predictions[("real", cp)])
        g = _keyed(confirmed["late"].predictions[("real", cp)])
        scored = {r for r in set(b["race_id"]) if days[r] > C.DISCOVERY_END}
        assert set(g["race_id"]) == set(b["race_id"]) == scored, cp

        plain_b = b.loc[~b["race_id"].isin(touched)]
        plain_g = g.loc[~g["race_id"].isin(touched)]
        both = plain_b.merge(plain_g, on=["race_id", "horse_id"], validate="1:1")
        assert len(both) == len(plain_b) == len(plain_g) > 0, cp
        np.testing.assert_allclose(
            both["p_y"].to_numpy(float), both["p_x"].to_numpy(float), rtol=1e-6, atol=1e-9
        )

        hit_g = g.loc[g["race_id"].isin(touched)]
        hit_b = b.loc[b["race_id"].isin(touched)]
        assert len(hit_b) > 0, "premise: scored races with a late scratch"
        late_rows = hit_g.loc[hit_g["horse_id"].str.endswith("-HX")]
        assert set(late_rows["race_id"]) == set(hit_b["race_id"]), "the late scratch has its p"
        sums = hit_g.groupby("race_id")["p"].sum().to_numpy(dtype=float)
        np.testing.assert_allclose(sums, 1.0, atol=1e-9)
        starters = hit_g.loc[~hit_g["horse_id"].str.endswith("-HX")]
        pair = starters.merge(hit_b, on=["race_id", "horse_id"], validate="1:1")
        assert len(pair) == len(hit_b), cp
        lg, lb = np.log(pair["p_x"].to_numpy(float)), np.log(pair["p_y"].to_numpy(float))
        race = pair["race_id"]
        rel_g = lg - pd.Series(lg).groupby(race.to_numpy()).transform("mean").to_numpy()
        rel_b = lb - pd.Series(lb).groupby(race.to_numpy()).transform("mean").to_numpy()
        np.testing.assert_allclose(rel_g, rel_b, rtol=0, atol=1e-6)

        # the late scratch's p comes from the same fit as its starters'
        rows = C.at_checkpoint(late.frame, cp, confirmed["late"].predictions[("real", cp)])
        quarter = rows["race_date"].map(C.quarter_start)
        for q in C.QUARTERS:
            sub = rows.loc[(quarter == q).to_numpy()]
            assert (~sub["starter"].to_numpy(dtype=bool)).any(), (cp, q)
            target, design = C.tilt(sub), C.demeaned(sub, C.SURVIVING)
            coef, *_ = np.linalg.lstsq(design, target, rcond=None)
            assert np.max(np.abs(design @ coef - target)) < 1e-5, (cp, q)


# --------------------------------------------------------------------------- refusals


def _without_starter(frame: pd.DataFrame, how: str) -> pd.DataFrame:
    if how == "absent":
        return frame.drop(columns=["starter"])
    out = frame.assign(starter=frame["starter"].astype("boolean"))
    out.loc[out.index[len(out) // 2], "starter"] = pd.NA
    return out


@pytest.mark.parametrize("how", ["absent", "missing"])
@pytest.mark.parametrize("stage", ["discover", "confirm"])
def test_a_frame_without_a_starter_value_is_refused(stage, how, discovered, tmp_path):
    """The starter column is required, as won is: without it (or with a missing value) a frame
    cannot tell a late scratch from a loser, so discover and confirm refuse it before any fit,
    record or file."""
    spec, discovery = C.spec(FAMILY), discovered["base"].discovery
    frame = discovered["base"].frame
    frame = C.early(frame) if stage == "discover" else frame
    bad = _without_starter(frame, how)
    registry = _registry(tmp_path / "registry")
    if stage == "confirm":
        registry.freeze_family(CONFIRMATION, mining.confirmation_spec(spec, discovery))
    before = registry.records()
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        with pytest.raises(ValueError, match="starter"):
            if stage == "discover":
                mining.discover(bad, spec, registry=registry, out_dir=data_dir / "reports")
            else:
                mining.confirm(bad, spec, discovery, registry=registry, out_dir=data_dir / "r")
    assert registry.records() == before
    assert files_under(data_dir) == []
