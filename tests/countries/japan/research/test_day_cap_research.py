"""Ticket #1066: the ¥30,000 race-day cap (D19) applied before settlement in the research policies
that bet: `research/watch_confirm.py`, `research/mining.py`'s confirmation Win bets and
`research/plans_run.py`.

Contract pinned here (beside ``betting.day_cap.apply_day_cap``, test_day_cap.py):

- A policy's tickets are capped per race day over every venue before they are settled or written
  to a ledger: in the day's order of decision time (the race's post time less the checkpoint's k
  minutes), then venue and race number, then the higher ratio and the lower horse number, the
  tickets are kept while the day's stake stays within 30,000 yen (300 tickets of 100 yen).
- The harness frames (watch_confirm's and mining's: one row per race x horse x checkpoint) carry
  the spine's ``post_utc`` (tz-aware UTC), ``venue``, ``race_no`` and ``horse_no``; plans_run's
  races carry the post time on their boards (``RaceBoard.post_utc``).
- The scored figures are the capped ones: n_bets, the return per 100 yen and its bounds, the
  record's ``return_per_100`` metric and so the leaderboard row, the ledger's bets.
- The uncapped figure stays a descriptive one, and each variant reports where the cap bound:
  ``return_per_100_uncapped`` (None or NaN without a bet), ``cap_days_bound`` (the race days
  where a ticket was dropped) and ``cap_tickets_dropped``, as columns of the run's table
  (watch_confirm's ``WatchResult.table``, mining's ``Confirmation.table``) or keys of the run's
  row dicts (plans_run's ``StudyResult.rows``), and on each variant's record, in its params or as
  a metric of that name.
- Every record of a run carries ``params["day_cap"] == 30000``.

The existing synthetic worlds never reach 300 bets on a day, so their tests see the capped and
the uncapped figures agree. Each test here adds one heavy race day of two (watch_confirm, mining)
or four (plans_run) venues whose posts interleave, so the day's decision order is neither the
venue order nor the race-id order. Every value is synthetic (D21).
"""

from __future__ import annotations  # noqa: I001 (the support modules sort as third-party)

import itertools
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ensemble_support as S
import mining_confirm_support as C
import mining_discovery_support as D
import plans_run_support as P
import watch_confirm_support as W
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.research import ensemble as E
from horsetrack.countries.japan.research.leaderboard_backfill import legacy_rows

UTC = timezone.utc
CAP_YEN = 30000
STAKE = 100.0
HEAVY_DAY = date(2020, 5, 10)  # 2020-Q2: a scored fold of both synthetic worlds
HEAVY_VENUES = {"HA": "06", "HB": "09"}  # meeting tag -> venue code; "09" posts first
HEAVY_RACES = 90  # watch_confirm: a race a meeting every 6 minutes
MINING_HEAVY_RACES = 70  # mining: ten runners a race, so fewer races reach the cap
WATCH_K_GRID = (1.0, 1.25, 2.0, 3.0)  # the heavy day binds the low ks only
BASE_VENUE = "05"
DESCRIPTIVE = ("return_per_100_uncapped", "cap_days_bound", "cap_tickets_dropped")


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def new_registry(root: Path) -> Registry:
    path = root / "registry" / "japan.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Registry(path, holdout_log=root / "holdout.jsonl")


def members_dir(data_dir: Path) -> Path:
    return data_dir / "features" / "japan" / "members"


# --------------------------------------------------------------------------- the heavy day


def relabel(table: pd.DataFrame, tag: str) -> pd.DataFrame:
    """A one-day synthetic table's ids ("M000-<day>...") renamed to the meeting tag."""
    out = table.copy()
    for column in ("race_id", "horse_id", "meeting_id"):
        if column in out.columns:
            out[column] = out[column].astype(str).str.replace("M000-", f"{tag}-", regex=False)
    return out


def with_spine(frame: pd.DataFrame) -> pd.DataFrame:
    """The spine's venue, race_no, horse_no and post_utc on a synthetic harness frame. A base
    meeting is venue "05" with a post every 30 minutes; on the heavy day the two meetings post
    every 6 minutes, "09" at :00 and "06" three minutes later, so they interleave."""
    meeting = frame["meeting_id"].astype(str)
    tag = meeting.str.split("-").str[0]
    venue = tag.map(HEAVY_VENUES).fillna(BASE_VENUE)
    race_no = frame["race_id"].astype(str).str.rsplit("-R", n=1).str[1].astype(int) + 1
    horse_no = frame["horse_id"].astype(str).str.rsplit("-H", n=1).str[1].astype(int) + 1
    start = pd.to_datetime(
        [datetime(d.year, d.month, d.day, 0, 50, tzinfo=UTC) for d in frame["race_date"]],
        utc=True,
    )
    heavy = tag.isin(list(HEAVY_VENUES)).to_numpy()
    step = np.where(heavy, 6, 30)
    offset = np.where(venue.to_numpy() == "06", 3, 0)
    minutes = (race_no.to_numpy() - 1) * step + offset
    post = start + pd.to_timedelta(minutes, unit="min")
    return frame.assign(
        venue=venue.to_numpy(),
        race_no=race_no.to_numpy(dtype=np.int64),
        horse_no=horse_no.to_numpy(dtype=np.int64),
        post_utc=post,
    )


def own_cap(
    rows: pd.DataFrame, *, checkpoint: int, ratio: np.ndarray, bet: np.ndarray
) -> np.ndarray:
    """The kept mask of the 100-yen tickets `bet` on `rows`, from first principles: per race day,
    in the order of post_utc - checkpoint minutes, venue, race_no, the higher ratio, the lower
    horse_no, while the day's stake stays within the cap."""
    keyed = pd.DataFrame(
        {
            "day": [str(d) for d in rows["race_date"]],
            "decision": (
                pd.to_datetime(rows["post_utc"], utc=True) - pd.Timedelta(minutes=int(checkpoint))
            ).reset_index(drop=True),
            "venue": rows["venue"].astype(str).to_numpy(),
            "race_no": rows["race_no"].to_numpy(dtype=np.int64),
            "neg_ratio": -np.asarray(ratio, dtype=float),
            "horse_no": rows["horse_no"].to_numpy(dtype=np.int64),
            "at": np.arange(len(rows)),
        }
    )
    keyed = keyed.loc[np.asarray(bet, dtype=bool)]
    ordered = keyed.sort_values(["day", "decision", "venue", "race_no", "neg_ratio", "horse_no"])
    rank = ordered.groupby("day").cumcount().to_numpy()
    kept = np.zeros(len(rows), dtype=bool)
    kept[ordered["at"].to_numpy()] = rank < CAP_YEN // int(STAKE)
    return kept


def own_summary(rows: pd.DataFrame, bet: np.ndarray, kept: np.ndarray) -> dict:
    """Capped and uncapped figures of 100-yen Win bets `bet` (kept: `kept`) at win_dividend."""
    won = rows["won"].to_numpy(dtype=bool)
    dividend = np.nan_to_num(rows["win_dividend"].to_numpy(dtype=float))
    paid = np.where(won, dividend, 0.0)

    def per_100(mask: np.ndarray) -> float:
        n = int(mask.sum())
        return math.nan if n == 0 else 100.0 * float(paid[mask].sum()) / (100.0 * n)

    keep = bet & kept
    dropped = bet & ~kept
    days = {str(d) for d in np.asarray(rows["race_date"], dtype=object)[dropped]}
    return {
        "n_bets": int(keep.sum()),
        "return_per_100": per_100(keep),
        "return_per_100_uncapped": per_100(bet),
        "cap_days_bound": len(days),
        "cap_tickets_dropped": int(dropped.sum()),
        "paid": float(paid[keep].sum()),
    }


def record_field(record, name: str):
    """A descriptive figure of a record: its params entry, else the metric of that name."""
    if name in record.params:
        return record.params[name]
    for metric in record.metrics:
        if metric.metric == name:
            return metric.value
    raise AssertionError(f"{record.variant}: no {name} in its params or metrics")


def metric(record, name: str):
    found = [m for m in record.metrics if m.metric == name]
    return found[0] if found else None


def same(a, b, rel: float = 1e-9) -> bool:
    if a is None or (isinstance(a, float) and math.isnan(a)):
        return b is None or (isinstance(b, float) and math.isnan(b))
    return (
        b is not None
        and not (isinstance(b, float) and math.isnan(b))
        and math.isclose(float(a), float(b), rel_tol=rel, abs_tol=1e-9)
    )


# --------------------------------------------------------------------------- watch_confirm


def watch_world() -> S.World:
    base = W.make_world(seed=1066, late=False)
    frames, members = [base.frame], [base.members]
    for tag, seed in (("HA", 10661), ("HB", 10662)):
        one = S.make_world(
            seed=seed,
            beta_board=1.2,
            beta_form=0.6,
            days=[HEAVY_DAY],
            races_per_meeting=HEAVY_RACES,
        )
        frames.append(relabel(one.frame, tag))
        members.append(relabel(one.members, tag))
    frame = with_spine(pd.concat(frames, ignore_index=True))
    return S.World(frame=frame, members=pd.concat(members, ignore_index=True))


def test_watch_confirm_scores_the_capped_bets(tmp_path):
    from horsetrack.countries.japan.research import watch_confirm as wc

    world = watch_world()
    data_dir = tmp_path / "data"
    files = S.write_members(world.members, tmp_path / "inputs")
    registry = new_registry(tmp_path)
    spec = wc.watch_spec(
        stack=E.ensemble_spec(**{**E.V2, "members": (S.BOARD, S.FORM)}),
        points=((1.0, False),),
        k_grid=WATCH_K_GRID,
        n_min=10,
        watch_k=(1.05,),
        move_c=(0.0,),
        n_boot=30,
        seed=1066,
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        wc.freeze(registry, spec)
        result = wc.run(
            files, frame=world.frame, spec=spec, registry=registry, out_dir=data_dir / "reports"
        )

    records = [r for r in registry.records() if r.family_id == spec.family_id]
    scored = [r for r in records if r.status == "scored"]
    assert scored and all(r.params.get("day_cap") == CAP_YEN for r in scored)
    table = result.table.set_index("variant")
    for column in DESCRIPTIVE:
        assert column in table.columns, f"the run's table has no {column}"
    board = {row.option_id: row for row in legacy_rows(registry) if row.family_id == spec.family_id}
    ledger = pd.read_parquet(result.ledger)
    options = ledger["option_id"].astype(str).to_numpy()

    bound, unbound = 0, 0
    for r in (r for r in scored if r.params.get("rule") == "fixed_k"):
        cp, k = int(r.params["checkpoint"]), float(r.params["k"])
        export = S.read_export(members_dir(data_dir), str(r.params["member"]))
        rows = S.at_checkpoint(world.frame, cp, export)
        ratio = W.ratio(rows)
        assert S.closest_ratio_gap(rows, k) > 1e-9, "premise: no ratio sits on k"
        bet = ratio >= k
        want = own_summary(rows, bet, own_cap(rows, checkpoint=cp, ratio=ratio, bet=bet))
        if want["cap_tickets_dropped"]:
            bound += 1
            assert want["return_per_100"] != pytest.approx(want["return_per_100_uncapped"])
        elif want["n_bets"]:
            unbound += 1

        n = metric(r, "n_bets")
        assert n is not None and int(n.value) == want["n_bets"], r.variant
        if want["n_bets"]:
            got = metric(r, "return_per_100")
            assert got is not None and same(got.value, want["return_per_100"]), r.variant
            assert got.lo <= got.value <= got.hi, r.variant
            assert same(board[f"{r.family_id}/{r.variant}"].return_per_100, want["return_per_100"])
            assert board[f"{r.family_id}/{r.variant}"].n == want["n_bets"], r.variant
        for name in DESCRIPTIVE:
            assert same(record_field(r, name), want[name]), (r.variant, name)
            assert same(table.at[r.variant, name], want[name]), (r.variant, name)
        assert int(table.at[r.variant, "n_bets"]) == want["n_bets"], r.variant

        sub = ledger.loc[options == f"{r.family_id}/{r.variant}"]
        assert len(sub) == want["n_bets"], r.variant
        assert float(sub["paid"].sum()) == pytest.approx(want["paid"]), r.variant
    assert bound >= 2 and unbound >= 1, "premise: the heavy day binds some ks and not others"

    # a T-6 rule without a model (every runner whose share rose) is capped on the same day:
    # its bets are each day's first 300 at most, whichever of a race's runners the cut keeps
    move = next(r for r in scored if r.params.get("rule") == "crowd_move")
    point = next(r for r in scored if r.params.get("rule") == "fixed_k")
    member = str(point.params["member"]).replace("-t11", "-t{}").replace("-t6", "-t{}")
    at = {
        cp: S.at_checkpoint(
            world.frame, cp, S.read_export(members_dir(data_dir), member.format(cp))
        )
        for cp in (11, 6)
    }
    both = at[11].merge(
        at[6][["race_id", "horse_id", "ln_q_proj"]], on=["race_id", "horse_id"], suffixes=("", "_6")
    )
    rose = (both["ln_q_proj_6"] - both["ln_q_proj"]).to_numpy() > float(move.params["c"])
    per_day = pd.Series(rose).groupby(both["race_date"].astype(str).to_numpy()).sum()
    assert per_day.max() > 300, "premise: the crowd's move bets past the cap on the heavy day"
    capped = int(np.minimum(per_day.to_numpy(), 300).sum())
    assert int(metric(move, "n_bets").value) == capped
    assert int(record_field(move, "cap_tickets_dropped")) == int(rose.sum()) - capped
    assert int(record_field(move, "cap_days_bound")) == int((per_day > 300).sum())


# --------------------------------------------------------------------------- mining


def mining_frame() -> pd.DataFrame:
    parts = [C.make_frame()]
    for tag, seed in (("HA", 20661), ("HB", 20662)):
        one = D.make_frame(
            seed=seed,
            days=[HEAVY_DAY],
            features=C.FEATURES,
            checkpoints=C.CHECKPOINTS,
            races_per_meeting=MINING_HEAVY_RACES,
        )
        parts.append(relabel(one, tag))
    return with_spine(pd.concat(parts, ignore_index=True))


def test_mining_confirmation_scores_the_capped_win_bets(tmp_path):
    from horsetrack.countries.japan.research import mining

    frame = mining_frame()
    spec = C.spec("japan-mining-1066-cap")
    registry = new_registry(tmp_path)
    data_dir = tmp_path / "data"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(paths.DATA_DIR_VAR, str(data_dir))
        _forbid_holdout(mp)
        discovery = mining.discover(
            C.early(frame), spec, registry=registry, out_dir=data_dir / "reports"
        )
        assert C.survivor_set(discovery) == C.SURVIVORS  # the premise: the planted features
        family = f"{spec.family_id}-confirmation"
        registry.freeze_family(family, mining.confirmation_spec(spec, discovery, n_boot=40))
        result = mining.confirm(
            frame, spec, discovery, registry=registry, out_dir=data_dir / "reports", n_boot=40
        )

    table = result.table
    for column in DESCRIPTIVE:
        assert column in table.columns, f"the confirmation table has no {column}"
    records = {
        (str(r.params["run"]), int(r.params["checkpoint"]), float(r.params["k"])): r
        for r in registry.records()
        if r.family_id == family
    }
    bound, unbound = 0, 0
    for row in table.itertuples(index=False):
        if row.status != "scored":
            continue
        cp, k = int(row.checkpoint), float(row.k)
        preds = pd.read_parquet(members_dir(data_dir) / f"{row.member}.parquet")
        rows = C.at_checkpoint(frame, cp, preds)
        ratio = rows["p"].to_numpy(dtype=float) / np.exp(rows["ln_q_proj"].to_numpy(dtype=float))
        assert C.closest_ratio_gap(rows, k) > 1e-7, "premise: no ratio sits on k"
        bet = ratio >= k
        want = own_summary(rows, bet, own_cap(rows, checkpoint=cp, ratio=ratio, bet=bet))
        key = (str(row.run), cp, k)
        if want["cap_tickets_dropped"]:
            bound += 1
            assert want["return_per_100"] != pytest.approx(want["return_per_100_uncapped"])
        elif want["n_bets"]:
            unbound += 1

        assert int(row.n_bets) == want["n_bets"], key
        assert same(row.return_per_100, want["return_per_100"]), key
        for name in DESCRIPTIVE:
            assert same(getattr(row, name), want[name]), (key, name)

        record = records[key]
        assert record.params.get("day_cap") == CAP_YEN, key
        if want["n_bets"]:
            got = metric(record, "return_per_100")
            assert got is not None and same(got.value, want["return_per_100"]), key
            assert got.lo <= got.value <= got.hi, key
            assert int(metric(record, "n_bets").value) == want["n_bets"], key
        for name in DESCRIPTIVE:
            assert same(record_field(record, name), want[name]), (key, name)
    assert bound >= 1 and unbound >= 1, "premise: the heavy day binds some ks and not others"


# --------------------------------------------------------------------------- plans_run

# One designed field, every race the same boards (so every race buys the same tickets): the
# model's p and the Win odds of test_plans_run's settlement race, no scratch.
ODDS = {1: 6.2, 2: 9.5, 3: 12.0, 4: 2.8, 5: 15.0, 6: 30.0, 7: 7.4, 8: 25.0, 9: 48.0, 10: 60.0}
MODEL_P = {1: 0.15, 2: 0.12, 3: 0.06, 4: 0.30, 5: 0.03, 6: 0.046, 7: 0.22, 8: 0.02, 9: 0.044}
MODEL_P[10] = 0.01
BRACKETS = P.jra_draw(10)  # 7 and 8 share bracket 7, 9 and 10 bracket 8
# a "hit" race finishes 7-4-1, a "miss" race 10-8-5
HIT = [
    ("WIN", "7", 740.0, False),
    ("PLACE", "7", 210.0, False),
    ("PLACE", "4", 130.0, False),
    ("PLACE", "1", 190.0, False),
    ("QUINELLA", "4,7", 1250.0, False),
    ("BRACKET_QUINELLA", "4,7", 1180.0, False),
]
MISS = [
    ("WIN", "10", 6000.0, False),
    ("PLACE", "10", 1200.0, False),
    ("PLACE", "8", 600.0, False),
    ("PLACE", "5", 400.0, False),
    ("QUINELLA", "8,10", 20000.0, False),
    ("BRACKET_QUINELLA", "7,8", 9000.0, False),
]
BUSY_DAY, QUIET_DAY = date(2020, 2, 15), date(2020, 2, 22)  # 2020-Q1
PLAN_VENUES = ("HAN", "KYO", "NAK", "TOK")
RACES_PER_VENUE = 20
HIT_FROM_SLOT = 50  # on the busy day, the races posting 51st and later are hits


def plan_world() -> P.World:
    horses = tuple(sorted(ODDS))
    pairs = {c: 40.0 + 3 * c[0] + c[1] for c in itertools.combinations(horses, 2)}
    brackets = {}
    for a, b in itertools.combinations(horses, 2):
        key = tuple(sorted((BRACKETS[a], BRACKETS[b])))
        brackets[key] = 30.0 + 2 * key[0] + key[1]
    return P.World(
        horses=horses,
        brackets=dict(BRACKETS),
        win={ck: dict(ODDS) for ck in P.CHECKPOINTS},
        quinella={ck: dict(pairs) for ck in P.CHECKPOINTS},
        bracket={ck: dict(brackets) for ck in P.CHECKPOINTS},
        stack={ck: dict(MODEL_P) for ck in P.CHECKPOINTS},
        decoy={ck: dict(MODEL_P) for ck in P.CHECKPOINTS},
        finish=(7, 4, 1),
    )


def plan_card() -> list[tuple[str, date, str, datetime, bool]]:
    """(race_id, day, meeting_id, post, hit) in race-id order: the busy day's 80 races post in a
    shuffled order across the four venues, the quiet day's 10 races are misses."""
    slots = np.random.default_rng(1066).permutation(len(PLAN_VENUES) * RACES_PER_VENUE)
    card = []
    for i, (venue, no) in enumerate(itertools.product(PLAN_VENUES, range(1, RACES_PER_VENUE + 1))):
        slot = int(slots[i])
        post = datetime(2020, 2, 15, 0, 40, tzinfo=UTC) + timedelta(minutes=4 * slot)
        rid = f"jra:{BUSY_DAY.isoformat()}:{venue}:{no:02d}"
        card.append(
            (rid, BUSY_DAY, f"jra:{BUSY_DAY.isoformat()}:{venue}", post, slot >= HIT_FROM_SLOT)
        )
    for no in range(1, 11):
        post = datetime(2020, 2, 22, 1, 0, tzinfo=UTC) + timedelta(minutes=30 * no)
        rid = f"jra:{QUIET_DAY.isoformat()}:NAK:{no:02d}"
        card.append((rid, QUIET_DAY, f"jra:{QUIET_DAY.isoformat()}:NAK", post, False))
    return card


def plan_races(world: P.World, card) -> list:
    from horsetrack.countries.japan.research import predicted_final as pf

    races = []
    for rid, day, meeting, post, hit in card:
        races.append(
            pf.RaceInput(
                race_id=rid,
                race_date=day,
                meeting_id=meeting,
                race_class="MAIDEN",
                surface="turf",
                boards={ck: P.make_board(rid, post, ck, world, ck) for ck in P.CHECKPOINTS},
                final=P.make_board(rid, post, 0, world, 6, final=True),
                paid=P.paid_frame(rid, HIT if hit else MISS),
                brackets=dict(BRACKETS),
            )
        )
    return races


def plan_oof(card) -> pd.DataFrame:
    rows = [
        {
            "race_id": rid,
            "horse_id": f"{rid}-H{h:02d}",
            "horse_no": h,
            "member": f"{P.STACK}-t{ck}",
            "logp": math.log(p),
            "p": p,
            "member_fold": "2020-01-01",
            "member_train_end": pd.Timestamp("2019-12-02"),
        }
        for rid, *_ in card
        for ck in P.CHECKPOINTS
        for h, p in MODEL_P.items()
    ]
    frame = pd.DataFrame(rows)
    frame["horse_no"] = frame["horse_no"].astype("int64")
    frame["member_train_end"] = frame["member_train_end"].astype("datetime64[ns]")
    return frame


def hand_tickets() -> dict[tuple, set]:
    """The tickets every race buys under a few plans, from first principles: the cover is the
    model's top n by p, a Win upside every horse with p / q >= k (q the normalised 1 / odds)."""
    total = sum(1.0 / o for o in ODDS.values())
    q = {h: (1.0 / o) / total for h, o in ODDS.items()}
    upside = {h for h in MODEL_P if MODEL_P[h] / q[h] >= 1.1}
    assert upside == {2, 6, 7, 9}, "premise: the Win upside at k 1.1"
    assert min(abs(MODEL_P[h] / q[h] / 1.1 - 1.0) for h in MODEL_P) > 0.03
    ranked = sorted(MODEL_P, key=lambda h: -MODEL_P[h])
    top = {n: ranked[:n] for n in (1, 2, 4)}
    assert top[4] == [4, 7, 1, 2]
    return {
        ("WIN", 2, None): {(h,) for h in top[2]},  # 2 a race: 180 in all, never bound
        ("WIN", None, 1.1): {(h,) for h in upside},  # 4 a race: 320 on the busy day
        ("WIN", 1, 1.1): {(h,) for h in top[1]} | {(h,) for h in upside},  # 5 a race: 400
        ("PLACE", 2, None): {(h,) for h in top[2]},
        ("QUINELLA", 4, None): set(itertools.combinations(sorted(top[4]), 2)),  # 6: 480
        ("BRACKET_QUINELLA", 4, None): {
            tuple(sorted((BRACKETS[a], BRACKETS[b]))) for a, b in itertools.combinations(top[4], 2)
        },
    }


def hand_paid(pool: str, combo: tuple, hit: bool) -> float:
    text = ",".join(str(h) for h in sorted(combo))
    for p, c, dividend, _ in HIT if hit else MISS:
        if p == pool and c == text:
            return dividend
    return 0.0


def test_plans_run_scores_the_capped_tickets(tmp_path, monkeypatch):
    from horsetrack.countries.japan.research import plans_run

    monkeypatch.setenv(P.DATA_VAR, str(tmp_path / "data"))
    _forbid_holdout(monkeypatch)
    world, card = plan_world(), plan_card()
    registry = P.temp_registry(tmp_path)
    registry.freeze_family(plans_run.FAMILY, plans_run.family_spec())
    flat = P.make_nowcast(0.0, "synthetic-flat")  # mu = 0 everywhere: projected = observed
    fit = P.ordering_fit("2020Q1")
    handed: list[pd.DataFrame] = []
    result = plans_run.run_study(
        races=plan_races(world, card),
        oof_p=plan_oof(card),
        nowcast_for=lambda day: flat,
        ordering_for=lambda day: fit,
        registry=registry,
        out_dir=tmp_path / "data" / "reports",
        seed=P.SEED,
        n_boot=P.N_BOOT,
        ledger=handed.append,
    )
    rows = {
        (
            r["pool"],
            r["cover_n"],
            None if r["k"] is None else float(r["k"]),
            int(r["checkpoint_min"]),
        ): r
        for r in result.rows
        if not r["placebo"]
    }
    ledger = pd.concat(handed, ignore_index=True)
    records = {r.variant: r for r in registry.records() if r.family_id == plans_run.FAMILY}
    assert records and all(r.params.get("day_cap") == CAP_YEN for r in records.values())

    by_post = sorted(card, key=lambda race: (race[1], race[3]))  # each day by its posts
    bound = 0
    for (pool, cover_n, k), tickets in hand_tickets().items():
        per_race = len(tickets)
        kept_races, dropped, days_bound = [], 0, set()
        spent: dict[date, int] = {}
        for _, day, _, _, hit in by_post:
            if spent.get(day, 0) + per_race <= CAP_YEN // int(STAKE):
                spent[day] = spent.get(day, 0) + per_race
                kept_races.append(hit)
            else:  # the day is full: every later race of it is dropped whole
                assert spent.get(day, 0) == CAP_YEN // int(STAKE), "premise: cut on a race edge"
                dropped += per_race
                days_bound.add(day)
        each = {hit: sum(hand_paid(pool, c, hit) for c in tickets) for hit in (True, False)}
        all_hits = [race[4] for race in card]
        n_tickets = per_race * len(kept_races)
        returned = sum(each[h] for h in kept_races)
        uncapped = 100.0 * sum(each[h] for h in all_hits) / (100.0 * per_race * len(card))
        bound += dropped > 0
        for ck in P.CHECKPOINTS:
            row = rows[(pool, cover_n, k, ck)]
            where = (pool, cover_n, k, ck)
            assert row["n_tickets"] == n_tickets, where
            assert row["n_bets"] == len(kept_races), where
            assert row["staked_yen"] == pytest.approx(STAKE * n_tickets), where
            assert row["returned_yen"] == pytest.approx(returned), where
            assert row["return_per_100"] == pytest.approx(100.0 * returned / (STAKE * n_tickets))
            assert same(row["return_per_100_uncapped"], uncapped), where
            assert row["cap_tickets_dropped"] == dropped, where
            assert row["cap_days_bound"] == len(days_bound), where
            record = records[row["variant"]]
            assert same(metric(record, "return_per_100").value, row["return_per_100"]), where
            for name in DESCRIPTIVE:
                assert same(record_field(record, name), row[name]), (where, name)
            sub = ledger.loc[
                ledger["option_id"].astype(str) == f"{plans_run.FAMILY}/{row['variant']}"
            ]
            assert len(sub) == n_tickets, where
            assert float(sub["paid"].sum()) == pytest.approx(returned), where
            assert set(sub["race_date"].map(str)) <= {str(BUSY_DAY), str(QUIET_DAY)}
    assert bound >= 3, "premise: the busy day binds several plans"
