"""Ticket #1066: a race-day cap applied to a research policy's tickets. Ticket #1162 (the owner,
2026-12-05, amending D19): research scoring has no race-day cap.

Contract pinned here, module ``horsetrack.countries.japan.betting.day_cap``:

- ``CAP_YEN == 30000``, the cap of the families frozen before #1162.
- ``research_cap_yen() -> int | None`` reads ``research_day_cap_yen`` of
  ``countries/japan/config/betting.yaml`` at each call: null is None (no cap), a whole number of
  yen above 0 is itself; anything else, a missing key included, is a ValueError. The committed
  config holds null; the placer's and the bet log's limits in the same file are unchanged.
- ``apply_day_cap`` and ``cap_bets`` take ``cap_yen``: an int caps as below; None keeps every
  ticket (``cap_bets``: days_bound 0, tickets_dropped 0, no spine column needed); omitted, it is
  ``research_cap_yen()``.
- ``apply_day_cap(bets, *, cap_yen) -> DataFrame``. ``bets`` holds one row per ticket with
  (at least) the columns
  - ``race_date``: the local race day (``datetime.date``); the cap is per race day, over every
    venue of that day;
  - ``decision_utc``: the ticket's decision time, tz-aware UTC (the caller's post time known
    then, minus the checkpoint's k minutes);
  - ``venue``: the venue code (a string), ``race_no``: the race number (int);
  - ``ratio``: the rule's ratio for the ticket (higher is the stronger case), ``horse_no`` (int);
  - ``stake``: the ticket's stake in yen.
  Any other column passes through untouched. A frame missing one of the seven columns is
  refused (ValueError or KeyError), never silently left uncapped.
- Per race day it orders the tickets by decision_utc, then venue, then race_no; tickets at one
  decision time of one race by the higher ratio first, then the lower horse number (the frozen
  tie rule). It keeps tickets in that order while the day's kept stake stays within ``cap_yen``
  and drops the rest of the day.
- It returns the kept rows: a subset of ``bets``'s rows with their index labels and every column
  unchanged (the row order is not pinned). The caller counts the dropped tickets and the days
  the cap bound from the difference.
- It never ranks a day with a later race's information: which tickets of the races decided
  before time t are kept depends only on the tickets decided before t.

Every value here is synthetic.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from day_cap_support import ABSENT, KEY, research_config  # noqa: E402

UTC = timezone.utc
COLUMNS = ("race_date", "decision_utc", "venue", "race_no", "ratio", "horse_no", "stake")
DAY = date(2020, 5, 10)


def day_cap():
    # imported here so each test fails on its own while the module does not exist
    from horsetrack.countries.japan.betting import day_cap as module

    return module


# --------------------------------------------------------------------------- synthetic tickets


def post_of(day: date, venue: str, race_no: int) -> datetime:
    """Two venues interleaved: venue "09" posts before venue "06" at each race number, so neither
    the venue code nor the race number alone gives the order of the day."""
    base = datetime(day.year, day.month, day.day, 0, 50, tzinfo=UTC)
    offset = {"09": 0, "06": 5, "05": 2}[venue]
    return base + timedelta(minutes=30 * (race_no - 1) + offset)


def make_tickets(
    *,
    seed: int,
    n: int,
    day: date = DAY,
    venues: tuple[str, ...] = ("06", "09"),
    races: int = 12,
    stake: float = 100.0,
    k: int = 6,
    start_label: int = 5000,
) -> pd.DataFrame:
    """`n` tickets on distinct (venue, race, horse) of one day, in a shuffled row order with a
    non-default index; ratios drawn on a coarse grid so equal ratios occur within a race."""
    rng = np.random.default_rng(seed)
    slots = [(v, r, h) for v in venues for r in range(1, races + 1) for h in range(1, 19)]
    assert n <= len(slots), "more tickets than (venue, race, horse) slots"
    pick = rng.choice(len(slots), size=n, replace=False)
    rows = []
    for i in pick:
        venue, race_no, horse = slots[int(i)]
        rows.append(
            {
                "race_date": day,
                "decision_utc": pd.Timestamp(post_of(day, venue, race_no) - timedelta(minutes=k)),
                "venue": venue,
                "race_no": race_no,
                "ratio": float(rng.choice([1.05, 1.1, 1.2, 1.35, 1.5, 2.0, 3.0])),
                "horse_no": horse,
                "stake": float(stake),
                "race_id": f"jra:{day.isoformat()}:{venue}:{race_no:02d}",
                "payout": float(rng.choice([0.0, 0.0, 0.0, 350.0, 1200.0])),
            }
        )
    frame = pd.DataFrame(rows)
    frame["decision_utc"] = pd.to_datetime(frame["decision_utc"], utc=True)
    frame.index = pd.Index(start_label + rng.permutation(n), name="ticket")
    return frame


def own_order(bets: pd.DataFrame) -> list:
    """The tickets' index labels in the cap's order, from first principles."""
    keyed = sorted(
        bets.index,
        key=lambda i: (
            bets.at[i, "race_date"],
            bets.at[i, "decision_utc"],
            str(bets.at[i, "venue"]),
            int(bets.at[i, "race_no"]),
            -float(bets.at[i, "ratio"]),
            int(bets.at[i, "horse_no"]),
        ),
    )
    return keyed


def own_kept(bets: pd.DataFrame, cap_yen: float = 30000.0) -> set:
    """Each day's tickets in order while the day's stake stays within the cap."""
    kept, spent = set(), {}
    for i in own_order(bets):
        day = bets.at[i, "race_date"]
        stake = float(bets.at[i, "stake"])
        if spent.get(day, 0.0) + stake <= cap_yen + 1e-9:
            spent[day] = spent.get(day, 0.0) + stake
            kept.add(i)
        else:
            spent[day] = float("inf")  # the day is closed: nothing after the cap is kept
    return kept


def cap(bets: pd.DataFrame, cap_yen: int = 30000) -> pd.DataFrame:
    out = day_cap().apply_day_cap(bets, cap_yen=cap_yen)
    assert isinstance(out, pd.DataFrame)
    assert set(out.index) <= set(bets.index), "the kept rows are rows of the input"
    assert out.index.is_unique
    for column in bets.columns:
        assert column in out.columns, f"{column} did not pass through"
    if len(out):
        same = bets.loc[out.index, list(bets.columns)]
        pd.testing.assert_frame_equal(
            out[list(bets.columns)].sort_index(), same.sort_index(), check_dtype=False
        )
    return out


# --------------------------------------------------------------------------- the cap


def test_301_tickets_across_two_venues_keep_the_first_300_by_decision_time():
    cases = [
        # (seed, tickets, stake, cap_yen, tickets kept)
        (1, 301, 100.0, 30_000, 300),
        (2, 301, 100.0, 30_000, 300),
        (3, 301, 100.0, 30_000, 300),
        (4, 420, 100.0, 30_000, 300),
        (5, 300, 100.0, 30_000, 300),  # exactly at the cap: nothing dropped
        (6, 120, 100.0, 30_000, 120),
        (7, 301, 200.0, 30_000, 150),  # the cap is in yen, not tickets
        (8, 301, 100.0, 10_000, 100),
        (9, 250, 1000.0, 30_000, 30),
    ]
    discriminating = 0
    for seed, n, stake, cap_yen, n_kept in cases:
        bets = make_tickets(seed=seed, n=n, stake=stake)
        out = cap(bets, cap_yen=cap_yen)
        expected = own_kept(bets, float(cap_yen))
        assert len(expected) == n_kept, (seed, "the reference's own count")
        assert set(out.index) == expected, (seed, n, stake, cap_yen)
        assert float(out["stake"].sum()) <= cap_yen + 1e-9
        if n == 301 and stake == 100.0 and cap_yen == 30_000:
            dropped = set(bets.index) - set(out.index)
            assert dropped == {own_order(bets)[-1]}, (seed, "the last ticket by decision time")
        # the fixture tells the decision-time order from the venue code and the race-id order
        by_venue = bets.sort_values(["venue", "race_no", "horse_no"]).index[:n_kept]
        by_race_id = bets.sort_values(["race_id", "horse_no"]).index[:n_kept]
        if n_kept < n:
            discriminating += set(by_venue) != expected and set(by_race_id) != expected
    assert discriminating >= 5, "the cases must tell the decision time from the venue order"

    # no tickets: nothing kept, nothing raised
    empty = make_tickets(seed=10, n=1).iloc[0:0]
    assert len(cap(empty)) == 0


def test_the_cap_is_per_race_day_over_every_venue():
    day1, day2 = date(2020, 5, 9), date(2020, 5, 10)
    # two days of 250 tickets: 500 in all, each day within the cap, nothing dropped
    calm = pd.concat(
        [
            make_tickets(seed=21, n=250, day=day1, start_label=0),
            make_tickets(seed=22, n=250, day=day2, start_label=1000),
        ]
    )
    assert set(cap(calm).index) == set(calm.index)

    # three venues on one day, 330 tickets: 300 kept over all venues, not 300 per venue
    busy = make_tickets(seed=23, n=330, day=day1, venues=("05", "06", "09"), start_label=0)
    assert busy.groupby("venue").size().max() < 300, "no venue reaches the cap alone"
    out = cap(busy)
    assert set(out.index) == own_kept(busy) and len(out) == 300

    # two busy days: each keeps its own first 300
    both = pd.concat([busy, make_tickets(seed=24, n=360, day=day2, start_label=2000)])
    out = cap(both)
    assert set(out.index) == own_kept(both)
    assert out.groupby("race_date").size().to_dict() == {day1: 300, day2: 300}


def test_ties_break_by_ratio_then_horse_number():
    post = datetime(2020, 5, 10, 3, 0, tzinfo=UTC)
    cases = [
        # (ratio by horse number, cap in tickets, horse numbers kept)
        ({1: 1.2, 2: 1.5, 3: 1.1, 4: 1.5, 5: 2.0, 6: 1.3}, 3, {5, 2, 4}),
        ({1: 1.2, 2: 1.5, 3: 1.1, 4: 1.5, 5: 2.0, 6: 1.3}, 2, {5, 2}),
        ({3: 1.4, 7: 1.4, 9: 1.4, 11: 1.4}, 2, {3, 7}),
        ({12: 1.4, 2: 1.1, 8: 1.4, 5: 1.4}, 2, {5, 8}),
        ({1: 1.05, 2: 1.06, 3: 1.07, 4: 1.08, 5: 1.09}, 4, {2, 3, 4, 5}),
        ({10: 3.0, 4: 1.2, 6: 1.2, 1: 1.1}, 3, {10, 4, 6}),
    ]
    for ratios, n_cap, want in cases:
        horses = list(ratios)
        bets = pd.DataFrame(
            {
                "race_date": [DAY] * len(horses),
                "decision_utc": pd.to_datetime([post - timedelta(minutes=6)] * len(horses)),
                "venue": ["06"] * len(horses),
                "race_no": [7] * len(horses),
                "ratio": [ratios[h] for h in horses],
                "horse_no": horses,
                "stake": [100.0] * len(horses),
            },
            index=pd.Index([f"t{h}" for h in horses]),
        )
        # an earlier race at another venue with low ratios is kept first, whatever its ratio
        early = pd.DataFrame(
            {
                "race_date": [DAY, DAY],
                "decision_utc": pd.to_datetime([post - timedelta(minutes=16)] * 2),
                "venue": ["09", "09"],
                "race_no": [6, 6],
                "ratio": [1.01, 1.02],
                "horse_no": [17, 18],
                "stake": [100.0, 100.0],
            },
            index=pd.Index(["e17", "e18"]),
        )
        both = pd.concat([bets, early]).sample(frac=1.0, random_state=n_cap)
        both["decision_utc"] = pd.to_datetime(both["decision_utc"], utc=True)
        out = cap(both, cap_yen=100 * (n_cap + 2))
        assert set(out.index) == {"e17", "e18"} | {f"t{h}" for h in want}, (ratios, n_cap)

    # at one decision time across venues, equal ratios and horse numbers: the lower venue code
    same = pd.DataFrame(
        {
            "race_date": [DAY, DAY],
            "decision_utc": pd.to_datetime([post, post], utc=True),
            "venue": ["09", "05"],
            "race_no": [3, 11],
            "ratio": [1.3, 1.3],
            "horse_no": [4, 4],
            "stake": [100.0, 100.0],
        },
        index=pd.Index(["v09", "v05"]),
    )
    assert set(cap(same, cap_yen=100).index) == {"v05"}


def test_the_cap_never_reads_a_later_race():
    # 1. Prefix consistency: the kept tickets decided before t are the tickets kept when only
    # the tickets decided before t exist, for every t, binding or not.
    bound_somewhere = 0
    for seed in (31, 32, 33):
        bets = make_tickets(seed=seed, n=400)
        full = set(cap(bets).index)
        times = sorted(bets["decision_utc"].unique())
        for t in times[1::2] + [times[-1] + pd.Timedelta(minutes=1)]:
            before = bets.loc[bets["decision_utc"] < t]
            if before.empty:
                continue
            alone = set(cap(before).index)
            assert {i for i in full if i in before.index} == alone, (seed, t)
            bound_somewhere += len(alone) < len(before)
    assert bound_somewhere > 0, "the cap binds in some prefix"

    # 2. Rewriting every later race (higher ratios, more tickets, fewer tickets) changes nothing
    # about the earlier races, and no later ticket is kept once the cap closed the day.
    bets = make_tickets(seed=34, n=400)
    order = own_order(bets)
    last_kept = order[299]
    t_cut = bets.at[last_kept, "decision_utc"]
    later = bets["decision_utc"] > t_cut
    assert later.any() and (bets.loc[~later].shape[0] >= 300), "the cap binds inside the day"
    base = cap(bets)
    early_kept = {i for i in base.index if not later.loc[i]}
    assert not any(later.loc[i] for i in base.index), "nothing after the cap is kept"

    rng = np.random.default_rng(35)
    louder = bets.copy()
    louder.loc[later, "ratio"] = 50.0  # every later ticket the strongest of the day
    extra = make_tickets(seed=36, n=150, start_label=90_000)
    extra = extra.loc[extra["decision_utc"] > t_cut]
    assert len(extra) > 0
    fewer = bets.drop(index=bets.index[later.to_numpy()][rng.random(int(later.sum())) < 0.5])
    for variant in (louder, pd.concat([bets, extra]), pd.concat([louder, extra]), fewer):
        out = cap(variant)
        assert {i for i in out.index if i in bets.index and not later.loc[i]} == early_kept
        assert all(variant.at[i, "decision_utc"] <= t_cut for i in out.index)

    # 3. Earlier races are never displaced by a later race, whatever its ratio or race number:
    # a single later race of 18 tickets at ratio 99, venue "00", race 1.
    late = pd.DataFrame(
        {
            "race_date": [DAY] * 18,
            "decision_utc": pd.to_datetime(
                [bets["decision_utc"].max() + pd.Timedelta(minutes=30)] * 18, utc=True
            ),
            "venue": ["00"] * 18,
            "race_no": [1] * 18,
            "ratio": [99.0] * 18,
            "horse_no": list(range(1, 19)),
            "stake": [100.0] * 18,
        },
        index=pd.Index([f"late{h}" for h in range(1, 19)]),
    )
    out = cap(pd.concat([bets, late]))
    assert set(out.index) == set(base.index)


@pytest.mark.parametrize("missing", COLUMNS)
def test_a_frame_without_an_ordering_column_is_refused(missing):
    bets = make_tickets(seed=41, n=320).drop(columns=[missing])
    with pytest.raises((ValueError, KeyError)):
        day_cap().apply_day_cap(bets, cap_yen=30_000)


# --------------------------------------------------------------------------- #1162: no research cap

BETTING_YAML = (
    Path(__file__).resolve().parents[4]
    / "src" / "horsetrack" / "countries" / "japan" / "config" / "betting.yaml"
)  # fmt: skip


def spined(bets: pd.DataFrame, k: int = 6) -> pd.DataFrame:
    """The tickets as a harness frame holds them: the post time, no decision time or ratio."""
    out = bets.assign(post_utc=bets["decision_utc"] + pd.Timedelta(minutes=k))
    return out.drop(columns=["decision_utc", "ratio"])


def capped_by_policy(bets: pd.DataFrame, **kwargs):
    """`cap_bets` on the tickets' spine, their ratios beside them."""
    return day_cap().cap_bets(
        spined(bets), checkpoint=6, ratio=bets["ratio"].to_numpy(dtype=float), **kwargs
    )


def test_the_committed_config_sets_no_research_cap_and_leaves_the_placers_limits():
    from horsetrack.countries.japan.bets.log import Limits, load_limits
    from horsetrack.countries.japan.bets.pat import load_placer_limits

    raw = yaml.safe_load(BETTING_YAML.read_text(encoding="utf-8"))
    assert KEY in raw and raw[KEY] is None, "betting.yaml: research_day_cap_yen: null"
    assert day_cap().research_cap_yen() is None
    assert day_cap().CAP_YEN == 30_000, "the cap of the families frozen before the amendment"

    assert load_limits() == Limits(
        day_cap_yen=None, flat_stake_yen=None, min_stake_yen=100, max_stake_yen=10_000
    )
    placer = load_placer_limits()
    assert (
        placer.day_cap_yen,
        placer.flat_stake_yen,
        placer.min_stake_yen,
        placer.max_stake_yen,
        placer.test_stake_yen,
        placer.max_tests_per_day,
        placer.close_s,
        placer.margin_s,
        tuple(placer.whitelist),
    ) == (None, None, 100, 10_000, 100, 6, 60, 20, ())


def test_research_cap_yen_reads_betting_yaml_at_each_call(tmp_path):
    from horsetrack.countries.japan.bets.log import Limits, load_limits
    from horsetrack.countries.japan.bets.pat import load_placer_limits

    for i, value in enumerate((None, 1, 5000, 30_000, 45_000, None)):
        with research_config(tmp_path / f"good{i}", value):
            got = day_cap().research_cap_yen()
            assert got == value and type(got) is type(value), (value, got)
            # a research cap, whatever its value, is not the owner's played limit
            assert load_limits() == Limits(
                day_cap_yen=None, flat_stake_yen=None, min_stake_yen=100, max_stake_yen=10_000
            ), value
            placer = load_placer_limits()
            assert (
                placer.day_cap_yen,
                placer.flat_stake_yen,
                placer.min_stake_yen,
                placer.max_stake_yen,
            ) == (None, None, 100, 10_000), value
    for i, value in enumerate((0, -5000, 1500.5, "30000", "none", True, False, [], ABSENT)):
        with research_config(tmp_path / f"bad{i}", value), pytest.raises(ValueError):
            day_cap().research_cap_yen()


def test_a_null_cap_keeps_every_bet(tmp_path):
    two_days = pd.concat(
        [
            make_tickets(seed=51, n=330, day=date(2020, 5, 9), start_label=0),
            make_tickets(seed=52, n=360, day=date(2020, 5, 10), start_label=1000),
        ]
    )
    cases = [
        make_tickets(seed=53, n=301),
        make_tickets(seed=54, n=420, venues=("05", "06", "09")),
        make_tickets(seed=55, n=250, stake=1000.0),  # 250,000 yen on a day
        make_tickets(seed=56, n=12),
        two_days,
    ]
    assert max(c.groupby("race_date")["stake"].sum().max() for c in cases) > 200_000, "premise"
    for bets in cases:
        for kwargs in ({"cap_yen": None}, {}):  # explicit, and the committed config's null
            out = day_cap().apply_day_cap(bets, **kwargs)
            assert list(out.index) == list(bets.index), kwargs
            pd.testing.assert_frame_equal(out, bets)

            got = capped_by_policy(bets, **kwargs)
            assert (got.days_bound, got.tickets_dropped) == (0, 0), kwargs
            pd.testing.assert_frame_equal(got.bets, spined(bets))

            # nothing to order the day by is needed without a cap: no spine, or a null in it
            bare = bets[["race_date", "stake", "horse_no"]]
            holed = spined(bets)
            holed.loc[holed.index[:3], "post_utc"] = pd.NaT
            for frame in (bare, holed):
                got = day_cap().cap_bets(frame, checkpoint=6, ratio=np.ones(len(frame)), **kwargs)
                assert (got.days_bound, got.tickets_dropped) == (0, 0), kwargs
                pd.testing.assert_frame_equal(got.bets, frame)


def test_an_omitted_cap_is_the_configs_and_a_given_one_overrides_it(tmp_path):
    bets = make_tickets(seed=57, n=420)
    for i, configured in enumerate((5000, 12_000, 30_000, None)):
        with research_config(tmp_path / f"c{i}", configured):
            for kwargs, yen in (
                ({}, configured),
                ({"cap_yen": 30_000}, 30_000),
                ({"cap_yen": 8000}, 8000),
                ({"cap_yen": None}, None),
            ):
                want = set(bets.index) if yen is None else own_kept(bets, float(yen))
                assert len(want) == (len(bets) if yen is None else yen // 100), "premise"
                where = (configured, kwargs)
                assert set(day_cap().apply_day_cap(bets, **kwargs).index) == want, where
                got = capped_by_policy(bets, **kwargs)
                assert set(got.bets.index) == want, where
                assert got.tickets_dropped == len(bets) - len(want), where
                assert got.days_bound == (1 if len(want) < len(bets) else 0), where
