"""Ticket #824: same-day crowd state, the same-day member `same_day_v1` (epic #790).

Contract pinned here (the coder implements what these tests call), in
``horsetrack.countries.japan.research.same_day_mining``:

``same_day_features(day_results, card, *, race_id, t) -> pd.DataFrame``

- ``card``: the race day's card, one row per declared runner of every race of the day (known from
  00:00 JST): race_id, race_date, venue, surface, distance_m, race_no, post_utc (tz-aware UTC),
  horse_no, horse_id, jockey_id, draw, is_scratched.
- ``day_results``: the store's result columns for the day's races, one row per runner of each race
  whose result rows exist: race_id, horse_no, finish_pos (1 the winner), win_odds (the final Win
  price), win_fav_rank (1 the final favourite), running_positions (list, the first entry the
  first corner) and result_published_utc (the logged result time; null where none was logged).
  It may hold rows of races not yet published at t, the target race's own included.
- ``t``: the decision time, a tz-aware UTC timestamp before the target's post.
- As-of rule (config/availability.yaml: results at post + 30 min): a race's result is readable at
  t when its availability time is at or before t; the availability time is its logged
  result_published_utc where present, else its post_utc + 30 min. A logged time governs in both
  directions: earlier than post + 30 (read sooner) and later (read later). Nothing of a race not
  readable at t is read. The tests never put an availability time exactly at t.
- Output: one row per runner of ``race_id`` on the card (race_id, horse_no, horse_id), with
  ``same_day_races_n`` (the number of the day's races readable at t) and every name of
  ``FEATURE_COLUMNS``, which include:
  - ``fav_wins_today``: the readable races won by their final favourite (win_fav_rank 1, also the
    lowest win_odds in every fixture here);
  - ``fav_win_rate_today``: fav_wins_today / same_day_races_n;
  - ``fav_ae_today``: fav_wins_today / the sum over the readable races of the favourite's crowd
    chance q_fav = (1 / O_fav) / sum over the race's runners of (1 / O), O the final Win price;
  - ``jockey_wins_today``: the readable races won by this runner's jockey (from the card of the
    winner's race), 0 when the day has readable races and none was the jockey's.
  On a day with no readable race (the first race, or any race before the first result is
  published) ``same_day_races_n`` is 0 and every other feature column is NaN: no zeros invented.
- The family (``research/mining.py``): ``FAMILY == "japan-mining-same-day-v1"``,
  ``MEMBER == "same_day_v1"``, ``mining_spec(**overrides)`` (ticket 824, features
  FEATURE_COLUMNS, checkpoints (11, 6), discovery_end 2019-12-31), ``confirm(frame, spec,
  discovery, *, registry, out_dir, n_boot)`` naming the members ``same_day_v1-t<k>`` and
  ``same_day_v1-placebo-t<k>``, and ``horsetrack japan mining same-day discover|freeze|confirm``.

Every value is made up (D21); the data directory is a temp directory.
"""

from __future__ import annotations  # noqa: I001 (mining_confirm_support sorts as third-party)

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

import mining_confirm_support as C
from horsetrack.core import paths
from horsetrack.core.eval import holdout as holdout_module
from horsetrack.core.eval.folds import load_country_scheme, walk_forward
from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.models import stacking
from horsetrack.countries.japan.research import mining

FAMILY = "japan-mining-same-day-v1"
MEMBERS = {
    ("real", 11): "same_day_v1-t11",
    ("real", 6): "same_day_v1-t6",
    ("placebo", 11): "same_day_v1-placebo-t11",
    ("placebo", 6): "same_day_v1-placebo-t6",
}
PINNED = ("fav_wins_today", "fav_win_rate_today", "fav_ae_today", "jockey_wins_today")
UTC_NS = "datetime64[ns, UTC]"
DAY = date(2019, 6, 1)


def _module():
    from horsetrack.countries.japan.research import same_day_mining

    return same_day_mining


def at(hhmm: str, day: date = DAY) -> pd.Timestamp:
    return pd.Timestamp(f"{day.isoformat()} {hhmm}", tz="UTC")


# --------------------------------------------------------------------------- synthetic days


def frames(races: dict, *, day: date = DAY, logged: dict | None = None):
    """(day_results, card) from {race_id: (post, {horse: (odds, jockey)}, winner)}.

    A race with winner None is on the card only. `logged` maps race_id to its logged result time.
    """
    logged = logged or {}
    card, results = [], []
    for race_no, (race, (post, horses, winner)) in enumerate(races.items(), start=1):
        order = sorted(horses, key=lambda h: horses[h][0])  # fav rank by final odds
        rest = iter(range(2, len(horses) + 1))
        for draw, (h, (odds, jockey)) in enumerate(sorted(horses.items()), start=1):
            card.append(
                {
                    "race_id": race,
                    "race_date": day,
                    "venue": "05",
                    "surface": "turf",
                    "distance_m": 1600,
                    "race_no": race_no,
                    "post_utc": post,
                    "horse_no": h,
                    "horse_id": f"{race}-H{h}",
                    "jockey_id": jockey,
                    "draw": draw,
                    "is_scratched": False,
                }
            )
            if winner is None:
                continue
            results.append(
                {
                    "race_id": race,
                    "horse_no": h,
                    "finish_pos": 1 if h == winner else next(rest),
                    "win_odds": float(odds),
                    "win_fav_rank": order.index(h) + 1,
                    "running_positions": [draw, draw],
                    "result_published_utc": logged.get(race),
                }
            )
    card_frame = pd.DataFrame(card).astype(
        {"horse_no": "int64", "race_no": "int64", "draw": "int64", "post_utc": UTC_NS}
    )
    res = pd.DataFrame(results)
    if res.empty:
        res = pd.DataFrame(
            columns=[
                "race_id",
                "horse_no",
                "finish_pos",
                "win_odds",
                "win_fav_rank",
                "running_positions",
                "result_published_utc",
            ]
        )
    res = res.astype(
        {
            "horse_no": "int64",
            "finish_pos": "int64",
            "win_odds": "float64",
            "win_fav_rank": "int64",
            "result_published_utc": UTC_NS,
        }
    )
    return res, card_frame


# The hand day: posts every 30-35 min; with no logged time a race is readable at post + 30 min:
# R01 01:30, R02 02:00, R03 02:35, R04 03:10, R05 03:45, R06 04:20 (UTC).
# Favourites' crowd chances q_fav = (1/O_fav) / sum(1/O):
#   R01 {2.0, 4.0, 6.0, 12.0}: 0.5 / (0.5 + 0.25 + 0.1667 + 0.0833 = 1.0)       = 0.5     fav WON
#   R02 {5.0, 2.5, 5.5, 10.0}: 0.4 / (0.2 + 0.4 + 0.181818 + 0.1 = 0.881818)    = 0.453608 fav LOST
#   R03 {1.6, 4.0, 8.0}:       0.625 / (0.625 + 0.25 + 0.125 = 1.0)              = 0.625   fav WON
#   R04 {3.0, 2.0, 6.0, 12.0}: 0.5 / (0.3333 + 0.5 + 0.1667 + 0.0833 = 1.083333) = 0.461538 fav WON
#   R05 {2.2, 3.0, 7.0, 9.0}:  0.454545 / 1.041847                              = 0.436288 fav LOST
# Winners' jockeys: R01 J-A, R02 J-C, R03 J-A, R04 J-B, R05 J-E (R06's own result: J-E's horse).
HAND = {
    "R01": (at("01:00"), {1: (2.0, "J-A"), 2: (4.0, "J-B"), 3: (6.0, "J-C"), 4: (12.0, "J-D")}, 1),
    "R02": (at("01:30"), {1: (5.0, "J-B"), 2: (2.5, "J-A"), 3: (5.5, "J-C"), 4: (10.0, "J-D")}, 3),
    "R03": (at("02:05"), {1: (1.6, "J-A"), 2: (4.0, "J-C"), 3: (8.0, "J-D")}, 1),
    "R04": (at("02:40"), {1: (3.0, "J-A"), 2: (2.0, "J-B"), 3: (6.0, "J-C"), 4: (12.0, "J-D")}, 2),
    "R05": (at("03:15"), {1: (2.2, "J-A"), 2: (3.0, "J-B"), 3: (7.0, "J-C"), 4: (9.0, "J-E")}, 4),
    "R06": (at("03:50"), {1: (1.5, "J-E"), 2: (5.0, "J-A"), 3: (6.0, "J-B"), 4: (9.0, "J-D")}, 1),
}


def features(day_results, card, race_id, t) -> pd.DataFrame:
    got = _module().same_day_features(day_results, card, race_id=race_id, t=t)
    assert isinstance(got, pd.DataFrame)
    return got


def by_horse(got: pd.DataFrame) -> pd.DataFrame:
    keys = [int(h) for h in got["horse_no"]]
    assert len(keys) == len(set(keys)), "one row per runner"
    return got.assign(horse_no=keys).set_index("horse_no")


def f(x) -> float:
    return float("nan") if x is None or pd.isna(x) else float(x)


def assert_rows(got: pd.DataFrame, race: str, card: pd.DataFrame) -> pd.DataFrame:
    """One row per card runner of `race`, keyed race_id, horse_no, horse_id."""
    rows = by_horse(got)
    runners = card.loc[card["race_id"] == race]
    assert set(rows.index) == {int(h) for h in runners["horse_no"]}
    for h, hid in zip(runners["horse_no"], runners["horse_id"], strict=True):
        assert str(rows.loc[int(h), "race_id"]) == race
        assert str(rows.loc[int(h), "horse_id"]) == hid
    return rows


def same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    a = a.sort_values("horse_no").reset_index(drop=True)
    b = b.sort_values("horse_no").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_like=True)


# --------------------------------------------------------------------------- DoD 1: as-of


def test_only_results_published_by_t_are_read():
    # Logged result times: R02 at 01:45 (before its post + 30 = 02:00, so read sooner); R03 at
    # 02:50 (after its post + 30 = 02:35, so read later). R01 has none: post + 30 = 01:30.
    logged = {"R02": at("01:45"), "R03": at("02:50")}
    results, card = frames(HAND, logged=logged)
    cases = {
        # t: (readable races, fav wins, J-A's wins for R06's horse 2)
        # 01:50: R01 (01:30) and R02 (logged 01:45; its post + 30 is 02:00, after t)
        at("01:50"): (2, 1, 1),
        # 02:40: R03's post + 30 (02:35) has passed but its logged 02:50 has not: R01, R02 only;
        # J-A's R03 win is not yet read
        at("02:40"): (2, 1, 1),
        # 02:55: R03 too (logged 02:50); R04 (03:10) not yet
        at("02:55"): (3, 2, 2),
    }
    for t, (n, wins, ja) in cases.items():
        rows = assert_rows(features(results, card, "R06", t), "R06", card)
        assert (rows["same_day_races_n"].astype(int) == n).all(), t
        assert (rows["fav_wins_today"].astype(float) == wins).all(), t
        assert f(rows.loc[1, "fav_win_rate_today"]) == pytest.approx(wins / n), t
        assert f(rows.loc[2, "jockey_wins_today"]) == ja, t

    # Results not readable at t are not read: replacing every unreadable race's rows by garbage
    # (winners moved to the longest price, odds reversed, the target's own result included), or
    # dropping them, leaves every output column unchanged. 02:40 also holds R03 (post + 30 passed,
    # logged time not).
    t = at("02:40")
    readable = {"R01", "R02"}
    garbage = results.copy()
    late = ~garbage["race_id"].isin(readable)
    garbage.loc[late, "win_odds"] = 50.0 / garbage.loc[late, "win_odds"]
    garbage.loc[late, "finish_pos"] = garbage.loc[late, "win_fav_rank"]
    dropped = results.loc[results["race_id"].isin(readable)].reset_index(drop=True)
    want = features(results, card, "R06", t)
    same(features(garbage, card, "R06", t), want)
    same(features(dropped, card, "R06", t), want)
    # The same day with no logged times: R03 is readable at 02:40 (post + 30 = 02:35).
    unlogged, _ = frames(HAND)
    rows = by_horse(features(unlogged, card, "R06", t))
    assert (rows["same_day_races_n"].astype(int) == 3).all()
    assert f(rows.loc[2, "jockey_wins_today"]) == 2  # J-A: R01 and R03


# --------------------------------------------------------------------------- DoD 2: hand values


def test_favourites_record_today_matches_hand_values():
    results, card = frames(HAND)
    # (target, t): (readable races, fav wins, fav q sum, {horse: jockey wins})
    cases = {
        # R03 at T-11 (01:54): R01 only (R02 at 02:00). 1 win / q 0.5. R03: J-A 1, J-C 0, J-D 0.
        ("R03", at("01:54")): (1, 1, 0.5, {1: 1, 2: 0, 3: 0}),
        # R05 at T-11 (03:04): R01-R03 (R04 at 03:10). Fav wins R01, R03 = 2;
        # q sum 0.5 + 0.453608 + 0.625 = 1.578608, A/E 2 / 1.578608 = 1.266939.
        # R05: J-A 2 (R01, R03), J-B 0 (its R04 win not yet read), J-C 1 (R02), J-E 0.
        ("R05", at("03:04")): (3, 2, 1.578608, {1: 2, 2: 0, 3: 1, 4: 0}),
        # R05 at T-6 (03:09): still R01-R03.
        ("R05", at("03:09")): (3, 2, 1.578608, {1: 2, 2: 0, 3: 1, 4: 0}),
        # R06 at T-11 (03:39): R01-R04 (R05 at 03:45). 3 wins / (1.578608 + 0.461538 = 2.040146)
        # = 1.470482. R06: J-E 0 (R05 not read), J-A 2, J-B 1 (R04), J-D 0.
        ("R06", at("03:39")): (4, 3, 2.040146, {1: 0, 2: 2, 3: 1, 4: 0}),
        # R06 at T-4 (03:46): R01-R05; R05's favourite lost. 3 / (2.040146 + 0.436288 = 2.476434)
        # = 1.211419. J-E 1 (R05).
        ("R06", at("03:46")): (5, 3, 2.476434, {1: 1, 2: 2, 3: 1, 4: 0}),
    }
    module = _module()
    assert set(PINNED) <= set(module.FEATURE_COLUMNS)
    for (race, t), (n, wins, q_sum, jockey) in cases.items():
        got = features(results, card, race, t)
        rows = assert_rows(got, race, card)
        missing = [c for c in ("same_day_races_n", *module.FEATURE_COLUMNS) if c not in got]
        assert not missing, missing
        for h, row in rows.iterrows():
            key = (race, t, h)
            assert int(row["same_day_races_n"]) == n, key
            assert f(row["fav_wins_today"]) == wins, key
            assert f(row["fav_win_rate_today"]) == pytest.approx(wins / n, abs=1e-9), key
            assert f(row["fav_ae_today"]) == pytest.approx(wins / q_sum, abs=1e-5), key
            assert f(row["jockey_wins_today"]) == jockey[h], key


# A broad check over random days: the same quantities from first principles, every race of the
# day at three decision times, logged result times early, late or absent.


def _random_day(seed: int, day: date, n_races: int = 12):
    rng = np.random.default_rng(seed)
    jockeys = [f"J{j:02d}" for j in range(10)]
    post = pd.Timestamp(f"{day.isoformat()} 01:00", tz="UTC")
    races, logged = {}, {}
    for r in range(n_races):
        race = f"{day:%Y%m%d}-R{r + 1:02d}"
        n = int(rng.integers(5, 10))
        q = np.exp(rng.normal(0.0, 1.0, n))
        q = q / q.sum()
        odds = np.maximum(np.round(0.8 / q, 1), 1.1)
        order = np.argsort(odds, kind="stable")
        for i in range(1, n):  # distinct prices: no tie for favourite
            odds[order[i]] = max(odds[order[i]], round(odds[order[i - 1]] + 0.1, 1))
        riders = rng.choice(jockeys, size=n, replace=False)
        winner = int(rng.choice(n, p=q)) + 1
        horses = {h + 1: (float(odds[h]), str(riders[h])) for h in range(n)}
        races[race] = (post, horses, winner)
        kind = rng.integers(0, 3)
        if kind == 1:  # logged before post + 30
            logged[race] = post + pd.Timedelta(minutes=int(rng.integers(8, 25)), seconds=7)
        elif kind == 2:  # logged after post + 30
            logged[race] = post + pd.Timedelta(minutes=int(rng.integers(35, 75)), seconds=7)
        post = post + pd.Timedelta(minutes=int(rng.integers(28, 41)))
    return races, logged


def _reference(races: dict, logged: dict, target: str, t: pd.Timestamp):
    """(readable races, fav wins, fav q sum, {jockey: wins}) from first principles."""
    n = wins = 0
    q_sum = 0.0
    jockey_wins: dict[str, int] = {}
    for race, (post, horses, winner) in races.items():
        avail = logged.get(race, post + pd.Timedelta(minutes=30))
        if race == target or avail > t:
            continue
        n += 1
        inv = {h: 1.0 / o for h, (o, _) in horses.items()}
        fav = min(horses, key=lambda h: horses[h][0])
        q_sum += inv[fav] / sum(inv.values())
        wins += int(fav == winner)
        jockey = horses[winner][1]
        jockey_wins[jockey] = jockey_wins.get(jockey, 0) + 1
    return n, wins, q_sum, jockey_wins


def test_favourites_and_jockey_features_match_a_reference_over_random_days():
    checked = set()
    for seed, day in ((824, date(2019, 6, 2)), (4242, date(2018, 9, 9))):
        races, logged = _random_day(seed, day)
        results, card = frames(races, day=day, logged=logged)
        for race, (post, horses, _) in races.items():
            for k in (11, 6, 1):
                t = post - pd.Timedelta(minutes=k, seconds=20)
                n, wins, q_sum, jw = _reference(races, logged, race, t)
                rows = assert_rows(features(results, card, race, t), race, card)
                checked.add((n > 0, wins))
                for h, row in rows.iterrows():
                    key = (race, k, h)
                    assert int(row["same_day_races_n"]) == n, key
                    if n == 0:
                        assert all(math.isnan(f(row[c])) for c in PINNED), key
                        continue
                    assert f(row["fav_wins_today"]) == wins, key
                    assert f(row["fav_win_rate_today"]) == pytest.approx(wins / n), key
                    assert f(row["fav_ae_today"]) == pytest.approx(wins / q_sum, rel=1e-9), key
                    assert f(row["jockey_wins_today"]) == jw.get(horses[h][1], 0), key
    # Premise: the days hold empty and non-empty states and several favourite records.
    assert (False, 0) in checked and len({w for ok, w in checked if ok}) >= 3


# --------------------------------------------------------------------------- an empty day


def test_the_first_race_of_a_day_has_no_same_day_features():
    module = _module()
    results, card = frames(HAND)
    names = [c for c in module.FEATURE_COLUMNS if c != "same_day_races_n"]
    assert set(PINNED) <= set(names)
    empty = results.iloc[0:0]
    cases = (
        ("R01", at("00:49"), results),  # the first race at T-11: nothing has run
        ("R01", at("00:49"), empty),  # and with no result rows at all
        ("R02", at("01:19"), results),  # R01 has run (01:00) but is read only from 01:30
        ("R03", at("01:25"), results),  # still before the first result's availability
    )
    for race, t, day_results in cases:
        got = features(day_results, card, race, t)
        rows = assert_rows(got, race, card)
        assert (rows["same_day_races_n"].astype(int) == 0).all(), (race, t)
        for c in names:
            assert rows[c].isna().all(), (race, t, c, "a feature of an empty day is null, not 0")
    # Premise: once R01 is read (01:30), R03's features exist, J-A's win included.
    rows = by_horse(features(results, card, "R03", at("01:35")))
    assert (rows["same_day_races_n"].astype(int) == 1).all()
    assert f(rows.loc[1, "fav_wins_today"]) == 1 and f(rows.loc[1, "jockey_wins_today"]) == 1
    assert f(rows.loc[3, "jockey_wins_today"]) == 0  # J-D rode R01 and lost: a real 0


# --------------------------------------------------------------------------- the family


def test_the_family_spec_names_every_feature():
    module = _module()
    spec = module.mining_spec()
    assert isinstance(spec, mining.MiningSpec)
    assert spec.family_id == FAMILY == module.FAMILY
    assert module.MEMBER == "same_day_v1"
    assert spec.ticket == 824
    assert spec.discovery_end == date(2019, 12, 31)
    assert tuple(spec.checkpoints) == (11, 6)
    assert sorted(spec.features) == sorted(module.FEATURE_COLUMNS)
    other = module.mining_spec(features=("a", "b"), seed=5)
    assert other.features == ("a", "b") and other.seed == 5 and other.family_id == FAMILY


# --------------------------------------------------------------------------- DoD 3, 4: stacking


def _forbid_holdout(mp: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("LockedHoldout.open was called")

    mp.setattr(holdout_module.LockedHoldout, "open", never)


def test_member_export_joins_in_stacking(tmp_path, monkeypatch):
    module = _module()
    data_dir = tmp_path / "data"
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(data_dir))
    _forbid_holdout(monkeypatch)
    frame = C.make_frame()  # #808's synthetic harness frame, its planted features
    spec = module.mining_spec(features=C.NAMES, seed=11)
    registry = Registry(tmp_path / "registry.jsonl", holdout_log=tmp_path / "holdout.jsonl")
    discovery = mining.discover(
        C.early(frame), spec, registry=registry, out_dir=data_dir / "reports"
    )
    assert C.survivor_set(discovery) == C.SURVIVORS  # premise
    registry.freeze_family(
        f"{FAMILY}-confirmation", mining.confirmation_spec(spec, discovery, n_boot=200)
    )

    result = module.confirm(
        frame,
        spec,
        discovery,
        registry=registry,
        out_dir=data_dir / "reports" / "mining",
        n_boot=200,
    )
    assert isinstance(result, mining.Confirmation)
    named = {
        (str(r), int(cp)): str(m)
        for r, cp, m in result.table[["run", "checkpoint", "member"]].itertuples(index=False)
    }
    assert named == MEMBERS
    members_dir = data_dir / "features" / "japan" / "members"
    files = sorted(members_dir.glob("*.parquet"))
    assert sorted(p.stem for p in files) == sorted(MEMBERS.values()), "only same_day_v1's members"
    records = [r for r in registry.records() if r.family_id == f"{FAMILY}-confirmation"]
    assert {(r.params["run"], r.params["checkpoint"], r.params["member"]) for r in records} == {
        (run, cp, m) for (run, cp), m in MEMBERS.items()
    }

    exports = []
    for path in files:
        preds = pd.read_parquet(path)
        assert set(C.STACKING_COLUMNS) <= set(preds.columns), path.name
        assert set(preds["member"].astype(str)) == {path.stem}
        exports.append(preds[list(C.STACKING_COLUMNS)].astype({"race_id": str, "horse_id": str}))
    predictions = pd.concat(exports, ignore_index=True)

    late = np.array([d > C.DISCOVERY_END for d in frame["race_date"]])
    scored = frame.loc[late]
    keys = set(zip(scored["race_id"].astype(str), scored["horse_id"].astype(str), strict=True))
    rows = frame[["race_id", "horse_id", "race_date"]].drop_duplicates(["race_id", "horse_id"])
    rows = rows.astype({"race_id": str, "horse_id": str}).reset_index(drop=True)
    folds = [
        fold
        for fold in walk_forward(rows["race_date"], scheme=load_country_scheme("japan"))
        if fold.test_start > C.DISCOVERY_END
    ]
    assert [fold.test_start for fold in folds] == list(C.QUARTERS)
    names = sorted(MEMBERS.values())
    level2 = stacking.join_members(rows, folds, predictions, members=names)
    assert len(level2.frame) == len(keys), "every scored row joins with every member"
    assert len(level2.provenance) == len(keys) * len(names)
    assert all(len(fold.test_idx) for fold in level2.folds)
    # D9's five seasons cannot hold on three synthetic quarters; the provenance is the check.
    assert len(stacking.check_level2(level2, min_seasons=0)) == len(folds)


# --------------------------------------------------------------------------- the command


def test_the_same_day_command_has_discover_freeze_and_confirm():
    from typer.testing import CliRunner

    from horsetrack.cli import app

    runner = CliRunner()
    group = ["japan", "mining", "same-day"]
    assert runner.invoke(app, [*group, "--help"]).exit_code == 0
    for sub in ("discover", "freeze", "confirm"):
        result = runner.invoke(app, [*group, sub, "--help"])
        assert result.exit_code == 0, (sub, result.output)
    assert runner.invoke(app, [*group, "no-such-stage"]).exit_code != 0
