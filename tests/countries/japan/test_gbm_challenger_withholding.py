"""Ticket #1336: the GBM challenger's money record is marked outcome-conditional when it is made.

#1306's money record exists only when the chosen member's paired log-loss bound clears the frozen
bar, and its variant names the chosen member, so its presence carries the selection's outcome
(D21). Contract pinned here:

- ``gbm_challenger.money_record(...)`` returns a record with ``outcome_conditional=True``, so a
  later frozen version of the family (#1338, e.g. ``japan-gbm-challenger-v2``) is withheld with
  no list entry; ``member_record(...)`` stays unmarked.
- ``registry.is_outcome_conditional`` still holds for an unmarked v1 money record (the legacy
  case, had #1306 appended one before the mark existed), and holds for none of the member records.
- A later version's money record reaches neither the committed summary (``write_summary``) nor
  the public leaderboard, whichever its sources; the private leaderboard still lists it.

The spec is built from ``gbm_challenger_synth.anchor_spec`` and the money row is a hand-written
returns table, so nothing is fitted.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import gbm_challenger_synth as gs
import pandas as pd
import pytest

from horsetrack.core import paths
from horsetrack.core.eval import registry as registry_module
from horsetrack.core.eval.leaderboard import render_markdown, rows_from_registry
from horsetrack.core.eval.registry import FoldMetric, Registry, write_summary
from horsetrack.countries.japan.studies import gbm_challenger as gc

GIT = "0" * 40
BUILDS = {"store_market": "market/BET/2019-2021@synthetic"}
V1 = "japan-gbm-challenger-v1"
V2 = "japan-gbm-challenger-v2"
LICENSED = ("jravan", "jrdb", "teamnave")  # the licensed sources the challenger reads
CONFIGS = {"leaves7": {"num_leaves": 7, "learning_rate": 0.2, "num_threads": 1, "seed": 0}}
CHOSEN = "leaves7_native_nan"
TITLE = "Japan leaderboard (synthetic)"
# The money row's returns as `money_row` tabulates them: overall, then per quarter (a quarter
# without bets gives no metric).
RETURNS = [
    {
        "period": "all",
        "n_bets": 2210,
        "n_meetings": 312,
        "staked": 221000.0,
        "received": 230657.7,
        "return_per_100": 104.37,
        "lo": 98.21,
        "hi": 110.9,
    },
    {
        "period": "2021Q1",
        "n_bets": 2210,
        "n_meetings": 312,
        "staked": 221000.0,
        "received": 230657.7,
        "return_per_100": 104.37,
        "lo": 98.21,
        "hi": 110.9,
    },
    {
        "period": "2021Q2",
        "n_bets": 0,
        "n_meetings": 0,
        "staked": 0.0,
        "received": 0.0,
        "return_per_100": float("nan"),
        "lo": float("nan"),
        "hi": float("nan"),
    },
]


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_DIR_VAR, str(tmp_path / "data"))


def spec(family: str = V1) -> dict:
    built = gc.build_spec(
        gs.anchor_spec(), configs=CONFIGS, rounds_grid=[0, 4], native_nan="leaves7"
    )
    return {**built, "family_id": family}


def money_record(the_spec: dict, sources=LICENSED):
    money = gc.MoneyRow(bets=pd.DataFrame(), returns=pd.DataFrame(RETURNS), nulls=pd.DataFrame())
    return gc.money_record(
        the_spec, CHOSEN, money, git_sha=GIT, sources=sources, data_builds=BUILDS
    )


def member_records(the_spec: dict, sources=LICENSED) -> list:
    gain = FoldMetric("development", "ll_gain_vs_anchor", 0.0123, 0.0042, 0.0204, 3120)
    return [
        gc.member_record(
            the_spec,
            name,
            decision,
            git_sha=GIT,
            sources=sources,
            data_builds=BUILDS,
            metrics=(gain,),
        )
        for decision in the_spec["decisions"]
        for name in gc.member_names(the_spec)
    ]


def is_conditional(record) -> bool:
    return registry_module.is_outcome_conditional(record)


def registry(root: Path) -> Registry:
    root.mkdir(parents=True, exist_ok=True)
    return Registry(root / "registry.jsonl", holdout_log=root / "holdout.jsonl")


def written(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


@pytest.mark.parametrize("family", [V1, V2])
def test_the_money_record_is_marked_outcome_conditional(family):
    record = money_record(spec(family))
    assert record.family_id == family
    assert record.params["member"] == CHOSEN and "leaderboard" in record.params
    assert record.outcome_conditional is True
    assert is_conditional(record) is True


def test_an_unmarked_v1_money_record_is_still_conditional():
    unmarked = dataclasses.replace(money_record(spec(V1)), outcome_conditional=False)
    assert unmarked.family_id == V1
    assert is_conditional(unmarked) is True


@pytest.mark.parametrize("family", [V1, V2])
def test_member_records_are_not_conditional(family):
    records = member_records(spec(family))
    assert len(records) == 4  # leaves7 and its twin, at BET and T-3
    for record in records:
        assert record.outcome_conditional is False
        assert is_conditional(record) is False


@pytest.mark.parametrize("sources", [LICENSED, ("netkeiba",)], ids=["licensed", "public"])
def test_a_later_versions_money_row_reaches_no_public_output(tmp_path, sources):
    the_spec = spec(V2)
    members = member_records(the_spec, sources)
    money = money_record(the_spec, sources)
    plain = registry(tmp_path / "without")
    plain.append_many(members)
    held = registry(tmp_path / "with")
    held.append_many([*members, money])  # as score_study appends a winning run
    assert held.records()[-1] == money
    assert held.records()[-1].outcome_conditional is True

    out_without = tmp_path / "summary-without"
    out_with = tmp_path / "summary-with"
    out_without.mkdir()
    out_with.mkdir()
    write_summary(plain, out_without)
    write_summary(held, out_with)
    assert written(out_with) == written(out_without)
    assert all(money.variant not in data.decode("utf-8") for data in written(out_with).values())

    rows_without, rows_with = rows_from_registry(plain), rows_from_registry(held)
    public = render_markdown(rows_with, title=TITLE, public=True)
    assert public == render_markdown(rows_without, title=TITLE, public=True)
    assert money.variant not in public
    assert f"{V2}/{money.variant}" in render_markdown(rows_with, title=TITLE, public=False)
