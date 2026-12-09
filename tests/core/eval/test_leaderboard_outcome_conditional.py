"""Ticket #1336: the public leaderboard never shows an outcome-conditional record, nor a count
that reveals one.

Contract pinned here (the coder implements what these tests call):

- ``LeaderboardRow`` gets ``outcome_conditional: bool = False``; ``rows_from_registry`` sets it
  from ``registry.is_outcome_conditional`` on every row a record gives (an adapter's rows too),
  and ``to_json``/``from_json`` keep it.
- The public text (``render_markdown(..., public=True)``, ``write_leaderboard(..., public=True)``)
  and ``public_view`` are what they would be had the conditional records never been appended:
  no conditional row anywhere (the withheld-by-option-id list included), and every count (each
  row's variants searched, the per-family lines, "Variants searched in total", pooling k) and
  every shrunk value computed without them. How the rows carry the public count is the coder's
  choice, so it is tested end to end, never through a field.
- The private text still lists each conditional row and counts it (keep everything).

Every registry is synthetic, built under ``tmp_path``. The expected totals are counted by hand
from the records below (one variant per distinct record).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from horsetrack.core.eval.leaderboard import (
    LeaderboardRow,
    from_json,
    public_view,
    render_markdown,
    rows_from_registry,
    to_json,
    write_leaderboard,
)
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord

REPO_ROOT = Path(__file__).resolve().parents[3]
REAL_COUNTRIES = REPO_ROOT / "src" / "horsetrack" / "countries"
GIT_SHA = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c"
BUILD_HASH = hashlib.sha256(b"synthetic build").hexdigest()
TITLE = "Japan leaderboard (synthetic)"

V1 = "japan-gbm-challenger-v1"
V2 = "japan-gbm-challenger-v2"
PUBLIC_FAMILY = "japan-public-rule-v1"
ONLY_FAMILY = "japan-conditional-only-v1"
LICENSED = ("jravan", "jrdb", "teamnave")  # the licensed sources the challenger reads
PUBLIC = ("netkeiba",)
FOLDS = 'quarters:{"embargo_days": 7, "quarters": ["2021Q1", "2021Q2"]}'
CHALLENGER_COMPONENTS = {
    "model": "gbm_softmax",
    "anchor": "japan-win-return-v3:condlogit_from_2003",
}
RULE_BLOCK = {
    "kind": "rule",
    "pool": "WIN",
    "rule": "flat ¥100 Win on the favourite",
    "selection": "decision_time",
    "payout_rate": 0.8,
    "ci_level": 0.95,
    "n_unit": "bets",
}
MONEY_BLOCK = {
    "kind": "model",
    "pool": "WIN",
    "rule": "flat ¥100 Win when p x O >= 1 at board_at_d, p from leaves15",
    "selection": "decision_time",
    "payout_rate": 0.8,
    "ci_level": 0.95,
    "n_unit": "bets",
}
ADAPTER_RULE = "the adapter's money row"
_TOTAL = re.compile(r"Variants searched in total: (\d+)")


# --------------------------------------------------------------------------- helpers


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """No test reads the real data directory or changes a real holdout log."""
    monkeypatch.setenv("HORSETRACK_DATA_DIR", str(tmp_path / "guard-data"))

    def snapshot() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in REAL_COUNTRIES.glob("*/holdout_log.jsonl")}

    before = snapshot()
    yield
    assert snapshot() == before, "a test wrote to a real holdout_log.jsonl"


def dev(metric: str, value: float, lo=None, hi=None, n: int = 0) -> FoldMetric:
    return FoldMetric(fold="development", metric=metric, value=value, lo=lo, hi=hi, n=n)


def record(family: str, variant: str, **overrides) -> RunRecord:
    fields = {
        "hypothesis_id": "E900",
        "family_id": family,
        "variant": variant,
        "ticket": 900,
        "git_sha": GIT_SHA,
        "data_builds": {"results": BUILD_HASH},
        "sources": PUBLIC,
        "fold_scheme": "walk-forward-6",
        "components": {"model": "logit-1.0"},
        "params": {},
        "metrics": (),
        "status": "scored",
    }
    fields.update(overrides)
    return RunRecord(**fields)


def public_family() -> list[RunRecord]:
    """Two measured WIN rules big enough to rank, one carrying the family's SPA p."""
    return [
        record(
            PUBLIC_FAMILY,
            "fav-T2",
            params={"leaderboard": dict(RULE_BLOCK), "minutes": 2},
            metrics=(
                dev("return_per_100", 82.4, 78.1, 86.7, 4210),
                dev("se_per_100", 2.6),
                dev("n_meetings", 380.0, n=380),
                dev("family_spa_p", 0.6123),
            ),
        ),
        record(
            PUBLIC_FAMILY,
            "fav-T10",
            params={"leaderboard": dict(RULE_BLOCK), "minutes": 10},
            metrics=(
                dev("return_per_100", 79.2, 75.0, 83.4, 3980),
                dev("se_per_100", 2.55),
                dev("n_meetings", 372.0, n=372),
            ),
        ),
    ]


def members(family: str, sources) -> list[RunRecord]:
    """Two challenger member records, shaped as ``gbm_challenger.member_record`` makes them: no
    leaderboard block, so each is one unmeasured row."""
    return [
        record(
            family,
            f"{name}:BET",
            hypothesis_id="E1306",
            ticket=1306,
            sources=tuple(sources),
            fold_scheme=FOLDS,
            components=dict(CHALLENGER_COMPONENTS),
            params={"member": name, "config": "leaves15", "decision": "BET"},
            metrics=(dev("ll_gain_vs_anchor", gain, gain - 0.008, gain + 0.008, 3120),),
        )
        for name, gain in (("leaves15", 0.0123), ("leaves15_native_nan", 0.0101))
    ]


def money(family: str, sources, **overrides) -> RunRecord:
    """A money record shaped as ``gbm_challenger.money_record`` makes one: measured in WIN, its
    variant naming the chosen member."""
    fields = {
        "hypothesis_id": "E1306",
        "ticket": 1306,
        "sources": tuple(sources),
        "fold_scheme": FOLDS,
        "components": dict(CHALLENGER_COMPONENTS),
        "params": {
            "member": "leaves15",
            "decision": "BET",
            "price": "board_at_d",
            "rule": "p_x_odds_ge_1",
            "leaderboard": dict(MONEY_BLOCK),
        },
        "metrics": (
            dev("return_per_100", 104.37, 98.21, 110.9, 2210),
            dev("se_per_100", 3.1),
            dev("n_meetings", 312.0, n=312),
        ),
        "notes": {"n_bets": "2210"},
    }
    fields.update(overrides)
    return record(family, "leaves15:BET:board_at_d:p_x_odds_ge_1", **fields)


def filled(root: Path, records: list[RunRecord]) -> Registry:
    root.mkdir(parents=True, exist_ok=True)
    reg = Registry(root / "registry.jsonl", holdout_log=root / "holdout_log.jsonl")
    for r in records:
        reg.append(r)
    return reg


def option(r: RunRecord) -> str:
    return f"{r.family_id}/{r.variant}"


def variants_total(text: str) -> int:
    (found,) = _TOTAL.findall(text)
    return int(found)


def public(rows) -> str:
    return render_markdown(rows, title=TITLE, public=True)


def private(rows) -> str:
    return render_markdown(rows, title=TITLE, public=False)


def shrunk_view(rows) -> dict[str, tuple]:
    return {r.option_id: (r.shrunk_per_100, r.shrunk_lo_per_100) for r in public_view(rows)}


# Each scenario: the registry without the conditional records, the conditional records, and the
# variants searched in total counted by hand without them and with them.
SCENARIOS = {
    # The legacy case: members and a v1 money row all licensed, the money row unmarked (had #1306
    # appended one before the mark existed). Without the rule the withheld list would name it and
    # the family's count would grow by one.
    "an unmarked v1 money row (legacy, licensed)": (
        lambda: public_family() + members(V1, LICENSED),
        lambda: [money(V1, LICENSED)],
        2 + 2,
        2 + 3,
    ),
    # A later version on public sources: the money row would rank in WIN beside the public rules,
    # change the pool's k and shrinkage, and grow the members' variants searched.
    "a later version's marked money row on public sources, in the ranked WIN pool": (
        lambda: public_family() + members(V2, PUBLIC),
        lambda: [money(V2, PUBLIC, outcome_conditional=True)],
        2 + 2,
        2 + 3,
    ),
    # A licensed conditional row in a family whose other rows are public: the withheld list, the
    # family's "withheld" SPA p and its count would each reveal it.
    "a marked licensed row in a family whose other rows are public": (
        public_family,
        lambda: [money(PUBLIC_FAMILY, LICENSED, outcome_conditional=True)],
        2,
        3,
    ),
    "a family made only of a marked failed run": (
        public_family,
        lambda: [record(ONLY_FAMILY, "only-if-it-won", status="failed", outcome_conditional=True)],
        2,
        3,
    ),
}


def build(tmp_path: Path, label: str):
    make_base, make_conditional, public_total, private_total = SCENARIOS[label]
    base, conditional = make_base(), make_conditional()
    plain = filled(tmp_path / "without", base)
    held = filled(tmp_path / "with", base[:1] + conditional + base[1:])
    return plain, held, conditional, public_total, private_total


# --------------------------------------------------------------------------- the public text


@pytest.mark.parametrize("label", list(SCENARIOS))
def test_the_public_leaderboard_is_the_same_with_or_without_the_conditional_record(tmp_path, label):
    plain, held, conditional, public_total, private_total = build(tmp_path, label)
    rows_without, rows_with = rows_from_registry(plain), rows_from_registry(held)

    text = public(rows_with)
    assert text == public(rows_without)
    assert variants_total(text) == public_total
    for r in conditional:
        assert option(r) not in text
        assert r.variant not in text
    assert shrunk_view(rows_with) == shrunk_view(rows_without)

    # The private text keeps the conditional row and counts it.
    hidden = private(rows_with)
    assert variants_total(private(rows_without)) == public_total
    assert variants_total(hidden) == private_total
    for r in conditional:
        assert option(r) in hidden


@pytest.mark.parametrize("label", list(SCENARIOS))
def test_the_mark_rides_on_the_rows_through_json_and_the_public_file(tmp_path, label):
    plain, held, conditional, _, _ = build(tmp_path, label)
    rows_without, rows_with = rows_from_registry(plain), rows_from_registry(held)
    hidden = {option(r) for r in conditional}

    assert {r.option_id for r in rows_with} >= hidden  # every conditional row is on the record
    assert {r.option_id for r in rows_with if r.outcome_conditional} == hidden
    assert all(r.outcome_conditional is False for r in rows_without)

    again = from_json(to_json(rows_with))
    assert again == rows_with
    assert {r.option_id for r in again if r.outcome_conditional} == hidden
    assert public(again) == public(rows_without)

    out = tmp_path / "boards"
    out.mkdir()
    a = write_leaderboard(out / "without.md", rows_without, title=TITLE, public=True)
    b = write_leaderboard(out / "with.md", again, title=TITLE, public=True)
    assert Path(b).read_bytes() == Path(a).read_bytes()


# --------------------------------------------------------------------------- adapters


def money_adapter(r: RunRecord, size: int) -> list[LeaderboardRow]:
    """A family adapter: one measured row per development return, none for a member record."""
    return [
        LeaderboardRow(
            option_id=option(r),
            family_id=r.family_id,
            ticket=r.ticket,
            kind="model",
            pool="WIN",
            segment="all",
            rule=ADAPTER_RULE,
            selection="decision_time",
            sources=tuple(r.sources),
            variants_searched=size,
            status=r.status,
            return_per_100=m.value,
            ci_lo=m.lo,
            ci_hi=m.hi,
            ci_level=0.95,
            se_per_100=3.1,
            n=m.n,
            n_unit="bets",
            n_meetings=312,
        )
        for m in r.metrics
        if m.fold == "development" and m.metric == "return_per_100"
    ]


ADAPTED = {
    "the v1 money row, unmarked and licensed": (V1, LICENSED, {}),
    "a later version's marked money row on public sources": (
        V2,
        PUBLIC,
        {"outcome_conditional": True},
    ),
}


@pytest.mark.parametrize("label", list(ADAPTED))
def test_an_adapters_rows_of_a_conditional_record_are_marked_and_kept_out_of_public(
    tmp_path, label
):
    family, sources, mark = ADAPTED[label]
    base = public_family() + members(family, sources)
    conditional = money(family, sources, **mark)
    plain = filled(tmp_path / "without", base)
    held = filled(tmp_path / "with", [*base[:1], conditional, *base[1:]])
    adapters = {family: money_adapter}
    rows_without = rows_from_registry(plain, adapters=adapters)
    rows_with = rows_from_registry(held, adapters=adapters)

    (adapted,) = [r for r in rows_with if r.option_id == option(conditional)]
    assert adapted.rule == ADAPTER_RULE  # the adapter's row, not the convention's
    assert adapted.outcome_conditional is True
    assert [r.option_id for r in rows_with if r.outcome_conditional] == [option(conditional)]

    text = public(rows_with)
    assert text == public(rows_without)
    assert option(conditional) not in text
    assert variants_total(text) == 2 + 2
    assert option(conditional) in private(rows_with)
    assert variants_total(private(rows_with)) == 2 + 3
