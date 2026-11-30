"""The card and race-result blocks (#896, docs/specs/frame.md): the jravan `races` and `runners`
on the spine's rows, read through `spec.read_year(..., full_era=True)`.

- `card`: the race card (races.status as `race_status`; every other column under its store name,
  names beside their codes as published for the race), from the card's rule, the later of the
  races and runners rules (00:00 JST of race_date).
- `card_weights` (horse weights, the runners gate) and `card_going` (same-day going, the races
  gate): each from its gate, post_utc - 60 min, null without a post time.
- `y_result`: every result column of the two tables as a `y_` label, with `y_has_result`.

Times come from `rules.avail_utc` over the availability rules as loaded at build time, and the
approximation tags from `feature_boundary.approximations` (field_size, status and is_scratched are
`results-derived`, the accepted leak of docs/specs/as-of.md; the gated columns
`publication-proxy`). Values are the store rows' raw values, of the store's own arrow types. A
`has_` flag is 1 where the source supplied any of the block's values for the runner, else 0.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from horsetrack.core.store.asof import Availability, load_availability
from horsetrack.core.store.build import arrow_schema
from horsetrack.countries.japan.feature_boundary import approximations
from horsetrack.countries.japan.frame.rules import COUNTRY, avail_utc, block_rule
from horsetrack.countries.japan.frame.spec import KEYS, Block, Column, read_year

SOURCE = "jravan"
_UTC = "timestamp[us, UTC]"
_PRICE = "win_odds"  # the final win odds: a price read (D10), the full era asked for
_HORSE_WT = ("horse_wt_kg", "horse_wt_change_kg", "declared_horse_wt_lb")
_GOING = ("going", "going_raw")

# per block: (frame column, store table, store column), in the order written
_CARD = (
    *(
        (c, "races", c)
        for c in (
            "race_name",
            "race_class",
            "race_class_raw",
            "weight_type",
            "distance_m",
            "surface",
            "course_config",
            "rail_setting",
            "prize",
            "post_time_local",
            "season",
            "field_size",
        )
    ),
    ("race_status", "races", "status"),
    *(
        (c, "runners", c)
        for c in (
            "horse_name",
            "brand_raw",
            "bracket",
            "draw",
            "sex",
            "age",
            "jockey_key",
            "jockey_code",
            "jockey_name",
            "trainer_key",
            "trainer_code",
            "trainer_name",
            "actual_wt_kg",
            "actual_wt_lb",
            "rating",
            "gear_raw",
            "is_scratched",
        )
    ),
)
_WEIGHTS = tuple((c, "runners", c) for c in _HORSE_WT)
_GOING_VALUES = tuple((c, "races", c) for c in _GOING)
_RESULT = (
    *(
        (f"y_{c}", "runners", c)
        for c in (
            "finish_pos",
            "placing_raw",
            "placing_code",
            "dead_heat",
            "lbw_raw",
            "lbw_lengths",
            "running_positions",
            "finish_time_s",
            "last_3f_s",
            "win_odds",
            "win_fav_rank",
        )
    ),
    ("y_race_finish_time_s", "races", "finish_time_s"),
    ("y_split_times_s", "races", "split_times_s"),
    ("y_result_published_utc", "races", "result_published_utc"),
)
Values = Sequence[tuple[str, str, str]]
Rules = Mapping[str, Availability]


def _store_values(year: int, spine: pd.DataFrame, values: Values) -> pd.DataFrame:
    """The spine's keys, then each value of `values` from its store row (null where none), as
    pandas columns of the store's arrow types."""
    out = spine.loc[:, list(KEYS)].copy()
    for table, on in (("runners", list(KEYS)), ("races", ["race_id"])):
        wanted = [(name, store) for name, t, store in values if t == table]
        if not wanted:
            continue
        stored = list(dict.fromkeys(store for _, store in wanted))
        read = read_year(
            table,
            columns=[*on, *stored],
            year=year,
            source=SOURCE,
            touches_price=_PRICE in stored and table == "runners",
            full_era=True,
        ).to_pandas(types_mapper=pd.ArrowDtype)
        read = read.dropna(subset=on)  # the spine drops a runner without a horse_id
        for key in on:
            read[key] = read[key].astype(spine[key].dtype)
        renamed = read.loc[:, on]
        for name, store in wanted:
            renamed[name] = read[store]
        joined = out.loc[:, on].merge(
            renamed,
            on=on,
            how="left",
            validate="one_to_one" if table == "runners" else "many_to_one",
        )
        for name, _ in wanted:
            out[name] = joined[name].array  # the merge keeps the spine's row order
    return out.loc[:, [*KEYS, *(name for name, _, _ in values)]]


def _supplied(frame: pd.DataFrame, values: Values) -> pd.Series:
    """1 where any of `values` is non-null, else 0 (int8)."""
    names = [name for name, _, _ in values]
    return frame[names].notna().any(axis=1).astype("int8")


def _latest(first: pd.Series, second: pd.Series) -> pd.Series:
    """The elementwise later of two UTC Series, null where either is."""
    missing = first.isna() | second.isna()
    return first.where(first >= second, second).mask(missing)


def _card_avail(spine: pd.DataFrame, rules: Rules) -> pd.Series:
    """The card's time: the later of the races and runners rules."""
    return _latest(avail_utc("races", spine, rules=rules), avail_utc("runners", spine, rules=rules))


def _avail_block(
    name: str, values: Values, avail: Callable[[pd.DataFrame, Rules], pd.Series]
) -> Callable[[int, pd.DataFrame], pd.DataFrame]:
    def build(year: int, spine: pd.DataFrame) -> pd.DataFrame:
        rules = load_availability(COUNTRY)  # as loaded now: a rule change moves the times
        frame = _store_values(year, spine, values)
        frame[f"{name}_avail_utc"] = avail(spine, rules)
        frame[f"has_{name}"] = _supplied(frame, values)
        return frame

    return build


def _build_result(year: int, spine: pd.DataFrame) -> pd.DataFrame:
    frame = _store_values(year, spine, _RESULT)
    frame["y_has_result"] = _supplied(frame, _RESULT)
    return frame


def _gated(table: str, columns: Sequence[str]) -> Callable[[pd.DataFrame, Rules], pd.Series]:
    return lambda spine, rules: avail_utc(table, spine, columns=list(columns), rules=rules)


# ---------------------------------------------------------------------------------------------
# The declarations
# ---------------------------------------------------------------------------------------------


def _minutes(offset) -> str:
    return f"{int(offset.total_seconds() // 60):+d} min"


def _row_rule(table: str, rules: Rules) -> str:
    rule = rules[table]
    if rule.kind == "column":
        return f"{table}: from {rule.column} (availability.yaml)"
    via = f" of its {rule.via.table} row" if rule.via is not None else ""
    clock = f" 00:00 {rule.tz}" if rule.tz else ""
    return f"{table}: from {rule.anchor}{clock}{via} {_minutes(rule.offset)} (availability.yaml)"


def _gate_rule(table: str, column: str, rules: Rules) -> str:
    rule = rules[table]
    if column not in rule.gated:
        return _row_rule(table, rules)
    gate = rule.gates[rule.gated[column]]
    via = f" of its {gate.via.table} row" if gate.via is not None else ""
    return (
        f"{table} gate: from {gate.anchor}{via} {_minutes(gate.offset)}, never before the row "
        "(availability.yaml)"
    )


def _dtype(table: str, column: str) -> str:
    return str(arrow_schema(table).field(column).type)


def _keys() -> list[Column]:
    rule = "the spine's keys (runners: from 00:00 JST of race_date)"
    return [Column(k, "key", "string", f"{SOURCE}/runners.{k}", rule) for k in KEYS]


def _features(values: Values, rules: Rules) -> list[Column]:
    out = []
    for name, table, store in values:
        tags = approximations(table, [store], rules=rules)[store]
        out.append(
            Column(
                name,
                "feature",
                _dtype(table, store),
                f"{SOURCE}/{table}.{store}",
                _gate_rule(table, store, rules),
                approximations=tuple(sorted(tags)),
            )
        )
    return out


def _avail_columns(name: str, values: Values, rule: str, source: str) -> list[Column]:
    return [
        Column(f"{name}_avail_utc", "avail", _UTC, source, rule, note="null without its anchor"),
        Column(
            f"has_{name}",
            "has",
            "int8",
            f"{SOURCE}/" + ", ".join(sorted({t for _, t, _ in values})),
            rule,
            note="1 where the source supplied any of the block's values for the runner, else 0",
        ),
    ]


def _card_columns() -> list[Column]:
    rules = load_availability(COUNTRY)
    rule = f"the later of {_row_rule('races', rules)} and {_row_rule('runners', rules)}"
    source = "races and runners rules (frame.rules.avail_utc)"
    return [*_keys(), *_features(_CARD, rules), *_avail_columns("card", _CARD, rule, source)]


def _gated_columns(name: str, values: Values) -> Callable[[], list[Column]]:
    def columns() -> list[Column]:
        rules = load_availability(COUNTRY)
        table, store = values[0][1], values[0][2]
        rule = _gate_rule(table, store, rules)
        source = f"{table} gate of {', '.join(s for _, _, s in values)} (frame.rules.avail_utc)"
        return [*_keys(), *_features(values, rules), *_avail_columns(name, values, rule, source)]

    return columns


def _result_columns() -> list[Column]:
    label = "label: a post-race result of the race, never a feature at t"
    return [
        *_keys(),
        *(
            Column(name, "label", _dtype(table, store), f"{SOURCE}/{table}.{store}", label)
            for name, table, store in _RESULT
        ),
        Column(
            "y_has_result",
            "has",
            "int8",
            f"{SOURCE}/races, runners",
            label,
            note="1 where the source supplied any result value for the runner, else 0",
        ),
    ]


BLOCKS = (
    Block(
        name="card",
        panel="runners",
        rule=block_rule("races"),
        sources=(SOURCE,),
        build=_avail_block("card", _CARD, _card_avail),
        columns=_card_columns,
    ),
    Block(
        name="card_weights",
        panel="runners",
        rule=block_rule("runners"),
        sources=(SOURCE,),
        build=_avail_block("card_weights", _WEIGHTS, _gated("runners", _HORSE_WT)),
        columns=_gated_columns("card_weights", _WEIGHTS),
    ),
    Block(
        name="card_going",
        panel="runners",
        rule=block_rule("races"),
        sources=(SOURCE,),
        build=_avail_block("card_going", _GOING_VALUES, _gated("races", _GOING)),
        columns=_gated_columns("card_going", _GOING_VALUES),
    ),
    Block(
        name="y_result",
        panel="runners",
        rule="label",
        sources=(SOURCE,),
        build=_build_result,
        columns=_result_columns,
    ),
)
