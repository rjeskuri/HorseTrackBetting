"""The race type known at decision time (#1023, epic #1022).

`segment_labels(card, board)` labels one race at one checkpoint by `SEGMENT_COLUMNS`, with the bands
of `config/race_types.yaml` (pre-registration choices: a study that reads them freezes the file's
sha256). It is pure and reads only what is known at post - k: from the card, race_class, surface,
distance_m, weight_type, venue and the going (released at post - 60 min); from the observed board
at the checkpoint, the field (the runners priced on its Win board) and the favourite (its lowest
Win price, ties to the lower horse number). The final board is never read. A missing or unlisted
card value labels what it feeds `unknown`, and a board without a Win price labels the field and the
favourite `unknown`: no value is guessed. The card's field_size is derived from the results
(`frame/blocks/card.py`), so it is never a label.

`history_labels(years, checkpoints=(11, 6))` labels every race of the master frame through the same
`segment_labels`, one row per race x checkpoint: `frame.load.load_frame` a year at a time on only
the card's race_class, surface, distance_m and weight_type, card_going's going, the spine's venue
and `board_t<k>_win_odds` of each checkpoint, then `frame.mask.mask_at` at post - k, so a card
value not yet available at the checkpoint labels `unknown`. The `board_t<k>` block is the T-k board
by construction (the latest rows stamped at or before post - k, `board.snapshot.history_checkpoint`)
and its avail_utc carries the JRA-VAN lag, so its Win prices are read unmasked: a race without a
T-k board labels its field and favourite `unknown`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from functools import cache
from typing import Any

import pandas as pd

from horsetrack.core.config import load_country_yaml
from horsetrack.countries.japan.board.snapshot import RaceBoard
from horsetrack.countries.japan.frame import blocks as frame_blocks
from horsetrack.countries.japan.frame.load import load_frame
from horsetrack.countries.japan.frame.mask import decision_times, mask_at

COUNTRY = "japan"
SEGMENT_COLUMNS = (
    "class_group",
    "surface",
    "distance_band",
    "field_band",
    "fav_band",
    "going",
    "venue",
    "handicap",
    "debut_maiden",
)
UNKNOWN = "unknown"
YES, NO = "yes", "no"
CARD_KEYS = ("race_class", "surface", "distance_m", "weight_type", "going", "venue")
HISTORY_COLUMNS = ("race_id", "race_date", "checkpoint", *SEGMENT_COLUMNS)


@cache
def bands() -> dict[str, Any]:
    """config/race_types.yaml as loaded (shared: do not mutate)."""
    return load_country_yaml(COUNTRY, "race_types")


def _missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # a collection: not a card value
        return False


def _number(value: object) -> float | None:
    if _missing(value):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _band(value: float | None, rule: Mapping[str, Any]) -> str:
    """The band of `value`: the first edge it is at or below, else `above`."""
    if value is None:
        return UNKNOWN
    for edge, label in rule["edges"]:
        if value <= float(edge):
            return str(label)
    return str(rule["above"])


def _text(value: object) -> str | None:
    return None if _missing(value) else str(value).strip()


def segment_labels(card: Mapping[str, object], board: RaceBoard) -> dict[str, str]:
    """The race's label in each of `SEGMENT_COLUMNS` at the checkpoint of `board` (module
    docstring)."""
    config = bands()
    race_class = _text(card.get("race_class"))
    group = config["class_group"].get(race_class, UNKNOWN) if race_class else UNKNOWN
    weight_type = _text(card.get("weight_type"))
    going = _text(card.get("going"))
    priced = {
        int(h): float(o)
        for h, o in board.win.items()
        if _number(o) is not None and float(o) > 0  # an unpriced runner is not in the field
    }
    favourite = min(priced.items(), key=lambda item: (item[1], item[0]))[1] if priced else None
    return {
        "class_group": group,
        "surface": _text(card.get("surface")) or UNKNOWN,
        "distance_band": _band(_number(card.get("distance_m")), config["distance_band"]),
        "field_band": _band(float(len(priced)) if priced else None, config["field_band"]),
        "fav_band": _band(favourite, config["fav_band"]),
        "going": config["going"].get(going, UNKNOWN) if going else UNKNOWN,
        "venue": _text(card.get("venue")) or UNKNOWN,
        "handicap": UNKNOWN if weight_type is None else _yes(weight_type in config["handicap"]),
        "debut_maiden": UNKNOWN if group == UNKNOWN else _yes(group in config["debut_maiden"]),
    }


def _yes(flag: bool) -> str:
    return YES if flag else NO


# --------------------------------------------------------------------------- history


def _win_column(k: int) -> str:
    return f"board_t{k}_win_odds"


def _when(value: object) -> datetime | None:
    return None if _missing(value) else pd.Timestamp(value).to_pydatetime()  # type: ignore[arg-type]


def _year_rows(frame: pd.DataFrame, k: int, blocks: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The labels of each race of one year's frame at post - k, through `segment_labels`."""
    known = mask_at(frame, decision_times(frame, k), blocks=blocks)
    # board_t<k> is the T-k board by construction (rows stamped at or before post - k), its
    # avail_utc stamp + lag_s: read unmasked, as the history code reads it (money_flow)
    column = _win_column(k)
    priced = frame.loc[frame[column].notna(), ["race_id", "horse_no", column]]
    boards: dict[str, dict[int, float]] = {}
    for race_id, horse, price in priced.itertuples(index=False, name=None):
        boards.setdefault(str(race_id), {})[int(horse)] = float(price)
    races = known.groupby("race_id", sort=True)[["race_date", "post_utc", *CARD_KEYS]].first()
    out = []
    for race_id, race in zip(races.index.astype(str), races.to_dict("records"), strict=True):
        post = _when(race["post_utc"])
        at = None if post is None else post - timedelta(minutes=k)
        board = RaceBoard(
            race_id=race_id,
            post_utc=post,
            at_utc=at,  # the frame keeps no capture stamp among the columns read
            capture_utc=at,
            final=False,
            win=boards.get(race_id, {}),
            place={},
            wide={},
            totals={},
            scratched=frozenset(),
        )
        card = {key: race[key] for key in CARD_KEYS}
        labels = segment_labels(card, board)  # the module's, looked up at call time
        day = pd.Timestamp(race["race_date"]).date() if not _missing(race["race_date"]) else None
        out.append({"race_id": race_id, "race_date": day, "checkpoint": int(k), **labels})
    return out


def history_labels(years: Iterable[int], *, checkpoints: Sequence[int] = (11, 6)) -> pd.DataFrame:
    """One row per race x checkpoint of the master frame's `years`: race_id, race_date,
    checkpoint (minutes before the post) and every segment column (module docstring)."""
    ks = [int(k) for k in checkpoints]
    columns = [*CARD_KEYS, *(_win_column(k) for k in ks)]
    rows: list[dict[str, Any]] = []
    for year in sorted({int(y) for y in years}):
        blocks = frame_blocks.registry()
        frame = load_frame([year], columns=columns, blocks=blocks)
        for k in ks:
            rows.extend(_year_rows(frame, k, blocks))
        del frame
    out = pd.DataFrame(rows, columns=list(HISTORY_COLUMNS))
    order = {k: i for i, k in enumerate(ks)}
    out = out.assign(_order=out["checkpoint"].map(order))
    out = out.sort_values(["race_date", "race_id", "_order"], kind="stable")
    return out.drop(columns="_order").reset_index(drop=True).astype({"checkpoint": "int64"})
