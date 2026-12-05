"""One Team-Nave GAMBLE-OS odds reply as long rows (#1129; docs/specs/teamnave.md).

A reply is `{"results": {<kind>: [<snapshot>, ...]}, "ret": 0, "msg": ""}`, `<kind>` the kind in
lower case; FUKU and WIDE send `<kind>-min` and `<kind>-max` lists. Each snapshot is a
JSON string to decode again: combination -> price as text, and `rlsdttm`, JRA's board stamp
`YYYYMMDDHHMM` in JST or the label `PRE-LAST-ODDS` or `LAST-ODDS`. The two lists pair by that
label, not by position (#1220): `seq` is the `-min` list's order, a `-min`-only snapshot keeps its
rows with odds_hi None, a `-max`-only one gives no row (both counted under `unpaired`), and labels
both lists hold in a different order raise ValueError. The vendor's known issue
(without opt=ALL) serves a results value as one string, a bare object or a list of objects: read
the same. A price whose value is zero ("0", "0.0", "00", ...: a board before the votes) is
unpriced (odds None, the row and its stamp kept), "取消" scratched (odds None, scratched), and ""
no combination (no row: UMATAN's same-horse pairs, SANTAN's impossible ones). A ret 0 reply with
no snapshot, or none holding a combination (a pool not sold), gives no row. A reply whose ret is
not 0, or that has no ret, raises ReplyError; a ret 0 reply of an unknown shape, ValueError.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, MutableMapping
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

TOKYO = ZoneInfo("Asia/Tokyo")
KINDS = ("TAN", "FUKU", "UMAFUKU", "WAKU", "WIDE", "UMATAN", "SANFUKU", "SANTAN")
TWO_PRICE = ("FUKU", "WIDE")  # min and max lists
STAMP_KEY = "rlsdttm"
LABELS = ("PRE-LAST-ODDS", "LAST-ODDS")
SCRATCHED = "取消"
COLUMNS = ("race_id", "kind", "seq", "stamp_label", "stamp_utc", "combination", "odds", "odds_hi",
           "scratched")  # fmt: skip

_STAMP = re.compile(r"[0-9]{12}")
_COMBINATION = re.compile(r"[0-9]{1,2}(?:-[0-9]{1,2}){0,2}")
_NO_ROW = object()


class ReplyError(ValueError):
    """A reply that is not data: its ret is not 0, or it has none (a bad-parameter reply).
    `reason` is the server's msg (or its code when it has no ret), `ret` the ret or None."""

    def __init__(self, reason: str, ret: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.ret = ret


def check_reply(body: bytes) -> dict[str, Any]:
    """The decoded reply when its ret is 0; ReplyError for anything else."""
    try:
        data = json.loads(body)
    except ValueError:  # UnicodeDecodeError included
        raise ReplyError("not a JSON reply") from None
    if not isinstance(data, dict):
        raise ReplyError("not a JSON object")
    if "ret" not in data:
        code = data.get("code")
        raise ReplyError(str(code) if code else "a reply without ret")
    ret = data["ret"]
    if isinstance(ret, bool) or not isinstance(ret, int):
        raise ReplyError(f"ret {ret!r} is not a number")
    if ret != 0:
        msg = data.get("msg")
        raise ReplyError(str(msg) if msg else f"ret {ret}", ret)
    return data


def _decode(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        raise ValueError("a snapshot that is not JSON") from None


def _snapshots(value: Any) -> list[Mapping[str, Any]]:
    """A results value as its list of snapshots, whatever shape the vendor sent it in."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return []
    if isinstance(value, str):
        value = _decode(value)
    if isinstance(value, Mapping):
        return [value]
    if not isinstance(value, list):
        raise ValueError(f"a results value of type {type(value).__name__}")
    out = []
    for item in value:
        item = _decode(item) if isinstance(item, str) else item
        if not isinstance(item, Mapping):
            raise ValueError(f"a snapshot of type {type(item).__name__}")
        out.append(item)
    return out


def _label(snapshot: Mapping[str, Any]) -> str:
    label = snapshot.get(STAMP_KEY)
    if not isinstance(label, str) or not (label in LABELS or _STAMP.fullmatch(label)):
        raise ValueError(f"a snapshot whose {STAMP_KEY} is {label!r}")
    return label


def stamp_utc(label: str) -> datetime | None:
    """A JST board stamp `YYYYMMDDHHMM` as an aware UTC time; None for the two labels."""
    if label in LABELS:
        return None
    local = datetime.strptime(label, "%Y%m%d%H%M").replace(tzinfo=TOKYO)
    return local.astimezone(timezone.utc)


def _combination(key: str) -> str:
    if not _COMBINATION.fullmatch(key):
        raise ValueError(f"not a combination: {key!r}")
    return ",".join(str(int(part)) for part in key.split("-"))


def _price(value: Any) -> Any:
    """(odds, scratched) of one price, or _NO_ROW for "". Any zero value is unpriced (None)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (None if value == 0 else float(value)), False
    if not isinstance(value, str):
        raise ValueError(f"a price of type {type(value).__name__}")
    text = value.strip()
    if text == "":
        return _NO_ROW
    if text == SCRATCHED:
        return None, True
    try:
        odds = float(text)
    except ValueError:
        raise ValueError(f"an unknown price {value!r}") from None
    return (None if odds == 0 else odds), False


def _keyed(snapshots: list[Mapping[str, Any]]) -> list[tuple[str, int]]:
    """Each snapshot's pairing key: its label and how many times that label came before it."""
    seen: dict[str, int] = {}
    keys = []
    for snapshot in snapshots:
        label = _label(snapshot)
        keys.append((label, seen.get(label, 0)))
        seen[label] = seen.get(label, 0) + 1
    return keys


def _pair(
    lows: list[Mapping[str, Any]],
    highs: list[Mapping[str, Any]],
    name: str,
    unpaired: MutableMapping[str, int] | None,
) -> list[Mapping[str, Any] | None]:
    """The `-max` snapshot of each `-min` snapshot, paired by label (None: the `-max` side has
    none); ValueError when the labels both sides hold come in a different order."""
    low_keys, high_keys = _keyed(lows), _keyed(highs)
    shared = set(low_keys) & set(high_keys)
    if [k for k in low_keys if k in shared] != [k for k in high_keys if k in shared]:
        raise ValueError(f"{name}-min and {name}-max hold their {STAMP_KEY} labels in a "
                         "different order")  # fmt: skip
    if unpaired is not None:
        for side, count in (("min_only", len(lows) - len(shared)),
                            ("max_only", len(highs) - len(shared))):  # fmt: skip
            unpaired[side] = unpaired.get(side, 0) + count
    by_key = dict(zip(high_keys, highs, strict=True))
    return [by_key.get(key) for key in low_keys]


def odds_columns(
    body: bytes, *, race_id: str, kind: str, unpaired: MutableMapping[str, int] | None = None
) -> dict[str, list[Any]]:
    """The reply's rows as columns (`COLUMNS`), one entry per (snapshot, combination). For FUKU
    and WIDE, a given `unpaired` gains the reply's "min_only" and "max_only" counts."""
    if kind not in KINDS:
        raise ValueError(f"not a Team-Nave kind: {kind!r}")
    results = check_reply(body).get("results")
    if results is None:
        results = {}
    if not isinstance(results, Mapping):
        raise ValueError(f"results of type {type(results).__name__}")
    name = kind.lower()
    highs: list[Mapping[str, Any] | None]
    if kind in TWO_PRICE:
        lows = _snapshots(results.get(f"{name}-min"))
        highs = _pair(lows, _snapshots(results.get(f"{name}-max")), name, unpaired)
    else:
        lows = _snapshots(results.get(name))
        highs = [None] * len(lows)
    out: dict[str, list[Any]] = {column: [] for column in COLUMNS}
    for seq, (low, high) in enumerate(zip(lows, highs, strict=True)):
        label = _label(low)
        stamp = stamp_utc(label)
        for key, value in low.items():
            if key == STAMP_KEY:
                continue
            price = _price(value)
            if price is _NO_ROW:
                continue
            odds, scratched = price
            odds_hi = None
            if high is not None:
                other = _price(high.get(key, ""))
                if other is not _NO_ROW:
                    odds_hi, scratched = other[0], scratched or other[1]
            out["race_id"].append(race_id)
            out["kind"].append(kind)
            out["seq"].append(seq)
            out["stamp_label"].append(label)
            out["stamp_utc"].append(stamp)
            out["combination"].append(_combination(key))
            out["odds"].append(odds)
            out["odds_hi"].append(odds_hi)
            out["scratched"].append(scratched)
    return out


def odds_rows(body: bytes, *, race_id: str, kind: str) -> list[dict[str, Any]]:
    """One dict per (snapshot, combination) of a ret 0 reply (see the module docstring)."""
    columns = odds_columns(body, race_id=race_id, kind=kind)
    return [dict(zip(COLUMNS, row, strict=True)) for row in zip(*columns.values(), strict=True)]
