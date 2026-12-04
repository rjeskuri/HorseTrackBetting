"""The timed late policy (#1153): re-score each race on every playable Win board, commit at D.

Replay and shadow only (owner, 2026-12-05): production activation waits until a rule passes the
evidence gate (#1160, #1148). Nothing here logs in to 即PAT, reads a credential, arms a day, writes
the owner's bet log or is called by ``bets/pat.py``; the slip and intent machine below runs on a
driver handed over logged in (a fake in the tests) and is what a later activation ticket connects.

Three clocks (#1141's protocol): a board's stamp, the decision time, and C, 即PAT's close for the
race (post - betting.yaml's ``placer_close_s``, or an injected close). D = C - M is the decision
cutoff (``TimedConfig.margin_s``, frozen and versioned in ``config/timed_policy.yaml``). A board
out exactly at D counts; one out after D never does, whenever its request started.

The decision loop (``DecisionLoop``, one race; the same code live, in an event-log replay and in a
history replay): each Win observation goes through #1141's one availability rule
(``board.availability.board_available``); when the board it picks is new, the board extends the
money path and, when it is playable (stamped at or after post - 6 min; there is no fixed T-11
watch), the injected forecast scores every priced runner, giving ``(p, q_final)``. A runner is
flagged when p x the projected final dividend clears 1 + ``edge_margin``, i.e. p / q_final >= (1 +
edge_margin) / payout_rate; the revision's ticket is the flagged runner of the highest ratio (a
tie: the lower number), none flagged an abstention. The money path's features (runner i's Win
money, its velocity and acceleration between the boards the selector picked) are forecast inputs.
At D the board is picked once more and scored with its age at D: that revision is committed.

The session (``TimedSession``, one day, the logger's feed): a live board is available to the policy
when the session receives it, the later of its response and the clock at the hand-over, and is used
and logged at that time, so a board out by D but handed over after D decides nothing, live or in
the replay. Every observation, selection, revision, fill and intent is appended to the day's event
log (``event_log_path``). Without a driver it is a
shadow: the slip is simulated (``_SimSlip``) as in a replay. With one, a single serialised actor
pre-fills the provisional ticket to a checked confirm screen, re-fills a changed ticket only when
now + ``fill_budget_s`` <= D, clears the slip on an abstention or a scratch of its horse, and at D
submits only a slip whose confirm screen showed the committed ticket, its intent (PREPARED, then
SUBMITTING) durable before the click. A race's intent in any state but REJECTED blocks a further
submit of it under the policy; open intents are reconciled against 投票内容照会 first.

Replays: ``replay_event_log`` runs a logged day's observations through the same session code with
the slip simulated; ``replay_history`` runs history boards under arrival scenarios (each race in
its own fold, boards never mixed across scenarios), settles the committed, simulated-accepted
tickets at the final Win dividend, uncapped unless ``cap_yen`` is passed (#1162), and
``record_history_replay`` writes one registry record per scenario, read by the leaderboard as
'<family>/<policy>@timed:<scenario>'. Until #1135's pooled forecast lands, the forecast is #1091's
carried v2 T-6 forecast, named as such in every revision and record. Spec:
docs/specs/timed-policy.md.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

from horsetrack.core import paths
from horsetrack.core.config import load_country_yaml
from horsetrack.core.eval.folds import Fold
from horsetrack.core.eval.holdout import _git_sha
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord
from horsetrack.countries.japan.bets import pat
from horsetrack.countries.japan.board.availability import board_available, minute_of

log = logging.getLogger(__name__)

UTC = timezone.utc
JST = timezone(timedelta(hours=9))
COUNTRY = "japan"
TICKET = 1153
HYPOTHESIS_ID = "P1153"
POOL = "WIN"
PLAYABLE_FROM = timedelta(minutes=6)  # boards stamped before post - 6 min feed the money path only
CI_LEVEL = 0.95  # each bound one-sided (docs/specs/leaderboard.md)
Z_ONE_SIDED = 1.6448536269514722  # norm.ppf(0.95)
DEVELOPMENT = "development"
SCENARIO_KINDS = ("nominal", "adverse")

# Why a committed race has no submitted (or, simulated, accepted) ticket.
SKIP_NO_BOARD = "no_board"  # no playable board out by D
SKIP_ABSTAIN = "abstain"  # the committed revision flags no runner
SKIP_NO_TIME = "no_time"  # the slip does not hold the committed ticket: no time to re-fill it
SKIP_UNCHECKED = "unchecked"  # the committed ticket's confirm screen did not show it
SKIP_BLOCKED = "blocked"  # an intent of the race under the policy already holds it
SKIP_LATE = "late"  # the actor reached the race after D: no click starts after D
SKIP_REJECTED = "rejected"  # 即PAT refused the purchase at the click
SKIP_NO_RESULT = "no_result"  # a history race without a final Win dividend
SKIP_CAP = "cap"  # past a replay's day cap, when one is passed

# A placement intent's states (#1146's): written durable, never rewritten.
PREPARED, SUBMITTING, CONFIRMED, REJECTED, UNKNOWN = (
    "prepared",
    "submitting",
    "confirmed",
    "rejected",
    "unknown",
)
_MAY_HAVE_MOVED = (SUBMITTING, CONFIRMED, UNKNOWN)


# ---------------------------------------------------------------- the frozen values


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class TimedConfig:
    """The policy's frozen values: C = post - ``close_s``; D = C - ``margin_s`` (M, at least
    ``margin_floor_s`` > 0); ``fill_budget_s``, one fill's latency budget; the flag's
    ``edge_margin`` and Win's ``payout_rate``."""

    version: str
    close_s: float
    margin_s: float
    margin_floor_s: float
    fill_budget_s: float
    edge_margin: float
    payout_rate: float

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError(f"version must be non-blank text: {self.version!r}")
        for name in (
            "close_s",
            "margin_s",
            "margin_floor_s",
            "fill_budget_s",
            "edge_margin",
            "payout_rate",
        ):
            if not _number(getattr(self, name)):
                raise ValueError(f"{name} must be a finite number: {getattr(self, name)!r}")
        if self.margin_floor_s <= 0:
            raise ValueError(f"margin_floor_s must be above 0: {self.margin_floor_s}")
        if self.margin_s < self.margin_floor_s:
            raise ValueError(f"margin_s {self.margin_s} is below its floor {self.margin_floor_s}")
        if self.close_s < 0 or self.fill_budget_s <= 0 or self.edge_margin < 0:
            raise ValueError("close_s >= 0, fill_budget_s > 0 and edge_margin >= 0 are required")
        if not 0 < self.payout_rate <= 1:
            raise ValueError(f"payout_rate must be in (0, 1]: {self.payout_rate}")

    @property
    def flag_ratio(self) -> float:
        """The p / q_final a runner must reach: (1 + edge_margin) / payout_rate."""
        return (1.0 + self.edge_margin) / self.payout_rate


def load_timed_config() -> TimedConfig:
    """``config/timed_policy.yaml``'s values, C's offset from betting.yaml's ``placer_close_s``."""
    raw = load_country_yaml(COUNTRY, "timed_policy")
    return TimedConfig(
        version=raw.get("version"),
        close_s=pat.load_placer_limits().close_s,
        margin_s=raw.get("margin_s"),
        margin_floor_s=raw.get("margin_floor_s"),
        fill_budget_s=raw.get("fill_budget_s"),
        edge_margin=raw.get("edge_margin"),
        payout_rate=raw.get("payout_rate"),
    )


@dataclass(frozen=True)
class PolicySpec:
    """The policy's name and its flat stake (yen), one Win ticket per race."""

    policy_id: str
    stake_yen: int

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError(f"policy_id must be non-blank text: {self.policy_id!r}")
        if type(self.stake_yen) is not int or self.stake_yen <= 0 or self.stake_yen % 100:
            raise ValueError(f"stake_yen must be a positive multiple of 100: {self.stake_yen!r}")


# ---------------------------------------------------------------- records


def _iso(at: datetime | None) -> str | None:
    return None if at is None else at.astimezone(UTC).isoformat()


def _time(value: Any) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value).astimezone(UTC)


def _aware(at: datetime | None, what: str) -> datetime | None:
    if at is None:
        return None
    if not isinstance(at, datetime) or at.utcoffset() is None:
        raise ValueError(f"{what} must be an aware datetime: {at!r}")
    return at.astimezone(UTC)


@dataclass(frozen=True)
class BoardObservation:
    """One Win board as the logger observed it (module docstring): ``odds`` {horse: price, None
    without one}, ``statuses`` {horse: status text, "SCR" a scratch}, ``available_utc`` when the
    policy may read it (live: the later of the response and the session's receipt of it; history:
    a scenario's simulated availability)."""

    race_id: str
    pool: str
    source: str
    stamp_utc: datetime
    odds: Mapping[int, float | None]
    statuses: Mapping[int, str]
    pool_total_yen: float | None
    request_start_utc: datetime | None
    response_utc: datetime | None
    available_utc: datetime | None
    scenario: str | None = None
    scenario_version: str | None = None

    def __post_init__(self) -> None:
        put = object.__setattr__  # normalised once, so a logged board reads back equal
        for name in ("stamp_utc", "request_start_utc", "response_utc", "available_utc"):
            put(self, name, _aware(getattr(self, name), name))
        if self.stamp_utc is None:
            raise ValueError(f"{self.race_id}: a board needs its stamp")
        put(self, "odds", {int(h): None if v is None else float(v) for h, v in self.odds.items()})
        put(self, "statuses", {int(h): str(s) for h, s in self.statuses.items()})
        total = self.pool_total_yen
        put(self, "pool_total_yen", None if total is None else float(total))

    @cached_property
    def content_hash(self) -> str:
        """The race, pool, stamp, prices, statuses and pool total; never the poll's times."""
        content = [
            self.race_id,
            self.pool,
            _iso(self.stamp_utc),
            sorted([h, v] for h, v in self.odds.items()),
            sorted([h, s] for h, s in self.statuses.items()),
            self.pool_total_yen,
        ]
        return hashlib.sha256(json.dumps(content, separators=(",", ":")).encode()).hexdigest()

    @property
    def board_id(self) -> str:
        """Stable across polls and processes: another stamp or other content, another id."""
        return (
            f"{self.race_id}|{self.pool}|{self.stamp_utc:%Y%m%dT%H%M%SZ}|{self.content_hash[:16]}"
        )


@dataclass(frozen=True)
class BoardSelection:
    """A board #1141's rule picked for a race at ``decision_utc`` (``playable`` from post - 6)."""

    race_id: str
    board_id: str
    stamp_utc: datetime
    available_utc: datetime
    decision_utc: datetime
    playable: bool


@dataclass(frozen=True)
class ForecastInput:
    """What the forecast reads: the decision board's priced runners and the money path's
    features ({name: {horse: value}}); ``fold`` the race's fold's ``test_start`` in a history
    replay, None live."""

    race_id: str
    board_id: str
    stamp_utc: datetime
    decision_utc: datetime
    age_s: float
    odds: Mapping[int, float]
    features: Mapping[str, Mapping[int, float | None]]
    fold: date | None = None


class Forecast(Protocol):
    """Any callable with a ``name``, returning ``(p, q_final)`` {horse: value} for a board."""

    name: str

    def __call__(
        self, inputs: ForecastInput
    ) -> tuple[Mapping[int, float], Mapping[int, float]]: ...


@dataclass(frozen=True)
class DecisionRevision:
    """One scoring of a race's decision board (``committed`` only at D); ``odds`` the board's
    priced runners, ``skip`` set on a committed revision without a ticket."""

    revision_id: str
    race_id: str
    policy_id: str
    decision_utc: datetime
    board_id: str | None
    stamp_utc: datetime | None
    age_s: float | None
    odds: Mapping[int, float]
    p: Mapping[int, float]
    q_final: Mapping[int, float]
    features: Mapping[str, Mapping[int, float | None]]
    flags: tuple[int, ...]
    ticket: int | None
    committed: bool
    skip: str | None
    forecast: str
    config_version: str


@dataclass(frozen=True)
class PlacementIntent:
    """One line of a race's placement under the policy (#1146's states), never rewritten."""

    race_id: str
    policy_id: str
    horse_no: int
    stake_yen: int
    state: str
    receipt_no: str | None = None
    revision_id: str | None = None
    at_utc: datetime | None = None
    note: str | None = None


@dataclass(frozen=True)
class DayResult:
    """A day's revisions in order, each race's committed revision and skip (None: submitted, or
    simulated accepted) and the policy's stake that may have moved money that day."""

    revisions: tuple[DecisionRevision, ...]
    commits: Mapping[str, DecisionRevision]
    skips: Mapping[str, str | None]
    staked_yen: int


# ---------------------------------------------------------------- the flag and the money path


def flag(
    p: Mapping[int, float], q_final: Mapping[int, float], priced: Iterable[int], config: TimedConfig
) -> tuple[tuple[int, ...], int | None]:
    """The priced runners with p / q_final >= ``config.flag_ratio`` (by number) and the ticket:
    the highest ratio, a tie to the lower number; None when none is flagged."""
    need, ratios = config.flag_ratio, {}
    for horse in priced:
        chance, crowd = p.get(horse), q_final.get(horse)
        if not (_number(chance) and _number(crowd)) or crowd <= 0:
            continue
        if chance / crowd >= need:
            ratios[horse] = chance / crowd
    if not ratios:
        return (), None
    return tuple(sorted(ratios)), min(ratios, key=lambda h: (-ratios[h], h))


def _money(odds: Mapping[int, float], total: float | None) -> dict[int, float] | None:
    """Each priced runner's Win money: the pool total x (1/odds_i) / sum of 1/odds_j."""
    inverse = {h: 1.0 / o for h, o in odds.items() if _number(o) and o > 0}
    if total is None or not _number(total) or not inverse:
        return None
    whole = sum(inverse.values())
    return {h: total * v / whole for h, v in inverse.items()}


def _slope(now: Mapping | None, before: Mapping | None, horse: int, gap_s: float) -> float | None:
    a = None if now is None else now.get(horse)
    b = None if before is None else before.get(horse)
    return None if a is None or b is None or gap_s <= 0 else (a - b) / gap_s


@dataclass(frozen=True)
class _PathEntry:
    """A board the selector picked: its priced odds, money, and the money's velocity and
    acceleration against the board picked before it."""

    obs: BoardObservation
    odds: dict[int, float]
    money: dict[int, float] | None
    velocity: dict[int, float | None]
    acceleration: dict[int, float | None]
    playable: bool

    def features(self) -> dict[str, dict[int, float | None]]:
        money = self.money or {}
        return {
            "money_yen": {h: money.get(h) for h in sorted(self.odds)},
            "money_velocity": {h: self.velocity.get(h) for h in sorted(self.odds)},
            "money_acceleration": {h: self.acceleration.get(h) for h in sorted(self.odds)},
        }


def _rows(obs: BoardObservation) -> list[dict[str, Any]]:
    """The observation as #1141's rows: one per runner, out at its availability."""
    base = {
        "race_id": obs.race_id,
        "pool": obs.pool,
        "source_update_utc": obs.stamp_utc,
        "fetched_utc": obs.available_utc,
    }
    horses = sorted(set(obs.odds) | set(obs.statuses))
    return [
        {**base, "combination": str(h), "odds": obs.odds.get(h), "status_raw": obs.statuses.get(h)}
        for h in horses
    ]


def _forecast_name(forecast: Any) -> str:
    name = getattr(forecast, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"the forecast needs a non-blank name: {forecast!r}")
    return name


def _numbers(values: Mapping) -> dict[int, float]:
    return {int(h): float(v) for h, v in values.items()}


# ---------------------------------------------------------------- the decision loop


class DecisionLoop:
    """One race's decisions (module docstring): ``observe`` each Win observation in
    availability order, ``commit`` at D; ``revisions`` every revision made."""

    def __init__(
        self,
        race_id: str,
        post_utc: datetime,
        *,
        spec: PolicySpec,
        forecast: Forecast,
        config: TimedConfig,
        close_utc: datetime | None = None,
        fold: date | None = None,
    ) -> None:
        self.race_id = race_id
        self.post_utc = _aware(post_utc, "post_utc")
        self.spec, self.forecast, self.config, self.fold = spec, forecast, config, fold
        self.forecast_name = _forecast_name(forecast)
        close = _aware(close_utc, "close_utc")
        self.close_utc = close or self.post_utc - timedelta(seconds=config.close_s)
        self.cutoff_utc = self.close_utc - timedelta(seconds=config.margin_s)
        self.playable_from = self.post_utc - PLAYABLE_FROM
        self.revisions: list[DecisionRevision] = []
        self.selections: list[BoardSelection] = []
        self._seen: list[BoardObservation] = []
        self._rows: list[dict[str, Any]] = []
        self._path: list[_PathEntry] = []
        self._key: tuple | None = None
        self._at: datetime | None = None
        self._committed: DecisionRevision | None = None

    @property
    def committed(self) -> DecisionRevision | None:
        return self._committed

    def observe(self, obs: BoardObservation) -> DecisionRevision | None:
        """A revision when the board picked at ``obs``'s availability is a new playable board,
        else None (module docstring)."""
        if self._committed is not None or obs.race_id != self.race_id or obs.pool != POOL:
            return None
        if obs.available_utc is None:
            raise ValueError(f"{obs.board_id}: no availability (a history row needs a scenario)")
        if obs.available_utc > self.cutoff_utc:
            return None  # out after D: never read
        at = obs.available_utc if self._at is None else max(obs.available_utc, self._at)
        self._at = at
        self._seen.append(obs)
        self._rows.extend(_rows(obs))
        entry, changed = self._select(at)
        if entry is None or not changed or not entry.playable:
            return None
        return self._revise(entry, at, committed=False)

    def commit(self) -> DecisionRevision:
        """The revision frozen at D: the board picked once more, scored with its age at D."""
        if self._committed is None:
            at = self.cutoff_utc
            entry, _ = self._select(at)
            if entry is None or not entry.playable:
                self._committed = self._no_board(at)
            else:
                self._committed = self._revise(entry, at, committed=True)
        return self._committed

    def _select(self, at: datetime) -> tuple[_PathEntry | None, bool]:
        """#1141's pick at ``at`` (the stamp cutoff ``at`` too), extending the money path when
        it is new: (the path's last entry, whether the pick changed)."""
        picked = board_available(self._rows, self.race_id, POOL, at, lag_s=0.0, cutoff_utc=at)
        if picked.stamp_utc is None:
            return None, False
        same = [o for o in self._seen if minute_of(o.stamp_utc) == picked.stamp_utc]
        obs = [o for o in same if o.available_utc <= at][-1]  # the latest poll of the board
        odds = _numbers(picked.odds)
        key = (obs.board_id, tuple(sorted(odds.items())))
        if key == self._key:
            return self._path[-1], False
        self._key = key
        if self._path and self._path[-1].obs.stamp_utc == obs.stamp_utc:
            self._path.pop()  # the same stamp with other content replaces its entry
        prev = self._path[-1] if self._path else None
        money = _money(odds, obs.pool_total_yen)
        velocity: dict[int, float | None] = {}
        acceleration: dict[int, float | None] = {}
        if prev is not None:
            gap = (obs.stamp_utc - prev.obs.stamp_utc).total_seconds()
            velocity = {h: _slope(money, prev.money, h, gap) for h in odds}
            acceleration = {h: _slope(velocity, prev.velocity, h, gap) for h in odds}
        playable = obs.stamp_utc >= self.playable_from
        entry = _PathEntry(obs, odds, money, velocity, acceleration, playable)
        self._path.append(entry)
        self.selections.append(
            BoardSelection(
                self.race_id, obs.board_id, obs.stamp_utc, obs.available_utc, at, playable
            )
        )
        return entry, True

    def _revision_id(self, at: datetime, board_id: str | None, committed: bool) -> str:
        parts = [self.race_id, self.spec.policy_id, len(self.revisions), _iso(at), board_id]
        parts += [committed, self.forecast_name, self.config.version]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:20]

    def _revise(self, entry: _PathEntry, at: datetime, *, committed: bool) -> DecisionRevision:
        obs = entry.obs
        age = (at - obs.stamp_utc).total_seconds()
        features = entry.features()
        inputs = ForecastInput(
            race_id=self.race_id,
            board_id=obs.board_id,
            stamp_utc=obs.stamp_utc,
            decision_utc=at,
            age_s=age,
            odds=dict(entry.odds),
            features={name: dict(values) for name, values in features.items()},
            fold=self.fold,
        )
        p, q_final = (_numbers(x) for x in self.forecast(inputs))
        flags, ticket = flag(p, q_final, entry.odds, self.config)
        revision = DecisionRevision(
            revision_id=self._revision_id(at, obs.board_id, committed),
            race_id=self.race_id,
            policy_id=self.spec.policy_id,
            decision_utc=at,
            board_id=obs.board_id,
            stamp_utc=obs.stamp_utc,
            age_s=age,
            odds=dict(entry.odds),
            p=p,
            q_final=q_final,
            features=features,
            flags=flags,
            ticket=ticket,
            committed=committed,
            skip=SKIP_ABSTAIN if committed and ticket is None else None,
            forecast=self.forecast_name,
            config_version=self.config.version,
        )
        self.revisions.append(revision)
        return revision

    def _no_board(self, at: datetime) -> DecisionRevision:
        revision = DecisionRevision(
            revision_id=self._revision_id(at, None, True),
            race_id=self.race_id,
            policy_id=self.spec.policy_id,
            decision_utc=at,
            board_id=None,
            stamp_utc=None,
            age_s=None,
            odds={},
            p={},
            q_final={},
            features={},
            flags=(),
            ticket=None,
            committed=True,
            skip=SKIP_NO_BOARD,
            forecast=self.forecast_name,
            config_version=self.config.version,
        )
        self.revisions.append(revision)
        return revision


@dataclass
class _SimSlip:
    """The slip simulated on decision times (shadow and replays): an abstention or a scratch of
    its horse clears it; a new ticket is filled when its revision's time + the fill budget is by
    D; at D it is accepted only when it holds the committed ticket."""

    cutoff: datetime
    budget: timedelta
    horse: int | None = None

    def revise(self, revision: DecisionRevision) -> None:
        if self.horse is not None and (revision.ticket is None or self.horse not in revision.odds):
            self.horse = None
        ticket = revision.ticket
        if ticket is not None and ticket != self.horse:
            if revision.decision_utc + self.budget <= self.cutoff:
                self.horse = ticket

    def settle(self, commit: DecisionRevision) -> str | None:
        if commit.skip is not None:
            return commit.skip
        return None if commit.ticket == self.horse else SKIP_NO_TIME


# ---------------------------------------------------------------- the event log


def event_log_path(day: date) -> Path:
    """The day's append-only event log, ``$HORSETRACK_DATA_DIR/timed_policy/japan/<day>.jsonl``
    (the policy's own, never the owner's bet log)."""
    return paths.data_dir() / "timed_policy" / COUNTRY / f"{day.isoformat()}.jsonl"


def _plain(value: Any) -> Any:
    """``value`` as JSON: times in ISO, keys as text, tuples as lists."""
    if isinstance(value, datetime):
        return _iso(value)
    if isinstance(value, date):
        return value.isoformat()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _append(day: date, record: Mapping[str, Any], *, durable: bool = False) -> None:
    path = event_log_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_plain(record), ensure_ascii=False, sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        if durable:
            os.fsync(handle.fileno())


def _read_log(day: date) -> list[dict[str, Any]]:
    """The day's records in the order written; a torn line (a process killed mid-write) is
    skipped with a warning."""
    path = event_log_path(day)
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            log.warning("%s line %d does not parse: skipped", path, number)
    return records


def _observation_from(raw: Mapping[str, Any]) -> BoardObservation:
    return BoardObservation(
        race_id=raw["race_id"],
        pool=raw["pool"],
        source=raw["source"],
        stamp_utc=_time(raw["stamp_utc"]),
        odds=raw["odds"],
        statuses=raw["statuses"],
        pool_total_yen=raw["pool_total_yen"],
        request_start_utc=_time(raw.get("request_start_utc")),
        response_utc=_time(raw.get("response_utc")),
        available_utc=_time(raw.get("available_utc")),
        scenario=raw.get("scenario"),
        scenario_version=raw.get("scenario_version"),
    )


def read_intents(day: date) -> list[PlacementIntent]:
    """The day's placement intents in the order written, from the policy's event log."""
    return [
        PlacementIntent(
            race_id=r["race_id"],
            policy_id=r["policy_id"],
            horse_no=int(r["horse_no"]),
            stake_yen=int(r["stake_yen"]),
            state=r["state"],
            receipt_no=r.get("receipt_no"),
            revision_id=r.get("revision_id"),
            at_utc=_time(r.get("at_utc")),
            note=r.get("note"),
        )
        for r in _read_log(day)
        if r.get("kind") == "intent"
    ]


# ---------------------------------------------------------------- the session


@dataclass
class _Race:
    loop: DecisionLoop
    sim: _SimSlip
    revision: DecisionRevision | None = None  # the latest
    commit: DecisionRevision | None = None
    skip: str | None = None
    blocked: bool = False
    logged: int = 0  # selections written to the log

    @property
    def order(self) -> tuple[datetime, str]:
        return self.loop.cutoff_utc, self.loop.race_id


class TimedSession:
    """One race day on the logger's feed (module docstring): shadow without ``driver``, else one
    serialised placement actor on a driver handed over logged in."""

    def __init__(
        self,
        day: date,
        races: Mapping[str, datetime],
        *,
        spec: PolicySpec,
        forecast: Forecast,
        clock: Any,
        config: TimedConfig | None = None,
        driver: Any = None,
        closes: Mapping[str, datetime] | None = None,
    ) -> None:
        self.day, self.spec, self.forecast, self.clock, self.driver = (
            day,
            spec,
            forecast,
            clock,
            driver,
        )
        self.config = load_timed_config() if config is None else config
        self.closes = {r: _aware(c, "close") for r, c in (closes or {}).items()}
        budget = timedelta(seconds=self.config.fill_budget_s)
        self._races: dict[str, _Race] = {}
        for race_id, post in races.items():
            loop = DecisionLoop(
                race_id,
                post,
                spec=spec,
                forecast=forecast,
                config=self.config,
                close_utc=self.closes.get(race_id),
            )
            self._races[race_id] = _Race(loop, _SimSlip(loop.cutoff_utc, budget))
        self._revisions: list[DecisionRevision] = []
        self._slip: tuple[str, int] | None = None  # (race, horse) on a checked confirm screen
        self._refused: set[tuple[str, int]] = set()  # fills whose confirm screen was not the bet
        self._logging = True

    # -------------------------------------------------- the run

    def run(self, feed: Any) -> DayResult:
        """Every observation to its race's loop, each race committed at its D in (D, race)
        order, after every observation out by D and before any out after it."""
        self._log(
            {
                "kind": "session",
                "mode": "shadow" if self.driver is None else "driver",
                "policy_id": self.spec.policy_id,
                "stake_yen": self.spec.stake_yen,
                "forecast": _forecast_name(self.forecast),
                "config": dataclasses.asdict(self.config),
                "races": {r: x.loop.post_utc for r, x in self._races.items()},
                "closes": self.closes,
                "started_utc": self.clock.now(),
            }
        )
        if self.driver is not None:
            self._reconcile()
            held = self._reservations()
            for race_id, race in self._races.items():
                race.blocked = race_id in held
        pending = sorted(self._races.values(), key=lambda r: r.order)
        while pending:
            obs = feed.poll(pending[0].loop.cutoff_utc)
            if obs is None:
                now = self.clock.now()
                while pending and pending[0].loop.cutoff_utc <= now:
                    self._commit(pending.pop(0))
                continue
            if obs.available_utc is None:  # live: at the hand-over, never before its response
                now = self.clock.now()
                available = now if obs.response_utc is None else max(obs.response_utc, now)
                obs = dataclasses.replace(obs, available_utc=available)
            self._log({"kind": "observation", **_plain(obs), "board_id": obs.board_id})
            while pending and pending[0].loop.cutoff_utc < obs.available_utc:
                self._commit(pending.pop(0))
            race = self._races.get(obs.race_id)
            if race is not None and race.commit is None:
                self._observe(race, obs)
        return self._result()

    def _log(self, record: Mapping[str, Any], *, durable: bool = False) -> None:
        if self._logging:
            _append(self.day, record, durable=durable)

    def _log_progress(self, race: _Race, revision: DecisionRevision | None) -> None:
        for selection in race.loop.selections[race.logged :]:
            self._log({"kind": "selection", **_plain(selection)})
        race.logged = len(race.loop.selections)
        if revision is not None:
            self._revisions.append(revision)
            self._log({"kind": "revision", **_plain(revision)})

    def _observe(self, race: _Race, obs: BoardObservation) -> None:
        revision = race.loop.observe(obs)
        self._log_progress(race, revision)
        if revision is None:
            return
        race.revision = revision
        if self.driver is None:
            race.sim.revise(revision)
            return
        if self._slip is not None and self._slip[0] == revision.race_id:
            if revision.ticket is None or self._slip[1] not in revision.odds:
                self._cancel()  # an abstention or a scratch of the slip's horse: at once
        self._tend()

    def _commit(self, race: _Race) -> None:
        revision = race.loop.commit()
        self._log_progress(race, revision)
        race.commit = revision
        race.skip = race.sim.settle(revision) if self.driver is None else self._settle(revision)
        self._log(
            {
                "kind": "settle",
                "race_id": revision.race_id,
                "policy_id": self.spec.policy_id,
                "revision_id": revision.revision_id,
                "ticket": revision.ticket,
                "skip": race.skip,
                "at_utc": self.clock.now(),
            }
        )
        if self.driver is not None:
            self._tend()

    def _result(self) -> DayResult:
        races = self._races
        if self.driver is None:
            staked = sum(self.spec.stake_yen for r in races.values() if r.skip is None)
        else:
            held = self._reservations().values()
            staked = sum(i.stake_yen for i in held if i.state in _MAY_HAVE_MOVED)
        return DayResult(
            revisions=tuple(self._revisions),
            commits={race_id: r.commit for race_id, r in races.items()},
            skips={race_id: r.skip for race_id, r in races.items()},
            staked_yen=staked,
        )

    # -------------------------------------------------- the placement actor

    def _reservations(self) -> dict[str, PlacementIntent]:
        """Each race's latest intent under the policy, from any process; a race whose latest is
        not REJECTED is reserved."""
        last: dict[str, PlacementIntent] = {}
        for intent in read_intents(self.day):
            if intent.policy_id == self.spec.policy_id:
                last[intent.race_id] = intent
        return {r: i for r, i in last.items() if i.state != REJECTED}

    def _intent(self, base: Mapping[str, Any], state: str, **extra: Any) -> None:
        intent = PlacementIntent(**base, state=state, at_utc=self.clock.now(), **extra)
        self._log({"kind": "intent", **_plain(intent)}, durable=True)

    def _cancel(self) -> None:
        try:
            self.driver.cancel()
        except Exception as exc:  # nothing was submitted; the next fill starts a new slip
            log.warning("the slip was not cancelled cleanly: %s", type(exc).__name__)
        self._slip = None

    def _fill(self, race_id: str, horse: int) -> None:
        """Open the race's Win slip for ``horse`` to the confirm screen and check it; a screen
        that is not the bet is cancelled and that (race, horse) not filled again."""
        if self._slip is not None:
            self._cancel()
        stake, start, wrong = self.spec.stake_yen, self.clock.now(), None
        try:
            self.driver.open_win_slip(race_id)
            self.driver.fill(horse, stake)
            wrong = pat._mismatch(self.driver.reach_confirm(stake), race_id, horse, stake)
        except Exception as exc:
            wrong = f"the slip was not filled ({type(exc).__name__})"
        self._log(
            {
                "kind": "fill",
                "race_id": race_id,
                "horse_no": horse,
                "start_utc": start,
                "ready_utc": self.clock.now(),
                "wrong": wrong,
            }
        )
        if wrong is None:
            self._slip = (race_id, horse)
        else:
            self._refused.add((race_id, horse))
            self._cancel()

    def _tend(self) -> None:
        """The slip for the most urgent open race (earliest D) with a provisional ticket: kept
        when it holds it; filled when now + the fill budget is by D (another race's slip
        cancelled first); a race's own changed slip kept when there is no time."""
        now = self.clock.now()
        budget = timedelta(seconds=self.config.fill_budget_s)
        for race in sorted(self._races.values(), key=lambda r: r.order):
            revision = race.revision
            if race.commit is not None or race.blocked or revision is None:
                continue
            want = (revision.race_id, revision.ticket)
            if revision.ticket is None or want in self._refused:
                continue
            if self._slip == want:
                return
            if now + budget <= race.loop.cutoff_utc:
                self._fill(*want)
                return
            if self._slip is not None and self._slip[0] == revision.race_id:
                return

    def _settle(self, commit: DecisionRevision) -> str | None:
        """At D: submit the committed ticket when the checked slip holds it, else a skip; the
        race's slip is cleared either way."""
        race_id = commit.race_id
        try:
            if commit.skip is not None:
                return commit.skip
            if race_id in self._reservations():
                return SKIP_BLOCKED
            if self._slip != (race_id, commit.ticket):
                return SKIP_UNCHECKED if (race_id, commit.ticket) in self._refused else SKIP_NO_TIME
            if self.clock.now() > commit.decision_utc:
                return SKIP_LATE
            return self._submit(commit)
        finally:
            if self._slip is not None and self._slip[0] == race_id:
                self._cancel()

    def _submit(self, commit: DecisionRevision) -> str | None:
        """PREPARED and SUBMITTING durable, the clock once more, the click, then CONFIRMED (the
        history shows exactly one entry under the receipt), REJECTED (``PatRejected``) or
        UNKNOWN. Nothing is retried."""
        horse, stake = int(commit.ticket), self.spec.stake_yen
        base = {
            "race_id": commit.race_id,
            "policy_id": self.spec.policy_id,
            "horse_no": horse,
            "stake_yen": stake,
            "revision_id": commit.revision_id,
        }
        self._intent(base, PREPARED)
        self._intent(base, SUBMITTING)
        if self.clock.now() > commit.decision_utc:
            self._intent(base, REJECTED, note="not clicked: the cutoff passed")
            return SKIP_LATE
        try:
            receipt = str(self.driver.submit())
        except pat.PatRejected as exc:
            self._intent(base, REJECTED, note=str(exc) or "即PAT refused the purchase")
            return SKIP_REJECTED
        except Exception as exc:
            self._intent(base, UNKNOWN, note=f"the submit raised {type(exc).__name__}")
            return None
        except BaseException as exc:  # money may have moved: recorded before it goes on
            self._intent(base, UNKNOWN, note=f"interrupted ({type(exc).__name__}) at the click")
            raise
        self._slip = None
        try:
            mine = [p for p in self.driver.history() if str(p.receipt_no).strip() == receipt]
            ok = len(mine) == 1 and _bet_of(mine[0]) == (commit.race_id, POOL, str(horse), stake)
            note = None if ok else f"投票内容照会 does not show 受付番号 {receipt} as submitted"
        except Exception as exc:
            ok, note = False, f"投票内容照会 raised {type(exc).__name__}"
        self._intent(base, CONFIRMED if ok else UNKNOWN, receipt_no=receipt, note=note)
        return None

    def _reconcile(self) -> None:
        """Each open intent (SUBMITTING without an outcome, UNKNOWN) against 投票内容照会:
        exactly one entry of its race, Win, horse and stake that no confirmed intent claims (and
        under its receipt, when one was recorded) gives CONFIRMED; else a SUBMITTING becomes
        UNKNOWN and an UNKNOWN stays."""
        pending = [i for i in self._reservations().values() if i.state in (SUBMITTING, UNKNOWN)]
        if not pending:
            return
        try:
            history = list(self.driver.history())
        except Exception as exc:  # unread: every open intent stays reserved
            log.warning("投票内容照会 was not read (%s): nothing reconciled", type(exc).__name__)
            history = []
        intents = read_intents(self.day)
        claimed = {i.receipt_no for i in intents if i.state == CONFIRMED and i.receipt_no}
        for intent in pending:
            want = (intent.race_id, POOL, str(intent.horse_no), intent.stake_yen)
            found = [
                p
                for p in history
                if _bet_of(p) == want
                and str(p.receipt_no).strip() not in claimed
                and intent.receipt_no in (None, str(p.receipt_no).strip())
            ]
            base = {
                "race_id": intent.race_id,
                "policy_id": intent.policy_id,
                "horse_no": intent.horse_no,
                "stake_yen": intent.stake_yen,
                "revision_id": intent.revision_id,
            }
            if len(found) == 1:
                receipt = str(found[0].receipt_no).strip()
                claimed.add(receipt)
                note = "reconciled from 投票内容照会"
                self._intent(base, CONFIRMED, receipt_no=receipt, note=note)
            elif intent.state == SUBMITTING:
                note = f"not reconciled: 投票内容照会 shows {len(found)} unclaimed entries of it"
                self._intent(base, UNKNOWN, receipt_no=intent.receipt_no, note=note)


def _bet_of(purchase: Any) -> tuple[str, str, str, int]:
    return (
        purchase.race_id,
        purchase.pool,
        str(purchase.combination).strip(),
        int(purchase.stake_yen),
    )


# ---------------------------------------------------------------- replays


class _ReplayClock:
    def __init__(self, start: datetime) -> None:
        self.t = start

    def now(self) -> datetime:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += timedelta(seconds=seconds)


class _LoggedFeed:
    """Logged observations delivered in availability order on a replay clock."""

    def __init__(self, clock: _ReplayClock, observations: Sequence[BoardObservation]) -> None:
        self.clock = clock
        self.queue = list(observations)

    def poll(self, until: datetime) -> BoardObservation | None:
        if self.queue and self.queue[0].available_utc <= max(until, self.clock.t):
            obs = self.queue.pop(0)
            self.clock.t = max(self.clock.t, obs.available_utc)
            return obs
        self.clock.t = max(self.clock.t, until)
        return None


def replay_event_log(
    day: date, *, spec: PolicySpec, forecast: Forecast, config: TimedConfig | None = None
) -> DayResult:
    """The day's logged observations, in their logged availability order, through the same
    session code with the slip simulated; the forecast re-scores every board (no logged decision
    is read back) and nothing is written."""
    races: dict[str, datetime] = {}
    closes: dict[str, datetime] = {}
    observations = []
    for record in _read_log(day):
        if record.get("kind") == "session":
            races.update({r: _time(t) for r, t in record["races"].items()})
            closes.update({r: _time(t) for r, t in (record.get("closes") or {}).items()})
        elif record.get("kind") == "observation":
            observations.append(_observation_from(record))
    observations.sort(key=lambda o: o.available_utc)  # stable: the logged order breaks ties
    times = [o.available_utc for o in observations] + list(races.values())
    clock = _ReplayClock(min(times) - timedelta(hours=1) if times else datetime.now(UTC))
    session = TimedSession(
        day, races, spec=spec, forecast=forecast, clock=clock, config=config, closes=closes
    )
    session._logging = False
    return session.run(_LoggedFeed(clock, observations))


@dataclass(frozen=True)
class Scenario:
    """A whole-board arrival scenario: every board of a race out ``lag_s`` after its stamp."""

    name: str
    kind: str
    version: str
    lag_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"a scenario needs a name: {self.name!r}")
        if self.kind not in SCENARIO_KINDS:
            raise ValueError(f"kind must be one of {SCENARIO_KINDS}: {self.kind!r}")
        if not _number(self.lag_s) or self.lag_s < 0:
            raise ValueError(f"lag_s must be a finite number >= 0: {self.lag_s!r}")


def scenario_observations(
    boards: Iterable[BoardObservation], scenario: Scenario
) -> list[BoardObservation]:
    """History rows with the scenario's simulated availability, name and version; ids kept."""
    lag = timedelta(seconds=scenario.lag_s)
    return [
        dataclasses.replace(
            b,
            available_utc=b.stamp_utc + lag,
            scenario=scenario.name,
            scenario_version=scenario.version,
        )
        for b in boards
    ]


@dataclass(frozen=True)
class ScenarioOutcome:
    """One race under one scenario: its committed board and ticket, its skip, and the stake and
    payout settled at the final Win dividend (0 unless settled)."""

    race_id: str
    scenario: str
    kind: str
    fold: date | None
    board_id: str | None
    ticket: int | None
    skip: str | None
    stake_yen: int
    payout_yen: float
    race_day: date
    revision_id: str


@dataclass(frozen=True)
class HistoryReplay:
    outcomes: tuple[ScenarioOutcome, ...]
    scenarios: tuple[Scenario, ...]
    forecast: str
    policy_id: str
    stake_yen: int
    config: TimedConfig
    cap_yen: int | None
    sources: tuple[str, ...]


def race_day(race_id: str, post_utc: datetime | None = None) -> date:
    """A race's day: its race_id's (JST) date, else its post's JST date."""
    try:
        return date.fromisoformat(race_id.split(":")[1])
    except (IndexError, ValueError):
        if post_utc is None:
            raise
        return post_utc.astimezone(JST).date()


def _fold_start(day: date, folds: Sequence[Fold]) -> date | None:
    return next((f.test_start for f in folds if f.test_start <= day <= f.test_end), None)


def replay_history(
    boards: Iterable[BoardObservation],
    races: Mapping[str, datetime],
    *,
    scenarios: Sequence[Scenario],
    forecast: Forecast,
    spec: PolicySpec,
    config: TimedConfig,
    dividends: Mapping[str, Mapping[int, float]],
    folds: Sequence[Fold] = (),
    cap_yen: int | None = None,
) -> HistoryReplay:
    """Each race under each scenario through the decision loop and the simulated slip (module
    docstring); a day cap per scenario and race day, in D order, only with ``cap_yen``."""
    by_race: dict[str, list[BoardObservation]] = {}
    for b in boards:
        by_race.setdefault(b.race_id, []).append(b)
    days = {r: race_day(r, _aware(p, "post_utc")) for r, p in races.items()}
    fold_of = {r: _fold_start(d, folds) for r, d in days.items()}
    budget = timedelta(seconds=config.fill_budget_s)
    outcomes = []
    for scenario in scenarios:
        loops = [
            DecisionLoop(r, p, spec=spec, forecast=forecast, config=config, fold=fold_of[r])
            for r, p in races.items()
        ]
        staked: dict[date, int] = {}
        for loop in sorted(loops, key=lambda x: (x.cutoff_utc, x.race_id)):
            race = loop.race_id
            slip = _SimSlip(loop.cutoff_utc, budget)
            seen = scenario_observations(by_race.get(race, ()), scenario)
            for obs in sorted(seen, key=lambda o: o.available_utc):
                revision = loop.observe(obs)
                if revision is not None:
                    slip.revise(revision)
            commit = loop.commit()
            skip, stake, payout = slip.settle(commit), 0, 0.0
            if skip is None and race not in dividends:
                skip = SKIP_NO_RESULT
            elif skip is None and cap_yen is not None:
                if staked.get(days[race], 0) + spec.stake_yen > cap_yen:
                    skip = SKIP_CAP
            if skip is None:
                stake = spec.stake_yen
                staked[days[race]] = staked.get(days[race], 0) + stake
                paid = {int(h): float(v) for h, v in dividends[race].items()}
                payout = paid.get(int(commit.ticket), 0.0) * stake / 100.0
            outcomes.append(
                ScenarioOutcome(
                    race_id=race,
                    scenario=scenario.name,
                    kind=scenario.kind,
                    fold=fold_of[race],
                    board_id=commit.board_id,
                    ticket=commit.ticket,
                    skip=skip,
                    stake_yen=stake,
                    payout_yen=payout,
                    race_day=days[race],
                    revision_id=commit.revision_id,
                )
            )
    sources = sorted({b.source for rows in by_race.values() for b in rows if b.race_id in races})
    return HistoryReplay(
        outcomes=tuple(outcomes),
        scenarios=tuple(scenarios),
        forecast=_forecast_name(forecast),
        policy_id=spec.policy_id,
        stake_yen=spec.stake_yen,
        config=config,
        cap_yen=cap_yen,
        sources=tuple(sources),
    )


# ---------------------------------------------------------------- registry records


def _meeting(race_id: str) -> str:
    return ":".join(race_id.split(":")[:3])


def _clustered_se(bets: Sequence[ScenarioOutcome]) -> float | None:
    """The return per ¥100's meeting-clustered standard error (the ratio's linearisation);
    None under two meetings."""
    sums: dict[str, list[float]] = {}
    for o in bets:
        cell = sums.setdefault(_meeting(o.race_id), [0.0, 0.0])
        cell[0] += o.stake_yen
        cell[1] += o.payout_yen
    g = len(sums)
    staked = sum(s for s, _ in sums.values())
    if g < 2 or staked <= 0:
        return None
    ratio = sum(p for _, p in sums.values()) / staked
    spread = sum((p - ratio * s) ** 2 for s, p in sums.values())
    return 100.0 * math.sqrt(g / (g - 1) * spread) / staked


def _scenario_record(
    replay: HistoryReplay, scenario: Scenario, family_id: str, sha: str
) -> RunRecord:
    mine = [o for o in replay.outcomes if o.scenario == scenario.name]
    bets = [o for o in mine if o.stake_yen > 0]
    staked = sum(o.stake_yen for o in bets)
    returned = sum(o.payout_yen for o in bets)
    n, races = len(bets), len(mine)
    metrics = []
    if staked > 0:
        value = 100.0 * returned / staked
        se = _clustered_se(bets)
        lo, hi = (
            (None, None) if se is None else (value - Z_ONE_SIDED * se, value + Z_ONE_SIDED * se)
        )
        metrics.append(FoldMetric(DEVELOPMENT, "return_per_100", value, lo, hi, n))
        if se is not None:
            metrics.append(FoldMetric(DEVELOPMENT, "se_per_100", se, None, None, n))
        meetings = len({_meeting(o.race_id) for o in bets})
        metrics.append(FoldMetric(DEVELOPMENT, "n_meetings", float(meetings), None, None, n))
    counts = {"n_races": races, "n_bets": n, "staked_yen": staked, "returned_yen": returned}
    for skip in sorted({o.skip for o in mine if o.skip is not None}):
        counts[f"n_skipped:{skip}"] = sum(o.skip == skip for o in mine)
    metrics += [FoldMetric(DEVELOPMENT, k, float(v), None, None, races) for k, v in counts.items()]
    config = replay.config
    rule = (
        f"Win, one ticket a race: each runner flagged at p / q_final >= (1 + {config.edge_margin})"
        f" / {config.payout_rate} on every board from post - 6 min, the top ratio committed at D ="
        f" C - {config.margin_s} s; arrivals {scenario.name} ({scenario.kind}, {scenario.lag_s} s"
        f" after the stamp); forecast {replay.forecast}"
    )
    return RunRecord(
        hypothesis_id=HYPOTHESIS_ID,
        family_id=family_id,
        variant=f"{replay.policy_id}@timed:{scenario.name}",
        ticket=TICKET,
        git_sha=sha,
        data_builds={},
        sources=replay.sources,
        fold_scheme="walk_forward" if any(o.fold for o in mine) else "none",
        components={"forecast": replay.forecast},
        params={
            "leaderboard": {
                "kind": "rule",
                "pool": POOL,
                "rule": rule,
                "selection": "decision_time",
                "payout_rate": config.payout_rate,
                "ci_level": CI_LEVEL,
                "n_unit": "bets",
            },
            "policy_id": replay.policy_id,
            "forecast": replay.forecast,
            "scenario": dataclasses.asdict(scenario),
            "stake_yen": replay.stake_yen,
            "cap_yen": replay.cap_yen,
            "config": dataclasses.asdict(config),
            "folds": sorted({o.fold.isoformat() for o in mine if o.fold is not None}),
        },
        metrics=tuple(metrics),
        status="scored",
        notes={
            "forecast": replay.forecast,
            "scenario": scenario.name,
            "run_utc": datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"),
        },
    )


def record_history_replay(
    replay: HistoryReplay, *, registry: Registry, family_id: str
) -> list[str]:
    """One registry record per scenario of ``replay``, naming it and the forecast, read by the
    leaderboard as '<family>/<policy>@timed:<scenario>' (selection decision_time, n in bets, the
    return per ¥100 at the final dividend). The family must be frozen first (the caller's
    ``freeze_family``)."""
    if registry.frozen_spec_hash(family_id) is None:
        raise ValueError(f"{family_id} is not frozen: freeze its spec before recording a replay")
    try:
        sha = _git_sha()
    except RuntimeError:
        sha = "unknown"
    records = [_scenario_record(replay, s, family_id, sha) for s in replay.scenarios]
    return registry.append_many(records)
