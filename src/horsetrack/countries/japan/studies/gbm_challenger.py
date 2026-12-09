"""The LightGBM challenger to #1294's ridge anchor (#1306, epic #1185).

One frozen family of LightGBM within-race softmax members (#1305's `models.gbm_softmax`), each
scored paired against the anchor, #1294's frozen ridge conditional logit (`win_return.MAIN_MODEL`),
on the anchor's own decisions, quarters, folds, fills, late tier and eligibility.

- `build_spec(anchor, configs=, rounds_grid=, native_nan=)`: the pre-registered spec, plain JSON:
  1 to MAX_CONFIGS LightGBM configs (simplest first), each a member, plus the native-NaN twin of
  one config (the one extra counted variant); the rounds grid; the anchor's family, the hash the
  registry froze it under and its model; every key of SAME_AS_ANCHOR copied unchanged; the frozen
  rules of comparison, selection, the money row and the export.
- `anchor_predictions(spec, decision)`: the anchor's out-of-fold p, read only from #1294's export
  of the frozen anchor (never the ridge itself).
- `fit_fold(train, test, ...)`: one member on one fold: the decision's declared fills fitted on
  `train` (the twin leaves NaN to LightGBM), the offset b ln q_d with ln q_d a feature, the
  rounds picked on inner chronological folds of `train` (`gbm_softmax.fit_rounds`) and refitted
  there; `ChallengerModel` persists the whole pipeline as JSON.
- `paired_log_loss`, `calibration_by_band`, `select`, `money_row`: the comparison per period
  with meeting-clustered bounds, calibration by odds band, the frozen selection rule and #1294's
  money protocol for one row, called through `win_return` at run time.
- `score_study(frames, spec=, registry=, git_sha=)`: refused (`SpecNotFrozen`) unless the
  registry holds `spec` and the anchor frozen; per decision #1294's eligibility, per quarter one
  fold per member (fold workers in threads, `workers`), the comparison and calibration, the
  chosen member's folds exported under `model_dir(decision)`, the money row when it wins, and one
  registry record per member x decision (failures included) plus the money row's.

The real run on the feature store is `studies.gbm_challenger_run`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm.basic import LightGBMError

from horsetrack.core import paths
from horsetrack.core.eval.bootstrap import paired_bootstrap
from horsetrack.core.eval.registry import FoldMetric, Registry, RunRecord, _spec_hash
from horsetrack.core.eval.reports import write_report
from horsetrack.countries.japan.features.registry import Fill
from horsetrack.countries.japan.models import gbm_softmax as gbm
from horsetrack.countries.japan.studies import missing_values as ms
from horsetrack.countries.japan.studies import win_return as wr
from horsetrack.countries.japan.studies.missing_values_run import drop_ineligible
from horsetrack.countries.japan.studies.training_span import _days

TICKET = 1306
FAMILY_ID = "japan-gbm-challenger-v1"
HYPOTHESIS_ID = "E1306"
MAX_CONFIGS = 4
ANCHOR = "anchor"
TWIN_SUFFIX = "_native_nan"
KEYS = ["race_id", "horse_id"]
ALL = wr.ALL
MODEL_KIND = "gbm_softmax"
# the design frame's own columns beside the features (`gbm_softmax.fit_rounds` reads them)
DESIGN_COLUMNS = ("race_id", "race_date", "won", "q")
SAME_AS_ANCHOR = (
    "decisions",
    "quarters",
    "embargo_days",
    "inner_splits",
    "families",
    "fills",
    "neutral",
    "late",
    "eligibility",
    "policy",
    "settlement",
    "stake",
    "payout_rate",
    "price_columns",
    "bootstrap",
    "odds_edges",
    "null_seeds",
)
FIT_ERRORS = (ValueError, RuntimeError, np.linalg.LinAlgError, LightGBMError)

MODEL = (
    "#1305's LightGBM within-race softmax (models.gbm_softmax): margin m = b ln q_d + F(x), b the "
    "in-fold conditional logit on ln q_d alone entered as the init score, ln q_d also a feature, "
    "P(win) = softmax(m) within the race, dead heats 1/k, hessian floor 1e-6; x the families' "
    "columns (the late tier's included, as plain features) filled by the decision's declared fill "
    "with their missing flags, fitted once on the fold's training rows (the native-NaN twin: every "
    "column left NaN for LightGBM, no flag); the boosting rounds from rounds_grid by the pooled "
    "winner log loss over the inner chronological folds of the training rows (inner_splits, "
    "embargo_days; the fills are not refitted per inner split), ties to fewer rounds, then "
    "refitted on all the training rows at that count; training rows: the kept rows priced at d "
    "from model_start (the anchor's main model's start) to embargo_days before the quarter"
)
COMPARISON = (
    "paired per-race winner log loss against the anchor's out-of-fold p (#1294's export of the "
    "frozen anchor, its main model) on the same kept races at each decision: gain = the anchor's "
    "-(1/k) sum ln p over a race's k winners minus the member's (positive: the member is better), "
    "per scored quarter and overall, one-sided bounds at the bootstrap level with whole meetings "
    "resampled (D7); calibration by odds band (odds_edges) for each member and the anchor, "
    "reporting only"
)
SELECTION = (
    "read off the primary decision's overall rows only: among members with a finite gain, the "
    "best is the highest gain (lowest paired log loss); the chosen member is the first in members "
    "order (simplest first) whose gain is at least the best's lower bound; a member whose fit "
    "fails at any quarter of a decision is failed there and has no comparison"
)
WINS = (
    "the chosen member wins when its overall paired-gain lower bound at the primary decision is "
    "above 0 (D7's one-sided bar)"
)
MONEY = (
    "when the chosen member wins, one more row of #1294's money protocol, unchanged: a flat "
    "stake where p x O_board(d) >= 1 at the primary decision, settled at the real dividends "
    "(refunds, dead heats), #1294's matched market-only bettor per null seed and cash beside it; "
    "a record in this family (price board_at_d, rule p_x_odds_ge_1); no row when it does not win"
)
EXPORT = (
    "the chosen member's fold models (one JSON per quarter: fills, booster, offset, rounds) and "
    "its out-of-fold p, f, u per decision under model_dir(decision)/<family>-<spec hash[:16]>/"
    "<quarter>/, whether or not it wins"
)


class SpecNotFrozen(wr.SpecNotFrozen):
    """The registry does not hold this spec frozen, or the anchor frozen under its hash."""


# ---------------------------------------------------------------------------------------------
# The spec
# ---------------------------------------------------------------------------------------------


def _grid(rounds_grid: Sequence[int]) -> list[int]:
    values = list(rounds_grid)
    if not values or any(int(r) != r or r < 0 for r in values):
        raise ValueError(f"rounds_grid must hold whole counts of at least 0, got {values!r}")
    return sorted({int(r) for r in values})


def build_spec(
    anchor: Mapping[str, Any],
    *,
    configs: Mapping[str, Mapping[str, Any]],
    rounds_grid: Sequence[int],
    native_nan: str,
) -> dict:
    """The pre-registered spec, plain JSON (module docstring). Zero or more than MAX_CONFIGS
    configs, an unknown `native_nan`, a twin name taken by a config, or an empty or negative grid
    is a ValueError."""
    configs = {str(name): dict(params) for name, params in configs.items()}
    if not 1 <= len(configs) <= MAX_CONFIGS:
        raise ValueError(f"1 to {MAX_CONFIGS} configs, got {len(configs)}")
    if native_nan not in configs:
        raise ValueError(f"native_nan {native_nan!r} is not a config: {sorted(configs)}")
    twin = f"{native_nan}{TWIN_SUFFIX}"
    if twin in configs:
        raise ValueError(f"the twin's name {twin!r} is a config's")
    members = [{"name": name, "config": name, "native_nan": False} for name in configs]
    members.append({"name": twin, "config": native_nan, "native_nan": True})
    decisions = list(anchor["decisions"])
    spec = {
        "family_id": FAMILY_ID,
        "ticket": TICKET,
        "hypothesis_id": HYPOTHESIS_ID,
        "anchor": {
            "family_id": anchor["family_id"],
            "spec_hash": _spec_hash(dict(anchor)),
            "model": wr.MAIN_MODEL,
        },
        "model": MODEL,
        "comparison": COMPARISON,
        "selection": SELECTION,
        "wins": WINS,
        "money": MONEY,
        "export": EXPORT,
        "configs": configs,
        "members": members,
        "rounds_grid": _grid(rounds_grid),
        "variants": len(members) * len(decisions),
        "primary_decision": anchor["betting_row"]["decision"],
        "model_start": anchor["model_starts"][wr.MAIN_MODEL],
        **{key: anchor[key] for key in SAME_AS_ANCHOR},
    }
    return json.loads(json.dumps(spec))


def member_names(spec: Mapping) -> list[str]:
    return [m["name"] for m in spec["members"]]


def _member(spec: Mapping, name: str) -> Mapping:
    for member in spec["members"]:
        if member["name"] == name:
            return member
    raise ValueError(f"no member {name!r} in the spec: {member_names(spec)}")


def require_frozen(registry: Registry, spec: Mapping) -> None:
    if spec.get("family_id") != FAMILY_ID or registry.frozen_spec(FAMILY_ID) != spec:
        raise SpecNotFrozen(f"freeze {FAMILY_ID} with this spec before scoring")
    anchor = spec["anchor"]
    if registry.frozen_spec_hash(anchor["family_id"]) != anchor["spec_hash"]:
        raise SpecNotFrozen(
            f"the anchor {anchor['family_id']} is not frozen with {anchor['spec_hash'][:16]}"
        )


def model_dir(decision: str) -> Path:
    """`<data dir>/features/japan/models/gbm_softmax/<decision>`, out of the tree."""
    if decision not in wr.DECISIONS:
        raise ValueError(f"decision must be one of {wr.DECISIONS}, got {decision!r}")
    return paths.data_dir() / "features" / "japan" / "models" / MODEL_KIND / decision


# ---------------------------------------------------------------------------------------------
# The anchor
# ---------------------------------------------------------------------------------------------


def anchor_root(spec: Mapping, decision: str) -> Path:
    anchor = spec["anchor"]
    return wr.model_dir(decision) / f"{anchor['family_id']}-{anchor['spec_hash'][:16]}"


def anchor_predictions(spec: Mapping, decision: str) -> pd.DataFrame:
    """The anchor's out-of-fold quarter, race_id, horse_id, p at `decision`, one file per frozen
    quarter of the anchor's export; a frozen quarter without its file is a FileNotFoundError."""
    root = anchor_root(spec, decision)
    model = spec["anchor"]["model"]
    parts = []
    for quarter in spec["quarters"]:
        path = root / quarter / f"{model}-predictions.parquet"
        if not path.is_file():
            raise FileNotFoundError(
                f"the anchor's {decision} export for {quarter} is missing: {path}"
            )
        table = pd.read_parquet(path, columns=["race_id", "horse_id", "p"])
        parts.append(table.assign(quarter=quarter))
    out = pd.concat(parts, ignore_index=True)[["quarter", *KEYS, "p"]]
    if out.duplicated(KEYS).any():
        raise ValueError(f"the anchor's {decision} export holds a runner twice")
    return out


def _anchor_p(rows: pd.DataFrame, anchor: pd.DataFrame) -> np.ndarray:
    """The anchor's p for each runner of `rows`, in its order; a runner without one is an
    error."""
    merged = (
        rows[KEYS]
        .reset_index(drop=True)
        .merge(anchor[[*KEYS, "p"]], on=KEYS, how="left", validate="one_to_one", indicator=True)
    )
    absent = (merged["_merge"] != "both").to_numpy()
    if absent.any():
        first = merged.loc[absent, KEYS].iloc[0].tolist()
        raise ValueError(f"{int(absent.sum())} scored runner(s) without an anchor p, e.g. {first}")
    return merged["p"].to_numpy(dtype=float)


# ---------------------------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------------------------


def _per_race(rows: pd.DataFrame, column: str) -> pd.Series:
    first = ~rows["race_id"].duplicated().to_numpy()
    return pd.Series(rows[column].to_numpy()[first], index=rows["race_id"].to_numpy()[first])


def paired_log_loss(
    rows: pd.DataFrame, p: Any, anchor: pd.DataFrame, *, spec: Mapping
) -> pd.DataFrame:
    """Per period ("all", then each spec quarter): races, meetings, the mean per-race gain (the
    anchor's winner log loss minus the member's) and its meeting-clustered bounds."""
    p = np.asarray(p, dtype=float)
    gain = (
        wr.winner_log_loss(rows, _anchor_p(rows, anchor)) - wr.winner_log_loss(rows, p)
    ).dropna()
    meeting = _per_race(rows, "meeting_id")
    quarter = _per_race(rows, "quarter").reindex(gain.index).to_numpy()
    boot = wr._boot(spec)
    out = []
    for period in (ALL, *spec["quarters"]):
        sub = gain if period == ALL else gain[quarter == period]
        row = {"period": period, "races": len(sub)}
        row["meetings"] = int(meeting.reindex(sub.index).nunique())
        if len(sub):
            iv = paired_bootstrap(sub, meeting, **boot)
            row |= {"gain": float(sub.mean()), "lo": iv.lo, "hi": iv.hi}
        else:
            row |= {"gain": np.nan, "lo": np.nan, "hi": np.nan}
        out.append(row)
    return pd.DataFrame(out, columns=["period", "races", "meetings", "gain", "lo", "hi"])


def calibration_by_band(rows: pd.DataFrame, p: Any, *, edges: Sequence[float]) -> pd.DataFrame:
    """Per odds_d band holding a runner (band i the first i with odds_d <= edges[i], else
    len(edges)), ascending: runners, expected (sum of p) and observed (sum of y, 1/k on each of a
    race's k winners)."""
    band = np.searchsorted(
        np.asarray(edges, dtype=float), rows["odds_d"].to_numpy(dtype=float), "left"
    )
    won = rows["won"].to_numpy(dtype=bool)
    codes, _ = pd.factorize(rows["race_id"].to_numpy())
    k = np.bincount(codes, weights=won.astype(float))[codes]
    y = np.where(won, 1.0 / np.where(won, k, 1.0), 0.0)
    table = pd.DataFrame({"band": band, "p": np.asarray(p, dtype=float), "y": y})
    out = table.groupby("band", sort=True).agg(
        runners=("p", "size"), expected=("p", "sum"), observed=("y", "sum")
    )
    return out.reset_index()


@dataclass(frozen=True)
class Selection:
    member: str | None
    wins: bool


def select(comparison: pd.DataFrame, spec: Mapping) -> Selection:
    """The frozen rule (spec["selection"], spec["wins"]) on the primary decision's overall rows."""
    rows = comparison[
        (comparison["decision"] == spec["primary_decision"]) & (comparison["period"] == ALL)
    ].set_index("member")
    finite = [
        m for m in member_names(spec) if m in rows.index and np.isfinite(float(rows.loc[m, "gain"]))
    ]
    if not finite:
        return Selection(member=None, wins=False)
    best = max(finite, key=lambda m: float(rows.loc[m, "gain"]))
    bar = float(rows.loc[best, "lo"])
    chosen = next(m for m in finite if float(rows.loc[m, "gain"]) >= bar)
    return Selection(member=chosen, wins=bool(float(rows.loc[chosen, "lo"]) > 0))


# ---------------------------------------------------------------------------------------------
# The money row
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class MoneyRow:
    bets: pd.DataFrame
    returns: pd.DataFrame
    nulls: pd.DataFrame


def money_row(rows: pd.DataFrame, p: Any, *, spec: Mapping) -> MoneyRow:
    """#1294's money protocol for one row at the board, read from `win_return` at run time."""
    p = np.asarray(p, dtype=float)
    stake = wr.place_bets(rows, p, price=wr.BOARD)
    received = wr.receipts(rows, stake)
    bet = stake > 0
    bets = pd.DataFrame(
        {
            "race_id": rows["race_id"].to_numpy()[bet],
            "horse_id": rows["horse_id"].to_numpy()[bet],
            "quarter": rows["quarter"].to_numpy()[bet],
            "meeting_id": rows["meeting_id"].to_numpy()[bet],
            "p": p[bet],
            "odds": rows[wr.PRICE_COLUMNS[wr.BOARD]].to_numpy(dtype=float)[bet],
            "stake": stake[bet],
            "received": received[bet],
        }
    )
    masks = wr._period_masks(rows, spec["quarters"])
    boot = wr._boot(spec)
    returns = pd.DataFrame(wr._summary_rows(rows, stake, masks, boot, {}))
    nulls = []
    for seed in spec["null_seeds"]:
        matched = wr.matched_stakes(
            rows, stake, price=wr.BOARD, edges=spec["odds_edges"], seed=int(seed)
        )
        nulls += wr._summary_rows(
            rows, matched, masks, boot, {"null": wr.MATCHED, "seed": int(seed)}
        )
    for period in masks:
        nulls.append(
            {"null": wr.CASH, "seed": None, "period": period, "n_bets": 0}
            | {"staked": 0.0, "received": 0.0, "return_per_100": 100.0, "lo": 100.0, "hi": 100.0}
        )
    return MoneyRow(bets=bets, returns=returns, nulls=pd.DataFrame(nulls))


# ---------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------


def _fill_states(
    train: pd.DataFrame, spec: Mapping, decision: str, native_nan: bool
) -> tuple[dict, ...]:
    neutral = spec.get("neutral") or {}
    return tuple(
        wr._fill_state(
            ms.fit_fill(
                train,
                columns,
                Fill.NATIVE_NAN if native_nan else spec["fills"][decision][family],
                neutral=neutral.get(family),
            ),
            family,
        )
        for family, columns in spec["families"].items()
    )


def _design(states: Sequence[Mapping], frame: pd.DataFrame) -> tuple[pd.DataFrame, tuple]:
    """The filled feature columns of `frame` and their names, with DESIGN_COLUMNS beside them."""
    out = wr._filled(states, frame)
    names = tuple(out.columns)
    clash = set(names) & set(DESIGN_COLUMNS)
    if clash:
        raise ValueError(f"feature columns {sorted(clash)} clash with the design's own")
    own = {
        "race_id": frame["race_id"].to_numpy(),
        "race_date": frame["race_date"].to_numpy(),
        "won": frame["won"].to_numpy(dtype=bool),
        "q": wr.market_q(frame),
    }
    return pd.concat([out, pd.DataFrame(own, index=out.index)], axis=1), names


def _detached(model: gbm.GBMSoftmax) -> gbm.GBMSoftmax:
    """The same fit through its model string: the booster no longer holds its training set."""
    return gbm.GBMSoftmax(
        booster=lgb.Booster(model_str=model.booster.model_to_string()),
        offset_coef=float(model.offset_coef),
        features=tuple(model.features),
        native_nan=bool(model.native_nan),
    )


@dataclass(frozen=True, eq=False)
class ChallengerModel:
    """A fitted fold member: its fills, booster, offset and rounds, enough to score live."""

    member: str
    config: str
    params: dict
    decision: str
    fills: tuple[dict, ...]
    names: tuple[str, ...]
    gbm: gbm.GBMSoftmax
    rounds: int
    cv_loss: dict[int, float]
    train_start: date
    train_end: date
    last_train_day: date
    train_rows: int = 0
    train_races: int = 0
    sources: dict[str, str] = field(default_factory=dict)
    licensed: tuple[str, ...] = ()

    @property
    def native_nan(self) -> bool:
        return bool(self.gbm.native_nan)

    def predict(self, frame: pd.DataFrame) -> gbm.GBMPrediction:
        """p, f (race-centred) and u = ln q_d + f on `frame`'s rows (priced at d, whole races:
        q_d is normalised over the rows given)."""
        design = wr._filled(self.fills, frame)[list(self.names)]
        ln_q = np.log(wr.market_q(frame))
        return self.gbm.predict(design, frame["race_id"].to_numpy(), ln_q)

    def state(self) -> dict:
        return {
            "member": self.member,
            "config": self.config,
            "params": dict(self.params),
            "decision": self.decision,
            "native_nan": self.native_nan,
            "fills": [dict(s) for s in self.fills],
            "names": list(self.names),
            "features": list(self.gbm.features),
            "offset_coef": float(self.gbm.offset_coef),
            "booster": self.gbm.booster.model_to_string(),
            "rounds": int(self.rounds),
            "cv_loss": {
                str(k): (float(v) if np.isfinite(v) else 1e308) for k, v in self.cv_loss.items()
            },
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "last_train_day": self.last_train_day.isoformat(),
            "train_rows": int(self.train_rows),
            "train_races": int(self.train_races),
            "sources": dict(self.sources),
            "licensed": list(self.licensed),
            "model": MODEL,
            "family_id": FAMILY_ID,
        }

    def save(self, path: Path | str) -> Path:
        text = json.dumps(self.state(), indent=1, sort_keys=True, allow_nan=False)
        return write_report(Path(path), text + "\n", sources=tuple(self.licensed))

    @classmethod
    def load(cls, path: Path | str) -> ChallengerModel:
        s = json.loads(Path(path).read_text("utf-8"))
        return cls(
            member=s["member"],
            config=s["config"],
            params=dict(s["params"]),
            decision=s["decision"],
            fills=tuple(dict(x) for x in s["fills"]),
            names=tuple(s["names"]),
            gbm=gbm.GBMSoftmax(
                booster=lgb.Booster(model_str=s["booster"]),
                offset_coef=float(s["offset_coef"]),
                features=tuple(s["features"]),
                native_nan=bool(s["native_nan"]),
            ),
            rounds=int(s["rounds"]),
            cv_loss={int(k): float(v) for k, v in s["cv_loss"].items()},
            train_start=date.fromisoformat(s["train_start"]),
            train_end=date.fromisoformat(s["train_end"]),
            last_train_day=date.fromisoformat(s["last_train_day"]),
            train_rows=int(s["train_rows"]),
            train_races=int(s["train_races"]),
            sources=dict(s["sources"]),
            licensed=tuple(s["licensed"]),
        )


@dataclass(frozen=True, eq=False)
class FoldFit:
    rounds: int
    cv_loss: dict[int, float]
    model: ChallengerModel
    p: np.ndarray
    f: np.ndarray
    u: np.ndarray


def fit_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    spec: Mapping,
    member: str,
    decision: str,
    train_end: date | None = None,
    sources: Mapping[str, str] | None = None,
    licensed: Sequence[str] = (),
) -> FoldFit:
    """One member on one fold (module docstring): `train` and `test` are study-frame rows priced
    at d in kept races; `test` is read by the final predict only."""
    chosen = _member(spec, member)
    native = bool(chosen["native_nan"])
    params = dict(spec["configs"][chosen["config"]])
    states = _fill_states(train, spec, decision, native)
    fit_rows, names = _design(states, train)
    test_rows, _ = _design(states, test)
    fit = gbm.fit_rounds(
        fit_rows,
        test_rows,
        features=names,
        rounds_grid=spec["rounds_grid"],
        inner_splits=int(spec["inner_splits"]),
        embargo_days=int(spec["embargo_days"]),
        params=params,
        native_nan=native,
    )
    del fit_rows, test_rows
    days = _days(train["race_date"])
    last = pd.Timestamp(days.max()).date()
    model = ChallengerModel(
        member=member,
        config=chosen["config"],
        params=params,
        decision=decision,
        fills=states,
        names=names,
        gbm=_detached(fit.model),
        rounds=int(fit.rounds),
        cv_loss={int(k): float(v) for k, v in fit.cv_loss.items()},
        train_start=pd.Timestamp(days.min()).date(),
        train_end=last if train_end is None else train_end,
        last_train_day=last,
        train_rows=len(train),
        train_races=int(train["race_id"].nunique()),
        sources=dict(sources or {}),
        licensed=tuple(licensed),
    )
    pred = model.predict(test)
    return FoldFit(
        rounds=model.rounds, cv_loss=dict(model.cv_loss), model=model, p=pred.p, f=pred.f, u=pred.u
    )


# ---------------------------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ChallengerResult:
    predictions: pd.DataFrame
    comparison: pd.DataFrame
    calibration: pd.DataFrame
    fits: pd.DataFrame
    artifacts: pd.DataFrame
    selection: Selection
    money: MoneyRow | None
    variant_count: int
    failures: dict[str, str] = field(default_factory=dict)


@dataclass
class _Scored:
    """One decision's scored rows (kept races of the scored quarters) and, per member that fitted
    every quarter, its predictions aligned with them and its fold models per quarter."""

    rows: pd.DataFrame
    pred: dict[str, dict[str, np.ndarray]]
    models: dict[str, dict[str, ChallengerModel]]
    failed: dict[str, dict[str, str]]


def _kept(frame: pd.DataFrame, spec: Mapping, decision: str) -> pd.DataFrame:
    kept, _ = drop_ineligible(wr._checked(frame, spec, decision), "odds_d")
    return kept.reset_index(drop=True)


def _run_jobs(jobs: list, run: Callable, workers: int) -> list:
    if workers <= 1 or len(jobs) <= 1:
        return [run(*job) for job in jobs]
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        return list(pool.map(lambda job: run(*job), jobs))


def _score_decision(
    kept: pd.DataFrame,
    decision: str,
    *,
    spec: Mapping,
    builds: Mapping[str, str],
    sources: Sequence[str],
    failures: dict[str, str],
    fits: list[dict],
    say: Callable[[str], None],
    workers: int,
) -> _Scored:
    day = _days(kept["race_date"])
    label = wr._quarters(kept["race_date"])
    first = np.datetime64(spec["model_start"], "D")
    quarters = []
    for quarter in spec["quarters"]:
        if not (label == quarter).any():
            failures[f"*:{decision}:{quarter}"] = "no kept race in the quarter"
            say(f"{decision} {quarter}: no kept race")
        else:
            quarters.append(quarter)

    def run(quarter: str, member: str) -> tuple[str, str, FoldFit | str, float]:
        start = time.perf_counter()
        _, cutoff = wr._quarter_bounds(quarter, spec["embargo_days"])
        try:
            train = kept[(day <= np.datetime64(cutoff, "D")) & (day >= first)]
            if train.empty:
                raise ValueError(f"no training row from {first} to {cutoff}")
            got: FoldFit | str = fit_fold(
                train,
                kept[label == quarter],
                spec=spec,
                member=member,
                decision=decision,
                train_end=cutoff,
                sources=builds,
                licensed=sources,
            )
        except FIT_ERRORS as exc:
            got = f"{type(exc).__name__}: {exc}"
        seconds = time.perf_counter() - start
        state = f"rounds {got.rounds}" if isinstance(got, FoldFit) else "failed"
        say(f"{decision} {quarter} {member}: {state} ({seconds:.0f}s)")
        return quarter, member, got, seconds

    jobs = [(q, m) for q in quarters for m in member_names(spec)]
    results = {(q, m): (got, s) for q, m, got, s in _run_jobs(jobs, run, workers)}
    rows = pd.concat(
        [kept.loc[label == q, list(wr.FRAME_COLUMNS)].assign(quarter=q) for q in quarters],
        ignore_index=True,
    )
    scored = _Scored(rows=rows, pred={}, models={}, failed={})
    for member in member_names(spec):
        errors = {q: got for q in quarters if isinstance(got := results[(q, member)][0], str)}
        if errors:
            scored.failed[member] = errors
            for quarter, error in errors.items():
                failures[f"{member}:{decision}:{quarter}"] = error
            continue
        folds = [results[(q, member)][0] for q in quarters]
        scored.pred[member] = {k: np.concatenate([getattr(f, k) for f in folds]) for k in "pfu"}
        scored.models[member] = {q: f.model for q, f in zip(quarters, folds, strict=True)}
        for quarter, fold in zip(quarters, folds, strict=True):
            model = fold.model
            fits.append(
                {
                    "member": member,
                    "decision": decision,
                    "quarter": quarter,
                    "rounds": fold.rounds,
                    "last_train_day": model.last_train_day.isoformat(),
                    "train_start": model.train_start.isoformat(),
                    "train_rows": model.train_rows,
                    "train_races": model.train_races,
                    "offset_coef": float(model.gbm.offset_coef),
                    "cv_loss": json.dumps({str(k): v for k, v in fold.cv_loss.items()}),
                    "seconds": round(results[(quarter, member)][1], 1),
                }
            )
    return scored


def _export(
    model: ChallengerModel, rows: pd.DataFrame, pred: Mapping[str, np.ndarray], folder: Path
) -> tuple[Path, Path]:
    path = model.save(folder / f"{model.member}.json")
    table = pd.DataFrame(
        {
            "race_id": rows["race_id"].to_numpy(),
            "horse_id": rows["horse_id"].to_numpy(),
            **{k: np.asarray(pred[k], dtype=float) for k in ("p", "f", "u")},
        }
    )
    out = folder / f"{model.member}-predictions.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    return path, out


def _metric(fold: str, name: str, value: float, lo: float, hi: float, n: int) -> FoldMetric | None:
    """`win_return._metric` with n a plain int (a table's count is a numpy integer)."""
    return wr._metric(fold, name, value, lo, hi, int(n))


def _identity(spec: Mapping) -> dict[str, str]:
    anchor = spec["anchor"]
    return {"model": MODEL_KIND, "anchor": f"{anchor['family_id']}:{anchor['model']}"}


def member_record(
    spec: Mapping,
    member: str,
    decision: str,
    *,
    git_sha: str,
    sources: Sequence[str],
    data_builds: Mapping[str, str] | None,
    metrics: tuple = (),
    status: str = "scored",
    notes: dict[str, str] | None = None,
) -> RunRecord:
    """One member x decision's record: the same identity whether scored or failed."""
    chosen = _member(spec, member)
    return RunRecord(
        hypothesis_id=spec["hypothesis_id"],
        family_id=spec["family_id"],
        variant=f"{member}:{decision}",
        ticket=int(spec["ticket"]),
        git_sha=git_sha,
        data_builds=dict(data_builds or {}),
        sources=tuple(sources),
        fold_scheme=wr.fold_scheme(spec),
        components=_identity(spec),
        params={
            "member": member,
            "config": chosen["config"],
            "native_nan": bool(chosen["native_nan"]),
            "decision": decision,
            "lightgbm": dict(spec["configs"][chosen["config"]]),
            "rounds_grid": list(spec["rounds_grid"]),
        },
        metrics=metrics,
        status=status,
        notes=notes,
    )


def _member_records(
    spec: Mapping,
    comparison: pd.DataFrame,
    scored: Mapping[str, _Scored],
    keep: dict,
) -> list[RunRecord]:
    out = []
    for decision in spec["decisions"]:
        for member in member_names(spec):
            notes = {"quarters": json.dumps(spec["quarters"])}
            errors = scored[decision].failed.get(member)
            if errors is not None:
                notes["error"] = json.dumps(errors, sort_keys=True)
                out.append(
                    member_record(spec, member, decision, status="failed", notes=notes, **keep)
                )
                continue
            models = scored[decision].models[member]
            notes["rounds"] = json.dumps({q: m.rounds for q, m in models.items()})
            mine = comparison[
                (comparison["member"] == member) & (comparison["decision"] == decision)
            ]
            metrics = [
                _metric(
                    "development" if row.period == ALL else str(row.period),
                    "ll_gain_vs_anchor",
                    row.gain,
                    row.lo,
                    row.hi,
                    row.races,
                )
                for row in mine.itertuples()
            ]
            out.append(
                member_record(
                    spec,
                    member,
                    decision,
                    metrics=tuple(m for m in metrics if m is not None),
                    notes=notes,
                    **keep,
                )
            )
    return out


def money_record(
    spec: Mapping, member: str, money: MoneyRow, *, git_sha: str, sources, data_builds
) -> RunRecord:
    """The money row's record: #1294's leaderboard block, the chosen member's p at the board.
    Marked outcome-conditional (#1336): it exists only when the chosen member clears the frozen
    bar and its variant names that member, so no public output shows it (D21)."""
    decision = spec["primary_decision"]
    block = wr.leaderboard_block(spec, member, wr.BOARD) | {"kind": "model"}
    metrics = []
    for row in money.returns.itertuples():
        if row.n_bets == 0:
            continue
        fold = "development" if row.period == ALL else str(row.period)
        metrics.append(
            _metric(fold, "return_per_100", row.return_per_100, row.lo, row.hi, row.n_bets)
        )
        if row.period == ALL:
            n = int(row.n_meetings)
            metrics.append(FoldMetric("development", "n_meetings", float(n), None, None, n))
    overall = money.returns.set_index("period").loc[ALL]
    return RunRecord(
        hypothesis_id=spec["hypothesis_id"],
        family_id=spec["family_id"],
        variant=wr.variant_label(member, decision, wr.BOARD, wr.RULE),
        ticket=int(spec["ticket"]),
        git_sha=git_sha,
        data_builds=dict(data_builds or {}),
        sources=tuple(sources),
        fold_scheme=wr.fold_scheme(spec),
        components=_identity(spec),
        params={
            "member": member,
            "decision": decision,
            "price": wr.BOARD,
            "rule": wr.RULE,
            "leaderboard": block,
        },
        metrics=tuple(m for m in metrics if m is not None),
        status="scored",
        notes={
            "quarters": json.dumps(spec["quarters"]),
            "n_bets": str(int(overall["n_bets"])),
            "staked": repr(float(overall["staked"])),
            "received": repr(float(overall["received"])),
        },
        outcome_conditional=True,
    )


def score_study(
    frames: Mapping[str, pd.DataFrame],
    *,
    spec: dict,
    registry: Registry,
    git_sha: str,
    sources: Sequence[str] = (),
    data_builds: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 1,
) -> ChallengerResult:
    """Score every member of the frozen `spec` against the frozen anchor on `frames` (one study
    frame per decision) and record each member x decision, plus the money row when the chosen
    member wins (module docstring). `workers` fold fits run at once, in threads."""
    require_frozen(registry, spec)
    absent = [d for d in spec["decisions"] if d not in frames]
    if absent:
        raise ValueError(f"no study frame for the decisions {absent}")
    say = log or (lambda message: None)
    builds = dict(data_builds or {})
    sources = tuple(sources)
    spec_hash = registry.frozen_spec_hash(FAMILY_ID) or ""
    edges = spec["odds_edges"]
    anchors = {d: anchor_predictions(spec, d) for d in spec["decisions"]}
    failures: dict[str, str] = {}
    fits: list[dict] = []
    scored: dict[str, _Scored] = {}
    pred_parts, comparison, calibration = [], [], []
    for decision in spec["decisions"]:
        kept = _kept(frames[decision], spec, decision)
        scored[decision] = got = _score_decision(
            kept,
            decision,
            spec=spec,
            builds=builds,
            sources=sources,
            failures=failures,
            fits=fits,
            say=say,
            workers=workers,
        )
        del kept
        rows = got.rows
        anchor_p = _anchor_p(rows, anchors[decision])
        base = {"member": ANCHOR, "decision": decision}
        calibration.append(calibration_by_band(rows, anchor_p, edges=edges).assign(**base))
        for member, pred in got.pred.items():
            base = {"member": member, "decision": decision}
            pred_parts.append(
                pd.DataFrame(
                    {
                        **base,
                        "quarter": rows["quarter"].to_numpy(),
                        "race_id": rows["race_id"].to_numpy(),
                        "horse_id": rows["horse_id"].to_numpy(),
                        **{k: pred[k] for k in ("p", "f", "u")},
                    }
                )
            )
            table = paired_log_loss(rows, pred["p"], anchors[decision], spec=spec)
            comparison.append(table.assign(**base))
            calibration.append(calibration_by_band(rows, pred["p"], edges=edges).assign(**base))
        say(f"{decision}: {len(rows)} scored rows, {len(got.pred)} members scored")
    head = ["member", "decision"]
    comparison_table = pd.DataFrame(
        columns=[*head, "period", "races", "meetings", "gain", "lo", "hi"]
    )
    if comparison:
        comparison_table = pd.concat(comparison, ignore_index=True)[comparison_table.columns]
    calibration_table = pd.concat(calibration, ignore_index=True)
    calibration_table = calibration_table[[*head, "band", "runners", "expected", "observed"]]
    selection = select(comparison_table, spec)
    say(f"chosen: {selection.member}")

    artifacts = []
    if selection.member is not None:
        for decision in spec["decisions"]:
            got = scored[decision]
            if selection.member not in got.models:
                continue
            root = model_dir(decision) / f"{FAMILY_ID}-{spec_hash[:16]}"
            label = got.rows["quarter"].to_numpy()
            pred = got.pred[selection.member]
            for quarter, model in got.models[selection.member].items():
                mask = label == quarter
                path, exported = _export(
                    model, got.rows[mask], {k: v[mask] for k, v in pred.items()}, root / quarter
                )
                artifacts.append(
                    {
                        "member": selection.member,
                        "decision": decision,
                        "quarter": quarter,
                        "path": str(path),
                        "predictions_path": str(exported),
                        "train_end": model.train_end.isoformat(),
                    }
                )

    keep = {"git_sha": git_sha, "sources": sources, "data_builds": builds}
    records = _member_records(spec, comparison_table, scored, keep)
    money = None
    if selection.wins:
        primary = scored[spec["primary_decision"]]
        money = money_row(primary.rows, primary.pred[selection.member]["p"], spec=spec)
        records.append(money_record(spec, selection.member, money, **keep))
    registry.append_many(records)
    predictions = (
        pd.concat(pred_parts, ignore_index=True)
        if pred_parts
        else pd.DataFrame(columns=[*head, "quarter", *KEYS, "p", "f", "u"])
    )
    return ChallengerResult(
        predictions=predictions,
        comparison=comparison_table,
        calibration=calibration_table,
        fits=pd.DataFrame(fits),
        artifacts=pd.DataFrame(
            artifacts,
            columns=["member", "decision", "quarter", "path", "predictions_path", "train_end"],
        ),
        selection=selection,
        money=money,
        variant_count=registry.family_size(FAMILY_ID),
        failures=failures,
    )
