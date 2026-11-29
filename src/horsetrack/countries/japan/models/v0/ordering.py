"""The v0 ordering model: Win probabilities to Place and Wide through a discounted Harville model.

P(first = i) = p_i; P(second = j | i) = p_j^l2 / sum_{l != i} p_l^l2;
P(third = k | i, j) = p_k^l3 / sum_{l not in {i, j}} p_l^l3. With (l2, l3) = (1, 1) it is Harville.

Memory: ordered finishes are enumerated for one race at a time (an 18-runner race has 4,896
ordered triples). The fit never enumerates triples: the log-likelihood separates by stage, so each
discount is a 1-D maximum likelihood over a races x runners array.

CLI: `python -m horsetrack.countries.japan.models.v0.ordering --fit --oof PATH [--out DIR]` (the
in-sample fit), and `horsetrack japan ordering-fit --folds --oof PATH`: one fit per walk-forward
fold of folds.yaml, its out-of-fold file and one registry record per fold (#797).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer
import yaml
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from horsetrack.core.eval.folds import Fold, load_country_scheme, walk_forward
from horsetrack.core.eval.holdout import is_holdout_day
from horsetrack.core.eval.registry import FoldMetric, RunRecord, default_registry
from horsetrack.core.paths import data_dir, processed_dir
from horsetrack.countries.japan.models.v0.store import PRICE_ERA_START

FAMILIES = ("discounted_harville",)
COLUMNS = ["race_id", "horse_no", "p_win", "finish_pos", "dead_heat"]
OOF_COLUMNS = ["race_id", "horse_no", "p_cal"]  # of #114's win_calibration_oof-<id>.parquet
RESULT_COLUMNS = ["race_id", "horse_no", "finish_pos", "dead_heat", "is_scratched"]
KEY = ["race_id", "horse_no"]
CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "ordering_v0.yaml"
# Search range for each discount: 0 is a uniform draw among the rest, above 1 favours favourites.
LAMBDA_BOUNDS = (0.0, 5.0)


def _check_family(family: str) -> None:
    if family not in FAMILIES:
        raise NotImplementedError(
            f"ordering family {family!r} is not implemented (only {', '.join(FAMILIES)})"
        )


def _check_p(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError(f"p must be a non-empty 1-D array, got shape {p.shape}")
    if not np.all(np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("every Win probability must be finite and positive")
    return p / p.sum()


def _order_probs(p: np.ndarray, lambdas: tuple[float, float], places: int) -> np.ndarray:
    """P(ordered first `places`) for one race, an array with `places` axes of length n."""
    if places == 1:
        return p
    w2 = p ** lambdas[0]
    first_two = p[:, None] * w2[None, :] / (w2.sum() - w2)[:, None]
    np.fill_diagonal(first_two, 0.0)
    if places == 2:
        return first_two
    w3 = p ** lambdas[1]
    rest = w3.sum() - w3[:, None] - w3[None, :]
    np.fill_diagonal(rest, 1.0)  # i == j has zero probability already; avoid dividing by <= 0
    triples = first_two[:, :, None] * w3[None, None, :] / rest[:, :, None]
    n = len(p)
    idx = np.arange(n)
    triples[idx, :, idx] = 0.0  # k == i
    triples[:, idx, idx] = 0.0  # k == j
    return triples


@dataclass(frozen=True)
class OrderingFit:
    family: str
    lambdas: tuple[float, float]
    fit_id: str
    n_races: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "lambdas", tuple(float(x) for x in self.lambdas))
        if len(self.lambdas) != 2:
            raise ValueError(f"lambdas must be (lambda2, lambda3), got {self.lambdas}")

    def _orders(self, p: np.ndarray, places: int) -> tuple[np.ndarray | None, int]:
        _check_family(self.family)
        p = _check_p(p)
        if not 0 <= places <= min(3, len(p)):
            raise ValueError(f"places must be 0 to 3 and at most the {len(p)} runners: {places}")
        return (_order_probs(p, self.lambdas, places) if places else None), len(p)

    def place_probs(self, p: np.ndarray, places: int) -> np.ndarray:
        """P(runner finishes in the first `places`); 0 places (pool not offered) gives zeros."""
        probs, n = self._orders(p, places)
        if probs is None:
            return np.zeros(n)
        axes = range(probs.ndim)
        return sum(probs.sum(axis=tuple(a for a in axes if a != keep)) for keep in axes)

    def pair_probs(self, p: np.ndarray, places: int) -> np.ndarray:
        """P(both runners finish in the first `places`), k x k, symmetric, zero diagonal."""
        probs, n = self._orders(p, places)
        if probs is None or places == 1:
            return np.zeros((n, n))
        # Sum over the one position not in the pair (none when two places are paid).
        one_way = probs if places == 2 else probs.sum(axis=0) + probs.sum(axis=1) + probs.sum(2)
        return one_way + one_way.T

    def to_json(self) -> str:
        return json.dumps(
            {
                "family": self.family,
                "lambdas": list(self.lambdas),
                "fit_id": self.fit_id,
                "n_races": self.n_races,
            }
        )

    @classmethod
    def from_json(cls, s: str) -> OrderingFit:
        data = json.loads(s)
        return cls(data["family"], tuple(data["lambdas"]), data["fit_id"], int(data["n_races"]))


def top_order_loglik(p: np.ndarray, order: Sequence[int], lambdas: tuple[float, float]) -> float:
    """log P(the first finishers are `order`, in that order) under the discounted model."""
    logp = np.log(_check_p(p))
    order = [int(h) for h in order]
    if not 1 <= len(order) <= 3 or len(set(order)) != len(order):
        raise ValueError(f"order must be 1 to 3 distinct runners: {order}")
    if min(order) < 0 or max(order) >= len(logp):
        raise ValueError(f"order {order} is out of range for {len(logp)} runners")
    remaining = np.ones(len(logp), dtype=bool)
    total = 0.0
    for lam, h in zip((1.0, *lambdas), order, strict=False):
        total += lam * logp[h] - logsumexp(lam * logp[remaining])
        remaining[h] = False
    return float(total)


@dataclass(frozen=True)
class _Races:
    """The usable races as a padded races x runners array (no triples)."""

    race_ids: np.ndarray
    logp: np.ndarray  # log p_win, 0 in padding
    present: np.ndarray  # False in padding
    chosen: np.ndarray  # races x 3: column of the first, second and third finisher
    n_dead_heat: int
    n_incomplete: int


def _prepare(frame: pd.DataFrame) -> _Races:
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"the fit frame is missing columns: {missing}")
    if frame.duplicated(["race_id", "horse_no"]).any():
        raise ValueError("a horse_no appears twice in one race")
    if frame["dead_heat"].isna().any():
        raise ValueError("dead_heat has missing values")
    codes, race_ids = pd.factorize(frame["race_id"], sort=True)
    p = frame["p_win"].to_numpy(dtype=float)
    if not np.all(np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("every p_win must be finite and positive")
    pos = frame["finish_pos"].to_numpy(dtype=float)  # NaN: ran but did not finish
    finished = ~np.isnan(pos)
    if np.any(pos[finished] < 1) or np.any(pos[finished] != np.round(pos[finished])):
        raise ValueError("finish_pos must be a positive integer or missing")
    dead_heat = frame["dead_heat"].to_numpy(dtype=bool)

    n_all = len(race_ids)
    top = finished & (pos <= 3)
    slot = np.where(top, pos, 1).astype(int) - 1
    counts = np.zeros((n_all, 3), dtype=int)
    np.add.at(counts, (codes[top], slot[top]), 1)
    tied = (counts > 1).any(axis=1)
    tied[codes[top & dead_heat]] = True
    complete = (counts == 1).all(axis=1)
    used = complete & ~tied
    if not used.any():
        raise ValueError("no race has a clean first three to fit on")

    new_code = np.cumsum(used) - 1
    keep = used[codes]
    rc, rp, rtop, rslot = new_code[codes[keep]], p[keep], top[keep], slot[keep]
    sort = np.argsort(rc, kind="stable")
    rc, rp, rtop, rslot = rc[sort], rp[sort], rtop[sort], rslot[sort]
    n_races = int(used.sum())
    sizes = np.bincount(rc, minlength=n_races)
    col = np.arange(len(rc)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    logp = np.zeros((n_races, sizes.max()))
    present = np.zeros_like(logp, dtype=bool)
    logp[rc, col] = np.log(rp)
    present[rc, col] = True
    chosen = np.zeros((n_races, 3), dtype=int)
    chosen[rc[rtop], rslot[rtop]] = col[rtop]
    return _Races(
        race_ids=np.asarray(race_ids)[used],
        logp=logp,
        present=present,
        chosen=chosen,
        n_dead_heat=int(tied.sum()),
        n_incomplete=int((~complete & ~tied).sum()),
    )


def _fit_stage(races: _Races, stage: int) -> float:
    """Maximum likelihood of the stage's discount: softmax(lam * log p) over the runners left."""
    rows = np.arange(len(races.logp))
    left = races.present.copy()
    for s in range(stage):
        left[rows, races.chosen[:, s]] = False
    chosen_logp = races.logp[rows, races.chosen[:, stage]].sum()

    def nll(lam: float) -> float:
        scores = np.where(left, lam * races.logp, -np.inf)
        return -(lam * chosen_logp - logsumexp(scores, axis=1).sum())

    result = minimize_scalar(nll, bounds=LAMBDA_BOUNDS, method="bounded", options={"xatol": 1e-9})
    return float(result.x)


def _fit(races: _Races, family: str) -> OrderingFit:
    lambdas = (_fit_stage(races, 1), _fit_stage(races, 2))
    digest = hashlib.sha256()
    digest.update(json.dumps([family, list(lambdas)]).encode())
    digest.update("\n".join(map(str, races.race_ids)).encode())
    return OrderingFit(family, lambdas, digest.hexdigest()[:12], len(races.race_ids))


def fit_ordering(frame: pd.DataFrame, *, family: str) -> OrderingFit:
    """Fit (lambda2, lambda3) by maximum likelihood of each race's observed first three.

    Races with a dead heat in the first three, or without one horse each in first, second and
    third, are left out; n_races counts the races used.
    """
    _check_family(family)
    return _fit(_prepare(frame), family)


def fold_id(fold: Fold) -> str:
    """A fold's id: its test window's first day (rating's `oof_fold` and the meld use the same)."""
    return fold.test_start.isoformat()


def fit_ordering_folds(
    frame: pd.DataFrame, *, folds: Sequence[Fold], family: str
) -> dict[str, OrderingFit]:
    """`fit_ordering` on each fold's training rows only, one fold at a time, keyed by fold id in
    fold order. `folds` are `walk_forward` folds whose positions index `frame`; a fold that cannot
    fit raises `fit_ordering`'s ValueError."""
    _check_family(family)
    return {fold_id(f): fit_ordering(frame.iloc[f.train_idx], family=family) for f in folds}


@dataclass(frozen=True)
class OrderingFolds:
    """The fit of each scored fold, looked up by the race date its test window holds."""

    windows: tuple[tuple[date, date, str], ...]  # (test_start, test_end, fold id), in date order
    fits: Mapping[str, OrderingFit]

    @classmethod
    def from_folds(cls, folds: Sequence[Fold], fits: Mapping[str, OrderingFit]) -> OrderingFolds:
        """The folds with a fit in `fits`; a fold absent from it (a failed fold) is not scored."""
        windows = tuple((f.test_start, f.test_end, fold_id(f)) for f in folds if fold_id(f) in fits)
        return cls(windows, {k: fits[k] for _, _, k in windows})

    def for_date(self, race_date: date) -> OrderingFit:
        """The fit of the fold whose test window holds `race_date`; KeyError outside them."""
        day = pd.Timestamp(race_date).date()
        for start, end, key in self.windows:
            if start <= day <= end:
                return self.fits[key]
        raise KeyError(f"{day} is in no scored fold's test window")


def read_family(path: Path = CONFIG_PATH) -> str:
    """The ordering family the owner confirmed, from the `family` key of ordering_v0.yaml."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist: the ordering family is an owner decision; "
            "add `family: <name>` there once it is confirmed"
        )
    data = yaml.safe_load(path.read_text()) or {}
    family = data.get("family") if isinstance(data, dict) else None
    if not isinstance(family, str) or not family:
        raise ValueError(f"{path} has no `family` key naming the ordering family")
    return family


def _read_oof(path: Path) -> pd.DataFrame:
    if path.suffix != ".parquet":
        raise ValueError(f"{path}: the OOF file must be #114's .parquet")
    return pd.read_parquet(path, columns=OOF_COLUMNS)


def _fit_frame(oof: pd.DataFrame, runners_path: Path) -> pd.DataFrame:
    """The OOF's p_cal as p_win, inner-joined to the store's results; scratched runners dropped.

    Only the OOF's races are read from the store. Store runners absent from the OOF are not in
    the field; an OOF runner absent from the store is an error.
    """
    oof = oof.astype({"race_id": str, "horse_no": "int64"})
    race_ids = pd.unique(oof["race_id"]).tolist()
    table = pq.read_table(
        runners_path, columns=RESULT_COLUMNS, filters=pc.field("race_id").isin(race_ids)
    )
    results = table.to_pandas().astype({"race_id": str, "horse_no": "int64"})
    if results["is_scratched"].isna().any():
        raise ValueError(f"{runners_path}: is_scratched has missing values")
    joined = oof.merge(results, on=KEY, how="left", validate="one_to_one", indicator=True)
    missing = joined["_merge"] == "left_only"
    if missing.any():
        examples = list(joined.loc[missing, KEY].head(5).itertuples(index=False, name=None))
        raise ValueError(
            f"{int(missing.sum())} OOF runners are not in {runners_path}, e.g. {examples}"
        )
    joined = joined[~joined["is_scratched"].astype(bool)]
    return joined.rename(columns={"p_cal": "p_win"})[COLUMNS].reset_index(drop=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=CONFIG_PATH.parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def run_fit(oof_path: Path, out_dir: Path | None = None) -> dict:
    """Fit on #114's out-of-fold p_cal joined to the store's finish_pos; write fit and manifest."""
    family = read_family()
    _check_family(family)
    oof_path = Path(oof_path)
    runners_path = processed_dir("jra") / "runners.parquet"
    races = _prepare(_fit_frame(_read_oof(oof_path), runners_path))
    fit = _fit(races, family)
    out_dir = Path(out_dir) if out_dir is not None else data_dir() / "models" / "japan" / "v0"
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_path = out_dir / f"ordering-{fit.fit_id}.json"
    manifest_path = out_dir / f"manifest-ordering-{fit.fit_id}.json"
    manifest = {
        "fit_id": fit.fit_id,
        "family": fit.family,
        "lambdas": list(fit.lambdas),
        "n_races": fit.n_races,
        "races_left_out": {
            "dead_heat_in_first_three": races.n_dead_heat,
            "incomplete_first_three": races.n_incomplete,
        },
        "oof": {"path": str(oof_path), "sha256": _sha256(oof_path)},
        "runners": {"path": str(runners_path), "sha256": _sha256(runners_path)},
        "git_sha": _git_sha(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fit_path": str(fit_path),
        "manifest_path": str(manifest_path),
    }
    fit_path.write_text(fit.to_json())
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


# --------------------------------------------------------------------------- the per-fold run

COUNTRY = "japan"
FOLDS_FAMILY_ID = "japan-v0-ordering-folds-v1"
FOLDS_HYPOTHESIS_ID = "E43"  # the Win-derived exotic baseline (D5) the ordering feeds
FOLDS_TICKET = 797


def _store_build(source: str = "jra") -> dict[str, str]:
    """The store copy's build identity for the registry, as `<source>/runners@<built_utc>`."""
    try:
        build = json.loads((processed_dir(source) / "_build.json").read_text())
        return {"runners": f"{source}/runners@{build['built_utc']}"}
    except (OSError, ValueError, KeyError):
        return {"runners": f"{source}/runners"}


def _development_dates(races_path: Path) -> pd.Series:
    """Each development race's date (index race_id): from PRICE_ERA_START, holdout days left out.
    Only race_id and race_date are read."""
    races = pq.read_table(races_path, columns=["race_id", "race_date"]).to_pandas()
    races = races.astype({"race_id": str}).drop_duplicates("race_id")
    day = pd.to_datetime(races["race_date"]).dt.date
    development = {d for d in set(day) if d >= PRICE_ERA_START and not is_holdout_day(COUNTRY, d)}
    keep = day.isin(development)
    return pd.Series(day[keep].to_numpy(), index=races.loc[keep, "race_id"].to_numpy())


def _calendar_folds(dates: pd.Series, calendar: Sequence[date], scheme) -> list[Fold]:
    """The folds of `scheme` over the development `calendar`, with positions into `dates` (the fit
    frame's race dates): the windows and train_end are the calendar's, so they match the folds of
    #114's calibration OOF even where the frame has no race before a window."""
    n = len(dates)
    every = pd.concat([dates.reset_index(drop=True), pd.Series(list(calendar))], ignore_index=True)
    return [
        Fold(
            train_idx=f.train_idx[f.train_idx < n],
            test_idx=f.test_idx[f.test_idx < n],
            train_end=f.train_end,
            test_start=f.test_start,
            test_end=f.test_end,
        )
        for f in walk_forward(every, scheme=scheme)
    ]


def _fold_record(*, fold: Fold, fit: OrderingFit | None, family: str, scheme, oof_path: Path):
    metrics: tuple[FoldMetric, ...] = ()
    components = {"win_oof": oof_path.name}
    if fit is not None:
        components["ordering"] = fit.fit_id
        metrics = tuple(
            FoldMetric(fold=fold_id(fold), metric=name, value=v, lo=None, hi=None, n=fit.n_races)
            for name, v in zip(("lambda2", "lambda3"), fit.lambdas, strict=True)
        )
    return RunRecord(
        hypothesis_id=FOLDS_HYPOTHESIS_ID,
        family_id=FOLDS_FAMILY_ID,
        variant=f"{family}:fold={fold_id(fold)}",
        ticket=FOLDS_TICKET,
        git_sha=_git_sha() or "unknown",
        data_builds=_store_build(),
        sources=("jra",),
        fold_scheme=json.dumps({"country": COUNTRY, **dataclasses.asdict(scheme)}, sort_keys=True),
        components=components,
        params={
            "family": family,
            "fold": fold_id(fold),
            "train_end": fold.train_end.isoformat(),
            "test_start": fold.test_start.isoformat(),
            "test_end": fold.test_end.isoformat(),
            "training_start": PRICE_ERA_START.isoformat(),
        },
        metrics=metrics,
        status="scored" if fit is not None else "failed",
    )


def run_folds(oof_path: Path) -> dict:
    """Fit the ordering on each walk-forward fold of folds.yaml (over the development calendar from
    PRICE_ERA_START), on #114's OOF p_cal joined to the store's results, one fold at a time; write
    the out-of-fold file (fold, fit id and train_end of every scored race) and a manifest under
    the data dir, and append one record per fold (failed folds included) to Japan's registry.

    The in-sample fit `run_fit` writes and the current.json pointer are not read or written."""
    family = read_family()
    _check_family(family)
    oof_path = Path(oof_path)
    store = processed_dir("jra")
    runners_path, races_path = store / "runners.parquet", store / "races.parquet"
    days = _development_dates(races_path)
    frame = _fit_frame(_read_oof(oof_path), runners_path)
    frame["race_date"] = frame["race_id"].map(days)
    frame = frame[frame["race_date"].notna()].reset_index(drop=True)  # development races only
    scheme = load_country_scheme(COUNTRY)
    folds = _calendar_folds(frame["race_date"], sorted(set(days)), scheme)

    registry = default_registry(COUNTRY)
    on_record = registry.records(FOLDS_FAMILY_ID)  # a rerun of the same run adds nothing
    fits: dict[str, OrderingFit] = {}
    entries, parts = [], []
    for fold in folds:
        key = fold_id(fold)
        entry = {
            "fold": key,
            "train_end": fold.train_end.isoformat(),
            "test_start": fold.test_start.isoformat(),
            "test_end": fold.test_end.isoformat(),
        }
        try:
            fit = fit_ordering(frame.iloc[fold.train_idx], family=family)
        except ValueError as exc:  # no clean race to fit on: a failed fold
            fit = None
            entry.update(status="failed", error=str(exc))
        else:
            fits[key] = fit
            entry.update(status="scored", fit=json.loads(fit.to_json()))
            race_ids = pd.unique(frame["race_id"].iloc[fold.test_idx])
            parts.append(
                pd.DataFrame(
                    {
                        "race_id": race_ids,
                        "fold": key,
                        "fit_id": fit.fit_id,
                        "train_end": fold.train_end,
                    }
                )
            )
        record = _fold_record(fold=fold, fit=fit, family=family, scheme=scheme, oof_path=oof_path)
        if record not in on_record:
            entry["run_id"] = registry.append(record)
        entries.append(entry)

    run_key = json.dumps([[e["fold"], e.get("fit", {}).get("fit_id")] for e in entries])
    run_id = hashlib.sha256(run_key.encode()).hexdigest()[:12]
    out_dir = data_dir() / "models" / "japan" / "v0"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ordering_folds_oof-{run_id}.parquet"
    manifest_path = out_dir / f"manifest-ordering_folds-{run_id}.json"
    schema = pa.schema(
        [
            ("race_id", pa.string()),
            ("fold", pa.string()),
            ("fit_id", pa.string()),
            ("train_end", pa.date32()),
        ]
    )
    oof = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=schema.names)
    pq.write_table(pa.Table.from_pandas(oof, schema=schema, preserve_index=False), out_path)
    manifest = {
        "id": run_id,
        "family": family,
        "registry_family": FOLDS_FAMILY_ID,
        "fold_scheme": dataclasses.asdict(scheme),
        "training_start": PRICE_ERA_START.isoformat(),
        "n_folds": len(folds),
        "n_scored_folds": len(fits),
        "n_oof_races": int(len(oof)),
        "folds": entries,
        "oof": {"path": str(oof_path), "sha256": _sha256(oof_path)},
        "runners": {"path": str(runners_path), "sha256": _sha256(runners_path)},
        "git_sha": _git_sha(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "oof_path": str(out_path),
        "manifest_path": str(manifest_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def ordering_fit_command(
    oof: Annotated[
        Path, typer.Option("--oof", help="#114's win_calibration_oof-<id>.parquet (p_cal: p_win).")
    ],
    folds: Annotated[
        bool,
        typer.Option("--folds", help="Fit one ordering per walk-forward fold of folds.yaml."),
    ] = False,
) -> None:
    """Refit the v0 ordering per walk-forward fold, with its out-of-fold file (#797)."""
    if not folds:
        typer.echo(
            "only --folds is supported here; the in-sample fit is "
            "`python -m horsetrack.countries.japan.models.v0.ordering --fit --oof PATH`",
            err=True,
        )
        raise typer.Exit(2)
    manifest = run_folds(oof)
    typer.echo(json.dumps({k: v for k, v in manifest.items() if k != "folds"}, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m horsetrack.countries.japan.models.v0.ordering")
    parser.add_argument("--fit", action="store_true", required=True, help="fit the discounts")
    parser.add_argument("--oof", type=Path, required=True, help="out-of-fold Win probabilities")
    parser.add_argument("--out", type=Path, default=None, help="output directory")
    args = parser.parse_args(argv)
    print(json.dumps(run_fit(args.oof, args.out), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
