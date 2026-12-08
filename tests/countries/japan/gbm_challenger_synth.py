"""Synthetic worlds and ridge-anchor artifacts for the GBM challenger (#1306).

Nothing here calls the code under test (`studies.gbm_challenger`). The world is
`win_return_synth`'s (#1294) on a shorter calendar, from `START` (2019-07-01) to 2021-06-30, so a
LightGBM fold fits in well under a second; the planted ineligible races and the T-3 board are
`win_return_synth`'s.

The anchor is #1294's export, written by hand in its layout (`win_return._export`):
`<data>/features/japan/models/condlogit/<decision>/<anchor family>-<anchor spec hash[:16]>/
<quarter>/condlogit_from_2003-predictions.parquet` with race_id, horse_id, p, f, b, u, one row per
runner priced at d in a kept race of the quarter. Its p is not the market and not derivable from
the frame: `weak_anchor_p` is softmax(0.7 ln q_d + 0.25 z), z seeded noise (the planted x_signal
is absent, so a tree model that learns it beats it), `strong_anchor_p` puts 0.9 on the race's
winners (an oracle no model trained on the past can match).

`write_anchor(..., decoys=True)` also plants what a reader of the anchor must not touch: an
unreadable `condlogit_from_2003.json` (the fitted model), a `condlogit_from_2020_09_26-
predictions.parquet` (another model) and, beside the anchor's folder, another family version's
export (`<family>-0000000000000000`), both with uniform p, and a `2020Q4` folder (not a frozen
quarter) whose parquet is not a parquet file.
"""

from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import win_return_synth as synth

from horsetrack.core.eval.registry import Registry
from horsetrack.countries.japan.studies import win_return as wr

START = date(2019, 7, 1)
SEED = 1306
QUARTERS = ["2021Q1", "2021Q2"]
DECISIONS = ["BET", "T-3"]
BOOT = {"n_boot": 200, "level": 0.95, "seed": 7}
EDGES = [3.0, 10.0, 30.0]
NULL_SEEDS = [11, 12]
EMBARGO = 7
KEYS = ["race_id", "horse_id"]
OTHER_VERSION = "0" * 16


def world(seed: int = SEED) -> dict[str, pd.DataFrame]:
    """The study frames per decision: BET's (the world with the planted races) and T-3's."""
    bet = synth.with_planted(synth.make_world(seed, start=START))
    return {"BET": bet, "T-3": synth.at_t3(bet, seed + 1)}


def anchor_spec(
    decisions=tuple(DECISIONS), quarters=tuple(QUARTERS), embargo_days: int = EMBARGO
) -> dict:
    """A #1294 spec (`win_return.build_spec`), the anchor the challenger is frozen against."""
    decisions = list(decisions)
    return wr.build_spec(
        families={"alpha": list(synth.FEATURES)},
        fills={d: {"alpha": "fold_mean" if d == "BET" else "median"} for d in decisions},
        late=["late_move"],
        decisions=decisions,
        quarters=list(quarters),
        ridge_grid=[1.0],
        late_grid=[1.0],
        inner_splits=2,
        embargo_days=embargo_days,
        bootstrap=dict(BOOT),
        odds_edges=list(EDGES),
        null_seeds=list(NULL_SEEDS),
    )


def registry(path: Path) -> Registry:
    path.mkdir(parents=True, exist_ok=True)
    return Registry(path / "registry.jsonl", holdout_log=path / "holdout.jsonl")


def frozen_hash(family_id: str, spec: dict) -> str:
    """The hash `Registry.freeze_family` gives `spec`, from a throwaway registry."""
    with tempfile.TemporaryDirectory() as folder:
        return registry(Path(folder)).freeze_family(family_id, spec)


def quarter_labels(race_date) -> np.ndarray:
    stamps = pd.to_datetime(pd.Series(race_date))
    return (stamps.dt.year.astype(str) + "Q" + stamps.dt.quarter.astype(str)).to_numpy()


def kept_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """By hand: the runners priced at d of the races the owner's rule keeps (#1292)."""
    kept = synth.kept_races(frame)
    priced = np.isfinite(frame["odds_d"].to_numpy(dtype=float))
    return frame[frame["race_id"].isin(kept).to_numpy() & priced]


def scored_rows(frame: pd.DataFrame, quarters=tuple(QUARTERS)) -> pd.DataFrame:
    """The kept rows of the scored quarters, with their quarter label."""
    rows = kept_rows(frame)
    label = quarter_labels(rows["race_date"])
    rows = rows[np.isin(label, list(quarters))]
    return rows.assign(quarter=quarter_labels(rows["race_date"]))


def training_rows(frame: pd.DataFrame, quarter: str, embargo_days: int = EMBARGO) -> pd.DataFrame:
    """The kept rows at least `embargo_days` before the quarter's first day."""
    year, q = int(quarter[:4]), int(quarter[-1])
    cutoff = pd.Timestamp(date(year, 3 * (q - 1) + 1, 1)) - pd.Timedelta(days=embargo_days)
    rows = kept_rows(frame)
    return rows[pd.to_datetime(rows["race_date"]) <= cutoff]


def race_softmax(score, race_id) -> np.ndarray:
    score = pd.Series(np.asarray(score, dtype=float))
    race = np.asarray(race_id)
    top = score.groupby(race).transform("max")
    e = np.exp(score - top)
    return (e / e.groupby(race).transform("sum")).to_numpy()


def market_q(rows: pd.DataFrame) -> np.ndarray:
    return synth.market_q(rows.reset_index(drop=True)).to_numpy(dtype=float)


def weak_anchor_p(rows: pd.DataFrame) -> np.ndarray:
    z = np.random.default_rng(SEED).normal(0.0, 1.0, len(rows))
    return race_softmax(0.7 * np.log(market_q(rows)) + 0.25 * z, rows["race_id"].to_numpy())


def strong_anchor_p(rows: pd.DataFrame) -> np.ndarray:
    race = rows["race_id"].to_numpy()
    won = rows["won"].to_numpy(dtype=bool)
    k = pd.Series(won.astype(float)).groupby(race).transform("sum").to_numpy()
    n = pd.Series(np.ones(len(rows))).groupby(race).transform("sum").to_numpy()
    return np.where(won, 0.9 / k, 0.1 / (n - k))


def anchor_root(data: Path, decision: str, spec_hash: str, family_id: str = wr.FAMILY_ID) -> Path:
    base = data / "features" / "japan" / "models" / "condlogit" / decision
    return base / f"{family_id}-{spec_hash[:16]}"


def _export(rows: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    race = rows["race_id"].to_numpy()
    ln_p = np.log(p)
    f = ln_p - pd.Series(ln_p).groupby(race).transform("mean").to_numpy()
    return pd.DataFrame(
        {
            "race_id": race,
            "horse_id": rows["horse_id"].to_numpy(),
            "p": p,
            "f": f,
            "b": np.ones(len(rows)),
            "u": ln_p,
        }
    )


def _uniform(table: pd.DataFrame) -> pd.DataFrame:
    size = table.groupby("race_id")["p"].transform("size").to_numpy(dtype=float)
    return table.assign(p=1.0 / size)


def write_anchor(
    data: Path, spec: dict, spec_hash: str, frames: dict, make_p, *, decoys: bool = True
) -> pd.DataFrame:
    """#1294's out-of-fold export of the anchor, per decision x quarter of `spec`; returns the
    anchor's p as written: decision, quarter, race_id, horse_id, p."""
    written = []
    for decision in spec["decisions"]:
        rows = scored_rows(frames[decision], spec["quarters"])
        table = _export(rows, make_p(rows))
        label = rows["quarter"].to_numpy()
        root = anchor_root(data, decision, spec_hash)
        other = anchor_root(data, decision, OTHER_VERSION)
        for quarter in spec["quarters"]:
            sub = table[label == quarter].reset_index(drop=True)
            folder = root / quarter
            folder.mkdir(parents=True, exist_ok=True)
            sub.to_parquet(folder / f"{wr.MAIN_MODEL}-predictions.parquet", index=False)
            written.append(
                sub[["race_id", "horse_id", "p"]].assign(decision=decision, quarter=quarter)
            )
            if decoys:
                (folder / f"{wr.MAIN_MODEL}.json").write_text("{not a fitted model", "utf-8")
                _uniform(sub).to_parquet(
                    folder / f"{wr.RECENT_MODEL}-predictions.parquet", index=False
                )
                (other / quarter).mkdir(parents=True, exist_ok=True)
                _uniform(sub).to_parquet(
                    other / quarter / f"{wr.MAIN_MODEL}-predictions.parquet", index=False
                )
        if decoys:
            stray = root / "2020Q4"
            stray.mkdir(parents=True, exist_ok=True)
            (stray / f"{wr.MAIN_MODEL}-predictions.parquet").write_bytes(b"not a parquet file")
    return pd.concat(written, ignore_index=True)
