"""The registered warm-ups beside the fold scheme (ticket #1142; D9 as amended 2026-12-04, owner).

D9's amendment keeps the members' minimum training at 22 quarters and adds two shorter warm-ups:
the level-2 stack (any model trained on members' out-of-fold predictions) needs 8 quarters of
member predictions, and a crowd-only late layer its own registered warm-up of at least 8 quarters.

Contract pinned here (the coder implements what these tests call):

- The warm-ups live in a top-level `warmups:` section of countries/<country>/config/folds.yaml,
  beside `folds:` and never inside it, so `load_scheme` / `load_country_scheme` keep returning the
  7-field scheme unchanged.
- `horsetrack.core.eval.folds.Warmups`, a frozen dataclass with `stack_min_train` and
  `late_min_train` (in the scheme's unit, quarters for Japan), each an int (not a bool) of at
  least 1, else ValueError naming the field.
- `Warmups.from_mapping(fields)`: every field required, none defaulted, unknown keys refused with a
  ValueError naming them.
- `load_warmups(path)` reads the `warmups:` section of a config file and
  `load_country_warmups(country)` that of the country's `folds` config (through
  `load_country_yaml`); both raise ValueError mentioning "warmups" when the section is absent or
  not a mapping.

Every config here is written by hand into tmp_path, except the Japan checks, which read the
committed file.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from horsetrack.core import config as core_config

# Reached through the module so that, before the warm-ups exist, each test fails on an
# AttributeError naming what is missing rather than the whole file failing to import.
from horsetrack.core.eval import folds as folds_module
from horsetrack.core.eval.folds import FoldScheme, load_scheme

REPO_ROOT = Path(__file__).resolve().parents[3]
JAPAN_CONFIG = REPO_ROOT / "src" / "horsetrack" / "countries" / "japan" / "config" / "folds.yaml"

# Japan's signed scheme, unchanged by the amendment (members still need 22 quarters).
JAPAN_SCHEME = {
    "unit": "quarter",
    "test_length": 1,
    "step": 1,
    "min_train": 22,
    "window": "expanding",
    "embargo_days": 7,
    "anchor_month": 1,
}
WARMUP_FIELDS = ("stack_min_train", "late_min_train")


def section(name: str, fields: dict) -> str:
    """One top-level YAML mapping section, written by hand (no yaml library needed)."""
    return "\n".join([f"{name}:"] + [f"  {k}: {v}" for k, v in fields.items()]) + "\n"


def config_text(warmups: dict | None, *, folds: dict | None = JAPAN_SCHEME, extra: str = "") -> str:
    """A folds config: an optional `folds:` section, an optional `warmups:` section, extra text."""
    text = extra
    if folds is not None:
        text += section("folds", folds)
    if warmups is not None:
        text += section("warmups", warmups)
    return text


@pytest.fixture
def countries_dir(tmp_path, monkeypatch):
    """A stand-in for src/horsetrack/countries, so a country's config/folds.yaml can be written."""
    monkeypatch.setattr(core_config, "_COUNTRIES", tmp_path)
    core_config.load_country_yaml.cache_clear()
    yield tmp_path
    core_config.load_country_yaml.cache_clear()


def write_country_folds(countries: Path, country: str, text: str) -> Path:
    path = countries / country / "config" / "folds.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    return path


# --- Japan's amended config -----------------------------------------------------------------------


def test_the_japan_warmups_are_8_quarters_for_the_stack_and_the_late_layer():
    expected = folds_module.Warmups(stack_min_train=8, late_min_train=8)
    assert folds_module.load_country_warmups("japan") == expected
    assert folds_module.load_warmups(JAPAN_CONFIG) == expected
    # the warm-ups sit beside the members' scheme and leave it as signed: 22 quarters
    scheme = folds_module.load_country_scheme("japan")
    assert scheme == FoldScheme(**JAPAN_SCHEME)
    assert scheme.min_train == 22
    assert load_scheme(JAPAN_CONFIG) == FoldScheme(**JAPAN_SCHEME)


# --- the loaders, on varied files -----------------------------------------------------------------

# Each case: the warm-ups, the `folds:` section beside them (None: none), any other text.
# Values differ per field and per case, and from the scheme's min_train, so neither a constant nor a
# read of the wrong key passes.
LOADER_CASES = {
    "japan-like": ({"stack_min_train": 8, "late_min_train": 8}, JAPAN_SCHEME, ""),
    "minimum-one": ({"stack_min_train": 1, "late_min_train": 1}, JAPAN_SCHEME, ""),
    "stack-longer": ({"stack_min_train": 12, "late_min_train": 3}, JAPAN_SCHEME, ""),
    "late-first-and-longer": ({"late_min_train": 40, "stack_min_train": 5}, None, ""),
    "monthly-scheme-and-other-sections": (
        {"stack_min_train": 24, "late_min_train": 18},
        {**JAPAN_SCHEME, "unit": "month", "min_train": 66, "anchor_month": 4},
        "# evaluation settings\nmetrics:\n  primary: log_loss\n  bootstrap: 1000\n",
    ),
}


@pytest.mark.parametrize("case", LOADER_CASES)
def test_load_warmups_reads_the_warmups_section(tmp_path, case):
    warmups, folds, extra = LOADER_CASES[case]
    path = tmp_path / "folds.yaml"
    path.write_text(config_text(warmups, folds=folds, extra=extra))
    got = folds_module.load_warmups(path)
    assert got == folds_module.Warmups(**warmups)
    assert (got.stack_min_train, got.late_min_train) == (
        warmups["stack_min_train"],
        warmups["late_min_train"],
    )
    if folds is not None:
        # the scheme beside the warm-ups still loads, untouched by them
        assert load_scheme(path) == FoldScheme(**folds)


@pytest.mark.parametrize("case", LOADER_CASES)
def test_load_country_warmups_reads_the_countrys_folds_config(countries_dir, case):
    warmups, folds, extra = LOADER_CASES[case]
    country = f"land-{case}"  # a distinct country per case, so no cached answer can carry over
    write_country_folds(countries_dir, country, config_text(warmups, folds=folds, extra=extra))
    # a decoy beside it: the warm-ups come from folds.yaml, not another file of the country
    decoy = {"stack_min_train": 99, "late_min_train": 77}
    (countries_dir / country / "config" / "evaluation.yaml").write_text(config_text(decoy))
    assert folds_module.load_country_warmups(country) == folds_module.Warmups(**warmups)
    if folds is not None:
        assert folds_module.load_country_scheme(country) == FoldScheme(**folds)


@pytest.mark.parametrize("case", LOADER_CASES)
def test_from_mapping_builds_the_warmups(case):
    warmups, _, _ = LOADER_CASES[case]
    got = folds_module.Warmups.from_mapping(warmups)
    assert got == folds_module.Warmups(**warmups)
    assert got.stack_min_train == warmups["stack_min_train"]
    assert got.late_min_train == warmups["late_min_train"]


def test_warmups_is_a_frozen_pair_of_fields():
    w = folds_module.Warmups(stack_min_train=8, late_min_train=8)
    assert {f.name for f in dataclasses.fields(w)} == set(WARMUP_FIELDS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        w.stack_min_train = 4  # type: ignore[misc]
    assert w != folds_module.Warmups(stack_min_train=8, late_min_train=9)


# --- refusals: missing and unknown fields ---------------------------------------------------------

GOOD = {"stack_min_train": 6, "late_min_train": 9}


@pytest.mark.parametrize("missing", WARMUP_FIELDS)
def test_a_missing_field_is_refused_everywhere(tmp_path, countries_dir, missing):
    fields = {k: v for k, v in GOOD.items() if k != missing}
    with pytest.raises(ValueError, match=missing):
        folds_module.Warmups.from_mapping(fields)

    path = tmp_path / "file-folds.yaml"
    path.write_text(config_text(fields))
    with pytest.raises(ValueError, match=missing):
        folds_module.load_warmups(path)

    write_country_folds(countries_dir, f"missing-{missing}", config_text(fields))
    with pytest.raises(ValueError, match=missing):
        folds_module.load_country_warmups(f"missing-{missing}")


def test_an_empty_warmups_mapping_names_both_fields(tmp_path):
    path = tmp_path / "folds.yaml"
    path.write_text(section("folds", JAPAN_SCHEME) + "warmups: {}\n")
    with pytest.raises(ValueError) as err:
        folds_module.load_warmups(path)
    assert all(name in str(err.value) for name in WARMUP_FIELDS)


@pytest.mark.parametrize("unknown", ["meld_min_train", "min_train", "late_min_trian"])
def test_an_unknown_field_is_refused_everywhere(tmp_path, countries_dir, unknown):
    fields = {**GOOD, unknown: 8}
    with pytest.raises(ValueError, match=unknown):
        folds_module.Warmups.from_mapping(fields)

    path = tmp_path / "file-folds.yaml"
    path.write_text(config_text(fields))
    with pytest.raises(ValueError, match=unknown):
        folds_module.load_warmups(path)

    write_country_folds(countries_dir, f"unknown-{unknown}", config_text(fields))
    with pytest.raises(ValueError, match=unknown):
        folds_module.load_country_warmups(f"unknown-{unknown}")


# --- refusals: values that are not a positive int -------------------------------------------------

# Python value -> the same value as YAML text.
BAD_VALUES = {
    "true": (True, "true"),
    "false": (False, "false"),
    "zero": (0, "0"),
    "minus-one": (-1, "-1"),
    "minus-eight": (-8, "-8"),
    "string": ("8", "'8'"),
    "float": (8.0, "8.0"),
    "null": (None, "null"),
}


@pytest.mark.parametrize("field", WARMUP_FIELDS)
@pytest.mark.parametrize("bad", BAD_VALUES)
def test_a_value_that_is_not_a_positive_int_is_refused(tmp_path, field, bad):
    value, yaml_text = BAD_VALUES[bad]
    with pytest.raises(ValueError, match=field):
        folds_module.Warmups(**{**GOOD, field: value})
    with pytest.raises(ValueError, match=field):
        folds_module.Warmups.from_mapping({**GOOD, field: value})

    path = tmp_path / "folds.yaml"
    path.write_text(config_text({**GOOD, field: yaml_text}))
    with pytest.raises(ValueError, match=field):
        folds_module.load_warmups(path)


@pytest.mark.parametrize("field", WARMUP_FIELDS)
def test_the_other_field_stays_valid_when_one_is_bad(field):
    # the error names the field at fault, not its valid neighbour
    other = next(f for f in WARMUP_FIELDS if f != field)
    with pytest.raises(ValueError) as err:
        folds_module.Warmups(**{**GOOD, field: 0})
    assert field in str(err.value)
    assert other not in str(err.value)


# --- refusals: no `warmups:` mapping --------------------------------------------------------------

BARE_CONFIGS = {
    "empty": "",
    "only-the-scheme": section("folds", JAPAN_SCHEME),
    "other-sections": "metrics:\n  primary: log_loss\n",
    "warmups-a-number": section("folds", JAPAN_SCHEME) + "warmups: 8\n",
    "warmups-a-list": section("folds", JAPAN_SCHEME) + "warmups: [8, 8]\n",
    "warmups-null": section("folds", JAPAN_SCHEME) + "warmups:\n",
    "warmups-a-string": "warmups: quarterly\n",
    "fields-at-top-level": (
        section("folds", JAPAN_SCHEME) + "stack_min_train: 8\nlate_min_train: 8\n"
    ),
}


@pytest.mark.parametrize("case", BARE_CONFIGS)
def test_load_warmups_refuses_a_config_without_a_warmups_mapping(tmp_path, case):
    path = tmp_path / "folds.yaml"
    path.write_text(BARE_CONFIGS[case])
    with pytest.raises(ValueError, match="warmups"):
        folds_module.load_warmups(path)


@pytest.mark.parametrize("case", BARE_CONFIGS)
def test_load_country_warmups_refuses_a_config_without_a_warmups_mapping(countries_dir, case):
    write_country_folds(countries_dir, f"bare-{case}", BARE_CONFIGS[case])
    with pytest.raises(ValueError, match="warmups"):
        folds_module.load_country_warmups(f"bare-{case}")


def test_the_scheme_loader_ignores_the_warmups_section(tmp_path, countries_dir):
    # a file holding both sections: the scheme comes back as the 7 fields, the warm-ups apart
    text = config_text({"stack_min_train": 3, "late_min_train": 11})
    path = tmp_path / "folds.yaml"
    path.write_text(text)
    write_country_folds(countries_dir, "both", text)
    assert load_scheme(path) == FoldScheme(**JAPAN_SCHEME)
    assert folds_module.load_country_scheme("both") == FoldScheme(**JAPAN_SCHEME)
    assert folds_module.load_warmups(path) == folds_module.Warmups(
        stack_min_train=3, late_min_train=11
    )
    assert folds_module.load_country_warmups("both") == folds_module.Warmups(
        stack_min_train=3, late_min_train=11
    )
