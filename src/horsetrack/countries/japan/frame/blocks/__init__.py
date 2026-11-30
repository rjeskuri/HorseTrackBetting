"""The frame's blocks (#893): each module here declares a `BLOCKS` tuple of `spec.Block`s.

`registry()` finds the modules on this package's `__path__` on every call, imports them in name
order and collects their blocks, in that order. A task that adds a block adds one module and edits
no shared list. A block name declared twice is a ValueError naming both modules, and so is a column
name declared in two modules unless it is a key of one of them (a long block keyed by a spine
column, such as horse_no, or carrying a spine key, such as horse_id).
"""

from __future__ import annotations

import importlib
import pkgutil

from horsetrack.countries.japan.frame.spec import Block


def registry() -> dict[str, Block]:
    """Every block of every module of the package, by name, in module name order."""
    blocks: dict[str, Block] = {}
    homes: dict[str, str] = {}  # block name -> its module
    columns: dict[str, list[tuple[str, str]]] = {}  # column name -> [(its module, its kind)]
    for found in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        module = importlib.import_module(f"{__name__}.{found.name}")
        for block in getattr(module, "BLOCKS", ()):
            if not isinstance(block, Block):
                raise TypeError(f"{found.name}.BLOCKS holds {block!r}, not a Block")
            if block.name in homes:
                raise ValueError(
                    f"block {block.name!r} is declared in {homes[block.name]} and {found.name}"
                )
            homes[block.name] = found.name
            for column in block.columns():
                seen = columns.setdefault(column.name, [])
                clash = next((m for m, kind in seen if "key" not in (kind, column.kind)), None)
                if clash is not None:
                    raise ValueError(
                        f"column {column.name!r} is declared in {clash} and {found.name} "
                        f"(block {block.name!r})"
                    )
                seen.append((found.name, column.kind))
            blocks[block.name] = block
    return blocks
