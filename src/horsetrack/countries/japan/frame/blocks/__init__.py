"""The frame's blocks (#893): each module here declares a `BLOCKS` tuple of `spec.Block`s.

`registry()` finds the modules on this package's `__path__` on every call, imports them in name
order and collects their blocks, in that order. A task that adds a block adds one module and edits
no shared list. A block name declared twice is a ValueError naming both modules, and so is a column
name declared in two modules unless it is a key of one of them (a long block keyed by a spine
column, such as horse_no, or carrying a spine key, such as horse_id) or both blocks are `pairs` or
`long` blocks, which are never joined to the runners frame or to each other (such as the
`avail_utc` of `captures` and `pairs_board`). Each `long` block is a table of its own, so its
columns are checked within that table only, never against the frame's (#907).
"""

from __future__ import annotations

import importlib
import pkgutil

from horsetrack.countries.japan.frame.spec import Block


def registry() -> dict[str, Block]:
    """Every block of every module of the package, by name, in module name order."""
    blocks: dict[str, Block] = {}
    homes: dict[str, str] = {}  # block name -> its module
    # (table, column name) -> [(its module, its kind, whether its block is a pairs or long block)]
    columns: dict[tuple[str, str], list[tuple[str, str, bool]]] = {}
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
            apart = block.panel != "runners"
            table = f"long/{block.name}" if block.panel == "long" else "frame"
            for column in block.columns():
                seen = columns.setdefault((table, column.name), [])
                clash = next(
                    (
                        m
                        for m, kind, other in seen
                        if "key" not in (kind, column.kind) and not (apart and other)
                    ),
                    None,
                )
                if clash is not None:
                    raise ValueError(
                        f"column {column.name!r} is declared in {clash} and {found.name} "
                        f"(block {block.name!r})"
                    )
                seen.append((found.name, column.kind, apart))
            blocks[block.name] = block
    return blocks
