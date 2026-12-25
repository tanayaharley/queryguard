"""Decide whether two query results say the same thing."""

from collections import Counter
from collections.abc import Iterator
from typing import Any

Rows = list[list[Any]]


def _cell(value: Any) -> Any:
    return round(float(value), 2) if isinstance(value, int | float) else value


def _column_maps(gold: Rows, got: Rows) -> Iterator[list[int]]:
    """Every way to assign each gold column to a distinct result column with the same values."""
    gold_columns = [Counter(c) for c in zip(*gold, strict=True)]
    got_columns = [Counter(c) for c in zip(*got, strict=True)]

    def extend(chosen: list[int]) -> Iterator[list[int]]:
        if len(chosen) == len(gold_columns):
            yield chosen
            return
        for i, column in enumerate(got_columns):
            if i not in chosen and column == gold_columns[len(chosen)]:
                yield from extend([*chosen, i])

    return extend([])


def same_result(gold: Rows, got: Rows, ordered: bool, allow_extra: bool) -> bool:
    if len(gold) != len(got) or not gold:
        return len(gold) == len(got)
    if len(got[0]) < len(gold[0]) or (not allow_extra and len(got[0]) != len(gold[0])):
        return False
    gold = [[_cell(v) for v in row] for row in gold]
    got = [[_cell(v) for v in row] for row in got]
    target = [tuple(row) for row in gold]
    for columns in _column_maps(gold, got):
        candidate = [tuple(row[i] for i in columns) for row in got]
        if candidate == target if ordered else Counter(candidate) == Counter(target):
            return True
    return False
