"""Operacje czyszczenia jako czyste funkcje.

Każda funkcja przyjmuje DataFrame i zwraca NOWY DataFrame (albo maskę),
nigdy nie modyfikuje argumentu. Dzięki temu łatwo je testować i łączyć.
"""
from __future__ import annotations

import pandas as pd

from studio.validation import (parse_number, require_choice, require_column,
                               require_numeric, require_range, require_values)

MISSING_STRATEGIES = ("drop", "mean", "median", "mode", "constant")
ACTIONS = ("flag", "nan", "clip", "drop")

Bounds = tuple[float, float]


def drop_duplicates(df: pd.DataFrame, subset: list[str] | None = None) -> pd.DataFrame:
    return df.drop_duplicates(subset=subset).reset_index(drop=True)


def fill_missing(df: pd.DataFrame, column: str, strategy: str,
                 value: object = None) -> pd.DataFrame:
    require_column(df, column)
    require_choice(strategy, MISSING_STRATEGIES, "strategia")
    if strategy == "drop":
        return df.dropna(subset=[column]).reset_index(drop=True)

    result = df.copy()
    result[column] = result[column].fillna(fill_value(df, column, strategy, value))
    return result


def fill_value(df: pd.DataFrame, column: str, strategy: str, value: object = None) -> object:
    """Wartość, którą zostaną uzupełnione braki w kolumnie."""
    if strategy == "constant":
        return _constant_value(df, column, value)
    if strategy == "mode":
        return require_values(df[column], column).mode().iloc[0]

    values = require_values(require_numeric(df, column), column)
    return values.mean() if strategy == "mean" else values.median()


def _constant_value(df: pd.DataFrame, column: str, value: object) -> object:
    """Stała do uzupełnienia; dla kolumny liczbowej musi być liczbą."""
    if value is None or str(value).strip() == "":
        raise ValueError("Strategia 'constant' wymaga podania wartości.")
    if pd.api.types.is_numeric_dtype(df[column]):
        return parse_number(str(value), "wartość")
    return value


def range_mask(df: pd.DataFrame, column: str, bounds: Bounds) -> pd.Series:
    """True dla rekordów poza przedziałem [min, max]. Braki nie są oznaczane."""
    require_range(*bounds)
    values = require_numeric(df, column)
    low, high = bounds
    return values.notna() & ((values < low) | (values > high))


def iqr_bounds(df: pd.DataFrame, column: str, k: float = 1.5) -> Bounds:
    """Granice Q1 - k·IQR i Q3 + k·IQR."""
    if k <= 0:
        raise ValueError("Współczynnik IQR musi być dodatni (zwykle 1.5 lub 3).")
    q1, q3 = require_numeric(df, column).quantile([0.25, 0.75])
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        raise ValueError(f"IQR kolumny '{column}' wynosi 0 (ponad połowa wartości jest równa) – "
                         "metoda IQR oznaczyłaby wszystko. Użyj reguły zakresu.")
    return q1 - k * iqr, q3 + k * iqr


def apply_action(df: pd.DataFrame, column: str, mask: pd.Series, action: str,
                 bounds: Bounds, flag_column: str | None = None) -> pd.DataFrame:
    """Obsługuje rekordy wskazane maską.

    flag – dodaje kolumnę logiczną, nan – zamienia na brak,
    clip – przycina do granic, drop – usuwa rekordy.
    """
    require_choice(action, ACTIONS, "akcja")
    result = df.copy()
    if action == "flag":
        result[flag_column or f"{column}_flag"] = mask
    elif action == "nan":
        result[column] = result[column].astype(float).mask(mask)
    elif action == "clip":
        result[column] = result[column].clip(*bounds)
    elif action == "drop":
        result = result[~mask].reset_index(drop=True)
    return result
