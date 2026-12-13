"""Wspólne sprawdzenia danych wejściowych. Każde rzuca ValueError z podpowiedzią."""
from __future__ import annotations

from collections.abc import Collection

import pandas as pd


def require_column(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise ValueError(f"Brak kolumny '{column}'.")
    return df[column]


def require_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    values = require_column(df, column)
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        raise ValueError(f"Kolumna '{column}' nie jest liczbowa – wybierz kolumnę liczbową.")
    return values


def require_values(values: pd.Series, column: str) -> pd.Series:
    """Zwraca wartości bez braków; pusta kolumna jest błędem."""
    present = values.dropna()
    if present.empty:
        raise ValueError(f"Kolumna '{column}' nie zawiera żadnych wartości.")
    return present


def require_choice(value: str, allowed: Collection[str], what: str) -> None:
    if value not in allowed:
        raise ValueError(f"Nieznana {what} '{value}'. Dostępne: {', '.join(allowed)}.")


def require_range(low: float, high: float) -> None:
    if low > high:
        raise ValueError(f"Niepoprawny zakres: min ({low}) > max ({high}).")


def parse_number(text: str, field_name: str, default: float | None = None) -> float:
    """Liczba z pola tekstowego; akceptuje przecinek dziesiętny. Puste -> default."""
    text = text.strip().replace(",", ".")
    if not text and default is not None:
        return default
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"Pole '{field_name}' musi być liczbą (np. 1.5).") from None
