"""Wczytywanie i zapis plików CSV z kontrolowanymi komunikatami błędów."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

ENCODINGS = ("utf-8", "cp1250")
SEPARATORS = ",;"


def load_csv(path: str | Path, sep: str | None = None) -> pd.DataFrame:
    """Wczytuje CSV; separator i kodowanie są wykrywane, jeśli ich nie podano."""
    path = _existing_file(path)
    encoding = detect_encoding(path)
    separator = sep or detect_separator(path, encoding)
    frame = _read(path, separator, encoding)
    if frame.empty:
        raise ValueError("Plik nie zawiera rekordów.")
    return convert_decimal_commas(frame)


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    except OSError as exc:
        raise ValueError(f"Nie udało się zapisać {path}: {exc.strerror}. "
                         "Sprawdź uprawnienia lub wybierz inny katalog.") from None
    return path


def convert_decimal_commas(frame: pd.DataFrame) -> pd.DataFrame:
    """Kolumny tekstowe z liczbami w formacie „1234,5” (polski Excel) zamienia na liczby.

    Kolumna jest zamieniana tylko wtedy, gdy KAŻDA niepusta wartość jest liczbą.
    """
    result = frame.copy()
    for column in frame.columns:
        values = frame[column]
        if not pd.api.types.is_string_dtype(values) or values.dropna().empty:
            continue
        numbers = pd.to_numeric(values.str.replace(",", ".", regex=False), errors="coerce")
        if numbers.notna().sum() == values.notna().sum():
            result[column] = numbers
    return result


def detect_encoding(path: Path) -> str:
    content = path.read_bytes()
    for encoding in ENCODINGS:
        try:
            content.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    raise ValueError("Nieobsługiwane kodowanie pliku. Zapisz plik jako UTF-8.")


def detect_separator(path: Path, encoding: str) -> str:
    with open(path, encoding=encoding, newline="") as file:
        sample = file.read(4096)
    try:
        return csv.Sniffer().sniff(sample, delimiters=SEPARATORS).delimiter
    except csv.Error:
        return ","


def _existing_file(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Nie znaleziono pliku: {path}")
    return path


def _read(path: Path, sep: str, encoding: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=sep, encoding=encoding)
    except pd.errors.EmptyDataError:
        raise ValueError("Plik jest pusty.") from None
    except pd.errors.ParserError as exc:
        raise ValueError(f"Wadliwy wiersz w pliku ({exc}). "
                         "Sprawdź separator i liczbę kolumn.") from None
