"""Profil danych, wykrycie problemów i pipeline czyszczenia (tryb wsadowy).

Użycie:
    python clean_data.py dane/housing.csv --out wyniki

Wynik: raport przed/po na ekranie, wyniki/cleaned.csv, wyniki/change_report.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from studio import cleaning, profiling
from studio.io import save_csv
from studio.session import DataSession

INF = float("inf")
RANGE_RULES = {
    "longitude": ((-125.0, -114.0), "drop"),
    "latitude": ((32.0, 42.0), "drop"),
    "housing_median_age": ((1, 100), "nan"),
    "total_rooms": ((1, INF), "nan"),
    "population": ((1, INF), "nan"),
    "households": ((1, INF), "nan"),
}

NUMERIC_STRATEGY = "median"
TEXT_STRATEGY = "mode"

OUTLIER_COLUMNS = ("median_income", "median_house_value")


def clean(session: DataSession) -> None:
    """Kolejność: duplikaty → wartości spoza zakresu → braki → outliery."""
    session.drop_duplicates()
    apply_range_rules(session)
    fill_all_missing(session)
    flag_outliers(session)


def apply_range_rules(session: DataSession) -> None:
    for column, (bounds, action) in _present(RANGE_RULES, session.current).items():
        session.apply_range(column, bounds, action)


def fill_all_missing(session: DataSession) -> None:
    for column in session.current.columns[session.current.isna().any()]:
        session.fill_missing(column, _missing_strategy(session.current[column]))


def flag_outliers(session: DataSession) -> None:
    for column in OUTLIER_COLUMNS:
        if column in session.current:
            session.handle_outliers(column, action="flag")


def _missing_strategy(values: pd.Series) -> str:
    return NUMERIC_STRATEGY if pd.api.types.is_numeric_dtype(values) else TEXT_STRATEGY


def _present(rules: dict, df: pd.DataFrame) -> dict:
    """Tylko reguły dla kolumn, które istnieją w danym pliku."""
    return {column: rule for column, rule in rules.items() if column in df}


def print_profile(df: pd.DataFrame, header: str) -> None:
    print(f"\n===== {header} =====")
    for key, value in profiling.summary(df).items():
        print(f"{key:>14}: {value}")
    print(profiling.column_profile(df).to_string())


def print_detected_issues(df: pd.DataFrame) -> None:
    print("\n===== Wykryte problemy (bez zmiany danych) =====")
    for column, (bounds, _) in _present(RANGE_RULES, df).items():
        count = int(cleaning.range_mask(df, column, bounds).sum())
        print(f"poza zakresem {column} {list(bounds)}: {count}")
    for column in (c for c in OUTLIER_COLUMNS if c in df):
        bounds = cleaning.iqr_bounds(df, column)
        count = int(cleaning.range_mask(df, column, bounds).sum())
        print(f"outliery IQR {column} [{bounds[0]:.2f}, {bounds[1]:.2f}]: {count}")


def save_outputs(session: DataSession, out_dir: Path) -> None:
    cleaned = save_csv(session.current, out_dir / "cleaned.csv")
    report = save_csv(session.report(), out_dir / "change_report.csv")
    print(f"\nZapisano: {cleaned}, {report}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path, help="plik CSV z danymi surowymi")
    parser.add_argument("--out", type=Path, default=Path("wyniki"), help="katalog wyników")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        session = DataSession.from_csv(args.csv)
        print_profile(session.current, "PRZED czyszczeniem")
        print_detected_issues(session.current)
        clean(session)
        print_profile(session.current, "PO czyszczeniu")
        print("\n===== Raport zmian =====\n" + session.report().to_string(index=False))
        save_outputs(session, args.out)
    except ValueError as exc:
        print(f"Błąd: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
