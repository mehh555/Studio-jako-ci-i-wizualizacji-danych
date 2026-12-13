"""Cztery typy wykresów i korelacja dla danych przed i po czyszczeniu.

Użycie:
    python make_plots.py dane/housing.csv wyniki/cleaned.csv --out wyniki

Każdy wykres zapisywany jest jako PNG i SVG w wyniki/plots/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from studio import plots, profiling
from studio.io import load_csv

PLOTS = {
    "histogram": (plots.histogram, {"column": "median_income"}),
    "scatter": (plots.scatter, {"x": "median_income", "y": "median_house_value"}),
    "boxplot": (plots.boxplot, {"column": "median_house_value", "by": "ocean_proximity"}),
    "bar_counts": (plots.barplot, {"category": "ocean_proximity"}),
    "bar_mean": (plots.barplot, {"category": "ocean_proximity",
                                 "value": "median_house_value"}),
    "correlation": (plots.correlation_heatmap, {}),
}
EXPORT_EXTENSIONS = ("png", "svg")

CORRELATION_NOTE = """
Interpretacja: korelacja opisuje współwystępowanie, nie przyczynę.
total_rooms, total_bedrooms, population i households korelują silnie, bo wszystkie
rosną z wielkością dzielnicy (wspólny czynnik), a nie dlatego, że jedna powoduje
drugą. Dodatnia korelacja median_income z median_house_value nie dowodzi, że dochód
"podnosi" ceny – obie zmienne zależą m.in. od lokalizacji."""


def build_figures(df: pd.DataFrame, title_suffix: str) -> dict[str, Figure]:
    """Buduje wszystkie wykresy; niepoprawne są pomijane z komunikatem."""
    figures = {}
    for name, (build, params) in PLOTS.items():
        try:
            figures[name] = build(df, **params, title_suffix=title_suffix)
        except ValueError as exc:
            print(f"Pominięto {name}: {exc}")
    return figures


def save_figures(figures: dict[str, Figure], out_dir: Path, label: str) -> None:
    for name, fig in figures.items():
        for ext in EXPORT_EXTENSIONS:
            plots.save_figure(fig, out_dir / f"{name}_{label}.{ext}")
    print(f"Zapisano {len(figures)} wykresów '{label}' w {out_dir}")


def print_correlations(df: pd.DataFrame) -> None:
    print("\nNajsilniejsze korelacje (dane po czyszczeniu):")
    print(profiling.strongest_correlations(df).round(3).to_string())
    print(CORRELATION_NOTE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_csv", type=Path, help="dane przed czyszczeniem")
    parser.add_argument("cleaned_csv", type=Path, help="dane po czyszczeniu")
    parser.add_argument("--out", type=Path, default=Path("wyniki"), help="katalog wyników")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out / "plots"
    try:
        datasets = {"before": load_csv(args.raw_csv), "after": load_csv(args.cleaned_csv)}
        for label, df in datasets.items():
            suffix = " (przed)" if label == "before" else " (po)"
            save_figures(build_figures(df, suffix), out_dir, label)
        print_correlations(datasets["after"])
    except ValueError as exc:
        print(f"Błąd: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
