"""Wykresy budowane na podstawie parametrów.

Każda funkcja zwraca matplotlib.figure.Figure, więc ten sam wykres można
zapisać do pliku albo osadzić w Tkinter (FigureCanvasTkAgg).
Niepoprawny dobór kolumn kończy się ValueError z komunikatem.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from studio.profiling import MAX_CATEGORIES, correlation_matrix
from studio.validation import require_column, require_numeric, require_values

EXPORT_FORMATS = (".png", ".pdf", ".svg")


def histogram(df: pd.DataFrame, column: str, title_suffix: str = "") -> Figure:
    values = _plottable_numeric(df, column)
    fig, ax = _new_figure()
    sns.histplot(values, bins="auto", ax=ax)
    return _finish(fig, ax, f"Rozkład: {column}{title_suffix}", column, "Liczba rekordów")


def scatter(df: pd.DataFrame, x: str, y: str, title_suffix: str = "") -> Figure:
    if x == y:
        raise ValueError("Wybierz dwie różne kolumny dla osi X i Y.")
    _plottable_numeric(df, x)
    _plottable_numeric(df, y)
    fig, ax = _new_figure()
    sns.scatterplot(data=df, x=x, y=y, s=10, alpha=0.4, ax=ax)
    return _finish(fig, ax, f"{y} względem {x}{title_suffix}", x, y)


def boxplot(df: pd.DataFrame, column: str, by: str | None = None,
            title_suffix: str = "") -> Figure:
    _plottable_numeric(df, column)
    if by:
        _categorical(df, by)
    fig, ax = _new_figure()
    sns.boxplot(data=df, x=by, y=column, ax=ax)
    return _finish(fig, ax, f"Wykres pudełkowy: {column}{title_suffix}", by or "", column,
                   rotate_x=bool(by))


def barplot(df: pd.DataFrame, category: str, value: str | None = None,
            title_suffix: str = "") -> Figure:
    """Bez `value` – liczność kategorii; z `value` – średnia wartości w kategorii."""
    if value is None:
        heights = _category_counts(df, category)
    else:
        heights = _category_means(df, category, value)
    fig, ax = _new_figure()
    sns.barplot(x=heights.index.astype(str), y=heights.values, ax=ax)
    return _finish(fig, ax, f"{heights.name} wg {category}{title_suffix}",
                   category, heights.name, rotate_x=True)


def correlation_heatmap(df: pd.DataFrame, title_suffix: str = "") -> Figure:
    corr = correlation_matrix(df)
    fig, ax = _new_figure(size=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                ax=ax, annot_kws={"size": 7})
    return _finish(fig, ax, f"Macierz korelacji Pearsona{title_suffix}")


def save_figure(fig: Figure, path: str | Path) -> Path:
    """Zapisuje wykres; format wynika z rozszerzenia (.png, .pdf, .svg)."""
    path = Path(path)
    if path.suffix.lower() not in EXPORT_FORMATS:
        raise ValueError(f"Obsługiwane formaty: {', '.join(EXPORT_FORMATS)}.")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    except OSError as exc:
        raise ValueError(f"Nie udało się zapisać {path}: {exc.strerror}. "
                         "Sprawdź uprawnienia lub wybierz inny katalog.") from None
    return path


def _plottable_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    values = require_values(require_numeric(df, column), column)
    if values.nunique() < 2:
        raise ValueError(f"Kolumna '{column}' jest stała – wykres nie niesie informacji.")
    return values


def _categorical(df: pd.DataFrame, column: str) -> pd.Series:
    values = require_column(df, column)
    if values.nunique() > MAX_CATEGORIES:
        raise ValueError(f"Kolumna '{column}' ma {values.nunique()} kategorii "
                         f"(limit {MAX_CATEGORIES}) – wybierz kolumnę kategoryczną.")
    return values


def _category_counts(df: pd.DataFrame, category: str) -> pd.Series:
    return _categorical(df, category).value_counts().rename("Liczba rekordów")


def _category_means(df: pd.DataFrame, category: str, value: str) -> pd.Series:
    _categorical(df, category)
    _plottable_numeric(df, value)
    means = df.groupby(category)[value].mean().sort_values(ascending=False)
    return means.rename(f"Średnia {value}")


def _new_figure(size: tuple[float, float] = (7, 4.5)) -> tuple[Figure, Axes]:
    fig = Figure(figsize=size, dpi=100)
    return fig, fig.add_subplot()


def _finish(fig: Figure, ax: Axes, title: str, xlabel: str | None = None,
            ylabel: str | None = None, rotate_x: bool = False) -> Figure:
    ax.set_title(title)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if rotate_x:
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig
