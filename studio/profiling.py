from __future__ import annotations

import numpy as np
import pandas as pd


def summary(df: pd.DataFrame) -> dict[str, int]:
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "duplicates": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
    }


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_pct": df.isna().mean().mul(100).round(2),
        "unique": df.nunique(dropna=True),
    })


def describe(df: pd.DataFrame) -> pd.DataFrame:
    return df.describe(include="all").T


def numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Kolumny liczbowe, które nie są stałe (tylko one mają sens w korelacji)."""
    numeric = df.select_dtypes("number")
    return numeric.loc[:, numeric.nunique() > 1]


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    numeric = numeric_columns(df)
    if numeric.shape[1] < 2:
        raise ValueError("Do analizy korelacji potrzebne są co najmniej 2 kolumny liczbowe.")
    return numeric.corr()


def strongest_correlations(df: pd.DataFrame, top: int = 5) -> pd.Series:
    """Najsilniejsze pary (bez przekątnej i powtórzeń), posortowane wg |r|."""
    corr = correlation_matrix(df)
    upper_triangle = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(upper_triangle).stack().dropna()
    return pairs.reindex(pairs.abs().sort_values(ascending=False).index).head(top)