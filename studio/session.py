from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from studio import cleaning
from studio.io import load_csv


@dataclass(frozen=True)
class LogEntry:
    operation: str
    params: str
    rows_before: int
    rows_after: int
    affected: int
    time: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))


@dataclass
class DataSession:
    raw: pd.DataFrame
    current: pd.DataFrame = field(init=False)
    log: list[LogEntry] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.current = self.raw.copy()

    @classmethod
    def from_csv(cls, path: str | Path, sep: str | None = None) -> "DataSession":
        return cls(load_csv(path, sep))

    # ---- operacje zmieniające dane
    def drop_duplicates(self, subset: list[str] | None = None) -> int:
        result = cleaning.drop_duplicates(self.current, subset)
        removed = len(self.current) - len(result)
        return self._commit("drop_duplicates", f"klucz={subset or 'pełny wiersz'}",
                            result, removed)

    def fill_missing(self, column: str, strategy: str, value: object = None) -> int:
        result = cleaning.fill_missing(self.current, column, strategy, value)
        missing = int(self.current[column].isna().sum())
        return self._commit("fill_missing", f"{column}: {strategy}", result, missing)

    def apply_range(self, column: str, bounds: cleaning.Bounds, action: str) -> int:
        mask = cleaning.range_mask(self.current, column, bounds)
        result = cleaning.apply_action(self.current, column, mask, action, bounds,
                                       flag_column=f"{column}_out_of_range")
        return self._commit("range_rule", f"{column} ∈ {list(bounds)} → {action}",
                            result, int(mask.sum()))

    def handle_outliers(self, column: str, action: str, k: float = 1.5) -> int:
        bounds = cleaning.iqr_bounds(self.current, column, k)
        mask = cleaning.range_mask(self.current, column, bounds)
        result = cleaning.apply_action(self.current, column, mask, action, bounds,
                                       flag_column=f"{column}_outlier")
        params = f"{column}: IQR k={k}, granice=[{bounds[0]:.2f}, {bounds[1]:.2f}] → {action}"
        return self._commit("outliers", params, result, int(mask.sum()))

    def reset(self) -> None:
        self._commit("reset", "przywrócono dane surowe", self.raw.copy(), 0)

    # ---- odczyt
    def report(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(entry) for entry in self.log])

    # ---- wspólny krok każdej operacji
    def _commit(self, operation: str, params: str, result: pd.DataFrame,
                affected: int) -> int:
        self.log.append(LogEntry(operation, params, len(self.current), len(result), affected))
        self.current = result
        return affected