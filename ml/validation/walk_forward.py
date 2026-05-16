"""
Walk-forward splitter with purging and embargo.

Purge: removes training samples whose forward-label window overlaps the test set.
Embargo: adds a gap between train end and test start to prevent leakage from
         auto-correlation at the boundary.

All sizes are in bars (5-min bars for this dataset).
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Iterator


@dataclass
class WalkForwardSplitter:
    n_train:   int          # bars in each training window
    n_test:    int          # bars in each test window
    n_embargo: int          # gap bars between train end and test start
    max_label_bars: int     # forward bars used by label (for purging)
    step: int | None = None # advance per fold; defaults to n_test (non-overlapping)
    expanding: bool = False # if True, train window grows (expanding rather than rolling)

    def split(self, n_total: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        step = self.step or self.n_test

        # First test window starts after n_train + n_embargo
        test_start = self.n_train + self.n_embargo

        while test_start + self.n_test <= n_total:
            test_end   = test_start + self.n_test
            train_end  = test_start - self.n_embargo

            if self.expanding:
                train_start = 0
            else:
                train_start = max(0, train_end - self.n_train)

            # Purge: exclude training bars whose label window reaches into test set
            purge_end = train_end - self.max_label_bars
            if purge_end <= train_start:
                test_start += step
                continue

            train_idx = np.arange(train_start, purge_end)
            test_idx  = np.arange(test_start,  min(test_end, n_total))

            yield train_idx, test_idx
            test_start += step

    def n_splits(self, n_total: int) -> int:
        return sum(1 for _ in self.split(n_total))


# Sensible defaults for 5-minute Forex data
def default_splitter(max_label_bars: int = 500) -> WalkForwardSplitter:
    bars_per_year = 252 * 288  # ~72,576
    return WalkForwardSplitter(
        n_train        = bars_per_year * 2,     # 2 years training
        n_test         = bars_per_year // 4,    # ~3 months test
        n_embargo      = 288 * 5,               # 5 trading days
        max_label_bars = max_label_bars,
        expanding      = False,
    )
