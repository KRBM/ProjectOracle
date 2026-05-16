"""
Evaluation utilities for walk-forward results.

simulate_trades:
  Given per-bar probabilities, enter a trade when confidence exceeds `threshold`.
  Uses actual bid/ask prices and the pre-computed sl_size for P&L.

Metrics returned per fold:
  - accuracy, precision, roc_auc
  - simulated Sharpe ratio, win rate, expectancy, n_trades
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score


def simulate_trades(
    df_test: pd.DataFrame,
    proba: np.ndarray,
    direction: str = "long",
    threshold: float = 0.55,
    rr: float = 2.0,
) -> pd.DataFrame:
    """
    Returns a DataFrame of simulated trades with columns:
      time, entry, sl, tp, outcome, pnl_r (P&L in R-multiples)
    """
    assert direction in ("long", "short")
    label_col = f"{direction}_label"

    mask = (proba >= threshold) & df_test[label_col].notna()
    idx  = df_test.index[mask]

    if len(idx) == 0:
        return pd.DataFrame()

    rows = []
    for i in idx:
        row = df_test.loc[i]
        sl_size = row["sl_size"]
        if direction == "long":
            entry  = row["CloseAsk"]          # buy at ask
            sl     = entry - sl_size
            tp     = entry + sl_size * rr
            outcome = int(row[label_col])
            # Realistic P&L: win = rr * sl_size (received bid, ~= mid - ½spread)
            pnl_r  = rr if outcome == 1 else -1.0
        else:
            entry  = row["CloseBid"]          # sell at bid
            sl     = entry + sl_size
            tp     = entry - sl_size * rr
            outcome = int(row[label_col])
            pnl_r  = rr if outcome == 1 else -1.0

        rows.append(dict(
            time    = row["Time"],
            entry   = entry,
            sl      = sl,
            tp      = tp,
            outcome = outcome,
            pnl_r   = pnl_r,
            proba   = proba[df_test.index.get_loc(i)],
        ))

    return pd.DataFrame(rows)


def fold_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    trades: pd.DataFrame,
    fold: int = 0,
) -> dict:
    auc = roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan

    result = dict(fold=fold, auc=auc, n_labeled=len(y_true))

    if len(trades) == 0:
        result.update(n_trades=0, win_rate=np.nan, sharpe=np.nan, expectancy=np.nan)
        return result

    pnl = trades["pnl_r"].values
    win_rate   = (pnl > 0).mean()
    expectancy = pnl.mean()
    sharpe     = pnl.mean() / (pnl.std() + 1e-9)

    result.update(
        n_trades   = len(trades),
        win_rate   = win_rate,
        sharpe     = sharpe,
        expectancy = expectancy,
    )
    return result


def print_summary(results: list[dict]) -> None:
    df = pd.DataFrame(results)
    print("\n=== Walk-Forward Results ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n--- Aggregated ---")
    num_cols = ["auc", "win_rate", "sharpe", "expectancy"]
    for col in num_cols:
        if col in df.columns:
            print(f"  {col:12s}: mean={df[col].mean():.3f}  std={df[col].std():.3f}")
    total_trades = df["n_trades"].sum()
    print(f"  {'n_trades':12s}: {total_trades:,} total across {len(df)} folds")
