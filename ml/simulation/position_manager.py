"""
Realistic sequential position manager.

Rules:
  - One open position at a time.
  - Enter at the OPEN of the bar immediately after the signal fires (no same-bar fill).
  - SL and TP are set from entry price using the ATR-based sl_size at signal time.
  - SL/TP are checked on each subsequent bar using mid High/Low.
  - If both SL and TP are hit in the same bar, SL wins (conservative).
  - Spread is deducted as one full round-trip spread per trade (in R units).
  - Session budget: configurable max trades per session (Asia/London/NY).
    Default: 2 London, 2 NY, 1 Asia = 5/day.
  - Incomplete trades at fold end are discarded (not counted).
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Session classification
# ---------------------------------------------------------------------------

SESSION_BUDGETS_DEFAULT = {
    "asia":   1,   # 22:00–07:00 UTC
    "london": 2,   # 07:00–16:00 UTC
    "ny":     2,   # 13:00–22:00 UTC
}


def _session(hour: int) -> str:
    if 7 <= hour < 13:
        return "london"
    if 13 <= hour < 16:
        return "overlap"   # counts against both london and ny budget
    if 16 <= hour < 22:
        return "ny"
    return "asia"          # 22–24 and 0–7


def _session_key(ts: pd.Timestamp) -> tuple:
    """Returns (date, session_name) used as the budget counter key."""
    h = ts.hour
    d = ts.date()
    if 7 <= h < 16:
        return (d, "london")
    if 13 <= h < 22:
        return (d, "ny")
    # Asia spans midnight: normalise to the session start date
    if h >= 22:
        return (d, "asia")
    return (d, "asia")      # 00:00–07:00 belongs to the same asia block


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def run(
    df: pd.DataFrame,
    proba: np.ndarray,
    direction: str = "long",
    rr: float = 2.0,
    threshold: float = 0.70,
    session_budgets: dict | None = None,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    df : DataFrame
        One test fold.  Must contain: open, high, low, close, spread, sl_size, Time.
    proba : array
        Model probability for each row of df (aligned).
    direction : "long" or "short"
    rr : risk-to-reward ratio
    threshold : minimum probability to consider a signal
    session_budgets : dict with keys "asia", "london", "ny" and integer values.
        Defaults to {"asia": 1, "london": 2, "ny": 2}.

    Returns
    -------
    DataFrame of completed trades with columns:
        entry_time, exit_time, direction, entry_price, exit_price,
        sl, tp, sl_size, outcome, pnl_r, pnl_r_gross, spread_cost_r,
        signal_proba, bars_held
    """
    assert direction in ("long", "short")
    use_budget = session_budgets is not None
    budgets    = session_budgets or {}

    n       = len(df)
    high    = df["high"].values
    low     = df["low"].values
    open_   = df["open"].values
    spread  = df["spread"].values
    sl_arr  = df["sl_size"].values
    times   = pd.to_datetime(df["Time"].values)

    session_counts: dict = {}   # (date, session) -> int  [only used when use_budget=True]
    trades: list         = []

    # Active position state (None when flat)
    pos: dict | None = None

    for i in range(n):
        ts = times[i]

        # --- 1. Manage open position ---
        if pos is not None and i > pos["entry_bar"]:
            h, l = high[i], low[i]

            tp_hit = (h >= pos["tp"]) if direction == "long" else (l <= pos["tp"])
            sl_hit = (l <= pos["sl"]) if direction == "long" else (h >= pos["sl"])

            if tp_hit or sl_hit:
                if tp_hit and sl_hit:
                    outcome     = 0           # conservative: SL wins
                    exit_price  = pos["sl"]
                elif tp_hit:
                    outcome     = 1
                    exit_price  = pos["tp"]
                else:
                    outcome     = 0
                    exit_price  = pos["sl"]

                if direction == "long":
                    gross_r = (exit_price - pos["entry_price"]) / pos["sl_size"]
                else:
                    gross_r = (pos["entry_price"] - exit_price) / pos["sl_size"]

                spread_r = spread[pos["entry_bar"]] / pos["sl_size"]
                pnl_r    = gross_r - spread_r

                trades.append(dict(
                    entry_time    = pos["entry_time"],
                    exit_time     = ts,
                    direction     = direction,
                    entry_price   = pos["entry_price"],
                    exit_price    = exit_price,
                    sl            = pos["sl"],
                    tp            = pos["tp"],
                    sl_size       = pos["sl_size"],
                    outcome       = outcome,
                    pnl_r         = pnl_r,
                    pnl_r_gross   = gross_r,
                    spread_cost_r = spread_r,
                    signal_proba  = pos["proba"],
                    bars_held     = i - pos["entry_bar"],
                ))
                pos = None

        # --- 2. Look for new entry (must be flat, must have next bar) ---
        if pos is None and i < n - 1 and proba[i] >= threshold:
            sl_size = sl_arr[i]
            if np.isnan(sl_size) or sl_size <= 0:
                continue

            # Session budget gate — skipped entirely when use_budget=False
            if use_budget:
                key    = _session_key(ts)
                budget = budgets.get(key[1], 0)
                if session_counts.get(key, 0) >= budget:
                    continue
                session_counts[key] = session_counts.get(key, 0) + 1

            entry_price = open_[i + 1]
            entry_time  = times[i + 1]

            if direction == "long":
                sl = entry_price - sl_size
                tp = entry_price + sl_size * rr
            else:
                sl = entry_price + sl_size
                tp = entry_price - sl_size * rr

            pos = dict(
                entry_bar   = i + 1,
                entry_time  = entry_time,
                entry_price = entry_price,
                sl          = sl,
                tp          = tp,
                sl_size     = sl_size,
                proba       = proba[i],
            )

    # Discard any position still open at fold end
    cols = ["entry_time", "exit_time", "direction", "entry_price", "exit_price",
            "sl", "tp", "sl_size", "outcome", "pnl_r", "pnl_r_gross",
            "spread_cost_r", "signal_proba", "bars_held"]
    return pd.DataFrame(trades, columns=cols) if trades else pd.DataFrame(columns=cols)
