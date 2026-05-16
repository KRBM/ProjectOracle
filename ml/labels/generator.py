"""
R:R label generation.

For each bar t we simulate two trades:
  Long:  entry = close[t],  SL = close[t] - sl_size,  TP = close[t] + sl_size * rr
  Short: entry = close[t],  SL = close[t] + sl_size,  TP = close[t] - sl_size * rr

where sl_size = atr[t] * sl_atr_mult.

We then scan forward up to `max_bars` bars to find which is hit first.
Labels: 1 = TP hit first, 0 = SL hit first, -1 = neither hit (timeout).

The scan uses Numba for performance on 1.2M+ rows.
"""

import numpy as np
import pandas as pd

try:
    import numba as nb
    _NUMBA = True
except ImportError:
    _NUMBA = False


# ---------------------------------------------------------------------------
# Numba-accelerated inner loop
# ---------------------------------------------------------------------------

if _NUMBA:
    import numba as nb

    @nb.njit(cache=True)
    def _scan_labels(high, low, close, sl_size, rr, max_bars):
        n = len(close)
        long_out  = np.full(n, -1, dtype=nb.int8)
        short_out = np.full(n, -1, dtype=nb.int8)

        for t in range(n - 1):
            sl = sl_size[t]
            if np.isnan(sl) or sl <= 0.0:
                continue

            long_tp  = close[t] + sl * rr
            long_sl  = close[t] - sl
            short_tp = close[t] - sl * rr
            short_sl = close[t] + sl

            long_done  = False
            short_done = False

            for s in range(t + 1, min(t + max_bars + 1, n)):
                h = high[s]
                l = low[s]

                if not long_done:
                    tp_hit = h >= long_tp
                    sl_hit = l <= long_sl
                    if tp_hit and sl_hit:
                        long_out[t] = 0  # conservative: SL wins on same bar
                    elif tp_hit:
                        long_out[t] = 1
                    elif sl_hit:
                        long_out[t] = 0
                    long_done = tp_hit or sl_hit

                if not short_done:
                    tp_hit = l <= short_tp
                    sl_hit = h >= short_sl
                    if tp_hit and sl_hit:
                        short_out[t] = 0
                    elif tp_hit:
                        short_out[t] = 1
                    elif sl_hit:
                        short_out[t] = 0
                    short_done = tp_hit or sl_hit

                if long_done and short_done:
                    break

        return long_out, short_out

else:
    # Pure-numpy fallback (slower, ~10x)
    def _scan_labels(high, low, close, sl_size, rr, max_bars):
        n = len(close)
        long_out  = np.full(n, -1, dtype=np.int8)
        short_out = np.full(n, -1, dtype=np.int8)

        for t in range(n - 1):
            sl = sl_size[t]
            if np.isnan(sl) or sl <= 0.0:
                continue
            end = min(t + max_bars + 1, n)
            h = high[t + 1 : end]
            l = low[t + 1 : end]

            long_tp  = close[t] + sl * rr
            long_sl  = close[t] - sl
            tp_idx = np.argmax(h >= long_tp);  tp_hit = h[tp_idx] >= long_tp  if len(h) else False
            sl_idx = np.argmax(l <= long_sl);  sl_hit = l[sl_idx] <= long_sl  if len(l) else False
            if   tp_hit and not sl_hit:                   long_out[t] = 1
            elif sl_hit and not tp_hit:                   long_out[t] = 0
            elif tp_hit and sl_hit:
                long_out[t] = 1 if tp_idx < sl_idx else 0

            short_tp = close[t] - sl * rr
            short_sl = close[t] + sl
            tp_idx = np.argmax(l <= short_tp); tp_hit = l[tp_idx] <= short_tp if len(l) else False
            sl_idx = np.argmax(h >= short_sl); sl_hit = h[sl_idx] >= short_sl if len(h) else False
            if   tp_hit and not sl_hit:                   short_out[t] = 1
            elif sl_hit and not tp_hit:                   short_out[t] = 0
            elif tp_hit and sl_hit:
                short_out[t] = 1 if tp_idx < sl_idx else 0

        return long_out, short_out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_labels(
    df: pd.DataFrame,
    rr: float = 2.0,
    sl_atr_mult: float = 1.5,
    max_bars: int = 500,
    atr_col: str = "atr_14",
) -> pd.DataFrame:
    """
    Adds 'long_label' and 'short_label' columns to df.

    Values: 1 = TP hit, 0 = SL hit, -1 = timeout (excluded from training).

    Also adds 'long_sl_size' and 'long_tp_price' for reference in simulation.
    """
    sl_size = (df[atr_col] * sl_atr_mult).values

    print(f"  Computing labels (Numba={'yes' if _NUMBA else 'no'}, "
          f"rr={rr}, sl_mult={sl_atr_mult}, max_bars={max_bars}) ...")

    long_out, short_out = _scan_labels(
        df["high"].values,
        df["low"].values,
        df["close"].values,
        sl_size,
        rr,
        max_bars,
    )

    df = df.copy()
    df["long_label"]  = long_out.astype(np.float32)
    df["short_label"] = short_out.astype(np.float32)

    # Replace timeout sentinel with NaN so they're easy to filter
    df.loc[df["long_label"]  == -1, "long_label"]  = np.nan
    df.loc[df["short_label"] == -1, "short_label"] = np.nan

    df["sl_size"] = sl_size

    n = len(df)
    for col, tag in [("long_label", "Long"), ("short_label", "Short")]:
        valid = df[col].notna()
        wins  = (df[col] == 1).sum()
        total = valid.sum()
        print(f"  {tag}: {total:,} labeled ({wins/total*100:.1f}% TP) "
              f"| {(n-total)/n*100:.1f}% timeout")

    return df
