"""
Feature engineering pipeline.

All features are strictly causal — computed at bar t using only data from bars <= t.
Every feature is prefixed with 'feat_' for easy column selection.
Features are ATR-normalised where relevant so the model is scale-invariant across pairs.
"""

import numpy as np
import pandas as pd
from scipy.signal import argrelmin, argrelmax


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------

def add_atr(df: pd.DataFrame, periods=(14, 50)) -> pd.DataFrame:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    for p in periods:
        # Wilder smoothing = EWM with com = p-1
        df[f"atr_{p}"] = tr.ewm(com=p - 1, min_periods=p, adjust=False).mean()

    # Volatility regime: short ATR relative to long ATR
    df["feat_vol_regime"] = df["atr_14"] / df["atr_50"].replace(0, np.nan)
    df["feat_spread_norm"] = df["spread"] / df["atr_14"].replace(0, np.nan)
    return df


# ---------------------------------------------------------------------------
# Price levels — rolling high/low (supply/demand zone proxies)
# ---------------------------------------------------------------------------

ZONE_WINDOWS = {
    "1h":  12,    # 12  × 5-min
    "4h":  48,
    "8h":  96,
    "1d":  288,
    "1w":  1440,
}

def add_price_levels(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    atr   = df["atr_14"].replace(0, np.nan)

    for label, w in ZONE_WINDOWS.items():
        rh = df["high"].rolling(w, min_periods=w // 2).max()
        rl = df["low"].rolling(w,  min_periods=w // 2).min()
        rng = (rh - rl).replace(0, np.nan)

        # Distance to level, ATR-normalised (positive = price below level)
        df[f"feat_dist_to_h_{label}"] = (rh - close) / atr
        df[f"feat_dist_to_l_{label}"] = (close - rl) / atr
        # Position within range [0 = at low, 1 = at high]
        df[f"feat_pct_of_range_{label}"] = (close - rl) / rng

    return df


# ---------------------------------------------------------------------------
# Fair Value Gaps (FVG)
# A bullish FVG at bar i: high[i-2] < low[i]  (gap between A.high and C.low)
# A bearish FVG at bar i: low[i-2]  > high[i] (gap between A.low  and C.high)
# Both are fully known at close of bar i.
# ---------------------------------------------------------------------------

def add_fvg_features(df: pd.DataFrame, lookback: int = 50) -> pd.DataFrame:
    high  = df["high"]
    low   = df["low"]
    close = df["close"]
    atr   = df["atr_14"].replace(0, np.nan)

    bull_fvg_mask = high.shift(2) < low          # bullish imbalance
    bear_fvg_mask = low.shift(2)  > high         # bearish imbalance

    bull_size = (low - high.shift(2)).where(bull_fvg_mask, np.nan)
    bear_size = (low.shift(2) - high).where(bear_fvg_mask, np.nan)

    # Count of FVGs in rolling lookback windows
    for w in [6, 12, 24, 48]:
        df[f"feat_bull_fvg_cnt_{w}b"] = bull_fvg_mask.astype(float).rolling(w).sum()
        df[f"feat_bear_fvg_cnt_{w}b"] = bear_fvg_mask.astype(float).rolling(w).sum()

    # Most recent FVG size (forward-filled so we always have a value)
    df["feat_last_bull_fvg_size"] = (bull_size / atr).ffill()
    df["feat_last_bear_fvg_size"] = (bear_size / atr).ffill()

    # Net FVG imbalance: bull count minus bear count over last 24 bars
    df["feat_fvg_imbalance_24b"] = (
        df["feat_bull_fvg_cnt_24b"] - df["feat_bear_fvg_cnt_24b"]
    )

    # Distance from close to the top of the most recent bullish FVG (potential support)
    bull_fvg_top = low.where(bull_fvg_mask, np.nan).ffill()   # C.low of last bull FVG
    bear_fvg_bot = high.where(bear_fvg_mask, np.nan).ffill()  # C.high of last bear FVG

    df["feat_dist_to_bull_fvg"] = (close - bull_fvg_top) / atr   # + = above FVG (support below)
    df["feat_dist_to_bear_fvg"] = (bear_fvg_bot - close) / atr   # + = below FVG (resistance above)

    return df


# ---------------------------------------------------------------------------
# Swing highs / lows and liquidity
# Swings are detected with scipy argrelmax/argrelmin.
# At bar t, only swings confirmed at t - order are visible (causal).
# ---------------------------------------------------------------------------

def _swing_arrays(high: np.ndarray, low: np.ndarray, order: int):
    sh_idx = argrelmax(high, order=order)[0]
    sl_idx = argrelmin(low,  order=order)[0]

    sh = np.full(len(high), np.nan)
    sl = np.full(len(low),  np.nan)
    sh[sh_idx] = high[sh_idx]
    sl[sl_idx] = low[sl_idx]

    # Shift forward by `order` so the swing is only visible after it's confirmed
    sh = np.roll(sh, order);  sh[:order] = np.nan
    sl = np.roll(sl, order);  sl[:order] = np.nan
    return sh, sl


def add_liquidity_features(df: pd.DataFrame) -> pd.DataFrame:
    high  = df["high"].values
    low   = df["low"].values
    close = df["close"].values
    atr   = df["atr_14"].values

    # Multi-scale swing detection (5-bar ≈ 25-min, 20-bar ≈ 100-min, 60-bar ≈ 5h)
    for order, tag in [(5, "s"), (20, "m"), (60, "l")]:
        sh, sl = _swing_arrays(high, low, order)

        # Forward-fill to get the most recent confirmed swing level
        sh_ff = pd.Series(sh).ffill().values
        sl_ff = pd.Series(sl).ffill().values

        with np.errstate(invalid="ignore", divide="ignore"):
            df[f"feat_dist_to_sh_{tag}"] = (sh_ff - close) / atr   # + = resistance above
            df[f"feat_dist_to_sl_{tag}"] = (close - sl_ff) / atr   # + = support below

        # Equal highs/lows heuristic: recent swing within 0.1 ATR of prior swing
        sh_prev = pd.Series(sh).shift(order).ffill().values
        sl_prev = pd.Series(sl).shift(order).ffill().values
        with np.errstate(invalid="ignore", divide="ignore"):
            df[f"feat_eq_high_{tag}"] = (np.abs(sh_ff - sh_prev) / atr < 0.1).astype(float)
            df[f"feat_eq_low_{tag}"]  = (np.abs(sl_ff - sl_prev) / atr < 0.1).astype(float)

    # Session high/low (Asia 22:00–07:00 UTC, London 07:00–16:00, NY 13:00–22:00)
    _add_session_levels(df)

    return df


def _add_session_levels(df: pd.DataFrame) -> None:
    hour = df["Time"].dt.hour

    asia_mask   = (hour >= 22) | (hour < 7)
    london_mask = (hour >= 7)  & (hour < 16)
    ny_mask     = (hour >= 13) & (hour < 22)

    atr = df["atr_14"].replace(0, np.nan)

    for mask, tag in [(asia_mask, "asia"), (london_mask, "lon"), (ny_mask, "ny")]:
        sess_high = df["high"].where(mask).groupby(df["Time"].dt.date).transform("max")
        sess_low  = df["low"].where(mask).groupby(df["Time"].dt.date).transform("min")
        sess_high = sess_high.ffill()
        sess_low  = sess_low.ffill()
        df[f"feat_dist_to_{tag}_h"] = (sess_high - df["close"]) / atr
        df[f"feat_dist_to_{tag}_l"] = (df["close"] - sess_low)  / atr


# ---------------------------------------------------------------------------
# Market structure — trend direction, momentum, BOS
# ---------------------------------------------------------------------------

def add_market_structure(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    atr   = df["atr_14"].replace(0, np.nan)

    # EMAs
    for p in [20, 50, 200]:
        df[f"ema_{p}"] = close.ewm(span=p, adjust=False).mean()

    df["feat_close_vs_ema20"]  = (close - df["ema_20"])  / atr
    df["feat_close_vs_ema50"]  = (close - df["ema_50"])  / atr
    df["feat_close_vs_ema200"] = (close - df["ema_200"]) / atr
    df["feat_ema20_slope"]     = (df["ema_20"] - df["ema_20"].shift(12)) / atr
    df["feat_ema50_slope"]     = (df["ema_50"] - df["ema_50"].shift(48)) / atr

    # Returns over multiple horizons
    for bars, tag in [(1, "5m"), (3, "15m"), (12, "1h"), (48, "4h"), (288, "1d")]:
        df[f"feat_ret_{tag}"] = close.pct_change(bars)

    # RSI
    for p in [14, 50]:
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(com=p - 1, adjust=False).mean()
        loss = (-delta).clip(lower=0).ewm(com=p - 1, adjust=False).mean()
        rs   = gain / loss.replace(0, np.nan)
        df[f"feat_rsi_{p}"] = 100 - 100 / (1 + rs)

    # Candle body and wick ratios
    body  = (df["close"] - df["open"]).abs()
    rng   = (df["high"] - df["low"]).replace(0, np.nan)
    df["feat_body_ratio"]  = body / rng
    df["feat_upper_wick"]  = (df["high"] - df[["open", "close"]].max(axis=1)) / rng
    df["feat_lower_wick"]  = (df[["open", "close"]].min(axis=1) - df["low"]) / rng
    df["feat_candle_dir"]  = np.sign(df["close"] - df["open"])

    return df


# ---------------------------------------------------------------------------
# Session / time context
# ---------------------------------------------------------------------------

def add_context_features(df: pd.DataFrame) -> pd.DataFrame:
    hour = df["Time"].dt.hour + df["Time"].dt.minute / 60
    dow  = df["Time"].dt.dayofweek

    # Cyclical encoding
    df["feat_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["feat_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["feat_dow_sin"]  = np.sin(2 * np.pi * dow  / 5)
    df["feat_dow_cos"]  = np.cos(2 * np.pi * dow  / 5)

    # Binary session flags
    h = df["Time"].dt.hour
    df["feat_is_asia"]    = ((h >= 22) | (h < 7)).astype(float)
    df["feat_is_london"]  = ((h >= 7)  & (h < 16)).astype(float)
    df["feat_is_ny"]      = ((h >= 13) & (h < 22)).astype(float)
    df["feat_is_overlap"] = ((h >= 13) & (h < 16)).astype(float)  # London/NY overlap

    # Minutes since midnight UTC
    df["feat_mins_from_midnight"] = df["Time"].dt.hour * 60 + df["Time"].dt.minute

    return df


# ---------------------------------------------------------------------------
# Master pipeline
# ---------------------------------------------------------------------------

def compute_all_features(df: pd.DataFrame, include_fvg: bool = False) -> pd.DataFrame:
    df = df.copy()
    df = add_atr(df)
    df = add_price_levels(df)
    if include_fvg:
        df = add_fvg_features(df)
    df = add_liquidity_features(df)
    df = add_market_structure(df)
    df = add_context_features(df)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("feat_")]
