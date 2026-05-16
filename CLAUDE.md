# MLTradingStrategy2

## Project purpose
Test whether ICT/SMC trading concepts (supply & demand zones, session liquidity levels, order flow) have a machine-learnable edge in forex. Uses Saxo Bank 5-minute bid/ask OHLC data.

## Data
`saxo/` — 10 pairs as parquet files: EURUSD, GBPUSD, AUDUSD, USDJPY, USDCAD, NZDUSD, EURGBP, USDCHF, EURJPY, GBPJPY.
Schema: CloseAsk, CloseBid, HighAsk, HighBid, LowAsk, LowBid, OpenAsk, OpenBid, Time (UTC string).
EURUSD: 1,214,274 bars (2010-06-17 to 2026-05-14).

## Codebase
```
ml/
  data/loader.py                Load parquet -> mid OHLC + spread
  features/compute.py           60 features, all strictly causal (no lookahead)
  labels/generator.py           R:R labels via Numba JIT forward scan
  validation/walk_forward.py    Purge + embargo walk-forward splitter
  models/lgbm_model.py          LightGBM binary classifier
  evaluation/metrics.py         AUC, Sharpe, win rate per fold
  simulation/position_manager.py  Realistic backtest: 1 position, session budget, spread cost
  run_experiment.py             Walk-forward CV, ablation, SHAP
  run_backtest.py               Realistic equity-curve backtest
```

## How to run
```bash
# Threshold scan with ablation + SHAP (fast overview, ~10min for EURUSD)
python -m ml.run_experiment --pair EURUSD --direction both --no_fvg --thresholds 0.60 0.65 0.70 --shap

# Realistic backtest with equity curve (session budget: 1 Asia + 2 London + 2 NY = max 5/day)
python -m ml.run_backtest --pair EURUSD --direction both --threshold 0.70 --budgets 1 2 2

# Other pairs
python -m ml.run_backtest --pair GBPUSD --direction both --threshold 0.70 --budgets 1 2 2
```

## Model
**Target:** For each bar `t`, simulate a long AND short trade with `sl_size = ATR(14) × 1.5` and `RR = 2.0`. Scan forward ≤500 bars. Label = 1 if TP hit first, 0 if SL hit first, NaN (dropped) if neither. Base rate ~33% at 2R.

**Model:** LightGBM binary classifier. Input = single bar feature vector. Trained on 2-year rolling windows with temporal validation split (last 10%) for early stopping. Class imbalance handled via `scale_pos_weight`.

**Walk-forward:** 58 folds. Train=2yr, Test=3mo, Embargo=5 trading days, Purge=500 bars.

## Features (60 total — FVG disabled, adds no signal)

### Vol / Spread (2)
- `feat_vol_regime` — ATR(14) / ATR(50): short vs long-run volatility ratio
- `feat_spread_norm` — bid-ask spread / ATR(14)

### Price Levels — Supply/Demand Zone Proxies (15)
Distance to rolling high/low and position within range. All ATR-normalised.
- `feat_dist_to_h_{1h,4h,8h,1d,1w}` — (rolling_high - close) / ATR
- `feat_dist_to_l_{1h,4h,8h,1d,1w}` — (close - rolling_low) / ATR
- `feat_pct_of_range_{1h,4h,8h,1d,1w}` — where price sits within the range [0=low, 1=high]

### Liquidity — Swing Highs/Lows (12)
Detected with scipy argrelmax/argrelmin, shifted to be causal. Three scales: s=5-bar (25min), m=20-bar (100min), l=60-bar (5h).
- `feat_dist_to_sh_{s,m,l}` — (nearest swing high - close) / ATR  [positive = resistance above]
- `feat_dist_to_sl_{s,m,l}` — (close - nearest swing low) / ATR   [positive = support below]
- `feat_eq_high_{s,m,l}` — 1 if two recent swing highs are within 0.1 ATR (equal highs = liquidity cluster)
- `feat_eq_low_{s,m,l}` — same for lows

### Liquidity — Session Levels (6)  ← DOMINANT FEATURES (top SHAP)
Distance to the current day's session high/low. Updated in real time within the session.
- `feat_dist_to_asia_h` / `feat_dist_to_asia_l`   (22:00–07:00 UTC)
- `feat_dist_to_lon_h`  / `feat_dist_to_lon_l`    (07:00–16:00 UTC)
- `feat_dist_to_ny_h`   / `feat_dist_to_ny_l`     (13:00–22:00 UTC)

### Market Structure (14)
- `feat_close_vs_ema{20,50,200}` — (close - EMA) / ATR
- `feat_ema20_slope` — (EMA20[t] - EMA20[t-12]) / ATR
- `feat_ema50_slope` — (EMA50[t] - EMA50[t-48]) / ATR
- `feat_ret_{5m,15m,1h,4h,1d}` — percentage returns over 1/3/12/48/288 bars
- `feat_rsi_{14,50}`
- `feat_body_ratio` — candle body / total range
- `feat_upper_wick`, `feat_lower_wick`
- `feat_candle_dir` — sign of (close - open)

### Context — Time of Day / Session (9)  ← SECOND MOST IMPORTANT
- `feat_hour_sin`, `feat_hour_cos` — cyclical hour encoding
- `feat_dow_sin`, `feat_dow_cos` — cyclical day-of-week encoding
- `feat_is_asia`, `feat_is_london`, `feat_is_ny`, `feat_is_overlap`
- `feat_mins_from_midnight`

### FVG (disabled — zero ablation contribution)
3-candle bullish/bearish fair value gap counts and sizes. Confirmed by permutation ablation to add no signal (AUC drop < 0.002). Pass `--no_fvg` (default) to exclude, or omit for inclusion.

## Simulation design
**Position manager** (`ml/simulation/position_manager.py`):
- One trade open at a time
- Entry at OPEN of next bar after signal fires (not same-bar fill)
- SL and TP set from entry price using ATR-based sl_size at signal time
- SL/TP checked each bar using mid High/Low; SL wins if both hit same bar
- Spread cost deducted: 1 full round-trip spread per trade (in R units)
- Session budget: configurable max trades per session. Default: Asia=1, London=2, NY=2

**Why session budget, not just threshold:** At threshold=0.70 there are still ~74 qualifying signals/day. The session budget (max 5/day total) is the binding constraint, delivering 3.3 trades/day on average. Both apply simultaneously: signal must score ≥ threshold AND a session slot must be free.

## Results — EURUSD realistic backtest (threshold=0.70, budget=1/2/2)
16 years, 58 out-of-sample folds, ~3.3 trades/day.

| Direction | Trades | Win Rate | Expectancy (net) | Ann. Sharpe | Max DD | Profitable months |
|---|---|---|---|---|---|---|
| Long  | 12,428 | 74.3% | +0.834R | 15.03 | −27.5R | 100% |
| Short | 12,079 | 75.0% | +0.858R | 15.40 | −18.2R | 100% |

Output files in project root: `equity_EURUSD_*.png`, `trades_EURUSD_*.csv`

## Critical caveats
1. **Sharpe of 15 is unrealistically high** — even exceptional strategies run at 2–3. Likely causes: (a) session-level features are a very stable structural phenomenon in FX; (b) labels and simulation both use mid prices — internally consistent but needs live confirmation; (c) no slippage modelled. Do not risk capital until forward-tested on paper.
2. **100% profitable months is a red flag** — warrants a deliberate lookahead-injection test to confirm there is no pipeline leakage.
3. **Labels cover every bar** — the model says "given these conditions, a mechanical 2R trade wins." It does not define a specific entry trigger or chart pattern. A real strategy needs explicit entry rules layered on top.
4. **Only tested on EURUSD** — must validate on all 10 pairs before drawing conclusions.
5. **FVGs as implemented (static 3-candle) add zero signal.** A stateful zone-tracker carrying forward unfilled gaps may behave differently.

## Next steps (priority order)
1. Run realistic backtest on all 9 remaining pairs to test generalisation
2. Deliberate leakage test: inject 1-bar lookahead and confirm results get better (they should if no existing leakage)
3. Reserve 2024-2026 as a never-touched hold-out and run final evaluation
4. Improve FVG features: stateful unfilled-zone tracker instead of 3-candle pattern
5. Add explicit entry conditions: require price within X ATR of session level + model confidence >= threshold
6. Convert R-units to % returns using 1% risk/trade to get dollar Sharpe
7. Forward-test on Saxo paper account before live
