"""
Realistic walk-forward backtest with session-budgeted position manager.

Usage:
    python -m ml.run_backtest --pair EURUSD --direction both
    python -m ml.run_backtest --pair EURUSD --direction long --threshold 0.72 --budgets 1 2 2
    python -m ml.run_backtest --pair GBPUSD --direction both --threshold 0.70
"""

from __future__ import annotations
import argparse
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from ml.data.loader              import load_pair
from ml.features.compute         import compute_all_features, feature_columns
from ml.labels.generator         import generate_labels
from ml.validation.walk_forward  import default_splitter
from ml.models.lgbm_model        import train, predict_proba as model_proba
from ml.simulation.position_manager import run, SESSION_BUDGETS_DEFAULT


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def equity_metrics(trades: pd.DataFrame) -> dict:
    if len(trades) == 0:
        return dict(n_trades=0, win_rate=float("nan"), expectancy=float("nan"),
                    sharpe_ann=float("nan"), max_dd_r=float("nan"),
                    total_r=float("nan"), avg_spread_r=float("nan"),
                    profitable_months=float("nan"))

    pnl = trades["pnl_r"].values

    # Daily Sharpe (annualised)
    trades = trades.copy()
    trades["exit_dt"] = pd.to_datetime(trades["exit_time"])
    daily = trades.groupby(trades["exit_dt"].dt.date)["pnl_r"].sum()
    sharpe = daily.mean() / (daily.std() + 1e-9) * np.sqrt(252)

    # Max drawdown
    cum = np.cumsum(pnl)
    dd  = cum - np.maximum.accumulate(cum)
    max_dd = dd.min()

    # Monthly win rate
    trades["month"] = trades["exit_dt"].dt.to_period("M")
    monthly_r = trades.groupby("month")["pnl_r"].sum()
    profitable_months = (monthly_r > 0).mean()

    return dict(
        n_trades           = len(trades),
        win_rate           = (pnl > 0).mean(),
        expectancy         = pnl.mean(),
        sharpe_ann         = sharpe,
        max_dd_r           = max_dd,
        total_r            = pnl.sum(),
        avg_spread_r       = trades["spread_cost_r"].mean(),
        profitable_months  = profitable_months,
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def save_equity_chart(trades: pd.DataFrame, pair: str, direction: str,
                       threshold: float, budgets: dict, fname: str) -> None:
    t = trades.copy()
    t["exit_dt"] = pd.to_datetime(t["exit_time"])
    t = t.sort_values("exit_dt").reset_index(drop=True)
    t["cum_r"] = t["pnl_r"].cumsum()

    daily = t.groupby(t["exit_dt"].dt.date)["pnl_r"].sum()
    daily.index = pd.to_datetime(daily.index)
    roll_sh = (daily.rolling(30).mean() / (daily.rolling(30).std() + 1e-9) * np.sqrt(252))

    # Drawdown series
    cum_arr = t["cum_r"].values
    dd_arr  = cum_arr - np.maximum.accumulate(cum_arr)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)

    budget_str = f"Asia={budgets['asia']} Lon={budgets['london']} NY={budgets['ny']}"
    axes[0].set_title(f"{pair} {direction.upper()}  |  threshold={threshold}  |  "
                      f"session budget [{budget_str}]  |  "
                      f"{len(t):,} trades  |  "
                      f"Sharpe={equity_metrics(trades)['sharpe_ann']:.2f}",
                      fontsize=10)
    axes[0].plot(t["exit_dt"], t["cum_r"], lw=0.8, color="steelblue")
    axes[0].fill_between(t["exit_dt"], t["cum_r"], 0,
                          where=t["cum_r"] >= 0, alpha=0.25, color="green")
    axes[0].fill_between(t["exit_dt"], t["cum_r"], 0,
                          where=t["cum_r"] < 0, alpha=0.25, color="red")
    axes[0].axhline(0, color="black", lw=0.5, ls="--")
    axes[0].set_ylabel("Cumulative R")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(roll_sh.index, roll_sh.values, lw=0.8, color="orange")
    axes[1].axhline(0, color="black", lw=0.5, ls="--")
    axes[1].axhline(1, color="green", lw=0.5, ls="--", alpha=0.6)
    axes[1].set_ylabel("Rolling 30-day Sharpe")
    axes[1].grid(True, alpha=0.25)

    axes[2].fill_between(range(len(dd_arr)), dd_arr, 0, color="crimson", alpha=0.55)
    axes[2].set_ylabel("Drawdown (R)")
    axes[2].set_xlabel("Trade number")
    axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(fname, dpi=130)
    plt.close()
    print(f"  Chart saved: {fname}")


# ---------------------------------------------------------------------------
# Core backtest runner
# ---------------------------------------------------------------------------

def run_backtest(
    pair: str,
    direction: str,
    rr: float,
    sl_mult: float,
    thresholds: list[float],
    budgets: dict | None,       # None = threshold-only mode (no session cap)
) -> dict[float, pd.DataFrame]:
    """
    Train once per fold, simulate at every threshold.
    Returns {threshold: all_trades_df}.
    """
    mode_str = (f"session budget Asia={budgets['asia']} Lon={budgets['london']} NY={budgets['ny']}"
                if budgets else "threshold-only (one trade at a time, no session cap)")

    print(f"\n{'='*65}")
    print(f"  {pair} | {direction.upper()} | RR={rr}")
    print(f"  Mode: {mode_str}")
    print(f"  Thresholds: {thresholds}")
    print(f"{'='*65}")

    t0 = time.time()
    df = load_pair(pair)
    df = compute_all_features(df, include_fvg=False)
    feat_cols = feature_columns(df)
    df = generate_labels(df, rr=rr, sl_atr_mult=sl_mult, max_bars=500)
    print(f"  Data prepared in {time.time()-t0:.1f}s")

    label_col = f"{direction}_label"
    needed = feat_cols + [label_col, "sl_size", "Time",
                          "open", "high", "low", "close", "spread"]
    valid = (df[needed]
             .dropna(subset=feat_cols + [label_col])
             .pipe(lambda d: d[d[label_col].isin([0, 1])])
             .reset_index(drop=True))

    X = valid[feat_cols].values.astype(np.float32)
    y = valid[label_col].values.astype(np.int32)
    print(f"  {len(valid):,} labeled bars | base rate {y.mean()*100:.1f}% TP at {rr}R")

    splitter = default_splitter(max_label_bars=500)
    n_folds  = splitter.n_splits(len(valid))

    # Accumulate trades per threshold across folds
    fold_trades: dict[float, list] = {t: [] for t in thresholds}

    # Per-fold header
    thr_cols = "  ".join(f"thr={t:.2f}:n=N,WR" for t in thresholds)
    print(f"\n  Walk-forward: {n_folds} folds (model trained once per fold)")
    print(f"  {'Fold':>4}  " + "  ".join(f"thr={t}" for t in thresholds))
    print(f"  {'-'*max(60, 10*len(thresholds))}")

    for fold, (train_idx, test_idx) in enumerate(splitter.split(len(valid))):
        model = train(X[train_idx], y[train_idx], feature_names=feat_cols)
        proba = model_proba(model, X[test_idx])
        fold_df = valid.iloc[test_idx].reset_index(drop=True)

        parts = [f"  {fold+1:>4}"]
        for thr in thresholds:
            trades = run(
                df              = fold_df,
                proba           = proba,
                direction       = direction,
                rr              = rr,
                threshold       = thr,
                session_budgets = budgets,
            )
            n_t = len(trades)
            wr  = trades["outcome"].mean() * 100 if n_t else float("nan")
            parts.append(f"n={n_t:4d} WR={wr:4.1f}%")
            if n_t:
                fold_trades[thr].append(trades)

        print("  ".join(parts))

    # Aggregate and summarise each threshold
    results: dict[float, pd.DataFrame] = {}

    print(f"\n{'='*65}")
    print(f"  SUMMARY — {pair} {direction.upper()}")
    print(f"  {'Thresh':>7} | {'Trades':>7} | {'T/day':>5} | {'WR':>6} | {'Expect':>8} | {'Tot R':>8} | {'Sharpe':>7} | {'MaxDD':>7} | {'Prof%':>6}")
    print(f"  {'-'*80}")

    for thr in thresholds:
        if not fold_trades[thr]:
            print(f"  {thr:>7.3f} | no trades")
            continue

        all_t = (pd.concat(fold_trades[thr], ignore_index=True)
                 .assign(exit_time=lambda d: pd.to_datetime(d["exit_time"]))
                 .sort_values("exit_time")
                 .reset_index(drop=True))

        m = equity_metrics(all_t)
        n_cal = max((all_t["exit_time"].max() - all_t["exit_time"].min()).days, 1)
        tpd = m["n_trades"] / (n_cal * 5 / 7)

        print(f"  {thr:>7.3f} | {m['n_trades']:>7,} | {tpd:>5.1f} | "
              f"{m['win_rate']*100:>5.1f}% | {m['expectancy']:>+8.3f}R | "
              f"{m['total_r']:>+8.1f}R | {m['sharpe_ann']:>7.2f} | "
              f"{m['max_dd_r']:>7.1f}R | {m['profitable_months']*100:>5.0f}%")

        results[thr] = all_t

    # Detailed monthly table + chart for each threshold
    for thr, all_t in results.items():
        m = equity_metrics(all_t)

        print(f"\n  --- Threshold {thr} | Monthly breakdown (last 24 months) ---")
        all_t["month"] = all_t["exit_time"].dt.to_period("M")
        monthly = (all_t.groupby("month")
                   .agg(trades=("pnl_r","count"), total_r=("pnl_r","sum"),
                        win_rate=("outcome","mean"), exp_r=("pnl_r","mean"))
                   .tail(24))
        print(monthly.to_string())

        mode_tag = "budget" if budgets else "free"
        tag = f"{pair}_{direction}_thr{thr}_{mode_tag}"
        csv_path   = f"trades_{tag}.csv"
        chart_path = f"equity_{tag}.png"
        all_t.to_csv(csv_path, index=False)
        save_equity_chart(all_t, pair, direction, thr,
                          budgets or {"asia": 0, "london": 0, "ny": 0}, chart_path)
        print(f"  Saved: {csv_path}  {chart_path}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Realistic forex backtest")
    parser.add_argument("--pair",       default="EURUSD")
    parser.add_argument("--direction",  default="both", choices=["long", "short", "both"])
    parser.add_argument("--rr",         type=float, default=2.0)
    parser.add_argument("--sl_mult",    type=float, default=1.5)
    parser.add_argument("--thresholds", type=float, nargs="+",
                        default=[0.70, 0.75, 0.80, 0.85],
                        help="One or more confidence thresholds (default: 0.70 0.75 0.80 0.85)")

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--budgets", type=int, nargs=3, default=None,
                      metavar=("ASIA", "LONDON", "NY"),
                      help="Session budget mode: max trades per session (e.g. 1 2 2)")
    mode.add_argument("--free",    action="store_true",
                      help="Threshold-only mode: no session cap, one trade at a time (default)")

    args = parser.parse_args()

    # Default to free/threshold-only mode unless --budgets explicitly given
    budgets = ({"asia": args.budgets[0], "london": args.budgets[1], "ny": args.budgets[2]}
               if args.budgets else None)

    directions = ["long", "short"] if args.direction == "both" else [args.direction]
    for d in directions:
        run_backtest(
            pair       = args.pair,
            direction  = d,
            rr         = args.rr,
            sl_mult    = args.sl_mult,
            thresholds = args.thresholds,
            budgets    = budgets,
        )
