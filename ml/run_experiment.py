"""
Main experiment runner.

Usage:
    python ml/run_experiment.py --pair EURUSD --direction long --rr 2.0
    python ml/run_experiment.py --pair EURUSD --direction both --ablate

Steps:
  1. Load Saxo data for the chosen pair
  2. Compute all features
  3. Generate R:R labels
  4. Walk-forward validation (train → evaluate on held-out test folds)
  5. Print metrics per fold + aggregate Sharpe
  6. (Optional) Ablation study: measure each feature group's contribution
  7. (Optional) SHAP feature importance on last fold
"""

import argparse
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

from ml.data.loader       import load_pair
from ml.features.compute  import compute_all_features, feature_columns
from ml.labels.generator  import generate_labels
from ml.validation.walk_forward import default_splitter
from ml.models.lgbm_model import train, predict_proba
from ml.evaluation.metrics import simulate_trades, fold_metrics, print_summary


# ---------------------------------------------------------------------------
# Feature group definitions for ablation
# ---------------------------------------------------------------------------

FEATURE_GROUPS = {
    "vol":      ["feat_vol_regime", "feat_spread_norm"],
    "zones":    [c for c in [] if "dist_to_h" in c or "dist_to_l" in c or "pct_of_range" in c],
    "fvg":      ["fvg"],
    "liquidity":["dist_to_sh", "dist_to_sl", "eq_high", "eq_low",
                 "dist_to_asia", "dist_to_lon", "dist_to_ny"],
    "structure":["close_vs_ema", "ema_slope", "ret_", "rsi_", "body_ratio",
                 "upper_wick", "lower_wick", "candle_dir"],
    "context":  ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                 "is_asia", "is_london", "is_ny", "is_overlap",
                 "mins_from_midnight"],
}


def cols_for_group(all_feat_cols: list[str], group_key: str) -> list[str]:
    patterns = FEATURE_GROUPS[group_key]
    return [c for c in all_feat_cols if any(p in c for p in patterns)]


# ---------------------------------------------------------------------------
# Core experiment
# ---------------------------------------------------------------------------

def run(
    pair: str,
    direction: str,
    rr: float,
    sl_mult: float,
    thresholds: list[float],
    ablate: bool,
    shap_plot: bool,
    include_fvg: bool = False,
):
    print(f"\n{'='*60}")
    print(f"  Pair: {pair}  | Direction: {direction}  | RR: {rr}")
    print(f"  Thresholds: {thresholds}  | FVG: {include_fvg}")
    print(f"{'='*60}")

    # 1. Load
    t0 = time.time()
    print("\n[1] Loading data ...")
    df = load_pair(pair)
    print(f"    {len(df):,} bars  ({df['Time'].min().date()} to {df['Time'].max().date()})")

    # 2. Features
    print(f"\n[2] Computing features (FVG={'on' if include_fvg else 'off'}) ...")
    df = compute_all_features(df, include_fvg=include_fvg)
    feat_cols = feature_columns(df)
    print(f"    {len(feat_cols)} features computed in {time.time()-t0:.1f}s")

    # 3. Labels
    print("\n[3] Generating labels ...")
    df = generate_labels(df, rr=rr, sl_atr_mult=sl_mult, max_bars=500)

    # 4. Build dataset(s)
    directions = ["long", "short"] if direction == "both" else [direction]

    for d in directions:
        print(f"\n{'-'*50}")
        print(f"  Direction: {d.upper()}")
        print(f"{'-'*50}")

        label_col = f"{d}_label"
        valid     = df[feat_cols + [label_col, "sl_size", "Time",
                                    "CloseAsk", "CloseBid"]].dropna(subset=feat_cols + [label_col])
        valid     = valid[valid[label_col].isin([0, 1])].reset_index(drop=True)

        X = valid[feat_cols].values.astype(np.float32)
        y = valid[label_col].values.astype(np.int32)
        print(f"  Dataset: {len(valid):,} labeled bars  ({y.mean()*100:.1f}% base rate TP at {rr}R)")

        # 5. Walk-forward — train once per fold, evaluate at all thresholds
        splitter   = default_splitter(max_label_bars=500)
        n_folds    = splitter.n_splits(len(valid))
        print(f"\n[4] Walk-forward: {n_folds} folds ...")

        # results[threshold] = list of fold dicts
        results_by_thresh = {t: [] for t in thresholds}
        last_model = None

        for fold, (train_idx, test_idx) in enumerate(splitter.split(len(valid))):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_te, y_te = X[test_idx],  y[test_idx]

            model = train(X_tr, y_tr, feature_names=feat_cols)
            proba = predict_proba(model, X_te)

            # Evaluate at every threshold using the same model / probabilities
            from sklearn.metrics import roc_auc_score as _auc
            auc_val = _auc(y_te, proba) if len(np.unique(y_te)) > 1 else float("nan")
            parts = [f"  Fold {fold+1:2d} | AUC={auc_val:.3f}"]
            for thr in thresholds:
                trades  = simulate_trades(valid.iloc[test_idx], proba,
                                          direction=d, threshold=thr, rr=rr)
                metrics = fold_metrics(y_te, proba, trades, fold=fold)
                results_by_thresh[thr].append(metrics)
                wr  = metrics.get("win_rate", float("nan"))
                shr = metrics.get("sharpe",   float("nan"))
                n   = metrics["n_trades"]
                parts.append(f"thr={thr:.2f}: n={n:5d} WR={wr*100:.1f}% Sh={shr:.2f}")

            print(" | ".join(parts))
            last_model = model

        # Summary table per threshold
        print(f"\n{'='*60}")
        print(f"  SUMMARY — {d.upper()} — {pair}")
        print(f"{'='*60}")
        header = f"  {'Threshold':>10} | {'Mean AUC':>8} | {'Mean WR':>8} | {'Mean Sharpe':>11} | {'Mean Expect':>11} | {'Total Trades':>12}"
        print(header)
        print(f"  {'-'*len(header.rstrip())}")
        for thr in thresholds:
            res = pd.DataFrame(results_by_thresh[thr])
            print(f"  {thr:>10.2f} | {res['auc'].mean():>8.3f} | "
                  f"{res['win_rate'].mean()*100:>7.1f}% | "
                  f"{res['sharpe'].mean():>11.3f} | "
                  f"{res['expectancy'].mean():>11.3f} | "
                  f"{res['n_trades'].sum():>12,}")

        # Ablation on last fold (at first threshold)
        if ablate and last_model is not None:
            print(f"\n[5] Ablation study on last fold ...")
            _ablation(model=last_model, X_te=X_te, y_te=y_te, feat_cols=feat_cols)

        # SHAP on last fold
        if shap_plot and last_model is not None:
            print(f"\n[6] SHAP feature importance (last fold) ...")
            _shap_plot(last_model, X_te, feat_cols, tag=f"{pair}_{d}")


def _ablation(model, X_te, y_te, feat_cols):
    from sklearn.metrics import roc_auc_score

    baseline_proba = predict_proba(model, X_te)
    baseline_auc   = roc_auc_score(y_te, baseline_proba)
    print(f"  Baseline AUC: {baseline_auc:.4f}")

    for group_name in FEATURE_GROUPS:
        group_cols = [c for c in feat_cols if any(p in c for p in FEATURE_GROUPS[group_name])]
        group_idx  = [feat_cols.index(c) for c in group_cols if c in feat_cols]
        if not group_idx:
            continue

        X_shuffled = X_te.copy()
        rng = np.random.default_rng(42)
        for idx in group_idx:
            X_shuffled[:, idx] = rng.permutation(X_shuffled[:, idx])

        proba_s = predict_proba(model, X_shuffled)
        auc_s   = roc_auc_score(y_te, proba_s)
        drop    = baseline_auc - auc_s
        print(f"  Group '{group_name:12s}': AUC={auc_s:.4f}  drop={drop:+.4f}  ({len(group_idx)} features)")


def _shap_plot(model, X_te, feat_cols, tag="model"):
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        # Use a subsample for speed
        sample = X_te[:min(2000, len(X_te))]
        shap_values = explainer.shap_values(sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        top_idx  = np.argsort(mean_abs)[::-1][:20]
        print("\n  Top 20 features by mean |SHAP|:")
        for rank, i in enumerate(top_idx):
            print(f"    {rank+1:2d}. {feat_cols[i]:40s}  {mean_abs[i]:.5f}")

        plt.figure(figsize=(8, 6))
        shap.summary_plot(shap_values, sample,
                          feature_names=feat_cols, show=False, max_display=20)
        plt.tight_layout()
        fname = f"shap_{tag}.png"
        plt.savefig(fname, dpi=120)
        print(f"  Saved {fname}")
        plt.close()
    except Exception as e:
        print(f"  SHAP failed: {e}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ML Forex Edge Experiment")
    parser.add_argument("--pair",       default="EURUSD")
    parser.add_argument("--direction",  default="both", choices=["long", "short", "both"])
    parser.add_argument("--rr",         type=float, default=2.0)
    parser.add_argument("--sl_mult",    type=float, default=1.5)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.60, 0.65, 0.70],
                        help="One or more confidence thresholds to evaluate (e.g. 0.60 0.65 0.70)")
    parser.add_argument("--no_fvg",     action="store_true",
                        help="Exclude FVG features (ablation confirmed they add no signal)")
    parser.add_argument("--ablate",     action="store_true")
    parser.add_argument("--shap",       action="store_true")
    args = parser.parse_args()

    run(
        pair        = args.pair,
        direction   = args.direction,
        rr          = args.rr,
        sl_mult     = args.sl_mult,
        thresholds  = args.thresholds,
        ablate      = args.ablate,
        shap_plot   = args.shap,
        include_fvg = not args.no_fvg,
    )
