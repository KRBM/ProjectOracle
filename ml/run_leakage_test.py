"""
Leakage diagnostic for the ML trading pipeline.

Runs 3 simulation modes on each walk-forward fold and compares aggregate results:

  baseline : proba[i] >= threshold -> enter at open[i+1]        (production)
  oracle   : y_te[i] == 1 -> enter at open[i+1]                 (knows outcome in advance)
  random   : shuffle(proba) >= threshold -> enter at open[i+1]  (control)

Interpretation
--------------
If NO leakage exists:
  oracle >> baseline >> random
  random WR ~= base rate (~33%), expectancy ~ -0.4R (spread drag)
  baseline clearly better than random

Leakage warning signs:
  baseline ~= oracle  (model is already using future information)
  random expectancy > 0  (simulation produces positive EV regardless of signal)

The oracle uses the actual ground-truth label as its signal.  Because labels are
computed from close[t] but the simulation enters at open[t+1], the oracle WR in
the simulation will not be exactly 100% -- close-to-open gaps can flip the outcome.
For EURUSD 5-min the gaps are tiny vs. sl_size=1.5 ATR, so oracle WR should be
very high (90-98%).  If the model's WR approaches oracle WR, that is a red flag.
"""

from __future__ import annotations
import argparse
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from ml.data.loader              import load_pair
from ml.features.compute         import compute_all_features, feature_columns
from ml.labels.generator         import generate_labels
from ml.validation.walk_forward  import default_splitter
from ml.models.lgbm_model        import train, predict_proba as model_proba
from ml.simulation.position_manager import run


def _metrics(trades: pd.DataFrame) -> dict:
    if len(trades) == 0:
        return dict(n=0, wr=float("nan"), exp=float("nan"), total_r=0.0)
    pnl = trades["pnl_r"].values
    return dict(n=len(trades), wr=(pnl > 0).mean(), exp=pnl.mean(), total_r=pnl.sum())


def run_leakage_test(
    pair: str, direction: str, threshold: float, rr: float = 2.0, sl_mult: float = 1.5
) -> None:
    print(f"\n{'='*70}")
    print(f"  LEAKAGE DIAGNOSTIC  {pair} | {direction.upper()} | threshold={threshold}")
    print(f"  baseline vs oracle (y=1->enter) vs random (shuffled proba)")
    print(f"{'='*70}")

    df = load_pair(pair)
    df = compute_all_features(df, include_fvg=False)
    feat_cols = feature_columns(df)
    df = generate_labels(df, rr=rr, sl_atr_mult=sl_mult, max_bars=500)

    label_col = f"{direction}_label"
    needed = feat_cols + [label_col, "sl_size", "Time",
                          "open", "high", "low", "close", "spread"]
    valid = (df[needed]
             .dropna(subset=feat_cols + [label_col])
             .pipe(lambda d: d[d[label_col].isin([0, 1])])
             .reset_index(drop=True))

    X = valid[feat_cols].values.astype(np.float32)
    y = valid[label_col].values.astype(np.int32)
    base_rate = y.mean()
    print(f"  {len(valid):,} labeled bars | base rate {base_rate*100:.1f}% TP at {rr}R")

    splitter = default_splitter(max_label_bars=500)
    rng = np.random.default_rng(42)

    fold_results = {"baseline": [], "oracle": [], "random": []}

    hdr = f"  {'Fold':>4}  {'--- Baseline ---':>26}  {'--- Oracle ---':>26}  {'--- Random ---':>26}"
    print(f"\n{hdr}")
    print(f"  {'-'*90}")

    for fold, (train_idx, test_idx) in enumerate(splitter.split(len(valid))):
        model   = train(X[train_idx], y[train_idx], feature_names=feat_cols)
        proba   = model_proba(model, X[test_idx])
        fold_df = valid.iloc[test_idx].reset_index(drop=True)
        y_te    = y[test_idx]

        # baseline
        t_base = run(fold_df, proba,
                     direction=direction, rr=rr, threshold=threshold, session_budgets=None)

        # oracle: pass actual outcome as probability, threshold=0.5 -> enters only when y=1
        t_orac = run(fold_df, y_te.astype(float),
                     direction=direction, rr=rr, threshold=0.5, session_budgets=None)

        # random: permute the probability array
        proba_rand = rng.permutation(proba)
        t_rand = run(fold_df, proba_rand,
                     direction=direction, rr=rr, threshold=threshold, session_budgets=None)

        for key, tdf in [("baseline", t_base), ("oracle", t_orac), ("random", t_rand)]:
            fold_results[key].append(tdf)

        def fmt(m: dict) -> str:
            if m["n"] == 0:
                return f"{'no trades':>26}"
            return f"n={m['n']:4d} WR={m['wr']*100:5.1f}% E={m['exp']:+6.3f}R"

        mb = _metrics(t_base)
        mo = _metrics(t_orac)
        mr = _metrics(t_rand)
        print(f"  {fold+1:>4}  {fmt(mb)}  {fmt(mo)}  {fmt(mr)}")

    # -----------------------------------------------------------------------
    # Aggregate
    # -----------------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"  AGGREGATE  {pair} {direction.upper()}  (all {splitter.n_splits(len(valid))} folds)")
    print(f"  {'Mode':>10}  {'Trades':>8}  {'WR':>7}  {'Expectancy':>11}  {'Total R':>10}")
    print(f"  {'-'*55}")

    summary = {}
    for mode in ("baseline", "oracle", "random"):
        dfs = [d for d in fold_results[mode] if len(d) > 0]
        if not dfs:
            print(f"  {mode:>10}  no trades")
            summary[mode] = None
            continue
        all_t = pd.concat(dfs, ignore_index=True)
        m = _metrics(all_t)
        summary[mode] = m
        print(f"  {mode:>10}  {m['n']:>8,}  {m['wr']*100:>6.1f}%  {m['exp']:>+11.3f}R  {m['total_r']:>+10.1f}R")

    # -----------------------------------------------------------------------
    # Interpretation
    # -----------------------------------------------------------------------
    print(f"\n  INTERPRETATION:")

    sb = summary.get("baseline")
    so = summary.get("oracle")
    sr = summary.get("random")

    if sr:
        wr_rand = sr["wr"]
        exp_rand = sr["exp"]
        wr_diff = abs(wr_rand - base_rate)
        print(f"  [1] Random WR={wr_rand*100:.1f}%  (base rate={base_rate*100:.1f}%,  diff={wr_diff*100:.1f}pp)")
        if wr_diff < 0.04 and exp_rand < 0:
            print(f"      OK -- random ~= base rate, simulation is not trivially biased")
        elif exp_rand > 0:
            print(f"      WARNING -- random expectancy is positive ({exp_rand:+.3f}R)!")
            print(f"      The simulation produces positive EV regardless of the signal.")
            print(f"      This is a strong sign of structural bias or leakage.")
        else:
            print(f"      MILD WARNING -- random WR deviates from base rate by {wr_diff*100:.1f}pp")

    if sb and so:
        gap = so["exp"] - sb["exp"]
        oracle_wr = so["wr"]
        model_wr  = sb["wr"]
        print(f"  [2] Oracle WR={oracle_wr*100:.1f}%  Model WR={model_wr*100:.1f}%  gap={gap:+.3f}R/trade")
        wr_gap = oracle_wr - model_wr
        if wr_gap < 0.05:
            print(f"      WARNING -- model WR is within {wr_gap*100:.1f}pp of oracle.")
            print(f"      Model is performing near the theoretical ceiling -- suggests lookahead leakage.")
        elif wr_gap > 0.15:
            print(f"      OK -- oracle is {wr_gap*100:.1f}pp better than model.")
            print(f"      Substantial gap exists; model is not exploiting future information.")
        else:
            print(f"      BORDERLINE -- oracle is {wr_gap*100:.1f}pp better than model. Warrants closer inspection.")

        print(f"  [3] Expectancy gap (oracle - model): {gap:+.3f}R/trade")
        gap_pct = gap / max(abs(so["exp"]), 1e-9) * 100
        if gap_pct > 25:
            print(f"      OK -- oracle is {gap_pct:.0f}% better per trade; model clearly is not omniscient.")
        else:
            print(f"      WARNING -- model achieves {100-gap_pct:.0f}% of oracle expectancy -- possible leakage.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leakage diagnostic")
    parser.add_argument("--pair",      default="EURUSD")
    parser.add_argument("--direction", default="both", choices=["long", "short", "both"])
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--rr",        type=float, default=2.0)
    parser.add_argument("--sl_mult",   type=float, default=1.5)
    args = parser.parse_args()

    dirs = ["long", "short"] if args.direction == "both" else [args.direction]
    for d in dirs:
        run_leakage_test(args.pair, d, args.threshold, args.rr, args.sl_mult)
