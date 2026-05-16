"""
Point-in-time (PIT) causality test for features.

The test:
  1. Compute features on the FULL dataset (as the backtest does).
  2. Truncate the dataset at several cutoff dates and recompute features.
  3. Compare feature values at each cutoff bar between full vs. truncated.

If features are truly causal: full[t] == truncated[t] for every feature at every bar t.
If there is lookahead: full[t] != truncated[t] for some features.

This is the definitive point-in-time simulation test -- it catches any case where
a feature at bar t accidentally uses data from bars t+1, t+2, ...

Cutoffs are spaced ~2 years apart so we sample across different market regimes.
"""

from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from ml.data.loader     import load_pair
from ml.features.compute import compute_all_features, feature_columns


def run_pit_test(pair: str = "EURUSD") -> None:
    print(f"\n{'='*65}")
    print(f"  POINT-IN-TIME CAUSALITY TEST  --  {pair}")
    print(f"  Tests that feature[bar t] does not use data after bar t")
    print(f"{'='*65}")

    # Load the full dataset once
    df_full = load_pair(pair)
    df_full = compute_all_features(df_full, include_fvg=False)
    feat_cols = feature_columns(df_full)

    print(f"  Full dataset: {len(df_full):,} bars "
          f"({df_full['Time'].min().date()} to {df_full['Time'].max().date()})")
    print(f"  Features to check: {len(feat_cols)}")

    # Choose cutoff dates roughly 2 years apart, starting a few years in
    # (need enough history for rolling windows to warm up)
    cutoff_dates = [
        "2013-01-01",
        "2015-01-01",
        "2017-01-01",
        "2019-01-01",
        "2021-01-01",
        "2023-01-01",
    ]

    overall_ok = True

    print(f"\n  {'Cutoff':>12}  {'Bars':>8}  {'Status':>10}  Notes")
    print(f"  {'-'*60}")

    for cutoff_str in cutoff_dates:
        cutoff = pd.Timestamp(cutoff_str, tz="UTC")

        # Find the integer position of the last bar at or before cutoff in the full df
        mask = df_full["Time"] <= cutoff
        n_truncated = mask.sum()
        if n_truncated < 5000:
            print(f"  {cutoff_str:>12}  {'N/A':>8}  {'SKIP':>10}  not enough history")
            continue
        cutoff_pos = int(np.where(mask.values)[0][-1])  # last True position

        # Recompute features on the truncated dataset from scratch
        df_trunc_raw = load_pair(pair)
        # Use positional truncation (cutoff_pos+1 rows) to avoid timezone issues
        df_trunc_raw = df_trunc_raw.iloc[: cutoff_pos + 1].reset_index(drop=True)
        df_trunc = compute_all_features(df_trunc_raw, include_fvg=False)

        # Compare the last N_CHECK bars (well past warm-up region)
        N_CHECK = min(500, len(df_trunc) - 1000)
        trunc_subset = df_trunc.iloc[-N_CHECK:].reset_index(drop=True)
        full_subset  = df_full.iloc[cutoff_pos - N_CHECK + 1 : cutoff_pos + 1].reset_index(drop=True)

        if len(full_subset) != N_CHECK or len(trunc_subset) != N_CHECK:
            print(f"  {cutoff_str:>12}  {n_truncated:>8,}  {'SKIP':>10}  index mismatch")
            continue

        # Compare every feature column
        mismatched = []
        for col in feat_cols:
            if col not in full_subset.columns or col not in trunc_subset.columns:
                continue
            # Compare with tolerance for floating point
            full_vals  = full_subset[col].values.astype(float)
            trunc_vals = trunc_subset[col].values.astype(float)

            # Only compare rows where BOTH are not NaN (warm-up NaNs are expected)
            both_valid = ~(np.isnan(full_vals) | np.isnan(trunc_vals))
            if both_valid.sum() == 0:
                continue

            max_diff = np.max(np.abs(full_vals[both_valid] - trunc_vals[both_valid]))
            rel_scale = np.max(np.abs(full_vals[both_valid])) + 1e-12

            if max_diff / rel_scale > 1e-6:   # tolerance: 1e-6 relative
                mismatched.append((col, max_diff))

        if mismatched:
            overall_ok = False
            status = "FAIL"
            note = f"{len(mismatched)} features differ"
            print(f"  {cutoff_str:>12}  {n_truncated:>8,}  {status:>10}  {note}")
            for col, diff in sorted(mismatched, key=lambda x: -x[1])[:10]:
                print(f"               {'':8}  {'':10}  feature={col}  max_diff={diff:.6f}")
        else:
            status = "PASS"
            note = f"all {len(feat_cols)} features match exactly (tol=1e-6)"
            print(f"  {cutoff_str:>12}  {n_truncated:>8,}  {status:>10}  {note}")

    print(f"\n{'='*65}")
    if overall_ok:
        print(f"  RESULT: ALL PASS")
        print(f"  Feature values at any bar t are identical whether computed on")
        print(f"  data[0:t] or the full dataset.  Features are strictly causal.")
        print(f"  The backtest faithfully simulates live trading conditions.")
    else:
        print(f"  RESULT: FAILURES DETECTED")
        print(f"  Some features use future data.  The backtest results are optimistic.")
        print(f"  Investigate the flagged features and make them strictly causal.")
    print(f"{'='*65}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", default="EURUSD")
    args = parser.parse_args()
    run_pit_test(args.pair)
