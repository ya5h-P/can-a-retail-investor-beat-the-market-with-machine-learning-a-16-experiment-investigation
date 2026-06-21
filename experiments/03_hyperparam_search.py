"""
Proper hyperparameter search — the RIGHT way to "evolve" a strategy.

Key principles:
1. Three-way split: train / validation / test
2. Optimize hyperparameters on VALIDATION (never on test)
3. Each config evaluated with multiple seeds to remove noise
4. Final winner evaluated ONCE on test data we never touched

If validation Sharpe ≈ test Sharpe → real edge
If validation Sharpe ≫ test Sharpe → overfitting (usual outcome)
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
from itertools import product

# ----- CONFIG -----
TICKER = "TCS.NS"
START = "2013-01-01"   # need more data for 3-way split
END   = "2025-01-01"
COST_PER_TRADE = 0.0010
N_SEEDS = 5            # seeds per config to average out noise

# Time splits — chosen ONCE, never adjusted based on results
TRAIN_END = "2019-12-31"
VAL_END   = "2022-12-31"
# TEST is everything after VAL_END

# ----- DATA + FEATURES -----
print(f"Downloading {TICKER}...")
df = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
df = df[["open", "high", "low", "close", "volume"]].dropna()

def add_features(df):
    out = df.copy()
    out["ret_1"]  = out["close"].pct_change(1)
    out["ret_5"]  = out["close"].pct_change(5)
    out["ret_20"] = out["close"].pct_change(20)
    delta = out["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    out["rsi_14"] = 100 - 100 / (1 + rs)
    ma20 = out["close"].rolling(20).mean()
    sd20 = out["close"].rolling(20).std()
    out["bb_pos"] = (out["close"] - (ma20 - 2*sd20)) / (4*sd20 + 1e-9)
    vmean = out["volume"].rolling(20).mean()
    vstd  = out["volume"].rolling(20).std()
    out["vol_z"] = (out["volume"] - vmean) / (vstd + 1e-9)
    out["vol_20"] = out["ret_1"].rolling(20).std()
    # Regime feature
    out["sma_200"] = out["close"].rolling(200).mean()
    out["above_200"] = (out["close"] > out["sma_200"]).astype(int)
    return out

df = add_features(df)
df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)
df = df.dropna()

ALL_FEATURES = ["ret_1", "ret_5", "ret_20", "rsi_14", "bb_pos", "vol_z", "vol_20", "above_200"]

train_df = df[df.index <= TRAIN_END]
val_df   = df[(df.index > TRAIN_END) & (df.index <= VAL_END)]
test_df  = df[df.index > VAL_END]

print(f"Train: {len(train_df)} days  ({train_df.index.min().date()} -> {train_df.index.max().date()})")
print(f"Val:   {len(val_df)} days  ({val_df.index.min().date()} -> {val_df.index.max().date()})")
print(f"Test:  {len(test_df)} days  ({test_df.index.min().date()} -> {test_df.index.max().date()})")

# ----- BACKTEST FUNCTION -----
def backtest(train, eval_df, features, max_depth, threshold, seed, regime_filter=False):
    model = XGBClassifier(
        n_estimators=200, max_depth=max_depth, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", verbosity=0, random_state=seed,
    )
    model.fit(train[features], train["target"])
    proba = model.predict_proba(eval_df[features])[:, 1]
    pred = (proba > threshold).astype(int)

    out = eval_df[["close"]].copy()
    out["pred"] = pred
    if regime_filter:
        # only act on long signals when below 200-day MA (mean-reversion regime)
        out["regime"] = (eval_df["close"] < eval_df["sma_200"]).astype(int)
        out["position"] = out["pred"] * out["regime"]
    else:
        out["position"] = out["pred"]

    out["next_ret"] = out["close"].pct_change().shift(-1)
    out["trade"] = out["position"].diff().abs().fillna(0)
    out["strat_ret"] = out["position"] * out["next_ret"] - out["trade"] * COST_PER_TRADE
    out = out.dropna()

    r = out["strat_ret"]
    ann_ret = (1 + r.mean()) ** 252 - 1
    ann_vol = r.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    return ann_ret, sharpe, (1 + r).cumprod()

# ----- HYPERPARAMETER GRID -----
# Real choices, not random seeds
configs = []
for threshold in [0.52, 0.55, 0.58, 0.60]:
    for max_depth in [3, 4, 6]:
        for regime_filter in [False, True]:
            configs.append({
                "threshold": threshold,
                "max_depth": max_depth,
                "regime_filter": regime_filter,
            })

# Combine train+val_df for retraining... no wait — keep train fixed, evaluate on val
print(f"\nTesting {len(configs)} configs x {N_SEEDS} seeds = {len(configs)*N_SEEDS} backtests on VALIDATION...\n")

val_results = []
for cfg in configs:
    sharpes = []
    for seed in range(N_SEEDS):
        _, sh, _ = backtest(
            train_df, val_df, ALL_FEATURES,
            max_depth=cfg["max_depth"], threshold=cfg["threshold"],
            seed=seed, regime_filter=cfg["regime_filter"],
        )
        sharpes.append(sh)
    mean_sh = np.mean(sharpes)
    std_sh  = np.std(sharpes)
    val_results.append({**cfg, "mean_sharpe": mean_sh, "std_sharpe": std_sh})
    print(f"  thr={cfg['threshold']}  depth={cfg['max_depth']}  regime={cfg['regime_filter']}  "
          f"=>  val Sharpe = {mean_sh:5.2f} +/- {std_sh:4.2f}")

val_results = pd.DataFrame(val_results).sort_values("mean_sharpe", ascending=False)
print("\n--- Top 5 configs on VALIDATION ---")
print(val_results.head().to_string(index=False))

# ----- FINAL TEST: pick best config, evaluate ONCE on test -----
best = val_results.iloc[0].to_dict()
print(f"\n--- Picked best config: thr={best['threshold']} depth={int(best['max_depth'])} regime={best['regime_filter']} ---")
print(f"Validation Sharpe: {best['mean_sharpe']:.2f}")

# Retrain on train+val combined, evaluate on test
combined = pd.concat([train_df, val_df])
test_sharpes, test_returns, test_curves = [], [], []
for seed in range(N_SEEDS):
    ar, sh, curve = backtest(
        combined, test_df, ALL_FEATURES,
        max_depth=int(best["max_depth"]), threshold=best["threshold"],
        seed=seed, regime_filter=bool(best["regime_filter"]),
    )
    test_sharpes.append(sh); test_returns.append(ar); test_curves.append(curve)

print(f"\nTest Sharpe (mean of {N_SEEDS} seeds): {np.mean(test_sharpes):.2f} +/- {np.std(test_sharpes):.2f}")
print(f"Test ann return: {np.mean(test_returns):.2%}")

# Buy & hold on test
bh = test_df["close"].pct_change().dropna()
bh_ret = (1 + bh.mean()) ** 252 - 1
bh_sharpe = bh_ret / (bh.std() * np.sqrt(252))
print(f"\nBuy & Hold on test:  ann_ret={bh_ret:.2%}  Sharpe={bh_sharpe:.2f}")

# ----- THE HONEST VERDICT -----
print("\n" + "="*60)
print("HONEST VERDICT")
print("="*60)
val_sh = best["mean_sharpe"]
test_sh = np.mean(test_sharpes)
gap = val_sh - test_sh
print(f"Validation Sharpe: {val_sh:+.2f}")
print(f"Test Sharpe:       {test_sh:+.2f}")
print(f"Gap (overfitting): {gap:+.2f}")
if gap > 0.5:
    print(">>> Overfit. Validation pick didn't generalize.")
elif gap > 0.2:
    print(">>> Mild overfitting. Some signal, lots of noise.")
else:
    print(">>> Strategy generalized. (Rare and impressive.)")

# ----- PLOT -----
plt.figure(figsize=(11, 5))
for c in test_curves:
    plt.plot(c, alpha=0.5, color="steelblue", label="_nolegend_")
plt.plot(test_curves[0].index, (1 + bh).cumprod(), color="orange", linewidth=2, label="Buy & Hold")
plt.title(f"Test period (out-of-sample) — best config from validation — {TICKER}")
plt.ylabel("Equity (start = 1.0)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("hyperparam_search.png", dpi=110)
print("\nSaved plot to hyperparam_search.png")
