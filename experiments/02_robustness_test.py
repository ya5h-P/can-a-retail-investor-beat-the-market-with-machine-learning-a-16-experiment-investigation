"""
Robustness test — run the same strategy many times with different random seeds.
This shows you the TRUE distribution of outcomes, not a single lucky/unlucky run.

The lesson: if your edge is smaller than this distribution's spread, you don't have an edge.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

# ----- CONFIG -----
TICKER = "TCS.NS"
START = "2015-01-01"
END   = "2025-01-01"
COST_PER_TRADE = 0.0010
TRAIN_YEARS = 4
N_SEEDS = 30   # how many times to run

# ----- 1. DOWNLOAD + FEATURES (same as before) -----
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
    return out

df = add_features(df)
df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)
df = df.dropna()
df["year"] = df.index.year

FEATURES = ["ret_1", "ret_5", "ret_20", "rsi_14", "bb_pos", "vol_z", "vol_20"]

# ----- 2. RUN THE BACKTEST N TIMES WITH DIFFERENT SEEDS -----
def run_backtest(seed):
    years = sorted(df["year"].unique())
    test_years = years[TRAIN_YEARS:]
    predictions = []
    for test_yr in test_years:
        train = df[(df["year"] >= test_yr - TRAIN_YEARS) & (df["year"] < test_yr)]
        test  = df[df["year"] == test_yr]
        if len(test) == 0: continue
        model = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", verbosity=0,
            random_state=seed,    # <-- the only thing changing
        )
        model.fit(train[FEATURES], train["target"])
        proba = model.predict_proba(test[FEATURES])[:, 1]
        pred  = (proba > 0.55).astype(int)
        chunk = test[["close"]].copy()
        chunk["pred"] = pred
        predictions.append(chunk)
    results = pd.concat(predictions)
    results["next_ret"] = results["close"].pct_change().shift(-1)
    results["position"] = results["pred"]
    results["trade"]    = results["position"].diff().abs().fillna(0)
    results["strat_ret"] = results["position"] * results["next_ret"] - results["trade"] * COST_PER_TRADE
    results = results.dropna()
    r = results["strat_ret"]
    ann_ret = (1 + r.mean()) ** 252 - 1
    ann_vol = r.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    return ann_ret, sharpe, (1 + r).cumprod()

print(f"\nRunning {N_SEEDS} backtests with different random seeds...\n")
returns, sharpes, curves = [], [], []
for seed in range(N_SEEDS):
    ar, sh, curve = run_backtest(seed)
    returns.append(ar); sharpes.append(sh); curves.append(curve)
    print(f"  Seed {seed:2d}: ann_ret={ar:6.2%}  Sharpe={sh:5.2f}")

returns = np.array(returns)
sharpes = np.array(sharpes)

# Buy & hold for comparison
bh = df["close"].pct_change().dropna()
bh_ret = (1 + bh.mean()) ** 252 - 1
bh_sharpe = bh_ret / (bh.std() * np.sqrt(252))

print(f"\n--- Distribution over {N_SEEDS} seeds ---")
print(f"Annual return:  mean={returns.mean():6.2%}  std={returns.std():6.2%}  min={returns.min():6.2%}  max={returns.max():6.2%}")
print(f"Sharpe ratio:   mean={sharpes.mean():5.2f}   std={sharpes.std():5.2f}   min={sharpes.min():5.2f}   max={sharpes.max():5.2f}")
print(f"\nBuy & Hold:     ann_ret={bh_ret:6.2%}  Sharpe={bh_sharpe:5.2f}")
print(f"\n% of runs beating buy & hold: {(returns > bh_ret).mean():.0%}")
print(f"% of runs with positive Sharpe: {(sharpes > 0).mean():.0%}")

# ----- 3. PLOT -----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# All equity curves overlaid
for c in curves:
    ax1.plot(c, alpha=0.25, color="steelblue")
ax1.set_title(f"All {N_SEEDS} strategy runs ({TICKER})")
ax1.set_ylabel("Equity (start = 1.0)")
ax1.grid(alpha=0.3)

# Distribution histogram
ax2.hist(returns * 100, bins=15, color="steelblue", edgecolor="black")
ax2.axvline(bh_ret * 100, color="orange", linewidth=2, label=f"Buy & Hold ({bh_ret:.1%})")
ax2.axvline(0, color="red", linestyle="--", alpha=0.5, label="Zero")
ax2.set_xlabel("Annual return (%)")
ax2.set_ylabel("Number of runs")
ax2.set_title("Distribution of strategy outcomes")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("robustness.png", dpi=110)
print("\nSaved plot to robustness.png")
