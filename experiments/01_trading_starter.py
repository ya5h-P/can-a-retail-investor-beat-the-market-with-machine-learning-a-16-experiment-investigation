"""
ML Trading Starter — Daily direction prediction with XGBoost
Walk-forward validation + realistic backtest

Setup:
    pip install yfinance pandas numpy scikit-learn xgboost matplotlib --break-system-packages

Usage:
    python trading_starter.py
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# ----- CONFIG -----
TICKER = "TCS.NS"          # try AAPL, NVDA, QQQ, etc.
START = "2015-01-01"
END   = "2025-01-01"
COST_PER_TRADE = 0.0010  # 10 bps round-trip cost (realistic for retail)
TRAIN_YEARS = 4          # rolling training window in years

# ----- 1. DOWNLOAD DATA -----
print(f"Downloading {TICKER}...")
df = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
df = df[["open", "high", "low", "close", "volume"]].dropna()

# ----- 2. FEATURE ENGINEERING -----
# These are simple, interpretable features. Real quants use hundreds.
def add_features(df):
    out = df.copy()
    out["ret_1"]  = out["close"].pct_change(1)
    out["ret_5"]  = out["close"].pct_change(5)
    out["ret_20"] = out["close"].pct_change(20)

    # RSI(14)
    delta = out["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    out["rsi_14"] = 100 - 100 / (1 + rs)

    # Bollinger position (where is price within its 20d band, 0-1)
    ma20 = out["close"].rolling(20).mean()
    sd20 = out["close"].rolling(20).std()
    out["bb_pos"] = (out["close"] - (ma20 - 2*sd20)) / (4*sd20 + 1e-9)

    # Volume z-score over 20 days
    vmean = out["volume"].rolling(20).mean()
    vstd  = out["volume"].rolling(20).std()
    out["vol_z"] = (out["volume"] - vmean) / (vstd + 1e-9)

    # Realized volatility
    out["vol_20"] = out["ret_1"].rolling(20).std()

    return out

df = add_features(df)

# Label: did price go UP the next day?
df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)
df = df.dropna()

FEATURES = ["ret_1", "ret_5", "ret_20", "rsi_14", "bb_pos", "vol_z", "vol_20"]

# ----- 3. WALK-FORWARD VALIDATION -----
# Train on rolling 4-year window, predict next year. Repeat.
df["year"] = df.index.year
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
    )
    model.fit(train[FEATURES], train["target"])
    proba = model.predict_proba(test[FEATURES])[:, 1]
    pred  = (proba > 0.61).astype(int)  # only trade with conviction

    chunk = test[["close", "target"]].copy()
    chunk["proba"] = proba
    chunk["pred"]  = pred
    predictions.append(chunk)

    acc = accuracy_score(test["target"], (proba > 0.5).astype(int))
    print(f"Year {test_yr}: accuracy={acc:.3f}, n_trades={pred.sum()}")

results = pd.concat(predictions)

# ----- 4. BACKTEST -----
# Strategy: long 1 day when pred=1, flat otherwise. Apply cost when position changes.
results["next_ret"] = results["close"].pct_change().shift(-1)
results["position"] = results["pred"]
results["trade"]    = results["position"].diff().abs().fillna(0)
results["strat_ret"] = results["position"] * results["next_ret"] - results["trade"] * COST_PER_TRADE
results["bh_ret"]    = results["next_ret"]
results = results.dropna()

strat_curve = (1 + results["strat_ret"]).cumprod()
bh_curve    = (1 + results["bh_ret"]).cumprod()

def stats(r, name):
    ann_ret = (1 + r.mean()) ** 252 - 1
    ann_vol = r.std() * np.sqrt(252)
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0
    dd = (1+r).cumprod() / (1+r).cumprod().cummax() - 1
    print(f"{name:10s} ann_ret={ann_ret:6.2%}  vol={ann_vol:6.2%}  Sharpe={sharpe:5.2f}  maxDD={dd.min():6.2%}")

print("\n--- Out-of-sample results ---")
stats(results["strat_ret"], "Strategy")
stats(results["bh_ret"],    "Buy&Hold")

# ----- 5. PLOT -----
plt.figure(figsize=(10, 5))
plt.plot(strat_curve, label="ML Strategy")
plt.plot(bh_curve,    label=f"Buy & Hold {TICKER}")
plt.title(f"Walk-forward backtest — {TICKER}")
plt.ylabel("Equity (start = 1.0)")
plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("backtest.png", dpi=110)
print("\nSaved equity curve to backtest.png")
