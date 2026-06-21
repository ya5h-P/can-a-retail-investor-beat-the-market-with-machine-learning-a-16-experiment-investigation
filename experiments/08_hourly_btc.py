"""
Hourly BTC reality check.

Downloads 60 days of hourly BTC data and tests:
1. Direction prediction (does an ML model do better at hourly than daily?)
2. Volatility prediction (can we predict next-hour volatility magnitude?)
3. Mean reversion (does "buy after big drop in 1 hour" work?)

Also computes the realistic cost burden at hourly frequency vs daily.

This is meant to give you a feel, not a deployable strategy.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import accuracy_score, r2_score
import matplotlib.pyplot as plt

# yfinance limits hourly data to ~730 days max, and minute data to ~7 days
# So we'll use hourly for a 60-day window
print("Downloading hourly BTC data (last 60 days)...")
btc = yf.download("BTC-USD", period="60d", interval="1h", auto_adjust=True, progress=False)
btc.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in btc.columns]
btc = btc[["open","high","low","close","volume"]].dropna()
print(f"Got {len(btc)} hourly bars  ({btc.index.min()} to {btc.index.max()})")

# ----- FEATURES -----
btc["ret_1h"]  = btc["close"].pct_change(1)
btc["ret_3h"]  = btc["close"].pct_change(3)
btc["ret_24h"] = btc["close"].pct_change(24)
btc["ret_72h"] = btc["close"].pct_change(72)

# Hourly volatility (std of 1-hour returns over different windows)
btc["vol_24h"] = btc["ret_1h"].rolling(24).std()
btc["vol_72h"] = btc["ret_1h"].rolling(72).std()

# Volume features
btc["volz"] = (btc["volume"] - btc["volume"].rolling(72).mean()) / btc["volume"].rolling(72).std()

# Hour of day (UTC)
btc["hour"] = btc.index.hour

# RSI on hourly
delta = btc["close"].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
btc["rsi"] = 100 - 100 / (1 + (gain / (loss + 1e-9)))

# Targets
btc["next_ret"] = btc["ret_1h"].shift(-1)
btc["target_dir"] = (btc["next_ret"] > 0).astype(int)
btc["target_vol"] = btc["next_ret"].abs()

btc = btc.dropna()
print(f"After feature engineering: {len(btc)} usable bars")

FEATURES = ["ret_1h","ret_3h","ret_24h","ret_72h","vol_24h","vol_72h","volz","hour","rsi"]
split = int(len(btc) * 0.7)
train, test = btc.iloc[:split], btc.iloc[split:]
print(f"Train: {len(train)} bars  |  Test: {len(test)} bars\n")

# ===== EXPERIMENT 1: DIRECTION PREDICTION =====
print("="*60)
print("EXPERIMENT 1: predict next-hour direction (up vs down)")
print("="*60)
m = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, verbosity=0)
m.fit(train[FEATURES], train["target_dir"])
pred = m.predict(test[FEATURES])
acc = accuracy_score(test["target_dir"], pred)
print(f"Direction accuracy: {acc:.1%}  (50% = random)")

# Baseline of just predicting "up" every time
naive_acc = test["target_dir"].mean()
print(f"Naive 'always up' accuracy: {naive_acc:.1%}")

# Backtest as a strategy: long when predicted up
proba = m.predict_proba(test[FEATURES])[:, 1]
test = test.copy()
test["pred"] = (proba > 0.55).astype(int)

# Cost scenarios
for cost_bps in [0, 1, 5, 10]:
    test["trade"] = test["pred"].diff().abs().fillna(0)
    test["sr"] = test["pred"] * test["next_ret"] - test["trade"] * cost_bps / 10000
    r = test["sr"].dropna()
    n_trades = test["trade"].sum()
    if r.std() > 0:
        ann_ret = (1 + r.mean())**(24*365) - 1
        ann_vol = r.std() * np.sqrt(24*365)
        sharpe = ann_ret / ann_vol
        print(f"  Cost {cost_bps} bps: {n_trades:.0f} trades, ann_ret={ann_ret:+.1%}, Sharpe={sharpe:+.2f}")

# ===== EXPERIMENT 2: VOLATILITY PREDICTION =====
print("\n" + "="*60)
print("EXPERIMENT 2: predict next-hour volatility (magnitude)")
print("="*60)
m2 = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, verbosity=0)
m2.fit(train[FEATURES], train["target_vol"])
vpred = m2.predict(test[FEATURES])
r2 = r2_score(test["target_vol"], vpred)
corr = np.corrcoef(test["target_vol"], vpred)[0,1]
print(f"Volatility prediction R²: {r2:+.3f}")
print(f"Volatility prediction correlation: {corr:+.3f}")
print("(Compare to direction R² which is essentially 0 — vol is way more predictable)")

# ===== EXPERIMENT 3: MEAN REVERSION RULE =====
print("\n" + "="*60)
print("EXPERIMENT 3: simple mean-reversion rule")
print("="*60)
print("Rule: buy after a 1-hour drop > X%, hold 1 hour")
for threshold in [-0.005, -0.01, -0.02, -0.03]:
    sig = (test["ret_1h"] < threshold).astype(int)
    sr = sig * test["next_ret"] - sig.diff().abs().fillna(0) * 0.0010  # 10 bps
    r = sr.dropna()
    n_trades = sig.diff().abs().fillna(0).sum()
    if r.std() > 0 and n_trades > 0:
        ann_ret = (1 + r.mean())**(24*365) - 1
        sharpe = ann_ret / (r.std() * np.sqrt(24*365))
        win_rate = (sig * test["next_ret"] > 0).sum() / max(sig.sum(), 1)
        print(f"  Drop > {threshold*100:.1f}%: {sig.sum():.0f} signals, win rate {win_rate:.1%}, Sharpe {sharpe:+.2f}")

# ===== COST IMPACT VISUALIZATION =====
print("\n" + "="*60)
print("THE COST PROBLEM AT HIGH FREQUENCY")
print("="*60)
print("""
Imagine you trade 50% of bars (pretty active strategy).

 Frequency | Bars/year | Trades/year | At 5 bps cost | At 10 bps cost
-----------+-----------+-------------+---------------+---------------
 Daily     |     365   |       183   |       0.9%    |      1.8%
 4-Hour    |   2,190   |     1,095   |       5.5%    |     11.0%
 Hourly    |   8,760   |     4,380   |      21.9%    |     43.8%
 5-Min     | 105,120   |    52,560   |     262.8%    |    525.6%
 1-Min     | 525,600   |   262,800   |   1,314.0%    |  2,628.0%

Higher frequency means a strategy needs DRAMATICALLY higher gross alpha
just to break even. At minute frequency, you essentially need market-making
infrastructure (rebates, co-location) to have any chance.
""")

# ----- PLOT -----
fig, axes = plt.subplots(2, 1, figsize=(13, 8))

# Direction prediction calibration
proba_bins = pd.cut(proba, bins=10)
calib = pd.DataFrame({"proba": proba, "actual": test["target_dir"].values}).groupby(proba_bins, observed=True).agg(["mean","count"])
axes[0].scatter(calib[("proba","mean")], calib[("actual","mean")],
                s=calib[("actual","count")]*2, alpha=0.6)
axes[0].plot([0.4, 0.7], [0.4, 0.7], "k--", alpha=0.5, label="Perfect calibration")
axes[0].axhline(0.5, color="red", alpha=0.3, label="Random baseline")
axes[0].set_xlabel("Predicted P(up)")
axes[0].set_ylabel("Actual P(up)")
axes[0].set_title("Direction prediction calibration (size = count)")
axes[0].legend(); axes[0].grid(alpha=0.3)

# Volatility prediction scatter
axes[1].scatter(vpred, test["target_vol"].values, alpha=0.3, s=8)
mx = max(vpred.max(), test["target_vol"].max())
axes[1].plot([0, mx], [0, mx], "k--", alpha=0.5, label="Perfect")
axes[1].set_xlabel("Predicted hourly volatility")
axes[1].set_ylabel("Actual hourly volatility")
axes[1].set_title(f"Volatility prediction — corr {corr:+.3f}, R² {r2:+.3f}")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("hourly_btc.png", dpi=110)
print("Saved plot to hourly_btc.png")
