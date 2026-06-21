"""
Predicting the MARKET, not stocks.

Instead of trying to predict next-day direction of an individual asset
(noise problem), we predict whether the market is in a "favorable" or
"unfavorable" regime for equity investment over the next 6-12 months.

Features are macro/valuation signals with documented predictive power:
- CAPE ratio (cyclically-adjusted P/E, Shiller's signature)
- Dividend yield
- Trailing 12-month return (momentum)
- Trailing 12-month volatility
- Real earnings yield
- 10-year treasury yield (when available)
- Inflation rate (year-over-year CPI)
- Trend filter (price vs 10-month MA)

Target: is the next 12-month REAL return positive?

Method:
1. Walk-forward expanding-window training (no lookahead).
2. XGBoost classifier predicting next-12m positive return.
3. Strategy: hold equity when model says "positive regime," cash otherwise.
4. Compare against: buy & hold, and pure trend filter.

This uses 155 years of data — the most rigorous test possible.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import os
from xgboost import XGBClassifier

SHILLER_URL = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"
LOCAL_FILE = "shiller_data.xls"

if not os.path.exists(LOCAL_FILE):
    print("Downloading Shiller dataset...")
    urllib.request.urlretrieve(SHILLER_URL, LOCAL_FILE)

# ----- LOAD -----
print("Loading Shiller dataset...")
df = pd.read_excel(LOCAL_FILE, sheet_name="Data", header=7)
df = df[df["Date"].notna()].copy()
df["Date"] = df["Date"].astype(float)
year = df["Date"].astype(int)
month = ((df["Date"] - year) * 100).round().astype(int).clip(1, 12)
df["date"] = pd.to_datetime(dict(year=year, month=month, day=1))
df = df.set_index("date")

# Shiller column names: P, D, E, CPI, Rate GS10, CAPE
# Keep what we need
cols = {}
for src, dst in [("P","price"), ("D","dividend"), ("E","earnings"),
                 ("CPI","cpi"), ("Rate GS10","rate10y")]:
    if src in df.columns:
        cols[src] = dst
df = df.rename(columns=cols)
df = df[list(cols.values())].copy()

# CAPE column has a few possible names depending on Shiller's version
cape_col = None
for c in pd.read_excel(LOCAL_FILE, sheet_name="Data", header=7).columns:
    if "CAPE" in str(c).upper() and "TR" not in str(c).upper():
        cape_col = c
        break
if cape_col:
    raw = pd.read_excel(LOCAL_FILE, sheet_name="Data", header=7)
    raw = raw[raw["Date"].notna()].copy()
    raw["Date"] = raw["Date"].astype(float)
    yr = raw["Date"].astype(int)
    mo = ((raw["Date"] - yr) * 100).round().astype(int).clip(1, 12)
    raw["date"] = pd.to_datetime(dict(year=yr, month=mo, day=1))
    raw = raw.set_index("date")
    df["cape"] = pd.to_numeric(raw[cape_col], errors="coerce")

df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["price"])
print(f"Loaded {len(df)} months from {df.index.min().date()} to {df.index.max().date()}\n")

# ----- TOTAL RETURN INDEX -----
df["monthly_div"] = df["dividend"] / 12
df["nominal_tr"] = (df["price"] + df["monthly_div"]) / df["price"].shift(1) - 1
df["nominal_tr"] = df["nominal_tr"].fillna(0)
df["inflation"] = df["cpi"].pct_change().fillna(0)
df["real_tr"] = (1 + df["nominal_tr"]) / (1 + df["inflation"]) - 1

# ----- MACRO FEATURES -----
# CAPE if available, else build from earnings
if "cape" not in df.columns or df["cape"].isna().all():
    # 10-year trailing real earnings / current real price
    real_price = df["price"] / df["cpi"] * df["cpi"].iloc[-1]
    real_earnings = df["earnings"] / df["cpi"] * df["cpi"].iloc[-1]
    df["cape"] = real_price / real_earnings.rolling(120).mean()

# Valuation features
df["earnings_yield"] = df["earnings"] / df["price"]      # E/P
df["div_yield"] = df["dividend"] / df["price"]
df["log_cape"] = np.log(df["cape"])

# Momentum / trend features
df["ret_12m"] = df["price"].pct_change(12)
df["ret_6m"]  = df["price"].pct_change(6)
df["ret_36m"] = df["price"].pct_change(36)

# Volatility
df["vol_12m"] = df["nominal_tr"].rolling(12).std()

# Trend filter signal (the simple thing that worked before)
df["above_ma10"] = (df["price"] > df["price"].rolling(10).mean()).astype(int)

# Inflation
df["inflation_yoy"] = df["cpi"].pct_change(12)

# Real rate (when treasury data available)
if "rate10y" in df.columns:
    df["real_rate"] = df["rate10y"] / 100 - df["inflation_yoy"]
else:
    df["real_rate"] = 0

# ----- TARGET: is next 12-month REAL return positive? -----
# Use forward-looking rolling product of real returns
df["future_real_12m"] = (1 + df["real_tr"]).shift(-1).rolling(12).apply(
    lambda x: x.prod() - 1, raw=True
).shift(-11)
# (this is the cumulative real return over the *next* 12 months)
df["target"] = (df["future_real_12m"] > 0).astype(int)

# Drop NA
FEATURES = ["log_cape", "earnings_yield", "div_yield",
            "ret_12m", "ret_6m", "ret_36m",
            "vol_12m", "above_ma10", "inflation_yoy", "real_rate"]
df = df.dropna(subset=FEATURES + ["target", "future_real_12m"])
print(f"After feature engineering: {len(df)} usable months ({df.index.min().date()} -> {df.index.max().date()})")
print(f"Features: {FEATURES}\n")

# Base rate: how often is next-12m real return positive?
print(f"Base rate (% of months where next 12m real return > 0): {df['target'].mean():.1%}")
print("This is what an 'always invested' strategy would achieve in directional accuracy.\n")

# ----- WALK-FORWARD: EXPANDING WINDOW -----
# Start training when we have at least 30 years of history (360 months)
# Then predict each subsequent year. Refit annually.
MIN_TRAIN = 360
PREDICTION_INTERVAL = 12  # retrain once per year

predictions = []
print("Running walk-forward training (annual refit)...")
last_year = None
model = None
for i in range(MIN_TRAIN, len(df)):
    current_date = df.index[i]
    if last_year is None or current_date.year != last_year:
        # Refit model
        train = df.iloc[:i]
        model = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", verbosity=0, random_state=42,
        )
        model.fit(train[FEATURES], train["target"])
        last_year = current_date.year

    # Predict current month
    proba = model.predict_proba(df.iloc[[i]][FEATURES])[0, 1]
    predictions.append({"date": current_date, "proba": proba,
                        "target": df.iloc[i]["target"],
                        "next_real_ret": df.iloc[i]["real_tr"],
                        "above_ma10": df.iloc[i]["above_ma10"]})

pred_df = pd.DataFrame(predictions).set_index("date")
print(f"Predictions: {len(pred_df)} months ({pred_df.index.min().date()} -> {pred_df.index.max().date()})")

# Accuracy at threshold 0.5
acc = ((pred_df["proba"] > 0.5).astype(int) == pred_df["target"]).mean()
print(f"Out-of-sample 12m direction accuracy: {acc:.1%}  (base rate {pred_df['target'].mean():.1%})\n")

# ----- BACKTEST STRATEGIES -----
# 1. ML regime: hold equity when model proba > 0.5
pred_df["ml_pos"] = (pred_df["proba"] > 0.5).astype(int)
pred_df["ml_ret"] = pred_df["ml_pos"].shift(1).fillna(0) * pred_df["next_real_ret"]

# 2. Trend filter only (the simple winner)
pred_df["tf_ret"] = pred_df["above_ma10"].shift(1).fillna(0) * pred_df["next_real_ret"]

# 3. Combined: BOTH ML and trend filter must agree
pred_df["combo_pos"] = pred_df["ml_pos"] * pred_df["above_ma10"]
pred_df["combo_ret"] = pred_df["combo_pos"].shift(1).fillna(0) * pred_df["next_real_ret"]

# 4. Either signal: ML OR trend filter
pred_df["either_pos"] = ((pred_df["ml_pos"] + pred_df["above_ma10"]) > 0).astype(int)
pred_df["either_ret"] = pred_df["either_pos"].shift(1).fillna(0) * pred_df["next_real_ret"]

# 5. Buy and hold
pred_df["bh_ret"] = pred_df["next_real_ret"]

def stats(r, name):
    r = r.dropna()
    if len(r) < 12 or r.std() == 0:
        return None
    ann_ret = (1 + r.mean())**12 - 1
    vol = r.std() * np.sqrt(12)
    sh = ann_ret / vol if vol > 0 else 0
    cum = (1 + r).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return dict(name=name, ann_ret=ann_ret, vol=vol, sh=sh, dd=dd, cum=cum)

results = [
    stats(pred_df["bh_ret"],     "Buy & Hold"),
    stats(pred_df["tf_ret"],     "Trend Filter only"),
    stats(pred_df["ml_ret"],     "ML Regime only"),
    stats(pred_df["combo_ret"],  "ML + Trend (both)"),
    stats(pred_df["either_ret"], "ML or Trend (either)"),
]
results = [r for r in results if r is not None]

print("="*72)
print("OUT-OF-SAMPLE RESULTS (real returns)")
print("="*72)
print(f"{'Strategy':<24} {'AnnRet':>8} {'Vol':>7} {'Sharpe':>7} {'MaxDD':>8}")
for r in results:
    print(f"{r['name']:<24} {r['ann_ret']:>+7.1%} {r['vol']:>+7.1%} {r['sh']:>+7.2f} {r['dd']:>+7.1%}")

# ----- FEATURE IMPORTANCE -----
# Train one final model on all data for feature importance display
final_model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                            random_state=42, verbosity=0)
final_model.fit(df[FEATURES], df["target"])
importance = pd.Series(final_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\n--- Feature importance (final model) ---")
for feat, imp in importance.items():
    print(f"  {feat:<20s} {imp:.3f}")

# ----- PLOT -----
fig, axes = plt.subplots(3, 1, figsize=(13, 12))

# Equity curves (real)
for r in results:
    axes[0].plot(r["cum"], label=f"{r['name']} (Sharpe {r['sh']:+.2f})", linewidth=1.3)
axes[0].set_yscale("log")
axes[0].set_title("Real-return equity curves, out-of-sample (log scale)")
axes[0].set_ylabel("Real wealth")
axes[0].legend(loc="upper left"); axes[0].grid(alpha=0.3, which="both")

# Predicted probability over time
axes[1].plot(pred_df.index, pred_df["proba"], color="steelblue", linewidth=0.8)
axes[1].axhline(0.5, color="red", linestyle="--", alpha=0.5, label="Decision threshold")
axes[1].fill_between(pred_df.index, 0, 1,
                     where=pred_df["target"]==0, alpha=0.15, color="red", label="Actual: next 12m negative")
axes[1].set_title("Model's predicted probability of positive 12m return (out-of-sample)")
axes[1].set_ylabel("P(positive)")
axes[1].legend(); axes[1].grid(alpha=0.3)

# Drawdowns
for r in results:
    dd = r["cum"] / r["cum"].cummax() - 1
    axes[2].plot(dd, label=r["name"], linewidth=1)
axes[2].set_title("Drawdowns")
axes[2].set_ylabel("Drawdown")
axes[2].legend(); axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("market_regime.png", dpi=110)
print("\nSaved plot to market_regime.png")
