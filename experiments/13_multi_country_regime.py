"""
Multi-country market regime model.

Pools equity index data across multiple countries (US, UK, Japan, Germany,
India, Australia, France, Canada) to train ONE model that learns universal
patterns of when equities perform well vs poorly.

Why this is much harder to overfit than single-country models:
- The model can only succeed if patterns generalize ACROSS economic systems
- Each country has different crisis timing, central bank regimes, inflation
  histories — they can't all be memorized simultaneously
- Effectively multiplies the "regime sample size" by the number of countries

What we standardize per-country (so features are comparable):
- 12-month returns (already unitless)
- Volatility (already unitless)
- Trend filter (above 10-month MA, binary)
- Country-z-scored CAPE-like metric (where data permits)

Target: is next-12m equity return positive (in local currency)?

Held-out test: India (Nifty 50) — your home market, deliberately excluded
from training. Can a model trained on developed markets predict regimes
on an emerging market it has never seen?
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ----- COUNTRIES -----
# Each entry: (yfinance ticker, country code, friendly name)
# We pull monthly closes by resampling daily data
COUNTRIES = [
    ("^GSPC",   "US",  "S&P 500"),
    ("^FTSE",   "UK",  "FTSE 100"),
    ("^N225",   "JP",  "Nikkei 225"),
    ("^GDAXI",  "DE",  "DAX"),
    ("^AXJO",   "AU",  "ASX 200"),
    ("^FCHI",   "FR",  "CAC 40"),
    ("^GSPTSE", "CA",  "TSX (Canada)"),
    ("^HSI",    "HK",  "Hang Seng"),
    # India deliberately excluded from training — used as held-out market
]

HELD_OUT = ("^NSEI", "IN", "Nifty 50")

START = "1990-01-01"
END = "2025-01-01"

# ----- DOWNLOAD -----
def fetch(ticker, name):
    d = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if len(d) < 200:
        return None
    d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]
    monthly = d["close"].resample("ME").last().to_frame("price")
    monthly["country"] = name
    return monthly.dropna()

print("Downloading country indices...")
all_data = {}
for ticker, code, name in COUNTRIES:
    d = fetch(ticker, code)
    if d is None:
        print(f"  {name}: failed")
        continue
    all_data[code] = d
    print(f"  {name:<20} ({code}): {len(d)} months  ({d.index.min().date()} to {d.index.max().date()})")

held_out_data = fetch(HELD_OUT[0], HELD_OUT[1])
print(f"\nHeld-out: {HELD_OUT[2]} ({HELD_OUT[1]}): {len(held_out_data)} months\n")

# ----- FEATURE ENGINEERING (per country) -----
def add_features(df):
    out = df.copy()
    out["ret_1m"]  = out["price"].pct_change(1)
    out["ret_6m"]  = out["price"].pct_change(6)
    out["ret_12m"] = out["price"].pct_change(12)
    out["ret_36m"] = out["price"].pct_change(36)

    # Volatility (12-month rolling std of monthly returns)
    out["vol_12m"] = out["ret_1m"].rolling(12).std()

    # Trend filter (above 10-month MA, equivalent to ~200-day)
    out["above_ma10"] = (out["price"] > out["price"].rolling(10).mean()).astype(int)

    # Within-country z-scores (since absolute price levels aren't comparable)
    # Z-score the price relative to its own 10-year rolling distribution
    rolling_mean = out["price"].rolling(120).mean()
    rolling_std  = out["price"].rolling(120).std()
    out["price_z120"] = (out["price"] - rolling_mean) / (rolling_std + 1e-9)

    # 12-month return z-score (within country, rolling 10y)
    rm = out["ret_12m"].rolling(120).mean()
    rs = out["ret_12m"].rolling(120).std()
    out["ret_12m_z"] = (out["ret_12m"] - rm) / (rs + 1e-9)

    # Drawdown from recent peak
    out["dd_36"] = out["price"] / out["price"].rolling(36).max() - 1

    # Target: next-12m positive return
    out["future_12m"] = out["price"].pct_change(12).shift(-12)
    out["target"] = (out["future_12m"] > 0).astype(int)

    return out

processed = []
for code, d in all_data.items():
    feat = add_features(d)
    feat["country"] = code
    processed.append(feat)
big = pd.concat(processed).sort_index()

held_out_feat = add_features(held_out_data)
held_out_feat["country"] = HELD_OUT[1]

FEATURES = ["ret_1m","ret_6m","ret_12m","ret_36m","vol_12m",
            "above_ma10","price_z120","ret_12m_z","dd_36"]

big = big.dropna(subset=FEATURES + ["target"])
held_out_feat = held_out_feat.dropna(subset=FEATURES + ["target"])
print(f"Pooled training data: {len(big)} country-months across {big['country'].nunique()} countries")
print(f"Held-out (India): {len(held_out_feat)} months")
print(f"Base rate (% positive 12m): pooled={big['target'].mean():.1%}, India={held_out_feat['target'].mean():.1%}\n")

# ----- WALK-FORWARD ON POOLED DATA -----
# Train on all countries' data up to year T-1, test on year T (across all countries except India)
# Refit annually
all_dates = sorted(big.index.unique())
years = sorted(set(d.year for d in all_dates))

predictions = []
print("Walk-forward training on pooled data (annual refit)...")
last_year = None
model = None
for date in all_dates:
    if last_year is None or date.year != last_year:
        train = big[big.index < pd.Timestamp(f"{date.year}-01-01")]
        if len(train) < 500:
            last_year = date.year
            continue
        model = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", verbosity=0, random_state=42,
        )
        model.fit(train[FEATURES], train["target"])
        last_year = date.year

    if model is None:
        continue
    rows = big.loc[[date]] if date in big.index else None
    if rows is None: continue
    for _, row in rows.iterrows():
        proba = model.predict_proba(row[FEATURES].values.reshape(1, -1))[0, 1]
        predictions.append({
            "date": date, "country": row["country"],
            "proba": proba, "target": row["target"],
            "next_ret": row["ret_1m"],  # 1-month forward (we'll backtest monthly)
            "above_ma10": row["above_ma10"],
        })

pred_df = pd.DataFrame(predictions).set_index("date")
pred_df = pred_df.dropna()
print(f"Pooled predictions: {len(pred_df)} country-months")

acc = ((pred_df["proba"] > 0.5).astype(int) == pred_df["target"]).mean()
print(f"Pooled OOS accuracy: {acc:.1%}  (base rate {pred_df['target'].mean():.1%})\n")

# ----- TEST ON INDIA (NEVER SEEN IN TRAINING) -----
print("="*70)
print("CRITICAL TEST: predict India regime using model trained on other countries")
print("="*70)

india_predictions = []
last_year = None
model_india = None
for date in held_out_feat.index:
    if last_year is None or date.year != last_year:
        train = big[big.index < pd.Timestamp(f"{date.year}-01-01")]
        if len(train) < 500:
            last_year = date.year
            continue
        model_india = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", verbosity=0, random_state=42,
        )
        model_india.fit(train[FEATURES], train["target"])
        last_year = date.year
    if model_india is None: continue
    row = held_out_feat.loc[date]
    proba = model_india.predict_proba(row[FEATURES].values.reshape(1, -1))[0, 1]
    india_predictions.append({
        "date": date, "proba": proba, "target": row["target"],
        "next_ret": row["ret_1m"], "above_ma10": row["above_ma10"],
    })

india_pred = pd.DataFrame(india_predictions).set_index("date").dropna()
india_acc = ((india_pred["proba"] > 0.5).astype(int) == india_pred["target"]).mean()
print(f"India OOS accuracy (trained on 8 other countries): {india_acc:.1%}  "
      f"(base rate {india_pred['target'].mean():.1%})")

# ----- STRATEGY BACKTESTS ON INDIA -----
def stats(r, name):
    r = r.dropna()
    if len(r) < 12 or r.std() == 0: return None
    ann_ret = (1 + r.mean())**12 - 1
    vol = r.std() * np.sqrt(12)
    sh = ann_ret / vol if vol > 0 else 0
    cum = (1 + r).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return dict(name=name, ann_ret=ann_ret, vol=vol, sh=sh, dd=dd, cum=cum)

india_pred["ml_pos"] = (india_pred["proba"] > 0.5).astype(int)
india_pred["ml_ret"] = india_pred["ml_pos"].shift(1).fillna(0) * india_pred["next_ret"]
india_pred["tf_ret"] = india_pred["above_ma10"].shift(1).fillna(0) * india_pred["next_ret"]
india_pred["combo_pos"] = india_pred["ml_pos"] * india_pred["above_ma10"]
india_pred["combo_ret"] = india_pred["combo_pos"].shift(1).fillna(0) * india_pred["next_ret"]
india_pred["bh_ret"] = india_pred["next_ret"]

india_results = [r for r in [
    stats(india_pred["bh_ret"],    "Buy & Hold (Nifty)"),
    stats(india_pred["tf_ret"],    "Trend Filter only"),
    stats(india_pred["ml_ret"],    "ML (trained on 8 other countries)"),
    stats(india_pred["combo_ret"], "ML + Trend (both must agree)"),
] if r is not None]

print("\n--- India strategy backtests (out-of-sample, model never saw India data) ---")
print(f"{'Strategy':<38} {'AnnRet':>8} {'Vol':>7} {'Sharpe':>7} {'MaxDD':>8}")
for r in india_results:
    print(f"{r['name']:<38} {r['ann_ret']:>+7.1%} {r['vol']:>+7.1%} "
          f"{r['sh']:>+7.2f} {r['dd']:>+7.1%}")

# ----- ALSO: STRATEGY BACKTESTS ON ALL TRAINING COUNTRIES -----
print("\n" + "="*70)
print("Per-country results on TRAINING countries (in-distribution)")
print("="*70)
print(f"{'Country':<5} {'BH Sharpe':>10} {'TF Sharpe':>10} {'ML Sharpe':>10} {'Combo Sharpe':>13}")
for c in pred_df["country"].unique():
    sub = pred_df[pred_df["country"] == c].copy()
    sub["ml_pos"] = (sub["proba"] > 0.5).astype(int)
    sub["ml_ret"] = sub["ml_pos"].shift(1).fillna(0) * sub["next_ret"]
    sub["tf_ret"] = sub["above_ma10"].shift(1).fillna(0) * sub["next_ret"]
    sub["combo_pos"] = sub["ml_pos"] * sub["above_ma10"]
    sub["combo_ret"] = sub["combo_pos"].shift(1).fillna(0) * sub["next_ret"]
    sub["bh_ret"] = sub["next_ret"]

    bh = stats(sub["bh_ret"], "")
    tf = stats(sub["tf_ret"], "")
    ml = stats(sub["ml_ret"], "")
    co = stats(sub["combo_ret"], "")
    if all([bh, tf, ml, co]):
        print(f"{c:<5} {bh['sh']:>+10.2f} {tf['sh']:>+10.2f} {ml['sh']:>+10.2f} {co['sh']:>+13.2f}")

# ----- FEATURE IMPORTANCE -----
final_model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             random_state=42, verbosity=0)
final_model.fit(big[FEATURES], big["target"])
imp = pd.Series(final_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\n--- Feature importance (final model, all pooled data) ---")
for feat, val in imp.items():
    print(f"  {feat:<15} {val:.3f}")

# ----- PLOT -----
fig, axes = plt.subplots(2, 1, figsize=(13, 9))

# India equity curves
for r in india_results:
    axes[0].plot(r["cum"], label=f"{r['name']} (Sharpe {r['sh']:+.2f})", linewidth=1.5)
axes[0].set_yscale("log")
axes[0].set_title("INDIA (held out, never seen in training): strategies on Nifty 50")
axes[0].set_ylabel("Equity (start = 1.0)")
axes[0].legend(); axes[0].grid(alpha=0.3, which="both")

# Drawdowns
for r in india_results:
    dd = r["cum"] / r["cum"].cummax() - 1
    axes[1].plot(dd, label=r["name"], linewidth=1.2)
axes[1].set_title("India drawdowns")
axes[1].set_ylabel("Drawdown")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("multi_country_regime.png", dpi=110)
print("\nSaved plot to multi_country_regime.png")
