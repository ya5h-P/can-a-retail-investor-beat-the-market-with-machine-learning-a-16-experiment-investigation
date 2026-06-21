"""
Per-country specialists with knowledge sharing.

Three architectures tested:

1. ENSEMBLE — train 8 country specialists, average their predictions
   on a new country. Wisdom of crowds.

2. STACKING — train 8 specialists, then train a meta-model that learns
   when to trust which specialist. The meta-model is trained on
   pooled data, using specialists' predictions as features.

3. DISTILLATION — train 8 specialists, then train one student model
   to mimic their average output. Compresses the consensus into one model.

Plus baselines:
- Pure pooled model (previous experiment's approach)
- Single global model
- Trend filter only

Held-out test: India (Nifty 50)

The educational goal: see whether different ensemble architectures
extract more signal from limited data than pure pooling does.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ----- COUNTRIES -----
COUNTRIES = [
    ("^GSPC",   "US",  "S&P 500"),
    ("^FTSE",   "UK",  "FTSE 100"),
    ("^N225",   "JP",  "Nikkei 225"),
    ("^GDAXI",  "DE",  "DAX"),
    ("^AXJO",   "AU",  "ASX 200"),
    ("^FCHI",   "FR",  "CAC 40"),
    ("^GSPTSE", "CA",  "TSX (Canada)"),
    ("^HSI",    "HK",  "Hang Seng"),
]
HELD_OUT = ("^NSEI", "IN", "Nifty 50")
START = "1990-01-01"
END = "2025-01-01"

# ----- DOWNLOAD -----
def fetch(ticker, name):
    d = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if len(d) < 200: return None
    d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]
    monthly = d["close"].resample("ME").last().to_frame("price")
    return monthly.dropna()

print("Downloading country indices...")
all_data = {}
for ticker, code, name in COUNTRIES:
    d = fetch(ticker, code)
    if d is None: continue
    all_data[code] = d
    print(f"  {code}: {len(d)} months")
held_out_data = fetch(HELD_OUT[0], HELD_OUT[1])
print(f"  IN (held out): {len(held_out_data)} months\n")

# ----- FEATURES -----
def add_features(df):
    out = df.copy()
    out["ret_1m"]  = out["price"].pct_change(1)
    out["ret_6m"]  = out["price"].pct_change(6)
    out["ret_12m"] = out["price"].pct_change(12)
    out["ret_36m"] = out["price"].pct_change(36)
    out["vol_12m"] = out["ret_1m"].rolling(12).std()
    out["above_ma10"] = (out["price"] > out["price"].rolling(10).mean()).astype(int)
    rm120 = out["price"].rolling(120).mean()
    rs120 = out["price"].rolling(120).std()
    out["price_z120"] = (out["price"] - rm120) / (rs120 + 1e-9)
    rmr = out["ret_12m"].rolling(120).mean()
    rsr = out["ret_12m"].rolling(120).std()
    out["ret_12m_z"] = (out["ret_12m"] - rmr) / (rsr + 1e-9)
    out["dd_36"] = out["price"] / out["price"].rolling(36).max() - 1
    out["future_12m"] = out["price"].pct_change(12).shift(-12)
    out["target"] = (out["future_12m"] > 0).astype(int)
    return out

processed = {code: add_features(d) for code, d in all_data.items()}
held_out_feat = add_features(held_out_data)

FEATURES = ["ret_1m","ret_6m","ret_12m","ret_36m","vol_12m",
            "above_ma10","price_z120","ret_12m_z","dd_36"]

# Drop NA per country
for code in processed:
    processed[code] = processed[code].dropna(subset=FEATURES + ["target"])
held_out_feat = held_out_feat.dropna(subset=FEATURES + ["target"])

# ----- WALK-FORWARD WITH MULTIPLE ARCHITECTURES -----
# For each year T, train all models on data < T, predict year T

def make_model(seed=42):
    return XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", verbosity=0, random_state=seed,
    )

def predict_country(data_dict, target_country, target_country_data):
    """For each year, train multiple architectures on data < year, predict that year of target."""
    target_data = target_country_data
    years = sorted(set(d.year for d in target_data.index))
    predictions = []

    for year in years:
        cutoff = pd.Timestamp(f"{year}-01-01")
        # 1. Train per-country specialists on data < cutoff
        specialists = {}
        for code, d in data_dict.items():
            train = d[d.index < cutoff]
            if len(train) < 60: continue
            m = make_model()
            m.fit(train[FEATURES], train["target"])
            specialists[code] = m

        if len(specialists) < 3:
            continue

        # 2. Train pooled model
        pooled_train = pd.concat([d[d.index < cutoff] for d in data_dict.values()])
        if len(pooled_train) < 100: continue
        pooled = make_model()
        pooled.fit(pooled_train[FEATURES], pooled_train["target"])

        # 3. Train stacking meta-model: use specialists' predictions on a held-out
        # validation slice as features for a meta-classifier
        # Use last 20% of training data as meta-train
        meta_features_list = []
        meta_labels_list = []
        for code, d in data_dict.items():
            d_train = d[d.index < cutoff]
            if len(d_train) < 100: continue
            split = int(len(d_train) * 0.8)
            d_train_specialists = d_train.iloc[:split]
            d_meta = d_train.iloc[split:]

            # Refit specialists on the smaller window (just for stacking, separate from main specialists)
            sub_specs = {}
            for code2, d2 in data_dict.items():
                t2 = d2[d2.index < d_meta.index.min()]
                if len(t2) < 60: continue
                m2 = make_model()
                m2.fit(t2[FEATURES], t2["target"])
                sub_specs[code2] = m2

            # Get specialist predictions on meta data
            for idx, row in d_meta.iterrows():
                preds = []
                for code2 in sorted(data_dict.keys()):
                    if code2 in sub_specs:
                        p = sub_specs[code2].predict_proba(row[FEATURES].values.reshape(1, -1))[0, 1]
                        preds.append(p)
                    else:
                        preds.append(0.5)
                meta_features_list.append(preds)
                meta_labels_list.append(row["target"])

        meta_train_X = np.array(meta_features_list) if meta_features_list else None
        meta_train_y = np.array(meta_labels_list) if meta_labels_list else None
        if meta_train_X is not None and len(meta_train_X) > 50:
            stacker = make_model()
            stacker.fit(meta_train_X, meta_train_y)
        else:
            stacker = None

        # Predict each row in the test year
        test_rows = target_data[target_data.index.year == year]
        for date, row in test_rows.iterrows():
            X = row[FEATURES].values.reshape(1, -1)

            # Each specialist's prediction
            spec_preds = {code: specialists[code].predict_proba(X)[0, 1] for code in specialists}
            ensemble_proba = np.mean(list(spec_preds.values()))

            # Pooled model
            pooled_proba = pooled.predict_proba(X)[0, 1]

            # Stacker
            if stacker is not None:
                meta_input = np.array([spec_preds.get(c, 0.5) for c in sorted(data_dict.keys())]).reshape(1, -1)
                stack_proba = stacker.predict_proba(meta_input)[0, 1]
            else:
                stack_proba = ensemble_proba

            predictions.append({
                "date": date,
                "target": row["target"],
                "next_ret": row["ret_1m"],
                "above_ma10": row["above_ma10"],
                "ensemble": ensemble_proba,
                "pooled": pooled_proba,
                "stack": stack_proba,
                "specialists": spec_preds,
            })
    return pd.DataFrame(predictions).set_index("date")

print("Running walk-forward predictions on India (this will take a few minutes)...")
india_pred = predict_country(processed, "IN", held_out_feat)
print(f"Got {len(india_pred)} India predictions\n")

# ----- ACCURACY COMPARISON -----
print("="*70)
print("OUT-OF-SAMPLE ACCURACY ON INDIA (model never saw any India data)")
print("="*70)
base_rate = india_pred["target"].mean()
print(f"Base rate (always positive):  {base_rate:.1%}")
for col in ["pooled", "ensemble", "stack"]:
    acc = ((india_pred[col] > 0.5).astype(int) == india_pred["target"]).mean()
    print(f"  {col:<10} accuracy: {acc:.1%}")

# Per-specialist accuracy on India (interesting: which country's model best predicts India?)
print("\n--- Per-specialist accuracy on India ---")
spec_accs = {}
for date, row in india_pred.iterrows():
    for code, p in row["specialists"].items():
        spec_accs.setdefault(code, []).append((p > 0.5) == row["target"])
for code in sorted(spec_accs):
    acc = np.mean(spec_accs[code])
    print(f"  {code} specialist on India: {acc:.1%}")

# ----- STRATEGY BACKTESTS -----
def stats(r, name):
    r = r.dropna()
    if len(r) < 12 or r.std() == 0: return None
    ann_ret = (1 + r.mean())**12 - 1
    vol = r.std() * np.sqrt(12)
    sh = ann_ret / vol if vol > 0 else 0
    cum = (1 + r).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return dict(name=name, ann_ret=ann_ret, vol=vol, sh=sh, dd=dd, cum=cum)

india_pred["bh_ret"] = india_pred["next_ret"]
india_pred["tf_ret"] = india_pred["above_ma10"].shift(1).fillna(0) * india_pred["next_ret"]
for col in ["pooled", "ensemble", "stack"]:
    pos = (india_pred[col] > 0.5).astype(int)
    india_pred[f"{col}_ret"] = pos.shift(1).fillna(0) * india_pred["next_ret"]
    combo_pos = pos * india_pred["above_ma10"]
    india_pred[f"{col}_combo_ret"] = combo_pos.shift(1).fillna(0) * india_pred["next_ret"]

results = []
for label, col in [
    ("Buy & Hold (Nifty)",                 "bh_ret"),
    ("Trend Filter only",                   "tf_ret"),
    ("Pooled ML alone",                     "pooled_ret"),
    ("Pooled ML + Trend",                   "pooled_combo_ret"),
    ("Ensemble of specialists alone",       "ensemble_ret"),
    ("Ensemble of specialists + Trend",     "ensemble_combo_ret"),
    ("Stacking meta-model alone",           "stack_ret"),
    ("Stacking meta-model + Trend",         "stack_combo_ret"),
]:
    r = stats(india_pred[col], label)
    if r is not None: results.append(r)

print("\n" + "="*78)
print("INDIA STRATEGY BACKTESTS (model trained only on developed markets)")
print("="*78)
print(f"{'Strategy':<40} {'AnnRet':>8} {'Vol':>7} {'Sharpe':>7} {'MaxDD':>8}")
for r in results:
    print(f"{r['name']:<40} {r['ann_ret']:>+7.1%} {r['vol']:>+7.1%} "
          f"{r['sh']:>+7.2f} {r['dd']:>+7.1%}")

# ----- PLOT -----
fig, axes = plt.subplots(2, 1, figsize=(13, 9))
for r in results:
    axes[0].plot(r["cum"], label=f"{r['name']} (Sharpe {r['sh']:+.2f})", linewidth=1.3)
axes[0].set_yscale("log")
axes[0].set_title("India strategies — comparing ensemble approaches (out-of-sample)")
axes[0].set_ylabel("Equity (start = 1.0)")
axes[0].legend(fontsize=8, loc="upper left"); axes[0].grid(alpha=0.3, which="both")

for r in results:
    dd = r["cum"] / r["cum"].cummax() - 1
    axes[1].plot(dd, label=r["name"], linewidth=1)
axes[1].set_title("Drawdowns")
axes[1].set_ylabel("Drawdown")
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("ensemble_specialists.png", dpi=110)
print("\nSaved plot to ensemble_specialists.png")
