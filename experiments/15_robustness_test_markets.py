"""
Robustness test for the stacking model finding.

Tests three things at once:

1. MULTIPLE HELD-OUT MARKETS:
   - India, Brazil, South Korea, Taiwan, Mexico, Indonesia, South Africa
   - Each is a held-out test (model never sees their data in training)

2. MULTIPLE SEEDS (5 per market): tests stability across random initialization

3. PROPER COMPARISON: BH, Trend Filter, Pooled, Ensemble, Stacking on identical data

If stacking beats BH on majority of markets across seeds, the effect is real.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

TRAIN_COUNTRIES = [
    ("^GSPC", "US"), ("^FTSE", "UK"), ("^N225", "JP"), ("^GDAXI", "DE"),
    ("^AXJO", "AU"), ("^FCHI", "FR"), ("^GSPTSE", "CA"), ("^HSI", "HK"),
]

HELD_OUT = [
    ("^NSEI",    "IN", "India (Nifty 50)"),
    ("^BVSP",    "BR", "Brazil (Bovespa)"),
    ("^KS11",    "KR", "South Korea (KOSPI)"),
    ("^TWII",    "TW", "Taiwan (TAIEX)"),
    ("^MXX",     "MX", "Mexico (IPC)"),
    ("^JKSE",    "ID", "Indonesia (JKSE)"),
    ("^JN0U.JO", "ZA", "South Africa"),
]

START = "1990-01-01"
END = "2025-01-01"
N_SEEDS = 5

def fetch(ticker):
    d = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if len(d) < 200: return None
    d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]
    return d["close"].resample("ME").last().to_frame("price").dropna()

print("Downloading training countries...")
train_data = {}
for ticker, code in TRAIN_COUNTRIES:
    d = fetch(ticker)
    if d is None: continue
    train_data[code] = d
    print(f"  {code}: {len(d)} months")

print("\nDownloading held-out markets...")
test_data = {}
for ticker, code, name in HELD_OUT:
    d = fetch(ticker)
    if d is None or len(d) < 60:
        print(f"  {name}: skipped"); continue
    test_data[code] = (d, name)
    print(f"  {name}: {len(d)} months")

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

train_proc = {c: add_features(d).dropna() for c, d in train_data.items()}
test_proc  = {c: (add_features(d).dropna(), name) for c, (d, name) in test_data.items()}

FEATURES = ["ret_1m","ret_6m","ret_12m","ret_36m","vol_12m",
            "above_ma10","price_z120","ret_12m_z","dd_36"]

def make_model(seed):
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", verbosity=0, random_state=seed)

def predict_market(data_dict, target_data, seed):
    years = sorted(set(d.year for d in target_data.index))
    predictions = []
    for year in years:
        cutoff = pd.Timestamp(f"{year}-01-01")
        specialists = {}
        for code, d in data_dict.items():
            t = d[d.index < cutoff]
            if len(t) < 60: continue
            specialists[code] = make_model(seed).fit(t[FEATURES], t["target"])
        if len(specialists) < 3: continue

        pooled_train = pd.concat([d[d.index < cutoff] for d in data_dict.values()])
        if len(pooled_train) < 100: continue
        pooled = make_model(seed).fit(pooled_train[FEATURES], pooled_train["target"])

        meta_X, meta_y = [], []
        for code, d in data_dict.items():
            d_train = d[d.index < cutoff]
            if len(d_train) < 100: continue
            split = int(len(d_train) * 0.8)
            d_meta = d_train.iloc[split:]
            sub_specs = {}
            for c2, d2 in data_dict.items():
                t2 = d2[d2.index < d_meta.index.min()]
                if len(t2) < 60: continue
                sub_specs[c2] = make_model(seed).fit(t2[FEATURES], t2["target"])
            for idx, row in d_meta.iterrows():
                preds = [sub_specs[c].predict_proba(row[FEATURES].values.reshape(1,-1))[0,1]
                         if c in sub_specs else 0.5
                         for c in sorted(data_dict.keys())]
                meta_X.append(preds); meta_y.append(row["target"])

        stacker = None
        if len(meta_X) > 50:
            stacker = make_model(seed).fit(np.array(meta_X), np.array(meta_y))

        rows = target_data[target_data.index.year == year]
        for date, row in rows.iterrows():
            X = row[FEATURES].values.reshape(1, -1)
            sp = {c: specialists[c].predict_proba(X)[0,1] for c in specialists}
            ens = np.mean(list(sp.values()))
            pld = pooled.predict_proba(X)[0,1]
            if stacker is not None:
                m_in = np.array([sp.get(c, 0.5) for c in sorted(data_dict.keys())]).reshape(1,-1)
                stk = stacker.predict_proba(m_in)[0,1]
            else:
                stk = ens
            predictions.append({"date": date, "target": row["target"],
                                "next_ret": row["ret_1m"], "above_ma10": row["above_ma10"],
                                "ensemble": ens, "pooled": pld, "stack": stk})
    return pd.DataFrame(predictions).set_index("date") if predictions else pd.DataFrame()

def stats_sharpe(r):
    r = r.dropna()
    if len(r) < 12 or r.std() == 0: return None
    ann = (1 + r.mean())**12 - 1
    vol = r.std() * np.sqrt(12)
    return ann / vol if vol > 0 else 0

def bt(pred, signal, tf=False):
    if signal == "bh": return stats_sharpe(pred["next_ret"])
    if signal == "tf":
        return stats_sharpe(pred["above_ma10"].shift(1).fillna(0) * pred["next_ret"])
    pos = (pred[signal] > 0.5).astype(int)
    if tf: pos = pos * pred["above_ma10"]
    return stats_sharpe(pos.shift(1).fillna(0) * pred["next_ret"])

print(f"\nRunning {len(test_proc)} markets x {N_SEEDS} seeds. This will take a while.\n")

results_by_market = {}
for code, (target_df, name) in test_proc.items():
    print(f"\n--- {name} ---")
    market_results = {s: [] for s in
                      ["BH","Trend","Pooled","Pool+TF","Ensemble","Ens+TF","Stack","Stack+TF"]}
    for seed in range(42, 42 + N_SEEDS):
        pred = predict_market(train_proc, target_df, seed)
        if len(pred) < 12: continue
        for s, sig, tf in [("BH","bh",False),("Trend","tf",False),
                            ("Pooled","pooled",False),("Pool+TF","pooled",True),
                            ("Ensemble","ensemble",False),("Ens+TF","ensemble",True),
                            ("Stack","stack",False),("Stack+TF","stack",True)]:
            sh = bt(pred, sig, tf)
            if sh is not None: market_results[s].append(sh)
        print(f"  Seed {seed}: BH={market_results['BH'][-1]:+.2f}  "
              f"Trend={market_results['Trend'][-1]:+.2f}  "
              f"Stack={market_results['Stack'][-1]:+.2f}  "
              f"Stack+TF={market_results['Stack+TF'][-1]:+.2f}")
    results_by_market[code] = (name, market_results)

print(f"\n{'='*90}")
print("ROBUSTNESS SUMMARY: Sharpe (mean ± std across 5 seeds) per held-out market")
print(f"{'='*90}")
strats = ["BH","Trend","Pooled","Pool+TF","Ensemble","Ens+TF","Stack","Stack+TF"]
print(f"{'Market':<22} " + " ".join(f"{s:>10}" for s in strats))
print("-" * 110)
all_means = {s: [] for s in strats}
for code, (name, r) in results_by_market.items():
    row = f"{name[:21]:<22}"
    for s in strats:
        if r[s]:
            m = np.mean(r[s]); sd = np.std(r[s])
            all_means[s].append(m)
            row += f"  {m:+.2f}±{sd:.2f}"
        else:
            row += f"  {'--':>10}"
    print(row)
print("-" * 110)
avg = f"{'AVG across markets':<22}"
for s in strats:
    avg += f"  {np.mean(all_means[s]):+.2f}     " if all_means[s] else f"  {'--':>10}"
print(avg)

print("\n--- WIN COUNTS vs Buy & Hold ---")
wins = {s: 0 for s in strats if s != "BH"}
total = 0
for code, (name, r) in results_by_market.items():
    if not r["BH"]: continue
    total += 1
    bh = np.mean(r["BH"])
    for s in wins:
        if r[s] and np.mean(r[s]) > bh:
            wins[s] += 1
for s, w in wins.items():
    print(f"  {s:<10} beat BH on {w}/{total} markets")

# Verdict
print(f"\n{'='*90}")
print("VERDICT")
print(f"{'='*90}")
stack_w = wins["Stack"]; stack_tf_w = wins["Stack+TF"]
if max(stack_w, stack_tf_w) >= total * 0.6:
    print(">>> Stacking beats BH on majority of held-out markets — robust effect.")
elif max(stack_w, stack_tf_w) >= total * 0.4:
    print(">>> Stacking competitive with BH on roughly half of markets — modest effect.")
else:
    print(">>> Stacking did NOT robustly beat BH. India result was likely lucky.")

# Plot
fig, ax = plt.subplots(figsize=(13, 6))
markets = list(results_by_market.keys())
x = np.arange(len(markets))
width = 0.10
for i, (s, c) in enumerate(zip(["BH","Trend","Stack","Stack+TF"],
                                ["orange","lightblue","steelblue","darkblue"])):
    means = [np.mean(results_by_market[m][1][s]) if results_by_market[m][1][s] else 0
             for m in markets]
    stds = [np.std(results_by_market[m][1][s]) if results_by_market[m][1][s] else 0
            for m in markets]
    ax.bar(x + i*width, means, width, yerr=stds, label=s, color=c, capsize=3)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_xticks(x + 1.5*width)
ax.set_xticklabels([results_by_market[m][0][:15] for m in markets], rotation=30, ha="right")
ax.set_ylabel("Sharpe (mean ± std)")
ax.set_title(f"Robustness across {len(markets)} held-out markets, {N_SEEDS} seeds each")
ax.legend(); ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("robustness_test.png", dpi=110)
print("\nSaved plot to robustness_test.png")
