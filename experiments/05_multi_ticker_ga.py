"""
GPU-accelerated, multi-ticker genetic algorithm.

Two upgrades from the previous version:

1. GPU acceleration via XGBoost's device="cuda" — typically 2-5x faster on
   medium datasets like ours.

2. Multi-ticker training via cross-sectional pooling. Instead of one model
   per stock, ONE model is trained on ALL stocks pooled together. The model
   only learns patterns that generalize across the universe.

   The test set is still split per ticker so we can see which generalize.

This setup mirrors how real quant funds operate. It's much harder to overfit
across 20 stocks than 1, so any edge that survives is more likely real.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import random
import time

# ----- CONFIG -----
# Indian large-caps from different sectors (diverse, liquid, easy yfinance pulls)
TICKERS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "LT.NS", "KOTAKBANK.NS", "AXISBANK.NS",
    "BHARTIARTL.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "BAJFINANCE.NS", "WIPRO.NS", "HCLTECH.NS",
    "NESTLEIND.NS", "ULTRACEMCO.NS",
]

START = "2013-01-01"
END   = "2025-01-01"
COST_PER_TRADE = 0.0010
TRAIN_END = "2019-12-31"
VAL_END   = "2022-12-31"

# GA params
POP_SIZE = 20
N_GENS = 15
ELITE_FRAC = 0.25
MUTATION_RATE = 0.3
SEEDS_PER_EVAL = 3

USE_GPU = True   # set False if CUDA isn't working

# ----- DOWNLOAD ALL TICKERS -----
print(f"Downloading {len(TICKERS)} tickers...")
all_data = {}
for t in TICKERS:
    try:
        d = yf.download(t, start=START, end=END, auto_adjust=True, progress=False)
        if len(d) < 500:  # skip thin data
            print(f"  {t}: skipped (only {len(d)} rows)")
            continue
        d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]
        all_data[t] = d[["open","high","low","close","volume"]].dropna()
        print(f"  {t}: {len(all_data[t])} rows")
    except Exception as e:
        print(f"  {t}: error {e}")

# ----- FEATURE ENGINEERING (per ticker, then concatenate) -----
def add_features(df):
    out = df.copy()
    out["ret_1"]  = out["close"].pct_change(1)
    out["ret_5"]  = out["close"].pct_change(5)
    out["ret_20"] = out["close"].pct_change(20)
    out["ret_60"] = out["close"].pct_change(60)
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
    out["sma_50"]  = out["close"].rolling(50).mean()
    out["sma_200"] = out["close"].rolling(200).mean()
    out["above_200"] = (out["close"] > out["sma_200"]).astype(int)
    out["above_50"]  = (out["close"] > out["sma_50"]).astype(int)
    return out

# Build pooled dataset with a "ticker" column for grouping later
processed = []
for t, d in all_data.items():
    feat = add_features(d)
    feat["target"] = (feat["close"].shift(-1) > feat["close"]).astype(int)
    feat = feat.dropna()
    feat["ticker"] = t
    processed.append(feat)

big = pd.concat(processed).sort_index()
print(f"\nPooled dataset: {len(big)} rows across {big['ticker'].nunique()} tickers")

ALL_FEATURES = ["ret_1","ret_5","ret_20","ret_60","rsi_14","bb_pos","vol_z","vol_20","above_200","above_50"]

train_df = big[big.index <= TRAIN_END]
val_df   = big[(big.index > TRAIN_END) & (big.index <= VAL_END)]
test_df  = big[big.index > VAL_END]
combined = pd.concat([train_df, val_df])
print(f"Train {len(train_df)} | Val {len(val_df)} | Test {len(test_df)} rows")

# ----- GA MACHINERY -----
def random_individual():
    return {
        "threshold": round(random.uniform(0.50, 0.65), 3),
        "max_depth": random.choice([3, 4, 5, 6, 8]),
        "n_estimators": random.choice([100, 200, 300]),
        "learning_rate": random.choice([0.03, 0.05, 0.1]),
        "regime_filter": random.choice([True, False]),
        "features": tuple(f for f in ALL_FEATURES if random.random() > 0.4),
    }

def make_model(ind, seed):
    kwargs = dict(
        n_estimators=ind["n_estimators"], max_depth=ind["max_depth"],
        learning_rate=ind["learning_rate"], subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", verbosity=0, random_state=seed,
        tree_method="hist",
    )
    if USE_GPU:
        kwargs["device"] = "cuda"
    return XGBClassifier(**kwargs)

def backtest_pooled(train, eval_df, ind, seed):
    """Train one model on pooled train data, evaluate per-ticker on eval data,
    average the per-ticker Sharpes (equal-weighted portfolio)."""
    feats = list(ind["features"])
    if len(feats) < 2:
        return -999

    model = make_model(ind, seed)
    model.fit(train[feats], train["target"])

    # Predict for whole eval set in one shot (GPU-friendly)
    eval_df = eval_df.copy()
    eval_df["proba"] = model.predict_proba(eval_df[feats])[:, 1]
    eval_df["pred"] = (eval_df["proba"] > ind["threshold"]).astype(int)

    if ind["regime_filter"]:
        regime = (eval_df["close"] < eval_df["sma_200"]).astype(int)
        eval_df["position"] = eval_df["pred"] * regime
    else:
        eval_df["position"] = eval_df["pred"]

    # Compute per-ticker returns, then average
    sharpes = []
    for t, group in eval_df.groupby("ticker"):
        g = group.sort_index().copy()
        g["next_ret"] = g["close"].pct_change().shift(-1)
        g["trade"] = g["position"].diff().abs().fillna(0)
        g["strat_ret"] = g["position"] * g["next_ret"] - g["trade"] * COST_PER_TRADE
        g = g.dropna()
        if len(g) < 50: continue
        r = g["strat_ret"]
        ann_ret = (1 + r.mean())**252 - 1
        ann_vol = r.std() * np.sqrt(252)
        if ann_vol > 0:
            sharpes.append(ann_ret / ann_vol)
    return np.mean(sharpes) if sharpes else 0

def fitness(ind, train, eval_df):
    return np.mean([backtest_pooled(train, eval_df, ind, seed=s) for s in range(SEEDS_PER_EVAL)])

def crossover(p1, p2):
    child = {}
    for key in p1:
        if key == "features":
            cf = list(set(p1["features"]) | set(p2["features"]))
            child["features"] = tuple(f for f in cf if random.random() > 0.5)
            if len(child["features"]) < 2: child["features"] = p1["features"]
        else:
            child[key] = p1[key] if random.random() < 0.5 else p2[key]
    return child

def mutate(ind):
    new = dict(ind)
    if random.random() < MUTATION_RATE:
        new["threshold"] = round(np.clip(ind["threshold"] + random.uniform(-0.03, 0.03), 0.50, 0.70), 3)
    if random.random() < MUTATION_RATE:
        new["max_depth"] = random.choice([3,4,5,6,8])
    if random.random() < MUTATION_RATE:
        new["n_estimators"] = random.choice([100,200,300])
    if random.random() < MUTATION_RATE:
        new["learning_rate"] = random.choice([0.03,0.05,0.1])
    if random.random() < MUTATION_RATE:
        new["regime_filter"] = not ind["regime_filter"]
    if random.random() < MUTATION_RATE:
        feats = list(new["features"])
        if random.random() < 0.5 and len(feats) > 2:
            feats.remove(random.choice(feats))
        else:
            cands = [f for f in ALL_FEATURES if f not in feats]
            if cands: feats.append(random.choice(cands))
        new["features"] = tuple(feats)
    return new

# ----- RUN GA -----
random.seed(42); np.random.seed(42)
device_str = "GPU (cuda)" if USE_GPU else "CPU"
print(f"\nRunning GA on {device_str}: pop={POP_SIZE}, gens={N_GENS}, seeds={SEEDS_PER_EVAL}")
print(f"Each fitness eval trains on {len(train_df)} pooled rows. Total: ~{POP_SIZE*N_GENS*SEEDS_PER_EVAL} backtests\n")

t0 = time.time()
population = [random_individual() for _ in range(POP_SIZE)]
n_elite = max(2, int(POP_SIZE * ELITE_FRAC))
best_per_gen = []

for gen in range(N_GENS):
    gen_t0 = time.time()
    scored = [(ind, fitness(ind, train_df, val_df)) for ind in population]
    scored.sort(key=lambda x: x[1], reverse=True)
    best_ind, best_fit = scored[0]
    best_per_gen.append(best_fit)
    print(f"  Gen {gen+1:2d}: best Sharpe = {best_fit:5.2f}  | "
          f"avg = {np.mean([s for _,s in scored]):5.2f}  | "
          f"thr={best_ind['threshold']} d={best_ind['max_depth']} "
          f"reg={best_ind['regime_filter']} feat={len(best_ind['features'])}  "
          f"({time.time()-gen_t0:.1f}s)")
    elites = [ind for ind, _ in scored[:n_elite]]
    new_pop = list(elites)
    while len(new_pop) < POP_SIZE:
        p1, p2 = random.sample(elites, 2)
        new_pop.append(mutate(crossover(p1, p2)))
    population = new_pop

champion = scored[0][0]
champion_val = scored[0][1]
print(f"\n=== CHAMPION (took {time.time()-t0:.0f}s total) ===")
for k, v in champion.items():
    print(f"  {k}: {v}")

# ----- TEST EVAL -----
print(f"\n=== TEST: champion on held-out 2023-2024 across all {big['ticker'].nunique()} tickers ===")
test_sharpes = [backtest_pooled(combined, test_df, champion, seed=s) for s in range(5)]
test_sh = np.mean(test_sharpes)

# Buy & hold baseline (equal-weight portfolio)
bh_sharpes = []
for t, group in test_df.groupby("ticker"):
    r = group.sort_index()["close"].pct_change().dropna()
    if len(r) < 50: continue
    ar = (1+r.mean())**252 - 1
    av = r.std() * np.sqrt(252)
    if av > 0: bh_sharpes.append(ar/av)
bh_sh = np.mean(bh_sharpes)

gap = champion_val - test_sh
print(f"Validation Sharpe: {champion_val:+.2f}")
print(f"Test Sharpe:       {test_sh:+.2f}")
print(f"Buy & Hold (EW):   {bh_sh:+.2f}")
print(f"Overfitting gap:   {gap:+.2f}")
if gap > 1.0:    print(">>> Severe overfitting.")
elif gap > 0.5:  print(">>> Significant overfitting.")
elif gap > 0.2:  print(">>> Mild overfitting. Some signal possible.")
else:            print(">>> Generalized well!")

# ----- PLOT -----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.plot(best_per_gen, marker="o")
ax1.set_xlabel("Generation"); ax1.set_ylabel("Best validation Sharpe")
ax1.set_title("Evolution progress (validation, pooled across tickers)")
ax1.grid(alpha=0.3)

# Per-ticker test sharpe with champion
per_tkr = []
test_with_pred = test_df.copy()
model = make_model(champion, seed=0)
model.fit(combined[list(champion["features"])], combined["target"])
test_with_pred["proba"] = model.predict_proba(test_with_pred[list(champion["features"])])[:,1]
test_with_pred["pred"] = (test_with_pred["proba"] > champion["threshold"]).astype(int)
if champion["regime_filter"]:
    reg = (test_with_pred["close"] < test_with_pred["sma_200"]).astype(int)
    test_with_pred["position"] = test_with_pred["pred"] * reg
else:
    test_with_pred["position"] = test_with_pred["pred"]
for t, g in test_with_pred.groupby("ticker"):
    g = g.sort_index().copy()
    g["nr"] = g["close"].pct_change().shift(-1)
    g["tr"] = g["position"].diff().abs().fillna(0)
    g["sr"] = g["position"]*g["nr"] - g["tr"]*COST_PER_TRADE
    g = g.dropna()
    if len(g) < 50: continue
    ar = (1+g["sr"].mean())**252-1
    av = g["sr"].std()*np.sqrt(252)
    if av > 0: per_tkr.append((t, ar/av))

per_tkr.sort(key=lambda x: x[1])
names = [p[0].replace(".NS","") for p in per_tkr]
vals  = [p[1] for p in per_tkr]
colors = ["coral" if v < 0 else "steelblue" for v in vals]
ax2.barh(names, vals, color=colors)
ax2.axvline(0, color="black", linewidth=0.5)
ax2.set_xlabel("Test Sharpe ratio")
ax2.set_title("Champion strategy: per-ticker test Sharpe")
ax2.grid(alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig("multi_ticker_ga.png", dpi=110)
print("\nSaved plot to multi_ticker_ga.png")
