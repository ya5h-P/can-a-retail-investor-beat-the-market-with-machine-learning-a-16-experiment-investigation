"""
Crypto multi-asset GA — applying everything we've learned.

Optimizations vs the equity version:
- Daily data on top liquid cryptos (24/7 trading = more data per year)
- Cross-sectional pooling across multiple assets
- GPU-accelerated XGBoost
- Train/Val/Test split with held-out evaluation
- Complexity penalty in fitness (prefer simpler genomes)
- Per-asset test breakdown
- Realistic crypto trading costs (10 bps is typical for major exchanges)

The hypothesis: crypto markets, being less efficient than equities, may have
exploitable daily patterns that survive proper validation.

We won't know until we run it.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import random
import time

# ----- CONFIG -----
# Major cryptos with long histories on yfinance
CRYPTOS = [
    "BTC-USD",   # Bitcoin
    "ETH-USD",   # Ethereum
    "BNB-USD",   # Binance Coin
    "SOL-USD",   # Solana (shorter history but still useful)
    "XRP-USD",   # Ripple
    "ADA-USD",   # Cardano
    "DOGE-USD",  # Dogecoin
    "AVAX-USD",  # Avalanche
    "DOT-USD",   # Polkadot
    "LINK-USD",  # Chainlink
    "MATIC-USD", # Polygon
    "LTC-USD",   # Litecoin
]

START = "2019-01-01"
END   = "2025-01-01"
COST_PER_TRADE = 0.0010  # 10 bps; realistic for major exchanges (Binance/Coinbase Advanced)

TRAIN_END = "2022-12-31"
VAL_END   = "2023-12-31"
# TEST = 2024 (full year out-of-sample)

# GA params
POP_SIZE = 25
N_GENS = 20
ELITE_FRAC = 0.25
MUTATION_RATE = 0.3
SEEDS_PER_EVAL = 3
COMPLEXITY_PENALTY = 0.02   # subtract this * num_features from Sharpe — encourages simplicity

USE_GPU = True

# ----- DOWNLOAD -----
print(f"Downloading {len(CRYPTOS)} cryptocurrencies...")
all_data = {}
for c in CRYPTOS:
    try:
        d = yf.download(c, start=START, end=END, auto_adjust=True, progress=False)
        if len(d) < 500:
            print(f"  {c}: skipped ({len(d)} rows)")
            continue
        d.columns = [col[0].lower() if isinstance(col, tuple) else col.lower() for col in d.columns]
        all_data[c] = d[["open","high","low","close","volume"]].dropna()
        print(f"  {c}: {len(all_data[c])} rows")
    except Exception as e:
        print(f"  {c}: error {e}")

# ----- FEATURE ENGINEERING -----
def add_features(df):
    out = df.copy()
    out["ret_1"]   = out["close"].pct_change(1)
    out["ret_3"]   = out["close"].pct_change(3)
    out["ret_7"]   = out["close"].pct_change(7)
    out["ret_14"]  = out["close"].pct_change(14)
    out["ret_30"]  = out["close"].pct_change(30)

    # RSI 14
    delta = out["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    out["rsi_14"] = 100 - 100 / (1 + rs)

    # Bollinger position
    ma20 = out["close"].rolling(20).mean()
    sd20 = out["close"].rolling(20).std()
    out["bb_pos"] = (out["close"] - (ma20 - 2*sd20)) / (4*sd20 + 1e-9)

    # Volume features
    vmean = out["volume"].rolling(20).mean()
    vstd  = out["volume"].rolling(20).std()
    out["vol_z"] = (out["volume"] - vmean) / (vstd + 1e-9)

    # Realized volatility at 7 and 30 days
    out["vol_7"]  = out["ret_1"].rolling(7).std()
    out["vol_30"] = out["ret_1"].rolling(30).std()

    # Volatility regime: is current vol high relative to recent?
    out["vol_ratio"] = out["vol_7"] / (out["vol_30"] + 1e-9)

    # Trend regime
    out["sma_50"]  = out["close"].rolling(50).mean()
    out["sma_200"] = out["close"].rolling(200).mean()
    out["above_50"]  = (out["close"] > out["sma_50"]).astype(int)
    out["above_200"] = (out["close"] > out["sma_200"]).astype(int)

    # Distance from recent high (drawdown)
    out["dd_30"] = out["close"] / out["close"].rolling(30).max() - 1

    return out

processed = []
for t, d in all_data.items():
    feat = add_features(d)
    feat["target"] = (feat["close"].shift(-1) > feat["close"]).astype(int)
    feat = feat.dropna()
    feat["ticker"] = t
    processed.append(feat)

big = pd.concat(processed).sort_index()
print(f"\nPooled dataset: {len(big)} rows across {big['ticker'].nunique()} cryptos")

ALL_FEATURES = [
    "ret_1","ret_3","ret_7","ret_14","ret_30",
    "rsi_14","bb_pos","vol_z",
    "vol_7","vol_30","vol_ratio",
    "above_50","above_200","dd_30",
]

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
        "regime_filter": random.choice(["none", "above_200", "below_200"]),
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
    feats = list(ind["features"])
    if len(feats) < 2:
        return -999

    model = make_model(ind, seed)
    model.fit(train[feats], train["target"])

    eval_df = eval_df.copy()
    eval_df["proba"] = model.predict_proba(eval_df[feats])[:, 1]
    eval_df["pred"] = (eval_df["proba"] > ind["threshold"]).astype(int)

    if ind["regime_filter"] == "above_200":
        eval_df["position"] = eval_df["pred"] * (eval_df["close"] > eval_df["sma_200"]).astype(int)
    elif ind["regime_filter"] == "below_200":
        eval_df["position"] = eval_df["pred"] * (eval_df["close"] < eval_df["sma_200"]).astype(int)
    else:
        eval_df["position"] = eval_df["pred"]

    sharpes = []
    for t, group in eval_df.groupby("ticker"):
        g = group.sort_index().copy()
        g["next_ret"] = g["close"].pct_change().shift(-1)
        g["trade"] = g["position"].diff().abs().fillna(0)
        g["strat_ret"] = g["position"] * g["next_ret"] - g["trade"] * COST_PER_TRADE
        g = g.dropna()
        if len(g) < 50: continue
        r = g["strat_ret"]
        ann_ret = (1 + r.mean())**365 - 1   # 365 days/yr for crypto
        ann_vol = r.std() * np.sqrt(365)
        if ann_vol > 0:
            sharpes.append(ann_ret / ann_vol)
    return np.mean(sharpes) if sharpes else 0

def fitness(ind, train, eval_df):
    """Sharpe averaged over seeds, MINUS a complexity penalty for # features."""
    raw = np.mean([backtest_pooled(train, eval_df, ind, seed=s) for s in range(SEEDS_PER_EVAL)])
    return raw - COMPLEXITY_PENALTY * len(ind["features"])

def crossover(p1, p2):
    child = {}
    for key in p1:
        if key == "features":
            cf = list(set(p1["features"]) | set(p2["features"]))
            child["features"] = tuple(f for f in cf if random.random() > 0.5)
            if len(child["features"]) < 2:
                child["features"] = p1["features"]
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
        new["regime_filter"] = random.choice(["none","above_200","below_200"])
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
print(f"\nGA on {'GPU' if USE_GPU else 'CPU'}: pop={POP_SIZE}, gens={N_GENS}, seeds={SEEDS_PER_EVAL}")
print(f"Complexity penalty: {COMPLEXITY_PENALTY} per feature\n")

t0 = time.time()
population = [random_individual() for _ in range(POP_SIZE)]
n_elite = max(2, int(POP_SIZE * ELITE_FRAC))
best_per_gen, best_raw_per_gen = [], []

for gen in range(N_GENS):
    gen_t0 = time.time()
    scored = [(ind, fitness(ind, train_df, val_df)) for ind in population]
    scored.sort(key=lambda x: x[1], reverse=True)
    best_ind, best_fit = scored[0]
    raw_sharpe = best_fit + COMPLEXITY_PENALTY * len(best_ind["features"])
    best_per_gen.append(best_fit)
    best_raw_per_gen.append(raw_sharpe)
    print(f"  Gen {gen+1:2d}: fit = {best_fit:5.2f}  (raw Sharpe {raw_sharpe:5.2f})  | "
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
champion_val_fit = scored[0][1]
champion_val_sharpe = champion_val_fit + COMPLEXITY_PENALTY * len(champion["features"])
print(f"\n=== CHAMPION (took {time.time()-t0:.0f}s) ===")
for k, v in champion.items():
    print(f"  {k}: {v}")
print(f"  Validation Sharpe (raw): {champion_val_sharpe:+.2f}")

# ----- TEST EVAL -----
print(f"\n=== TEST: champion on 2024 across all {big['ticker'].nunique()} cryptos ===")
test_sharpes = [backtest_pooled(combined, test_df, champion, seed=s) for s in range(5)]
test_sh = np.mean(test_sharpes)

# Buy & hold baseline (equal-weight portfolio of all cryptos)
bh_sharpes = []
for t, group in test_df.groupby("ticker"):
    r = group.sort_index()["close"].pct_change().dropna()
    if len(r) < 50: continue
    ar = (1+r.mean())**365 - 1
    av = r.std() * np.sqrt(365)
    if av > 0: bh_sharpes.append(ar/av)
bh_sh = np.mean(bh_sharpes)

gap = champion_val_sharpe - test_sh
print(f"Validation Sharpe: {champion_val_sharpe:+.2f}")
print(f"Test Sharpe:       {test_sh:+.2f}")
print(f"Buy & Hold (EW):   {bh_sh:+.2f}")
print(f"Overfitting gap:   {gap:+.2f}")
if gap > 1.0:    print(">>> Severe overfitting.")
elif gap > 0.5:  print(">>> Significant overfitting.")
elif gap > 0.2:  print(">>> Mild overfitting.")
else:            print(">>> Generalized well!")

if test_sh > 0.3:
    print("\n*** Positive test Sharpe! Possibly a real edge — verify with more periods. ***")

# ----- PER-CRYPTO BREAKDOWN -----
test_with_pred = test_df.copy()
model = make_model(champion, seed=0)
model.fit(combined[list(champion["features"])], combined["target"])
test_with_pred["proba"] = model.predict_proba(test_with_pred[list(champion["features"])])[:,1]
test_with_pred["pred"] = (test_with_pred["proba"] > champion["threshold"]).astype(int)
if champion["regime_filter"] == "above_200":
    test_with_pred["position"] = test_with_pred["pred"] * (test_with_pred["close"] > test_with_pred["sma_200"]).astype(int)
elif champion["regime_filter"] == "below_200":
    test_with_pred["position"] = test_with_pred["pred"] * (test_with_pred["close"] < test_with_pred["sma_200"]).astype(int)
else:
    test_with_pred["position"] = test_with_pred["pred"]

per_tkr = []
for t, g in test_with_pred.groupby("ticker"):
    g = g.sort_index().copy()
    g["nr"] = g["close"].pct_change().shift(-1)
    g["tr"] = g["position"].diff().abs().fillna(0)
    g["sr"] = g["position"]*g["nr"] - g["tr"]*COST_PER_TRADE
    g = g.dropna()
    if len(g) < 50: continue
    ar = (1+g["sr"].mean())**365 - 1
    av = g["sr"].std()*np.sqrt(365)
    bh_r = g["nr"].dropna()
    bh_ar = (1+bh_r.mean())**365 - 1
    bh_av = bh_r.std()*np.sqrt(365)
    per_tkr.append({
        "ticker": t.replace("-USD",""),
        "strat_sharpe": ar/av if av>0 else 0,
        "bh_sharpe": bh_ar/bh_av if bh_av>0 else 0,
    })

per_tkr_df = pd.DataFrame(per_tkr).sort_values("strat_sharpe")
print("\n--- Per-crypto test results ---")
print(per_tkr_df.to_string(index=False))

# ----- PLOTS -----
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(best_raw_per_gen, marker="o", label="Best raw Sharpe", color="steelblue")
axes[0].plot(best_per_gen, marker="s", label="Best fitness (penalized)", color="coral", alpha=0.7)
axes[0].set_xlabel("Generation")
axes[0].set_ylabel("Score")
axes[0].set_title("Evolution progress")
axes[0].legend(); axes[0].grid(alpha=0.3)

x = np.arange(len(per_tkr_df))
width = 0.4
axes[1].barh(x - width/2, per_tkr_df["strat_sharpe"], width, color="steelblue", label="Strategy")
axes[1].barh(x + width/2, per_tkr_df["bh_sharpe"], width, color="orange", label="Buy & Hold")
axes[1].set_yticks(x); axes[1].set_yticklabels(per_tkr_df["ticker"])
axes[1].axvline(0, color="black", linewidth=0.5)
axes[1].set_xlabel("Test Sharpe ratio")
axes[1].set_title("Per-crypto: strategy vs buy & hold (2024)")
axes[1].legend(); axes[1].grid(alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig("crypto_ga.png", dpi=110)
print("\nSaved plot to crypto_ga.png")
