"""
The serious test: walk-forward across many years + cross-sectional ranking.

Two big upgrades over the previous crypto GA:

1. WALK-FORWARD across ~6 years of distinct market regimes.
   For each test year, train on all prior years, validate on the year before
   that, evolve a strategy, then test out-of-sample. This gives us 6 independent
   tests instead of 1.

2. CROSS-SECTIONAL ranking instead of absolute prediction.
   Don't predict "will BTC go up?" — instead predict "of these N cryptos,
   which K will OUTPERFORM the others tomorrow?"
   Long the top K, (optionally) short the bottom K. This neutralizes the
   "everything pumped" effect from 2024.

Why this is more honest:
- Cross-sectional removes market beta from results. If everything goes up 50%,
  going long top-half vs bottom-half should show ZERO edge unless there's
  real skill at picking winners.
- Walk-forward across regimes shows whether the strategy works in bear
  markets, mania, recoveries — not just one cherry-picked year.

Earliest data: ETH starts 2017-11, BTC starts 2014-09. We use 2018+ to ensure
all majors have data.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
import matplotlib.pyplot as plt
import random
import time

# ----- CONFIG -----
# Stick to cryptos with data back to ~2018 for fair walk-forward
CRYPTOS = [
    "BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "ADA-USD",
    "DOGE-USD", "LTC-USD", "LINK-USD", "XLM-USD", "ETC-USD",
]

START = "2017-01-01"
END   = "2025-01-01"
COST_PER_TRADE = 0.0010

# Walk-forward years to test
TEST_YEARS = [2019, 2020, 2021, 2022, 2023, 2024]
# For each test year:
#   train = all data through year-2
#   val   = year-1
#   test  = test_year

# Cross-sectional params
TOP_K = 3      # long the top 3 ranked cryptos each day
BOTTOM_K = 3   # short the bottom 3 (set to 0 for long-only)

# GA params (smaller than before since we run it 6 times)
POP_SIZE = 15
N_GENS = 12
ELITE_FRAC = 0.25
MUTATION_RATE = 0.3
SEEDS_PER_EVAL = 2
COMPLEXITY_PENALTY = 0.02
USE_GPU = True

# ----- DOWNLOAD -----
print(f"Downloading {len(CRYPTOS)} cryptocurrencies (2017+)...")
all_data = {}
for c in CRYPTOS:
    d = yf.download(c, start=START, end=END, auto_adjust=True, progress=False)
    if len(d) < 500: continue
    d.columns = [col[0].lower() if isinstance(col, tuple) else col.lower() for col in d.columns]
    all_data[c] = d[["open","high","low","close","volume"]].dropna()
    print(f"  {c}: {len(all_data[c])} rows  ({all_data[c].index.min().date()} to {all_data[c].index.max().date()})")

# ----- FEATURES -----
def add_features(df):
    out = df.copy()
    out["ret_1"] = out["close"].pct_change(1)
    out["ret_3"] = out["close"].pct_change(3)
    out["ret_7"] = out["close"].pct_change(7)
    out["ret_14"] = out["close"].pct_change(14)
    out["ret_30"] = out["close"].pct_change(30)
    delta = out["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    out["rsi_14"] = 100 - 100 / (1 + rs)
    ma20 = out["close"].rolling(20).mean()
    sd20 = out["close"].rolling(20).std()
    out["bb_pos"] = (out["close"] - (ma20 - 2*sd20)) / (4*sd20 + 1e-9)
    vmean = out["volume"].rolling(20).mean()
    vstd = out["volume"].rolling(20).std()
    out["vol_z"] = (out["volume"] - vmean) / (vstd + 1e-9)
    out["vol_7"] = out["ret_1"].rolling(7).std()
    out["vol_30"] = out["ret_1"].rolling(30).std()
    out["vol_ratio"] = out["vol_7"] / (out["vol_30"] + 1e-9)
    out["dd_30"] = out["close"] / out["close"].rolling(30).max() - 1
    return out

# Build per-day cross-sectional features
# Each row will have BOTH absolute features (per-asset) AND cross-sectional features
# Cross-sectional features rank each asset relative to others on the same day
processed = []
for t, d in all_data.items():
    feat = add_features(d)
    # Target = NEXT-DAY return (we'll rank cross-sectionally later)
    feat["next_ret"] = feat["close"].pct_change().shift(-1)
    feat = feat.dropna()
    feat["ticker"] = t
    processed.append(feat)

big = pd.concat(processed).sort_index()

# Cross-sectional rank features: for each date, where does this asset rank?
# This adds "relative" info on top of absolute features.
def add_xsec_ranks(df):
    df = df.copy()
    for col in ["ret_1","ret_7","ret_30","rsi_14","vol_30","dd_30"]:
        df[f"{col}_rank"] = df.groupby(df.index)[col].rank(pct=True)
    return df

big = add_xsec_ranks(big)

# Cross-sectional TARGET: is this asset's next-day return in the top half today?
big["target_xsec"] = big.groupby(big.index)["next_ret"].rank(pct=True)
big["target_xsec_binary"] = (big["target_xsec"] > 0.5).astype(int)
big = big.dropna()

print(f"\nPooled dataset: {len(big)} rows across {big['ticker'].nunique()} cryptos")
print(f"Date range: {big.index.min().date()} to {big.index.max().date()}")

ALL_FEATURES = [
    "ret_1","ret_3","ret_7","ret_14","ret_30",
    "rsi_14","bb_pos","vol_z","vol_7","vol_30","vol_ratio","dd_30",
    "ret_1_rank","ret_7_rank","ret_30_rank","rsi_14_rank","vol_30_rank","dd_30_rank",
]

# ----- GA + BACKTEST MACHINERY -----
def random_individual():
    return {
        "max_depth": random.choice([3,4,5,6]),
        "n_estimators": random.choice([100,200,300]),
        "learning_rate": random.choice([0.03,0.05,0.1]),
        "features": tuple(f for f in ALL_FEATURES if random.random() > 0.5),
    }

def make_model(ind, seed):
    kwargs = dict(
        n_estimators=ind["n_estimators"], max_depth=ind["max_depth"],
        learning_rate=ind["learning_rate"], subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", verbosity=0, random_state=seed,
        tree_method="hist",
    )
    if USE_GPU: kwargs["device"] = "cuda"
    return XGBClassifier(**kwargs)

def backtest_xsec(train, eval_df, ind, seed, top_k=TOP_K, bottom_k=BOTTOM_K):
    """Cross-sectional backtest: rank assets daily, long top K, short bottom K."""
    feats = list(ind["features"])
    if len(feats) < 2: return -999

    model = make_model(ind, seed)
    model.fit(train[feats], train["target_xsec_binary"])

    eval_df = eval_df.copy()
    eval_df["proba"] = model.predict_proba(eval_df[feats])[:, 1]

    # Per day, rank assets by predicted probability
    eval_df["rank"] = eval_df.groupby(eval_df.index)["proba"].rank(ascending=False, method="first")
    n_assets = eval_df.groupby(eval_df.index).size()
    eval_df["n_today"] = eval_df.index.map(n_assets)

    # Position: +1 if in top K, -1 if in bottom K, 0 otherwise
    eval_df["position"] = 0
    eval_df.loc[eval_df["rank"] <= top_k, "position"] = 1
    if bottom_k > 0:
        eval_df.loc[eval_df["rank"] > eval_df["n_today"] - bottom_k, "position"] = -1

    # Per-day portfolio return: average of (position * next_ret) across all positioned assets
    # Cost: assume full turnover each day for simplicity (slight overestimate)
    eval_df = eval_df.sort_index()
    portfolio_returns = []
    prev_positions = {}
    for date, day in eval_df.groupby(eval_df.index):
        active = day[day["position"] != 0]
        if len(active) == 0:
            portfolio_returns.append(0); continue
        # Compute weighted return
        # Long side and short side equal-weighted within their groups
        long_assets = active[active["position"] == 1]
        short_assets = active[active["position"] == -1]
        long_ret = long_assets["next_ret"].mean() if len(long_assets) > 0 else 0
        short_ret = -short_assets["next_ret"].mean() if len(short_assets) > 0 else 0
        if bottom_k > 0:
            day_ret = 0.5 * long_ret + 0.5 * short_ret
        else:
            day_ret = long_ret
        # Cost: count position changes
        cur_positions = dict(zip(active["ticker"], active["position"]))
        changes = 0
        for tk in set(prev_positions) | set(cur_positions):
            if prev_positions.get(tk, 0) != cur_positions.get(tk, 0):
                changes += 1
        cost = changes * COST_PER_TRADE / max(top_k + bottom_k, 1)
        portfolio_returns.append(day_ret - cost)
        prev_positions = cur_positions

    r = pd.Series(portfolio_returns).dropna()
    if len(r) < 30 or r.std() == 0: return 0
    ann_ret = (1+r.mean())**365 - 1
    ann_vol = r.std() * np.sqrt(365)
    return ann_ret / ann_vol if ann_vol > 0 else 0

def fitness(ind, train, eval_df):
    raw = np.mean([backtest_xsec(train, eval_df, ind, seed=s) for s in range(SEEDS_PER_EVAL)])
    return raw - COMPLEXITY_PENALTY * len(ind["features"])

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
    if random.random() < MUTATION_RATE: new["max_depth"] = random.choice([3,4,5,6])
    if random.random() < MUTATION_RATE: new["n_estimators"] = random.choice([100,200,300])
    if random.random() < MUTATION_RATE: new["learning_rate"] = random.choice([0.03,0.05,0.1])
    if random.random() < MUTATION_RATE:
        feats = list(new["features"])
        if random.random() < 0.5 and len(feats) > 2:
            feats.remove(random.choice(feats))
        else:
            cands = [f for f in ALL_FEATURES if f not in feats]
            if cands: feats.append(random.choice(cands))
        new["features"] = tuple(feats)
    return new

def run_ga(train, val):
    pop = [random_individual() for _ in range(POP_SIZE)]
    n_elite = max(2, int(POP_SIZE * ELITE_FRAC))
    for _ in range(N_GENS):
        scored = [(ind, fitness(ind, train, val)) for ind in pop]
        scored.sort(key=lambda x: x[1], reverse=True)
        elites = [ind for ind, _ in scored[:n_elite]]
        new_pop = list(elites)
        while len(new_pop) < POP_SIZE:
            p1, p2 = random.sample(elites, 2)
            new_pop.append(mutate(crossover(p1, p2)))
        pop = new_pop
    return scored[0][0], scored[0][1]

# ----- WALK-FORWARD ACROSS YEARS -----
results = []
print(f"\n{'='*70}")
print(f"WALK-FORWARD: long top {TOP_K}, short bottom {BOTTOM_K} cross-sectionally")
print(f"{'='*70}\n")

for test_year in TEST_YEARS:
    val_year = test_year - 1
    train_end = pd.Timestamp(f"{val_year-1}-12-31")
    val_start = pd.Timestamp(f"{val_year}-01-01")
    val_end = pd.Timestamp(f"{val_year}-12-31")
    test_start = pd.Timestamp(f"{test_year}-01-01")
    test_end = pd.Timestamp(f"{test_year}-12-31")

    train = big[big.index <= train_end]
    val = big[(big.index >= val_start) & (big.index <= val_end)]
    test = big[(big.index >= test_start) & (big.index <= test_end)]

    if len(train) < 1000 or len(val) < 100 or len(test) < 100:
        print(f"Test year {test_year}: insufficient data, skipping")
        continue

    print(f"--- Test year {test_year} (train: {train.index.min().date()} -> {train_end.date()}, "
          f"val: {val_year}, test: {test_year}) ---")
    random.seed(42); np.random.seed(42)
    t0 = time.time()
    champion, val_fit = run_ga(train, val)
    val_sharpe = val_fit + COMPLEXITY_PENALTY * len(champion["features"])

    # Test on out-of-sample: retrain on train+val combined for final fit
    combined = pd.concat([train, val])
    test_sharpes = [backtest_xsec(combined, test, champion, seed=s) for s in range(3)]
    test_sh = np.mean(test_sharpes)

    # Buy & hold baseline (equal-weight all cryptos for the year)
    bh_returns = test.groupby(test.index)["next_ret"].mean()
    bh_ret = (1 + bh_returns.mean())**365 - 1
    bh_vol = bh_returns.std() * np.sqrt(365)
    bh_sharpe = bh_ret / bh_vol if bh_vol > 0 else 0

    print(f"  Val Sharpe: {val_sharpe:+.2f}  | Test Sharpe: {test_sh:+.2f}  | "
          f"BH Sharpe: {bh_sharpe:+.2f}  | took {time.time()-t0:.0f}s")
    print(f"  Champion features ({len(champion['features'])}): {champion['features']}")
    results.append({
        "year": test_year, "val_sharpe": val_sharpe, "test_sharpe": test_sh,
        "bh_sharpe": bh_sharpe, "n_features": len(champion["features"]),
        "features": champion["features"],
    })
    print()

# ----- SUMMARY -----
df_res = pd.DataFrame(results)
print("="*70)
print("WALK-FORWARD SUMMARY")
print("="*70)
print(df_res[["year","val_sharpe","test_sharpe","bh_sharpe","n_features"]].to_string(index=False))
print(f"\nMean test Sharpe across {len(df_res)} years: {df_res['test_sharpe'].mean():+.2f}")
print(f"Mean BH Sharpe across {len(df_res)} years:   {df_res['bh_sharpe'].mean():+.2f}")
print(f"Years with positive test Sharpe: {(df_res['test_sharpe']>0).sum()}/{len(df_res)}")
print(f"Years where strategy beat buy & hold: {(df_res['test_sharpe']>df_res['bh_sharpe']).sum()}/{len(df_res)}")
print(f"Mean overfitting gap: {(df_res['val_sharpe']-df_res['test_sharpe']).mean():+.2f}")

# Honest verdict
mean_test = df_res["test_sharpe"].mean()
worst_test = df_res["test_sharpe"].min()
beat_bh_pct = (df_res["test_sharpe"] > df_res["bh_sharpe"]).mean()
print("\n--- HONEST VERDICT ---")
if mean_test > 0.5 and worst_test > -0.3 and beat_bh_pct > 0.5:
    print(">>> Possibly real edge — robust across regimes and beats BH most years.")
elif mean_test > 0 and worst_test > -0.5:
    print(">>> Weak positive signal. Strategy makes money on average but doesn't beat buy & hold reliably.")
elif mean_test > 0:
    print(">>> Marginal. Average is positive but with severe drawdown years.")
else:
    print(">>> No edge. Average is negative or zero across regimes.")

# ----- PLOTS -----
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

x = np.arange(len(df_res))
width = 0.25
axes[0].bar(x - width, df_res["val_sharpe"], width, label="Validation", color="lightblue")
axes[0].bar(x, df_res["test_sharpe"], width, label="Test (OOS)", color="steelblue")
axes[0].bar(x + width, df_res["bh_sharpe"], width, label="Buy & Hold", color="orange")
axes[0].axhline(0, color="black", linewidth=0.5)
axes[0].set_xticks(x); axes[0].set_xticklabels(df_res["year"])
axes[0].set_ylabel("Sharpe ratio")
axes[0].set_title(f"Walk-forward: cross-sectional long-{TOP_K}/short-{BOTTOM_K}")
axes[0].legend(); axes[0].grid(alpha=0.3, axis="y")

# Cumulative test returns concatenated
axes[1].plot(df_res["year"], df_res["test_sharpe"].cumsum(), marker="o",
             label="Strategy cumulative Sharpe", color="steelblue", linewidth=2)
axes[1].plot(df_res["year"], df_res["bh_sharpe"].cumsum(), marker="s",
             label="BH cumulative Sharpe", color="orange", linewidth=2)
axes[1].axhline(0, color="black", linewidth=0.5)
axes[1].set_xlabel("Year"); axes[1].set_ylabel("Cumulative Sharpe")
axes[1].set_title("Strategy vs BH — cumulative across years")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("walkforward_xsec.png", dpi=110)
print("\nSaved plot to walkforward_xsec.png")
