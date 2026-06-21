"""
Genetic algorithm for evolving trading strategies.

The "individual" = a set of strategy parameters (genes).
Fitness = validation Sharpe ratio (averaged over a few seeds).
Selection = top 25% breed, rest die.
Crossover = child gets random mix of parents' genes.
Mutation = small random tweak to genes.

CRITICAL DISCIPLINE:
- Evolution happens on VALIDATION data only
- Final winner tested ONCE on TEST data we never touched
- Watch the val-vs-test gap. It will probably be large. That's the lesson.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import random

# ----- CONFIG -----
TICKER = "BTC-USD"
START = "2013-01-01"
END   = "2025-01-01"
COST_PER_TRADE = 0.0010

TRAIN_END = "2019-12-31"
VAL_END   = "2022-12-31"

# GA params
POP_SIZE     = 20      # individuals per generation
N_GENS       = 15      # number of generations
ELITE_FRAC   = 0.25    # top 25% survive and breed
MUTATION_RATE = 0.3    # 30% chance each gene mutates in offspring
SEEDS_PER_EVAL = 3     # average over N seeds for stable fitness

# ----- DATA + FEATURES -----
print(f"Downloading {TICKER}...")
df = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
df = df[["open", "high", "low", "close", "volume"]].dropna()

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

df = add_features(df)
df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)
df = df.dropna()

ALL_FEATURES = ["ret_1","ret_5","ret_20","ret_60","rsi_14","bb_pos","vol_z","vol_20","above_200","above_50"]

train_df = df[df.index <= TRAIN_END]
val_df   = df[(df.index > TRAIN_END) & (df.index <= VAL_END)]
test_df  = df[df.index > VAL_END]
print(f"Train {len(train_df)} | Val {len(val_df)} | Test {len(test_df)} days\n")

# ----- THE "GENOME" — what we're evolving -----
# Each individual is a dict of genes
def random_individual():
    return {
        "threshold": round(random.uniform(0.50, 0.65), 3),
        "max_depth": random.choice([3, 4, 5, 6, 8]),
        "n_estimators": random.choice([100, 200, 300]),
        "learning_rate": round(random.choice([0.03, 0.05, 0.1]), 3),
        "regime_filter": random.choice([True, False]),
        # Each feature has a 50/50 chance of being included
        "features": tuple(f for f in ALL_FEATURES if random.random() > 0.4),
    }

# ----- BACKTEST + FITNESS -----
def backtest(train, eval_df, ind, seed):
    feats = list(ind["features"])
    if len(feats) < 2:  # invalid individual
        return -999, None
    model = XGBClassifier(
        n_estimators=ind["n_estimators"],
        max_depth=ind["max_depth"],
        learning_rate=ind["learning_rate"],
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", verbosity=0, random_state=seed,
    )
    model.fit(train[feats], train["target"])
    proba = model.predict_proba(eval_df[feats])[:, 1]
    pred = (proba > ind["threshold"]).astype(int)
    out = eval_df[["close"]].copy()
    out["pred"] = pred
    if ind["regime_filter"]:
        out["regime"] = (eval_df["close"] < eval_df["sma_200"]).astype(int)
        out["position"] = out["pred"] * out["regime"]
    else:
        out["position"] = out["pred"]
    out["next_ret"] = out["close"].pct_change().shift(-1)
    out["trade"] = out["position"].diff().abs().fillna(0)
    out["strat_ret"] = out["position"] * out["next_ret"] - out["trade"] * COST_PER_TRADE
    out = out.dropna()
    r = out["strat_ret"]
    ann_ret = (1 + r.mean()) ** 252 - 1
    ann_vol = r.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    return sharpe, (1 + r).cumprod()

def fitness(ind, train, eval_df):
    """Average Sharpe across multiple seeds — stable fitness."""
    sharpes = []
    for s in range(SEEDS_PER_EVAL):
        sh, _ = backtest(train, eval_df, ind, seed=s)
        sharpes.append(sh)
    return np.mean(sharpes)

# ----- GENETIC OPERATORS -----
def crossover(parent1, parent2):
    """Child gets each gene randomly from one of the parents."""
    child = {}
    for key in parent1:
        if key == "features":
            # Mix features: each from one parent at random
            combined = list(set(parent1["features"]) | set(parent2["features"]))
            child["features"] = tuple(f for f in combined if random.random() > 0.5)
            if len(child["features"]) < 2:
                child["features"] = parent1["features"]
        else:
            child[key] = parent1[key] if random.random() < 0.5 else parent2[key]
    return child

def mutate(ind):
    """Each gene has MUTATION_RATE chance of being randomly tweaked."""
    new = dict(ind)
    if random.random() < MUTATION_RATE:
        new["threshold"] = round(np.clip(ind["threshold"] + random.uniform(-0.03, 0.03), 0.50, 0.70), 3)
    if random.random() < MUTATION_RATE:
        new["max_depth"] = random.choice([3, 4, 5, 6, 8])
    if random.random() < MUTATION_RATE:
        new["n_estimators"] = random.choice([100, 200, 300])
    if random.random() < MUTATION_RATE:
        new["learning_rate"] = random.choice([0.03, 0.05, 0.1])
    if random.random() < MUTATION_RATE:
        new["regime_filter"] = not ind["regime_filter"]
    if random.random() < MUTATION_RATE:
        # Add or drop a random feature
        feats = list(new["features"])
        if random.random() < 0.5 and len(feats) > 2:
            feats.remove(random.choice(feats))
        else:
            candidates = [f for f in ALL_FEATURES if f not in feats]
            if candidates:
                feats.append(random.choice(candidates))
        new["features"] = tuple(feats)
    return new

# ----- RUN THE GA -----
random.seed(42); np.random.seed(42)
population = [random_individual() for _ in range(POP_SIZE)]
n_elite = max(2, int(POP_SIZE * ELITE_FRAC))

best_per_gen = []
print(f"Evolving for {N_GENS} generations, population {POP_SIZE}...\n")

for gen in range(N_GENS):
    # Score everyone
    scored = [(ind, fitness(ind, train_df, val_df)) for ind in population]
    scored.sort(key=lambda x: x[1], reverse=True)

    best_ind, best_fit = scored[0]
    avg_fit = np.mean([s for _, s in scored])
    best_per_gen.append(best_fit)
    print(f"  Gen {gen+1:2d}: best Sharpe = {best_fit:5.2f}  | avg = {avg_fit:5.2f}  | "
          f"thr={best_ind['threshold']} depth={best_ind['max_depth']} "
          f"regime={best_ind['regime_filter']} n_feat={len(best_ind['features'])}")

    # Selection: keep elites, breed rest
    elites = [ind for ind, _ in scored[:n_elite]]
    new_pop = list(elites)  # carry elites forward
    while len(new_pop) < POP_SIZE:
        p1, p2 = random.sample(elites, 2)
        child = mutate(crossover(p1, p2))
        new_pop.append(child)
    population = new_pop

# Final winner
champion = scored[0][0]
champion_val_sharpe = scored[0][1]
print("\n=== CHAMPION (best on validation) ===")
for k, v in champion.items():
    print(f"  {k}: {v}")
print(f"  Validation Sharpe: {champion_val_sharpe:.2f}")

# ----- THE MOMENT OF TRUTH: TEST SET -----
print("\n=== TESTING CHAMPION ON HELD-OUT TEST DATA (2023-2024) ===")
combined = pd.concat([train_df, val_df])
test_sharpes, curves = [], []
for seed in range(5):
    sh, curve = backtest(combined, test_df, champion, seed=seed)
    test_sharpes.append(sh)
    if curve is not None:
        curves.append(curve)
test_sharpe = np.mean(test_sharpes)

bh = test_df["close"].pct_change().dropna()
bh_ret = (1 + bh.mean()) ** 252 - 1
bh_sharpe = bh_ret / (bh.std() * np.sqrt(252))

print(f"Validation Sharpe (where we evolved): {champion_val_sharpe:+.2f}")
print(f"Test Sharpe (out of sample):          {test_sharpe:+.2f}")
print(f"Buy & Hold Test Sharpe:               {bh_sharpe:+.2f}")
gap = champion_val_sharpe - test_sharpe
print(f"\nOverfitting gap: {gap:+.2f}")
if gap > 1.0:
    print(">>> SEVERE overfitting. The 'evolved' strategy found noise, not signal.")
elif gap > 0.5:
    print(">>> Significant overfitting. Validation result was misleading.")
elif gap > 0.2:
    print(">>> Mild overfitting. Some real signal possibly exists.")
else:
    print(">>> Generalized well! (Quite rare.)")

# ----- PLOTS -----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.plot(best_per_gen, marker="o")
ax1.set_xlabel("Generation"); ax1.set_ylabel("Best validation Sharpe")
ax1.set_title("Evolution progress (validation)")
ax1.grid(alpha=0.3)

for c in curves:
    ax2.plot(c, alpha=0.5, color="steelblue")
ax2.plot(test_df.index[1:], (1+bh).cumprod(), color="orange", linewidth=2, label="Buy & Hold")
ax2.set_title(f"Champion on TEST data — {TICKER}")
ax2.set_ylabel("Equity (start = 1.0)")
ax2.legend(); ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ga_results.png", dpi=110)
print("\nSaved plot to ga_results.png")
