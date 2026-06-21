"""
Robustness test — GPU + parallel accelerated version.

Key speedups vs original:
1. Parallel processing: tests multiple seeds concurrently across CPU cores
2. GPU option: XGBoost device='cuda' (helps marginally on small datasets)
3. Cached pooled training: reuse pooled model across seeds when possible
4. Reduced redundant work: the inner stacking specialists were being retrained
   for every meta-row in the original; now they're trained once per year per seed

Should be 4-8x faster than the original on a multi-core laptop.

NOTE: On Windows/macOS, multiprocessing uses 'spawn', which re-imports this
module in every worker. All execution therefore lives inside main() guarded by
`if __name__ == "__main__":` so workers only import the (cheap) function/config
definitions and don't re-run downloads or spawn nested pools.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import warnings
import multiprocessing as mp
import time
warnings.filterwarnings("ignore")

# ----- CONFIG -----
USE_GPU = False         # set True if your tiny-data GPU helps; usually CPU+parallel wins for this size
N_PARALLEL_SEEDS = 4    # how many seeds to run concurrently (don't exceed your physical cores)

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

FEATURES = ["ret_1m","ret_6m","ret_12m","ret_36m","vol_12m",
            "above_ma10","price_z120","ret_12m_z","dd_36"]


# ----- FETCH -----
def fetch(ticker):
    d = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if len(d) < 200: return None
    d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]
    return d["close"].resample("ME").last().to_frame("price").dropna()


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


def make_model(seed, n_jobs=1):
    """One CPU thread per model — we parallelize across seeds, not within a model."""
    kwargs = dict(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", verbosity=0, random_state=seed,
        n_jobs=n_jobs, tree_method="hist",
    )
    if USE_GPU:
        kwargs["device"] = "cuda"
    return XGBClassifier(**kwargs)


# ----- OPTIMIZED PREDICT -----
# Big optimization: for each year, train specialists ONCE.
# In the original, the meta-training loop retrained sub-specialists for each
# country's meta-window separately (huge waste). Here we do it properly.

def predict_market_optimized(args):
    """Worker for one (target_data, seed) pair. Returns predictions DataFrame."""
    train_dict, target_data, seed = args
    years = sorted(set(d.year for d in target_data.index))
    predictions = []

    for year in years:
        cutoff = pd.Timestamp(f"{year}-01-01")

        # 1. Specialists for prediction (trained on ALL data < cutoff)
        specialists = {}
        for code, d in train_dict.items():
            t = d[d.index < cutoff]
            if len(t) < 60: continue
            specialists[code] = make_model(seed).fit(t[FEATURES], t["target"])
        if len(specialists) < 3: continue

        # 2. Pooled model
        pooled_train = pd.concat([d[d.index < cutoff] for d in train_dict.values()])
        if len(pooled_train) < 100: continue
        pooled = make_model(seed).fit(pooled_train[FEATURES], pooled_train["target"])

        # 3. Stacking meta-model:
        # Use last 20% of each country's data as meta-training; specialists trained on
        # everything BEFORE that meta-window. We do this once per year (not per row).
        # Find the earliest meta-window start across countries
        meta_starts = []
        for code, d in train_dict.items():
            d_train = d[d.index < cutoff]
            if len(d_train) < 100: continue
            split_idx = int(len(d_train) * 0.8)
            meta_starts.append(d_train.index[split_idx])

        if len(meta_starts) < 3:
            stacker = None
        else:
            earliest_meta = min(meta_starts)
            # Train sub-specialists ONCE on data < earliest_meta
            sub_specs = {}
            for c2, d2 in train_dict.items():
                t2 = d2[d2.index < earliest_meta]
                if len(t2) < 60: continue
                sub_specs[c2] = make_model(seed).fit(t2[FEATURES], t2["target"])

            # Build meta dataset
            meta_X, meta_y = [], []
            for code, d in train_dict.items():
                d_train = d[d.index < cutoff]
                if len(d_train) < 100: continue
                split_idx = int(len(d_train) * 0.8)
                d_meta = d_train.iloc[split_idx:]
                # Only use rows after earliest_meta to avoid leakage
                d_meta = d_meta[d_meta.index >= earliest_meta]
                if len(d_meta) < 5: continue

                # Vectorized predictions for the whole meta-block
                X_block = d_meta[FEATURES].values
                preds_per_country = []
                for c in sorted(train_dict.keys()):
                    if c in sub_specs:
                        preds_per_country.append(sub_specs[c].predict_proba(X_block)[:, 1])
                    else:
                        preds_per_country.append(np.full(len(X_block), 0.5))
                preds_matrix = np.array(preds_per_country).T  # rows = samples, cols = countries
                meta_X.append(preds_matrix)
                meta_y.append(d_meta["target"].values)

            if meta_X:
                meta_X = np.vstack(meta_X)
                meta_y = np.concatenate(meta_y)
                if len(meta_X) > 50:
                    stacker = make_model(seed).fit(meta_X, meta_y)
                else:
                    stacker = None
            else:
                stacker = None

        # 4. Predict the test year — vectorized
        rows = target_data[target_data.index.year == year]
        if len(rows) == 0: continue
        X_test = rows[FEATURES].values

        spec_probs_matrix = []
        for c in sorted(train_dict.keys()):
            if c in specialists:
                spec_probs_matrix.append(specialists[c].predict_proba(X_test)[:, 1])
            else:
                spec_probs_matrix.append(np.full(len(X_test), 0.5))
        spec_probs_matrix = np.array(spec_probs_matrix).T

        ensemble_probs = spec_probs_matrix.mean(axis=1)
        pooled_probs = pooled.predict_proba(X_test)[:, 1]
        if stacker is not None:
            stack_probs = stacker.predict_proba(spec_probs_matrix)[:, 1]
        else:
            stack_probs = ensemble_probs

        for i, (date, row) in enumerate(rows.iterrows()):
            predictions.append({
                "date": date, "target": row["target"],
                "next_ret": row["ret_1m"], "above_ma10": row["above_ma10"],
                "ensemble": ensemble_probs[i],
                "pooled": pooled_probs[i],
                "stack": stack_probs[i],
            })

    return pd.DataFrame(predictions).set_index("date") if predictions else pd.DataFrame()


# ----- BACKTEST -----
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


def main():
    # ----- FETCH -----
    print("Downloading data...")
    train_data = {}
    for ticker, code in TRAIN_COUNTRIES:
        d = fetch(ticker)
        if d is not None:
            train_data[code] = d
            print(f"  {code}: {len(d)} months")

    test_data = {}
    for ticker, code, name in HELD_OUT:
        d = fetch(ticker)
        if d is None or len(d) < 60: continue
        test_data[code] = (d, name)
        print(f"  {name}: {len(d)} months")

    train_proc = {c: add_features(d).dropna() for c, d in train_data.items()}
    test_proc  = {c: (add_features(d).dropna(), name) for c, (d, name) in test_data.items()}

    # ----- RUN ACROSS MARKETS X SEEDS (PARALLELIZED) -----
    print(f"\nRunning {len(test_proc)} markets x {N_SEEDS} seeds (parallel: {N_PARALLEL_SEEDS} workers)\n")

    results_by_market = {}
    total_start = time.time()

    for code, (target_df, name) in test_proc.items():
        print(f"\n--- {name} ---")
        market_start = time.time()
        market_results = {s: [] for s in
                          ["BH","Trend","Pooled","Pool+TF","Ensemble","Ens+TF","Stack","Stack+TF"]}

        seeds = list(range(42, 42 + N_SEEDS))
        args_list = [(train_proc, target_df, seed) for seed in seeds]

        if N_PARALLEL_SEEDS > 1:
            with mp.Pool(processes=N_PARALLEL_SEEDS) as pool:
                results = pool.map(predict_market_optimized, args_list)
        else:
            results = [predict_market_optimized(args) for args in args_list]

        for seed, pred in zip(seeds, results):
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

        print(f"  ({time.time()-market_start:.1f}s for this market)")
        results_by_market[code] = (name, market_results)

    print(f"\nTotal time: {(time.time()-total_start)/60:.1f} minutes")

    # ----- SUMMARY -----
    print(f"\n{'='*100}")
    print("ROBUSTNESS SUMMARY: Sharpe (mean ± std across seeds)")
    print(f"{'='*100}")
    strats = ["BH","Trend","Pooled","Pool+TF","Ensemble","Ens+TF","Stack","Stack+TF"]
    print(f"{'Market':<22} " + " ".join(f"{s:>11}" for s in strats))
    print("-" * 120)
    all_means = {s: [] for s in strats}
    for code, (name, r) in results_by_market.items():
        row = f"{name[:21]:<22}"
        for s in strats:
            if r[s]:
                m, sd = np.mean(r[s]), np.std(r[s])
                all_means[s].append(m)
                row += f"  {m:+.2f}±{sd:.2f}"
            else:
                row += f"  {'--':>11}"
        print(row)
    print("-" * 120)
    avg = f"{'AVG':<22}"
    for s in strats:
        avg += f"  {np.mean(all_means[s]):+.2f}     " if all_means[s] else f"  {'--':>11}"
    print(avg)

    print("\n--- WIN COUNTS vs Buy & Hold ---")
    wins = {s: 0 for s in strats if s != "BH"}
    total = 0
    for code, (name, r) in results_by_market.items():
        if not r["BH"]: continue
        total += 1
        bh = np.mean(r["BH"])
        for s in wins:
            if r[s] and np.mean(r[s]) > bh: wins[s] += 1
    for s, w in wins.items():
        bar = "█" * w + "░" * (total - w)
        print(f"  {s:<10} {bar} {w}/{total}")

    print(f"\n{'='*100}")
    print("VERDICT")
    print(f"{'='*100}")
    stack_w = wins["Stack"]; stack_tf_w = wins["Stack+TF"]; best = max(stack_w, stack_tf_w)
    if best >= total * 0.6:
        print(f">>> Robust: best stacking variant beats BH on {best}/{total} markets — likely real effect")
    elif best >= total * 0.4:
        print(f">>> Modest: best stacking variant beats BH on {best}/{total} markets — possible real effect")
    else:
        print(f">>> Weak: best stacking variant beats BH on only {best}/{total} markets — likely lucky")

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


if __name__ == "__main__":
    mp.freeze_support()   # required for frozen/spawn-based multiprocessing on Windows
    main()
