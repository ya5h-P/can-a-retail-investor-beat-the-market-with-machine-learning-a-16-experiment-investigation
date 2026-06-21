"""
FINAL EXPERIMENT — expanded experts, fresh held-out markets.

Methodology rules:
- Maximize training countries (~18 developed/mid-tier markets)
- Test on FRESH emerging markets not used in any previous experiment
- Also report on previously-tested markets for continuity (clearly labeled)
- Run once, accept whatever the result is, do not re-run with tweaks

Training countries: 8 originals + Switzerland, Netherlands, Spain, Italy,
                    Sweden, Norway, Singapore, New Zealand, Belgium, Austria

FRESH held-out (gold-standard test):
- Thailand, Philippines, Malaysia, Turkey, Chile, Poland

CONTINUITY (previously seen, clearly labeled):
- India, Brazil, Korea, Taiwan, Mexico, Indonesia

This is the closing experiment. Whatever the result, the project ends here.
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

USE_GPU = False
N_PARALLEL_SEEDS = 4

# ----- TRAINING COUNTRIES (~18 developed/mid-tier markets) -----
# Each entry: (primary_ticker, fallback_ticker, country_code)
# Fallbacks are ETF proxies that are usually more reliable on yfinance
TRAIN_COUNTRIES = [
    ("^GSPC",   "SPY",     "US"),   # S&P 500 / SPY ETF
    ("^FTSE",   "EWU",     "UK"),
    ("^N225",   "EWJ",     "JP"),
    ("^GDAXI",  "EWG",     "DE"),
    ("^AXJO",   "EWA",     "AU"),
    ("^FCHI",   "EWQ",     "FR"),
    ("^GSPTSE", "EWC",     "CA"),
    ("^HSI",    "EWH",     "HK"),
    ("^SSMI",   "EWL",     "CH"),
    ("^AEX",    "EWN",     "NL"),
    ("^IBEX",   "EWP",     "ES"),
    ("FTSEMIB.MI", "EWI",  "IT"),
    ("^OMX",    "EWD",     "SE"),
    ("^OSEAX",  "ENOR",    "NO"),
    ("^STI",    "EWS",     "SG"),
    ("^NZ50",   "ENZL",    "NZ"),
    ("^BFX",    "EWK",     "BE"),
    ("^ATX",    "EWO",     "AT"),
]

# ----- FRESH HELD-OUT MARKETS (gold-standard test) -----
FRESH_HELD_OUT = [
    ("^SET.BK", "THD",   "TH", "Thailand (SET)"),
    ("PSEI.PS", "EPHE",  "PH", "Philippines (PSEi)"),
    ("^KLSE",   "EWM",   "MY", "Malaysia (KLCI)"),
    ("XU100.IS","TUR",   "TR", "Turkey (BIST 100)"),
    ("^IPSA",   "ECH",   "CL", "Chile (IPSA)"),
    ("^WIG",    "EPOL",  "PL", "Poland (WIG)"),
]

CONTINUITY = [
    ("^NSEI",    "INDA", "IN", "India [previously seen]"),
    ("^BVSP",    "EWZ",  "BR", "Brazil [previously seen]"),
    ("^KS11",    "EWY",  "KR", "South Korea [previously seen]"),
    ("^TWII",    "EWT",  "TW", "Taiwan [previously seen]"),
    ("^MXX",     "EWW",  "MX", "Mexico [previously seen]"),
    ("^JKSE",    "EIDO", "ID", "Indonesia [previously seen]"),
]

START = "1990-01-01"
END = "2025-01-01"
N_SEEDS = 5

# ----- FETCH (with retries — yfinance is flaky) -----
def fetch(ticker, retries=3):
    for attempt in range(retries):
        try:
            d = yf.download(ticker, start=START, end=END, auto_adjust=True,
                            progress=False, threads=False)
            if d is None or len(d) < 200:
                if attempt < retries - 1:
                    time.sleep(2)
                    continue
                return None
            d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]
            return d["close"].resample("ME").last().to_frame("price").dropna()
        except Exception:
            if attempt < retries - 1:
                time.sleep(2)
                continue
            return None
    return None

def fetch_with_fallback(primary, fallback, name):
    """Try primary ticker first, fall back to ETF proxy if it fails."""
    d = fetch(primary)
    if d is not None and len(d) >= 200:
        return d, primary
    print(f"    {name}: primary {primary} failed, trying fallback {fallback}...")
    d = fetch(fallback)
    if d is not None and len(d) >= 60:
        return d, fallback
    return None, None

def prepare_data():
    """Download all markets and compute features. Returns the three processed dicts."""
    print("="*80)
    print("FINAL EXPERIMENT: expanded experts on fresh markets")
    print("="*80)
    print(f"\nDownloading {len(TRAIN_COUNTRIES)} training countries...")
    train_data = {}
    for primary, fallback, code in TRAIN_COUNTRIES:
        d, used = fetch_with_fallback(primary, fallback, code)
        if d is not None and len(d) >= 200:
            train_data[code] = d
            print(f"  {code} ({used}): {len(d)} months")
        else:
            print(f"  {code}: FAILED on both {primary} and {fallback}")

    print(f"\nFinal training set: {len(train_data)} countries")

    print(f"\nDownloading {len(FRESH_HELD_OUT)} FRESH held-out markets...")
    fresh_data = {}
    for primary, fallback, code, name in FRESH_HELD_OUT:
        d, used = fetch_with_fallback(primary, fallback, name)
        if d is None or len(d) < 60:
            print(f"  {name}: FAILED")
            continue
        fresh_data[code] = (d, name)
        print(f"  {name} ({used}): {len(d)} months")

    print(f"\nDownloading {len(CONTINUITY)} continuity markets...")
    cont_data = {}
    for primary, fallback, code, name in CONTINUITY:
        d, used = fetch_with_fallback(primary, fallback, name)
        if d is None or len(d) < 60: continue
        cont_data[code] = (d, name)
        print(f"  {name} ({used}): {len(d)} months")

    train_proc = {c: add_features(d).dropna() for c, d in train_data.items()}
    fresh_proc = {c: (add_features(d).dropna(), name) for c, (d, name) in fresh_data.items()}
    cont_proc  = {c: (add_features(d).dropna(), name) for c, (d, name) in cont_data.items()}
    return train_proc, fresh_proc, cont_proc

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

FEATURES = ["ret_1m","ret_6m","ret_12m","ret_36m","vol_12m",
            "above_ma10","price_z120","ret_12m_z","dd_36"]

def make_model(seed):
    kwargs = dict(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", verbosity=0, random_state=seed,
        n_jobs=1, tree_method="hist",
    )
    if USE_GPU: kwargs["device"] = "cuda"
    return XGBClassifier(**kwargs)

class ConstantModel:
    """Fallback when training data has only one class — always predicts that class."""
    def __init__(self, cls):
        self.cls = cls
    def predict_proba(self, X):
        n = len(X)
        # Return a 2-column array of probabilities matching XGBClassifier shape
        if self.cls == 1:
            return np.column_stack([np.zeros(n), np.ones(n)])
        else:
            return np.column_stack([np.ones(n), np.zeros(n)])

def safe_fit(seed, X, y):
    """Fit a model, returning a ConstantModel if y has only one class."""
    unique = np.unique(y)
    if len(unique) < 2:
        return ConstantModel(int(unique[0]))
    return make_model(seed).fit(X, y)

def predict_market(args):
    train_dict, target_data, seed = args
    years = sorted(set(d.year for d in target_data.index))
    predictions = []
    for year in years:
        cutoff = pd.Timestamp(f"{year}-01-01")
        specialists = {}
        for code, d in train_dict.items():
            t = d[d.index < cutoff]
            if len(t) < 60: continue
            specialists[code] = safe_fit(seed, t[FEATURES].values, t["target"].values)
        if len(specialists) < 3: continue

        pooled_train = pd.concat([d[d.index < cutoff] for d in train_dict.values()])
        if len(pooled_train) < 100: continue
        pooled = safe_fit(seed, pooled_train[FEATURES].values, pooled_train["target"].values)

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
            sub_specs = {}
            for c2, d2 in train_dict.items():
                t2 = d2[d2.index < earliest_meta]
                if len(t2) < 60: continue
                sub_specs[c2] = safe_fit(seed, t2[FEATURES].values, t2["target"].values)

            meta_X, meta_y = [], []
            for code, d in train_dict.items():
                d_train = d[d.index < cutoff]
                if len(d_train) < 100: continue
                split_idx = int(len(d_train) * 0.8)
                d_meta = d_train.iloc[split_idx:]
                d_meta = d_meta[d_meta.index >= earliest_meta]
                if len(d_meta) < 5: continue
                X_block = d_meta[FEATURES].values
                preds_per = []
                for c in sorted(train_dict.keys()):
                    if c in sub_specs:
                        preds_per.append(sub_specs[c].predict_proba(X_block)[:, 1])
                    else:
                        preds_per.append(np.full(len(X_block), 0.5))
                preds_matrix = np.array(preds_per).T
                meta_X.append(preds_matrix)
                meta_y.append(d_meta["target"].values)

            if meta_X:
                meta_X = np.vstack(meta_X)
                meta_y = np.concatenate(meta_y)
                stacker = safe_fit(seed, meta_X, meta_y) if len(meta_X) > 50 else None
            else:
                stacker = None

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
        stack_probs = stacker.predict_proba(spec_probs_matrix)[:, 1] if stacker is not None else ensemble_probs

        for i, (date, row) in enumerate(rows.iterrows()):
            predictions.append({
                "date": date, "target": row["target"],
                "next_ret": row["ret_1m"], "above_ma10": row["above_ma10"],
                "ensemble": ensemble_probs[i],
                "pooled": pooled_probs[i],
                "stack": stack_probs[i],
            })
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

def run_market_set(market_dict, label, train_proc):
    print(f"\n{'='*80}")
    print(f"Running {label}: {len(market_dict)} markets x {N_SEEDS} seeds")
    print(f"{'='*80}")
    results = {}
    for code, (target_df, name) in market_dict.items():
        print(f"\n--- {name} ---")
        market_results = {s: [] for s in
                          ["BH","Trend","Pooled","Pool+TF","Ensemble","Ens+TF","Stack","Stack+TF"]}
        seeds = list(range(42, 42 + N_SEEDS))
        args_list = [(train_proc, target_df, seed) for seed in seeds]
        with mp.Pool(processes=N_PARALLEL_SEEDS) as pool:
            preds = pool.map(predict_market, args_list)
        for seed, pred in zip(seeds, preds):
            if len(pred) < 12: continue
            for s, sig, tf in [("BH","bh",False),("Trend","tf",False),
                                ("Pooled","pooled",False),("Pool+TF","pooled",True),
                                ("Ensemble","ensemble",False),("Ens+TF","ensemble",True),
                                ("Stack","stack",False),("Stack+TF","stack",True)]:
                sh = bt(pred, sig, tf)
                if sh is not None: market_results[s].append(sh)
            if seed == seeds[0]:
                print(f"  Seed {seed}: BH={market_results['BH'][-1]:+.2f}  "
                      f"Trend={market_results['Trend'][-1]:+.2f}  "
                      f"Stack={market_results['Stack'][-1]:+.2f}  "
                      f"Stack+TF={market_results['Stack+TF'][-1]:+.2f}")
        results[code] = (name, market_results)
    return results

# ----- REPORT -----
def summarize(results, label):
    print(f"\n{'='*100}")
    print(f"RESULTS: {label}")
    print(f"{'='*100}")
    strats = ["BH","Trend","Pooled","Pool+TF","Ensemble","Ens+TF","Stack","Stack+TF"]
    print(f"{'Market':<28} " + " ".join(f"{s:>11}" for s in strats))
    print("-" * 130)
    all_means = {s: [] for s in strats}
    for code, (name, r) in results.items():
        row = f"{name[:27]:<28}"
        for s in strats:
            if r[s]:
                m, sd = np.mean(r[s]), np.std(r[s])
                all_means[s].append(m)
                row += f"  {m:+.2f}±{sd:.2f}"
            else:
                row += f"  {'--':>11}"
        print(row)
    print("-" * 130)
    avg = f"{'AVG':<28}"
    for s in strats:
        avg += f"  {np.mean(all_means[s]):+.2f}     " if all_means[s] else f"  {'--':>11}"
    print(avg)

    print(f"\nWin counts vs Buy & Hold:")
    wins = {s: 0 for s in strats if s != "BH"}
    total = 0
    for code, (name, r) in results.items():
        if not r["BH"]: continue
        total += 1
        bh = np.mean(r["BH"])
        for s in wins:
            if r[s] and np.mean(r[s]) > bh: wins[s] += 1
    for s, w in wins.items():
        bar = "█" * w + "░" * (total - w)
        print(f"  {s:<10} {bar} {w}/{total}")
    return wins, total

def main():
    # Download + feature engineering happens here (NOT at import) so that on
    # Windows/macOS 'spawn', worker processes that re-import this module do not
    # re-run the downloads or recursively launch their own pools.
    train_proc, fresh_proc, cont_proc = prepare_data()

    t0 = time.time()
    fresh_results = run_market_set(fresh_proc, "FRESH HELD-OUT (gold-standard test)", train_proc)
    print(f"\nFresh markets done in {(time.time()-t0)/60:.1f} min")

    t1 = time.time()
    cont_results = run_market_set(cont_proc, "CONTINUITY MARKETS (previously seen)", train_proc)
    print(f"\nContinuity markets done in {(time.time()-t1)/60:.1f} min")
    print(f"Total: {(time.time()-t0)/60:.1f} min")

    print("\n" + "█"*100)
    print("HEADLINE RESULT — FRESH MARKETS (gold-standard test)")
    print("█"*100)
    fresh_wins, fresh_total = summarize(fresh_results, "FRESH held-out emerging markets")

    print("\n" + "█"*100)
    print("CONTINUITY CHECK — previously-tested markets")
    print("█"*100)
    cont_wins, cont_total = summarize(cont_results, "Continuity markets (previously seen)")

    # ----- VERDICT -----
    print(f"\n{'='*100}")
    print("FINAL VERDICT")
    print(f"{'='*100}")
    fresh_stack = fresh_wins["Stack"]
    fresh_best = max(fresh_wins["Stack"], fresh_wins["Stack+TF"])
    print(f"\nFresh markets — Stack beat BH on {fresh_stack}/{fresh_total}")
    print(f"Fresh markets — best stacking variant beat BH on {fresh_best}/{fresh_total}")
    print(f"Continuity — Stack beat BH on {cont_wins['Stack']}/{cont_total}")

    if fresh_total >= 4:
        if fresh_best >= fresh_total * 0.6:
            verdict = "STRONG REPLICATION: stacking generalizes to fresh markets"
        elif fresh_best >= fresh_total * 0.4:
            verdict = "PARTIAL REPLICATION: modest effect persists on fresh markets"
        else:
            verdict = "FAILED REPLICATION: previous result was likely lucky"
    else:
        verdict = "INCONCLUSIVE: too few fresh markets had usable data"

    print(f"\n>>> {verdict}")

    # ----- PLOT -----
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, results, title in [
        (axes[0], fresh_results, "FRESH markets (gold-standard test)"),
        (axes[1], cont_results, "Continuity markets (previously seen)")
    ]:
        markets = list(results.keys())
        x = np.arange(len(markets))
        width = 0.10
        for i, (s, c) in enumerate(zip(["BH","Trend","Stack","Stack+TF"],
                                        ["orange","lightblue","steelblue","darkblue"])):
            means = [np.mean(results[m][1][s]) if results[m][1][s] else 0 for m in markets]
            stds = [np.std(results[m][1][s]) if results[m][1][s] else 0 for m in markets]
            ax.bar(x + i*width, means, width, yerr=stds, label=s, color=c, capsize=3)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xticks(x + 1.5*width)
        ax.set_xticklabels([results[m][0][:12] for m in markets], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Sharpe (mean ± std)")
        ax.set_title(title)
        ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig("final_experiment.png", dpi=110)
    print("\nSaved plot to final_experiment.png")
    print("\n*** EXPERIMENT COMPLETE — project closes here regardless of result ***")


if __name__ == "__main__":
    mp.freeze_support()   # required for frozen/spawn-based multiprocessing on Windows
    main()
