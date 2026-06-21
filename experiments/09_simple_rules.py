"""
The simplest possible strategy: pure mean reversion.
NO machine learning. NO genetic algorithm. NO features.

Rule: if yesterday went down, buy today. If yesterday went up, stay flat.
(Long-only, since shorting Indian stocks intraday has different mechanics.)

We test this on the same 20 Indian large-caps to see if a brain-dead rule
beats our fancy ML strategies.

Spoiler: simple rules often beat fancy ones, because they have nothing to overfit.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

TICKERS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "LT.NS", "KOTAKBANK.NS", "AXISBANK.NS",
    "BHARTIARTL.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "BAJFINANCE.NS", "WIPRO.NS", "HCLTECH.NS",
    "NESTLEIND.NS", "ULTRACEMCO.NS",
]

START = "2015-01-01"
END   = "2025-01-01"
COST_PER_TRADE = 0.0010  # 10 bps per side

def stats(r, name=""):
    r = r.dropna()
    if len(r) == 0 or r.std() == 0:
        return None
    ann_ret = (1 + r.mean())**252 - 1
    ann_vol = r.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol
    cum = (1 + r).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return dict(name=name, ann_ret=ann_ret, ann_vol=ann_vol, sharpe=sharpe, max_dd=dd)

def test_strategies(ticker):
    df = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if len(df) < 500:
        return None
    df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
    df["ret"] = df["close"].pct_change()
    df["next_ret"] = df["ret"].shift(-1)

    # ----- STRATEGY 1: Naive mean reversion -----
    # Buy whenever yesterday was down, hold one day.
    df["pos1"] = (df["ret"] < 0).astype(int)
    df["trade1"] = df["pos1"].diff().abs().fillna(0)
    df["sr1"] = df["pos1"] * df["next_ret"] - df["trade1"] * COST_PER_TRADE

    # ----- STRATEGY 2: Mean reversion with bigger move threshold -----
    # Only buy after a "real" drop (-1% or more)
    df["pos2"] = (df["ret"] < -0.01).astype(int)
    df["trade2"] = df["pos2"].diff().abs().fillna(0)
    df["sr2"] = df["pos2"] * df["next_ret"] - df["trade2"] * COST_PER_TRADE

    # ----- STRATEGY 3: Multi-day mean reversion (RSI-style) -----
    # Buy when 5-day return is very negative (oversold)
    df["ret_5"] = df["close"].pct_change(5)
    df["pos3"] = (df["ret_5"] < -0.03).astype(int)
    df["trade3"] = df["pos3"].diff().abs().fillna(0)
    df["sr3"] = df["pos3"] * df["next_ret"] - df["trade3"] * COST_PER_TRADE

    # ----- BUY & HOLD baseline -----
    df["bh"] = df["next_ret"]

    return df, [
        stats(df["sr1"], "Naive (down→buy)"),
        stats(df["sr2"], "Big drop (<-1%)"),
        stats(df["sr3"], "5d oversold (<-3%)"),
        stats(df["bh"], "Buy & Hold"),
    ]

# ----- RUN ON ALL TICKERS -----
print("Testing 4 strategies on 20 Indian large-caps...\n")
all_returns = {"Naive (down→buy)": [], "Big drop (<-1%)": [],
               "5d oversold (<-3%)": [], "Buy & Hold": []}

per_ticker_summary = []
for t in TICKERS:
    out = test_strategies(t)
    if out is None: continue
    df, s_list = out
    for s, key in zip(s_list, all_returns.keys()):
        if s: all_returns[key].append(s["sharpe"])
    per_ticker_summary.append({
        "ticker": t.replace(".NS",""),
        "naive": s_list[0]["sharpe"] if s_list[0] else np.nan,
        "big_drop": s_list[1]["sharpe"] if s_list[1] else np.nan,
        "oversold": s_list[2]["sharpe"] if s_list[2] else np.nan,
        "bh": s_list[3]["sharpe"] if s_list[3] else np.nan,
    })

summary_df = pd.DataFrame(per_ticker_summary)
print(summary_df.to_string(index=False))

print("\n--- Average Sharpe across 20 tickers ---")
for k, v in all_returns.items():
    print(f"  {k:25s}: {np.mean(v):+.2f}  (median {np.median(v):+.2f})")

# % of tickers each strategy beats buy & hold on
print("\n--- % of tickers where strategy beats buy & hold ---")
for k in ["Naive (down→buy)", "Big drop (<-1%)", "5d oversold (<-3%)"]:
    wins = sum(s > b for s, b in zip(all_returns[k], all_returns["Buy & Hold"]))
    print(f"  {k:25s}: {wins}/{len(all_returns[k])} = {wins/len(all_returns[k]):.0%}")

# ----- PLOT -----
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart of average Sharpes
strats = list(all_returns.keys())
means = [np.mean(all_returns[k]) for k in strats]
colors = ["steelblue", "steelblue", "steelblue", "orange"]
axes[0].bar(strats, means, color=colors)
axes[0].axhline(0, color="black", linewidth=0.5)
axes[0].set_ylabel("Avg Sharpe (across 20 stocks)")
axes[0].set_title("Simple rule strategies vs Buy & Hold")
axes[0].tick_params(axis="x", rotation=20)
axes[0].grid(alpha=0.3, axis="y")

# Per-ticker comparison: best mean-rev variant vs buy & hold
best_rev = summary_df[["naive","big_drop","oversold"]].max(axis=1)
axes[1].scatter(summary_df["bh"], best_rev, s=60)
lim = max(summary_df["bh"].max(), best_rev.max()) + 0.2
mn = min(summary_df["bh"].min(), best_rev.min()) - 0.2
axes[1].plot([mn, lim], [mn, lim], "k--", alpha=0.4, label="y=x (tied)")
for _, row in summary_df.iterrows():
    axes[1].annotate(row["ticker"], (row["bh"], max(row["naive"], row["big_drop"], row["oversold"])),
                     fontsize=7, alpha=0.7)
axes[1].set_xlabel("Buy & Hold Sharpe")
axes[1].set_ylabel("Best mean-rev Sharpe")
axes[1].set_title("Per-stock: mean reversion vs buy & hold")
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("simple_rules.png", dpi=110)
print("\nSaved plot to simple_rules.png")
