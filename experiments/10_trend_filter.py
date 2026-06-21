"""
Trend filter strategy — the dead-simple "when to hold" rule.

Rule: hold the asset when its price is above its N-day moving average.
      otherwise, sit in cash (0% return, 0% volatility).

That's the entire strategy. One rule, one parameter (the lookback window).
No ML, no genetic algorithm, no features.

Test on:
- BTC (8 years of data, multiple regimes)
- Indian large-caps (the basket from before)
- Multiple lookback windows (50, 100, 150, 200 days)

What we measure:
- Annual return (vs buy & hold)
- Sharpe ratio (vs buy & hold)
- Max drawdown (vs buy & hold)  <-- THIS is what trend filters fix

A good trend filter trades a little return for a LOT less drawdown.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----- ASSETS -----
ASSETS = {
    "BTC-USD":       {"start": "2017-01-01", "ann_factor": 365},
    "ETH-USD":       {"start": "2018-01-01", "ann_factor": 365},
    "RELIANCE.NS":   {"start": "2010-01-01", "ann_factor": 252},
    "TCS.NS":        {"start": "2010-01-01", "ann_factor": 252},
    "HDFCBANK.NS":   {"start": "2010-01-01", "ann_factor": 252},
    "^NSEI":         {"start": "2010-01-01", "ann_factor": 252},  # Nifty 50
    "SPY":           {"start": "2005-01-01", "ann_factor": 252},  # S&P 500
}

LOOKBACKS = [50, 100, 150, 200]
COST_PER_REGIME_CHANGE = 0.0010  # 10 bps when entering or exiting

# ----- HELPERS -----
def load(ticker, start, end="2025-01-01"):
    d = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if len(d) < 500: return None
    d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]
    return d[["close"]].dropna()

def stats(returns, ann_factor):
    r = returns.dropna()
    if len(r) == 0 or r.std() == 0:
        return dict(ann_ret=0, ann_vol=0, sharpe=0, max_dd=0, time_in=0)
    ann_ret = (1 + r.mean())**ann_factor - 1
    ann_vol = r.std() * np.sqrt(ann_factor)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + r).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    return dict(ann_ret=ann_ret, ann_vol=ann_vol, sharpe=sharpe, max_dd=dd)

def trend_filter_backtest(prices, lookback, ann_factor):
    df = prices.copy()
    df["ma"] = df["close"].rolling(lookback).mean()
    df["above"] = (df["close"] > df["ma"]).astype(int)
    df["next_ret"] = df["close"].pct_change().shift(-1)
    df["regime_change"] = df["above"].diff().abs().fillna(0)
    df["strat_ret"] = df["above"] * df["next_ret"] - df["regime_change"] * COST_PER_REGIME_CHANGE
    df = df.dropna()
    s = stats(df["strat_ret"], ann_factor)
    s["time_in"] = df["above"].mean()
    s["n_switches"] = int(df["regime_change"].sum())
    return df, s

# ----- RUN -----
results = []
all_curves = {}
print(f"{'Asset':<14} {'Lookback':<10} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>8} {'TimeIn':>8} {'Switches':>9}")
print("-"*70)

for ticker, cfg in ASSETS.items():
    prices = load(ticker, cfg["start"])
    if prices is None: continue

    # Buy & hold baseline
    bh_ret = prices["close"].pct_change().shift(-1).dropna()
    bh = stats(bh_ret, cfg["ann_factor"])
    print(f"{ticker:<14} {'B&H':<10} {bh['ann_ret']:>+7.1%} {bh['sharpe']:>+7.2f} "
          f"{bh['max_dd']:>+7.1%} {'100%':>8} {'0':>9}")
    results.append({"ticker": ticker, "strat": "B&H", "lookback": 0, **bh})

    best_sharpe = -999
    best_df = None
    best_lb = None
    for lb in LOOKBACKS:
        df, s = trend_filter_backtest(prices, lb, cfg["ann_factor"])
        print(f"{ticker:<14} {f'MA-{lb}':<10} {s['ann_ret']:>+7.1%} {s['sharpe']:>+7.2f} "
              f"{s['max_dd']:>+7.1%} {s['time_in']:>7.0%} {s['n_switches']:>9}")
        results.append({"ticker": ticker, "strat": f"MA-{lb}", "lookback": lb, **s})
        if s["sharpe"] > best_sharpe:
            best_sharpe = s["sharpe"]; best_df = df; best_lb = lb

    # Save best curve for plotting
    bh_curve = (1 + prices["close"].pct_change().fillna(0)).cumprod()
    strat_curve = (1 + best_df["strat_ret"]).cumprod()
    all_curves[ticker] = {
        "bh": bh_curve, "strat": strat_curve, "best_lb": best_lb,
        "above": best_df["above"], "ma": best_df["ma"], "close": best_df["close"],
    }
    print()

# ----- SUMMARY -----
df_res = pd.DataFrame(results)
print("\n" + "="*70)
print("KEY INSIGHT: trend filters trade some return for MUCH less drawdown")
print("="*70)
for ticker in ASSETS:
    sub = df_res[df_res["ticker"] == ticker]
    bh_row = sub[sub["strat"] == "B&H"].iloc[0]
    best_ma = sub[sub["strat"] != "B&H"].sort_values("sharpe", ascending=False).iloc[0]
    print(f"\n{ticker}:")
    print(f"  B&H:        ann_ret={bh_row['ann_ret']:+.1%}  Sharpe={bh_row['sharpe']:+.2f}  maxDD={bh_row['max_dd']:+.1%}")
    print(f"  Best (MA-{int(best_ma['lookback'])}): ann_ret={best_ma['ann_ret']:+.1%}  Sharpe={best_ma['sharpe']:+.2f}  maxDD={best_ma['max_dd']:+.1%}")
    dd_improvement = best_ma['max_dd'] - bh_row['max_dd']
    print(f"  ==> drawdown reduced by {dd_improvement:+.1%}")

# ----- PLOT -----
n = len(all_curves)
fig, axes = plt.subplots(n, 2, figsize=(13, 3.2*n))
if n == 1: axes = axes.reshape(1, 2)

for i, (ticker, c) in enumerate(all_curves.items()):
    # Equity curves
    ax = axes[i, 0]
    ax.plot(c["bh"], label="Buy & Hold", color="orange", linewidth=1.5)
    ax.plot(c["strat"], label=f"MA-{c['best_lb']} filter", color="steelblue", linewidth=1.5)
    ax.set_title(f"{ticker} — equity curves")
    ax.set_ylabel("Equity (start=1)")
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_yscale("log")

    # Regime indicator
    ax = axes[i, 1]
    ax.plot(c["close"], color="black", linewidth=0.8, label="Price")
    ax.plot(c["ma"], color="red", linewidth=1, label=f"{c['best_lb']}-day MA")
    # Shade in/out regions
    in_market = c["above"]
    ax.fill_between(c["close"].index, c["close"].min(), c["close"].max(),
                    where=in_market.values.astype(bool), alpha=0.15, color="green", label="In market")
    ax.set_title(f"{ticker} — when in/out of market")
    ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=0.3)
    ax.set_yscale("log")

plt.tight_layout()
plt.savefig("trend_filter.png", dpi=110)
print("\nSaved plot to trend_filter.png")
