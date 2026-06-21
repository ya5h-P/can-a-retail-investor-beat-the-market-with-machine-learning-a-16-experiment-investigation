"""
Multi-asset trend filter portfolio.

The actual usable strategy from this whole project. Run monthly.

Strategy:
1. Hold a basket of diversified assets (US stocks, Indian stocks, crypto, gold, bonds)
2. For each asset, check: is current price above its 200-day MA?
   - YES: hold target weight in that asset
   - NO:  hold cash (0% return) for that allocation
3. Equal weight across "in-market" assets, redistribute "out" allocations to cash
4. Rebalance monthly

That's it. No ML, no GA, no daily decisions.
Mebane Faber proved this beats buy-and-hold-everything over 100+ years across
asset classes with much smaller drawdowns.

What this script does:
- Backtest the strategy from 2010 to today
- Compare vs equal-weight buy & hold and vs SPY-only
- Generate a "current signals" report telling you what to hold THIS month
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# ----- THE PORTFOLIO -----
# Diversified across asset classes and geographies
PORTFOLIO = {
    "SPY":      {"name": "US Stocks (S&P 500)",     "weight": 0.20},
    "QQQ":      {"name": "US Tech (Nasdaq 100)",    "weight": 0.10},
    "^NSEI":    {"name": "Indian Stocks (Nifty)",   "weight": 0.15},
    "EFA":      {"name": "Developed Intl Stocks",   "weight": 0.10},
    "EEM":      {"name": "Emerging Mkt Stocks",     "weight": 0.10},
    "GLD":      {"name": "Gold",                    "weight": 0.10},
    "TLT":      {"name": "Long-Term US Bonds",      "weight": 0.10},
    "BTC-USD":  {"name": "Bitcoin",                 "weight": 0.10},
    "VNQ":      {"name": "US Real Estate (REITs)",  "weight": 0.05},
}

LOOKBACK = 200          # 200-day MA filter
START = "2014-01-01"    # need extra history for the MA + crypto exists
END = datetime.today().strftime("%Y-%m-%d")
COST_BPS = 0.0010       # 10 bps per regime change per asset

# ----- DOWNLOAD -----
print("Downloading portfolio assets...")
data = {}
for ticker in PORTFOLIO:
    d = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if len(d) < 250:
        print(f"  {ticker}: insufficient data, skipping")
        continue
    d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]
    data[ticker] = d[["close"]].dropna()
    print(f"  {ticker}: {len(data[ticker])} rows  ({d.index.min().date()} to {d.index.max().date()})")

# ----- BUILD UNIFIED PRICE PANEL -----
prices = pd.DataFrame({t: d["close"] for t, d in data.items()})
# Forward-fill weekends/holidays for crypto on stock-trading days
prices = prices.ffill().dropna(how="all")

# Compute moving averages and "in-market" signals per asset
ma = prices.rolling(LOOKBACK).mean()
in_market = (prices > ma).astype(int)

# Daily returns
returns = prices.pct_change()

# Active assets only have data when all is loaded; trim to common period
returns = returns.dropna()
in_market = in_market.loc[returns.index]
prices = prices.loc[returns.index]

print(f"\nBacktest period: {returns.index.min().date()} to {returns.index.max().date()}")
print(f"Lookback for trend filter: {LOOKBACK} days")

# ----- BACKTEST: TREND FILTER PORTFOLIO -----
target_weights = pd.Series({t: cfg["weight"] for t, cfg in PORTFOLIO.items() if t in returns.columns})
target_weights = target_weights / target_weights.sum()  # normalize

# Position: target weight if in market, 0 otherwise. (Out-of-market goes to cash @ 0%.)
positions = in_market.multiply(target_weights, axis=1)

# Daily portfolio return = sum(position * next-day-return) - cost on regime changes
portfolio_returns = (positions.shift(1) * returns).sum(axis=1)

# Cost when an asset switches regime
regime_changes = in_market.diff().abs().fillna(0)
costs = (regime_changes * target_weights).sum(axis=1) * COST_BPS
portfolio_returns = portfolio_returns - costs

# ----- BASELINE 1: EQUAL-WEIGHT BUY & HOLD -----
ew_returns = (returns * target_weights).sum(axis=1)

# ----- BASELINE 2: SPY ONLY -----
spy_returns = returns["SPY"] if "SPY" in returns.columns else None

# ----- STATS -----
def stats(r, name):
    r = r.dropna()
    if len(r) == 0: return None
    ann_ret = (1 + r.mean())**252 - 1
    ann_vol = r.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + r).cumprod()
    max_dd = (cum / cum.cummax() - 1).min()
    # Calmar = ann return / abs(max drawdown)
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    return dict(name=name, ann_ret=ann_ret, ann_vol=ann_vol,
                sharpe=sharpe, max_dd=max_dd, calmar=calmar, cum=cum)

results = [
    stats(portfolio_returns, "Trend Filter Portfolio"),
    stats(ew_returns,        "Equal-Weight B&H"),
]
if spy_returns is not None:
    results.append(stats(spy_returns, "SPY only"))
results = [r for r in results if r is not None]

print("\n" + "="*70)
print(f"{'Strategy':<28} {'AnnRet':>8} {'Vol':>7} {'Sharpe':>7} {'MaxDD':>8} {'Calmar':>7}")
print("="*70)
for r in results:
    print(f"{r['name']:<28} {r['ann_ret']:>+7.1%} {r['ann_vol']:>+7.1%} "
          f"{r['sharpe']:>+7.2f} {r['max_dd']:>+7.1%} {r['calmar']:>+7.2f}")

# ----- CURRENT SIGNALS REPORT -----
print("\n" + "="*70)
print(f"CURRENT SIGNALS as of {prices.index[-1].date()}")
print("="*70)
last_prices = prices.iloc[-1]
last_ma = ma.iloc[-1]
last_signals = in_market.iloc[-1]

print(f"{'Asset':<10} {'Name':<28} {'Price':>10} {'MA-200':>10} {'Signal':>8} {'Action':>10}")
print("-"*80)
total_invested = 0
for t in PORTFOLIO:
    if t not in last_prices.index: continue
    cfg = PORTFOLIO[t]
    price = last_prices[t]
    ma_val = last_ma[t]
    signal = last_signals[t]
    action = "HOLD" if signal == 1 else "CASH"
    if signal == 1:
        total_invested += cfg["weight"]
        action_str = f"HOLD {cfg['weight']:.0%}"
        signal_str = "IN"
    else:
        action_str = "CASH"
        signal_str = "OUT"
    print(f"{t:<10} {cfg['name']:<28} {price:>10.2f} {ma_val:>10.2f} "
          f"{signal_str:>8} {action_str:>10}")

print(f"\nTotal invested: {total_invested:.0%}  |  Cash: {1-total_invested:.0%}")

# ----- PLOTS -----
fig, axes = plt.subplots(3, 1, figsize=(13, 11))

# 1. Equity curves
ax = axes[0]
for r in results:
    ax.plot(r["cum"], label=r["name"], linewidth=1.5)
ax.set_title("Equity curves (log scale)")
ax.set_ylabel("Equity (start=1)")
ax.set_yscale("log")
ax.legend(); ax.grid(alpha=0.3)

# 2. Drawdowns
ax = axes[1]
for r in results:
    dd = r["cum"] / r["cum"].cummax() - 1
    ax.plot(dd, label=r["name"], linewidth=1.2)
ax.set_title("Drawdowns")
ax.set_ylabel("Drawdown")
ax.legend(); ax.grid(alpha=0.3)
ax.fill_between(results[0]["cum"].index,
                results[0]["cum"]/results[0]["cum"].cummax() - 1,
                0, alpha=0.15, color="steelblue")

# 3. Allocation over time
ax = axes[2]
allocation = positions.sum(axis=1)
ax.fill_between(allocation.index, 0, allocation, color="steelblue", alpha=0.6, label="Invested")
ax.fill_between(allocation.index, allocation, 1, color="lightgray", alpha=0.6, label="Cash")
ax.set_title("Portfolio allocation over time (% invested vs cash)")
ax.set_ylabel("Fraction invested"); ax.set_ylim(0, 1)
ax.legend(loc="lower left"); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("trend_filter_portfolio.png", dpi=110)
print("\nSaved plot to trend_filter_portfolio.png")

# ----- HOW TO USE THIS IN REAL LIFE -----
print("\n" + "="*70)
print("HOW TO USE THIS")
print("="*70)
print("""
1. Run this script once a month (e.g., first trading day of each month)
2. Look at the "CURRENT SIGNALS" section above
3. For each asset:
   - Signal = IN  --> hold that target weight in that asset
   - Signal = OUT --> hold cash for that allocation
4. Adjust your real portfolio to match these positions

That's it. ~5-15 trades per year total. Most months nothing changes.

NOTE: This is a backtested system, not financial advice. Past performance
doesn't guarantee future results. Costs in real trading may be higher than
modeled. Tax implications vary by jurisdiction. Run on paper first.
""")
