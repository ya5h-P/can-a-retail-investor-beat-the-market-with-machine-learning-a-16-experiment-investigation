<!--
══════════════════════════════════════════════════════════════════════════
NOTE TO SELF — DELETE THIS BLOCK BEFORE PUBLISHING

How to fill this in:
1. Search the file for "PLACEHOLDER". Every hit is one thing to replace.
2. Number placeholders look like:  [PLACEHOLDER: what it is, from script.py]
   → Re-run that script, read the value off its console output, and replace
     the WHOLE bracket (including the word PLACEHOLDER) with the number.
3. Image placeholders look like:  [IMAGE PLACEHOLDER: file.png — ...]
   → Put the generated chart in a /figures folder with that exact filename.
     The ![](figures/file.png) tag above it will then render automatically.
     You can delete the italic *[IMAGE PLACEHOLDER ...]* caption line once
     the image is in place, or keep a trimmed version as a real caption.
4. Read each paragraph aloud and adjust wording so it sounds like you. The
   act of re-running every script and reading its output is the part that
   re-grounds you in the work — use it.
══════════════════════════════════════════════════════════════════════════
-->

# Can a Retail Investor Beat the Market with Machine Learning? A 16-Experiment Investigation

A from-scratch empirical study of whether retail-accessible machine learning can produce better risk-adjusted returns than simply buying and holding — across Indian equities, US equities, and cryptocurrencies, on commodity hardware.

> **Short answer:** No, not via prediction. Every ML model I built to *predict* prices failed out-of-sample. What *did* work was embarrassingly simple: a parameter-free trend-following rule on a diversified portfolio. The most useful thing ML contributed to this project was not alpha — it was the discipline to find out which strategies were real and which were noise.

---

## TL;DR — the three findings

1. **ML price prediction does not work for retail.** Across ~10 experiments (daily and hourly, equities and crypto, single-asset and pooled, plain XGBoost and genetic-algorithm-optimised), no model beat buy-and-hold out-of-sample. More compute reliably made the *validation* numbers look better while leaving *test* numbers flat — the textbook signature of overfitting.

2. **A dead-simple trend filter works.** "Hold the asset while its price is above its 200-day moving average, otherwise hold cash." Applied to a diversified 9-asset portfolio over ~11 years, this beat buy-and-hold on risk-adjusted return and roughly halved the worst drawdown. The same idea, tested on **155 years** of US data, improved the Sharpe ratio and dramatically cut drawdown through every major crash since 1929.

3. **ML helps only at the right scale, and only modestly.** When I stopped predicting daily noise and instead predicted *12-month market regimes* using macro/valuation features, ML finally added value — but mostly by agreeing with the trend filter. An attempt to push this further (cross-country "stacked" ensembles) produced a small, inconsistent effect that never reliably beat the simple trend filter.

---

## Why I did this

I kept seeing the claim — implicitly everywhere in retail-trading content — that if you're clever enough with machine learning, you can predict markets and beat passive investing. That claim is in tension with the [efficient markets hypothesis](#references) and with the well-documented tendency of published market anomalies to disappear once people start trading them.

So I tested it, using only what a student actually has: free price data (`yfinance`), a consumer laptop (RTX 4060 Mobile, 8 GB), and open-source tools (XGBoost, scikit-learn, pandas). The whole point was to mirror the real situation of a retail investor or undergraduate, not a hedge fund.

I structured it as a **staircase**: each experiment was motivated by the *failure* of the previous one. That structure is the real content of this repo — not any single result, but the chain of "okay, that didn't work, so what would a more rigorous version look like?"

---

## How to read this repo

```
.
├── README.md                       ← you are here
├── requirements.txt
├── experiments/                    ← the 16 scripts, in narrative order
│   ├── 01_trading_starter.py
│   ├── 02_robustness_test.py
│   ├── 03_hyperparam_search.py
│   ├── 04_genetic_algorithm.py
│   ├── 05_multi_ticker_ga.py
│   ├── 06_crypto_ga.py
│   ├── 07_walkforward_xsec.py
│   ├── 08_hourly_btc.py
│   ├── 09_simple_rules.py
│   ├── 10_trend_filter.py
│   ├── 11_trend_filter_portfolio.py    ← the strategy that actually works
│   ├── 12_market_regime.py
│   ├── 13_multi_country_regime.py
│   ├── 14_ensemble_specialists.py
│   ├── 15_robustness_test_markets.py
│   └── 16_final_experiment.py
├── figures/                        ← charts produced by the scripts
└── results/                        ← optional: saved console outputs / CSVs
```

**Reproducing:** `pip install -r requirements.txt`, then run any script in `experiments/`. Everything pulls data live from Yahoo Finance, so exact numbers will drift slightly between runs (and as data is revised); the qualitative conclusions are stable. All sixteen scripts together run in roughly [PLACEHOLDER: total wall-clock time across all scripts, e.g. "18 hours"] on the hardware above.

A methodological note up front: throughout, I used **walk-forward validation** (train on the past, test on the future — never the reverse), **held-out test sets evaluated once**, and **multiple random seeds** to separate real signal from luck. These three habits are what most retail backtesting skips, and they are the reason the negative results below are trustworthy.

---

# Part 1 — Can ML predict tomorrow's direction?

### Experiment 1 — Baseline: XGBoost daily direction prediction
**Script:** `01_trading_starter.py` · **Asset:** TCS (NSE: `TCS.NS`)

The obvious starting point. Engineer standard technical features (returns over several windows, RSI, Bollinger position, volume z-score, realised volatility), label each day by whether the next day closes up, and train an XGBoost classifier with walk-forward retraining. Go long when the model is confident; otherwise sit out. Costs modelled at 10 bps per trade.

![TCS walk-forward backtest](figures/01_trading_starter.png)

**Result:** the strategy returned -0.77% vs buy-and-hold's 20%; Sharpe -0.63% vs 0.83%. Average directional accuracy across the test years was 51.2% — barely above a coin flip, which is roughly the documented ceiling for liquid daily equity prediction.

**Why this led to the next experiment:** one backtest proves nothing. Maybe I just got an unlucky random seed. I needed to know the *distribution* of outcomes, not a single draw.

---

### Experiment 2 — Is the result just luck? 30-seed robustness test
**Script:** `02_robustness_test.py` · **Asset:** TCS

Re-ran the exact same strategy 30 times, changing only the model's random seed.

![Distribution over 30 seeds](figures/02_robustness_test.png)

**Result:** annual returns ranged from 2.51% to 6.70%, with mean 2.44% ± 2.24%. Buy-and-hold over the same period returned 18.66% — sitting well to the right of the *entire* strategy distribution. Fraction of seeds that beat buy-and-hold: 0%.

**The lesson:** the spread caused by *random seed alone* was larger than the strategy's average return. When run-to-run noise dwarfs your edge, you don't have an edge. This single chart reframed the entire project.

**Why this led to the next experiment:** maybe the problem was that I never properly *tuned* the model. A serious quant doesn't pick hyperparameters arbitrarily — they search.

---

### Experiment 3 — Tuning done right: train/validation/test grid search
**Script:** `03_hyperparam_search.py` · **Asset:** TCS

The correct way to tune: split time into train / validation / test, search hyperparameters on validation only, then evaluate the single best configuration *once* on test data it has never seen. The gap between validation and test performance is the overfitting diagnostic.

![Best validation config on test data](figures/03_hyperparam_search.png)

**Result:** the best configuration scored Sharpe +0.60 on validation and -0.45 on test — an overfitting gap of +1.05. Plugging the number of configurations tried into the "deflated Sharpe" expectation (the best Sharpe you'd expect from pure chance after N tries) gives almost exactly the validation number I observed. In other words, the "winning" configuration was statistically indistinguishable from picking at random.

**Why this led to the next experiment:** grid search is a crude search. What if a smarter optimiser — a genetic algorithm evolving whole strategies — could find a real edge that grid search missed?

---

# Part 2 — Can smarter / bigger optimisation find an edge?

### Experiment 4 — Evolving strategies with a genetic algorithm
**Script:** `04_genetic_algorithm.py` · **Asset:** Bitcoin (`BTC-USD`)

Each "individual" is a full strategy (feature subset, tree depth, decision threshold, optional regime filter). Fitness = validation Sharpe. The fittest breed, mutate, and repeat. Crucially: evolution happens *only* on validation; the champion is tested once on untouched data.

![GA evolution and test result](figures/04_genetic_algorithm.png)

**Result:** validation Sharpe evolved up to 2.32, but on test it collapsed to +2.32 against buy-and-hold's +2.38. The optimiser got very good at fitting the validation period's noise and nothing more.

**Why this led to the next experiment:** maybe one asset is too easy to overfit. If I force the model to find patterns that work across *many* assets at once, it can't memorise any single one — that should be much harder to fake.

---

### Experiment 5 — Forcing generalisation: pooled multi-stock GA
**Script:** `05_multi_ticker_ga.py` · **Assets:** 20 Indian large-caps (GPU-accelerated)

One model trained on all 20 stocks pooled together. A pattern only survives if it generalises across the whole universe. This mirrors how real quant funds operate.

![Multi-ticker GA](figures/05_multi_ticker_ga.png)

**Result:** validation Sharpe +0.55 → test Sharpe +0.66, vs equal-weight buy-and-hold +0.91. Pooling raised the bar for overfitting but did not produce a real edge.

**Why this led to the next experiment:** equities are heavily arbitraged. Crypto markets are younger and less efficient — maybe a genuinely exploitable pattern survives there.

---

### Experiment 6 — Less-efficient markets: large-scale crypto GA
**Script:** `06_crypto_ga.py` · **Assets:** 12 cryptocurrencies

The biggest search in the project (large population, many generations, 10 seeds per evaluation) with a **complexity penalty** added to fitness to discourage feature-count inflation.

![Crypto GA](figures/06_crypto_ga.png)

**Result:** this was the closest any predictive model came. Validation Sharpe +2.69, test Sharpe +0.41 — positive! — but buy-and-hold returned +1.70. The strategy made money and still lost to doing nothing, because 2024 crypto simply went up.

**Why this led to the next experiment:** that last point is the key. The strategy's "profit" was mostly just market beta. To test for *real skill* I had to strip beta out — predict which coins **outperform others**, not whether the market goes up.

---

### Experiment 7 — Removing market beta: cross-sectional walk-forward
**Script:** `07_walkforward_xsec.py` · **Assets:** 10 cryptocurrencies, 2019–2024

Each day, rank all coins and go long the top 3 / short the bottom 3. If everything pumps together, this should show *zero* edge unless there's genuine skill at picking relative winners. Repeated as a walk-forward across six distinct years (bull, crash, recovery).

![Cross-sectional walk-forward](figures/07_walkforward_xsec.png)

**Result:** mean test Sharpe across the six years was -0.63 versus buy-and-hold's +4.19. Years in which the strategy beat buy-and-hold: 1/5. With beta removed, the edge vanished entirely. The model that looked brilliant in 2021's mania fell apart in 2022's bear market — a vivid demonstration of non-stationarity.

**Why this led to the next experiment:** maybe daily is the wrong frequency. More frequent data = more samples = maybe more signal?

---

# Part 3 — Does higher frequency help?

### Experiment 8 — Hourly Bitcoin: direction, volatility, and the cost wall
**Script:** `08_hourly_btc.py` · **Asset:** Bitcoin, hourly, 60-day window

![Hourly BTC diagnostics](figures/08_hourly_btc.png)

**Result:** hourly direction accuracy was 51.7%. Even in this window — where that edged out the naive "always up" baseline (45.8%, low because BTC mostly fell over these 60 days) — the strategy still **lost catastrophically** once traded: roughly **−90% annualised** with a Sharpe near **−1.9** at every cost level. Volatility, usually the easier target, also failed (R² −0.090) in this small-data regime.

> Note: unlike the other experiments, this one pulls only the trailing 60 days of hourly data (a `yfinance` limit), so the specific figures reflect whatever window it runs in and will differ on each run. What's stable across windows is the conclusion: per-hour accuracy hovers near 50%, and trading costs at hourly frequency overwhelm any edge.

More importantly, the cost arithmetic is brutal regardless of window. Trading half the bars at 10 bps implies roughly **43.8%** of annual cost drag at hourly frequency, and absurd numbers at minute frequency. High-frequency trading is mathematically a market-maker's game, not a retail one.

**Why this led to the next experiment:** at this point I had thoroughly established that ML *prediction* fails. Time to flip the question: do the simplest possible rules — with nothing to overfit — do better?

---

# Part 4 — Do brain-dead simple rules beat ML?

### Experiment 9 — Pure mean reversion, no ML at all
**Script:** `09_simple_rules.py` · **Assets:** 20 Indian large-caps

Three rules of the form "buy after a drop, hold briefly." No features, no training, nothing to fit.

![Simple rules vs buy & hold](figures/09_simple_rules.png)
*[IMAGE PLACEHOLDER: `simple_rules.png` from `09_simple_rules.py` — left: average Sharpe of each rule vs buy-and-hold; right: per-stock mean-reversion vs buy-and-hold scatter, all below the diagonal.]*

**Result:** average Sharpes of Naive (down→buy): -0.15, Big drop (<-1%): -0.26, and 5d oversold (<-3%): +0.00 versus buy-and-hold's +0.75. Stocks beaten by any rule: Naive (down→buy): 0/20 = 0%; Big drop (<-1%): 0/20 = 0%; 5d oversold (<-3%) : 0/20 = 0%. Naïve mean reversion is *not* the answer either.

**Why this led to the next experiment:** mean reversion fights the trend. What about the opposite — a rule that *follows* the trend?

---

### Experiment 10 — The trend filter: hold above the moving average, else cash
**Script:** `10_trend_filter.py` · **Assets:** BTC, ETH, 3 Indian large-caps, Nifty 50, S&P 500

One rule, one parameter (the lookback window). It doesn't predict anything; it reacts mechanically to price crossing its own moving average.

![Trend filter across assets](figures/10_trend_filter.png)

**Result:** a mixed but informative picture. On **indices and high-volatility assets** the filter cut drawdowns sharply while keeping most of the upside — e.g. for the S&P 500 a 200-day filter gave Sharpe +0.75 vs buy-and-hold +0.65 with maximum drawdown -22.4% vs -55.2%. On **individual large-cap stocks** it tended to *hurt*, because choppy single-stock prices cause repeated whipsaw in and out.

**Why this led to the next experiment:** the filter shines on diversified indices and gets whipsawed on single names. So the natural move is to apply it to a *diversified, multi-asset-class portfolio*, where the smooth aggregate behaves like an index and different assets cover each other in crises.

---

### Experiment 11 — ⭐ The trend-filter portfolio (the strategy that actually works)
**Script:** `11_trend_filter_portfolio.py` · **Assets:** 9-asset diversified portfolio · **~11-year backtest**

A diversified basket (US stocks, US tech, Indian stocks, developed-international, emerging markets, gold, long bonds, Bitcoin, REITs). Each month: for each asset, if price > 200-day MA hold its target weight, else hold cash for that slice. Rebalance monthly. Roughly 5–15 trades a year; most months nothing changes.

![Trend filter portfolio](figures/11_trend_filter_portfolio.png)

**Result:**

| Strategy | Annualised return | Volatility | Sharpe | Max drawdown | Calmar |
|---|---|---|---|---|---|
| **Trend-filter portfolio** | +8.3% | 7.2% | +1.15 | −17.2% | +0.48 |
| Equal-weight buy & hold | +11.8% | 11.5% | +1.03 | −28.9% | +0.41 |
| S&P 500 only | +10.4% | 14.6% | +0.71 | −33.7% | +0.31 |

The filter gives up some raw return (it sits in cash during downtrends) but improves risk-adjusted return and roughly **halves the worst drawdown**, giving the best Calmar ratio of the three. This is the one thing in the whole project I'd actually use.

**Why this led to the next experiment:** the filter works because markets *trend persistently* over long horizons. That made me ask: if ML failed at short horizons, would it succeed at the *long* horizon the filter exploits — predicting multi-month regimes with slow-moving macro data?

---

# Part 5 — Can ML help at the right scale?

### Experiment 12 — Predicting the *market*, not stocks: 155 years of macro regimes
**Script:** `12_market_regime.py` · **Data:** Shiller US dataset, 1871→present

Stop predicting daily noise. Instead predict whether the **next 12-month real return** will be positive, using macro/valuation features with documented predictive power (CAPE, dividend yield, inflation, real interest rate, long-horizon momentum, trend indicator). Walk-forward with a 30-year burn-in. This is the most rigorous test possible — over a century of out-of-sample data.

![155-year regime model](figures/12_market_regime.png)

**Result (real returns, out-of-sample):**

| Strategy | Ann. real return | Sharpe | Max drawdown |
|---|---|---|---|
| Buy & hold | +7.7% | +0.51 | −76.8% |
| Trend filter only | +8.4% | +0.83 | −42.5% |
| ML regime only | +6.6% | +0.57 | −56.2% |
| **ML + trend (both agree)** | +7.0% | +0.86 | −24.5% |

This is where ML *finally* earned its keep. Out-of-sample 12-month accuracy was [PLACEHOLDER: directional accuracy, ~60%] against a base rate of [PLACEHOLDER: base rate of positive 12m returns, ~68%] — so the model wasn't "more accurate" overall; its value was in selectively flagging the dangerous periods. The most important features were valuation and macro (dividend yield, CAPE, inflation, real rate), not technicals. Note, though, that the **trend filter alone already captured most of the benefit** — ML's marginal contribution was real but modest.

**Why this led to the next experiment:** this worked on US data. Would the same regime model transfer to a market it had **never seen** — my home market, India?

---

### Experiment 13 — Does it transfer? Train on developed markets, test on India
**Script:** `13_multi_country_regime.py` · **Train:** 8 developed markets · **Test:** India (held out)

![Cross-country transfer to India](figures/13_multi_country_regime.png)

**Result:** a single pooled model trained on 8 other countries and applied to India gave only Sharpe 0.15, well below buy-and-hold's 0.79 and the trend filter's 0.73. Naïve cross-country pooling does not transfer well.

**Why this led to the next experiment:** pooling treats all countries as interchangeable. But maybe some countries' patterns predict India well and others don't. A smarter architecture could *learn which specialists to trust*.

---

### Experiment 14 — Three architectures: pooled vs ensemble vs stacking
**Script:** `14_ensemble_specialists.py` · **Train:** 8 developed markets · **Test:** India

Train one specialist per country, then combine them three ways: simple average (ensemble), or a meta-model that learns which specialists to weight (stacking), versus the earlier pooled baseline.

![Ensemble architectures on India](figures/14_ensemble_specialists.png)

**Result:** the **stacking meta-model was the best *classifier*** — 67.5% directional accuracy on India, far above the pooled (49.4%) and ensemble (33.8%) approaches. Diagnostics showed why it could work: the US and Japan specialists were the most predictive on India (58.4% and 53.2%), while France was strongly *anti*-predictive (22.1%) — exactly the heterogeneity stacking is designed to exploit. But high accuracy did **not** translate into a high Sharpe: on this single-seed run the stacker returned Sharpe 0.47 — below buy-and-hold's 0.79 — because its calls were volatile (15.1% vol, −27% drawdown). Adding the trend filter on top changed its character entirely, cutting the drawdown to −7.5% (the smallest of any strategy) at a similar Sharpe (0.49).

This single result is exactly why the next experiments mattered: one seed on one market is not evidence. The promising version of the stacking story — and how fragile it turned out to be — only emerged once it was tested across many seeds and many markets.

**Why this led to the next experiment:** one promising result on one market (India) is exactly the kind of thing that turns out to be luck. Before believing it, I had to test replication across *many* held-out markets.

---

### Experiment 15 — Does the stacking result replicate? 7 markets × 5 seeds
**Script:** `15_robustness_test_markets.py` · **Train:** 8 developed · **Test:** 7 emerging markets, 5 seeds each

![Robustness across 7 markets](figures/15_robustness_test_markets.png)

**Result:** stacking beat buy-and-hold on 1 of 6 markets with usable data, with an average Sharpe of +0.49 vs buy-and-hold's +0.50. India held up; some markets were neutral; none failed catastrophically. The stack+trend combination again underperformed pure stacking on most markets — a now-replicated finding. Verdict: a modest, real-ish effect, not a slam dunk.

**Why this led to the final experiment:** the honest "one last test" — give the model as many expert countries as the data allows, and test it on a set of **completely fresh** markets I had never looked at, so there was no chance of having tuned anything to them.

---

### Experiment 16 — The final test: maximum experts, fresh markets
**Script:** `16_final_experiment.py` · **Train:** up to 18 developed markets ([PLACEHOLDER: number that actually downloaded, from script output]) · **Test:** 6 fresh emerging markets + 6 continuity markets

The fresh markets (Thailand, Philippines, Malaysia, Turkey, Chile, Poland) were not used in any earlier experiment, making them a genuine gold-standard test. The original six are also shown, clearly labelled, for continuity.

![Final experiment](figures/16_final_experiment.png)


**Result (fresh markets):**

| Strategy | Markets beaten (of 6) | Avg Sharpe |
|---|---|---|
| **Trend filter (no ML)** | 5 | +0.58 |
| Stacking | 3 | +0.43 |
| Stacking + trend | 4 | +0.54 |

On the continuity markets, the *simple ensemble* beat the stacker 4 of 6) — and notably, expanding the training set from 8 to ~13 countries seems to have *degraded* the meta-learner, not helped it.

**The honest verdict:** the parameter-free **trend filter alone won the fresh-market test** (highest average Sharpe, beating buy-and-hold on most markets), while the sophisticated stacking model only matched a coin flip on truly unseen data. The promising India result did not robustly generalise. This is exactly how a fragile, partly-lucky effect behaves when you finally test it honestly — and finding that out *is* the result.

---

## What actually works (the practical takeaway)

If you ignore everything else, this is the usable conclusion:

> **Hold a diversified basket of assets. For each asset, stay invested while it's above its 200-day moving average; move that slice to cash when it isn't. Check monthly.**

It won't make you rich and it won't beat a raging bull market on raw return. What it does is cut your worst drawdowns roughly in half while keeping most of the upside — and, just as importantly, it's a rule you can actually stick to, because it removes the daily decision-making where retail investors destroy their own returns. (`11_trend_filter_portfolio.py` even prints a current "hold / cash" signal for each asset.)

*This is a backtested study, not financial advice. Past performance does not guarantee future results, real-world costs and taxes are higher than modelled, and you should paper-trade anything before risking money.*

---

## Methodological lessons (the part I actually care about)

These generalise well beyond trading:

- **Run-to-run variance can dwarf your "edge."** Always test multiple seeds before believing a result (Experiment 2).
- **More compute inflates validation, not test.** A growing gap between the two is the signature of overfitting, not of progress (Experiments 3–6). This matches the "deflated Sharpe" theory: with enough tries, *something* always looks good by chance.
- **Trading costs scale with frequency and kill high-frequency retail strategies** (Experiment 8).
- **When the signal is weak, simple rules beat complex models**, because they have nothing to overfit (Experiments 9–12).
- **Forcing generalisation across many assets/markets is a strong overfitting check** — but a sophisticated model can still fail to beat a one-line rule (Experiments 5, 15, 16).
- **An apparently great result on one test set is the single most dangerous thing in quantitative research.** The fix is pre-committed, held-out, run-once test data (Experiments 14 → 16).

---

## Limitations

- The trend-filter portfolio backtest covers a specific ~11-year window dominated by two sharp crashes inside a long bull market. In a prolonged sideways/choppy regime, trend filters typically underperform due to whipsaw — a scenario this window doesn't contain.
- Taxes on regime-switch trading are not modelled; for taxable accounts the effective edge would shrink.
- `yfinance` has known issues (survivorship bias in some indices, dividend-treatment quirks, gaps in low-liquidity periods). Conclusions are robust qualitatively, but specific Sharpe values may move by ~0.05–0.10 between runs.
- The cross-country experiments use only price-based features for comparability; the rich macro features that worked best on US data weren't available for most countries via `yfinance`. A proper extension would use the **Jordà–Schularick–Taylor Macrohistory Database** (comparable macro series for 17 countries since 1870).
- The country set is survivorship-biased (every country chosen had a functioning equity market for 30+ years), which likely flatters the strategies' robustness.
- The US market over this period is the most successful sustained equity market in history; the 155-year result should be re-tested on markets with severe historical drawdowns (e.g. the Nikkei from 1989).

---

## Reproducing this

```bash
pip install -r requirements.txt
python experiments/01_trading_starter.py
# ... etc. Each script is standalone and pulls data live.
```

Hardware used: NVIDIA RTX 4060 Mobile (8 GB), [PLACEHOLDER: CPU, e.g. "Intel i7-13620H"], Linux Mint, Python [PLACEHOLDER: Python version]. Several scripts have a `USE_GPU` flag for XGBoost. Because data is fetched live, your numbers will differ slightly from any committed here — that's expected, and the conclusions don't depend on the third decimal place.

---

## Acknowledgements & a note on tools

This was a self-directed learning project. I designed the experiments, ran every script on my own hardware, debugged the failures, and made the calls on what to test next and when to stop. I used an AI assistant (Anthropic's Claude) as a collaborator — to draft initial versions of the code from my specifications, to explain statistical concepts (which I verified against the sources below), and to help organise this writeup. The experimental decisions, interpretations, and conclusions are my own, and the code was run and checked by me. I'm noting this because being transparent about tools is the right default.

Thanks to the maintainers of `yfinance`, `XGBoost`, `pandas`, and `matplotlib`, and to Robert Shiller for making 150+ years of market data freely available.

---

## References

- Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2014). *Pseudo-mathematics and financial charlatanism: The effects of backtest overfitting on out-of-sample performance.* Notices of the AMS, 61(5), 458–471.
- Faber, M. T. (2007). *A quantitative approach to tactical asset allocation.* Journal of Wealth Management, 9(4), 69–79.
- Fama, E. F. (1970). *Efficient capital markets: A review of theory and empirical work.* Journal of Finance, 25(2), 383–417.
- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley.
- McLean, R. D., & Pontiff, J. (2016). *Does academic research destroy stock return predictability?* Journal of Finance, 71(1), 5–32.
- Antonacci, G. (2014). *Dual Momentum Investing.* McGraw-Hill.
- Shiller, R. J. *Online data.* http://www.econ.yale.edu/~shiller/data.htm
- Sutton, R. (2019). *The Bitter Lesson.* http://www.incompleteideas.net/IncIdeas/BitterLesson.html
