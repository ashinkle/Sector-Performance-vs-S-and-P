# Macro-Aware Sector Rotation: Can Machine Learning Beat the S&P 500?

**GSBA 594 – AI & Machine Learning in Business Analytics** · Adam Shinkle · [University of San Diego]

## Overview

This project tests whether macroeconomic indicators and price-based signals can identify which S&P 500 sector will outperform the market next month, and whether a portfolio built on those predictions can beat simply holding the S&P 500 (SPY).

Per-sector machine learning models (Ridge regression, Random Forest, Neural Network) are trained with walk-forward validation from 2010 to 2026. Their predictions are turned into several portfolios: top-5 sector portfolios with different weighting schemes, core-satellite portfolios that keep most of the money in SPY, and portfolios that rotate sectors around predicted Federal Reserve rate moves.

**Main finding:** no model or strategy reliably beat SPY. Model predictions had essentially zero correlation with actual outcomes, and every sector-based portfolio trailed SPY on return. Core-satellite portfolios did trim drawdowns slightly. The Fed's moves were predictable (AUC up to 0.91), but that predictability did not translate into sector profits.

## Problem and Stakeholders

Sector rotation (shifting money toward the sectors expected to do best) is a popular idea, but beating a broad index consistently is notoriously hard. 

| Stakeholder | Why they care |
|---|---|
| Individual investors | Should they hold an index fund or pay for or attempt rotation strategies? |
| Financial advisors | Can macro data justify tactical sector tilts for clients? |
| Portfolio managers | Do macro signals add value beyond the benchmark after costs? |

**Implication:** macro data may be more useful for understanding risk than for picking winning sectors.

## Data

| Source | What | Frequency | Period |
|---|---|---|---|
| Yahoo Finance (`yfinance`) | Adjusted close prices: SPY + 11 sector ETFs (XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV, XLY) | Daily | 1999–2026 (XLRE from 2015, XLC from 2018) |
| FRED (`pandas-datareader`) | VIX, 10Y–2Y yield curve, WTI crude oil, 3-month T-bill, fed funds rate, CPI | Daily / monthly | 1998–2026 |
| FRED | Daily fed funds rate (DFF) and unemployment rate (UNRATE), used in the Fed-prediction cells | Daily / monthly | 1998–2026 |

**Avoiding look-ahead bias:** monthly macro series are lagged to their publication timing (fed funds by 1 month, CPI by 2 months, unemployment by 1 month) and merged onto trading days with `merge_asof` so each date only sees data that was already public.

## Methodology

1. **Features:** macro indicators (levels and changes) plus sector technical indicators (momentum, relative strength, volatility, moving-average distance, RSI).
2. **Target:** each sector's next-month (21 trading day) return minus SPY's return (`Target_Excess_Ret_vs_SPY`).
3. **Models:** a separate Ridge regression, Random Forest, and Neural Network (MLP) for each sector.
4. **Validation:** walk-forward from 2010. Each year the models train only on earlier years. Month-end rows are used to avoid overlapping 21-day windows.
5. **Evaluation:** out-of-sample RMSE and information coefficient (correlation of prediction vs. actual), then portfolio backtests against SPY.
6. **Portfolios tested:** Top-5 sectors (equal, rank-weighted, softmax-weighted), core-satellite blends of SPY and the top-2 sectors, and Fed-move-based sector rotation.

## Results (out-of-sample, 2010–2026)

### 1. Prediction skill and Top-5 portfolios

| | Info. coefficient | Ann. return | Volatility | Return/Vol | Max drawdown |
|---|---|---|---|---|---|
| **SPY** | n/a | 14.81% | 14.80% | 1.00 | −19.78% |
| Ridge, Top-5 equal | −0.035 | 13.17% | 15.02% | 0.88 | −19.30% |
| Random Forest, Top-5 equal | −0.010 | 12.61% | 14.38% | 0.88 | −18.27% |
| Neural Net, Top-5 equal | −0.019 | 12.09% | 15.02% | 0.80 | −20.23% |
| Random Forest, rank-weighted | | 13.67% | 14.86% | 0.92 | −19.85% |
| Random Forest, softmax-weighted | | 14.41% | 15.53% | 0.93 | −20.99% |

Overweighting the top picks (rank and softmax weighting) narrows the gap to SPY but never closes it. *Return/Vol here is return divided by volatility, with no risk-free adjustment.*

### 2. Core-satellite portfolios (SPY core + top-2 predicted sectors, net of 5 bps costs)

| Portfolio | Ann. return | Sharpe* | Max drawdown | Tracking error |
|---|---|---|---|---|
| SPY only | 14.81% | 0.91 | −19.78% | 0.0% |
| 90 / 10 | 14.55% | 0.90 | −17.92% | 1.0% |
| 80 / 20 | 14.27% | 0.88 | −17.88% | 2.0% |
| 70 / 30 | 13.98% | 0.87 | −17.85% | 3.0% |
| 60 / 40 | 13.68% | 0.84 | −17.82% | 4.1% |
| SPY 50–70%, conviction-scaled | 13.65% | 0.84 | −17.90% | 4.1% |

*Sharpe measured against the 3-month T-bill rate. Max drawdown is calculated on monthly returns.

A **conviction check** found no support for scaling the sector allocation by model confidence: the satellite's next-month return minus SPY was −0.16% in low-conviction months, −0.07% in medium, and −0.39% in high-conviction months.

### 3. Macro conditions and the Federal Reserve

- **Macro "playbook":** only 26 of 54 sector/condition patterns kept the same sign in both 1999–2014 and 2015+, about what chance would produce.
- **Predicting a Fed hike within 3 months** (logistic regression, 200 out-of-sample months, 44 followed by a hike):

| Feature set | AUC |
|---|---|
| Market only (T-bill spread) | 0.748 |
| Economy only | 0.784 |
| Everything | 0.912 |

- **Rotating 30% into two sectors ahead of predicted Fed moves:** 13.65% a year vs. 14.07% for SPY (Sharpe 0.87 vs. 0.89).
- **Flagging each actual move the month before** (2010–2026, 19 hikes and 10 cuts):

| Method | Hikes caught | Cuts caught | Hike false alarms | Cut false alarms |
|---|---|---|---|---|
| Economy + Fed momentum | 18/19 | 7/10 | 73 | 24 |
| Plus T-bill spread | 18/19 | 7/10 | 80 | 5 |
| Naive (repeat last move) | 4/19 | 3/10 | 15 | 7 |

The models catch nearly every hike but also raise many false alarms. Predicting the Fed turned out to be easier than profiting from it.

*Results will shift slightly if the notebook is re-run later, because the data download always pulls through the latest available date.*

## How to Run

```bash
pip install yfinance pandas pandas-datareader numpy scikit-learn matplotlib seaborn
```

1. Clone the repository and open `Final_Project_Adam_Shinkle.ipynb` in Jupyter.
2. Choose **Kernel → Restart & Run All**. Later cells depend on variables from earlier ones, so run them in order.
3. An internet connection is required for the first run (Yahoo Finance and FRED). Downloaded data is saved to `data/`.
4. The walk-forward modeling cell (Cell 5) takes roughly 3 minutes.

| Cell | What it does |
|---|---|
| 1 | Package setup |
| 2 | Downloads and merges price and macro data |
| 3 | Sector performance vs. SPY since inception |
| 4 | Feature engineering, targets, correlation heatmap |
| 5 | Per-sector Ridge, Random Forest, Neural Net; walk-forward test; Top-5 backtest |
| 6 | Equal, rank, and softmax weighting schemes |
| 7 | All models under all weighting schemes |
| 8 | Core-satellite portfolios and conviction test |
| 9 | Macro-condition "playbook" |
| 10 | Predicting Fed hikes within 3 months |
| 11 | Rotating sectors ahead of expected Fed moves |
| 12 | Flagging each actual hike or cut one month ahead |

## Repository Structure

```
├── Final_Project_Adam_Shinkle.ipynb    # full analysis
├── data/
│   ├── raw_etf_prices.csv              # daily ETF prices (Yahoo Finance)
│   ├── master_market_macro_data.csv    # prices + lagged macro data
│   └── ml_ready_panel_data.csv         # sector-level features and targets
├── [presentation file]                 # final presentation
└── README.md
```

## Data Dictionary

### `master_market_macro_data.csv` (daily)

| Column | Description | Source |
|---|---|---|
| Date (index) | Trading date | Yahoo Finance |
| SPY | S&P 500 ETF, adjusted close | Yahoo Finance |
| XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV, XLY | Sector ETF adjusted close (materials, communication services, energy, financials, industrials, technology, consumer staples, real estate, utilities, health care, consumer discretionary) | Yahoo Finance |
| VIX | CBOE volatility index (VIXCLS) | FRED |
| Yield_Curve_10Y2Y | 10-year minus 2-year Treasury spread, % points (T10Y2Y) | FRED |
| Crude_Oil_WTI | WTI crude oil price, $/barrel (DCOILWTICO) | FRED |
| Risk_Free_3M_Tbill | 3-month Treasury bill rate, % annualized (DTB3) | FRED |
| Fed_Funds_Rate | Effective fed funds rate, monthly (FEDFUNDS), lagged 1 month | FRED |
| CPI_Inflation | Consumer price index level (CPIAUCSL), lagged 2 months | FRED |

### `ml_ready_panel_data.csv` (one row per sector per day)

| Column | Description |
|---|---|
| Sector | ETF ticker |
| VIX_Level / VIX_1M_Chg | VIX level / 21-day change |
| Yield_Curve_Level / Yield_Curve_3M_Chg | 10Y–2Y spread level / 63-day change |
| Oil_1M_PctChg / Oil_3M_PctChg | WTI oil % change over 21 / 63 trading days |
| FedFunds_Level / FedFunds_3M_Chg | Fed funds level / 63-day change |
| CPI_YoY_Inflation | CPI year-over-year change, % |
| CPI_3M_Momentum | 63-day change in CPI year-over-year inflation |
| Ret_1M / Ret_3M / Ret_6M | Sector return over 21 / 63 / 126 trading days |
| Rel_Strength_vs_SPY_1M | Sector 1-month return minus SPY 1-month return |
| Vol_21D | 21-day realized volatility, annualized |
| Dist_MA50 / Dist_MA200 | Percent distance of price from 50 / 200-day moving average |
| RSI_14 | 14-day relative strength index |
| **Target_Fwd_21D_Ret** | Sector return over the next 21 trading days |
| **Target_Excess_Ret_vs_SPY** | Target_Fwd_21D_Ret minus SPY's next-21-day return (**main prediction target**) |
| Target_Beat_SPY | 1 if the sector beat SPY over the next 21 days, else 0 |

### Model output (`results_df`, created in the notebook)

| Column | Description |
|---|---|
| Pred_Ridge / Pred_RF / Pred_NN | Out-of-sample predicted excess return vs. SPY from each model |

## Limitations

- **Mostly a bull market:** 2010–2026 was strongly favorable to the S&P 500, which makes any sector tilt harder to justify.
- **No significance tests:** results are single historical paths. Differences of 1% a year or less between strategies are not statistically tested.
- **Fixed hyperparameters:** Ridge alpha, Random Forest depth, network size, and the softmax temperature (0.005) were set by hand, not tuned with cross-validation.
- **Trading costs:** the Top-5 backtests (Cells 5–7) ignore costs. Cells 8, 11, and 12 include 5 bps.
- **Two Sharpe definitions:** Cells 5–7 report return divided by volatility. Cells 8 onward subtract the T-bill rate.
- **Drawdowns** are measured on month-end returns and understate intramonth declines.
- **Sector reclassification:** XLC (2018) and XLRE (2015) have short histories, and the 2018 GICS reclassification changed what several sectors contain.
- **T-bill spread feature:** in the Fed-prediction models it reflects what the bond market already expects, which helps explain the high AUC.

## Future Work

- Predict risk (drawdowns, volatility) rather than returns, and use it to size SPY exposure.
- Add bonds and gold so macro indicators have more to work with.
- Add text analytics on Federal Reserve statements.
- Test results with bootstrap confidence intervals and random-pick benchmarks.
