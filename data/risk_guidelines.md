# Enterprise Market Risk Policy, Regulatory Guidelines & 10-K Risk Disclosures

## Section 1: Internal Market Risk Governance & VaR Limits (Apex Capital Policy MR-2026-04)

### 1.1 Value at Risk (VaR) Thresholds & Escalation Triggers
Apex Institutional Capital monitors multi-asset portfolio market risk daily on a 1-day holding period using both Historical Simulation (252-day rolling window) and Parametric Variance-Covariance methodologies across a $10,000,000 benchmark multi-asset book.

- **95% Confidence 1-Day VaR (Soft Warning Limit):** Maximum **1.50% of Portfolio NAV** ($150,000 on a $10M book). Breaches trigger an intraday Risk Desk review and position concentration check.
- **99% Confidence 1-Day VaR (Hard Risk Limit):** Maximum **2.50% of Portfolio NAV** ($250,000 on a $10M book). Any breach requires mandatory Chief Risk Officer (CRO) sign-off within 4 business hours and position reduction or delta-hedging within T+1.
- **Methodological Divergence Rule:** Whenever Parametric VaR and Historical Simulation VaR diverge by more than **25%**, the Risk Committee mandates an investigation into fat tails, skewness, and volatility clustering, using the higher (more conservative) figure for capital allocation.

### 1.2 Derivatives & Black-Scholes Option Greeks Risk Limits
For portfolios holding listed or OTC equity index options, strict first- and second-order Greek limits apply:

- **Net Portfolio Delta:** Must remain within **-35% to +85%** of total portfolio NAV equity-equivalent exposure unless an explicit macro-hedge exemption is granted.
- **Gamma Concentration Limit:** Net portfolio dollar gamma for a 1% spot move may not exceed **0.75% of NAV**. High negative gamma (short optionality) near expiration requires automated stop-loss delta rebalancing.
- **Vega Exposure Limit:** Total portfolio Vega must not exceed **$35,000 per 1 percentage point (100 bps) move in implied volatility** (0.35% of NAV).
- **Theta Bleed Budget:** Daily net option time decay (Theta) on long-volatility tail hedges is capped at **2.0 bps of NAV per trading day** ($2,000/day on $10M NAV).
- **Rho Sensitivity:** Interest-rate sensitivity on long-dated options must be aggregated alongside fixed-income duration risk when evaluating yield curve shocks.

### 1.3 Mandatory Stress Testing & Tail-Risk Scenarios
All trading and multi-asset desks must run standardized historical and hypothetical stress shocks weekly and report P&L impact against Tier-1 Risk Capital:

1. **Severe Equity Market Shock (-15% Spot Drop):** Simulates a rapid risk-off equity drawdown with cross-asset beta contagion. Maximum acceptable unhedged portfolio loss is **-10.0% of NAV**.
2. **Parallel Interest Rate Spike (+200 bps):** Models hawkish central bank tightening and bond duration repricing alongside growth-equity multiple compression. Maximum acceptable portfolio drawdown is **-6.5% of NAV**.
3. **Implied Volatility Surge (2.0x Vol Shock):** Models VIX doubling (e.g., 16% to 32%) accompanied by correlation convergence toward 1.0 across risk assets. Short-vega exposures losing more than **-5.0% of NAV** must immediately add protective out-of-the-money calls or puts.
4. **Combined Stagflation / Liquidity Crunch (-15% Equity, +200 bps Rates, 2.0x Volatility):** Total drawdown exceeding **-15.0% of NAV** triggers the Contingency Funding & De-risking Playbook.

---

## Section 2: Basel III / FRTB Market Risk Regulatory Guidelines (BCBS Framework)

### 2.1 Fundamental Review of the Trading Book (FRTB) Standards
Under the Basel Committee on Banking Supervision (BCBS) Minimum Capital Requirements for Market Risk:

- **Expected Shortfall & Tail Risk Calibration:** While traditional Basel 2.5 relied on 99% 10-day VaR, FRTB transitions internal models toward Expected Shortfall (ES) at the **97.5% confidence level** calibrated to a period of significant financial stress, ensuring tail events beyond the VaR quantile are adequately capitalized.
- **Liquidity Horizons:** Risk factors are mapped to five regulatory liquidity horizons (10, 20, 40, 60, and 120 trading days). Large-cap developed equities (e.g., SPY, QQQ) fall under the 10-day horizon, investment-grade sovereign rates under 10 days, high-yield credit spreads under 40–60 days, and illiquid structured credit under 120 days.
- **Non-Modellable Risk Factors (NMRFs):** Risk factors lacking sufficient verifiable real-price observations must be capitalized separately using stressed scenarios rather than diversification-benefiting internal models.

### 2.2 VaR Backtesting Traffic-Light Framework
Regulatory capital multipliers depend on the number of daily P&L losses exceeding the 99% 1-day VaR forecast over the trailing 250 trading days:

- **Green Zone (0 to 4 exceptions):** Model is statistically well-calibrated; standard capital multiplier (k = 3.0) applies.
- **Amber Zone (5 to 9 exceptions):** Potential underestimation of volatility or correlation breakdown; progressive add-on penalty applies (plus-factor from 0.40 to 0.85) and supervisory model review is initiated.
- **Red Zone (10 or more exceptions):** Model fails regulatory validation; automatic supervisory intervention, multiplier increases to 4.0, and desk may be forced onto the Standardized Approach.

---

## Section 3: SEC Form 10-K Risk Factor & Quantitative Market Risk Excerpts (Item 1A & Item 7A)

### 3.1 Equity Price & Technology Concentration Risk (Item 1A Excerpt)
"Our investment portfolio maintains concentrated exposure to large-capitalization U.S. equities and semiconductor/AI infrastructure issuers (including NVDA, MSFT, and AAPL). A sustained 15% or greater correction in equity valuations, driven by macroeconomic tightening, earnings deceleration, or multiple compression, would materially reduce portfolio net asset value and trigger collateral margin calls on leveraged derivative overlays."

### 3.2 Interest Rate & Fixed Income Duration Risk (Item 7A Excerpt)
"We hold long-duration U.S. Treasury securities (TLT) and high-yield corporate credit instruments (HYG) to balance equity beta. Long-duration Treasuries exhibit an effective modified duration of approximately 16.5 years; consequently, a sudden +200 basis point upward shift in the yield curve could result in mark-to-market losses exceeding 25% to 30% on the long-duration bond sleeve, partially offsetting diversification benefits if equity and bond correlations turn positive during inflationary shocks."

### 3.3 Volatility Regime Shifts & Derivative Hedging Risk (Item 7A Excerpt)
"While index options and gold allocations (GLD) provide convex downside protection during acute market dislocations, rapid spikes in implied volatility (2x baseline levels) increase option replacement costs and widen bid-ask spreads. Conversely, if the portfolio carries net short optionality or unhedged negative gamma during gap-down opens, realized losses may exceed linear delta or parametric Gaussian VaR estimates."
