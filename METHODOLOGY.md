# 📐 Quantitative Methodology Note: Short-Term Multi-CFD Momentum Radar

**Engine**: TypeSafe Jev System One (`jev-latest`, `jev-1.14.0`)  
**Data Infrastructure**: OANDA v20 Live Institutional CFD Feeds (Zero-Lag 24/5 Stream, Primary) & TradingView Scanner  
**Asset Universe**: 24-Hour Continuous Benchmark CFD Instruments:
- S&P 500 (`SPX500_USD` / `SP:SPX`)
- Nasdaq 100 (`NAS100_USD` / `NASDAQ:NDX`)
- Russell 2000 (`US2000_USD` / `TVC:RUT`)
- Nikkei 225 (`JP225_USD` / `TVC:NI225`)
- USD/JPY Foreign Exchange (`USD_JPY` / `FX:USDJPY`)
- 10-Year US Treasury (`USB10Y_USD` / `TVC:US10Y`)
- WTI Crude Oil (`WTICO_USD` / `TVC:USOIL`)
- Brent Crude Oil (`BCO_USD` / `TVC:UKOIL`)
**Deployment**: Serverless FastAPI Python Engine on Vercel & Real-Time Interactive Streamlit Radar

---

## 1. Executive Overview & System Architecture

The **Global Multi-CFD Momentum Radar** is a dual-layer quantitative decision architecture. It combines **continuous mathematical feature extraction** across multi-horizon market microstructure with **TypeSafe Jev System One** models to produce probabilistic tactical judgments (`STRONG_LONG`, `LEAN_LONG`, `NEUTRAL`, `LEAN_SHORT`, `STRONG_SHORT`) with Bayesian-calibrated continuation probabilities.

**Data Feed Policy ("Always Use OANDA")**: The system prioritizes OANDA v20 institutional streaming live feeds with zero latency. Every 1-minute candle, VWAP, true range, and micro-return sequence is sourced directly from OANDA CFD instruments with continuous 24/5 liquidity.

```mermaid
flowchart TD
    subgraph MarketFeeds ["1. Real-Time OANDA Institutional Data Feeds (Always Use OANDA)"]
        SPX["S&P 500 CFD (SPX500_USD)"]
        NDX["Nasdaq 100 CFD (NAS100_USD)"]
        RUT["Russell 2000 CFD (US2000_USD)"]
        NI225["Nikkei 225 CFD (JP225_USD)"]
        USDJPY["USD/JPY FX Pair (USD_JPY)"]
        TNX["10Y Treasury Note (USB10Y_USD)"]
        OIL["Crude Oil (WTICO_USD / BCO_USD)"]
    end

    subgraph FeatureEngineering ["2. Mathematical Feature Engineering"]
        VWAP["Anchored Session VWAP & ATR-z Spread"]
        MOM["Multi-Scale Momentum Z-Scores (3b, 6b, 12b)"]
        RSI["14-Period Smoothed Wilder RSI"]
        TVRating["TradingView Multi-Indicator Rating (-1.0 to +1.0)"]
        RVOL["Relative Volume (RVOL) Flow"]
    end

    subgraph DecisionLayer ["3. TypeSafe Jev System One Decision Engine"]
        StatePrompt["Structured Quantitative State Prompt"]
        JevAPI["TypeSafe Jev System One (jev-latest)"]
        Choice["Tactical Action Choice (BUY / SELL / HOLD)"]
        Noul["Probabilistic Continuation Metric (0.0 to 1.0)"]
    end

    subgraph ExecutionLayer ["4. Web Radar & Alert Delivery"]
        VercelAPI["Serverless FastAPI on Vercel"]
        Dashboard["Interactive Glassmorphism Dashboard"]
        TVWebhook["Pine Script Alert Webhook Bridge"]
    end

    MarketFeeds --> FeatureEngineering
    FeatureEngineering --> StatePrompt
    StatePrompt --> JevAPI
    JevAPI --> Choice & Noul
    Choice & Noul --> VercelAPI
    VercelAPI --> Dashboard & TVWebhook
```

---

## 2. Mathematical Feature Engineering

Raw tick and candle data are converted into scale-invariant, normalized state representations to eliminate price-level bias and heteroskedasticity.

### 2.1 Anchored Session VWAP & Volatility Distance ($Z_{VWAP}$)
Intraday fair value is anchored to the opening tick of the session using Volume-Weighted Average Price:

$$\text{VWAP}_t = \frac{\sum_{i=1}^{t} P_{\text{typical}, i} \cdot V_i}{\sum_{i=1}^{t} V_i}$$

where $P_{\text{typical}} = \frac{\text{High} + \text{Low} + \text{Close}}{3}$.

To measure market stretch independent of asset denomination, the distance between current close $P_t$ and $\text{VWAP}_t$ is normalized by the 14-period Average True Range ($\text{ATR}_{14}$):

$$Z_{\text{VWAP}} = \frac{P_t - \text{VWAP}_t}{\text{ATR}_{14} + \epsilon}$$

* **$Z_{\text{VWAP}} > +1.5\sigma$**: Extended upside momentum (continuation risk increases; pullback risk emerges).
* **$-0.5\sigma \le Z_{\text{VWAP}} \le +0.5\sigma$**: Equilibrium zone (trend-following re-test entries).
* **$Z_{\text{VWAP}} < -1.5\sigma$**: Breakdown impulse (bearish momentum acceleration).

---

### 2.2 Volatility-Adjusted Multi-Scale Momentum ($Z_{\text{mom}}$)
Short-term momentum is calculated across three lookback horizons corresponding to micro-tactical timeframes:
* **3-bar micro-burst**: $15\text{m}$ on a $5\text{m}$ chart
* **6-bar session momentum**: $30\text{m}$ on a $5\text{m}$ chart
* **12-bar cycle trend**: $60\text{m}$ on a $5\text{m}$ chart

Logarithmic returns are normalized using Garman-Klass realized daily volatility ($\sigma_{GK}$):

$$\sigma_{GK}^2 = \frac{1}{N} \sum_{i=1}^{N} \left[ 0.5 \left(\ln \frac{H_i}{L_i}\right)^2 - (2\ln 2 - 1) \left(\ln \frac{C_i}{O_i}\right)^2 \right]$$

$$Z_{\text{mom}, h} = \frac{\ln(C_t / C_{t-h})}{\sigma_{GK} \sqrt{h}}$$

---

### 2.3 TradingView Multi-Indicator Technical Rating ($\text{Rating}_{TV}$)
The system extracts TradingView’s real-time quantitative consensus score $\in [-1.0, +1.0]$, aggregating:
* **16 Moving Average Filters**: Exponential (EMA 10, 20, 30, 50, 100, 200), Simple (SMA), Hull MA, and Ichimoku Baseline.
* **11 Momentum Oscillators**: 14-period RSI, Stochastic %K/%D, MACD Histogram, Commodity Channel Index (CCI20), Average Directional Index (ADX), and Awesome Oscillator.

$$\text{Rating}_{TV} = w_{MA} \cdot \text{Score}_{MA} + w_{Osc} \cdot \text{Score}_{Osc}$$

| Score Range | Technical Classification | Color Mapping |
| :--- | :--- | :--- |
| $+0.50 \text{ to } +1.00$ | **STRONG BUY** | Emerald Neon (`#00ff88`) |
| $+0.10 \text{ to } +0.49$ | **BUY** | Pine Green (`#22c55e`) |
| $-0.09 \text{ to } +0.09$ | **NEUTRAL** | Amber Gold (`#ffd166`) |
| $-0.49 \text{ to } -0.10$ | **SELL** | Bright Red (`#ef4444`) |
| $-1.00 \text{ to } -0.50$ | **STRONG SELL** | Crimson Neon (`#ff4d6d`) |

---

### 2.4 Relative Volume (RVOL)
Measures institutional flow intensity compared to a 20-period moving average:

$$\text{RVOL}_t = \frac{V_t}{\frac{1}{20} \sum_{i=0}^{19} V_{t-i}}$$

$\text{RVOL} > 1.5\times$ indicates high-conviction institutional participation during breakouts or breakdowns.

---

## 3. TypeSafe Jev System One Decision Engine

Instead of rigid linear rules or brittle black-box weights, the synthesized feature vector is converted into a **structured state representation** passed to **TypeSafe Jev System One** (`https://api.typesafe.ai/v1/systemone`).

### 3.1 State Representation Prompt
```text
CFD Asset: S&P 500 (SPX) (TradingView Symbol: SP:SPX, 5m horizon).
TradingView CFD Price: $7,716.94.
TradingView CFD VWAP: $7,714.25 (Distance: +0.65 ATRs).
TradingView 14-RSI: 53.9.
TradingView Technical Rating: STRONG BUY (+0.60).
Micro-Momentum: 3-bar=+0.22%, 6-bar=+0.18%. Session Return: +0.60%.
```

### 3.2 Decision Questions & Primitives
Jev evaluates two formal System One primitives:

1. **Primitive: `choice` (`tactical_action`)**
   * *Instructions*: "Determine tactical positioning for the next 15-30 minutes based on TradingView CFD momentum, VWAP deviation, and technical ratings."
   * *Options*:
     * `BUY_LONG`: Bullish momentum acceleration above VWAP with upside volume flow.
     * `SELL_SHORT`: Bearish breakdown acceleration below VWAP with liquidation flow.
     * `HOLD_CASH`: Mean-reverting consolidation, equilibrium chop, or ambiguous momentum.

2. **Primitive: `noul` (`prob_continuation`)**
   * *Instructions*: "Will price close higher over the next 3 bars?"
   * *Output*: Continuous probability $P(\text{Up}) \in [0.0, 1.0]$.

### 3.3 Multi-Horizon Forward Trend Signal Framework (1-Minute Input Interval)

When operating on high-frequency 1-minute input candles, the decision engine forecasts across three concurrent forward horizons:

1. **5-Minute Forward Signal ($t+5$ bars ahead)**:
   * Focus: Ultra-short micro-burst continuation vs immediate pullback risk.
   * Primitive: `choice` (`signal_5m_action`) with criteria `[STRONG_LONG, LEAN_LONG, NEUTRAL, LEAN_SHORT, STRONG_SHORT]`.
   * Primitive: `noul` (`prob_up_5m`) returning continuous $P(\text{Up}_{5m})$.

2. **10-Minute Forward Signal ($t+10$ bars ahead)**:
   * Focus: Microstructure session momentum cycle and VWAP deviation confirmation.
   * Primitive: `choice` (`signal_10m_action`) with criteria `[STRONG_LONG, LEAN_LONG, NEUTRAL, LEAN_SHORT, STRONG_SHORT]`.
   * Primitive: `noul` (`prob_up_10m`) returning continuous $P(\text{Up}_{10m})$.

3. **15-Minute Forward Signal ($t+15$ bars ahead)**:
   * Focus: Macro intraday trend continuation, oscillator regime, and institutional flow expansion.
   * Primitive: `choice` (`signal_15m_action`) with criteria `[STRONG_LONG, LEAN_LONG, NEUTRAL, LEAN_SHORT, STRONG_SHORT]`.
   * Primitive: `noul` (`prob_up_15m`) returning continuous $P(\text{Up}_{15m})$.

#### Multi-Horizon Alignment & Consensus Metrics:
* **`STRONG_BULLISH_ALIGNMENT`**: All 3 horizons ($5m, 10m, 15m$) exhibit directional upside probabilities $P(\text{Up}) > 0.53$.
* **`STRONG_BEARISH_ALIGNMENT`**: All 3 horizons exhibit directional downside probabilities $P(\text{Up}) < 0.47$.
* **`DIVERGENT_CHOP / NEUTRAL`**: Mixed signals across horizons indicating mean-reverting consolidation or micro-regime transitions.

### 3.4 Macro-Conditioned Model Variants for Equity Indices

To model macro spillover and inter-market feedback loops, the system provides two specialized cross-asset model variants for equity indices (S&P 500, Nasdaq 100, Russell 2000, Nikkei 225):

#### Model A: Full Macro Cross-Asset Model (10Y Yield + Brent Crude + WTI Crude)
* **Description**: Equity index trend signals are conditioned on real-time micro-momentum and VWAP state of **10Y Treasury Yields (`TNX`)**, **Brent Crude (`BRENT`)**, and **WTI Crude (`WTI`)**.
* **Conditioning Logic**:
  * $\uparrow TNX$ (Surging 10Y Yields) $\rightarrow$ Multiple compression drag on high-duration equity indices (`NDX`, `SPX`, `RUT`).
  * $\uparrow BRENT, \uparrow WTI$ (Surging Crude Oil) $\rightarrow$ Cost inflation & profit margin drag on equities.
  * Mathematical Prior Formulation:
    $$\text{Score}_{\text{MacroFull}} = \text{Score}_{\text{Base}} - \alpha_{\text{TNX}} \cdot Z_{\text{mom}, \text{TNX}} - \beta_{\text{Oil}} \cdot \left(\frac{Z_{\text{mom}, \text{BRENT}} + Z_{\text{mom}, \text{WTI}}}{2}\right)$$

#### Model B: Rate-Only Macro Model (10Y Yield ONLY, Excluding Crude Oil)
* **Description**: Equity index trend signals are conditioned on **10Y Treasury Yields (`TNX`) ONLY**, explicitly ignoring energy commodities (`BRENT` and `WTI`).
* **Conditioning Logic**:
  * Evaluates duration risk and discount rate pressure independent of energy shocks.
  * Mathematical Prior Formulation:
    $$\text{Score}_{\text{RateOnly}} = \text{Score}_{\text{Base}} - \alpha_{\text{TNX}} \cdot Z_{\text{mom}, \text{TNX}}$$

---

### 3.5 Dynamic USD/JPY FX vs Equity Sentiment Conditioning & Econometric Decomposition Engine for Nikkei 225

The Nikkei 225 index (`JP225_USD`) exhibits a time-varying structural dependence on two distinct macro transmission channels:
1. **USD/JPY Currency Channel (Yen Carry & Exporter Translation)**: A depreciating Yen (rising USD/JPY) boosts overseas repatriated profits for Japanese multinational exporters (Toyota, Sony, Keyence, Tokyo Electron) and incentivizes cross-border Yen carry trade leverage. Conversely, sudden Yen appreciation induces violent carry trade unwinds and equity liquidation.
2. **Global Equity Sentiment Channel (Nasdaq 100 / Tech Beta)**: Nikkei 225 constituent weightings are heavily dominated by semiconductor capital equipment and technology conglomerates (Tokyo Electron, Advantest, SoftBank Group, Lasertec, Screen Holdings). Consequently, **Nasdaq 100 (`NAS100_USD` / `NDX`)** serves as the optimal benchmark for global pure equity risk appetite, delivering significantly higher explanatory power ($R^2$) than broad indices like the S&P 500.

Because USD/JPY and US tech equity markets often co-move during global risk-on/risk-off regimes, a naive multi-variable model suffers from severe multicollinearity and conflates currency carry with pure equity sentiment. To resolve this, the system executes a **Rigorous 2-Factor Orthogonalized Decomposition & Multi-Horizon Attribution**:

---

#### 1. Gram-Schmidt Orthogonalization (Pure Equity Sentiment Isolation)
To isolate true global equity risk appetite independent of currency movements, Nasdaq 100 1-minute returns $\mathbf{r}_{\text{NDX}}$ are projected onto the orthogonal complement of USD/JPY returns $\mathbf{r}_{\text{FX}}$:

$$\gamma_{\text{NDX, FX}} = \frac{\text{Cov}\left(\mathbf{r}_{\text{NDX}}, \mathbf{r}_{\text{FX}}\right)}{\text{Var}\left(\mathbf{r}_{\text{FX}}\right) + \epsilon}$$

$$\mathbf{r}_{\text{NDX}}^{\perp}(t) = \mathbf{r}_{\text{NDX}}(t) - \gamma_{\text{NDX, FX}} \cdot \mathbf{r}_{\text{FX}}(t)$$

By mathematical construction:
$$\text{Corr}\left(\mathbf{r}_{\text{NDX}}^{\perp}, \mathbf{r}_{\text{FX}}\right) \equiv 0$$
$\mathbf{r}_{\text{NDX}}^{\perp}$ represents **Pure Equity Sentiment**, purged of any foreign exchange carry transmission.

---

#### 2. Dynamic Factor Beta Estimation
Over a rolling 45-minute window $W$, the model estimates instantaneous elasticities via Ordinary Least Squares:

$$\beta_{\text{FX}}(t) = \frac{\text{Cov}\left(\mathbf{r}_{\text{NI225}}, \mathbf{r}_{\text{FX}}\right)}{\text{Var}\left(\mathbf{r}_{\text{FX}}\right) + \epsilon}$$

$$\beta_{\text{Eq}}^{\perp}(t) = \frac{\text{Cov}\left(\mathbf{r}_{\text{NI225}}, \mathbf{r}_{\text{NDX}}^{\perp}\right)}{\text{Var}\left(\mathbf{r}_{\text{NDX}}^{\perp}\right) + \epsilon}$$

$$\alpha_{\text{Idio}}(t) = \mathbb{E}[\mathbf{r}_{\text{NI225}}] - \beta_{\text{FX}} \mathbb{E}[\mathbf{r}_{\text{FX}}] - \beta_{\text{Eq}}^{\perp} \mathbb{E}[\mathbf{r}_{\text{NDX}}^{\perp}]$$

Where:
- $\beta_{\text{FX}}$ measures Nikkei price elasticity with respect to a 1% move in USD/JPY (typically $+0.6$ to $+1.4$ for exporter-heavy Nikkei).
- $\beta_{\text{Eq}}^{\perp}$ measures Nikkei price elasticity with respect to pure, currency-neutral Nasdaq 100 tech equity sentiment ($\beta_{\text{NDX}}^{\perp}$).

---

#### 3. Exact Multi-Horizon Additive Return Attribution
For every forward horizon $\tau \in \{1m, 5m, 10m, 30m, 60m\}$, total realized Nikkei movement $\Delta_{\text{NK}}(\tau)$ is decomposed into exact additive components:

$$\Delta_{\text{FX}}(\tau) = \beta_{\text{FX}} \cdot r_{\text{FX}}(\tau)$$

$$\Delta_{\text{PureEquity}}(\tau) = \beta_{\text{Eq}}^{\perp} \cdot \left[r_{\text{NDX}}(\tau) - \gamma_{\text{NDX, FX}} \cdot r_{\text{FX}}(\tau)\right]$$

$$\Delta_{\text{Idio}}(\tau) = \Delta_{\text{NK}}(\tau) - \left[\Delta_{\text{FX}}(\tau) + \Delta_{\text{PureEquity}}(\tau)\right]$$

This enforces the strict econometric identity:
$$\Delta_{\text{NK}}(\tau) \equiv \Delta_{\text{FX}}(\tau) + \Delta_{\text{PureEquity}}(\tau) + \Delta_{\text{Idio}}(\tau)$$

Both percentage movements ($\%$) and basis point impacts ($\text{bps} = \% \times 100$) are reported alongside factor contribution shares:
$$\text{Share}_{\text{FX}}(\tau) = \frac{|\Delta_{\text{FX}}(\tau)|}{|\Delta_{\text{FX}}| + |\Delta_{\text{PureEquity}}| + |\Delta_{\text{Idio}}|} \times 100\%$$

---

#### 4. ANOVA Variance Decomposition & Explanatory Power ($R^2$)
Because the regressors $\mathbf{r}_{\text{FX}}$ and $\mathbf{r}_{\text{NDX}}^{\perp}$ are strictly orthogonal, total Nikkei return variance partitions cleanly:

$$\sigma^2_{\text{Total}} = \beta_{\text{FX}}^2 \sigma^2_{\text{FX}} + (\beta_{\text{Eq}}^{\perp})^2 \sigma^2_{\text{NDX}\perp} + \sigma^2_{\text{Idio}}$$

$$\text{Share}_{\text{Var, FX}} = \frac{\beta_{\text{FX}}^2 \sigma^2_{\text{FX}}}{\sigma^2_{\text{Total}}} \times 100\%, \quad \text{Share}_{\text{Var, PureEquity}} = \frac{(\beta_{\text{Eq}}^{\perp})^2 \sigma^2_{\text{NDX}\perp}}{\sigma^2_{\text{Total}}} \times 100\%$$

$$\text{Share}_{\text{Var, Idio}} = 100\% - (\text{Share}_{\text{Var, FX}} + \text{Share}_{\text{Var, PureEquity}})$$

$$R^2 = \frac{\beta_{\text{FX}}^2 \sigma^2_{\text{FX}} + (\beta_{\text{Eq}}^{\perp})^2 \sigma^2_{\text{NDX}\perp}}{\sigma^2_{\text{Total}}}$$

---

#### 5. Five Primary Movement Driver Regimes (Choice Primitive):
- **`FX_DOMINANT`** ($\text{Share}_{\text{FX}} \ge 55\%$): USD/JPY currency translation and Yen carry flows are the primary driver of the current move.
- **`PURE_EQUITY_SENTIMENT`** ($\text{Share}_{\text{PureEquity}} \ge 55\%$): Global tech equity risk appetite (Nasdaq 100 beta) is the primary driver.
- **`DOMESTIC_IDIOSYNCRATIC`** ($\text{Share}_{\text{Idio}} \ge 55\%$): Local Japanese alpha (BoJ policy, TSE corporate announcements, domestic earnings) is driving price action.
- **`DUAL_AMPLIFYING`**: Both USD/JPY and Pure Equity Sentiment exert directional pushes in the same direction, expanding trend velocity.
- **`CROSS_CANCELING`**: USD/JPY and Pure Equity Sentiment pull in opposing directions (e.g. Yen strengthening while tech stocks rally), inducing localized chop and spread compression.

---

#### 6. Quanto Quotation & Exporter Margin Dynamics
For traders utilizing USD-denominated Nikkei CFDs (`JP225_USD` on OANDA vs local Tokyo cash Nikkei `^N225` in JPY):
$$R_{\text{Local, JPY}} = R_{\text{USD CFD}} + R_{\text{USDJPY}}$$
The system continuously tracks the **Exporter Margin Translation Spread** (in basis points), isolating the real operational exporter profit expansion from mechanical FX denomination drift.

---

### 3.6 TypeSafe Jev System One Output Variables Architecture: Score, Choice, and Noul Operational Taxonomy

TypeSafe Jev System One replaces unconstrained text generation with typed probabilistic decision primitives. The radar synthesizes all forecasted figures through three formal primitives:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                             TYPESAFE JEV SYSTEM ONE OUTPUT PRIMITIVES                              │
├──────────────────────────┬──────────────────────────────┬──────────────────────────────────────────┤
│ PRIMITIVE TYPE           │ MATHEMATICAL DEFINITION      │ REFERENCED FORECASTED VARIABLES          │
├──────────────────────────┼──────────────────────────────┼──────────────────────────────────────────┤
│ 1. SCORE                 │ Continuous Bounded Intensity │ • momentum_conviction_score (-100 to +100│
│                          │ along an ordered scale       │ • fx_sensitivity_score (0 to 100)        │
│                          │ with peakness confidence.    │ • indicative target prices (P_exp, limits│
├──────────────────────────┼──────────────────────────────┼──────────────────────────────────────────┤
│ 2. CHOICE                │ Categorical Classification   │ • forward_1m.action, forward_10m.action  │
│                          │ picking exactly one label    │ • forward_30m.action, forward_1h.action  │
│                          │ with discrete probabilities. │ • nikkei_driver_regime (4 regimes)       │
│                          │                              │ • cross_sectional_leadership             │
├──────────────────────────┼──────────────────────────────┼──────────────────────────────────────────┤
│ 3. NOUL                  │ Continuous Truth Likelihood  │ • prob_up_1m, prob_up_10m (P_Up)         │
│                          │ P in [0.0, 1.0] without      │ • prob_up_30m, prob_up_1h                │
│                          │ separate confidence metric.  │ • prob_fx_transmission (Nikkei 225)      │
│                          │                              │ • average_prob_up                        │
└──────────────────────────┴──────────────────────────────┴──────────────────────────────────────────┘
```

#### Detailed Primitive Operational Breakdown:

1. **`Score` Primitive (Continuous Scaled Conviction & Magnitude)**:
   - **Operational Definition**: Evaluates magnitude or conviction along an ordered continuous or binned scale (e.g. extreme bearish to extreme bullish). Rather than a fragile point regression, Jev integrates likelihood over ordered criteria levels `["Extreme Bearish", "Moderate Bearish", "Neutral", "Moderate Bullish", "Extreme Bullish"]`.
   - **Outputs**: Returns continuous value $s \in [0, N-1]$ mapped to $[-100.0, +100.0]$ via $s_{\text{mapped}} = (s - 2.0) \times 50.0$, accompanied by a distribution confidence metric $C \in [0.0, 1.0]$ quantifying consensus concentration.
   - **Referenced Pipeline Figures**:
     - `momentum_conviction_score` / `conviction_score`: Master directional conviction $[-100.0, +100.0]$.
     - `fx_sensitivity_score`: Degree of USD/JPY FX influence on Nikkei 225 $[0.0, 100.0]$.
     - `indicative_forward_target_prices` ($P_{\text{expected}}, P_{\text{lower}}, P_{\text{upper}}$): Continuous price targets computed per horizon from wave volatility envelopes.

2. **`Choice` Primitive (Categorical Label Selection with Distribution)**:
   - **Operational Definition**: Selects exactly one discrete option from a predefined, mutually exclusive set of semantic criteria. Jev computes the softmax probability over all options and selects the argmax label.
   - **Outputs**: Returns chosen categorical label `choice`, classification confidence $C \in [0.0, 1.0]$, and the complete posterior probability distribution across all options `probabilities: {option_k: p_k}`.
   - **Referenced Pipeline Figures**:
     - `forward_1m.action`, `forward_10m.action`, `forward_30m.action`, `forward_1h.action`: Discrete positioning (`STRONG_LONG`, `LEAN_LONG`, `NEUTRAL`, `LEAN_SHORT`, `STRONG_SHORT`).
     - `nikkei_driver_regime`: Selected active driver regime (`FX_DOMINANT`, `EQUITY_SENTIMENT_DOMINANT`, `DUAL_REINFORCING`, `DECOUPLED_CHOP`).
     - `cross_sectional_leadership`: Inter-market relative momentum position (`TOP_TIER_OUTPERFORMER`, `MID_PACK_PARTICIPANT`, `LAGGING_UNDERPERFORMER`, `FLIGHT_TO_SAFETY_HEDGE`).

3. **`Noul` Primitive (Calibrated Single-Proposition Probability)**:
   - **Operational Definition**: Evaluates the continuous probability that a specific proposition or condition holds true ($P \in [0.0, 1.0]$).
   - **Critical Architectural Distinction**: A Noul has **NO separate confidence parameter**. The probability itself encapsulates epistemic certainty. $P = 0.50$ denotes maximal entropy / complete neutrality (50-50 tossup). $P = 0.95$ denotes near-absolute certainty of occurrence, while $P = 0.05$ denotes near-absolute certainty of non-occurrence.
   - **Referenced Pipeline Figures**:
     - `prob_up_1m, prob_up_10m, prob_up_30m, prob_up_1h` ($P_{\text{Up}}$): Exact continuous probability that the asset price closes higher at $t+\tau$ relative to current close.
     - `prob_fx_transmission` (Nikkei 225): Probability that USD/JPY FX currency momentum directly transmits into Nikkei price returns over the next 10 minutes.
     - `average_prob_up`: Composite cross-horizon probability consensus across all 4 forward horizons.

---

## 4. Cross-Market & Macro Yield Spread Engine

The radar integrates cross-market asset spreads across equities and sovereign debt:

$$\text{Tech Spread} = \text{ret}_{6}(\text{NDX}) - \text{ret}_{6}(\text{SPX})$$

$$\text{Beta Spread} = \text{ret}_{6}(\text{RUT}) - \text{ret}_{6}(\text{SPX})$$

$$\text{Bond-Equity Correlation} = \text{Sign}\left(\text{ret}_{6}(\text{TNX}) \cdot \text{ret}_{6}(\text{SPX})\right)$$

### Tactical Macro Regimes Identified:
1. **Flight-to-Safety Regime**:
   * Condition: $\text{TNX (10Y Yield)} \uparrow$ while $\text{SPX (S&P 500)} \downarrow$
   * Interpretation: Capital rotating out of risk assets due to rising discount rate pressure.
2. **Growth Reflation Regime**:
   * Condition: $\text{SPX} \uparrow$, $\text{NDX} \uparrow$, and $\text{TNX} \downarrow$
   * Interpretation: Risk-on economic expansion; equity multiple tolerance high with easing yields.
3. **Rate Pressure / Duration Drag**:
   * Condition: $\text{TNX Technical Rating} \ge +0.25$ (Yields surging)
   * Interpretation: Duration risk; headwind for high-multiple Nasdaq CFD (`NDX`).

---

## 5. nanoHUB Wave Mechanics & Continuous Matrix Exponential Forward Propagator (Supriyo Datta Framework)

To replace heuristic static lookups with continuous physical wave dynamics, the multi-horizon forward estimation engine incorporates the state-space differential wave mechanics developed by **Prof. Supriyo Datta (Purdue University)** in [*nanoHUB-U: Mathematics of Waves - Visualized with Neural Networks*](https://nanohub.org/resources/38532).

### 5.1 Market State-Space Damped Harmonic Oscillator Formulation
Market microstructure momentum is modeled as a 1st-order damped harmonic wave system driven by restoring forces and liquidity friction:

$$\frac{d\mathbf{y}}{dt} = [A] \mathbf{y}(t) + \mathbf{s}_{\text{macro}}(t)$$

where the state-space vector $\mathbf{y}(t)$ represents:

$$\mathbf{y}(t) = \begin{bmatrix} z_{\text{mom}}(t) \\ a_{\text{mom}}(t) \\ z_{\text{vwap}}(t) \end{bmatrix}$$

* $z_{\text{mom}}(t)$: Volatility-adjusted 1-minute normalized price momentum.
* $a_{\text{mom}}(t) = \frac{d z_{\text{mom}}}{dt}$: Momentum acceleration (instantaneous velocity dy/dt per 1-minute bar).
* $z_{\text{vwap}}(t) = \frac{P(t) - \text{VWAP}(t)}{\text{ATR}}$: Restoring force distance from fair value equilibrium.

### 5.2 System Matrix $[A]$ & Complex Eigenvalues ($\lambda_k$)
The $3 \times 3$ system matrix $[A]$ models natural frequency $\omega_0$, damping parameter $\gamma$, restoring stiffness $\kappa$, and accumulation rate $\beta$:

$$[A] = \begin{bmatrix} 0 & 1 & 0 \\ -\omega_0^2 & -2\gamma & -\kappa \\ \beta & 0 & -\mu \end{bmatrix}$$

* **Natural Frequency ($\omega_0$)**: Angular frequency extracted from the autocorrelation of micro-returns $\rho_1$.
* **Damping Parameter ($\gamma$)**: Energy dissipation rate / liquidity friction coefficient.
* **Complex Eigenvalues**: $\lambda_{1,2} = -\gamma \pm i \omega_d$ where damped angular frequency $\omega_d = \sqrt{|\omega_0^2 - \gamma^2|}$.
* **Quality Factor ($Q$)**: Measures wave energy retention versus dissipation:
  $$Q = \frac{\omega_0}{2\gamma}$$

### 5.3 Continuous Matrix Exponential Forward Propagator ($e^{[A]\tau}$)
The input interval remains strictly at **1-minute** ($t_{\text{interval}} = 1\text{m}$). For any target forward estimated horizon $\tau \in \{1\text{m}, 10\text{m}, 30\text{m}, 60\text{m} (1\text{h})\}$, corresponding to forward bar steps $\{1, 10, 30, 60\}$, the continuous state trajectory is computed analytically using matrix exponentials:

$$\mathbf{y}_{\text{pred}}(t+\tau) = e^{[A]\cdot (\tau \cdot \Delta t)} \mathbf{y}(t)$$

Extracting the first component $z_{\text{pred}}(\tau) = [\mathbf{y}_{\text{pred}}(t+\tau)]_1$ yields the continuous wave-propagated momentum z-score:
* **$z_{\text{pred}}(1\text{m})$**: Immediate 1-minute micro-burst continuation.
* **$z_{\text{pred}}(10\text{m})$**: Harmonic cycle crest / momentum acceleration phase.
* **$z_{\text{pred}}(30\text{m})$**: Intermediate restoring force inflection towards equilibrium.
* **$z_{\text{pred}}(1\text{h})$**: Long-wave 1-hour macro trend dissipation and steady-state decay.

### 5.4 Multi-Horizon Normal Mode Spectral Analysis & Wave Interference
Decomposing the returns curve across lookbacks ($1\text{m}, 3\text{m}, 5\text{m}, 10\text{m}, 30\text{m}, 60\text{m}$) into orthogonal normal modes yields:
* **Group Velocity ($v_g$)**: Velocity of wave energy propagation across spectral horizons $v_g = \frac{r_{1m} - r_{30m}}{29}$.
* **Phase Shift ($\Delta \phi$)**: Angular shift between micro-mode ($1\text{m}$) and macro-mode ($30\text{m}$):
  $$\Delta \phi = \arccos\left(\frac{\mathbf{v}_{\text{micro}} \cdot \mathbf{v}_{\text{macro}}}{\|\mathbf{v}_{\text{micro}}\| \|\mathbf{v}_{\text{macro}}\|}\right)$$
* **Interference Classifications**:
  1. **`CONSTRUCTIVE_WAVE_ACCELERATION`** ($\Delta \phi < 45^\circ, v_g > 0$): Micro-burst and macro trend resonate in phase $\rightarrow$ high-conviction breakout expansion across horizons.
  2. **`DESTRUCTIVE_WAVE_DISSIPATION`** ($\Delta \phi > 135^\circ$): Micro-burst opposes macro trend $\rightarrow$ wave dissipation, turnover, or exhaustion pullback risk.
  3. **`HIGHLY_DAMPED_FRICTION`** ($Q < 0.8$): Heavy liquidity friction causing rapid decay of momentum oscillations.
  4. **`HARMONIC_MEAN_REVERSION`** ($z_{\text{mom}} \cdot z_{\text{vwap}} < -0.5$): Restoring stiffness pulling price back toward VWAP fair value.
  5. **`STATIONARY_STANDING_WAVE`**: Equilibrium consolidation oscillations.

### 5.5 Incorporation with TypeSafe Jev AI (System One)
All wave parameters are rigorously grounded into the semantic state representation and questions submitted to TypeSafe Jev AI:
1. **Dynamic Wave Physics State Injection**: The exact damped harmonic eigenvalues ($\lambda = -\gamma \pm i\omega_d$), quality factor ($Q$), matrix exponential propagated states ($1\text{m}_z, 10\text{m}_z, 30\text{m}_z, 1\text{h}_z$), group velocity ($v_g$), phase shift ($\Delta\phi$), and interference classification are supplied in the prompt's `--- nanoHUB Wave Physics & Continuous Propagator ---` block.
2. **Horizon-Specific Structured Questions**: Jev AI is queried with dedicated Choice and Noul primitives for each horizon:
   - `signal_1m_action` & `prob_up_1m`: Fast 1-minute tactical response.
   - `signal_10m_action` & `prob_up_10m`: Intraday swing cycle.
   - `signal_30m_action` & `prob_up_30m`: Intermediate trend continuation.
   - `signal_1h_action` & `prob_up_1h`: Macro 1-hour trend sustainability.
   - `horizon_term_structure`: Multi-horizon wave resonance assessment (`UNIFORM_ACCELERATION`, `EXHAUSTION_PULLBACK`, `PULLBACK_RECOVERY`, `MEAN_REVERTING_CHOP`).

---

## 6. Walk-Forward Calibration & Fallback Layer

To prevent operational downtime if external LLM gateways experience latency or rate limits, the system features a **purged and embargoed logistic calibration model** based on Marcos López de Prado's *Advances in Financial Machine Learning*:

$$P(\text{Up}) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 \cdot \text{RawScore})}}$$

$$\text{RawScore}(\tau) = w_1 \cdot Z_{\text{mom}}(\tau) + w_2 \cdot (0.4 \cdot Z_{\text{VWAP}}) + w_3 \cdot (0.3 \cdot Z_{\text{pred}}(\tau)) + w_4 \cdot \text{Rating}_{TV}$$

* **Walk-Forward Validation**: 5-year rolling training window with a 3-day embargo window to eliminate lookahead leakage.
* **Accuracy Thresholds**: Action triggers require directional probability $P(\text{Up}) > 0.53$ for Longs, and $P(\text{Up}) < 0.47$ for Shorts across the 4 estimated horizons (1m, 10m, 30m, 1h).

---

## 7. Real-Time Data Pipeline Summary

```
TradingView CFD & Global Scanner (https://scanner.tradingview.com/global/scan)
  │
  ├──> Real-Time CFD Prices, VWAP, 14-RSI, Rating, Volume
  │
FastAPI Backend (api/index.py on Vercel)
  │
  ├──> Computes ATR-z, Momentum Spreads, nanoHUB Wave Matrix Exponential e^[A]τ Propagator
  │
TypeSafe Jev System One (https://api.typesafe.ai/v1/systemone)
  │
  ├──> Generates Tactical Choice, Score, & Noul Primitives
  │
Bayesian Mathematical Forecasting Engine — Jev-Bayes / Jev-SafeBayes (bayesian_forecasting.py)
  │
  ├──> Odds-Space Bregman I-Projection (Theorem 2, Prop. 4) & Coherence Defect δ(x)
  ├──> Implicit-Prior Deconvolution via Null-State Anchoring & Tikhonov Floor η (Theorem 1, Prop. 2)
  ├──> Coherence-Tempered Gibbs Update γ(x) = κ_MAD · exp(-αδ - βΔ_JS) (Algorithm 1, Prop. 5, Theorem 4)
  ├──> Ordinal-to-Beta Conjugate Bridge (Proposition 6) & Harold Jeffreys Evidence Scale
  └──> Continuous Lognormal Predictive Price Envelopes [P_lower, P_upper] & Aleatoric/Epistemic Decomposition
  │
Web Radar Dashboard (https://jevshorttermmomentum.vercel.app)
  │
  ├──> Real-Time Glassmorphic Cards, Relative Strength Matrix,
  └──> Official Embedded TradingView Advanced Streaming Chart (tv.js)
```

---

## 8. Jev-Bayes: Prior-Deconvolved and Coherence-Tempered Bayesian Inference

This section aligns the forecasting engine with the formal generalized Bayesian framework **Jev-Bayes / Jev-SafeBayes** (*"Prior-Deconvolved and Coherence-Tempered Bayesian Inference via Calibrated Discriminative Oracles"*, MDPI *Mathematics*).

### 8.1 Motivation & Three Failure Modes of Naive Discriminative Chaining
In real-time financial forecasting, unstructured state telemetry $x_t \in \mathcal{X}$ (multi-asset microstructure narratives, macro yield curve regimes, and maritime AIS disruption reports) lacks a tractable generative density $p(x_t \mid \theta)$. TypeSafe AI's **Jev** ("System One") acts as a calibrated discriminative decision oracle trained via Reinforcement Learning for Calibrated Decisions (RLCD), returning three typed primitives in a single parallel call:
- **Boolean (`Noul`)**: Parallel binary marginals $\mathcal{J}_{\text{Noul}}(x; H_k) = r_k(x) \in (0, 1)$ for each hypothesis $H_k = \{\theta = \theta_k\}$; not constrained to lie on the simplex $\Delta^{K-1}$.
- **Categorical (`Choice`)**: Joint simplex distribution $\mathcal{J}_{\text{Choice}}(x; \Theta) = q(x) \in \text{int}(\Delta^{K-1})$.
- **Ordinal (`Score`)**: Rubric distribution $\mathcal{J}_{\text{Score}}(x; \mathcal{S}) = s(x) \in \Delta^{n-1}$ over $\mathcal{S} = \{0, 1, \dots, n-1\}$ with mean $\mu_s(x) = \sum_i i s_i(x)$.

Treating Jev's outputs naively as likelihoods in Bayes' rule encounters three fundamental mathematical problems:
1. **Discriminative vs. Likelihood Semantics (Prior Contamination, Proposition 1)**: Under RLCD calibration, Jev outputs a synthetic-world posterior $q_{\text{Jev}}(\theta_k \mid x) \propto P_{\text{syn}}(x \mid \theta_k)\,\pi_{\text{syn}}(\theta_k)$. Chaining $q_{\text{Jev}}$ across $T$ observations raises the internal synthetic prior to the $T$-th power:
   $$\log\frac{\pi_T^{\text{nv}}(\theta_j)}{\pi_T^{\text{nv}}(\theta_k)} = \log\frac{\pi(\theta_j \mid x_{1:T})}{\pi(\theta_k \mid x_{1:T})} + T\log\frac{\pi_{\text{syn}}(\theta_j)}{\pi_{\text{syn}}(\theta_k)}$$
   driving the naive posterior toward $\arg\max_\theta \pi_{\text{syn}}(\theta)$ even under completely uninformative observations.
2. **Marginal–Joint Incoherence**: Parallel binary `Noul` queries yield superior marginal calibration relative to a single $K$-way `Choice` query, yet their probabilities need not sum to $1$ ($\delta(x) = |1 - \sum_{k=1}^K r_k(x)| > 0$).
3. **Synthetic Misspecification & OOD Fragility**: Distribution shifts (e.g., sudden macro shocks or flash liquidity vacuums) between synthetic training data and live deployment can yield overconfident pseudo-likelihoods that overwhelm an informative quantitative domain prior.

---

### 8.2 Implicit-Prior Deconvolution via Null-State Anchoring & Tikhonov Floor

To eliminate synthetic prior contamination, the oracle's implicit prior $\pi_{\text{syn}}(\theta_k)$ is estimated offline via **null-state anchoring** on a maximally uninformative state $x_\varnothing$ (e.g., empty JSON `{}`), or stabilized via **reference-measure anchoring** over an unlabeled domain corpus $\mu_0$:

$$\hat{\pi}_{\text{syn}}(\theta_k) = q_{\text{Jev}}(\theta_k \mid x_\varnothing), \qquad \hat{\pi}_{\text{syn}}^{\mu_0}(\theta_k) = \frac{1}{N}\sum_{j=1}^N p_k^*\!\left(x_j^{(0)}\right)$$

Given a reconciled simplex vector $p^*(x) \in \Delta^{K-1}$ and Tikhonov regularization floor $\eta \ge 0$ (default $\eta = 0.01$), the **prior-deconvolved pseudo-likelihood** and pairwise **Jev-Bayes Factor ($\text{JBF}$)** are:

$$\tilde{L}_{\text{Jev}}(\theta_k; x) = \frac{p_k^*(x)}{\hat{\pi}_{\text{syn}}(\theta_k) + \eta}, \qquad \text{JBF}_{j,k}(x) = \frac{\tilde{L}_{\text{Jev}}(\theta_j; x)}{\tilde{L}_{\text{Jev}}(\theta_k; x)}$$

- **Exact Sequential Deconvolution (Theorem 1)**: Under zero calibration gap ($\epsilon_{\text{cal}} = 0$), $\eta = 0$, and null-state invariance $P_{\text{syn}}(x_\varnothing \mid \theta_k) \equiv c_\varnothing$, the normalized deconvolved product recovers the exact Bayesian posterior $\tilde{\pi}_T(\theta_k) = \pi(\theta_k \mid x_{1:T})$ for every prior $\pi_0$.
- **Floor Bias & Influence Cap (Proposition 2)**: A positive Tikhonov floor $\eta > 0$ caps $\tilde{L}_{\text{Jev}}(\theta_k; x) \le 1/\eta$ while bounding per-step log-JBF distortion by $|\log \text{JBF}_{j,k}(x) - \log \text{JBF}_{j,k}^{(0)}(x)| \le \log(1 + \eta / \hat{\pi}_{\min})$.
- **Dependent Streams — Cumulative-Context Telescoping (Proposition 3)**: When observations are temporally correlated (such as intraday price tapes or news streams), querying the oracle on cumulative context yields exact telescoping deconvolution $\tilde{L}_{\text{tel}}(\theta; x_t \mid x_{1:t-1}) = q_{\text{Jev}}(\theta \mid x_{1:t}) / q_{\text{Jev}}(\theta \mid x_{1:t-1})$ without requiring conditional independence.

---

### 8.3 Odds-Space Bregman I-Projection of Parallel `Noul` Primitives

Given parallel binary `Noul` outputs $r(x) \in (0, 1)^K$ with coherence defect $\delta(x) = |1 - \sum_{k=1}^K r_k(x)|$, naive $L_1$ renormalization $r / \sum_k r_k$ distorts log-odds ratios near the boundaries of $(0, 1)$. Instead, Jev-Bayes projects $r(x)$ onto the probability simplex $\Delta^{K-1}$ under the **composite Bernoulli Kullback–Leibler (Bregman) divergence** (Lemma 2):

$$D(p \parallel r) = \sum_{k=1}^K \left[ p_k \ln\frac{p_k}{r_k} + (1 - p_k)\ln\frac{1 - p_k}{1 - r_k} \right], \qquad p^*(x) = \arg\min_{p \in \Delta^{K-1}} D(p \parallel r(x))$$

- **Existence, Uniqueness & Dual Form (Theorem 2)**: The unique interior solution is an exponential-family ($e$-flat) tilt in log-odds space:
  $$p_k^* = \sigma\!\left(\text{logit}(r_k) - \lambda^*\right), \qquad g(\lambda^*) = \sum_{k=1}^K \sigma\!\left(\text{logit}(r_k) - \lambda^*\right) - 1 = 0$$
- **Geometric & Algebraic Guarantees (Proposition 4 & Corollary 1)**:
  1. **Exact Log-Odds-Ratio Preservation**: $\text{logit}(p_j^*) - \text{logit}(p_k^*) = \text{logit}(r_j) - \text{logit}(r_k)$ for all $j, k$.
  2. **Pythagorean Optimality Identity**: For every $p \in \Delta^{K-1}$, $D(p \parallel r) = D(p \parallel p^*) + D(p^* \parallel r)$, proving $p^*$ loses strictly less information than $L_1$ normalization.
  3. **Globally Convergent Solver**: Safeguarded Newton–Bisection on the exact root bracket $\lambda^* \in [\min_k \ell_k - \text{logit}(1/K), \; \max_k \ell_k - \text{logit}(1/K)]$ converges in $O(K \log(W/\tau))$ with quadratic local speed.
- **Cross-Primitive Jensen–Shannon Discrepancy**: Comparing the I-projected `Noul` simplex $p^*(x)$ against the simultaneous `Choice` joint distribution $q(x)$ yields:
  $$\Delta_{\text{JS}}(x) = \text{JS}\!\left(p^*(x) \parallel q(x)\right) \in [0, \ln 2]$$

---

### 8.4 Coherence-Tempered Generalized Bayes (`Jev-SafeBayes`) & Financial Extension

#### 1. MAD Confidence for Ordinal `Score` Rubrics (Definition 2 & Lemma 1)
For a meta-clarity `Score` distribution $s_{\text{meta}}(x_t) \in \Delta^{n-1}$ on $\{0, \dots, n-1\}$ with lower-median mode $\text{mode}(s)$, mean absolute deviation $\text{MAD}(s) = \sum_i s_i |i - \text{mode}(s)|$, and uniform baseline $\text{MAD}_{\text{unif}} = \min_m \frac{1}{n}\sum_{i=0}^{n-1} |i - m|$:

$$\kappa_{\text{MAD}}(s) = \max\!\left(0, \; 1 - \frac{\text{MAD}(s)}{\text{MAD}_{\text{unif}}}\right) \in [0, 1]$$

with $\kappa_{\text{MAD}}(s) = 1$ iff $s$ is a point mass and $\kappa_{\text{MAD}}(u) = 0$ for the uniform distribution $u$.

#### 2. Adaptive Coherence-Tempered Learning Rate & Gibbs Update (Algorithm 1, Proposition 5)
Using cross-primitive violations of probability axioms ($\delta, \Delta_{\text{JS}}$) and rubric sharpness ($\kappa_{\text{MAD}}$), the **Jev-SafeBayes** state-dependent learning rate (default sensitivities $\alpha = 2.0, \; \beta = 5.0$) is:

$$\gamma_{\text{JSB}}(x_t) = \kappa_{\text{MAD}}\!\left(s_{\text{meta}}(x_t)\right)\,\exp\!\left(-\alpha\,\delta(x_t) - \beta\,\Delta_{\text{JS}}(x_t)\right) \in [0, 1]$$

Fusing structured quantitative observations $p(y_t \mid \theta_k)$ (microstructure tape & wave propagator) with deconvolved semantic oracle evidence gives the **Gibbs posterior update** (Algorithm 1):

$$\pi_t(\theta_k) \propto \pi_{t-1}(\theta_k)\,p(y_t \mid \theta_k)\left(\frac{p_k^*(x_t)}{\hat{\pi}_{\text{syn}}(\theta_k) + \eta}\right)^{\gamma(x_t)}$$

By **Proposition 5 (Variational Characterization)**, $\pi_t$ uniquely minimizes the free-energy trade-off $\mathcal{L}_t(\rho) = \mathbb{E}_\rho[\ell_t(\theta)] + D_{\text{KL}}(\rho \parallel \pi_{t-1})$, where $\ell_t(\theta) = -\ln p(y_t \mid \theta) - \gamma(x_t)\ln \tilde{L}_{\text{Jev}}(\theta; x_t)$.

#### 3. Multi-Horizon Financial Comparative Advantage & Walk-Forward Shrinkage
In multi-horizon financial trading ($\Theta = \{\theta_{\text{up}}, \theta_{\text{down}}\}$), the coherence-tempered rate $\gamma_{\text{JSB}}(x_t)$ is further scaled by two domain-specific precision factors:
- **Horizon Comparative Advantage $\gamma_\tau$**: Mechanical wave propagation dominates $1\text{m}$ microstructure ($\gamma_{1\text{m}} = 0.35$), while semantic macro regime inference expands over longer horizons ($\gamma_{10\text{m}} = 0.85, \; \gamma_{30\text{m}} = 1.15, \; \gamma_{1\text{h}} = 1.50$).
- **Closed-Loop Walk-Forward Empirical Shrinkage $\omega_{\text{edge}}(\tau)$**: $\omega_{\text{edge}}(\tau) = \text{clip}(0.60 + 0.07 \cdot (\text{HitRate}(\tau) - 50\%), \; 0.20, \; 1.35)$, automatically throttling oracle influence during structural regime breaks.

---

### 8.5 Ordinal-to-Beta Conjugate Bridge & Harold Jeffreys Evidence Scale

#### 1. Ordinal-to-Beta Conjugate Bridge (Section 7, Eq. 19, Proposition 6)
For a continuous rate $\phi \in (0, 1)$ with prior $\phi \sim \text{Beta}(a_{t-1}, b_{t-1})$, ordinal score mean $\bar{s}_t = \mu_s(x_t)/(n-1) \in [0, 1]$, MAD confidence $\kappa_t = \kappa_{\text{MAD}}(s(x_t))$, and maximal pseudo-sample size $m_0 > 0$ (default $m_0 = 5.0$):

$$a_t = a_{t-1} + m_0 \kappa_t \bar{s}_t, \qquad b_t = b_{t-1} + m_0 \kappa_t (1 - \bar{s}_t)$$

- **Exact Conjugate Fractional Likelihood**: Equivalent to $m_0 \kappa_t$ fractional Bernoulli pseudo-trials with success rate $\bar{s}_t$.
- **Precision, Shrinkage & Variance**: $n_t = n_{t-1} + m_0\kappa_t$, mean $m_t = w_t m_{t-1} + (1 - w_t)\bar{s}_t$, and $\text{Var}(\phi \mid \cdot) = m_t(1-m_t)/(n_t+1) \le 1/(4(n_t+1))$.
- **Strict Abstention**: When $\kappa_t = 0$ (uniform/uninformative score), $m_0\kappa_t = 0$ and the Beta belief is strictly unchanged.
- The **95% Bayesian Credible Interval** $[p_{\text{lower}}^{95\%}, p_{\text{upper}}^{95\%}]$ is computed via the inverse regularized incomplete beta integral $I_x^{-1}(a_t, b_t)$.

#### 2. Sir Harold Jeffreys' Scientific Evidence Scale
Every tempered Jev-Bayes Factor ($\text{JBF}_{\text{up,down}}^{\gamma}$) is classified on Sir Harold Jeffreys' scale (*Theory of Probability*, Oxford University Press):

| Bayes Factor ($\text{JBF}$) | Log-Evidence ($\ln \text{JBF}$) | Harold Jeffreys Classification | Operational Action |
|:---|:---|:---|:---|
| $\text{JBF} \ge 100$ | $\ge 4.60$ | **Decisive Bullish Evidence** 👑 | High-conviction long expansion |
| $30 \le \text{JBF} < 100$ | $3.40 \le \Lambda < 4.60$ | **Very Strong Bullish Evidence** 🟢 | Strong directional trend follow |
| $10 \le \text{JBF} < 30$ | $2.30 \le \Lambda < 3.40$ | **Strong Bullish Evidence** 🟢 | Confirmed directional trend |
| $3.2 \le \text{JBF} < 10$ | $1.16 \le \Lambda < 2.30$ | **Substantial Bullish Evidence** 🔵 | Favorable risk/reward long |
| $1.05 \le \text{JBF} < 3.2$ | $0.05 \le \Lambda < 1.16$ | **Anecdotal Bullish Bias** 🔹 | Weak edge; strict stop loss |
| $0.95 \le \text{JBF} < 1.05$ | $-0.05 \le \Lambda < +0.05$ | **Inconclusive / Equilibrium** ⚖️ | **HOLD CASH** (chop pruning) |
| $0.32 < \text{JBF} \le 0.95$ | $-1.16 < \Lambda \le -0.05$ | **Anecdotal Bearish Bias** 🔸 | Weak downward drift |
| $0.10 < \text{JBF} \le 0.32$ | $-2.30 < \Lambda \le -1.16$ | **Substantial Bearish Evidence** 🔴 | Favorable risk/reward short |
| $0.033 < \text{JBF} \le 0.10$ | $-3.40 < \Lambda \le -2.30$ | **Strong Bearish Evidence** 🔴 | Confirmed downward liquidation |
| $0.010 < \text{JBF} \le 0.033$ | $-4.60 < \Lambda \le -3.40$ | **Very Strong Bearish Evidence** 🔻 | Aggressive short trend |
| $\text{JBF} \le 0.010$ | $\le -4.60$ | **Decisive Bearish Evidence** 🔻 | Maximum downward pressure |

---

### 8.6 Theoretical Guarantees (Theorems 3–5 & Lemma 4)

All finite-sample guarantees rest on the sharp **Tilt Perturbation Lemma (Lemma 4)**: for $\tilde{\pi}(\theta) \propto \pi(\theta)e^{a(\theta)}$ with $|a(\theta)| \le \Delta$, $D_{\text{KL}}(\pi \parallel \tilde{\pi}) \le \Delta^2/2$ and $\|\pi - \tilde{\pi}\|_{\text{TV}} \le \tanh(\Delta/2)$ (strictly tighter than Pinsker's $\Delta/2$).

1. **Calibration-Error Posterior Bound (Theorem 3)**: Under uniform calibration gap $\epsilon_{\text{cal}}$, anchor error $\epsilon_\pi$, minimum synthetic probability $p_{\min} > \epsilon_{\text{cal}}$, and floor $\eta \ge 0$:
   $$\Delta_T = T\!\left(\epsilon_\pi + \frac{\epsilon_{\text{cal}}}{p_{\min} - \epsilon_{\text{cal}}} + \ln\!\left(1 + \frac{\eta}{\hat{\pi}_{\min}}\right)\right), \qquad \|\pi_T^* - \tilde{\pi}_T\|_{\text{TV}} \le \tanh\!\left(\frac{\Delta_T}{2}\right)$$
2. **Uniform Out-of-Distribution Robustness (Theorem 4)**: Let $\pi_t^\circ$ be the structured-data posterior without the oracle and $B_t = \max_k |\ln \tilde{L}_{\text{Jev}}(\theta_k; x_t)|$. Then:
   $$D_{\text{KL}}(\pi_t^\circ \parallel \pi_t) \le \frac{1}{2}\gamma(x_t)^2 B_t^2, \qquad \|\pi_t^\circ - \pi_t\|_{\text{TV}} \le \tanh\!\left(\frac{\gamma(x_t) B_t}{2}\right)$$
   Whenever diagnostics react such that $\alpha \delta(x_t) + \beta \Delta_{\text{JS}}(x_t) \ge \ln(1 + B_t)$, the influence of an arbitrarily large OOD bias $B_t$ is **uniformly bounded** by $\|\pi_t^\circ - \pi_t\|_{\text{TV}} < \tanh(\kappa_t / 2) \le \tanh(1/2) \approx 0.462$.
3. **Exponential Posterior Concentration (Theorem 5)**: Under bounded log-evidence increments $|D_t^{(j)}| \le M$ with positive expected drift $\mathbb{E}[D_t^{(j)} \mid \mathcal{F}_{t-1}] \ge \mu > 0$, Azuma–Hoeffding guarantees $\Pr(\pi_T(\theta_j)/\pi_T(\theta^\star) > \frac{\pi_0(\theta_j)}{\pi_0(\theta^\star)}e^{-T\mu/2}) \le \exp(-T\mu^2/(8M^2))$ and $\pi_T(\theta^\star) \to 1$ almost surely.

---

### 8.7 Continuous Predictive Price Distribution & Orthogonal Uncertainty Decomposition

Translating the Jev-SafeBayes directional posterior into continuous price space $y_\tau = \ln(P_\tau / P_0) \sim \mathcal{N}(\mu_{\text{post}}, \sigma_{\text{pred}}^2)$:

$$\mu_{\text{post}} = \frac{\tau_{\text{prior}} \mu_{\text{prior}} + \tau_{\text{Jev}} \hat{\mu}_{\text{Jev}}}{\tau_{\text{prior}} + \tau_{\text{Jev}}}, \qquad \tau_{\text{prior}} = \frac{1}{\sigma_{\text{diff}}^2}, \quad \tau_{\text{Jev}} = \tau_{\text{prior}} \cdot \gamma_{\text{eff}}(x_t, \tau)$$

Total predictive variance partitions orthogonally into **epistemic parameter uncertainty** and **aleatoric market diffusion**:

$$\sigma_{\text{pred}}^2(\tau) = \underbrace{\frac{1}{\tau_{\text{prior}} + \tau_{\text{Jev}}}}_{\text{Epistemic (Parameter Uncertainty)}} + \underbrace{\sigma_{\text{GK}}^2 \cdot \tau}_{\text{Aleatoric (Market Innovation Diffusion)}}$$

Yielding closed-form **95% Bayesian Credible Price Envelopes**:

$$P_{\text{lower}}^{95\%} = P_0 \cdot \exp\!\left(\mu_{\text{post}} - 1.95996 \cdot \sigma_{\text{pred}}\right), \qquad P_{\text{upper}}^{95\%} = P_0 \cdot \exp\!\left(\mu_{\text{post}} + 1.95996 \cdot \sigma_{\text{pred}}\right)$$

