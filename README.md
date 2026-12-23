# Jev-Radar — Multi-Horizon Financial Momentum & Jev-Bayes (MDPI r1) Engine

Real-time multi-asset momentum radar uniting quantitative wave physics (`e^[A]τ` harmonic propagator), institutional OANDA 24H CFD feeds, **Jev-Bayes / Jev-CT** generalized Bayesian inference (*MDPI Mathematics* Revision 1), **LangGraph** multi-agent orchestration, and **Langfuse** observability.

**Production Dashboard:** [https://jevshorttermmomentum.vercel.app](https://jevshorttermmomentum.vercel.app)

---

## Clean Project Architecture

```
├── api/
│   └── index.py                      # FastAPI serverless entrypoint (/api/radar, /api/agent-health, /api/brent-futures-curve)
├── public/
│   └── index.html                    # Glassmorphic Web Radar Dashboard
├── src/
│   └── jev_radar/                    # Core modular Python package
│       ├── config.py                 # Centralized Jev-CT hyperparameters & horizon weights
│       ├── jev_bayes.py              # Complete Jev-Bayes MDPI r1 mathematical engine
│       ├── jev_client.py             # Unified TypeSafe Jev System One HTTP client & null-state anchor
│       ├── graph.py                  # LangGraph StateGraph orchestrator + 6-invariant evaluator
│       ├── observability.py          # Langfuse v5 @observe tracing, live scores & local ring buffer
│       └── formatting.py             # Shared horizon packer & badge styling
├── bayesian_forecasting.py           # Backward-compatible facade over src/jev_radar/jev_bayes.py
├── multi_horizon_momentum.py         # 1m/10m/30m/1h wave propagator & multi-horizon pipeline
├── macro_conditioned_momentum.py     # Model A/B macro conditioning & Nikkei FX/Equity 2-factor decomposition
├── maritime_brent_momentum.py        # AIS tanker telemetry & Brent forward curve model
├── oanda_feed.py                     # OANDA 24H institutional CFD feed (18 instruments, 2Y/5Y/10Y/30Y UST)
├── dashboard.py                      # Local Streamlit dashboard
├── docs/
│   ├── Jev-Bayes_MDPI_Mathematics_preview_r1.pdf  # Canonical Revision 1 paper (merged from Bayesian_JEV_AntiGravity)
│   ├── nanoHUB-U-WAVES-L1.1-S2024-slides.pdf
│   └── archive/                      # Superseded paper drafts
├── tests/
│   └── test_langgraph_agent.py       # LangGraph StateGraph, guardrails, Langfuse & /api/agent-health tests
├── legacy/                           # Archived early prototype scripts
├── METHODOLOGY.md                    # Full mathematical & agentic specification
└── pyproject.toml                    # Dependencies (FastAPI, LangGraph, Langfuse) & pytest config
```

## Environment Configuration (`.env`)

```env
TYPESAFE_API_KEY=...
OANDA_API_KEY=...
OANDA_ENVIRONMENT=live

# Optional — enables live Langfuse v5 cloud tracing & automatic score logging:
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com
```

When Langfuse credentials are not configured, tracing degrades gracefully to an in-memory audit ring-buffer inspectable at `GET /api/agent-health`.

## Verification

```powershell
python test_bayesian_forecasting.py
python tests/test_langgraph_agent.py
python test_macro_models.py
python test_multi_horizon.py
python test_maritime_brent.py
```
