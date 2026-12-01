# FX agents (v1)
Run from the repository root after installing requirements-training.txt:
```
python -m agents.data_agent
python -m agents.research_agent
```
These are deterministic policy-driven agents, not LLM agents. Data agent retries Yahoo requests, backfills overlapping windows and fails closed on stale or invalid quotes. Research agent selects among bounded momentum and volatility hypotheses on matured chronological validation targets, then evaluates on later targets using expanding training. Reports go to research/. No model is promoted automatically. Daily proxy results are not directly comparable with the existing intraday notebook. External predictors, LLM hypothesis generation, MLflow integration, exchange calendar checks and persistent orchestration are future work. Repeated holdouts are exploratory, not independent evidence.
