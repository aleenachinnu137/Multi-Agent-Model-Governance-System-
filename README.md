# Multi-Agent Model-Governance System

A **multi-agent LangGraph** system that automates champion–challenger model selection for credit risk. An orchestrator agent profiles a dataset and routes it through five models; a grounded **LLM agent** reasons over validated metrics to recommend a deployment-safe champion — catching overfit models before they reach production.

> Built on **synthetic credit data** (real bureau data is confidential) to reproduce, as an independent project, the champion–challenger comparison workflow I worked on during a data-science internship.

---

## What it does

Given a dataset, the system autonomously:
1. **Profiles** the data (size, class imbalance, time axis) and decides which models to run
2. **Benchmarks** each model on an **out-of-time (OOT)** split, computing Gini, OOT Gini decay, and PSI
3. **Reasons** over the results with an LLM to recommend a champion, weighing performance against interpretability and stability
4. **Writes** a model-governance memo (SR 11-7 style) justifying the choice

**Key finding:** on synthetic data with realistic time-drift, gradient boosters decayed **2.2× more out-of-time** than glass-box models (−34.5% vs −15.9% average OOT Gini decay) — demonstrating that high in-sample performance is a trap in regulated modelling.

---

## Architecture

A three-node **LangGraph** state graph with a supervisor (orchestrator) pattern:

```
        ┌───────────────┐     ┌────────────────┐     ┌────────────────┐
Data ─▶ │  Orchestrator │ ──▶ │  Model Runner  │ ──▶ │   Evaluator    │ ─▶ Recommendation
        │  (profile +   │     │  (5 models →   │     │  (LLM reasons  │    + governance memo
        │   route)      │     │   OOT metrics) │     │   over metrics)│
        └───────────────┘     └────────────────┘     └────────────────┘
```

- **Orchestrator agent** — profiles the data and *routes* model selection based on size and feature count (not a fixed list — a decision).
- **Model-runner** — runs the selected models as tools, returning **Pydantic-validated** metrics.
- **Evaluator agent (LLM)** — reasons over the validated metrics and writes the recommendation.

### Models benchmarked
| Type | Models |
|------|--------|
| Glass-box (interpretable) | WOE-Logistic, GAM |
| Boosters (black-box) | XGBoost, LightGBM, CatBoost |

### Metrics
- **Gini** (2·AUC − 1) — discrimination
- **OOT Gini decay** — how much performance drops out-of-time (the key stability signal)
- **PSI** — population stability of the score distribution

---

## Key design choice: grounded LLM, no hallucination

The LLM **never computes numbers** — it only *reasons* over metrics the models produce. The champion is chosen **deterministically** from the validated metrics; the LLM's job is the reasoning and the governance write-up. This keeps every number and the final decision reproducible and grounded, while still using the LLM for judgment and articulation.

---

## Tech stack

`LangGraph` · `LangChain` · `Groq (Llama-3.3)` · `Pydantic` · `scikit-learn` · `XGBoost` · `LightGBM` · `CatBoost` · `pyGAM` · `SHAP` · `Streamlit`

---

## Run it

```bash
pip install -r requirements.txt

# set your LLM key
export GROQ_API_KEY="your_key_here"

# run the Streamlit app
streamlit run app.py
```

Or run the notebook (`notebook.ipynb`) cell by cell to see the agent build up step by step.

---

## Notes

- Synthetic data is generated with a controllable time-drift so boosters overfit the training period and decay out-of-time — mirroring the behaviour of real credit models.
- The out-of-time split (train on early months, test on later months) is how credit models are validated in practice.
- This is an independent learning project, not affiliated with any employer, and uses no confidential data.
