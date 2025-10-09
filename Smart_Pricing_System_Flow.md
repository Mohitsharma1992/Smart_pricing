# Smart Pricing Agentic System: Complete Flow Guide

## Overview

The Smart Pricing Agentic System is an intelligent pricing optimization platform that uses synthetic customer data, agentic workflows, and LLM integration to optimize pricing strategies across different customer segments. This guide walks through the complete system flow with practical examples.

## System Architecture

```
Data Generation → Simulation → Agentic Evaluation → Recommendations → LLM Summary
```

## 1. Setup and Environment Configuration

### Purpose
Initialize the environment with necessary libraries and configure output directories for the pricing simulation.

### Key Components
- **Core Libraries**: NumPy, Pandas for data manipulation
- **LangGraph**: For orchestrating agent workflows
- **Path Management**: Configurable output directories
- **Type Hints**: TypedDict for state management

### Example Setup Code

```python
import os, json, math, random
from pathlib import Path
from typing import List, Tuple, Dict, Any, TypedDict

import numpy as np
import pandas as pd

# Import LangGraph for agent orchestration
from langgraph.graph import StateGraph, END

# Configure output directory
OUT = Path(os.environ.get("AGENTIC_PIPELINE_OUT", "./data"))
OUT.mkdir(parents=True, exist_ok=True)
print(f"Writing outputs to: {OUT.resolve()}")
```

**Flow**: This sets up the foundation for all subsequent operations.

## 2. Configuration Parameters

### Purpose
Define all system parameters that control simulation scale, customer behavior, and agent decision-making.

### Key Parameters

| Parameter | Purpose | Example Value |
|-----------|---------|---------------|
| `N_CUSTOMERS` | Number of synthetic customers | 100 |
| `PRODUCTS` | Available products | ["SEPP", "LOP", "TEPP"] |
| `PRICES` | Price tiers per product | {"SEPP": [5.99, 6.99, 7.99]} |
| `SEGMENT_BETA` | Price sensitivity by segment | {"Gamers": 0.4, "MustSave": 1.2} |
| `DEFAULT_GOAL_WEIGHTS` | Revenue vs retention balance | {"Gamers": {"rev":0.7,"ret":0.3}} |

### Example Configuration

```python
# Simulation parameters
N_CUSTOMERS = 100
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Product catalog
PRODUCTS = ["SEPP", "LOP", "TEPP"]
PRICES = {
    "SEPP": [5.99, 6.99, 7.99],  # Basic product tiers
    "LOP": [6.99, 7.99, 8.99],   # Standard product tiers
    "TEPP": [7.9, 8.9, 9.9]      # Premium product tiers
}

# Customer segmentation (price sensitivity)
SEGMENT_BETA = {
    "Gamers": 0.4,      # Price insensitive
    "Opportunity": 0.8, # Moderately sensitive
    "MustSave": 1.2     # Very price sensitive
}

# Agent goal weights (revenue vs retention)
DEFAULT_GOAL_WEIGHTS = {
    "Gamers": {"rev": 0.7, "ret": 0.3},
    "Opportunity": {"rev": 0.3, "ret": 0.7},
    "MustSave": {"rev": 0.0, "ret": 1.0}
}
```

**Flow**: These parameters drive all customer behavior and agent decisions throughout the system.

## 3. Data Simulation Helpers

### Purpose
Generate realistic synthetic customer data and model pricing behavior using statistical methods.

### Key Functions

#### Customer Generation
```python
def generate_customers(n: int) -> pd.DataFrame:
    """Generate synthetic customer profiles with realistic attributes."""
    rows = []
    segments = list(SEGMENT_BETA.keys())

    for cid in range(1, n+1):
        # Random segment assignment with realistic weights
        seg = random.choices(segments, weights=[0.45, 0.35, 0.2])[0]

        # Generate customer attributes based on segment
        months_active = random.randint(1, 60)
        avg_monthly_spend = round(max(50, np.random.normal(
            400 if seg == 'Gamers' else 250 if seg == 'Opportunity' else 150,
            120
        )), 2)

        num_tx_6m = int(max(0, np.random.poisson(avg_monthly_spend / 50)))
        delinq_rate = round(max(0, np.random.beta(1, 20) if seg != 'MustSave' else np.random.beta(1, 50)), 3)

        # Past purchase history
        past_sepp = np.random.binomial(3, 0.2 if seg == 'Gamers' else 0.15 if seg == 'Opportunity' else 0.25)
        past_lop = np.random.binomial(3, 0.15 if seg == 'Gamers' else 0.18 if seg == 'Opportunity' else 0.10)
        past_tepp = np.random.binomial(3, 0.10 if seg == 'Gamers' else 0.12 if seg == 'Opportunity' else 0.05)

        rows.append({
            "cust_id": cid, "segment": seg, "months_active": months_active,
            "avg_monthly_spend": avg_monthly_spend, "num_tx_6m": num_tx_6m,
            "delinq_rate": delinq_rate,
            "past_sepp": past_sepp, "past_lop": past_lop, "past_tepp": past_tepp
        })

    return pd.DataFrame(rows)
```

#### Preference Modeling
```python
def decile_midpoint(d: int) -> float:
    """Convert decile score to preference value (0-1)."""
    return (d - 0.5) / 10.0

def softmax_shares(price_list: List[float], beta: float) -> np.ndarray:
    """Distribute preferences across price tiers using softmax."""
    r = np.array(price_list, dtype=float)
    r_min = float(r.min())
    scores = np.exp(-beta * (r - r_min))  # Lower prices get higher scores
    return scores / scores.sum()

def sigmoid(x: float) -> float:
    """S-shaped probability function."""
    return 1.0 / (1.0 + math.exp(-x))
```

#### Acceptance Modeling
```python
def p_accept(pprod: float, price: float, gamma: float = -0.9) -> float:
    """Calculate offer acceptance probability.

    Args:
        pprod: Product preference (0-1)
        price: Offered price
        gamma: Price sensitivity parameter

    Returns:
        Probability of acceptance (0-1)
    """
    base_p = float(np.clip(pprod * 0.8, 0.02, 0.95))
    base_logit = math.log(base_p / (1 - base_p))
    logit = base_logit + gamma * (price - 7.5)  # 7.5 is approximate mean price
    return sigmoid(logit)
```

**Flow**: These functions create realistic customer profiles and model how they respond to different price points.

## 4. Simulation Pipeline Execution

### Purpose
Run the complete simulation to generate training data for the agentic system.

### Process Flow

1. **Generate Customers** → Compute product preferences
2. **Assign Baseline Offers** → Fixed pricing strategy
3. **Assign Personalized Offers** → Predictive pricing with guardrails
4. **Simulate Outcomes** → Acceptance and revenue calculation
5. **Create Campaign Arms** → A/B testing setup
6. **Simulate Churn** → Customer retention modeling
7. **Save Datasets** → CSV files for agent consumption

### Example Pipeline

```python
def simulate_pipeline():
    """Run complete simulation pipeline."""

    # 1. Generate customer base with preferences
    df = generate_customers(N_CUSTOMERS)
    df = compute_deciles(df)  # Calculate product preferences

    # 2. Baseline strategy (fixed SEPP price)
    df["baseline_product"] = "SEPP"
    df["baseline_price"] = PRICES["SEPP"][0]  # Always lowest tier

    # 3. Personalized strategy with guardrails
    df = assign_personalized_offers(df)

    # 4. Simulate outcomes
    df["baseline_p_accept"] = df.apply(
        lambda r: p_accept(r["p_sepp"], r["baseline_price"]), axis=1
    )
    df["personalized_p_accept"] = df.apply(
        lambda r: p_accept(r[f"p_{r['personalized_product'].lower()}"], r["personalized_price"]),
        axis=1
    )

    # 5. Calculate revenue
    df["baseline_revenue"] = df["baseline_p_accept"] * df["baseline_price"]
    df["personalized_revenue"] = df["personalized_p_accept"] * df["personalized_price"]

    # 6. Save results
    df.to_csv(OUT / "customer_simulation.csv", index=False)

    print(f"Simulated {len(df)} customers")
    print(".2f")
    print(".2f")

    return df
```

**Flow**: This generates the foundational dataset that the agentic system will analyze and optimize.

## 5. KPI Computation and Analysis

### Purpose
Transform raw simulation data into actionable performance metrics.

### Key Metrics

```python
def compute_kpis(offer_hist: pd.DataFrame) -> pd.DataFrame:
    """Calculate key performance indicators by segment and campaign arm."""

    df = offer_hist.copy()
    df["realized_rev"] = df["accepted"] * df["assigned_price"]

    kpis = df.groupby(["segment", "arm"]).agg(
        acceptance_rate=("accepted", "mean"),
        churn_rate=("churn_flag", "mean"),
        avg_price=("assigned_price", "mean"),
        avg_realized_revenue=("realized_rev", "mean"),
        total_customers=("cust_id", "count")
    ).reset_index()

    return kpis

def make_summary(kpis: pd.DataFrame) -> pd.DataFrame:
    """Create summary table for agent decision-making."""

    # Pivot revenue data
    rev = kpis.pivot(index="segment", columns="arm", values="avg_realized_revenue").reset_index()
    rev = rev.rename(columns={
        "default": "rev_default",
        "control_1": "rev_control1",
        "control_2": "rev_control2"
    })

    # Pivot churn data
    churn = kpis.pivot(index="segment", columns="arm", values="churn_rate").reset_index()
    churn = churn.rename(columns={
        "default": "churn_default",
        "control_1": "churn_control1",
        "control_2": "churn_control2"
    })

    # Combine and calculate comparisons
    summary = rev.merge(churn, on="segment")
    summary["curb_best_rev"] = summary[["rev_control1", "rev_control2"]].max(axis=1)
    summary["predictive_vs_curb"] = summary["rev_default"] - summary["curb_best_rev"]
    summary["best_arm_rev"] = summary[["rev_default", "rev_control1", "rev_control2"]].max(axis=1)

    return summary
```

### Example Output

| segment | rev_default | rev_control1 | rev_control2 | churn_default | predictive_vs_curb | best_arm_rev |
|---------|-------------|--------------|--------------|---------------|-------------------|--------------|
| Gamers | 6.85 | 6.72 | 6.91 | 0.08 | 0.13 | 6.91 |
| Opportunity | 7.12 | 7.05 | 7.18 | 0.07 | 0.07 | 7.18 |
| MustSave | 6.98 | 6.95 | 7.02 | 0.05 | -0.04 | 7.02 |

**Flow**: Raw simulation data is transformed into performance metrics that drive agent decisions.

## 6. LLM Integration Setup

### Purpose
Enable AI-powered data processing and summarization capabilities.

### Configuration

```python
# Environment-based LLM selection
USE_OLLAMA = os.getenv("USE_OLLAMA", "0") == "1"
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini" if not USE_OLLAMA else "llama3.1b")

def get_llm():
    """Initialize LLM based on configuration."""
    if USE_OLLAMA:
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(model=LLM_MODEL, temperature=0)
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=LLM_MODEL, temperature=0)

def llm_data_processor(state: dict) -> dict:
    """Use LLM to normalize and validate summary data."""

    llm = get_llm()
    summary_df = state["summary"].copy()

    # Prepare data for LLM processing
    payload = summary_df.round(6).to_dict(orient="records")

    system_prompt = (
        "You are a strict data normalizer. "
        "Return ONLY valid JSON; no prose. Preserve rows. "
        "Round numbers to 6 decimals. Replace NaN/Infinity with null. "
        "Return an array of objects with the same columns you were given."
    )

    user_prompt = "Normalize this table and return ONLY JSON:\n\n" + json.dumps(payload, ensure_ascii=False)

    try:
        resp = llm.invoke([("system", system_prompt), ("user", user_prompt)])
        text = resp.content.strip()

        # Handle markdown code blocks
        if text.startswith("```json"):
            text = text[7:].strip()
        if text.endswith("```"):
            text = text[:-3].strip()

        data = json.loads(text)
        cleaned = pd.DataFrame(data)
        state["summary"] = cleaned

        state["memory_log"].append({
            "node": "LLMDataProcessor",
            "explanation": "Normalized summary data using LLM for JSON formatting and cleanup."
        })

    except Exception as e:
        print(f"LLM processing failed: {e}")
        state["memory_log"].append({
            "node": "LLMDataProcessor",
            "explanation": "LLM data processing failed; retained original summary data."
        })

    return state
```

**Flow**: LLM provides intelligent data validation and formatting assistance.

## 7. Agentic Workflow Definition

### Purpose
Implement intelligent decision-making through orchestrated agent nodes.

### Agent State Structure

```python
class AgentState(TypedDict):
    kpis: pd.DataFrame
    summary: pd.DataFrame
    recommendations: pd.DataFrame
    hitl_flags: Dict[str, bool]
    memory_log: list[dict]
    goal_weights: Dict[str, Dict[str, float]]
```

### Core Agent Nodes

#### Evaluator Node
```python
def evaluator(state: AgentState) -> AgentState:
    """Load data and compute performance metrics."""

    offer_hist = pd.read_csv(OUT / "offer_hist.csv")
    state["kpis"] = compute_kpis(offer_hist)
    state["summary"] = make_summary(state["kpis"])

    state["memory_log"].append({
        "node": "Evaluator",
        "explanation": "Computed KPIs from offer history data grouped by segment and arm."
    })

    return state
```

#### Weight Updater Node
```python
def weight_updater(state: AgentState) -> AgentState:
    """Adjust goal weights based on performance vs targets."""

    weights = state["goal_weights"].copy()
    summary = state["summary"]

    for _, row in summary.iterrows():
        seg = row["segment"]

        # Compare performance against targets
        churn_actual = row["churn_default"]
        churn_target = CHURN_TARGET.get(seg, 0.1)

        rev_improvement = row["predictive_vs_curb"]

        # Adjust weights based on results
        if churn_actual > churn_target + 0.01:  # Too much churn
            weights[seg]["ret"] = min(1.0, weights[seg]["ret"] + 0.05)
            weights[seg]["rev"] = max(0.0, weights[seg]["rev"] - 0.05)
        elif rev_improvement < REV_IMPROVE_MIN.get(seg, 0.0):  # Poor revenue
            weights[seg]["rev"] = min(1.0, weights[seg]["rev"] + 0.05)
            weights[seg]["ret"] = max(0.0, weights[seg]["ret"] - 0.05)

    state["goal_weights"] = weights
    state["memory_log"].append({
        "node": "WeightUpdater",
        "explanation": "Adjusted goal weights based on performance vs targets."
    })

    return state
```

#### Recommender Node
```python
def recommender(state: AgentState) -> AgentState:
    """Generate optimal pricing recommendations."""

    summary = state["summary"]
    weights = state["goal_weights"]

    recommendations = []
    for _, row in summary.iterrows():
        seg = row["segment"]

        # Score each arm using current weights
        arms = {
            "default": (row["rev_default"], row["churn_default"]),
            "control1": (row["rev_control1"], row["churn_control1"]),
            "control2": (row["rev_control2"], row["churn_control2"])
        }

        scored = {}
        for arm, (rev, churn) in arms.items():
            score = weights[seg]["rev"] * rev + weights[seg]["ret"] * (1 - churn)
            scored[arm] = score

        best_arm = max(scored, key=scored.get)

        recommendations.append({
            "segment": seg,
            "recommended_arm": best_arm,
            "score": round(scored[best_arm], 4),
            "weights_rev": round(weights[seg]["rev"], 3),
            "weights_ret": round(weights[seg]["ret"], 3)
        })

    state["recommendations"] = pd.DataFrame(recommendations)
    state["memory_log"].append({
        "node": "Recommender",
        "explanation": "Selected best campaign arms using weighted scoring."
    })

    return state
```

**Flow**: Agents collaboratively analyze data, adapt strategies, and generate recommendations.

## 8. LangGraph Orchestration

### Purpose
Coordinate the agent workflow with proper sequencing and state management.

### Graph Construction

```python
# Initialize graph
graph = StateGraph(AgentState)

# Add nodes
graph.add_node("Evaluator", evaluator)
graph.add_node("LLMDataProcessor", llm_data_processor)
graph.add_node("WeightUpdater", weight_updater)
graph.add_node("Recommender", recommender)
graph.add_node("HumanReview", human_review)
graph.add_node("Memory", memory)

# Define workflow
graph.set_entry_point("Evaluator")
graph.add_edge("Evaluator", "LLMDataProcessor")
graph.add_edge("LLMDataProcessor", "WeightUpdater")
graph.add_edge("WeightUpdater", "Recommender")
graph.add_edge("Recommender", "HumanReview")
graph.add_edge("HumanReview", "Memory")
graph.add_edge("Memory", END)

# Compile and execute
APP = graph.compile()

# Initialize state
initial_state = {
    "kpis": pd.DataFrame(),
    "summary": pd.DataFrame(),
    "recommendations": pd.DataFrame(),
    "hitl_flags": {},
    "memory_log": [],
    "goal_weights": DEFAULT_GOAL_WEIGHTS.copy()
}

# Run the workflow
result = APP.invoke(initial_state)
```

### Workflow Sequence

1. **Evaluator** → Load data, compute KPIs
2. **LLMDataProcessor** → Clean/normalize data
3. **WeightUpdater** → Adjust goal weights
4. **Recommender** → Generate recommendations
5. **HumanReview** → Flag high-risk recommendations
6. **Memory** → Save results and update persistent state

**Flow**: The graph ensures proper sequencing and state passing between agents.

## 9. Results and LLM Summary

### Purpose
Present final recommendations and generate human-readable insights.

### Final Output Display

```python
print("=== SMART PRICING RESULTS ===")
print("\nSummary Table:")
display(result["summary"])

print("\nRecommendations:")
display(result["recommendations"])

print("\nAgent Explanations:")
for log in result["memory_log"]:
    print(f"• {log['node']}: {log['explanation']}")
```

### LLM-Powered Summary

```python
def generate_llm_summary(result: dict) -> str:
    """Create concise 3-line summary using LLM."""

    summary_text = result["summary"].to_string(index=False)
    recommendations_text = result["recommendations"].to_string(index=False)

    prompt = f"""Summarize the following smart pricing results in exactly 3 lines:

Summary Data:
{summary_text}

Recommendations:
{recommendations_text}"""

    try:
        llm = get_llm()
        response = llm.invoke([
            ("system", "You are a concise business analyst. Provide exactly 3 lines of insights."),
            ("user", prompt)
        ])
        return response.content.strip()
    except Exception as e:
        return f"LLM summary unavailable: {e}"

# Generate and display summary
llm_summary = generate_llm_summary(result)
print(f"\nLLM Summary:\n{llm_summary}")
```

### Example LLM Output

```
Gamers segment shows strongest revenue potential with default arm, achieving 6.85 avg revenue.
Opportunity segment benefits from control_2 arm with optimal balance of revenue and retention.
MustSave segment prioritizes retention with minimal revenue focus as configured.
```

**Flow**: Complete the cycle with actionable insights and human-interpretable summaries.

## System Benefits

### 🎯 **Intelligent Optimization**
- Adaptive goal weighting based on performance
- Multi-armed bandit style testing
- Human-in-the-loop oversight

### 📊 **Data-Driven Decisions**
- Comprehensive KPI tracking
- Statistical modeling of customer behavior
- A/B testing framework

### 🤖 **AI-Enhanced Processing**
- LLM-powered data validation
- Automated summarization
- Natural language insights

### 🔄 **Continuous Learning**
- Persistent memory across runs
- Goal weight adaptation
- Performance-based adjustments

## Usage Examples

### Basic Run
```bash
# Set environment (optional)
export USE_OLLAMA=0
export LLM_MODEL=gpt-4o-mini

# Run the notebook
jupyter notebook Smart_Pricing_Agentic_AllInOne.ipynb
```

### Custom Configuration
```python
# Modify parameters for different scenarios
N_CUSTOMERS = 500  # Larger simulation
SEGMENT_BETA = {"Premium": 0.2, "Standard": 0.6, "Budget": 1.5}  # Custom segments
```

This comprehensive system provides a production-ready framework for intelligent pricing optimization across diverse customer segments with full agentic automation and AI assistance.