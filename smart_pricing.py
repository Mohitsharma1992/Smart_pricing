
"""
Simulated unsecured-lending pricing with agentic guardrails and optional local Ollama
LLM explainability. Produces customer-level outcomes and summary CSVs in ./outputs.

Run:
  python -m src.pricing_agentic_project
"""

import random
import math
import json
import subprocess
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd

# ---------------- Config ----------------
OUT_DIR = Path("./outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_CUSTOMERS = 2000
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

PRODUCTS = ["SEPP", "LOP", "TEPP"]
PRICES: Dict[str, List[float]] = {
    "SEPP": [5.99, 6.99, 7.99],
    "LOP" : [6.99, 7.99, 8.99],
    "TEPP": [7.90, 8.90, 9.90],
}
SEGMENT_BETA = {"Gamers": 0.4, "Opportunity": 0.8, "MustSave": 1.2}
TRUE_PRICE_GAMMA = -0.9        # price elasticity (log-odds per $) used in simulation
OLLAMA_ENABLED = False         # set True if `ollama` CLI is installed locally
OLLAMA_MODEL = "llama2"        # change to your local model name

# -------------- Helpers ---------------
def decile_midpoint(d: int) -> float:
    return (d - 0.5) / 10.0

def softmax_shares(price_list: List[float], beta: float) -> np.ndarray:
    r = np.array(price_list, dtype=float)
    r_min = r.min()
    scores = np.exp(-beta * (r - r_min))
    return scores / scores.sum()

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

# 1) Generate dummy customers
def generate_customers(n: int) -> pd.DataFrame:
    rows = []
    segments = list(SEGMENT_BETA.keys())
    for cid in range(1, n+1):
        seg = random.choices(segments, weights=[0.45, 0.35, 0.2])[0]
        months_active = random.randint(1, 60)
        avg_monthly_spend = round(max(50, np.random.normal(400 if seg=="Gamers" else 250 if seg=="Opportunity" else 150, 120)), 2)
        num_tx_6m = int(max(0, np.random.poisson(avg_monthly_spend / 50)))
        delinq_rate = round(max(0, np.random.beta(1,20) if seg!="MustSave" else np.random.beta(1,50)), 3)
        past_sepp = np.random.binomial(3, 0.2 if seg=="Gamers" else 0.15 if seg=="Opportunity" else 0.25)
        past_lop  = np.random.binomial(3, 0.15 if seg=="Gamers" else 0.18 if seg=="Opportunity" else 0.10)
        past_tepp = np.random.binomial(3, 0.10 if seg=="Gamers" else 0.12 if seg=="Opportunity" else 0.05)
        rows.append({
            "cust_id": cid, "segment": seg, "months_active": months_active,
            "avg_monthly_spend": avg_monthly_spend, "num_tx_6m": num_tx_6m,
            "delinq_rate": delinq_rate, "past_sepp": past_sepp, "past_lop": past_lop, "past_tepp": past_tepp
        })
    return pd.DataFrame(rows)

# 2) Simulate deciles → product probabilities
def product_score_to_decile(score: float) -> int:
    v = np.clip(score, -0.3, 1.2)
    d = int(np.floor((v + 0.3) / 1.5 * 10)) + 1
    return max(1, min(10, d))

def compute_deciles(df: pd.DataFrame) -> pd.DataFrame:
    def score(row, product):
        if product == "SEPP":
            base = 0.4*(row["avg_monthly_spend"]/1000.0) + 0.3*(row["past_sepp"]/3.0) - 0.5*row["delinq_rate"]
        elif product == "LOP":
            base = 0.3*(row["avg_monthly_spend"]/1000.0) + 0.2*(row["past_lop"]/3.0) - 0.4*row["delinq_rate"]
        else:
            base = 0.25*(row["avg_monthly_spend"]/1000.0) + 0.15*(row["past_tepp"]/3.0) - 0.3*row["delinq_rate"]
        return product_score_to_decile(base + np.random.normal(0,0.2))
    df["d_sepp"] = df.apply(lambda r: score(r,"SEPP"), axis=1)
    df["d_lop"]  = df.apply(lambda r: score(r,"LOP"), axis=1)
    df["d_tepp"] = df.apply(lambda r: score(r,"TEPP"), axis=1)
    # map to midpoints and normalize
    df["p_sepp_raw"] = df["d_sepp"].apply(decile_midpoint)
    df["p_lop_raw"]  = df["d_lop"].apply(decile_midpoint)
    df["p_tepp_raw"] = df["d_tepp"].apply(decile_midpoint)
    s = df[["p_sepp_raw","p_lop_raw","p_tepp_raw"]].sum(axis=1)
    df["p_sepp"] = df["p_sepp_raw"]/s
    df["p_lop"]  = df["p_lop_raw"]/s
    df["p_tepp"] = df["p_tepp_raw"]/s
    return df

# 3) Assign baseline & personalized offers
def assign_baseline(df: pd.DataFrame) -> pd.DataFrame:
    df["baseline_offered_product"] = "SEPP"
    df["baseline_offered_price"] = PRICES["SEPP"][0]
    return df

def assign_personalized(df: pd.DataFrame) -> pd.DataFrame:
    def pick(row):
        beta = SEGMENT_BETA.get(row["segment"], 0.8)
        pprod = {"SEPP":row["p_sepp"], "LOP":row["p_lop"], "TEPP":row["p_tepp"]}
        keys, weights = [], []
        for prod,pv in pprod.items():
            shares = softmax_shares(PRICES[prod], beta)
            for i,price in enumerate(PRICES[prod]):
                keys.append((prod,price))
                weights.append(pv * shares[i])
        w = np.array(weights)
        probs = (np.ones_like(w)/len(w)) if w.sum()<=0 else w/w.sum()
        idx = np.random.choice(len(probs), p=probs)
        prod, price = keys[idx]
        return pd.Series([prod, price, beta])
    df[["personal_offered_product","personal_offered_price","assigned_beta"]] = df.apply(pick, axis=1)
    return df

# 4) Acceptance simulation
ALL_PRICES = np.array([p for lst in PRICES.values() for p in lst])
PRICE_MEAN = ALL_PRICES.mean()

def simulate_acceptance(pprod: float, offered_price: float, gamma: float = TRUE_PRICE_GAMMA) -> Tuple[float,int]:
    base_p = np.clip(pprod*0.8, 0.02, 0.95)
    base_logit = math.log(base_p/(1-base_p))
    price_centered = offered_price - PRICE_MEAN
    logit = base_logit + gamma*price_centered
    p = sigmoid(logit)
    return p, int(random.random() < p)

def simulate_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    b = df.apply(lambda r: simulate_acceptance(r["p_sepp"], r["baseline_offered_price"]), axis=1)
    df["baseline_p_accept"] = [x[0] for x in b]
    df["baseline_accepted"] = [x[1] for x in b]
    p = df.apply(lambda r: simulate_acceptance(r[f"p_{r['personal_offered_product'].lower()}"], r["personal_offered_price"]), axis=1)
    df["personal_p_accept_raw"] = [x[0] for x in p]
    df["personal_accepted_raw"] = [x[1] for x in p]
    return df

# 5) Agentic guardrails (no big jumps, tier lock)
def last_accepted_price_approx(row) -> float:
    if row["past_sepp"]>0: return PRICES["SEPP"][0]
    if row["past_lop"]>0:  return PRICES["LOP"][0]
    if row["past_tepp"]>0: return PRICES["TEPP"][0]
    return PRICES["SEPP"][0]

def apply_guardrails(df: pd.DataFrame) -> pd.DataFrame:
    df["last_accepted_price_approx"] = df.apply(last_accepted_price_approx, axis=1)
    def guard(row):
        last = row["last_accepted_price_approx"]
        offered = row["personal_offered_price"]
        capped = min(offered, last + 1.0)  # cap absolute jump
        # if any past accepted, allow same tier or +1 tier only (assume last was lowest)
        if (row["past_sepp"]+row["past_lop"]+row["past_tepp"])>0:
            prod = row["personal_offered_product"]
            tiers = PRICES[prod]
            try: idx = tiers.index(row["personal_offered_price"])
            except ValueError: idx = 0
            capped = tiers[min(idx, 1)]
        return capped
    df["personal_offered_price_guarded"] = df.apply(guard, axis=1)
    # acceptance after guardrails
    q = df.apply(lambda r: simulate_acceptance(r[f"p_{r['personal_offered_product'].lower()}"], r["personal_offered_price_guarded"]), axis=1)
    df["personal_p_accept"] = [x[0] for x in q]
    df["personal_accepted"] = [x[1] for x in q]
    return df

# 6) Revenue, churn proxy, 12m expectation
def churn_probability(row, price_field: str) -> float:
    diff = row[price_field] - row["last_accepted_price_approx"]
    base = 0.02
    seg_mult = 1.5 if row["segment"]=="MustSave" else 1.0
    return base if diff <= 0.5 else min(0.5, base + seg_mult*0.05*diff)

def expected_12m_revenue(row, rev_field: str, churn_field: str) -> float:
    m = row[rev_field]; c = row[churn_field]
    return m * sum([(1-c)**i for i in range(12)])

def compute_revenue_and_churn(df: pd.DataFrame) -> pd.DataFrame:
    df["baseline_revenue"] = df["baseline_accepted"] * df["baseline_offered_price"]
    df["personal_revenue"] = df["personal_accepted"] * df["personal_offered_price_guarded"]
    df["baseline_churn_prob"] = df.apply(lambda r: churn_probability(r,"baseline_offered_price"), axis=1)
    df["personal_churn_prob"] = df.apply(lambda r: churn_probability(r,"personal_offered_price_guarded"), axis=1)
    df["baseline_expected_12m_rev"] = df.apply(lambda r: expected_12m_revenue(r,"baseline_revenue","baseline_churn_prob"), axis=1)
    df["personal_expected_12m_rev"] = df.apply(lambda r: expected_12m_revenue(r,"personal_revenue","personal_churn_prob"), axis=1)
    return df

# 7) Optional: Ollama LLM summary
def call_ollama(prompt: str, model: str = OLLAMA_MODEL) -> str:
    try:
        proc = subprocess.run(["ollama","generate","--model",model,prompt], capture_output=True, text=True, check=True)
        return proc.stdout.strip()
    except Exception as e:
        return f"[OLLAMA ERROR] {e}\nPrompt:\n{prompt[:400]}"

# 8) Pipeline runner
def run_pipeline():
    df = generate_customers(N_CUSTOMERS)
    df = compute_deciles(df)
    df = assign_baseline(df)
    df = assign_personalized(df)
    df = simulate_outcomes(df)
    df = apply_guardrails(df)
    df = compute_revenue_and_churn(df)

    summary = {
        "n_customers": len(df),
        "baseline_total_revenue_first_month": float(df["baseline_revenue"].sum()),
        "personal_total_revenue_first_month": float(df["personal_revenue"].sum()),
        "baseline_expected_12m_revenue": float(df["baseline_expected_12m_rev"].sum()),
        "personal_expected_12m_revenue": float(df["personal_expected_12m_rev"].sum()),
        "baseline_uptake_pct": float(df["baseline_accepted"].mean()),
        "personal_uptake_pct": float(df["personal_accepted"].mean()),
    }
    summary_df = pd.DataFrame([summary])

    df.to_csv(OUT_DIR / "customer_offers_simulation.csv", index=False)
    summary_df.to_csv(OUT_DIR / "project_summary.csv", index=False)

    # Optional segment summary via Ollama
    if OLLAMA_ENABLED:
        seg = df.groupby("segment").agg(
            customers=("cust_id","count"),
            uptake_personal=("personal_accepted","mean"),
            avg_personal_price=("personal_offered_price_guarded","mean"),
            expected_12m_rev=("personal_expected_12m_rev","sum")
        ).reset_index().to_dict(orient="records")
        prompt = "Summarize these per-segment results and recommend next steps:\n\n" + json.dumps(seg, indent=2)
        text = call_ollama(prompt)
        (OUT_DIR / "llm_explanation.txt").write_text(text)

    print("Saved outputs to ./outputs")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    run_pipeline()
