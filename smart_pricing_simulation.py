#!/usr/bin/env python3
"""
Smart Pricing Agentic Simulation
================================

This script simulates an agentic smart pricing system for customer segmentation
and personalized pricing optimization.

Features:
- Customer segmentation (Gamers, Opportunity, MustSave)
- Agentic pricing with guardrails
- Expected vs actual performance analysis
- Comprehensive visualizations and analytics
- CSV output files for further analysis

Outputs:
- customers_100.csv - Customer profiles
- decisions_100.csv - Pricing decisions and outcomes
- dashboard_by_segment.csv - Segment-level analysis
- Multiple visualization charts
"""

import numpy as np
import pandas as pd
import math
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("🚀 Starting Smart Pricing Agentic Simulation...")
print("=" * 60)

# ==================== CONFIGURATION ====================

# Simulation parameters
N = 100  # Number of customers to simulate

# Customer segments and their distribution
SEGMENTS = ["Gamers", "Opportunity", "MustSave"]
SEG_WEIGHTS = [0.45, 0.35, 0.20]  # Distribution weights

# Product pricing tiers
PRICES = {
    "SEPP": [5.99, 6.99, 7.99],
    "LOP":  [6.99, 7.99, 8.99],
    "TEPP": [7.90, 8.90, 9.90],
    "BT":   [9.99]  # Single price for BT
}

# Segment price sensitivity (β): higher → more weight on lower prices
BETA = {"Gamers": 0.4, "Opportunity": 0.8, "MustSave": 1.2}

# Guardrails for pricing stability
MAX_STEP = 1.0                  # max +$ jump vs last_price
MAX_TIER_INDEX_IF_HISTORY = 1   # allow at most +1 tier if customer has history

# Acceptance simulation parameters
PRICE_ELASTICITY = -0.9  # log-odds change per $ increase
ALL_PRICES = np.array([p for lst in PRICES.values() for p in lst])
PRICE_MEAN = ALL_PRICES.mean()

# Churn parameters
CHURN_MONTHLY_MIN = 0.01   # decile 1
CHURN_MONTHLY_MAX = 0.12   # decile 10

# Output directory
OUT_DIR = Path("agentic_smart_pricing_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("✅ Configuration setup complete!")
print(f"📊 Simulating {N} customers")
print(f"👥 Segments: {SEGMENTS}")
print(f"💰 Price ranges: {PRICES}")
print(f"📁 Output directory: {OUT_DIR}")

# ==================== HELPER FUNCTIONS ====================

def softmax_shares(price_list, beta):
    """Calculate price tier probabilities using softmax on negative prices."""
    r = np.array(price_list, dtype=float)
    rmin = r.min()
    scores = np.exp(-beta * (r - rmin))
    return scores / scores.sum()

def sigmoid(x):
    """Sigmoid function for probability calculations."""
    return 1/(1+np.exp(-x))

def choose_product_and_price(propensities, segment):
    """Pick optimal product+price by maximizing propensity * softmax_share."""
    beta = BETA.get(segment, 0.8)
    best = None
    best_score = -1

    for product, pprod in propensities.items():
        if product not in PRICES:
            continue
        shares = softmax_shares(PRICES[product], beta)
        for price, share in zip(PRICES[product], shares):
            score = pprod * share
            if score > best_score:
                best_score = score
                best = (product, float(price), float(score))
    return best  # (product, draft_price, score)

def apply_guardrails(segment, last_price, product, draft_price, has_history):
    """Apply stability & tier rules: cap price jumps and limit tier increases."""
    adjusted = min(draft_price, last_price + MAX_STEP)
    if has_history and product in PRICES:
        tiers = sorted(PRICES[product])
        if len(tiers) > 1:
            try:
                idx = tiers.index(draft_price)
            except ValueError:
                idx = 0
            allowed_idx = min(idx, MAX_TIER_INDEX_IF_HISTORY)
            adjusted = min(adjusted, tiers[allowed_idx])
    return float(adjusted)

def simulate_acceptance(prob_base, price):
    """Simulate customer acceptance using price elasticity model."""
    base_p = np.clip(prob_base * 0.8, 0.02, 0.95)
    logit0 = math.log(base_p/(1-base_p))
    p = sigmoid(logit0 + PRICE_ELASTICITY*(price - PRICE_MEAN))
    a = np.random.rand() < p
    return float(p), int(a)

def decile_to_prob(d):
    """Convert decile (1-10) to probability (0.05-0.95)."""
    return (float(d) - 0.5) / 10.0

def decile_to_monthly_churn(d, low=CHURN_MONTHLY_MIN, high=CHURN_MONTHLY_MAX):
    """Map churn decile to monthly churn probability."""
    d = float(d)
    return float(low + (high - low) * ((d - 1.0) / 9.0))

def churn_probability(segment, last_price, new_price, churn_decile=None):
    """Calculate churn probability based on price change and segment."""
    if churn_decile is not None:
        return decile_to_monthly_churn(churn_decile)

    # Fallback: simple price-based churn model
    diff = new_price - last_price
    base = 0.02
    seg_mult = 1.5 if segment == "MustSave" else 1.0
    if diff <= 0.5:
        return base
    return min(0.5, base + seg_mult*0.05*diff)

def expected_12m_value(monthly_revenue, churn_prob):
    """Calculate expected 12-month value considering churn."""
    months = np.arange(12)
    survival = (1 - churn_prob) ** months
    return float(monthly_revenue * survival.sum())

def mid_tier(p_list):
    """Get middle tier price from a price list."""
    return float(sorted(p_list)[len(p_list)//2])

def expected_acceptance(prob_base, price):
    """Calculate expected acceptance probability."""
    base_p = np.clip(prob_base * 0.8, 0.02, 0.95)
    logit0 = math.log(base_p/(1-base_p))
    return float(sigmoid(logit0 + PRICE_ELASTICITY*(price - PRICE_MEAN)))

print("✅ Helper functions defined!")

# ==================== CUSTOMER DATA GENERATION ====================

print("\n📊 Generating customer data...")

# Generate customer profiles
customers_data = []
categories = ["Groceries","Dining","Travel","Fuel","Online Retail","Electronics","Entertainment","Utilities"]

for i in range(N):
    cust_id = "04d"

    # Financial profile
    last6m_spend = max(50, np.random.gamma(shape=4.0, scale=150.0))
    payment = max(0.0, np.random.normal(loc=0.25*last6m_spend, scale=0.10*last6m_spend))
    utilisation = float(np.clip(np.random.beta(2,5), 0.0, 1.0))
    bt_balance = max(0.0, np.random.normal(loc=300 if np.random.rand()<0.35 else 50, scale=120))
    taken_bt_past_6m = bool(np.random.rand() < 0.35)
    top_spend_category = str(np.random.choice(categories))

    # Product preferences (deciles 1-10)
    decile_sepp = int(np.random.randint(1,11))
    decile_lop  = int(np.random.randint(1,11))
    decile_tepp = int(np.random.randint(1,11))
    decile_bt   = int(np.random.randint(1,11))
    decile_churn = int(np.random.randint(1,11))

    # Segment assignment
    segment = np.random.choice(SEGMENTS, p=SEG_WEIGHTS)

    # Convert deciles to probabilities
    p_sepp = decile_to_prob(decile_sepp)
    p_lop  = decile_to_prob(decile_lop)
    p_tepp = decile_to_prob(decile_tepp)
    p_bt   = decile_to_prob(decile_bt)

    # Normalize probabilities
    total_p = p_sepp + p_lop + p_tepp + p_bt
    p_sepp /= total_p
    p_lop  /= total_p
    p_tepp /= total_p
    p_bt   /= total_p

    customers_data.append({
        "cust_id": cust_id,
        "segment": segment,
        "last6m_spend": round(float(last6m_spend),2),
        "payment": round(float(payment),2),
        "utilisation": round(utilisation,3),
        "bt_balance": round(float(bt_balance),2),
        "taken_bt_past_6m": taken_bt_past_6m,
        "top_spend_category": top_spend_category,
        "decile_sepp": decile_sepp,
        "decile_lop": decile_lop,
        "decile_tepp": decile_tepp,
        "decile_bt": decile_bt,
        "decile_churn": decile_churn,
        "p_sepp": p_sepp,
        "p_lop": p_lop,
        "p_tepp": p_tepp,
        "p_bt": p_bt,
        "last_price": 5.99,  # Default last price
        "has_history": taken_bt_past_6m
    })

customers_df = pd.DataFrame(customers_data)
print(f"✅ Generated {len(customers_df)} customer profiles")

# ==================== AGENTIC PRICING OPTIMIZATION ====================

print("\n🤖 Running agentic pricing optimization...")

decisions = []
for idx, customer in enumerate(customers_df.to_dict(orient="records")):
    if (idx + 1) % 20 == 0:
        print(f"   Processed {idx + 1}/{len(customers_df)} customers...")

    # Product propensities
    propensities = {
        "SEPP": customer["p_sepp"],
        "LOP": customer["p_lop"],
        "TEPP": customer["p_tepp"],
        "BT": customer["p_bt"]
    }

    # Choose optimal product and draft price
    product, draft_price, score = choose_product_and_price(propensities, customer["segment"])

    # Apply guardrails
    final_price = apply_guardrails(
        customer["segment"],
        customer["last_price"],
        product,
        draft_price,
        customer["has_history"]
    )

    # Simulate acceptance and churn
    base_prob = propensities[product]
    p_accept, accepted = simulate_acceptance(base_prob, final_price)
    churn_prob = churn_probability(
        customer["segment"],
        customer["last_price"],
        final_price,
        customer["decile_churn"]
    )
    monthly_revenue = final_price if accepted else 0.0
    expected_12m = expected_12m_value(monthly_revenue, churn_prob)

    decisions.append({
        **customer,
        "draft_product": product,
        "draft_price": round(float(draft_price), 2),
        "final_product": product,
        "final_price": round(float(final_price), 2),
        "p_accept": round(float(p_accept), 3),
        "accepted": int(accepted),
        "churn_prob": round(float(churn_prob), 4),
        "monthly_revenue": round(float(monthly_revenue), 2),
        "expected_12m_value": round(float(expected_12m), 2),
    })

decisions_df = pd.DataFrame(decisions)
print("✅ Agentic pricing optimization complete!")

# ==================== BASELINE COMPARISON ====================

print("\n📊 Creating baseline comparison...")

# Simple baseline: mid-tier pricing without personalization
baseline_price_map = {prod: mid_tier(PRICES[prod]) for prod in PRICES if prod != "BT"}
baseline_price_map["BT"] = 9.99  # BT has single price

baseline_decisions = []
for customer in customers_df.to_dict(orient="records"):
    propensities = {
        "SEPP": customer["p_sepp"],
        "LOP": customer["p_lop"],
        "TEPP": customer["p_tepp"],
        "BT": customer["p_bt"]
    }

    # Choose product by highest propensity, use baseline price
    product = max(propensities, key=propensities.get)
    price = baseline_price_map[product]

    # Simulate outcomes
    base_prob = propensities[product]
    p_accept, accepted = simulate_acceptance(base_prob, price)
    churn_prob = churn_probability(
        customer["segment"],
        customer["last_price"],
        price,
        customer["decile_churn"]
    )
    monthly_revenue = price if accepted else 0.0
    expected_12m = expected_12m_value(monthly_revenue, churn_prob)

    baseline_decisions.append({
        "cust_id": customer["cust_id"],
        "segment": customer["segment"],
        "baseline_product": product,
        "baseline_price": round(float(price), 2),
        "baseline_p_accept": round(float(p_accept), 3),
        "baseline_accepted": int(accepted),
        "baseline_churn_prob": round(float(churn_prob), 4),
        "baseline_monthly_revenue": round(float(monthly_revenue), 2),
        "baseline_expected_12m_value": round(float(expected_12m), 2),
    })

baseline_df = pd.DataFrame(baseline_decisions)
print("✅ Baseline comparison created!")

# ==================== PERFORMANCE ANALYSIS ====================

print("\n📈 Analyzing performance...")

# Overall metrics
agentic_acceptance = decisions_df['accepted'].mean()
baseline_acceptance = baseline_df['baseline_accepted'].mean()
acceptance_improvement = agentic_acceptance - baseline_acceptance

agentic_revenue = decisions_df['monthly_revenue'].sum()
baseline_revenue = baseline_df['baseline_monthly_revenue'].sum()
revenue_improvement = agentic_revenue - baseline_revenue
revenue_pct = (revenue_improvement / baseline_revenue) * 100 if baseline_revenue > 0 else 0

print("\n🎯 Overall Performance:")
print(f"   Agentic Acceptance Rate: {agentic_acceptance:.1%}")
print(f"   Baseline Acceptance Rate: {baseline_acceptance:.1%}")
print(f"   Acceptance Improvement: {acceptance_improvement:.1%}")
print(f"   Agentic Monthly Revenue: ${agentic_revenue:.2f}")
print(f"   Baseline Monthly Revenue: ${baseline_revenue:.2f}")
print(f"   Revenue Improvement: ${revenue_improvement:.2f} ({revenue_pct:.1f}%)")

# Segment-level analysis
joined_df = decisions_df.merge(baseline_df, on=["cust_id", "segment"], how="left")

segment_analysis = joined_df.groupby("segment").agg(
    customers=("cust_id","count"),
    acceptance_rate=("accepted","mean"),
    avg_final_price=("final_price","mean"),
    monthly_rev_total=("monthly_revenue","sum"),
    e12m_total=("expected_12m_value","sum"),
    baseline_acceptance=("baseline_accepted","mean"),
    baseline_monthly_rev=("baseline_monthly_revenue","sum"),
    baseline_e12m=("baseline_expected_12m_value","sum"),
).reset_index()

segment_analysis["uplift_monthly_rev"] = segment_analysis["monthly_rev_total"] - segment_analysis["baseline_monthly_rev"]
segment_analysis["uplift_e12m"] = segment_analysis["e12m_total"] - segment_analysis["baseline_e12m"]
segment_analysis["acceptance_improvement"] = segment_analysis["acceptance_rate"] - segment_analysis["baseline_acceptance"]

print("\n📊 Segment Performance:")
for _, row in segment_analysis.iterrows():
    print(f"   {row['segment']}:")
    print(f"      Customers: {int(row['customers'])}")
    print(f"      Acceptance: {row['acceptance_rate']:.1%} (vs {row['baseline_acceptance']:.1%})")
    print(f"      Revenue: ${row['monthly_rev_total']:.2f} (vs ${row['baseline_monthly_rev']:.2f})")
    print(f"      Uplift: ${row['uplift_monthly_rev']:.2f}")

# ==================== VISUALIZATIONS ====================

print("\n📊 Creating visualizations...")

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")

# Create comprehensive dashboard
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Smart Pricing Agentic Simulation Results', fontsize=16, fontweight='bold')

# Chart 1: Monthly Revenue Baseline vs Personalized
x = np.arange(len(segment_analysis["segment"]))
width = 0.35

axes[0,0].bar(x - width/2, segment_analysis["baseline_monthly_rev"], width,
               label="Baseline", alpha=0.8, color='lightcoral')
axes[0,0].bar(x + width/2, segment_analysis["monthly_rev_total"], width,
               label="Personalized", alpha=0.8, color='lightgreen')
axes[0,0].set_xticks(x)
axes[0,0].set_xticklabels(segment_analysis["segment"])
axes[0,0].set_ylabel("Monthly Revenue ($)")
axes[0,0].set_title("Monthly Revenue: Baseline vs Personalized")
axes[0,0].legend()
axes[0,0].grid(axis='y', alpha=0.3)

# Chart 2: Acceptance Rate improvement
acceptance_improvement_pct = segment_analysis["acceptance_improvement"] * 100
bars = axes[0,1].bar(segment_analysis["segment"], acceptance_improvement_pct,
                     color=['skyblue', 'lightgreen', 'salmon'])
axes[0,1].set_ylabel("Acceptance Rate Improvement (% points)")
axes[0,1].set_title("Acceptance Rate Improvement by Segment")
axes[0,1].grid(axis='y', alpha=0.3)
axes[0,1].axhline(y=0, color='black', linestyle='--', alpha=0.5)

# Chart 3: Expected 12M Value
axes[1,0].bar(x - width/2, segment_analysis["baseline_e12m"], width,
               label="Baseline", alpha=0.8, color='lightcoral')
axes[1,0].bar(x + width/2, segment_analysis["e12m_total"], width,
               label="Personalized", alpha=0.8, color='lightgreen')
axes[1,0].set_xticks(x)
axes[1,0].set_xticklabels(segment_analysis["segment"])
axes[1,0].set_ylabel("Expected 12M Value ($)")
axes[1,0].set_title("Expected 12M Value: Baseline vs Personalized")
axes[1,0].legend()
axes[1,0].grid(axis='y', alpha=0.3)

# Chart 4: Product Distribution
product_counts = decisions_df['final_product'].value_counts()
axes[1,1].pie(product_counts.values, labels=product_counts.index, autopct='%1.1f%%',
               colors=['lightblue', 'lightgreen', 'gold', 'lightcoral'])
axes[1,1].set_title("Product Distribution in Final Offers")

plt.tight_layout()
plt.savefig(OUT_DIR / "comprehensive_dashboard.png", dpi=300, bbox_inches='tight')
plt.close()

# Additional charts
# Price distribution
plt.figure(figsize=(10, 6))
plt.hist(decisions_df['final_price'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
plt.title('Distribution of Final Prices')
plt.xlabel('Price ($)')
plt.ylabel('Number of Customers')
plt.grid(axis='y', alpha=0.3)
plt.savefig(OUT_DIR / "price_distribution.png", dpi=300, bbox_inches='tight')
plt.close()

# Revenue by segment
plt.figure(figsize=(8, 5))
segment_revenue = decisions_df.groupby('segment')['monthly_revenue'].sum()
plt.bar(segment_revenue.index, segment_revenue.values, color=['skyblue', 'lightgreen', 'salmon'])
plt.title('Monthly Revenue by Segment')
plt.xlabel('Segment')
plt.ylabel('Revenue ($)')
plt.grid(axis='y', alpha=0.3)
for i, v in enumerate(segment_revenue.values):
    plt.text(i, v + 5, '.0f', ha='center', fontweight='bold')
plt.savefig(OUT_DIR / "revenue_by_segment.png", dpi=300, bbox_inches='tight')
plt.close()

print("✅ Visualizations created and saved!")

# ==================== SAVE OUTPUTS ====================

print("\n💾 Saving output files...")

# Save CSV files
customers_df.to_csv(OUT_DIR / "customers_100.csv", index=False)
decisions_df.to_csv(OUT_DIR / "decisions_100.csv", index=False)
segment_analysis.to_csv(OUT_DIR / "dashboard_by_segment.csv", index=False)
baseline_df.to_csv(OUT_DIR / "baseline_comparison.csv", index=False)

print("✅ Output files saved!")
print(f"📁 Files saved to: {OUT_DIR.resolve()}")

# ==================== FINAL REPORT ====================

print("\n" + "="*70)
print("📊 SMART PRICING AGENTIC SIMULATION REPORT")
print("="*70)

print("\n👥 Customer Base:")
print(f"   Total Customers: {len(customers_df)}")
for segment in SEGMENTS:
    count = (customers_df['segment'] == segment).sum()
    pct = count / len(customers_df) * 100
    print(f"   {segment}: {count} customers ({pct:.1f}%)")

print("\n💰 Overall Performance:")
print(f"   Agentic Acceptance Rate: {agentic_acceptance:.1%}")
print(f"   Baseline Acceptance Rate: {baseline_acceptance:.1%}")
print(f"   Acceptance Improvement: {acceptance_improvement:.1%}")
print(f"   Agentic Monthly Revenue: ${agentic_revenue:.2f}")
print(f"   Baseline Monthly Revenue: ${baseline_revenue:.2f}")
print(f"   Revenue Improvement: ${revenue_improvement:.2f} ({revenue_pct:.1f}%)")

print("\n📈 Key Insights:")
best_segment = segment_analysis.loc[segment_analysis['uplift_monthly_rev'].idxmax(), 'segment']
total_uplift = segment_analysis['uplift_monthly_rev'].sum()
print(f"   Best performing segment: {best_segment}")
print(f"   Total revenue uplift: ${total_uplift:.2f}")
print(f"   Average uplift per customer: ${total_uplift/len(customers_df):.2f}")

print("\n📁 Output Files:")
print("   Customer profiles: customers_100.csv")
print("   Pricing decisions: decisions_100.csv")
print("   Segment dashboard: dashboard_by_segment.csv")
print("   Baseline comparison: baseline_comparison.csv")
print("   Comprehensive dashboard: comprehensive_dashboard.png")
print("   Price distribution: price_distribution.png")
print("   Revenue by segment: revenue_by_segment.png")

print("="*70)
print("✅ Simulation Complete! Check the output directory for results.")
print("="*70)

if __name__ == "__main__":
    print("\n🎉 Smart Pricing Agentic Simulation finished successfully!")